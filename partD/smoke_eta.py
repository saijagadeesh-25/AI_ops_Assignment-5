"""
smoke_eta.py -- Part D: post-deployment smoke test / release gate

    python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1
    python partD/smoke_eta.py --url http://127.0.0.1:8100/v1/models/eta:predict --expect-version v2 --beta
Exit code 0 = every check passed (release may continue), 1 = at least one failed (abort / roll back).

Works against Part A (FastAPI) and Part C (Ray Serve router; the body also carries a customer_id, which
Part A simply ignores. --beta sends X-Beta: 1 so the Ray router answers with the candidate).
"""
import argparse
import sys
import time
import uuid
from urllib.parse import urlsplit

import numpy as np
import requests

BASE_ROW = {"distance_km": 20.0, "n_stops": 6, "hour": 12, "weekday": 2,
            "traffic_index": 0.4, "rain": 0, "weight_kg": 8.0}


class Smoke:
    def __init__(self, url, expect_version, max_p95_ms, beta, timeout):
        self.url = url
        parts = urlsplit(url)
        self.base = f"{parts.scheme}://{parts.netloc}"
        self.expect = expect_version
        self.max_p95 = max_p95_ms
        self.headers = {"X-Beta": "1"} if beta else {}
        self.timeout = timeout
        self.sess = requests.Session()
        self.results = []

    def post(self, rows, extra_headers=None):
        body = {"customer_id": "smoke-test", "instances": rows}
        h = dict(self.headers, **(extra_headers or {}))
        return self.sess.post(self.url, json=body, headers=h, timeout=self.timeout)

    def preds(self, rows):
        r = self.post(rows)
        r.raise_for_status()
        return r.json()["predictions"]

    def check(self, name, fn):
        try:
            ok, info = fn()
        except Exception as e:                      # a crash counts as a failed check
            ok, info = False, f"{type(e).__name__}: {e}"
        self.results.append((name, ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<34} {info}")

    # ------------------------------------------------------------ checks
    def c_health(self):
        r = self.sess.get(self.base + "/healthz", timeout=self.timeout)
        return r.status_code == 200 and r.json().get("status") == "ok", f"HTTP {r.status_code} {r.text[:80]}"

    def c_version(self):
        rid = f"smoke-{uuid.uuid4().hex[:8]}"
        r = self.post([BASE_ROW], {"X-Request-ID": rid})
        j = r.json()
        ok = r.status_code == 200 and j.get("model_version") == self.expect
        return ok, f"model_version={j.get('model_version')} (expected {self.expect})"

    def c_contract(self):
        rows = [dict(BASE_ROW, distance_km=d) for d in (40.0, 3.0, 90.0)]
        batch = self.preds(rows)
        single = [self.preds([r])[0] for r in rows]
        ok = (len(batch) == 3 and all(isinstance(p, (int, float)) for p in batch)
              and batch == single and all(round(p, 1) == p for p in batch))
        return ok, f"batch={batch} singles={single}"

    def c_invalid(self):
        codes = [self.post([dict(BASE_ROW, hour=25)]).status_code,
                 self.post([dict(BASE_ROW, traffic_index="high")]).status_code,
                 self.post([]).status_code]
        return all(c == 422 for c in codes), f"hour=25 / bad type / empty batch -> {codes}"

    def c_infeasible(self):
        r = self.post([dict(BASE_ROW, distance_km=200, n_stops=25)])
        return r.status_code == 422 and "infeasible" in r.text, f"HTTP {r.status_code}"

    def c_distance(self):
        p = self.preds([dict(BASE_ROW, distance_km=d) for d in (5.0, 20.0, 50.0, 100.0)])
        return all(b >= a for a, b in zip(p, p[1:])), f"distance 5/20/50/100 km -> {p}"

    def c_traffic(self):
        p = self.preds([dict(BASE_ROW, traffic_index=t) for t in (0.1, 0.5, 0.9)])
        return all(b >= a for a, b in zip(p, p[1:])), f"traffic 0.1/0.5/0.9 -> {p}"

    def c_range(self):
        p = self.preds([dict(BASE_ROW, distance_km=d, n_stops=s)
                        for d, s in ((0.5, 1), (20.0, 6), (140.0, 20))])
        ok = all(0 < x < 24 * 60 for x in p)        # positive and less than a day
        return ok, f"short/medium/long -> {p} min"

    def c_latency(self, n=50):
        self.post([BASE_ROW])                       # warm-up
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            self.post([BASE_ROW]).raise_for_status()
            t.append((time.perf_counter() - t0) * 1000)
        p95 = float(np.percentile(t, 95))
        return p95 <= self.max_p95, f"p95 over {n} single-row calls = {p95:.1f} ms (limit {self.max_p95})"

    def run(self):
        print(f"Smoke test against {self.url}  (expect {self.expect})")
        self.check("1 health endpoint", self.c_health)
        self.check("2 model version", self.c_version)
        self.check("3 response contract + order", self.c_contract)
        self.check("4 invalid input -> 422", self.c_invalid)
        self.check("5 infeasible delivery -> 422", self.c_infeasible)
        self.check("6 sanity: longer distance", self.c_distance)
        self.check("7 sanity: heavier traffic", self.c_traffic)
        self.check("8 sanity: plausible range", self.c_range)
        self.check("9 latency p95", self.c_latency)
        failed = [n for n, ok in self.results if not ok]
        print(f"\n{len(self.results) - len(failed)}/{len(self.results)} checks passed -> "
              f"{'RELEASE OK' if not failed else 'ABORT: ' + ', '.join(failed)}")
        return 0 if not failed else 1


def main():
    ap = argparse.ArgumentParser(description="Smoke test for the ETA service")
    ap.add_argument("--url", required=True, help="full predict URL, e.g. http://127.0.0.1:8000/v1/models/eta:predict")
    ap.add_argument("--expect-version", required=True, help="v1 or v2")
    ap.add_argument("--max-p95-ms", type=float, default=80.0)
    ap.add_argument("--beta", action="store_true", help="send X-Beta: 1 (Ray router -> candidate)")
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    try:
        code = Smoke(a.url, a.expect_version, a.max_p95_ms, a.beta, a.timeout).run()
    except Exception as e:
        print(f"[FAIL] smoke test crashed: {e}")
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
