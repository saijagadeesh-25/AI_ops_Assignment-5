"""
run_loadtest.py -- Part A3: runs every load-test experiment and writes partA/loadtest_results.json

Run from the project root (it starts and stops uvicorn by itself):
    python partA/run_loadtest.py

Experiments
  1. v1, 1 uvicorn worker, concurrency 1 2 4 8 16, 4 s each, batch 1
  2. cost per row: batch 1 vs batch 100 at concurrency 1
  3. the change: same sweep with 2 uvicorn worker processes (--workers 2)
Uses run() from the course load_test.py, so the numbers are measured the same way as the lecture.
"""
import json
import os
import platform
import subprocess
import sys
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from load_test import run  # noqa: E402

PORT = 8000
URL = f"http://127.0.0.1:{PORT}/v1/models/eta:predict"
CONC = [1, 2, 4, 8, 16]
DURATION = 4
SLO_P95_MS = 80


def start_server(workers):
    env = dict(os.environ, ETA_MODEL="data/eta_v1.joblib")
    cmd = [sys.executable, "-m", "uvicorn", "eta_app:app", "--app-dir", "partA",
           "--port", str(PORT), "--workers", str(workers), "--log-level", "warning"]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env)
    for _ in range(100):
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/healthz", timeout=1).ok:
                time.sleep(1.0)          # let every worker finish loading
                return proc
        except requests.RequestException:
            pass
        time.sleep(0.2)
    proc.kill()
    raise RuntimeError("server did not start")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


def sweep(rows, batch=1, conc=CONC):
    run(URL, "rest", 1, 1, rows, batch)          # 1 s warm-up, not recorded
    out = []
    for c in conc:
        r = run(URL, "rest", c, DURATION, rows, batch)
        # Little's Law: L = X * W  ->  W = L / X  (mean time in system implied by throughput)
        r["littles_law_latency_ms"] = round(1000 * c / r["rps"], 1) if r["rps"] else None
        r["meets_slo"] = r["p95_ms"] <= SLO_P95_MS and r["errors"] == 0
        out.append(r)
        print(f"  c={c:<3} rps={r['rps']:<8} p50={r['p50_ms']:<6} p95={r['p95_ms']:<6} "
              f"p99={r['p99_ms']:<6} L/X={r['littles_law_latency_ms']} ms  errors={r['errors']}")
    return out


def capacity(results):
    ok = [r for r in results if r["meets_slo"]]
    best = max(ok, key=lambda r: r["rps"]) if ok else None
    return {"slo_p95_ms": SLO_P95_MS,
            "max_rps_within_slo": best["rps"] if best else None,
            "at_concurrency": best["concurrency"] if best else None}


def saturation(results):
    """first concurrency where doubling the clients gives < 15 % more throughput"""
    for prev, cur in zip(results, results[1:]):
        if cur["rps"] < prev["rps"] * 1.15:
            return {"saturates_at_concurrency": prev["concurrency"], "rps": prev["rps"],
                    "rule": "doubling concurrency gave < 15 % more throughput after this point"}
    return {"saturates_at_concurrency": None, "rule": "not saturated within the sweep"}


def main():
    os.chdir(ROOT)
    rows = pd.read_csv("data/eta_sample.csv").to_dict(orient="records")
    results = {"machine": {"logical_cpus": os.cpu_count(), "python": platform.python_version(),
                           "platform": platform.platform()},
               "duration_s": DURATION}

    print("[1] v1, 1 worker, concurrency sweep (batch 1)")
    p = start_server(1)
    try:
        results["sweep_1_worker"] = sweep(rows)
        print("[2] cost per row at concurrency 1")
        b1 = run(URL, "rest", 1, DURATION, rows, 1)
        b100 = run(URL, "rest", 1, DURATION, rows, 100)
    finally:
        stop_server(p)
    results["capacity_1_worker"] = capacity(results["sweep_1_worker"])
    results["saturation_1_worker"] = saturation(results["sweep_1_worker"])
    results["batch_cost"] = {
        "batch_1": {**b1, "ms_per_row": b1["p50_ms"], "rows_per_s": b1["rps"]},
        "batch_100": {**b100, "ms_per_row": round(b100["p50_ms"] / 100, 3), "rows_per_s": round(b100["rps"] * 100, 1)},
    }
    print(f"  batch 1  : {b1['p50_ms']} ms/request -> {b1['p50_ms']} ms/row")
    print(f"  batch 100: {b100['p50_ms']} ms/request -> {round(b100['p50_ms'] / 100, 3)} ms/row")

    print("[3] the change: 2 uvicorn workers")
    time.sleep(1)
    p = start_server(2)
    try:
        results["sweep_2_workers"] = sweep(rows)
    finally:
        stop_server(p)
    results["capacity_2_workers"] = capacity(results["sweep_2_workers"])
    results["saturation_2_workers"] = saturation(results["sweep_2_workers"])
    c1, c2 = results["capacity_1_worker"]["max_rps_within_slo"], results["capacity_2_workers"]["max_rps_within_slo"]
    results["capacity_gain"] = round(c2 / c1, 2) if c1 and c2 else None

    with open("partA/loadtest_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\ncapacity 1 worker :", results["capacity_1_worker"])
    print("capacity 2 workers:", results["capacity_2_workers"])
    print("gain:", results["capacity_gain"], "x")
    print("saved partA/loadtest_results.json")


if __name__ == "__main__":
    main()
