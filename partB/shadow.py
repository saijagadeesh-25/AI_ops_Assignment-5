"""
shadow.py -- Part B3: send the SAME 200 single-row requests to prod (5101) and candidate (5102)

Start the two servers first (from the project root, two terminals):
    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
    mlflow models serve -m "models:/eta-model@prod"      -p 5101 --env-manager local
    mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local
Then:
    python partB/shadow.py            -> prints and writes partB/shadow_output.txt
"""
import json
import os
import time

import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]
SERVERS = {"prod": "http://127.0.0.1:5101/invocations", "candidate": "http://127.0.0.1:5102/invocations"}
N = 200


def call(sess, url, row):
    t0 = time.perf_counter()
    r = sess.post(url, json={"dataframe_records": [row]}, timeout=30)
    ms = (time.perf_counter() - t0) * 1000
    r.raise_for_status()
    pred = r.json()["predictions"][0]
    return pred["eta_minutes"], pred["model_version"], ms


def main():
    fresh = pd.read_csv(os.path.join(ROOT, "data", "eta_fresh.csv"))
    rows = fresh[FEATURES].head(N).to_dict(orient="records")
    truth = fresh["eta_minutes"].head(N).to_numpy()

    sess = requests.Session()
    for url in SERVERS.values():                     # warm-up, not measured
        for row in rows[:5]:
            call(sess, url, row)

    preds = {k: [] for k in SERVERS}
    lat = {k: [] for k in SERVERS}
    versions = {k: set() for k in SERVERS}
    for row in rows:                                  # same request to both, back to back
        for name, url in SERVERS.items():
            p, v, ms = call(sess, url, row)
            preds[name].append(p)
            lat[name].append(ms)
            versions[name].add(v)

    a, b = np.array(preds["prod"]), np.array(preds["candidate"])
    diff = np.abs(a - b)
    res = {
        "requests_per_server": N,
        "model_versions": {k: sorted(v) for k, v in versions.items()},
        "mean_abs_diff_min": round(float(diff.mean()), 2),
        "pct_diff_over_10_min": round(float((diff > 10).mean() * 100), 1),
        "max_abs_diff_min": round(float(diff.max()), 1),
        "p95_latency_ms": {k: round(float(np.percentile(v, 95)), 2) for k, v in lat.items()},
        "p50_latency_ms": {k: round(float(np.percentile(v, 50)), 2) for k, v in lat.items()},
        # extra: these 200 rows have labels, so we can also see who is closer to the truth
        "mae_vs_truth_on_these_200": {"prod": round(float(np.abs(a - truth).mean()), 2),
                                      "candidate": round(float(np.abs(b - truth).mean()), 2)},
    }
    text = "# Shadow comparison: prod (port 5101) vs candidate (port 5102)\n" + json.dumps(res, indent=2)
    print(text)
    with open(os.path.join(ROOT, "partB", "shadow_output.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(ROOT, "partB", "shadow_results.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
