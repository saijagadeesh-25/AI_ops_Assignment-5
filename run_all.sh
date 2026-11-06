#!/usr/bin/env bash
# run_all.sh -- runs every part of the assignment end to end and writes all output files.
# Usage (from this folder, inside the activated environment):   bash run_all.sh
# Takes about 6-8 minutes. Close anything else using ports 8000, 8100, 5101, 5102 first.
set -euo pipefail
cd "$(dirname "$0")"
export MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
export MLFLOW_DISABLE_AGENT_HINT=1
PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; }
trap cleanup EXIT

for port in 8000 8100 5101 5102; do
  if (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null; then
    echo "Port $port is already in use - stop that process first."; exit 1
  fi
done

wait_url() {   # wait until a URL answers 200
  for _ in $(seq 1 120); do
    curl -sf "$1" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "Timed out waiting for $1"; return 1
}

echo "=== 0. machine info + data"
python - <<'EOF'
import json, os, platform, subprocess
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
    except Exception: return ""
lscpu = {l.split(":", 1)[0].strip(): l.split(":", 1)[1].strip() for l in sh("lscpu").splitlines() if ":" in l}
mem_kb = int(sh("grep MemTotal /proc/meminfo | awk '{print $2}'") or 0)
os_name = sh(". /etc/os-release && echo $PRETTY_NAME") or platform.platform()
info = {"cpu_model": lscpu.get("Model name", platform.processor()),
        "physical_cores": int(lscpu.get("Core(s) per socket", 0) or 0) * int(lscpu.get("Socket(s)", 1) or 1),
        "logical_cpus": os.cpu_count(), "ram_gib": round(mem_kb / 1024 / 1024, 1),
        "os": os_name, "python": platform.python_version()}
for m in ["fastapi", "uvicorn", "sklearn", "pandas", "mlflow", "ray"]:
    try: info[m] = __import__(m).__version__
    except Exception: pass
json.dump(info, open("machine.json", "w"), indent=2); print(info)
EOF
python eta_data.py
python -c "import pandas as pd, eta_data; pd.read_csv('data/eta_fresh.csv')[eta_data.FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"

echo "=== A2 + B2. unit tests"
python -m pytest partA partB -q -p no:cacheprovider 2>&1 | tee test_results.txt
python partA/mutation_check.py

echo "=== A3. load test (about 1 minute)"
python partA/run_loadtest.py

echo "=== B1 + B2. register + promotion gate"
rm -f mlflow.db; rm -rf mlruns
python partB/eta_mlflow.py all

echo "=== B3. shadow: prod on 5101, candidate on 5102"
mlflow models serve -m "models:/eta-model@prod" -p 5101 --env-manager local > partB/serve_prod.log 2>&1 &
PIDS+=($!)
mlflow models serve -m "models:/eta-model@candidate" -p 5102 --env-manager local > partB/serve_candidate.log 2>&1 &
PIDS+=($!)
wait_url http://127.0.0.1:5101/ping; wait_url http://127.0.0.1:5102/ping
python partB/shadow.py
cleanup; PIDS=(); sleep 2

echo "=== C2. Ray sticky canary verification"
python partC/verify_ray.py
echo "=== C extra. autoscaling demo (about 1.5 minutes)"
python partC/autoscale_demo.py

echo "=== D. smoke test against the Part A service (v1) and a deliberately wrong expectation"
ETA_MODEL=data/eta_v1.joblib python -m uvicorn eta_app:app --app-dir partA --port 8000 --log-level warning &
PIDS+=($!)
wait_url http://127.0.0.1:8000/healthz
{
  echo "\$ python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1"
  set +e
  python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v1; echo "exit code: $?"
  echo
  echo "\$ python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v2   (should FAIL)"
  python partD/smoke_eta.py --url http://127.0.0.1:8000/v1/models/eta:predict --expect-version v2; echo "exit code: $?"
  set -e
} 2>&1 | tee partD/smoke_output.txt
cleanup; PIDS=()

echo "=== report"
python make_report.py
echo "Done. Open REPORT.md and check it."
