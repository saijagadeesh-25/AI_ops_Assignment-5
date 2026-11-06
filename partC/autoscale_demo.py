"""
autoscale_demo.py -- extra evidence for C1/C3: the candidate scales up from 1 replica (max 3) under load and back down.
Run from the project root:  python partC/autoscale_demo.py   (writes partC/autoscale_output.txt)

weight=1.0 sends every customer to the candidate, extra_work_ms=40 makes each call slow enough that
10 concurrent clients push ongoing requests above target_ongoing_requests=2 per replica.
"""
import concurrent.futures as cf
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")

import pandas as pd  # noqa: E402
import ray  # noqa: E402
import requests  # noqa: E402
from ray import serve  # noqa: E402

from eta_ray import build  # noqa: E402

PORT = int(os.getenv("RAY_SERVE_PORT", "8100"))
URL = f"http://127.0.0.1:{PORT}/v1/models/eta:predict"
LOG = []


def log(m):
    print(m, flush=True)
    LOG.append(m)


def running(dep="EtaCandidate"):
    d = serve.status().applications["eta"].deployments[dep]
    return d.replica_states.get("RUNNING", 0)


def main():
    row = pd.read_csv(os.path.join(ROOT, "data", "eta_sample.csv")).iloc[0].to_dict()
    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": PORT})
    serve.run(build(weight=1.0, extra_work_ms=40), name="eta", route_prefix="/")
    time.sleep(2)
    log(f"t=0s   candidate replicas RUNNING = {running()} (prod = {running('EtaProd')})")

    stop = time.time() + 45
    sent = [0]

    def client(i):
        s = requests.Session()
        while time.time() < stop:
            s.post(URL, json={"customer_id": f"load-{i}", "instances": [row]}, timeout=30)
            sent[0] += 1

    t0 = time.time()
    with cf.ThreadPoolExecutor(10) as ex:
        futs = [ex.submit(client, i) for i in range(10)]
        peak = 0
        while time.time() < stop:
            time.sleep(3)
            n = running()
            peak = max(peak, n)
            log(f"t={time.time() - t0:4.0f}s  load on (10 clients)  candidate replicas RUNNING = {n}")
        for f in futs:
            f.result()
    log(f"requests sent under load: {sent[0]}  peak candidate replicas: {peak}")

    for _ in range(20):                       # load is off; wait for downscale_delay_s (30 s)
        time.sleep(4)
        n = running()
        log(f"t={time.time() - t0:4.0f}s  load off  candidate replicas RUNNING = {n}")
        if n == 1:
            break
    serve.shutdown()
    ray.shutdown()
    with open(os.path.join(HERE, "autoscale_output.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
