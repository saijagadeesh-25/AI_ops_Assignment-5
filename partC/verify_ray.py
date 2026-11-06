"""
verify_ray.py -- Part C2: deploys eta_ray on a 2-CPU Ray and checks the sticky canary.
Run from the project root:   python partC/verify_ray.py      (also writes partC/verify_output.txt)

Checks (1000 distinct customer ids, weight 0.2)
  (a) share routed to the candidate is within +-4 percentage points of 0.2
  (b) 200 customers get the same arm on a second call
  (c) the same still holds after redeploying the identical app
  (d) after raising the weight 0.2 -> 0.5 no candidate customer moves back to prod
  (e) X-Beta: 1 forces the candidate for 50 requests
"""
import concurrent.futures as cf
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
# Ray worker processes must be able to import eta_ray too
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")

import pandas as pd  # noqa: E402
import ray  # noqa: E402
import requests  # noqa: E402
from ray import serve  # noqa: E402

from eta_ray import CANDIDATE_AUTOSCALING, REPLICA_CPU, build  # noqa: E402

PORT = int(os.getenv("RAY_SERVE_PORT", "8100"))
URL = f"http://127.0.0.1:{PORT}/v1/models/eta:predict"
N_CUSTOMERS = 1000
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


def deploy(weight):
    serve.run(build(weight=weight), name="eta", route_prefix="/")
    for _ in range(60):                                   # wait until HTTP answers
        try:
            if requests.get(f"http://127.0.0.1:{PORT}/healthz", timeout=2).ok:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError("Serve app did not come up")


def ask(customer_id, row, beta=False):
    headers = {"X-Beta": "1"} if beta else {}
    r = requests.post(URL, json={"customer_id": customer_id, "instances": [row]}, headers=headers, timeout=30)
    r.raise_for_status()
    j = r.json()
    assert j["arm"] == j["model_version"], f"arm {j['arm']} answered by model {j['model_version']}"
    return j


def arms_for(ids, row):
    with cf.ThreadPoolExecutor(8) as ex:
        return dict(zip(ids, (j["arm"] for j in ex.map(lambda c: ask(c, row), ids))))


def main():
    t_start = time.time()
    row = pd.read_csv(os.path.join(ROOT, "data", "eta_sample.csv")).iloc[0].to_dict()
    ids = [f"cust-{i:05d}" for i in range(N_CUSTOMERS)]

    ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
    serve.start(http_options={"host": "127.0.0.1", "port": PORT})
    log(f"Ray cluster: {ray.cluster_resources().get('CPU')} CPUs")
    log(f"Replica CPU reservation: {REPLICA_CPU}  -> router 1x + prod 2x + candidate max 3x "
        f"= {REPLICA_CPU * 6:.2f} CPU (<= 2)")
    log(f"Candidate autoscaling_config: {CANDIDATE_AUTOSCALING}")

    # ---------------- (a) share
    deploy(0.2)
    st = serve.status().applications["eta"].deployments
    log("Deployments: " + ", ".join(f"{k}={v.status.value}" for k, v in st.items()))
    first = arms_for(ids, row)
    share = sum(a == "v2" for a in first.values()) / N_CUSTOMERS
    log(f"\n(a) weight=0.2: {sum(a == 'v2' for a in first.values())}/{N_CUSTOMERS} customers on v2 "
        f"-> share = {share:.3f}")
    assert abs(share - 0.2) <= 0.04, "share outside 0.2 +- 0.04"
    log("    PASS: within 0.2 +- 0.04")

    # ---------------- (b) stickiness on a second call
    sample = ids[:200]
    second = arms_for(sample, row)
    changed = [c for c in sample if second[c] != first[c]]
    log(f"\n(b) second call for 200 customers: {len(changed)} changed arm "
        f"({sum(second[c] == 'v2' for c in sample)} of them on v2)")
    assert not changed
    log("    PASS: all 200 got the same arm")

    # ---------------- (c) after redeploying the identical app
    serve.delete("eta")
    time.sleep(1)
    deploy(0.2)
    third = arms_for(sample, row)
    changed = [c for c in sample if third[c] != first[c]]
    log(f"\n(c) after serve.delete + identical redeploy: {len(changed)} of 200 changed arm")
    assert not changed
    log("    PASS: stickiness survives a redeploy (hash is not process-dependent)")

    # ---------------- (d) raise the weight 0.2 -> 0.5
    deploy(0.5)                                            # in-place update of the router's weight
    after = arms_for(ids, row)
    was_cand = [c for c in ids if first[c] == "v2"]
    moved_back = [c for c in was_cand if after[c] != "v2"]
    newly = [c for c in ids if first[c] == "v1" and after[c] == "v2"]
    share50 = sum(a == "v2" for a in after.values()) / N_CUSTOMERS
    log(f"\n(d) weight=0.5: share = {share50:.3f}; of {len(was_cand)} customers on v2 before, "
        f"{len(moved_back)} moved back to v1; {len(newly)} moved v1 -> v2")
    assert not moved_back
    log("    PASS: no candidate customer moved back to prod")

    # ---------------- (e) header override
    prod_customers = [c for c in ids if after[c] == "v1"][:50]
    with cf.ThreadPoolExecutor(8) as ex:
        forced = list(ex.map(lambda c: ask(c, row, beta=True)["arm"], prod_customers))
    log(f"\n(e) X-Beta: 1 on 50 requests from customers normally on v1 -> "
        f"{forced.count('v2')}/50 answered by v2")
    assert forced.count("v2") == 50
    normal = ask(prod_customers[0], row)["arm"]
    log(f"    same customer without the header -> {normal}")
    assert normal == "v1"
    log("    PASS: header override works and does not change the customer's normal arm")

    replicas = serve.status().applications["eta"].deployments
    log("\nFinal deployment status: " + ", ".join(f"{k}={v.status.value}" for k, v in replicas.items()))
    log(f"\nALL 5 CHECKS PASSED  ({time.time() - t_start:.0f} s)")

    serve.shutdown()
    ray.shutdown()
    with open(os.path.join(HERE, "verify_output.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
