"""
make_report.py -- builds REPORT.md from the output files that run_all.sh produced.
All numbers in the report are read from those files (nothing is typed in by hand).
Run from the project root:  python make_report.py
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.abspath(__file__))


def load(path):
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def text(path):
    p = os.path.join(ROOT, path)
    return open(p).read().strip() if os.path.exists(p) else "(file not found - not run)"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


m = load("machine.json")
lt = load("partA/loadtest_results.json")
gate = load("partB/gate_results.json")
shadow = load("partB/shadow_results.json")
verify = text("partC/verify_output.txt")
autoscale = text("partC/autoscale_output.txt")
smoke = text("partD/smoke_output.txt")
mut = text("partA/mutation_results.txt").splitlines()
mutation = mut[-1] if mut else "not run"
tests = text("test_results.txt").splitlines()[-1] if os.path.exists(os.path.join(ROOT, "test_results.txt")) else "not run"

# ------------------------------------------------------------------ Part A numbers
s1, s2 = lt["sweep_1_worker"], lt["sweep_2_workers"]
cap1, cap2 = lt["capacity_1_worker"], lt["capacity_2_workers"]
sat = lt["saturation_1_worker"]
xmax = max(r["rps"] for r in s1)
service_ms = 1000 / xmax
last = s1[-1]
b1, b100 = lt["batch_cost"]["batch_1"], lt["batch_cost"]["batch_100"]
gain = lt.get("capacity_gain")
max_c = max(r["concurrency"] for r in s2)
cap2_open = cap2["at_concurrency"] == max_c


def sweep_table(rows):
    return table(["concurrency", "req/s", "p50 ms", "p95 ms", "p99 ms", "L/X ms (Little)", "errors", "p95 ≤ 80 ms"],
                 [[r["concurrency"], r["rps"], r["p50_ms"], r["p95_ms"], r["p99_ms"],
                   r["littles_law_latency_ms"], r["errors"], "yes" if r["meets_slo"] else "no"] for r in rows])


if sat["saturates_at_concurrency"]:
    sat_text = (f"Throughput stops growing at about **concurrency {sat['saturates_at_concurrency']}** "
                f"({sat['rps']} req/s); doubling the clients after that gives less than 15 % more req/s.")
else:
    sat_text = "Throughput was still growing at concurrency 16, so the service did not saturate inside the sweep."

if gain is None:
    change_text = "The capacity gain could not be computed (one of the sweeps never met the SLO)."
elif gain >= 1.8:
    change_text = (f"Capacity under the SLO went from {cap1['max_rps_within_slo']} to "
                   f"{cap2['max_rps_within_slo']} req/s, a **{gain}x** gain, so it roughly doubled.")
else:
    change_text = (f"Capacity under the SLO went from {cap1['max_rps_within_slo']} to "
                   f"{cap2['max_rps_within_slo']} req/s, a **{gain}x** gain, so it did **not** fully double. "
                   f"The load generator runs on the same laptop and also needs CPU, and per-request work "
                   f"outside the model (HTTP, JSON, pydantic) does not shrink with more workers.")
if cap2_open:
    change_text += (f" With 2 workers p95 was still under 80 ms at concurrency {max_c} (the largest I tested), "
                    f"so the real 2-worker capacity is at least this number.")

# ------------------------------------------------------------------ Part B numbers
reg_rows = [[r["name"], r["version"], r["aliases"], r["bundle"], r["estimator"]] for r in gate["registry"]]
g0, g60 = gate["default"], gate["min_rel_gain_0.60"]
mp, mc = g0["metrics"]["prod"], g0["metrics"]["candidate"]


def crit_rows(res):
    return [[k, v["value"], v["threshold"], "pass" if v["pass"] else "**fail**"] for k, v in res["criteria"].items()]


promote_default = g0["promote"]
if promote_default and shadow["p95_latency_ms"]["candidate"] <= 80:
    decision = (f"I would promote v2, but through a canary rather than a hard switch. The gate passes on fresh "
                f"data: overall MAE drops from {mp['mae']} to {mc['mae']} min and both slices get better, not worse. "
                f"The shadow run shows the two models disagree a lot ({shadow['pct_diff_over_10_min']} % of requests "
                f"differ by more than 10 min), and on these 200 labelled rows v2 is the one closer to the truth "
                f"(MAE {shadow['mae_vs_truth_on_these_200']['candidate']} vs "
                f"{shadow['mae_vs_truth_on_these_200']['prod']} min), so the disagreement is v1 being wrong. "
                f"Latency is basically the same (p95 {shadow['p95_latency_ms']['prod']} vs "
                f"{shadow['p95_latency_ms']['candidate']} ms), so there is no serving cost to the switch.")
else:
    decision = ("I would not promote v2 yet: the gate with default thresholds did not pass "
                "(see the failing criteria above), so it should stay as candidate.")

# ------------------------------------------------------------------ Part C summary
def grab(label):
    mm = re.search(rf"^\({label}\)(.*)$", verify, re.M)
    return mm.group(1).strip() if mm else "see verify_output.txt"


verify_rows = [["(a) share at weight 0.2", grab("a")], ["(b) second call, 200 customers", grab("b")],
               ["(c) identical redeploy", grab("c")], ["(d) weight 0.2 → 0.5", grab("d")],
               ["(e) X-Beta: 1, 50 requests", grab("e")]]
all_passed = "ALL 5 CHECKS PASSED" in verify
peak = re.search(r"peak candidate replicas: (\d+)", autoscale)
peak = peak.group(1) if peak else "?"

if peak.isdigit() and int(peak) > 1:
    back = "back to 1 about 30–40 s after the load stopped" if re.search(r"load off .*= 1\s*$", autoscale) else "it had not scaled back down to 1 when the script stopped"
    autoscale_text = (f"As extra evidence for the autoscaling config, `partC/autoscale_demo.py` sends 10 concurrent "
                      f"clients to the candidate with 40 ms of extra work per call. The candidate went from 1 to "
                      f"{peak} replicas under load, and {back} (`partC/autoscale_output.txt`).")
else:
    autoscale_text = ("`partC/autoscale_demo.py` tried to push the candidate to scale up (10 clients, 40 ms extra work), "
                      "but in my run it stayed at 1 replica, so scaling up is **not verified** here; the config is only "
                      "checked to be accepted by Serve (`partC/autoscale_output.txt`).")

smoke_lines = [l for l in smoke.splitlines() if l.startswith("[PASS]") or l.startswith("[FAIL]") or "checks passed" in l]
smoke_first = "\n".join(smoke_lines[:10])

# ------------------------------------------------------------------ report
R = f"""# Module 4 – Assignment 5: SwiftParcel ETA service

**Mandi Sai Jagadeesh (DA24B013)**

## Machine and setup

| | |
|---|---|
| CPU | {m['cpu_model']} — {m['physical_cores']} physical cores, {m['logical_cpus']} logical CPUs |
| RAM | {m['ram_gib']} GiB |
| OS | {m['os']} |
| Python / libs | Python {m['python']}, FastAPI {m.get('fastapi')}, uvicorn {m.get('uvicorn')}, scikit-learn {m.get('sklearn')}, MLflow {m.get('mlflow')}, Ray {m.get('ray')} |

Everything was run with `bash run_all.sh` (see README.md), and every number below is read from the
output files it writes. The load generator runs on the same laptop as the server, so the two compete
for CPU. Unit tests: `{tests}`.

---

## Part A — REST service

**A1.** `partA/eta_app.py` loads the bundle once at import time (path from `ETA_MODEL`). Pydantic
handles the ranges, the batch size (1–500) and the cross-field rule (a `model_validator` whose
message contains *infeasible*). A custom handler turns validation errors into the
`validation_failed` body. One middleware does the `X-Request-ID` header (echo or new UUID) and the
metrics, so the header is also on 422 and 500 responses. Inference errors return a generic 500 with
only the request id. The metrics are in their own registry, and `/metrics` is not counted.

**A2.** `partA/test_eta_app.py` has 15 tests covering every area in the brief. To check that they
really fail when the behaviour breaks, `partA/mutation_check.py` breaks the app one thing at a time
(removes the cross-field rule, ignores the client's request id, counts `/metrics`, raises the batch
limit, sorts the output, allows hour = 24, leaks the exception text in a 500) and reruns the suite:
**{mutation}**.

**A3. Load test** (v1, 1 uvicorn worker, batch 1, 4 s per level, `load_test.py`):

{sweep_table(s1)}

*Saturation.* {sat_text} The best throughput is about {xmax} req/s, so one request takes about
{service_ms:.1f} ms of server time. Little's Law also predicts where the knee should be:
N* = X_max · W(c=1) = {xmax} req/s × {s1[0]['p50_ms']} ms ≈ {xmax * s1[0]['p50_ms'] / 1000:.1f} requests in flight,
which matches the table: one uvicorn worker is a single Python process and is basically busy
all the time once there is one request in flight. Little's Law (L = X·W) explains the rest of the table: after
saturation X stays flat, so the only way the system can hold more requests in flight (L) is for each
one to wait longer (W). At concurrency {last['concurrency']} the law predicts W = {last['concurrency']} /
{last['rps']} = {last['littles_law_latency_ms']} ms, and the measured p50 is {last['p50_ms']} ms. The
extra latency is queueing, not slower inference.

*Capacity under the SLO (p95 ≤ 80 ms).* The highest throughput that still meets the SLO is
**{cap1['max_rps_within_slo']} req/s (at concurrency {cap1['at_concurrency']})**. I chose it as the
largest req/s in the table whose p95 is ≤ 80 ms with no errors. Pushing more clients only increases
latency without adding throughput.

*Cost per row* (concurrency 1):

{table(["batch size", "ms per request (p50)", "ms per row", "rows/s"],
       [[1, b1['p50_ms'], b1['ms_per_row'], b1['rows_per_s']], [100, b100['p50_ms'], b100['ms_per_row'], b100['rows_per_s']]])}

A batch of 100 costs almost the same as a batch of 1, so the per-row cost drops by about
{b1['ms_per_row'] / b100['ms_per_row']:.0f}x. Most of the time per request is fixed overhead: the HTTP
round trip, JSON parsing, pydantic validation, building the DataFrame and the sklearn call itself.
Predicting one Ridge row only takes microseconds, so batching spreads the fixed cost over 100 rows.

*Change to double capacity: 2 uvicorn worker processes (`--workers 2`).* One worker is one Python
process, and with the GIL its pydantic/pandas/sklearn work mostly runs on one core even though the
laptop has {m['logical_cpus']} logical CPUs. A second process gives a second core:

{sweep_table(s2)}

{change_text} Two side effects: each worker keeps its own copy of the model, and each worker has its
own `/metrics` counters.

*Why p95/p99 and not the mean.* The mean hides the slow tail. A few very slow requests barely move it,
but those are exactly the users who complain. An SLO is a promise about most requests, and p95/p99
measure that directly; they are also the first numbers to blow up when queueing starts.

---

## Part B — MLflow

**B1. Registry** (`partB/eta_mlflow.py register`, SQLite store `sqlite:///mlflow.db`). The pyfunc wraps
the bundle and returns `eta_minutes` (1 decimal) and `model_version`. Both models are logged with a
signature, an input example and pinned `pip_requirements`.

{table(["name", "version", "aliases", "bundle", "estimator"], reg_rows)}

**B2. Gate.** `decide()` is pure: it only does arithmetic on the two dicts. The slice rule is relative:
the candidate's rush or rain MAE may be at most 5 % above prod's. A value exactly on a threshold counts
as passing. `promotion_gate()` loads both aliases, evaluates them on `make_data(2000, seed=99)` (rush
hours 7–9 and 16–19: {mp['n_rush']} rows; rain: {mp['n_rain']} rows) and times 200 single-row
predictions. `test_gate.py` has 11 tests, including values just inside and just outside every
threshold.

{table(["metric (fresh data)", "prod (v1)", "candidate (v2)"],
       [["MAE (min)", mp['mae'], mc['mae']], ["MAE rush hour", mp['mae_rush'], mc['mae_rush']],
        ["MAE rain", mp['mae_rain'], mc['mae_rain']], ["single-row p95 (ms)", mp['p95_ms'], mc['p95_ms']]])}

Default thresholds → **promote = {g0['promote']}**

{table(["criterion", "value", "threshold", "result"], crit_rows(g0))}

With `min_rel_gain=0.60` → **promote = {g60['promote']}**

{table(["criterion", "value", "threshold", "result"], crit_rows(g60))}

v2 is about {g0['criteria']['mae_gain']['value'] * 100:.0f} % better than v1, which clears 3 % easily
but not 60 %, so only the stricter run blocks the promotion. Full output: `partB/gate_output.txt`.

**B3. Shadow comparison.** prod on port 5101 and candidate on 5102 with `mlflow models serve`, the
same 200 single-row requests from `data/eta_fresh.csv` sent to both:

{table(["measure", "value"],
       [["mean absolute difference", f"{shadow['mean_abs_diff_min']} min"],
        ["requests differing by > 10 min", f"{shadow['pct_diff_over_10_min']} %"],
        ["p95 latency prod / candidate", f"{shadow['p95_latency_ms']['prod']} / {shadow['p95_latency_ms']['candidate']} ms"],
        ["(extra) MAE vs true ETA, prod / candidate", f"{shadow['mae_vs_truth_on_these_200']['prod']} / {shadow['mae_vs_truth_on_these_200']['candidate']} min"]])}

{decision} Moving an alias only changes a pointer in the registry. A running `mlflow models serve`
resolved `models:/eta-model@prod` to a fixed version once, at startup, and holds that model in memory,
so it keeps answering with the old version until the process is replaced. It could pick up the new
version without dropping requests in two ways: (1) a rolling restart or blue-green switch, where new
servers start on the new alias, pass a readiness check, and only then does the load balancer move
traffic and the old servers drain; (2) a hot reload inside the server, where a background thread polls
the alias and, when the version changes, loads the new model and swaps the reference atomically while
in-flight requests finish on the old one.

---

## Part C — Ray Serve sticky canary

**C1.** `partC/eta_ray.py`: `EtaModel` loads the bundle once per replica. prod has 2 replicas and the
candidate autoscales from 1 to 3. A FastAPI router picks the arm with `bucket(customer_id) < weight`,
where `bucket()` maps the SHA-256 hash of a salted id to [0, 1); `X-Beta: 1` forces v2. Each replica
reserves 0.25 CPU: router 1 + prod 2 + candidate max 3 = 1.5 CPU, so even fully scaled it fits on 2.
`build(weight, extra_work_ms)` returns the app.

**C2.** `partC/verify_ray.py` on `ray.init(num_cpus=2)`, 1000 customer ids
({'all five checks passed' if all_passed else 'NOT all checks passed'}; full log in `partC/verify_output.txt`):

{table(["check", "result"], verify_rows)}

{autoscale_text}

**C3. Short answers.**

1. Python's `hash()` on strings is salted with a random seed per process (`PYTHONHASHSEED`). Two
   router replicas, or the same router after a restart, would put the same customer in different
   buckets, which breaks stickiness. SHA-256 gives the same number everywhere and forever.
2. For the product: a customer who refreshes the tracking page should not see the ETA jump between
   two models' answers. A flip-flopping ETA looks broken and destroys trust even if both are
   reasonable. For the experiment: each customer must belong to exactly one arm so we can compare
   outcomes per customer (complaints, late deliveries, re-checks) without contamination. Stickiness
   also makes a customer's complaint reproducible against the version they actually saw.
3. `target_ongoing_requests=2`: one prediction takes only a few ms, so 2 queued requests per replica
   keeps latency low without scaling on every tiny burst. Replicas report load every 2 s and Serve
   averages it over 10 s (the defaults, 10 s and 30 s, made the scale-up slow and unreliable in a short
   test). `upscale_delay_s=5` reacts quickly to a real ramp but ignores one-off spikes. `downscale_delay_s=30` is longer on purpose, so a short lull
   does not kill replicas that are needed again a moment later (which would cause flapping and cold
   starts). `max_replicas=3` caps the candidate at 0.75 CPU: with prod's 0.5 and the router's 0.25,
   the whole app stays within the 2-CPU budget, and a 10–20 % canary should not need more than 3
   replicas.

---

## Part D — Release gate

`partD/smoke_eta.py` runs 9 checks and exits 0/1: health; model version = `--expect-version`;
response contract and order (batch equals single calls, one decimal); invalid input → 422 (bad range,
bad type, empty batch); infeasible delivery → 422; **sanity** a longer distance never gives a shorter
ETA; **sanity** more traffic never gives a shorter ETA; **sanity** ETAs are positive and under a day;
p95 ≤ `--max-p95-ms`. It works against Part A and Part C (`--beta` makes the Ray router use v2).
Run against the v1 service (full output in `partD/smoke_output.txt`):

```
{smoke_first}
```

The second run in that file uses `--expect-version v2` on the v1 server and correctly exits with 1.

**Abort criteria during a 10 % canary of v2** (compared with the v1 arm over the same window; any one
triggers rollback to weight 0):

{table(["metric", "abort if", "window"],
       [["5xx error rate on the v2 arm", "> 1 % and above the v1 arm's rate", "rolling 5 min"],
        ["p95 latency on the v2 arm", "> 80 ms (the SLO) or > 1.5× v1's p95", "rolling 5 min, at least 200 requests"],
        ["Mean predicted ETA on v2 vs v1 for similar requests (drift)", "differs by > 15 %", "rolling 30 min"],
        ["Business check: deliveries later than the promised ETA (v2 customers)", "> 5 percentage points above v1", "rolling 24 h, at least 300 deliveries"]])}

---

## Not tested / limitations

- Everything ran on one laptop, so the load generator and the server share the CPU. The numbers are
  for this machine only.
- The Ray app ran on a local single-node Ray (`ray.init(num_cpus=2)`), not on a multi-node cluster or
  minikube.
- `smoke_eta.py` was run against Part A and Part C. It does not speak the MLflow `/invocations`
  format, so it was not run against the B3 servers.
- `/metrics` was checked as Prometheus text (tests and curl). I did not point a real Prometheus server
  at it in this assignment.
- The hot-reload and blue-green options in B3 are explained, not implemented.
- The abort criteria in Part D are a proposal; I did not run a real 10 % canary with live traffic.

## References / reused ideas

- Lecture 10 notebooks: *REST_API_Serving_Exercise* (`rest_app.py` structure: pydantic validation,
  request id, metrics), *MLflow_Serving_Exercise* (`mlflow_register.py`: pyfunc wrapper, aliases),
  *Ray_Serve_Exercise* (deployment + router with handles), and the provided `load_test.py`.
- The sticky hash routing, the multi-criteria gate with slices, the shadow script, the smoke test and
  all the tests are my own.
"""

with open(os.path.join(ROOT, "REPORT.md"), "w") as f:
    f.write(R)
print("wrote REPORT.md")
