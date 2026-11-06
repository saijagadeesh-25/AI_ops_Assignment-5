"""
eta_mlflow.py -- Part B: MLflow registry, multi-criteria promotion gate

Run from the project root:
    export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
    python partB/eta_mlflow.py register        # B1: log v1 + v2, register eta-model, aliases prod/candidate
    python partB/eta_mlflow.py gate            # B2: gate with default thresholds + min_rel_gain=0.60
                                               #     (also writes partB/gate_output.txt)

The pyfunc wrapper + registry alias pattern follows mlflow_register.py / the Lecture 10 MLflow
serving notebook; the gate (slices, latency criterion) is my own.
"""
import json
import os
import sys
import time

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import eta_data  # noqa: E402

MODEL_NAME = "eta-model"
FEATURES = eta_data.FEATURES
RUSH_HOURS = [7, 8, 9, 16, 17, 18, 19]
EPS = 1e-9          # tolerance so values exactly on a threshold count as passing


def _tracking_uri():
    return os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")


# ------------------------------------------------------------------ B1: pyfunc + register
class EtaPyfunc(mlflow.pyfunc.PythonModel):
    """Wraps a {model, feature_columns, version} bundle.
    Output: DataFrame with eta_minutes (1 decimal) and model_version."""

    def load_context(self, context):
        b = joblib.load(context.artifacts["bundle"])
        self.model = b["model"]
        self.features = list(b["feature_columns"])
        self.version = b["version"]

    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[self.features].astype(float)
        preds = np.round(self.model.predict(X).astype(float), 1)
        return pd.DataFrame({"eta_minutes": preds, "model_version": [self.version] * len(preds)})


def _pinned_requirements():
    import joblib as jl
    import sklearn
    return [f"mlflow=={mlflow.__version__}", f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pd.__version__}", f"numpy=={np.__version__}", f"joblib=={jl.__version__}"]


def register(data_dir=None):
    """Log v1 (Ridge) and v2 (GBR) as pyfuncs and register them as eta-model with aliases
    prod -> v1 and candidate -> v2. Re-running starts the registered model from scratch so
    v1 is always version 1 and v2 version 2."""
    data_dir = data_dir or os.path.join(ROOT, "data")
    mlflow.set_tracking_uri(_tracking_uri())
    mlflow.set_experiment("swiftparcel-eta")
    client = MlflowClient()
    try:
        client.delete_registered_model(MODEL_NAME)
    except Exception:
        pass

    # keep the natural dtypes (ints stay int64) so the signature matches eta_data.make_data() output
    example = pd.read_csv(os.path.join(data_dir, "eta_fresh.csv"))[FEATURES].head(5)
    reqs = _pinned_requirements()
    versions = {}
    for tag in ("v1", "v2"):
        bundle_path = os.path.join(data_dir, f"eta_{tag}.joblib")
        wrapper = EtaPyfunc()
        # build the signature from a real prediction so the output schema is exact
        b = joblib.load(bundle_path)
        out = pd.DataFrame({"eta_minutes": np.round(b["model"].predict(example), 1),
                            "model_version": [b["version"]] * len(example)})
        sig = infer_signature(example, out)
        with mlflow.start_run(run_name=f"eta-{tag}") as run:
            mlflow.log_params({"bundle_version": tag, "estimator": type(b["model"]).__name__})
            info = mlflow.pyfunc.log_model(name="model", python_model=wrapper,
                                           artifacts={"bundle": bundle_path},
                                           signature=sig, input_example=example.head(2),
                                           pip_requirements=reqs,
                                           registered_model_name=MODEL_NAME)
        versions[tag] = str(info.registered_model_version)

    client.set_registered_model_alias(MODEL_NAME, "prod", versions["v1"])
    client.set_registered_model_alias(MODEL_NAME, "candidate", versions["v2"])
    table = registry_table()
    print(table.to_string(index=False))
    return table


def registry_table():
    client = MlflowClient(tracking_uri=_tracking_uri())
    rows = []
    for mv in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda m: int(m.version)):
        full = client.get_model_version(MODEL_NAME, mv.version)
        run = client.get_run(mv.run_id)
        rows.append({"name": MODEL_NAME, "version": int(mv.version),
                     "aliases": ", ".join(full.aliases) or "-",
                     "bundle": run.data.params.get("bundle_version"),
                     "estimator": run.data.params.get("estimator"),
                     "run_id": mv.run_id[:8]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ B2: pure decision
def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """Pure function. prod / cand: dicts with mae, mae_rush, mae_rain, p95_ms.
    Promote only if ALL criteria pass. Slice regression is relative to prod
    (cand slice MAE may be at most prod slice MAE * (1 + max_slice_regression))."""
    rel_gain = (prod["mae"] - cand["mae"]) / prod["mae"] if prod["mae"] > 0 else float("-inf")
    rush_reg = (cand["mae_rush"] - prod["mae_rush"]) / prod["mae_rush"] if prod["mae_rush"] > 0 else float("inf")
    rain_reg = (cand["mae_rain"] - prod["mae_rain"]) / prod["mae_rain"] if prod["mae_rain"] > 0 else float("inf")
    criteria = {
        "mae_gain": {"value": round(rel_gain, 4), "threshold": f">= {min_rel_gain}",
                     "pass": rel_gain >= min_rel_gain - EPS},
        "latency_p95": {"value": round(cand["p95_ms"], 3), "threshold": f"<= {max_p95_ms} ms",
                        "pass": cand["p95_ms"] <= max_p95_ms + EPS},
        "slice_rush": {"value": round(rush_reg, 4), "threshold": f"<= {max_slice_regression}",
                       "pass": rush_reg <= max_slice_regression + EPS},
        "slice_rain": {"value": round(rain_reg, 4), "threshold": f"<= {max_slice_regression}",
                       "pass": rain_reg <= max_slice_regression + EPS},
    }
    return {"criteria": criteria, "promote": all(c["pass"] for c in criteria.values())}


# ------------------------------------------------------------------ B2: gate on fresh data
def evaluate(model, data, n_latency=200):
    pred = model.predict(data[FEATURES])["eta_minutes"].to_numpy()
    err = np.abs(pred - data["eta_minutes"].to_numpy())
    rush = data["hour"].isin(RUSH_HOURS).to_numpy()
    rain = (data["rain"] == 1).to_numpy()
    rows = [data[FEATURES].iloc[[i]] for i in range(n_latency)]
    for r in rows[:10]:                      # warm-up
        model.predict(r)
    times = []
    for r in rows:
        t0 = time.perf_counter()
        model.predict(r)
        times.append((time.perf_counter() - t0) * 1000)
    return {"mae": float(err.mean()), "mae_rush": float(err[rush].mean()),
            "mae_rain": float(err[rain].mean()), "p95_ms": float(np.percentile(times, 95)),
            "n_rows": int(len(data)), "n_rush": int(rush.sum()), "n_rain": int(rain.sum())}


def promotion_gate(**thresholds):
    mlflow.set_tracking_uri(_tracking_uri())
    prod = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@prod")
    cand = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@candidate")
    fresh = eta_data.make_data(2000, seed=99)
    m_prod, m_cand = evaluate(prod, fresh), evaluate(cand, fresh)
    result = decide(m_prod, m_cand, **thresholds)
    result["metrics"] = {"prod": {k: round(v, 3) for k, v in m_prod.items()},
                         "candidate": {k: round(v, 3) for k, v in m_cand.items()}}
    result["thresholds"] = thresholds or "defaults"
    return result


def _gate_report():
    lines = ["# Promotion gate output (eta_mlflow.promotion_gate)", "",
             "Registry:", registry_table().to_string(index=False), ""]
    results = {"registry": registry_table().to_dict(orient="records")}
    for key, label, th in [("default", "default thresholds", {}),
                           ("min_rel_gain_0.60", "min_rel_gain=0.60", {"min_rel_gain": 0.60})]:
        res = promotion_gate(**th)
        results[key] = res
        lines += [f"## {label}", json.dumps(res, indent=2), f"=> PROMOTE: {res['promote']}", ""]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(ROOT, "partB", "gate_output.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(ROOT, "partB", "gate_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.chdir(ROOT)
    if cmd in ("register", "all"):
        register()
    if cmd in ("gate", "all"):
        _gate_report()
