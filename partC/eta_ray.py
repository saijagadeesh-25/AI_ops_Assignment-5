"""
eta_ray.py -- Part C: Ray Serve deployment of the ETA model with a STICKY canary

    from eta_ray import build
    serve.run(build(weight=0.1), route_prefix="/")
    POST /v1/models/eta:predict   {"customer_id": "c-42", "instances": [{7 features}, ...]}
         -> {"predictions": [...], "model_version": "v1"|"v2", "served_by": ..., "arm": "v1"|"v2"}
         header  X-Beta: 1  forces the candidate (v2) for that request
    GET  /healthz

Routing: a customer goes to the candidate iff bucket(customer_id) < weight, where bucket() is a
stable SHA-256 hash mapped to [0, 1). So the same customer always gets the same arm (in every replica
and after restarts), about `weight` of CUSTOMERS (not requests) see v2, and raising the weight only
moves customers prod -> candidate, never back.

CPU budget (fits on 2 CPUs): router 1 x 0.25 + prod 2 x 0.25 + candidate max 3 x 0.25 = 1.5 CPU.
Deployment/handle/ingress pattern adapted from the Lecture 10 Ray Serve notebook (canary router);
the hash-based sticky routing and header override are mine.
"""
import hashlib
import os
import sys
import time
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Header
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ray import serve
from ray.serve.handle import DeploymentHandle

# Ray worker processes may not have this folder on their path (e.g. when the app is imported from
# somewhere else), so ship this module's classes to the workers by value instead of by import name.
import ray.cloudpickle as _cp  # noqa: E402
_cp.register_pickle_by_value(sys.modules[__name__])

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _bundle_path(env, name):
    # env var first, then <project>/data/, then data/ in the current folder
    if os.getenv(env):
        return os.path.abspath(os.getenv(env))
    here = os.path.join(ROOT, "data", name)
    return here if os.path.exists(here) else os.path.abspath(os.path.join("data", name))


V1_PATH = _bundle_path("ETA_V1", "eta_v1.joblib")
V2_PATH = _bundle_path("ETA_V2", "eta_v2.joblib")

REPLICA_CPU = 0.25
SALT = "swiftparcel-eta-canary-v1"   # change the salt only if you want to reshuffle all customers

# autoscaling for the candidate (justified in REPORT.md, C3)
CANDIDATE_AUTOSCALING = {
    "min_replicas": 1,
    "initial_replicas": 1,
    "max_replicas": 3,
    "target_ongoing_requests": 2,
    "metrics_interval_s": 2,        # replicas report load every 2 s (default 10 s)
    "look_back_period_s": 10,       # average load over the last 10 s (default 30 s)
    "upscale_delay_s": 5,
    "downscale_delay_s": 30,
}


def bucket(customer_id: str) -> float:
    """Stable hash of the customer id -> float in [0, 1). Same answer in every process."""
    h = hashlib.sha256(f"{SALT}:{customer_id}".encode("utf-8")).hexdigest()
    return int(h[:15], 16) / float(16 ** 15)


def choose_arm(customer_id: str, weight: float, beta: bool = False) -> str:
    if beta:
        return "v2"
    return "v2" if bucket(customer_id) < weight else "v1"


# ------------------------------------------------------------------ request schema (same rules as Part A)
class Delivery(BaseModel):
    model_config = ConfigDict(extra="ignore")
    distance_km: float = Field(ge=0.1, le=500)
    n_stops: int = Field(ge=1, le=60)
    hour: int = Field(ge=0, le=23)
    weekday: int = Field(ge=0, le=6)
    traffic_index: float = Field(ge=0, le=1)
    rain: int = Field(ge=0, le=1)
    weight_kg: float = Field(gt=0, le=1000)

    @model_validator(mode="after")
    def feasible(self):
        if self.distance_km > 150 and self.n_stops > 20:
            raise ValueError("infeasible delivery: distance_km > 150 together with n_stops > 20")
        return self


class RoutedRequest(BaseModel):
    customer_id: str = Field(min_length=1)
    instances: List[Delivery] = Field(min_length=1, max_length=500)


# ------------------------------------------------------------------ model deployment
@serve.deployment(ray_actor_options={"num_cpus": REPLICA_CPU})
class EtaModel:
    def __init__(self, bundle_path: str, extra_work_ms: float = 0.0):
        b = joblib.load(bundle_path)            # loaded once per replica
        self.model = b["model"]
        self.features = list(b["feature_columns"])
        self.version = b["version"]
        self.extra_work_ms = float(extra_work_ms)
        try:
            self.replica = serve.get_replica_context().replica_id.unique_id
        except Exception:
            self.replica = f"pid-{os.getpid()}"

    def predict(self, instances: List[dict]) -> dict:
        df = pd.DataFrame(instances)[self.features]
        preds = [round(float(p), 1) for p in self.model.predict(df)]
        if self.extra_work_ms > 0:              # simulate a heavier model (used to exercise autoscaling)
            time.sleep(self.extra_work_ms / 1000)
        return {"predictions": preds, "model_version": self.version, "served_by": self.replica}


# ------------------------------------------------------------------ router / ingress
app = FastAPI(title="SwiftParcel ETA - Ray Serve sticky canary")


@serve.deployment(ray_actor_options={"num_cpus": REPLICA_CPU})
@serve.ingress(app)
class Router:
    def __init__(self, prod: DeploymentHandle, candidate: DeploymentHandle, weight: float = 0.1):
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be between 0 and 1")
        self.prod = prod
        self.candidate = candidate
        self.weight = float(weight)

    @app.post("/v1/models/eta:predict")
    async def predict(self, req: RoutedRequest, x_beta: Optional[str] = Header(default=None, alias="X-Beta")):
        arm = choose_arm(req.customer_id, self.weight, beta=(x_beta == "1"))
        handle = self.candidate if arm == "v2" else self.prod
        out = await handle.predict.remote([d.model_dump() for d in req.instances])
        return {**out, "arm": arm}

    @app.get("/healthz")
    async def healthz(self):
        return {"status": "ok", "weight": self.weight}

    @app.get("/v1/models/eta")
    async def info(self):
        return {"weight": self.weight, "arms": {"v1": "prod", "v2": "candidate"}}


def build(weight=0.1, extra_work_ms=0.0):
    """Returns the Serve application (bind it with serve.run(build(...)))."""
    prod = EtaModel.options(name="EtaProd", num_replicas=2,
                            ray_actor_options={"num_cpus": REPLICA_CPU}).bind(V1_PATH, extra_work_ms)
    cand = EtaModel.options(name="EtaCandidate", autoscaling_config=dict(CANDIDATE_AUTOSCALING),
                            ray_actor_options={"num_cpus": REPLICA_CPU}).bind(V2_PATH, extra_work_ms)
    return Router.bind(prod, cand, weight)


# also usable from the CLI:  serve run eta_ray:application --app-dir partC
application = build()
