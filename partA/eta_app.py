"""
eta_app.py -- Part A: SwiftParcel ETA model served over REST (FastAPI)

Run from the project root:
    ETA_MODEL=data/eta_v1.joblib uvicorn eta_app:app --app-dir partA --port 8000

Endpoints
    POST /v1/models/eta:predict   {"instances": [{7 features}, ...]}  -> predictions in minutes
    GET  /healthz                 liveness / readiness
    GET  /metrics                 Prometheus text format

Structure (validation in pydantic, X-Request-ID in a middleware, own metrics registry) follows
the idea of rest_app.py from the Lecture 10 REST serving notebook, adapted to a regression model.
"""
import os
import time
import uuid
from pathlib import Path
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client import disable_created_metrics

disable_created_metrics()   # keep /metrics short: no *_created series
from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------- model (loaded once)
MODEL_PATH = os.getenv("ETA_MODEL", "data/eta_v1.joblib")


def _resolve(path):
    p = Path(path)
    if p.exists():
        return p
    # also allow running from inside partA/ (data/ lives in the project root)
    alt = Path(__file__).resolve().parent.parent / path
    return alt if alt.exists() else p


bundle = joblib.load(_resolve(MODEL_PATH))
model = bundle["model"]
FEATURES = list(bundle["feature_columns"])
MODEL_VERSION = bundle["version"]

# ---------------------------------------------------------------- metrics
registry = CollectorRegistry()
REQUESTS = Counter("eta_requests", "Requests handled, by path and HTTP status",
                   ["path", "status"], registry=registry)
LATENCY = Histogram("eta_request_latency_seconds", "End-to-end request latency (all paths except /metrics)",
                    registry=registry,
                    buckets=(0.001, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56))
KNOWN_PATHS = {"/v1/models/eta:predict", "/healthz", "/v1/models/eta"}


# ---------------------------------------------------------------- request / response schema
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


class PredictRequest(BaseModel):
    instances: List[Delivery] = Field(min_length=1, max_length=500)


# ---------------------------------------------------------------- app
app = FastAPI(title="SwiftParcel ETA service", version="1.0")


def _rid(request: Request) -> str:
    return getattr(request.state, "request_id", None) or str(uuid.uuid4())


@app.middleware("http")
async def request_id_and_metrics(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = rid
    path = request.url.path
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # anything that slipped past the handlers still gets a generic 500 with the id
        response = JSONResponse(status_code=500,
                                content={"error": "internal_error", "request_id": rid})
    response.headers["X-Request-ID"] = rid
    if path != "/metrics":
        label = path if path in KNOWN_PATHS else "other"
        REQUESTS.labels(path=label, status=str(response.status_code)).inc()
        LATENCY.observe(time.perf_counter() - t0)
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    details = []
    for err in exc.errors():
        loc = [str(x) for x in err.get("loc", ()) if x != "body"]
        details.append({"field": ".".join(loc) or "body", "msg": err.get("msg", "invalid")})
    return JSONResponse(status_code=422, content={"error": "validation_failed",
                                                  "details": details,
                                                  "request_id": _rid(request)})


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": "internal_error",
                                                  "request_id": _rid(request)})


@app.post("/v1/models/eta:predict")
def predict(req: PredictRequest, request: Request):
    rid = _rid(request)
    df = pd.DataFrame([d.model_dump() for d in req.instances])[FEATURES]
    try:
        preds = model.predict(df)
    except Exception:
        # no stack trace / model internals in the body
        return JSONResponse(status_code=500, content={"error": "internal_error", "request_id": rid})
    return {"predictions": [round(float(p), 1) for p in preds],
            "model_version": MODEL_VERSION,
            "request_id": rid}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/v1/models/eta")
def metadata():
    return {"name": "eta", "model_version": MODEL_VERSION, "features": FEATURES}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
