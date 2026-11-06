"""
test_eta_app.py -- pytest suite for Part A (run from the project root:  pytest partA -q)
"""
import os
import sys
import uuid

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(__file__))
import eta_app  # noqa: E402

URL = "/v1/models/eta:predict"
GOOD = {"distance_km": 12.5, "n_stops": 4, "hour": 10, "weekday": 2,
        "traffic_index": 0.3, "rain": 0, "weight_kg": 5.0}


@pytest.fixture
def client():
    # raise_server_exceptions=False so a 500 comes back as a response like it would in production
    return TestClient(eta_app.app, raise_server_exceptions=False)


def row(**changes):
    r = dict(GOOD)
    r.update(changes)
    return r


# ---------------- valid requests
def test_valid_single_request(client):
    r = client.post(URL, json={"instances": [GOOD]})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"predictions", "model_version", "request_id"}
    assert len(body["predictions"]) == 1
    p = body["predictions"][0]
    assert isinstance(p, float) and round(p, 1) == p      # one decimal
    assert body["model_version"] == eta_app.MODEL_VERSION


def test_batch_order_preserved(client):
    rows = [row(distance_km=d) for d in (2.0, 150.0, 30.0, 0.5, 90.0)]
    batch = client.post(URL, json={"instances": rows}).json()["predictions"]
    one_by_one = [client.post(URL, json={"instances": [r]}).json()["predictions"][0] for r in rows]
    assert batch == one_by_one
    # and the order is not accidentally sorted
    assert batch != sorted(batch)


# ---------------- invalid input (different kinds)
def test_out_of_range_value(client):
    r = client.post(URL, json={"instances": [row(hour=24)]})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_failed"
    assert any("hour" in d["field"] for d in body["details"])
    assert "request_id" in body


def test_missing_field(client):
    bad = dict(GOOD)
    del bad["traffic_index"]
    r = client.post(URL, json={"instances": [bad]})
    assert r.status_code == 422
    assert any("traffic_index" in d["field"] for d in r.json()["details"])


def test_wrong_type(client):
    r = client.post(URL, json={"instances": [row(n_stops="many")]})
    assert r.status_code == 422
    assert any("n_stops" in d["field"] for d in r.json()["details"])


def test_rain_must_be_0_or_1_and_weight_positive(client):
    assert client.post(URL, json={"instances": [row(rain=2)]}).status_code == 422
    assert client.post(URL, json={"instances": [row(weight_kg=0)]}).status_code == 422
    assert client.post(URL, json={"instances": [row(weight_kg=1000)]}).status_code == 200


def test_malformed_json(client):
    r = client.post(URL, content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_failed"


# ---------------- cross-field rule
def test_cross_field_infeasible(client):
    r = client.post(URL, json={"instances": [row(distance_km=151, n_stops=21)]})
    assert r.status_code == 422
    assert "infeasible" in r.text
    # each condition alone is still allowed
    assert client.post(URL, json={"instances": [row(distance_km=151, n_stops=20)]}).status_code == 200
    assert client.post(URL, json={"instances": [row(distance_km=150, n_stops=21)]}).status_code == 200


# ---------------- batch size limits
def test_batch_size_limits(client):
    assert client.post(URL, json={"instances": []}).status_code == 422
    assert client.post(URL, json={"instances": [GOOD] * 501}).status_code == 422
    ok = client.post(URL, json={"instances": [GOOD] * 500})
    assert ok.status_code == 200 and len(ok.json()["predictions"]) == 500


# ---------------- X-Request-ID
def test_request_id_echoed(client):
    r = client.post(URL, json={"instances": [GOOD]}, headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    assert r.json()["request_id"] == "abc-123"


def test_request_id_generated_on_success_and_error(client):
    ok = client.post(URL, json={"instances": [GOOD]})
    rid = ok.headers["X-Request-ID"]
    uuid.UUID(rid)                                    # valid UUID
    assert ok.json()["request_id"] == rid

    err = client.post(URL, json={"instances": [row(hour=-1)]})
    assert err.status_code == 422
    uuid.UUID(err.headers["X-Request-ID"])
    assert err.json()["request_id"] == err.headers["X-Request-ID"]
    assert err.headers["X-Request-ID"] != rid

    echoed = client.post(URL, json={"instances": []}, headers={"X-Request-ID": "err-77"})
    assert echoed.headers["X-Request-ID"] == "err-77" and echoed.json()["request_id"] == "err-77"


# ---------------- metrics
def test_metrics_output(client):
    client.post(URL, json={"instances": [GOOD]})
    client.post(URL, json={"instances": [row(hour=99)]})
    text = client.get("/metrics").text
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="200"}' in text
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="422"}' in text
    assert 'eta_request_latency_seconds_bucket{le="+Inf"}' in text
    assert text.count("eta_request_latency_seconds_bucket") >= 5
    assert "eta_request_latency_seconds_sum" in text
    assert "eta_request_latency_seconds_count" in text


def _total_requests(text):
    return sum(float(l.rsplit(" ", 1)[1]) for l in text.splitlines()
               if l.startswith("eta_requests_total{"))


def _latency_count(text):
    return float(next(l for l in text.splitlines()
                      if l.startswith("eta_request_latency_seconds_count")).rsplit(" ", 1)[1])


def test_metrics_endpoint_not_counted(client):
    client.post(URL, json={"instances": [GOOD]})
    before = client.get("/metrics").text
    for _ in range(3):
        client.get("/metrics")
    after = client.get("/metrics").text
    assert _total_requests(after) == _total_requests(before)
    assert _latency_count(after) == _latency_count(before)
    assert 'path="/metrics"' not in after


# ---------------- healthz and generic 500
def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": eta_app.MODEL_VERSION}


def test_generic_500_when_model_raises(client, monkeypatch):
    class Broken:
        def predict(self, X):
            raise RuntimeError("secret internal detail: weights file corrupted")

    monkeypatch.setattr(eta_app, "model", Broken())
    r = client.post(URL, json={"instances": [GOOD]}, headers={"X-Request-ID": "boom-1"})
    assert r.status_code == 500
    assert "secret" not in r.text and "RuntimeError" not in r.text and "Traceback" not in r.text
    assert r.headers["X-Request-ID"] == "boom-1"
    assert r.json()["request_id"] == "boom-1"
