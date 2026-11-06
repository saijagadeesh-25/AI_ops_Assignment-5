"""
test_gate.py -- tests for the pure decide() function (synthetic numbers, no MLflow needed)
Run from the project root:  pytest partB -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from eta_mlflow import decide  # noqa: E402

PROD = {"mae": 10.0, "mae_rush": 20.0, "mae_rain": 12.0, "p95_ms": 3.0}


def cand(**changes):
    # a clearly better candidate by default; each test changes one thing
    c = {"mae": 8.0, "mae_rush": 18.0, "mae_rain": 11.0, "p95_ms": 4.0}
    c.update(changes)
    return c


def test_clear_improvement_is_promoted():
    out = decide(PROD, cand())
    assert out["promote"] is True
    assert set(out["criteria"]) == {"mae_gain", "latency_p95", "slice_rush", "slice_rain"}
    assert all(c["pass"] for c in out["criteria"].values())


def test_returns_only_criteria_and_promote():
    out = decide(PROD, cand())
    assert set(out) == {"criteria", "promote"}


# ---- overall MAE gain (default 3 %)
def test_mae_gain_exactly_at_threshold_passes():
    out = decide(PROD, cand(mae=9.7))            # gain = 3.0 %
    assert out["criteria"]["mae_gain"]["pass"] and out["promote"]


def test_mae_gain_just_below_threshold_fails():
    out = decide(PROD, cand(mae=9.71))           # gain = 2.9 %
    assert not out["criteria"]["mae_gain"]["pass"]
    assert out["promote"] is False


def test_worse_candidate_is_rejected():
    out = decide(PROD, cand(mae=10.5))
    assert out["criteria"]["mae_gain"]["value"] < 0
    assert out["promote"] is False


# ---- latency (default 10 ms)
def test_latency_just_inside_and_just_outside():
    assert decide(PROD, cand(p95_ms=10.0))["criteria"]["latency_p95"]["pass"]
    out = decide(PROD, cand(p95_ms=10.01))
    assert not out["criteria"]["latency_p95"]["pass"]
    assert out["promote"] is False


# ---- slices (default: at most 5 % worse than prod)
def test_rush_slice_regression_blocks_even_with_big_overall_gain():
    # overall MAE 30 % better, but rush hour is 6 % worse -> must not promote
    out = decide(PROD, cand(mae=7.0, mae_rush=21.2))
    assert out["criteria"]["mae_gain"]["pass"]
    assert not out["criteria"]["slice_rush"]["pass"]
    assert out["promote"] is False


def test_rush_slice_regression_at_boundary_passes():
    out = decide(PROD, cand(mae_rush=21.0))      # exactly 5 % worse -> allowed
    assert out["criteria"]["slice_rush"]["pass"] and out["promote"]


def test_rain_slice_just_inside_and_just_outside():
    assert decide(PROD, cand(mae_rain=12.6))["criteria"]["slice_rain"]["pass"]        # +5.0 %
    out = decide(PROD, cand(mae_rain=12.61))                                          # +5.08 %
    assert not out["criteria"]["slice_rain"]["pass"]
    assert out["promote"] is False


# ---- thresholds are actually used
def test_custom_thresholds():
    c = cand(mae=8.0, p95_ms=12.0)                                # 20 % gain, 12 ms
    assert decide(PROD, c)["promote"] is False                    # 12 ms > default 10 ms
    assert decide(PROD, c, max_p95_ms=15)["promote"] is True
    assert decide(PROD, c, max_p95_ms=15, min_rel_gain=0.25)["promote"] is False
    assert decide(PROD, cand(mae_rush=22.0), max_slice_regression=0.10)["promote"] is True


def test_decide_is_pure():
    p, c = dict(PROD), cand()
    first = decide(p, c)
    assert p == PROD and c == cand()                              # inputs not modified
    assert decide(p, c) == first                                  # same input -> same output
