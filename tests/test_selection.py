"""Decisions on paired fold scores and end-to-end tolerance reporting."""

import pytest

from focalbench import Board, Settings, run_session
from focalbench.selection import _choose


def candidate(name, rms, shifts, folds, boxes=0):
    return {
        "eligible": True,
        "label": name,
        "rms_px": rms,
        "region_p95_px": 1.5 * rms,
        "corner_p95_px": [None] * (4 - boxes) + [1.5 * rms] * boxes,
        "corner_shift_px": shifts,
        "folds": [{"rms_px": v} for v in folds],
        "min_corner_boxes": boxes,
    }


@pytest.mark.parametrize("boxes,expected", [(0, "Pinhole"), (4, "Fisheye")])
def test_small_advantage_vs_corner_extrapolation(boxes, expected):
    # Rounded paired inner fold scores from the third ROS left split.
    a = candidate("Pinhole", 0.21612, 6.35, [0.2886, 0.1078, 0.1947, 0.1891], boxes)
    b = candidate("Fisheye", 0.21156, 50.8, [0.2773, 0.1077, 0.1906, 0.1952], boxes)
    winner, review = _choose([a, b], 0.5)
    assert winner["label"] == expected and "tolerance" in review
    if boxes == 0:
        assert not b["eligible"] and "Corner shift" in b["reason"]


def test_stability_cannot_override_large_rms_gap():
    bad = candidate("Pinhole", 25, 0.01, [13, 28, 20, 32])
    best = candidate("Fisheye", 0.53, 1.8, [0.51, 0.55, 0.57, 0.48])
    winner, review = _choose([bad, best], 0.5)
    assert winner is best and review and "held-out RMS" in review
    assert not bad["eligible"] and "RMS" in bad["reason"]


def test_tolerance_precedes_simplicity_in_a_tie():
    a = candidate("Simple", 0.21, 0.2, [0.21] * 4, 4)
    b = candidate("Complex", 0.211, 0.21, [0.211] * 4, 4)
    a["corner_p95_px"][0] = 0.8
    winner, review = _choose([a, b], 0.5)
    assert winner is b and review is None
    assert "corner P95" in a["reason"]


def test_review_propagates_to_automatic_checks(simulate):
    _, _, views = simulate(noise=0.08)
    cfg = Settings(mode="automatic", tolerance_px=0.01)
    fit = run_session(views, Board(), cfg, guide=False, stability=False)
    data = fit.diagnostics["selection"]
    assert data["selected"] and data["review_required"]
    assert data["review_reason"] in fit.warnings
    assert data["review_reason"] in fit.diagnostics["assessment"]["issues"]
    for row in data["candidates"]:
        assert row["eligible"] or row["reason"]
        for fold in row["folds"]:
            assert len(fold["corner_counts"]) == 4
