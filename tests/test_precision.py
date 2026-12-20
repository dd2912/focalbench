"""Extra lens and shape choices must generalize beyond the fitted image corners."""

import json
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings, View, calibrate, run_session, solve, validate
from focalbench.benchmark import Scenario, synthetic_views
from focalbench.calibration import _check_geometry, bent_points, fit_information, sensor_penalty
from focalbench.demo import POSES
from focalbench.files import report
from focalbench.guidance import plan_views
from focalbench.selection import _check_bends

SHAPE = Scenario(
    noise_px=0,
    bow_mm=0.5,
    axis_difference_mm=0.5,
    twist_mm=0.3,
    variation_mm=0,
    ripple_px=0,
)


def _session(seed=12, case=SHAPE):
    return synthetic_views(case, np.random.default_rng(seed))


def test_sensor_prior_matches_pixel_scale_and_exact_derivatives():
    params = np.array([640 * np.exp(0.01), 640, 639.5 + 38.4, 359.5 - 21.6, 0.03, 0.1])
    size = (1280, 720)
    r, jac = sensor_penalty(params, size)
    np.testing.assert_allclose(r, [0.5, 0.5, -0.5])
    # A 1e-4 px centered step keeps finite-difference roundoff below 1e-9.
    delta = np.eye(len(params)) * 1e-4
    numeric = np.column_stack(
        [
            (sensor_penalty(params + d, size)[0] - sensor_penalty(params - d, size)[0]) / 2e-4
            for d in delta
        ]
    )
    np.testing.assert_allclose(jac, numeric, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(jac[:, 4:], 0)


def test_many_small_boards_still_need_coverage_and_supported_lenses():
    board = Board("checkerboard", 5, 4, 50)
    ids = np.arange(board.corner_count)
    center = np.array([*np.divide(board.size_mm, 2), 0])
    k = np.array([[640.0, 0, 639.5], [0, 640.0, 359.5], [0, 0, 1]])
    views = []
    for i, (rx, ry, rz, x, y, z) in enumerate(POSES[:10]):
        rv = np.deg2rad([rx, ry, rz])
        tv = [x, y, z + 850] - cv.Rodrigues(rv)[0] @ center
        pixels = cv.projectPoints(board.points(ids), rv, tv, k, None)[0].reshape(-1, 2)
        views.append(View(Path(f"{i}.png"), (1280, 720), ids, pixels))
    fit = solve(views, board, Settings(mode="precision", folds=3))
    study = fit.diagnostics["selection"]
    assert study["review_required"] and study["limited_coverage"]
    assert study["occupied_sensor_cells"] < 24
    assert all(c["model"] not in ("stereographic", "spline") for c in study["candidates"])
    assert fit.settings.sensor_prior
    # These noise-free, centered projections agree with the sensor prior.
    # Allow 0.01 px of numerical drift from the solver's stopping criterion.
    np.testing.assert_allclose(fit.params[:4], [640, 640, 639.5, 359.5], atol=0.01, rtol=0)
    assert fit.rms < 1e-4


def test_automatic_does_not_inherit_manual_prior(simulate):
    _, _, views = simulate(noise=0.03)
    manual = Settings(sensor_prior=True)
    assert manual.with_mode("research").sensor_prior
    assert not manual.with_mode("automatic").sensor_prior
    fit = solve(views, Board(), replace(manual, mode="automatic", folds=3))
    assert not fit.settings.sensor_prior
    assert not any(c.get("sensor_prior") for c in fit.diagnostics["selection"]["candidates"])


def test_quadratic_recovers_known_print_and_information():
    board, views = _session()
    configs = Settings(deformation="quadratic", bow_sigma_mm=25)
    fit = calibrate(views, board, configs)
    small = calibrate(views, board, replace(configs, deformation="shared"))
    # With exact projected corners, only the weak nonzero prior and stopping
    # tolerance remain. Allow 2e-6 mm in each coefficient and 1e-6 px RMS.
    np.testing.assert_allclose(fit.shared_bow_mm, [0.5, 0.5, 0.3], atol=2e-6, rtol=0)
    assert fit.rms < 1e-6 and small.rms > 0.1
    assert fit_information(fit).shape == (len(configs.free) + 3,) * 2
    points = board.points(np.arange(board.corner_count))
    bent = bent_points(points, board, fit.shared_bow_mm)
    np.testing.assert_allclose(bent[:, 2], bent[::-1, 2], atol=1e-12, rtol=0)
    assert not np.any(points[:, 2])
    guide = plan_views(fit, attempts=32)
    np.testing.assert_array_equal(guide["expected_bow_mm"], fit.shared_bow_mm)
    json.dumps(guide, allow_nan=False)


def test_frozen_print_transfers_only_to_the_same_target(monkeypatch):
    board, views = _session()
    fit = calibrate(views, board, Settings(deformation="quadratic", bow_sigma_mm=25))
    camera = json.loads(json.dumps(report(fit), allow_nan=False))
    assert camera["bow_order"] == ["center", "axis_difference", "twist"]
    held = _session(73)[1]
    monkeypatch.setattr("focalbench.validation.detect_files", lambda *_: held)
    test = validate(camera, [])
    assert test["frozen_shape"] and test["bow_mm"] == camera["bow_mm"][0]
    # Frozen shape is inferred to micrometre precision. No noise in either set.
    assert test["rms_px"] < 1e-5 and test["crossfit"]["rms_px"] < 1e-5
    assert test["crossfit_support"]["points"] == test["corners"]
    held = _session(73, replace(SHAPE, bow_mm=0, axis_difference_mm=0, twist_mm=0))[1]
    assert validate(camera, [])["rms_px"] > 0.1
    independent = validate(camera, [], board=board)
    assert not independent["frozen_shape"] and independent["bow_mm"] == 0
    assert independent["rms_px"] < 1e-5
    camera["bow_mm"][1][0] += 0.2
    with pytest.raises(ValueError, match="same fitted print"):
        validate(camera, [])


def test_precision_compares_on_original_photos_without_leaking_the_shared_shape():
    board, views = _session()
    cfg = Settings(mode="precision", folds=3, spline_cells=3, bow_sigma_mm=25)
    fit = run_session(views, board, cfg, guide=False, stability=False)
    selection = fit.diagnostics["selection"]
    chosen = next(r for r in selection["candidates"] if r["label"] == selection["selected"])
    assert chosen["deformation"] == "quadratic" == fit.settings.deformation
    assert chosen["flat_comparison"]["improved_folds"] == cfg.folds
    assert chosen["disjoint_rms_px"] < 1e-5
    assert sorted(n for fold in chosen["folds"] for n in fold["held_out"]) == sorted(
        v.path.name for v in views
    )
    assert all(len(f["shared_bow_mm"]) == 3 for f in chosen["folds"])
    assert selection["measurements"] == "original"
    assert any(r["model"] == "stereographic" for r in selection["candidates"])
    assert solve(views[:4], board, cfg).settings.deformation == "flat"
    json.dumps(report(fit), allow_nan=False)


@pytest.mark.parametrize(
    "wins,strict,accepted", [(2, 0.22, False), (3, 0.22, True), (4, 0.25, False), (4, None, False)]
)
def test_bend_requires_agreement_and_separate_corner_gain(wins, strict, accepted):
    flat = {
        "model": "pinhole",
        "label": "Flat",
        "fixed": [],
        "eligible": True,
        "disjoint_rms_px": 0.25,
        "rms_px": 0.21,
        "folds": [{"rms_px": 0.21}] * 4,
        "deformation": "flat",
    }
    bend = dict(
        flat,
        label="Bent",
        disjoint_rms_px=strict,
        rms_px=0.19,
        deformation="quadratic",
        folds=[{"rms_px": 0.18 if i < wins else 0.22} for i in range(4)],
    )
    _check_bends([flat, bend])
    assert flat["eligible"] and bend["eligible"] is accepted
    assert bend["flat_comparison"]["improved_folds"] == wins


def test_square_checkerboard_does_not_assume_axis_identity():
    from focalbench.selection import _candidates

    board = Board("checkerboard", 9, 9)
    choices = list(_candidates(board, Settings(mode="precision"), False))
    assert {cfg.deformation for _, cfg in choices} == {"flat", "shared"}
    assert {
        cfg.deformation
        for _, cfg in _candidates(replace(board, kind="charuco"), Settings(mode="precision"), False)
    } == {"flat", "quadratic"}


def test_tilt_verdict_uses_all_pairs_and_is_independent_of_order(simulate):
    _, _, views = simulate()
    fit = calibrate(views, Board())
    poses = fit.poses[:3].copy()
    poses[:, :3] = 0
    poses[:, 0] = np.deg2rad([0, -6, 6])
    for order in ([0, 1, 2], [2, 0, 1]):
        test = replace(fit, poses=poses[order], warnings=[])
        _check_geometry(test)
        assert not any("Little change" in w for w in test.warnings)
    limited = replace(fit, poses=poses[:2], warnings=[])
    _check_geometry(limited)
    assert any("Little change" in w for w in limited.warnings)


def test_failed_full_fit_tries_remaining_verified_models(simulate, monkeypatch):
    from focalbench import selection

    _, _, views = simulate(noise=0.02)
    screen = selection._screen
    failed = []

    def reject_first_refit(train, board, cfg, progress):
        if len(train) == len(views) and not failed:
            failed.append((cfg.model, cfg.fixed))
            raise ValueError("Unstable full refit.")
        return screen(train, board, cfg, progress)

    monkeypatch.setattr(selection, "_screen", reject_first_refit)
    fit = solve(views, Board(), Settings(mode="automatic", folds=3))
    data = fit.diagnostics["selection"]
    assert failed and data["selected"] and failed[0] != (fit.settings.model, fit.settings.fixed)
    assert any(
        not c["eligible"] and c.get("refit_error") == "Unstable full refit."
        for c in data["candidates"]
    )
