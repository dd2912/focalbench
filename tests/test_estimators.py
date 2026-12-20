"""Precision controls must preserve measured residuals and respond to known geometry."""

import json
from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings, calibrate, detect, detect_files
from focalbench.benchmark import Scenario, benchmark, synthetic_views
from focalbench.calibration import project
from focalbench.demo import K
from focalbench.files import export, report
from focalbench.geometry import unit_rays
from focalbench.measurements import whiteners
from focalbench.spline import Spline
from focalbench.validation import validate


def test_iteration_limit_is_only_a_ceiling(simulate):
    _, _, views = simulate(noise=0.03)
    normal = calibrate(views, Board())
    extended = calibrate(views, Board(), Settings(iterations=10000))
    assert len(normal.costs) < 60
    np.testing.assert_array_equal(normal.costs, extended.costs)
    np.testing.assert_array_equal(normal.params, extended.params)
    with pytest.raises(ValueError):
        Settings(iterations=0)


@pytest.mark.parametrize("board", [Board(), Board("checkerboard"), Board(legacy=True)])
def test_adaptive_windows_and_gradient_information(board):
    image = np.pad(board.render(46), 40, constant_values=255)
    raw = detect(image, board)
    view = detect(image, board, refine=True, weighted=True)
    np.testing.assert_array_equal(view.original, raw.pixels)
    assert view.usable and view.quality["median_weak_gradient"] > 5
    assert view.information.shape == (board.corner_count, 2, 2)
    assert np.linalg.eigvalsh(view.information).min() > 0
    # Adjacent pixels are 1/46 square. An ideal checker saddle is known to
    # within 0.15 px here, allowing for detector interpolation.
    expected = board.points(view.ids)[:, :2] * 46 / board.square_mm + 39.5
    # A plain board has no absolute orientation, so either detector ordering is valid.
    if board.kind == "checkerboard" and view.pixels[0, 0] > view.pixels[-1, 0]:
        expected = expected[::-1]
    np.testing.assert_allclose(expected, view.pixels, atol=0.15)


def test_anisotropic_weights_use_both_components_and_are_scale_invariant(simulate):
    _, _, views = simulate(noise=0.15)
    weighted = Settings(weighted=True)
    with pytest.raises(ValueError, match="corner information"):
        calibrate(views, Board(), weighted)
    for v in views:
        v.information = np.tile([[1.0, 0.7], [0.7, 1.0]], (len(v.ids), 1, 1))
    a = whiteners(views)[0][0]
    np.testing.assert_allclose(a.T @ a, views[0].information[0], atol=1e-12)
    fit = calibrate(views, Board(), weighted)
    for v in views:
        v.information *= 12
    scaled = calibrate(views, Board(), weighted)
    np.testing.assert_allclose(fit.params, scaled.params, atol=1e-8)
    for pose, v, r in zip(fit.poses, views, fit.residuals):
        predicted = cv.projectPoints(Board().points(v.ids), pose[:3], pose[3:], fit.K, fit.D)[0][
            :, 0
        ]
        np.testing.assert_allclose(r, v.pixels - predicted, atol=1e-9)
    views[0].information[0, 0, 0] = -1
    with pytest.raises(ValueError, match="positive semidefinite"):
        whiteners(views)


def test_shared_and_dynamic_bow_recover_known_geometry():
    scenario = Scenario(noise_px=0.0, bow_mm=0.6, variation_mm=0.0, ripple_px=0.0)
    board, views = synthetic_views(scenario, np.random.default_rng(99))
    flat = calibrate(views, board)
    shared = calibrate(views, board, Settings(deformation="shared", bow_sigma_mm=10))
    # The finite bow prior permits a tiny deviation from the known generator.
    np.testing.assert_allclose(shared.bows_mm, 0.6, atol=1e-4)
    np.testing.assert_allclose(shared.K, K, atol=0.001)
    assert shared.rms < 0.001 * flat.rms
    assert shared.covariance.shape == (9, 9)
    board, views = synthetic_views(replace(scenario, variation_mm=0.27), np.random.default_rng(18))
    dynamic = calibrate(views, board, Settings(deformation="per_view", bow_sigma_mm=10))
    fixed = calibrate(views, board, Settings(deformation="shared"))
    assert np.ptp(dynamic.bows_mm) > 0.3
    assert dynamic.rms < 0.005 * fixed.rms
    np.testing.assert_allclose(dynamic.K, K, atol=0.01)


@pytest.mark.parametrize("model", ["spline", "stereographic"])
def test_spline_projection_and_chain_rule_match_finite_differences(simulate, model):
    k, d, _ = simulate()
    pose = np.array([0.2, -0.3, 0.04, -100.0, -74.0, 350.0])
    params = np.r_[k[0, 0], k[1, 1], k[:2, 2], d]
    obj = Board().points([0, 4, 21, 30, 39])
    cp = np.random.default_rng(17).normal(size=(6, 7, 2))
    field = Spline((1000, 750), cp)
    xy, j, l = project(obj, pose, params, model, field)
    plain = project(obj, pose, params, "pinhole" if model == "spline" else model)[0]
    np.testing.assert_allclose(field.inverse(xy), plain, atol=1e-7)
    state = np.r_[pose, params, cp.ravel()]

    def predict(values):
        grid = Spline(field.size, values[15:].reshape(cp.shape))
        return project(obj, values[:6], values[6:15], model, grid)[0]

    for i, expected in enumerate(np.column_stack((l, j)).T):
        h = np.zeros_like(state)
        h[i] = 1e-6
        diff = (predict(state + h) - predict(state - h)) / (2 * h[i])
        # Finite-difference truncation and double precision cancellation in pixel space.
        np.testing.assert_allclose(diff.ravel(), expected, atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize("model", ["spline", "stereographic"])
def test_spline_maps_and_json_roundtrip(monkeypatch, tmp_path, model):
    board, views = synthetic_views(
        Scenario(noise_px=0.03, bow_mm=0, variation_mm=0), np.random.default_rng(21)
    )
    cfg = Settings(model, ("k3",), spline_cells=5, smoothing=0.1)
    fit = calibrate(views[:-2], board, cfg)
    assert fit.spline.min_determinant() > 0.5
    assert fit.covariance.shape == (8, 8)
    assert np.linalg.eigvalsh(fit.projection_grid()[1]).min() > 0
    mx, my = fit.maps()
    uv = np.array([[10, 41], [750, 560], [539, 320], [953, 682]])
    xy = np.column_stack((mx[uv[:, 1], uv[:, 0]], my[uv[:, 1], uv[:, 0]]))
    ray = unit_rays(fit, xy)
    out = ray @ fit.K.T
    # Maps use float32 for remap, so allow for rounding near 1000 px.
    np.testing.assert_allclose(out[:, :2] / out[:, 2:], uv, atol=2e-4)
    path = tmp_path / "grid.json"
    export(path, fit)
    data = json.loads(path.read_text())
    assert data["format"] == "focalbench-camera-v2"
    np.testing.assert_allclose(data["spline"]["controls_px"], fit.spline.controls)
    monkeypatch.setattr("focalbench.validation.detect_files", lambda *_: views[-2:])
    val = validate(data, [])
    assert val["rms_px"] < 0.2 and val["crossfit_views"] == 2
    with pytest.raises(ValueError, match="spline"):
        export(tmp_path / "grid.yaml", fit)
    assert not (tmp_path / "grid.yaml").exists()
    data["spline"]["controls_px"] = []
    with pytest.raises(ValueError, match="spline"):
        validate(data, [])


def test_refinement_does_not_leak_training_frames_into_validation(samples):
    views = detect_files(samples[:9], Board(), refine=True, weighted=True)
    fit = calibrate(views, Board(), Settings(refine=True, weighted=True))
    data = validate(report(fit), samples)
    assert len(data["skipped"]) == 9 and data["measurements"] == "original"
    assert data["refined"]["corners"] == data["corners"]
    assert data["support"]["points"] == data["corners"]


def test_synthetic_benchmark_has_known_and_repeatable_truth():
    case = Scenario(1, 321, 0.0, 0.0, 0.0, 0.0)
    result = benchmark(case)
    for row in result["methods"]:
        assert row["successful"] == 1
        assert row["ray_rms_px"] < 1e-4
        # A 0.0001 px residual at ~900 px focal length is below 0.00001 degree.
        assert row["corner_angular_p95_deg"] < 1e-5
    assert result["target_shape"] == "flat" and result["flat_control"] is None
    with pytest.raises(ValueError):
        benchmark(Scenario(trials=0))


def test_refinement_requires_original_detector_pixels(simulate):
    _, _, raw = simulate()
    with pytest.raises(ValueError, match="refine=True"):
        calibrate(raw, Board(), Settings(refine=True))
    bad = replace(raw[0], raw_pixels=raw[0].pixels[:-1])
    with pytest.raises(ValueError, match="corner coordinates"):
        calibrate([bad, *raw[1:]], Board())


def test_reference_measurement_rejects_silent_inverse_failure(monkeypatch):
    from focalbench.geometry import normalized

    # Simulate a finite OpenCV output from a non-converging lens inverse.
    monkeypatch.setattr(cv, "undistortPointsIter", lambda *args: np.zeros((2, 1, 2)))
    params = np.array([600, 600, 320, 240, 0.1, 0.05, 0, 0, 0])
    with pytest.raises(ValueError, match="inversion failed"):
        normalized(np.array([[10, 10], [620, 460]]), params, "pinhole")
