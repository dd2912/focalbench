"""Independent OpenCV observations for changing print shapes and reshoot advice."""

import json
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings, View, calibrate, run_session, solve, validate
from focalbench.calibration import FLEX_TERMS, fit_information
from focalbench.capture import Frame, check_frame
from focalbench.demo import POSES
from focalbench.files import report
from focalbench.flex import check_flex
from focalbench.geometry import fit_pose
from focalbench.guidance import plan_views
from focalbench.workflow import analyze

BOARD = Board()
K = np.array([[850.0, 0, 489.2], [0, 867.0, 381.3], [0, 0, 1.0]])
D = np.array([-0.17, 0.074, 0.001, -0.0007, 0])


def _observations(shapes):
    # Construct the surface independently of the solver's basis and Jacobians.
    points = BOARD.charuco().getChessboardCorners().astype(float)
    w, h = BOARD.size_mm
    u = 2 * points[:, 0] / w - 1
    v = 2 * points[:, 1] / h - 1
    views = []
    for i, (a, b, c, d, e) in enumerate(shapes):
        points[:, 2] = a - (a + b) * u**2 / 2 - (a - b) * v**2 / 2 + c * u * v + d * u**3 + e * v**3
        rx, ry, rz, x, y, z = POSES[i]
        r = np.deg2rad([rx, ry, rz])
        t = [x, y, z + 75] - cv.Rodrigues(r)[0] @ np.array([w / 2, h / 2, 0])
        uv = cv.projectPoints(points, r, t, K, D)[0].reshape(-1, 2)
        keep = ((uv > 4) & (uv < [995, 745])).all(axis=1)
        views.append(View(Path(f"shape_{i}.png"), (1000, 750), np.flatnonzero(keep), uv[keep]))
    return views


def test_recover_per_photo_shape_without_transferring_it_to_a_new_print(monkeypatch):
    truth = np.random.default_rng(22).normal(0, 1.3, (len(POSES), 5))
    views = _observations(truth)
    cfg = Settings(fixed=("k3",), deformation="flexible", bow_sigma_mm=25)
    fit = calibrate(views, BOARD, cfg)
    # Noiseless pixels. Allow small offsets from the weak finite shape prior.
    assert fit.rms < 0.001
    np.testing.assert_allclose(fit.K, K, rtol=0, atol=0.1)
    np.testing.assert_allclose(fit.bows_mm, truth, rtol=0, atol=0.025)
    assert fit_information(fit).shape == (len(cfg.free),) * 2
    assert fit.shared_bow_mm == 0
    assert len(plan_views(fit, attempts=16)["expected_bow_mm"]) == 5
    data = json.loads(json.dumps(report(fit), allow_nan=False))
    assert data["bow_order"] == list(FLEX_TERMS)
    flat = _observations(np.zeros_like(truth))
    monkeypatch.setattr("focalbench.validation.detect_files", lambda *a, **kw: flat)
    result = validate(data, [])
    assert not result["frozen_shape"] and result["bow_mm"] == 0
    # Prediction on independently rendered, flat boards stays subpixel.
    assert result["rms_px"] < 0.01


def test_possible_flex_changes_advice_and_never_rewrites_the_primary_score(monkeypatch):
    rigid = _observations(np.zeros((len(POSES), 5)))
    cfg = Settings(fixed=("k3",))
    camera = calibrate(rigid, BOARD, cfg)
    bent = _observations([[8, -4, 2, 5, -4]])[0]
    evidence = check_flex(bent, BOARD, camera)
    assert evidence["rigid_rms_px"] > 1
    # The weak regularizer prevents zero residual even for a perfect sheet model.
    assert evidence["flexible_rms_px"] < 0.1
    assert check_flex(rigid[0], BOARD, camera) is None
    partial = replace(bent, pixels=bent.pixels[:12], ids=bent.ids[:12])
    assert check_flex(partial, BOARD, camera) is None
    frame = Frame(None, bent, 200, 20, 25)
    manual, reason = check_frame(frame, BOARD, [], bent, camera=camera)
    assert manual and "flex" in reason
    fit = run_session([bent, *rigid[1:]], BOARD, cfg)
    assert [v["view_index"] for v in fit.diagnostics["errors"]["possible_flex"]] == [0]
    assert len(fit.views) == len(rigid)
    assert any("flex" in issue for issue in fit.diagnostics["assessment"]["issues"])
    assert analyze(fit, []).warnings == fit.warnings
    monkeypatch.setattr("focalbench.validation.detect_files", lambda *a, **kw: [bent])
    result = validate(report(camera), [])
    assert result["views"][0]["possible_flex"] == evidence
    assert result["crossfit"]["rms_px"] == pytest.approx(evidence["rigid_rms_px"])
    assert result["rms_px"] > 1
    assert not result["assessment"]["meets_checks"]


def test_three_wide_angle_views_can_warn_and_avoid_a_gross_projection_mismatch():
    board = Board("checkerboard", 14, 11, 25)
    ids = np.arange(board.corner_count)
    obj = board.points(ids)
    k = np.array([[300.0, 0, 499.5], [0, 290.0, 374.5], [0, 0, 1]])
    views = []
    for i, (rx, ry, rz, x, y, _) in enumerate(POSES[:4]):
        r = np.deg2rad([rx * 0.75, ry * 0.75, rz])
        t = [x * 0.75, y * 0.7, 150] - cv.Rodrigues(r)[0] @ np.r_[np.array(board.size_mm) / 2, 0]
        d = np.array([-0.03, 0.007, 0.0, 0.0])
        uv = cv.fisheye.projectPoints(obj[:, None, :], r, t, k, d)[0].reshape(-1, 2)
        views.append(View(Path(f"wide_{i}.png"), (1000, 750), ids, uv))
    first = solve(views[:3], board, Settings(mode="automatic"))
    second = solve(views[:3], board, Settings(mode="precision"))
    decision = second.diagnostics["selection"]
    assert decision["selected"] is None and decision["review_required"]
    assert "same photos" in decision["fallback"]
    assert second.settings.model in ("fisheye", "stereographic")
    assert second.rms < 0.2 < first.rms
    # The fourth pose was never available to the safeguard. A coarse
    # stereographic approximation of the fisheye should predict it to 0.5 px.
    _, errors = fit_pose(obj, views[3].pixels, second.params, second.settings.model, second.spline)
    assert np.sqrt(np.mean(errors**2)) < 0.5
    folders = solve(views[:3], board, Settings(mode="precision", group_by="folder"))
    assert "corner_check" not in folders.diagnostics["selection"]
