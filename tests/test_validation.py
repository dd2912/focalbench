import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings, View, calibrate
from focalbench.cli import main
from focalbench.files import report
from focalbench.validation import validate


def test_validate_skips_training_and_preserves_intrinsics(tmp_path, samples):
    camera = tmp_path / "camera.json"
    result = tmp_path / "check.json"
    assert main(["calibrate", *map(str, samples[:9]), "-o", str(camera)]) == 0
    before = camera.read_bytes()
    assert main(["validate", str(camera), str(samples[0].parent), "-o", str(result)]) == 0
    assert camera.read_bytes() == before
    data = json.loads(result.read_text())
    assert [r["image"] for r in data["views"]] == [p.name for p in samples[9:]]
    assert len(data["skipped"]) == 9
    assert 0 < data["rms_px"] < 0.25
    with pytest.raises(ValueError, match="independent images"):
        validate(json.loads(before), samples[:2])
    with pytest.raises(ValueError, match="Invalid FocalBench"):
        validate({}, samples)


def test_wide_angle_fisheye_and_held_out_pose(monkeypatch):
    rng = np.random.default_rng(0)
    board = Board("charuco", 13, 9, 25, 17.5, "5X5_100")
    k = np.array([[340.0, 0, 502.5], [0, 341.02, 370.5], [0, 0, 1.0]])
    d = np.array([0.04, -0.006, 0.002, -0.0004])
    ids = np.arange(board.corner_count)
    obj = board.points(ids).reshape(-1, 1, 3)
    views = []
    for i in range(35):
        rot = np.deg2rad(rng.uniform(-30, 30, 3))
        center = rng.uniform([-230, -190, 125], [230, 190, 250])
        trans = center - cv.Rodrigues(rot)[0] @ (np.array([*board.size_mm, 0.0]) / 2)
        uv = cv.fisheye.projectPoints(obj, rot, trans, k, d)[0].reshape(-1, 2)
        uv += rng.normal(0, 0.08, uv.shape)
        keep = ((uv > 10) & (uv < [990, 740])).all(axis=1)
        views.append(View(Path(f"{i}.png"), (1000, 750), ids[keep], uv[keep]))
    fit = calibrate(views[:-3], board, Settings("fisheye"))
    # 0.08 px noise in each axis implies a two-dimensional RMS near 0.113 px.
    np.testing.assert_allclose(fit.K, k, atol=0.35)
    assert 0.09 < fit.rms < 0.13
    monkeypatch.setattr("focalbench.validation.detect_files", lambda *_: views)
    check = validate(report(fit), [])
    assert len(check["views"]) == 3
    assert 0.08 < check["rms_px"] < 0.16


@pytest.mark.parametrize("model", ["pinhole", "rational", "fisheye"])
def test_validation_can_detect_a_bad_camera(monkeypatch, simulate, model):
    _, _, views = simulate(model)
    fit = calibrate(views[:-2], Board(), Settings(model))
    data = report(fit)
    monkeypatch.setattr("focalbench.validation.detect_files", lambda *_: views[-2:])
    assert validate(data, [])["rms_px"] < 0.001
    data["camera_matrix"][0][0] *= 1.15
    assert validate(data, [])["rms_px"] > 1
