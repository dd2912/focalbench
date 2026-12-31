"""Offline checks for the public comparison scripts, using known synthetic poses."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from runpy import run_path

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
study = run_path(str(SCRIPTS / "check_selection.py"))
compare = run_path(str(SCRIPTS / "compare_scores.py"))["compare"]
robot = run_path(str(SCRIPTS / "check_robot.py"))
metric = run_path(str(SCRIPTS / "prepare_metric.py"))
guidance = run_path(str(SCRIPTS / "check_guidance.py"))
marker = run_path(str(SCRIPTS / "check_target_transfer.py"))


def test_marker_check_measures_the_print_from_intensity_and_rejects_blank_patches():
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    print_image = cv.aruco.generateImageMarker(dictionary, 0, 60)
    image = np.pad(print_image, 6, constant_values=255)
    image = cv.GaussianBlur(image, (7, 7), 1.0)
    # Each bit spans 10 px. The first edge lies halfway between pixels 5 and 6.
    # Offset all four anchors by 0.8 px per axis. The fitted saddle should
    # come within a quarter pixel of the true crossing despite that offset.
    corners = marker["OUTER"] * 10 + 5.5 + [0.8, -0.8]
    found = marker["crossings"](image, corners)
    assert len(found) == 3
    for index, measured, planar in found:
        expected = marker["INNER"][index] * 10 + 5.5
        np.testing.assert_allclose(measured, expected, rtol=0, atol=0.25)
        assert np.linalg.norm(planar - expected) > 1
    assert not marker["crossings"](np.zeros_like(image), corners)
    assert not marker["crossings"](255 - image, corners)
    assert not marker["crossings"](image, corners / 4)


def test_marker_transfer_does_not_fit_the_three_scored_points():
    k = np.array([[600.0, 0, 330], [0, 620, 255], [0, 0, 1]])
    d = np.array([-0.15, 0.05, 0.001, -0.001, 0])
    lens = np.r_[600, 620, 330, 255, d], "pinhole", None

    def pixels(xy):
        obj = np.column_stack((xy, np.zeros(len(xy))))
        r, t = np.array([0.11, 0.2, -0.13]), np.array([3.0, -2.0, 23.0])
        return cv.projectPoints(obj, r, t, k, d)[0].reshape(-1, 2)

    outer, inner = pixels(marker["OUTER"]), pixels(marker["INNER"])
    exact = marker["transfer"](lens, [(0, outer, inner, inner)])
    shifted = marker["transfer"](lens, [(0, outer, inner + [3, 4], inner)])
    # Noise-free poses should agree well below detector precision. The
    # disjoint 3-4-5 shift must survive unchanged in all three test points.
    assert exact["rms_px"] < 1e-6
    np.testing.assert_allclose(shifted["frames"][0]["error_px"], 5, atol=1e-6, rtol=0)
    assert shifted["test_sha256"] != exact["test_sha256"]


def test_live_charuco_reaches_repeated_corner_poses_on_a_distorted_camera():
    from focalbench import View, calibrate
    from focalbench.capture import check_frame
    from focalbench.guidance import corner_pose_counts, guide_target, plan_views, starter
    from focalbench.quality import corner_masks

    board = Board(columns=11, rows=9, square_mm=25, marker_mm=16)
    size = (640, 480)
    k = np.array([[610.0, 0, 327], [0, 615, 250], [0, 0, 1]])
    d = np.array([-0.36, 0.13, -0.001, 0.0005, 0])
    ids = np.arange(board.corner_count)
    views = []
    for i in range(3):
        pose = np.asarray(starter(board, size, i)["pose"])
        uv = cv.projectPoints(board.points(ids), pose[:3], pose[3:], k, d)[0][:, 0]
        views.append(View(Path(f"{i}.png"), size, ids, uv))
    fit = calibrate(views, board, Settings(fixed=("k3",)))
    # Exact seed projections should recover the camera well below detector precision.
    np.testing.assert_allclose(fit.K, k, atol=1e-4, rtol=0)
    partial = 0
    for i in range(12):
        spec = plan_views(fit, attempts=96, live=True)["suggestions"][0]
        zone = spec["zone"]
        mesh, goal = guide_target(board, size, spec, fit)
        if "visible_ids" in spec:
            partial += 1
            assert (mesh < 0).any() or (mesh >= size).any()
            assert len(goal.ids) < board.corner_count
            assert ((goal.pixels >= 0) & (goal.pixels < size)).all()
        assert corner_masks(goal.pixels, size).sum(axis=1).tolist() == spec["added"]
        _, frame = next(guidance["render_poses"](fit, k, d, [spec], noise=1.5, seed=i))
        hits = corner_masks(frame.view.original, size)[zone]
        assert hits.any()
        if "visible_ids" in spec and partial == 1:
            # The planner can aim for a crossing without requiring it for capture.
            miss = View(frame.view.path, size, frame.view.ids[~hits], frame.view.original[~hits])
            manual, reason = check_frame(
                replace(frame, view=miss),
                board,
                fit.views,
                miss,
                goal,
            )
            assert manual and not reason
        assert check_frame(
            frame,
            board,
            fit.views,
            frame.view,
            goal,
            camera=fit,
        ) == (True, "")
        fit = replace(
            fit, views=[*fit.views, frame.view], poses=np.vstack([fit.poses, spec["pose"]])
        )
    assert partial > 0
    np.testing.assert_array_equal(
        corner_pose_counts(fit.views, board, fit.settings.region), [3] * 4
    )


@pytest.mark.parametrize("size", [(640, 480), (480, 640)])
def test_low_resolution_guide_reaches_every_box_after_render_and_detection(size):
    from focalbench.capture import check_frame
    from focalbench.guidance import guide_target, plan_views
    from focalbench.quality import corner_masks

    fit, k, d = guidance["setup"](size, 1.0, (0, 0, 0, 0, 0))
    # The seven inputs are exact OpenCV projections. The numerical solve
    # should agree far below the detector's subpixel precision.
    np.testing.assert_allclose(fit.K, k, atol=1e-4, rtol=0)
    specs = plan_views(fit, attempts=64)["suggestions"]
    assert {s["zone"] for s in specs} == set(range(4))
    for spec, frame in guidance["render_poses"](fit, k, d, specs):
        zone = spec["zone"]
        mesh, goal = guide_target(fit.board, size, spec, fit)
        assert (mesh >= 6).all() and (mesh <= np.array(size) - 7).all()
        # At least 2.8 px per marker module, and more than one pixel
        # between the planned crossing and the nearest box boundary.
        assert spec["min_pitch_px"] >= 28 and spec["clearance_px"] > 1
        assert spec["added"][zone] and corner_masks(frame.view.original, size)[zone].any()
        assert check_frame(
            frame,
            fit.board,
            fit.views,
            frame.view,
            goal,
            camera=fit,
        ) == (True, "")


def test_robot_registration_recovers_mount_and_camera_without_rescaling():
    rng = np.random.default_rng(41)
    tools = np.repeat(np.eye(4)[None], 20, axis=0)
    tools[:, :3, :3] = [cv.Rodrigues(rv)[0] for rv in rng.normal(0, 0.45, (20, 3))]
    tools[:, :3, 3] = rng.normal([400, 0, 500], 100, (20, 3))
    rotation = cv.Rodrigues(np.array([0.2, -0.5, 1.2]))[0]
    translation = np.array([250, -420, -90])
    offset = np.array([-42, 11, 89])
    # Known tool center to base to camera. Last 5 poses are never fitted.
    camera = (tools[:, :3, :3] @ offset + tools[:, :3, 3] - translation) @ rotation
    transform = robot["register"](camera[:15], tools[:15])
    # With noiseless transforms the residual is limited by solver convergence.
    # A micrometre would be 1e-3 mm. Allow just 1e-6 mm for roundoff.
    for actual, expected in zip(transform, [rotation, translation, offset]):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    errors = robot["discrepancies"](camera[15:], tools[15:], transform)
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-6)
    shifted = robot["discrepancies"](camera[15:] + [3, 4, 0], tools[15:], transform)
    np.testing.assert_allclose(shifted, 5, rtol=0, atol=1e-6)
    reference = np.eye(4)
    reference[:3, 3] = translation + [6, 0, 8]
    reference[:3, :3] = cv.Rodrigues(np.deg2rad([0, 5, 0]))[0] @ rotation
    result = robot["compare_pose"](
        [{"camera_to_base_R": transform[0], "camera_to_base_t_mm": transform[1]}], reference
    )
    assert result["camera_position_rms_mm"] == pytest.approx(10, abs=1e-6)
    assert result["camera_angle_rms_deg"] == pytest.approx(5, abs=1e-6)
    # Slightly non-orthogonal archive references must not hide a 0.2° miss
    # when computing the trace. The stretch here would clip the raw trace to 3.
    reference[:3, :3] = (cv.Rodrigues(np.deg2rad([0, 0.2, 0]))[0] @ rotation) * 1.0001
    folds = [{"camera_to_base_R": transform[0], "camera_to_base_t_mm": transform[1]}]
    result = robot["compare_pose"](folds, reference)
    assert result["camera_angle_rms_deg"] == pytest.approx(0.2, abs=1e-6)
    assert result["reference_rotation_max_stretch"] == pytest.approx(0.0001)
    reference[:3, 1] *= -1
    with pytest.raises(ValueError, match="rotation"):
        robot["compare_pose"](folds, reference)
    # A target drawn at 96% scale gives an overestimate of camera distance by
    # 1/0.96. Registration only uses the first fifteen encoder movements.
    biased = camera / 0.96
    calibrated, scale = robot["registration"](biased[:15], tools[:15], estimate_scale=True)
    assert scale == pytest.approx(0.96, abs=1e-8)
    errors = robot["discrepancies"](scale * biased[15:], tools[15:], calibrated)
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-6)
    tools[:, :3, :3] = np.eye(3)
    with pytest.raises(ValueError, match="variation"):
        robot["register"](camera, tools)


def test_metric_rejects_wrong_byte_range_and_nonrigid_robot_poses(tmp_path):
    index = tmp_path / "index.zip"
    index.write_bytes(b"wrong range")
    with pytest.raises(ValueError, match="download ranges"):
        metric["verify"](index)
    path = tmp_path / "board.json"
    for bad in [[1, 2], np.diag([1, 1, -1, 1]).tolist(), np.diag([1, 0.9, 1, 1]).tolist()]:
        data = {
            "board": asdict(Board()),
            "frames": {"001": {"ids": [0], "xy_px": [[0, 0]], "tool_to_base_mm": bad}},
            "image_size_px": [640, 480],
        }
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="rigid"):
            robot["read_measurements"](path)


def test_digest_covers_geometry_detection_values_and_order(simulate):
    _, _, views = simulate()
    digest = study["observation_digest"]
    board = Board()
    original = digest(board, views)
    assert original != digest(replace(board, square_mm=24.8), views)
    assert original != digest(board, views[::-1])
    assert original != digest(board, [replace(views[0], size=(1001, 750)), *views[1:]])
    views[0].pixels[1, 0] += 1e-7
    assert original != digest(board, views)


def test_official_splits_preserve_nearby_poses_and_grouped_splits_separate_them(simulate):
    _, _, views = simulate(noise=0.025)
    training = [replace(v, path=Path("train") / v.path) for v in views[:9]]
    test = [replace(v, path=Path("test") / v.path) for v in views[9:]]
    test.append(replace(training[0], pixels=training[0].pixels + 0.01, path=Path("test/near.jpg")))
    args = (Board(), training + test, Settings())
    official = study["evaluate"](*args, official=True)
    assert official["folds"][0]["shared_pose_group"] == ["near.jpg"]
    assert official["corners"] == sum(len(v.ids) for v in test)
    grouped = study["evaluate"](*args)
    assert all(not f["shared_pose_group"] for f in grouped["folds"])
    assert grouped["corners"] == sum(len(v.ids) for v in training + test)
    # Independent projections with 0.025 px noise per axis should remain subpixel.
    assert 0 < grouped["rms_px"] < 0.1 and 0 < grouped["disjoint_rms_px"] < 0.1
    with pytest.raises(ValueError, match="distinct poses"):
        study["evaluate"](Board(), training[:3], Settings())


def _write_score(folder, method, scale, dataset="camera", *, edit=None):
    folder.mkdir(exist_ok=True)
    images = [
        {
            "image": name,
            "corners": n,
            "rms_px": scale * rms,
            "disjoint_rms_px": 1.5 * scale * rms,
        }
        for name, n, rms in (("1.png", 9, 0.1), ("2.png", 12, 0.2))
    ]
    rms = scale * ((9 * 0.1**2 + 12 * 0.2**2) / 21) ** 0.5
    pooled = {"rms_px": rms, "disjoint_rms_px": 1.5 * rms}
    score = {
        "dataset": dataset,
        "method": method,
        "observations_sha256": "b" * 64,
        "views": 10,
        "split": "official",
        "corners": 21,
        "p95_px": scale * 0.3,
        **pooled,
        "folds": [dict(held_out=["1.png", "2.png"], per_image=images, **pooled)],
    }
    if edit:
        edit(score)
    (folder / f"{dataset}.json").write_text(json.dumps(score), encoding="utf-8")


def test_comparison_uses_matched_cameras_and_discloses_missing_scores(tmp_path):
    a, b = tmp_path / "before", tmp_path / "after"
    _write_score(a, "before", 1)
    _write_score(b, "after", 0.75)
    text = compare(a, b)
    assert text.count("+25.00%") == 3
    _write_score(a, "before", 1, dataset="failed")
    with pytest.raises(ValueError, match="Unmatched cameras"):
        compare(a, b)
    assert "Missing after scores for failed" in compare(a, b, common=True)


@pytest.mark.parametrize(
    "edit,reason",
    [
        (lambda d: d.update(observations_sha256="a" * 64), "Different measurements"),
        (lambda d: d.update(rms_px=0.1), "pooled rms_px"),
        (lambda d: d.update(corners=20), "corner count"),
        (lambda d: d["folds"][0].update(disjoint_rms_px=0.1), "fold disjoint_rms_px"),
        (lambda d: d["folds"][0]["per_image"].reverse(), "per-image measurements"),
        (lambda d: d.update(p95_px=float("nan")), "Invalid P95"),
        (lambda d: d["folds"].clear(), "folds"),
    ],
)
def test_comparison_rejects_inconsistent_evidence(tmp_path, edit, reason):
    a, b = tmp_path / "before", tmp_path / "after"
    _write_score(a, "before", 1)
    _write_score(b, "after", 0.8, edit=edit)
    with pytest.raises(ValueError, match=reason):
        compare(a, b)
