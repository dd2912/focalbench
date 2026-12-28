"""Held-out model comparisons, regional support, ray shifts and independent span checks."""

import json
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings, calibrate
from focalbench.files import report
from focalbench.geometry import aligned_rays, ray_shift, unit_rays
from focalbench.guidance import plan_views, project_board, starter
from focalbench.poses import pose_distance
from focalbench.quality import (
    assessment,
    bootstrap,
    corner_masks,
    error_details,
    evaluate_checks,
    highest_p95,
    local_errors,
    pixel_grid,
    projection_samples,
    support,
)
from focalbench.selection import compare_models, grouped_folds, solve
from focalbench.validation import Reference, validate
from focalbench.workflow import analyze, run_session


def test_projection_samples_cover_the_sensor_and_propagate_free_terms(simulate):
    _, _, views = simulate("fisheye", noise=0.05)
    fit = calibrate(views, Board(), Settings(model="fisheye", fixed=("k4",)))
    grid, cov, indirect = projection_samples(fit)
    np.testing.assert_array_equal(grid, pixel_grid(fit.size))
    assert not indirect.any()
    # The inverse is checked at 1e-4 px, well below the simulated corner noise.
    rays = unit_rays(fit, grid)
    xy, jac, _ = fit.project(rays, np.zeros(6))
    np.testing.assert_allclose(xy, grid, atol=1e-4, rtol=0)
    j = jac[:, fit.settings.free].reshape(len(grid), 2, -1)
    np.testing.assert_allclose(cov, j @ fit.covariance @ j.transpose(0, 2, 1))
    cropped = (0.1, 0.2, 0.6, 0.8)
    xy, _, _ = projection_samples(fit, cropped)
    np.testing.assert_array_equal(xy, pixel_grid(fit.size, cropped))


def test_projection_samples_mark_unsupported_spline_coefficients(simulate):
    _, _, views = simulate(noise=0.05)
    # Keep only the right half of the training photos in sensor coordinates.
    restricted = []
    for view in views:
        keep = view.pixels[:, 0] > 510
        if keep.sum() >= 10:
            restricted.append(replace(view, ids=view.ids[keep], pixels=view.pixels[keep]))
    cfg = Settings(model="spline", fixed=("k3",), deformation="shared", spline_cells=4)
    xy, cov, extrapolated = projection_samples(calibrate(restricted, Board(), cfg))
    assert np.isfinite(cov).all()
    assert extrapolated[xy[:, 0] < 100].all()
    assert not extrapolated[(xy[:, 0] > 700) & (abs(xy[:, 1] - 375) < 50)].any()


def test_model_disagreement_refits_only_other_eligible_lenses(sample_fit):
    candidate = {
        "model": "pinhole",
        "fixed": [],
        "label": "Active",
        "eligible": True,
        "deformation": "flat",
    }
    rows = [
        candidate,
        dict(candidate, fixed=["k3"], label="Fixed k3"),
        dict(candidate, model="fisheye", label="Rejected", eligible=False),
    ]
    fit = replace(sample_fit, diagnostics={"comparison": {"candidates": rows}})
    result = analyze(fit, ["disagreement"])
    check = result.diagnostics["disagreement"]
    assert check["models"] == ["Fixed k3"]
    assert "disagreement" not in fit.diagnostics
    other = calibrate(fit.views, fit.board, replace(fit.settings, fixed=("k3",)))
    grid = pixel_grid(fit.size)
    expected = ray_shift(fit, grid, unit_rays(fit, grid), other)
    # Both refits use the same input, so only roundoff in pixel coordinates is expected.
    np.testing.assert_allclose(np.ravel(check["max_shift_px"]), expected, atol=1e-9)
    json.dumps(report(result), allow_nan=False)
    rows[1]["eligible"] = False
    with pytest.raises(ValueError, match="No other eligible"):
        analyze(fit, ["disagreement"])


def test_limit_counts_exclude_unmeasured_regions_and_include_exact_limit_as_within():
    size = (640, 480)
    points = np.array([[0, 0], [310, 199], [319, 201], [320, 205], [639, 479]])
    errors = np.array([5.0, 0.5, 0.7, 0.1, 6.0])
    region = (0.4, 0.4, 0.6, 0.6)
    values = support(points, size, region, errors, tolerance_px=0.5)
    assert values["points"] == 3
    assert values["points_over_limit"] == 1 and values["tolerance_px"] == 0.5
    empty = support(points, size, (0.1, 0.1, 0.2, 0.2), errors, tolerance_px=0.5)
    assert empty["points"] == empty["points_over_limit"] == 0
    assert empty["p95_px"] is None


def test_support_respects_region_edges_and_missing_values():
    size = (640, 480)
    pts = np.array(
        [[0, 0], [639, 0], [640, 30], [0, 479], [320, 240], [63.49, 47.49], [63.5, 47.49]]
    )
    result = support(pts, size, errors=np.arange(len(pts)))
    assert result["corner_counts"] == [2, 1, 1, 0]
    assert result["points"] == 6 and result["corner_p95_px"][-1] is None
    assert result["grid_p95_px"][-1][-1] is None
    local = local_errors(result, 5.5)
    # Both points straddling the corner-box boundary occupy the same grid cell.
    assert local["highest"] == {"row": 1, "column": 2, "points": 2, "p95_px": 5.95}
    assert local["above_tolerance"] == 1
    empty = support(pts, size, (0.1, 0.2, 0.2, 0.4), np.arange(len(pts)))
    assert local_errors(empty, 0.5)["highest"] is None
    assert highest_p95(empty) == ("Working area", None)
    assert highest_p95(result) == ("Working area", result["p95_px"])
    crop = support(pts, size, (0.25, 0.25, 0.75, 0.75))
    assert crop["points"] == 1 and crop["corner_counts"] == [0] * 4
    for region in [(0, 0, 1, 1), (0.1, 0.2, 0.9, 0.8)]:
        grid = pixel_grid(size, region)
        assert corner_masks(grid, size, region).sum() == 48


def test_training_and_review_use_identical_pixel_centers_on_grid_lines(sample_fit):
    pixels = np.array([[89.49, 99.5], [89.5, 99.49], [1079.5, 370], [0, 0]])
    view = replace(sample_fit.views[0], pixels=pixels)
    fit = replace(sample_fit, views=[view])
    area = support(pixels, fit.size)
    np.testing.assert_array_equal(fit.coverage(), area["grid"])
    assert area["points"] == 3


@pytest.mark.parametrize("model", ["pinhole", "rational", "fisheye"])
def test_fixed_orientation_compensation_and_inversion(simulate, model):
    _, _, views = simulate(model)
    fit = calibrate(views, Board(), Settings(model))
    pixels = pixel_grid(fit.size)
    rays = unit_rays(fit, pixels)
    rotation = cv.Rodrigues(np.array([0.04, -0.03, 0.01]))[0]
    np.testing.assert_allclose(aligned_rays(rays @ rotation, rays), rays, atol=1e-12)
    shift = ray_shift(fit, pixels, rays, fit)
    # A coherent rotation is intentionally absorbed, leaving only inversion roundoff.
    assert shift.max() < 1e-6


def test_bootstrap_is_repeatable_and_cancelable(simulate):
    _, _, views = simulate(noise=0.06)
    fit = calibrate(views, Board(), Settings(fixed=("k3",), samples=10, seed=86))
    original = fit.params.copy()
    one = bootstrap(fit)
    two = bootstrap(fit)
    assert one == two and one["usable"] == 10
    assert one["groups"] == len(views) and one["group_sizes"] == [1] * len(views)
    assert np.shape(one["p95_px"]) == (30, 40)
    assert 0 < one["center_median_px"] < one["peak_px"]
    assert one["peak_px"] != bootstrap(fit, 10, 11)["peak_px"]

    def cancel(i, *_):
        if i >= 1:
            raise InterruptedError()

    with pytest.raises(InterruptedError):
        analyze(fit, ["stability"], cancel, allow_partial=True)
    assert not fit.diagnostics
    np.testing.assert_array_equal(fit.params, original)


def test_stability_draws_each_burst_or_session_as_one_unit(sample_fit, monkeypatch):
    from collections import Counter

    batches = []
    views = sample_fit.views
    extra = replace(views[0], path=Path("repeat.png"), pixels=views[0].pixels + 0.1)
    fit = replace(sample_fit, views=[*views, extra])

    def record(batch, *_):
        batches.append(Counter(v.path for v in batch))
        return fit

    monkeypatch.setattr("focalbench.quality.calibrate", record)
    data = bootstrap(fit, 20)
    assert data["groups"] == len(views)
    assert data["group_sizes"] == [2] + [1] * (len(views) - 1)
    assert max(b[extra.path] for b in batches) >= 2
    assert all(b[views[0].path] == b[extra.path] for b in batches)
    assert all(sum(b.values()) == len(views) + b[extra.path] for b in batches)
    fit = replace(sample_fit, settings=Settings(group_by="folder"))
    with pytest.raises(ValueError, match="Only one group"):
        bootstrap(fit, 10)
    batches.clear()
    fit = replace(
        fit, views=[replace(v, path=Path(str(i // 2)) / v.path.name) for i, v in enumerate(views)]
    )
    data = bootstrap(fit, 10)
    assert data["groups"] == len(views) // 2 and data["group_by"] == "folder"
    assert all(
        b[a.path] == b[c.path] for b in batches for a, c in zip(fit.views[::2], fit.views[1::2])
    )


def test_replaying_the_same_photos_does_not_improve_repeatability(simulate):
    _, _, views = simulate(noise=0.06)
    fit = calibrate(views, Board(), Settings(fixed=("k3",)))
    copies = replace(
        fit,
        views=[v for view in views for v in (view, replace(view, path=Path("copy") / view.path))],
    )
    before, after = bootstrap(fit, 10), bootstrap(copies, 10)
    # Duplicating the full data set leaves a least-squares optimum unchanged.
    # Allow 0.0001 px for the optimizer's initialization and stopping criteria.
    np.testing.assert_allclose(after["p95_px"], before["p95_px"], rtol=0, atol=1e-4)


@pytest.mark.parametrize("model", ["stereographic", "fisheye", "pinhole", "rational", "spline"])
def test_bootstrap_marks_missing_cells_and_blocks_a_pass(sample_fit, monkeypatch, model):
    from focalbench.spline import Spline

    # Force the same circular field on every refit. A perfect repeat has
    # effectively zero shift wherever there are rays, including the center.
    settings = Settings(model)
    params = np.zeros(len(settings.names))
    params[:5] = [400.0, 400, 540, 400, -0.2]
    fit = replace(
        sample_fit,
        params=params,
        settings=settings,
        spline=Spline.create(sample_fit.size, 4) if model == "spline" else None,
    )
    with pytest.raises(ValueError):
        unit_rays(fit, pixel_grid(fit.size))
    monkeypatch.setattr("focalbench.quality.calibrate", lambda *_: fit)
    data = bootstrap(fit, 10)
    assert 0 < data["missing_cells"] < 1200
    assert data["p95_px"][0][0] is None and data["corners_median_px"] is None
    assert data["center_median_px"] < 1e-7
    assert data["missing_cells"] == sum(x is None for r in data["p95_px"] for x in r)
    assert any("every refit" in m for m in assessment(fit, stability=data)["issues"])
    json.dumps(data, allow_nan=False)


def test_largest_corner_and_recurring_offsets_give_each_pose_one_vote(sample_fit):
    # All corners lie in one cell. Three shots at the first pose would bias
    # a per-image average. The last two positions are over 1.2% diagonally away.
    points = np.indices((3, 3)).reshape(2, -1).T.astype(float) * 3
    views = [
        replace(
            sample_fit.views[0],
            path=Path(f"shot-{i}.png"),
            pixels=points + [offset, 15],
            ids=np.arange(len(points)),
        )
        for i, offset in enumerate([10, 10.1, 10.2, 36, 62])
    ]
    errors = [np.full_like(points, [v, 0.0]) for v in (1, 1, 1, -1, 0)]
    errors[-1][3] = [0.0, 2.7]
    fit = replace(sample_fit, views=views, residuals=errors)
    result = error_details(fit)
    largest = result["largest"]
    assert largest["image"] == "shot-4.png" and largest["corner_id"] == 3
    assert largest["error_px"] == 2.7 and largest["delta_px"] == [0, 2.7]
    assert largest["measured_px"] == views[-1].pixels[3].tolist()
    (cell,) = result["pose_means_12x8"]
    assert (cell["poses"], cell["row"], cell["column"]) == (3, 1, 1)
    np.testing.assert_allclose(cell["mean_delta_px"], [0, 0.1], rtol=0, atol=1e-14)
    sparse = replace(fit, views=views[:-1], residuals=errors[:-1])
    assert not error_details(sparse)["pose_means_12x8"]


def test_separate_corner_coverage_and_error_affect_verdict():
    area = {"occupied": 96, "p95_px": 0.1, "corner_counts": [10] * 4, "corner_p95_px": [0.1] * 4}
    check = {"views": [{}, {}, {}], "support": area, "crossfit": {}, "crossfit_support": area}
    stability = {"usable": 60, "requested": 60, "peak_px": 0.1}

    def issues():
        return evaluate_checks(Settings(), area, [], check, stability)["issues"]

    assert not issues()
    check["skipped"] = [{"image": "blur.jpg", "reason": "No target"}]
    assert any("skipped" in msg for msg in issues())
    check["skipped"] = []
    check["crossfit_views"] = 2
    assert any("lacked enough" in msg for msg in issues())
    check["crossfit_views"] = 3
    check["crossfit_support"] = dict(area, corner_p95_px=[0.1, 0.1, 0.1, 0.51])
    assert any("kept out" in msg and "Bottom right P95 is 0.5100 px" in msg for msg in issues())
    check["crossfit_support"] = None
    assert any("Separate corners lack" in msg for msg in issues())


def test_passing_new_photos_cannot_hide_a_failed_training_corner():
    area = {"occupied": 96, "p95_px": 0.1, "corner_counts": [10] * 4, "corner_p95_px": [0.1] * 4}
    check = {"views": [{}, {}, {}], "support": area, "crossfit": {}, "crossfit_support": area}
    stability = {"usable": 60, "requested": 60, "peak_px": 0.1}
    train = dict(area, corner_p95_px=[0.1, 0.5, 0.1, 0.1])
    assert evaluate_checks(Settings(), train, [], check, stability)["meets_checks"]
    train["corner_p95_px"][1] = 0.8
    verdict = evaluate_checks(Settings(), train, [], check, stability)
    assert not verdict["meets_checks"]
    assert verdict["issues"] == [
        "Fitted photos · Top right P95 is 0.8000 px, above your 0.5 px limit."
    ]
    for invalid in [None, np.nan, -1.0]:
        train["corner_p95_px"][1] = invalid
        assert not evaluate_checks(Settings(), train, [], check, stability)["meets_checks"]


def test_grouped_folds_keep_sessions_and_duplicates_together(simulate):
    _, _, views = simulate()
    photos = [replace(v, path=Path(str(i // 3)) / v.path) for i, v in enumerate(views)]
    near = replace(photos[0], path=Path("held/duplicate.png"), pixels=views[0].pixels + 1)
    photos.append(near)
    cfg = Settings(group_by="folder")
    folds = grouped_folds(photos, Board(), cfg)
    assert len(folds) == 4
    assert any(set(f) == {0, 1, 2, 12} for f in folds)
    assert sorted(i for f in folds for i in f) == list(range(13))
    with pytest.raises(ValueError, match="four distinct groups"):
        grouped_folds(views, Board(), cfg)
    full = Board("checkerboard")
    ids = np.arange(full.corner_count)
    a = replace(views[0], ids=ids, pixels=full.points(ids)[:, :2])
    assert pose_distance(a, replace(a, pixels=a.pixels[::-1]), full) == 0


def test_automatic_selection_scores_common_views_and_keeps_inputs(simulate):
    _, _, views = simulate(noise=0.035)
    baseline = views[0].pixels.copy()
    cfg = Settings(mode="automatic", folds=3)
    fit = run_session(views, Board(), cfg, guide=False, stability=False)
    data = fit.diagnostics["selection"]
    successful = [c for c in data["candidates"] if c["eligible"]]
    assert successful and data["selected"] in {c["label"] for c in successful}
    held = lambda c: [g["held_out"] for g in c["folds"]]
    assert all(held(c) == held(successful[0]) for c in successful)
    assert sorted(name for f in held(successful[0]) for name in f) == [v.path.name for v in views]
    assert all(c["model"] != "spline" for c in data["candidates"])
    np.testing.assert_array_equal(views[0].pixels, baseline)
    fallback = solve(views[:4], Board(), cfg)
    assert fallback.settings.fixed == ("k3",)
    assert "fallback" in fallback.diagnostics["selection"]
    with pytest.raises(ValueError, match="six"):
        compare_models(views[:4], Board())


def test_training_only_outlier_screen_and_independent_signatures(simulate, monkeypatch):
    _, _, views = simulate(noise=0.04)
    # A second capture at a previously covered pose with large independent outliers.
    rng = np.random.default_rng(94)
    poor = replace(
        views[0],
        path=Path("bad.png"),
        pixels=views[0].pixels + rng.normal(0, 2, views[0].pixels.shape),
    )
    data = views + [poor]
    cfg = Settings(mode="automatic", folds=3)
    fit = solve(data, Board(), cfg)
    assert fit.diagnostics["selection"]["excluded"][0]["image"] == "bad.png"
    assert len(fit.views) == 12 and len(data) == 13
    monkeypatch.setattr("focalbench.validation.detect_files", lambda *_: [poor])
    with pytest.raises(ValueError, match="Identical"):
        validate(report(fit), [])
    unfiltered = solve(data, Board(), replace(cfg, auto_filter=False))
    assert len(unfiltered.views) == 13


def test_plan_is_distorted_in_frame_and_never_changes_support(sample_fit):
    before = sample_fit.coverage()
    result = plan_views(sample_fit, attempts=60)
    assert result == plan_views(sample_fit, attempts=60)
    assert result["candidates"] >= 4 and len(result["suggestions"]) == 4
    for s in result["suggestions"]:
        uv = project_board(sample_fit.board, sample_fit.size, np.asarray(s["pose"]), sample_fit)
        assert (uv > 0).all() and (uv < sample_fit.size).all()
        pts = uv[1:-1, 1:-1].reshape(-1, 2)
        assert corner_masks(pts, sample_fit.size).sum(axis=1).tolist() == s["added"]
        assert s["predicted_spread_ratio"] < 1
    np.testing.assert_array_equal(sample_fit.coverage(), before)
    for i in range(6):
        start = starter(Board(), (640, 480), i)
        xy = project_board(Board(), (640, 480), np.asarray(start["pose"]))
        assert (xy > 0).all() and (xy < [640, 480]).all()


def test_measured_span_uses_disjoint_anchors_and_detects_scale(monkeypatch, simulate):
    _, _, views = simulate()
    board = Board()
    fit = calibrate(views[:-2], board)
    view = views[-1]
    a, b = map(int, (view.ids[0], view.ids[-1]))
    length = np.linalg.norm(np.diff(board.points([a, b]), axis=0))
    ref = Reference(a, b, float(length), 0.01, 0.03)
    monkeypatch.setattr("focalbench.validation.detect_files", lambda *_: [view])
    result = validate(report(fit), [], reference=ref)
    metric = result["geometry"]
    assert metric["checks"][0]["anchors"] == len(view.ids) - 2
    assert metric["within_tolerance"] and metric["rms_mm"] < 1e-4
    assert result["crossfit"]["rms_px"] < 1e-4
    wrong = validate(report(fit), [], reference=replace(ref, distance_mm=length + 1.0))
    assert wrong["geometry"]["rms_mm"] == pytest.approx(1.0, abs=1e-4)
    assert not wrong["geometry"]["within_tolerance"]
    assert not assessment(fit, wrong)["meets_checks"]
    with pytest.raises(ValueError, match="outside"):
        validate(report(fit), [], reference=replace(ref, second=200))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"region": (0.4, 0, 0.4, 0.5)},
        {"region": (-0.1, 0, 1, 1)},
        {"samples": 3},
        {"seed": -1},
        {"smoothing": 0},
        {"deformation": "other"},
        {"mode": "bad"},
        {"bow_sigma_mm": 0},
    ],
)
def test_options_validate_limits(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_guide_hits_inside_crop_and_avoids_recommending_saved_poses(sample_fit):
    from focalbench.guidance import guide_target
    from focalbench.poses import MIN_CAPTURE_DISTANCE

    cfg = replace(sample_fit.settings, region=(0.2, 0.2, 0.8, 0.8))
    fit = replace(sample_fit, settings=cfg)
    data = plan_views(fit, attempts=80)
    assert {s["zone"] for s in data["suggestions"] if s["added"][s["zone"]]} == set(range(4))
    targets = []
    poses = []
    for spec in data["suggestions"]:
        _, target = guide_target(fit.board, fit.size, spec, fit)
        targets.append(target)
        poses.append(spec["pose"])
    updated = replace(fit, views=[*fit.views, *targets], poses=np.vstack([fit.poses, poses]))
    new = plan_views(updated, attempts=80)
    for spec in new["suggestions"]:
        _, target = guide_target(fit.board, fit.size, spec, updated)
        assert all(
            pose_distance(target, v, fit.board) >= MIN_CAPTURE_DISTANCE for v in updated.views
        )


def test_repeated_validation_poses_do_not_count_as_independent(monkeypatch, simulate):
    _, _, views = simulate()
    fit = calibrate(views[:8], Board())
    a = views[0]
    b = views[-1]
    burst = [replace(a, pixels=a.pixels + 0.01), b, replace(b, pixels=b.pixels + 0.1)]
    monkeypatch.setattr("focalbench.validation.detect_files", lambda *_: burst)
    out = validate(report(fit), [])
    assert len(out["views"]) == 3 and out["independent_pose_groups"] == 1
    assert out["training_pose_matches"] == [a.path.name]
    assert out["assessment"] == assessment(fit, out)
    assert any("three independent" in issue for issue in out["assessment"]["issues"])
    assert any("training poses" in issue for issue in out["assessment"]["issues"])
    fit.diagnostics["validation"] = out
    fit.settings = replace(fit.settings, samples=10)
    reviewed = analyze(fit, ["stability"])
    assert reviewed.diagnostics["validation"]["assessment"] == reviewed.diagnostics["assessment"]
    assert "Run a stability check." not in reviewed.diagnostics["assessment"]["issues"]
    assert "Run a stability check." in fit.diagnostics["validation"]["assessment"]["issues"]


@pytest.mark.parametrize(
    "model,shape", [("pinhole", "shared"), ("spline", "per_view"), ("stereographic", "shared")]
)
def test_plan_respects_fitted_print_and_joint_uncertainty(model, shape):
    from focalbench.benchmark import Scenario, synthetic_views
    from focalbench.calibration import bent_points, fit_information

    board, views = synthetic_views(
        Scenario(bow_mm=0.4, variation_mm=0.0, ripple_px=0.0, noise_px=0.04),
        np.random.default_rng(2),
    )
    cfg = Settings(model=model, fixed=("k3",), weighted=True, deformation=shape, spline_cells=4)
    fit = calibrate(views, board, cfg)
    h = fit_information(fit)
    # The undamped normal equations must recover the solver's marginalized
    # covariance up to its scalar residual variance. Allow for mixed-unit inversion.
    inv = np.linalg.inv(h)[: len(cfg.free), : len(cfg.free)]
    np.testing.assert_allclose(
        inv / inv[0, 0], fit.covariance / fit.covariance[0, 0], rtol=2e-6, atol=1e-8
    )
    plan = plan_views(fit, attempts=24)
    assert plan["expected_bow_mm"] == pytest.approx(np.median(fit.bows_mm))
    assert 0.9 < plan["variance_retained"] <= 1
    assert plan["planning_modes"] == min(24, len(h))
    p = np.array(plan["suggestions"][0]["pose"])
    overlay = project_board(board, fit.size, p, fit)
    xyz = bent_points(board.points(np.arange(board.corner_count)), board, plan["expected_bow_mm"])
    # Live overlay and solver should agree up to double-precision roundoff.
    np.testing.assert_allclose(
        overlay[1:-1, 1:-1].reshape(-1, 2), fit.project(xyz, p)[0], atol=1e-9, rtol=0
    )


def test_validation_on_alternate_flat_print_and_legacy_report(simulate, monkeypatch):
    from focalbench import View

    k, d, views = simulate()
    fit = calibrate(views, Board())
    data = report(fit)
    for key in ("support", "diagnostics", "detection", "spline", "bow_mm"):
        data.pop(key)
    data["settings"] = {
        k: data["settings"][k] for k in ("model", "iterations", "huber_px", "fixed")
    }
    target = Board("checkerboard", 7, 8, 23)
    ids = np.arange(target.corner_count)
    xyz = target.points(ids)
    uv = cv.projectPoints(xyz, np.array([0.2, 0.1, -0.1]), np.array([-60.0, -120.0, 420.0]), k, d)[
        0
    ].reshape(-1, 2)
    view = View(Path("new-print.png"), fit.size, ids, uv)
    monkeypatch.setattr(
        "focalbench.validation.detect_files", lambda _, b, progress: [view] if b == target else []
    )
    length = float(np.linalg.norm(xyz[0] - xyz[-1]))
    ref = Reference(0, len(ids) - 1, length, 0.05, 0.1)
    check = validate(data, [], board=target, reference=ref)
    assert check["geometry"]["within_tolerance"]
    # Noise-free independent projection plus solver convergence error.
    assert check["geometry"]["rms_mm"] < 1e-4
    assert not any("Re-export" in item for item in check["assessment"]["issues"])
    assert not any("Regional error data" in item for item in check["assessment"]["issues"])
    for v in data["views"]:
        v["residual_measured_minus_projected_px"] = [[1.0, 0.0]] * len(v["corner_ids"])
    flagged = validate(data, [], board=target, reference=ref)
    assert any(
        "Fitted photos · Working area P95 is 1.0000" in issue
        for issue in flagged["assessment"]["issues"]
    )
    tighter = validate(data, [], board=target, reference=replace(ref, tolerance_mm=0.04))
    assert not tighter["geometry"]["within_tolerance"]
    assert any("millimetre" in issue for issue in tighter["assessment"]["issues"])
