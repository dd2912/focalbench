"""Capture uses both a replayable offline path and a test double for the device boundary."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from focalbench import Board, Settings
from focalbench.board import read_image
from focalbench.capture import check_frame, inspect_frame, replan, store_frame
from focalbench.guidance import guide_target, starter


def test_original_frame_save_is_lossless_and_exclusive(samples, tmp_path):
    image = read_image(samples[0])
    board = Board()
    frame = inspect_frame(image, board, Settings(refine=True))
    assert frame.contrast > 45 and frame.sharpness > 5 and frame.pitch_px > 7
    assert frame.view.raw_pixels is not None
    saved = store_frame(frame, tmp_path / "frames")
    second = store_frame(frame, tmp_path / "frames")
    assert saved.path != second.path
    for view in [saved, second]:
        np.testing.assert_array_equal(image, read_image(view.path))
    assert check_frame(frame, board, [saved])[0] is False
    assert check_frame(frame, board, [replace(saved, size=(80, 60))])[0] is False
    assert check_frame(frame, board, [], frame.view, frame.view) == (True, "")
    assert "contrast" in check_frame(replace(frame, contrast=10), board, [])[1]
    assert "focus" in check_frame(replace(frame, sharpness=1), board, [])[1]
    assert "still" in check_frame(frame, board, [])[1]
    assert "closer" in check_frame(replace(frame, pitch_px=2), board, [])[1]
    missing = inspect_frame(np.zeros_like(image), board, Settings())
    assert check_frame(missing, board, [])[0] is False
    with pytest.raises(ValueError):
        store_frame(missing, tmp_path)


def test_live_preview_uses_distinct_poses_and_original_resolution(samples):
    board = Board()
    cfg = Settings()
    frames = [inspect_frame(read_image(p), board, cfg) for p in samples[:6]]
    fit, specs = replan([f.view for f in frames], board, cfg, None)
    assert specs and fit.size == frames[0].view.size
    mesh, goal = guide_target(board, fit.size, specs[0], fit)
    np.testing.assert_array_equal(goal.pixels, mesh[1:-1, 1:-1].reshape(-1, 2)[goal.ids])
    assert goal.usable and ((goal.pixels >= 0) & (goal.pixels < fit.size)).all()
    assert check_frame(frames[0], board, [], frames[0].view, goal)[1]
    assert replan([], board, cfg, None) == (None, [])
    mesh, goal = guide_target(board, fit.size, starter(board, fit.size, 0), None)
    assert np.isfinite(mesh).all()


def test_live_directions_use_only_visible_ids_and_preview_axes(sample_fit):
    from focalbench.capture import Frame

    board = sample_fit.board
    size = np.array(sample_fit.size)
    _, goal = guide_target(board, sample_fit.size, starter(board, size, 0), None)
    # A left-hand fragment at the intended pose has a different centroid to the whole target.
    ids = np.flatnonzero(goal.ids % (board.columns - 1) < 3)
    pts = goal.pixels[ids]

    def prompt(observed, *, mirrored=False):
        view = replace(goal, ids=ids, pixels=observed)
        frame = Frame(np.zeros((1, 1)), view, 90, 10, 10)
        return check_frame(frame, board, [], view, goal, mirrored=mirrored)[1]

    assert prompt(pts) == ""
    assert "right" in prompt(pts - size * [0.2, 0])
    assert "left" in prompt(pts + size * [0.2, 0])
    assert "down" in prompt(pts - size * [0, 0.2])
    assert "up" in prompt(pts + size * [0, 0.2])
    assert prompt(pts, mirrored=True) == ""
    assert "left" in prompt(pts - size * [0.2, 0], mirrored=True)
    assert "right" in prompt(pts + size * [0.2, 0], mirrored=True)
    assert "up" in prompt(pts + size * [0, 0.2], mirrored=True)
    assert "down" in prompt(pts - size * [0, 0.2], mirrored=True)
    middle = pts.mean(axis=0)
    assert "closer" in prompt(middle + 0.1 * (pts - middle))
    assert "farther" in prompt(middle + 2 * (pts - middle))
    assert "tilt" in prompt(2 * middle - pts)


def test_small_translation_outside_the_alignment_limit_prompts_a_move_in_preview_axes():
    from focalbench.capture import Frame

    board, size = Board(), (640, 480)
    _, goal = guide_target(board, size, starter(board, size, 0), None)
    # A distant board tolerates less than 4% of the frame width in lateral motion.
    small = replace(goal, pixels=(goal.pixels - [320, 240]) * 0.5 + [320, 240])
    moved = replace(small, pixels=small.pixels + [16, 0])
    frame = Frame(np.zeros((1, 1)), moved, 90, 10, 10)
    for mirrored, direction in [(False, "left"), (True, "right")]:
        manual, reason = check_frame(frame, board, [], moved, small, mirrored=mirrored)
        assert manual and reason == f"Move the pattern {direction} in the preview."


def test_auto_capture_accepts_aligned_partial_board_even_if_corner_is_clipped():
    from pathlib import Path

    from focalbench import View
    from focalbench.capture import Frame

    # The visible fragment starts at the second interior row and column.
    board = Board(columns=11, rows=9)
    y, x = np.mgrid[1:8, 1:10]
    ids = (10 * y + x).ravel()
    xy = np.column_stack((x.ravel(), y.ravel())) * 40.0
    goal = View(Path("guide"), (640, 480), ids, xy)
    # Clipping the only crossing in the corner still leaves a good alignment.
    view = replace(goal, ids=ids[1:], pixels=xy[1:] - [6, 5])
    frame = Frame(np.zeros((1, 1)), view, 100, 20, 40)
    for mirrored in (False, True):
        assert check_frame(frame, board, [], view, goal, mirrored=mirrored) == (True, "")


def test_live_replanning_spreads_measurements_and_avoids_repeats(sample_fit):
    from focalbench.grid import cell_indices, counts
    from focalbench.guidance import plan_views
    from focalbench.poses import MIN_CAPTURE_DISTANCE, pose_distance

    fit = sample_fit
    # Add ideal projections at the selected poses. This isolates the feedback
    # loop from detector noise without changing the original calibration.
    selected = []
    for _ in range(8):
        choices = plan_views(fit, live=True, attempts=64)["suggestions"]
        assert len({s["zone"] for s in choices}) == len(choices)
        spec = choices[0]
        selected.append(spec["zone"])
        if len(choices) == 4:
            # Following the outline anywhere on one side twice must break
            # the top/bottom loop, even if both boxes are still empty.
            last = [v.pixels[:, 0].mean() >= fit.size[0] / 2 for v in fit.views[-2:]]
            if last[0] == last[1]:
                assert (spec["zone"] % 2) != last[0]
        _, goal = guide_target(fit.board, fit.size, spec, fit)
        assert all(pose_distance(goal, v, fit.board) >= 2 * MIN_CAPTURE_DISTANCE for v in fit.views)
        fit = replace(fit, views=[*fit.views, goal], poses=np.vstack([fit.poses, spec["pose"]]))
    assert set(selected) == set(range(4))
    assert all(a != b for a, b in pairwise(selected))
    points = np.vstack([view.pixels for view in fit.views])
    quadrants = counts(cell_indices(points, fit.size, cols=2, rows=2), 2, 2)
    assert quadrants.min() > 0.15 * quadrants.sum()


def test_live_planner_recovers_sparse_half_even_with_every_cell_filled(sample_fit):
    from focalbench.guidance import plan_views

    fit = sample_fit
    # All 96 cells and all four boxes have repeated measurements, but most saved
    # views are on the left. The old binary coverage goal could not see this.
    views = []
    for i, view in enumerate(fit.views):
        xy = view.pixels.copy()
        xy[:, 0] *= 0.45
        if i < 3:
            cells = np.arange(32 * i, 32 * i + 32)
            xy[:32] = (np.column_stack((cells % 12, cells // 12)) + 0.5) * fit.size / [12, 8]
            xy[32:36] = (
                np.array([[0.05, 0.05], [0.95, 0.05], [0.05, 0.95], [0.95, 0.95]]) * fit.size
            )
        views.append(replace(view, pixels=xy))
    fit = replace(fit, views=views)
    plan = plan_views(fit, live=True, attempts=64)
    assert all(plan["before"])
    spec = plan["suggestions"][0]
    assert spec["zone"] in (1, 3)
    assert spec["area"] and spec["new_cells"] == 0


def test_corner_poses_count_distinct_measured_placements_in_the_working_area(sample_fit):
    from focalbench.guidance import corner_pose_counts

    region = (0.1, 0.1, 0.9, 0.9)
    view = sample_fit.views[0]
    xy = np.full_like(view.pixels, np.asarray(view.size) / 2)
    xy[:3] = np.array([[0.12, 0.12], [0.15, 0.14], [0.02, 0.02]]) * view.size
    first = replace(view, pixels=xy, raw_pixels=None)
    duplicate = replace(first, pixels=xy + 0.5)
    # Two crossings and two almost identical frames represent just one placement.
    counts = corner_pose_counts([first, duplicate], sample_fit.board, region)
    np.testing.assert_array_equal(counts, [1, 0, 0, 0])
    distinct = replace(first, pixels=xy + [24, 0])
    counts = corner_pose_counts([first, duplicate, distinct], sample_fit.board, region)
    np.testing.assert_array_equal(counts, [2, 0, 0, 0])


def test_live_checkerboard_stays_fully_on_screen(sample_fit):
    from focalbench.guidance import corner_pose_goal, plan_views

    fit = replace(sample_fit, board=replace(sample_fit.board, kind="checkerboard"))
    assert corner_pose_goal(fit.board) == 1
    for spec in plan_views(fit, attempts=64, live=True)["suggestions"]:
        mesh, goal = guide_target(fit.board, fit.size, spec, fit)
        assert ((mesh >= 0) & (mesh < fit.size)).all()
        assert len(goal.ids) == fit.board.corner_count


def test_duplicate_feedback_still_explains_the_next_move(sample_fit):
    from focalbench.capture import Frame, alignment

    goal = sample_fit.views[0]
    view = replace(goal, pixels=goal.pixels + [90, 0])
    frame = Frame(np.zeros((1, 1)), view, 90, 10, 10)
    for mirror, direction in [(False, "left"), (True, "right")]:
        ok, message = check_frame(frame, sample_fit.board, [view], goal=goal, mirrored=mirror)
        assert not ok and "already saved" in message and direction in message
    # A quarter turn in sensor axes is clockwise. Reflection reverses it.
    xy = goal.pixels - goal.pixels.mean(axis=0)
    rotated = replace(goal, pixels=xy[:, ::-1] * [1, -1] + goal.pixels.mean(axis=0))
    _, _, scale, turn = alignment(rotated, goal, sample_fit.board)
    assert scale == pytest.approx(1.0) and turn == pytest.approx(90)
    frame.view = rotated
    assert (
        "counterclockwise" in check_frame(frame, sample_fit.board, [], goal=goal, mirrored=True)[1]
    )
