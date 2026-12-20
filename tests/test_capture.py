"""Capture uses both a replayable offline path and a test double for the device boundary."""

from dataclasses import replace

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
    np.testing.assert_array_equal(goal.pixels, mesh[1:-1, 1:-1].reshape(-1, 2))
    assert goal.pixels.shape == (board.corner_count, 2)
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


def test_auto_capture_requires_an_observed_point_in_the_target_region(sample_fit):
    from focalbench.capture import Frame

    board, size = sample_fit.board, sample_fit.size
    _, center = guide_target(board, size, starter(board, size, 0), None)
    frame = Frame(np.zeros((1, 1)), center, 150, 20, 30)
    manual, reason = check_frame(frame, board, [], center, center, corner=((0, 0, 1, 1), 0))
    assert manual and "top left" in reason


def test_corner_prompts_follow_measured_points_and_cropped_sensor_axes(sample_fit):
    from focalbench.capture import corner_prompt
    from focalbench.grid import corner_box

    view = sample_fit.views[0]
    region = (0.2, 0.2, 0.8, 0.8)
    for zone in range(4):
        lo, hi = corner_box(view.size, region, zone)
        # The refined point is inside the box. The raw crossing determines
        # both the directions and whether auto capture can proceed.
        points = np.full_like(view.pixels, (lo + hi) / 2)
        measured = points.copy()
        measured[:] = [hi[0] + 5, lo[1] - 7]
        miss = replace(view, pixels=points, raw_pixels=measured)
        assert "7 px left and 9 px down" in corner_prompt(miss, region, zone)
        flipped = ("top right", "top left", "bottom right", "bottom left")[zone]
        assert corner_prompt(miss, region, zone, mirrored=True) == (
            f"Fill the {flipped} box. Move the pattern about 7 px right and 9 px down."
        )
        measured[0] = [lo[0] - 2, hi[1] + 1]
        assert "4 px right and 3 px up" in corner_prompt(miss, region, zone)
        assert "4 px left and 3 px up" in corner_prompt(miss, region, zone, mirrored=True)
        measured[0] = points[0]
        assert not corner_prompt(miss, region, zone)
        assert not corner_prompt(miss, region, zone, mirrored=True)
