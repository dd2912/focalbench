"""Synthetic target checks for wrong grid topology and small ChArUco markers."""

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings, detect
from focalbench.detection import _saddles, regular_grid
from focalbench.measurements import symmetric_corners


def test_uneven_or_reversed_cells_require_an_independent_retry(monkeypatch):
    board = Board("checkerboard", 5, 4, 50)
    pattern = (4, 3)
    points = board.points(np.arange(12))[:, :2].astype(np.float32) + 19.5
    assert regular_grid(points, pattern) and regular_grid(points[::-1], pattern)
    for missed in (0.0, 1.0, 2.0, -1.0):
        q = points.copy()
        q[2, 0] = q[1, 0] + 50 * missed
        assert regular_grid(q, pattern) == (missed == 1)
    q = points.copy()
    q[[0, 5]] = q[[5, 0]]
    assert not regular_grid(q, pattern)
    monkeypatch.setattr(cv, "findChessboardCornersSB", lambda *a: (True, q[:, None]))
    good = detect(np.pad(board.render(50), 20, constant_values=255), board)
    assert good.usable and good.quality["recovered"] == "Uneven grid"
    # The ideal rendered crossing is half a pixel before the next square.
    # Allow 0.1 px interpolation error and either valid checkerboard orientation.
    if good.pixels[0, 0] > good.pixels[-1, 0]:
        points = points[::-1]
    np.testing.assert_allclose(good.pixels, points, atol=0.1, rtol=0)
    monkeypatch.setattr(cv, "findChessboardCorners", lambda *a: (True, q[:, None]))
    bad = detect(np.zeros((300, 300), np.uint8), board)
    assert not bad.usable and "crossed" in bad.problem and not len(bad.ids)


@pytest.mark.parametrize("legacy", [False, True])
def test_small_charuco_recovery_returns_measured_native_pixel_centers(legacy):
    board = Board("charuco", 5, 4, 50, 40, "6X6_250", first_id=17, legacy=legacy)
    # Different OpenCV releases decode different subsets of tiny markers.
    # Exercise the retry across several subpixel pitches and blur levels.
    recovered = []
    for pitch, sigma in [(16, 0.65), (18, 0.85), (20, 1.0), (24, 1.2)]:
        image = cv.resize(board.render(), (5 * pitch, 4 * pitch), interpolation=cv.INTER_AREA)
        image = np.pad(image, ((25, 25), (35, 35)), constant_values=235)
        image = cv.GaussianBlur(image, (5, 5), sigma)
        initial = detect(image, board)
        final = detect(image, board, **Settings(recover_markers=True).detection)
        if initial.usable:
            np.testing.assert_array_equal(initial.pixels, final.pixels)
        elif final.usable:
            assert initial.quality["retry_markers"] and final.quality["decoded_markers"] >= 3
            assert final.quality["recovered"] == "Small markers"
            expected = board.points(final.ids)[:, :2] * pitch / 50 + [34.5, 24.5]
            # Resizing must preserve original pixel centers. A missing half-pixel
            # adjustment at 3x would cause a 0.33 px bias along both axes.
            np.testing.assert_allclose(final.pixels, expected, rtol=0, atol=0.15)
            refined = detect(image, board, recover_markers=True, refine=True, weighted=True)
            np.testing.assert_array_equal(refined.raw_pixels, final.pixels)
            np.testing.assert_array_equal(refined.pixels, final.pixels)
            assert refined.information.shape == (len(final.ids), 2, 2)
            recovered.append(final)
    assert recovered


def test_homography_alone_cannot_fill_a_missing_saddle():
    board = Board()
    ids = np.arange(board.corner_count)
    points = board.points(ids)[:, :2] - 0.5
    h = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1.0]])
    image = board.render(25)
    assert _saddles(image, board, h, ids, points).all()
    image[20:30, 20:30] = 128
    valid = _saddles(image, board, h, ids, points)
    assert not valid[0] and valid[1:].all()
    assert not detect(np.zeros_like(image), board, recover_markers=True).usable


def test_symmetry_estimates_subpixel_locations_in_native_pixels():
    # Blur a continuous checker crossing with center at (28.3, 30.65).
    y, x = np.mgrid[:64, :64]
    xy = np.array([28.3, 30.65])
    g = 128 + 96 * np.tanh((x - xy[0]) / 1.7) * np.tanh((y - xy[1]) / 1.7)
    points = np.array([[27.55, 31.25], [2, 1]], dtype=float)
    measured = symmetric_corners(g.astype(np.uint8), points, 4)
    # The bilinear interpolant of the sampled smooth crossing has small phase bias.
    np.testing.assert_allclose(measured[0], xy, atol=0.04, rtol=0)
    np.testing.assert_array_equal(measured[1], points[1])
    np.testing.assert_array_equal(symmetric_corners(np.ones_like(g), points, 4), points)
    edge = np.where(x < xy[0], 192, 32).astype(np.uint8)
    np.testing.assert_array_equal(symmetric_corners(edge, points, 4), points)


def test_large_clean_markers_are_unchanged_and_refinement_keeps_raw_pixels():
    board = Board()
    image = np.pad(board.render(46), 22, constant_values=255)
    original = detect(image, board)
    optional = detect(image, board, recover_markers=True, weighted=True, refine=True)
    assert original.usable and optional.usable and "recovered" not in optional.quality
    np.testing.assert_array_equal(original.pixels, optional.original)
    assert np.isfinite(optional.information).all()
