"""Independent checks on the 2D grid before it is allowed into a camera fit."""

import cv2 as cv
import numpy as np

from .measurements import symmetric_corners


def regular_grid(corners, pattern):
    """Allow perspective and curved rows. Reject a skipped line, reversal or folded cell."""
    cols, rows = pattern
    grid = np.asarray(corners, dtype=float).reshape(rows, cols, 2)
    if not np.isfinite(grid).all():
        return False
    for points in (grid, grid.transpose(1, 0, 2)):
        steps = np.diff(points, axis=1)
        pitch = np.linalg.norm(steps, axis=2)
        if np.any(pitch < 1):
            return False
        ratios = pitch[:, 1:] / pitch[:, :-1]
        cosine = np.sum(steps[:, :-1] * steps[:, 1:], axis=2) / (pitch[:, 1:] * pitch[:, :-1])
        # A missing line doubles the pitch. A 60% jump or 45° turn in a
        # single step deserves a second detector even at a wide-angle edge.
        if np.any((ratios > 1.6) | (ratios < 1 / 1.6) | (cosine < np.sqrt(0.5))):
            return False
    loop = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=2)
    edges = np.roll(loop, -1, axis=2) - loop
    dx, dy = edges[..., 0], edges[..., 1]
    area = dx * np.roll(dy, -1, axis=2) - dy * np.roll(dx, -1, axis=2)
    return bool(np.all(area > 0) or np.all(area < 0))


def retry_checkerboard(gray, pattern):
    """Use a contour-based detector independently of the sector-based detector."""
    found, corners = cv.findChessboardCorners(gray, pattern)
    if not found or not regular_grid(corners, pattern):
        return None
    grid = corners.reshape(pattern[1], pattern[0], 2)
    pitch = min(np.linalg.norm(np.diff(grid, axis=i), axis=2).min() for i in (0, 1))
    radius = int(np.clip(0.3 * pitch, 2, 9))
    cv.cornerSubPix(
        gray,
        corners,
        (radius, radius),
        (-1, -1),
        (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 1e-4),
    )
    return corners if regular_grid(corners, pattern) else None


def _marker_crop(gray, markers, marker_ids, board):
    if marker_ids is None:
        return None
    valid = (marker_ids.ravel() >= board.first_id) & (
        marker_ids.ravel() < board.first_id + board.marker_count
    )
    if not valid.any():
        return None
    points = np.asarray(markers).reshape(-1, 4, 2)[valid]
    size = np.median(np.linalg.norm(np.roll(points, -1, axis=1) - points, axis=2))
    pitch = size * board.square_mm / board.marker_mm
    pad = min(6 * pitch, 240)
    low = np.maximum(0, np.floor(points.min(axis=(0, 1)) - pad).astype(int))
    high = np.minimum(gray.shape[::-1], np.ceil(points.max(axis=(0, 1)) + pad).astype(int))
    if size > 48 or np.prod(high - low) > 600_000:
        return None
    x, y = low
    return gray[y : high[1], x : high[0]], low


def _saddles(gray, board, homography, ids, pixels):
    """Require a dark-light saddle at each measured crossing on the original image."""
    half = min(0.2, 0.38 * (1 - board.marker_mm / board.square_mm)) * board.square_mm
    obj = board.points(ids)[:, :2]
    offsets = half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]])
    probes = cv.perspectiveTransform(
        (obj[:, None] + offsets).reshape(-1, 1, 2), homography
    ).reshape(-1, 5, 2)
    center = probes[:, 4]
    samples = probes[:, :4] + (pixels - center)[:, None]
    valid = ((samples >= 0) & (samples < np.array(gray.shape[::-1]) - 1)).all(axis=(1, 2))
    levels = cv.remap(gray, samples.astype(np.float32), None, cv.INTER_LINEAR).astype(float)
    row, col = np.divmod(ids, board.columns - 1)
    black = (row + col + int(board.legacy and board.rows % 2 == 0)) % 2 == 0
    contrast = np.where(
        black,
        levels[:, 1::2].min(axis=1) - levels[:, ::2].max(axis=1),
        levels[:, ::2].min(axis=1) - levels[:, 1::2].max(axis=1),
    )
    # A missing or covered intersection cannot be supplied by the homography.
    distance = np.linalg.norm(pixels - center, axis=1)
    radius = np.linalg.norm(probes[:, :4] - center[:, None], axis=2).mean(axis=1)
    return valid & (contrast >= 12) & (distance <= np.maximum(1.5, radius))


def recover_charuco(gray, board, markers, marker_ids):
    """Retry small, partially decoded boards using local contrast and enlarged pixels.

    The planar map is only a consistency check. All returned coordinates are
    measured by the corner detector and converted back to original pixel centers.
    """
    cropped = _marker_crop(gray, markers, marker_ids, board)
    if cropped is None:
        return None
    crop, origin = cropped
    sharp = cv.addWeighted(crop, 2, cv.GaussianBlur(crop, (5, 5), 1.3), -1, 0)
    zoom = 3
    enlarged = cv.resize(sharp, None, fx=zoom, fy=zoom, interpolation=cv.INTER_CUBIC)
    target = board.charuco()
    params = cv.aruco.CharucoParameters()
    params.minMarkers = 1
    corners, ids, detected, numbers = cv.aruco.CharucoDetector(target, params).detectBoard(enlarged)
    if ids is None or numbers is None or len(ids) < 6:
        return None
    numbers = numbers.ravel() - board.first_id
    keep = (numbers >= 0) & (numbers < board.marker_count)
    matched = numbers[keep]
    if len(matched) < 3 or len(np.unique(matched)) != len(matched):
        return None
    obj = np.asarray(target.getObjPoints())[matched, :, :2].reshape(-1, 2)
    measured = (np.asarray(detected).reshape(-1, 4, 2)[keep] + 0.5) / zoom - 0.5 + origin
    matrix, _ = cv.findHomography(obj, measured.reshape(-1, 2))
    if matrix is None:
        return None
    projected = cv.perspectiveTransform(obj[:, None], matrix).reshape(-1, 4, 2)
    marker_width = np.median(np.linalg.norm(np.roll(measured, -1, axis=1) - measured, axis=2))
    if np.max(np.linalg.norm(projected - measured, axis=2)) > max(1.5, 0.12 * marker_width):
        return None
    xy = (corners.reshape(-1, 2) + 0.5) / zoom - 0.5 + origin
    ids = ids.ravel()
    valid = _saddles(gray, board, matrix, ids, xy)
    if valid.sum() < 6:
        return None
    # Upsampling helps decode small markers. Return to the native sensor
    # intensities for localization, absorbing neither the resize nor sharpening.
    refined = symmetric_corners(gray, xy[valid], 4)
    return refined, ids[valid], len(matched)
