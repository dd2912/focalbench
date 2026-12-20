"""Detector-local estimates of checker spacing and directional precision."""

import cv2 as cv
import numpy as np


def spacing(view, board):
    """Minimum pitch in pixels to a topological neighbor, including partial boards."""
    stride = board.columns - 1
    grid = np.full((board.rows + 1, stride + 2, 2), np.nan)
    i, j = np.divmod(view.ids, stride)
    i, j = i + 1, j + 1
    grid[i, j] = view.pixels
    lengths = []
    for di, dj in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        lengths.append(np.linalg.norm(grid[i + di, j + dj] - view.pixels, axis=1))
    # A disconnected ChArUco detection has no reliable pitch for a larger window.
    return np.fmin.reduce(np.vstack([*lengths, np.full(len(i), np.inf)]))


def _windows(view, board):
    pitch = spacing(view, board)
    factor = 0.4
    if board.kind == "charuco":
        # The black marker edge must stay outside the refinement patch.
        factor = min(factor, 0.45 * (1 - board.marker_mm / board.square_mm))
    return np.clip(np.rint(factor * np.where(np.isfinite(pitch), pitch, 0)), 0, 9).astype(int)


def _sample(gray, xy):
    """Bilinear luminance and its derivatives in the original pixel frame."""
    x, y = xy.astype(int).transpose(2, 0, 1)
    dx, dy = xy.transpose(2, 0, 1) - [x, y]
    a = gray[y, x].astype(float)
    b = gray[y, x + 1] - a
    c = gray[y + 1, x] - a
    d = gray[y + 1, x + 1] - a - b - c
    return a + b * dx + c * dy + d * dx * dy, np.stack((b + d * dy, c + d * dx), axis=2)


def symmetric_corners(gray, pixels, radius):
    """Localize a crossing by matching intensities on opposite sides of the center.

    Each point moves independently. No homography, neighboring coordinates or
    lens model enter its objective. Keep the starting point at image edges.
    """
    result = pixels.copy()
    margin = radius + 3
    inside = ((pixels >= margin) & (pixels < np.array(gray.shape[::-1]) - margin)).all(axis=1)
    if not inside.any():
        return result
    y, x = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    half = (x > 0) | ((x == 0) & (y > 0))
    delta = np.column_stack((x[half], y[half]))
    weight = np.exp(-0.5 * np.sum(delta**2, axis=1) / (0.75 * radius) ** 2)
    start = pixels[inside]
    point = start.copy()
    best = np.full(len(point), np.inf)
    selected = point.copy()
    for _ in range(10):
        a, da = _sample(gray, point[:, None] + delta)
        b, db = _sample(gray, point[:, None] - delta)
        residual, jac = a - b, da - db
        cost = np.sum(residual**2 * weight, axis=1)
        accept = (cost < best) & (np.linalg.norm(point - start, axis=1) <= 1.5)
        if not accept.any():
            break
        selected[accept], best[accept] = point[accept], cost[accept]
        left = jac.transpose(0, 2, 1) * weight
        normal = left @ jac
        # A single edge cannot define a two-dimensional center.
        values = np.linalg.eigvalsh(normal)
        usable = (values[:, 0] > 1) & (values[:, 0] > 1e-3 * values[:, 1])
        step = np.linalg.solve(normal + np.eye(2) * 1e-7, left @ residual[..., None])[..., 0]
        point[usable] -= np.clip(step[usable], -0.8, 0.8)
        point[~usable] = start[~usable]
        point = np.clip(point, start - 1.75, start + 1.75)
    result[inside] = selected
    return result


def measure(gray, view, board, *, refine, weighted):
    """Attach optional refinements and unscaled 2×2 gradient information in pixel axes."""
    sizes = _windows(view, board)
    if refine:
        view.raw_pixels = view.pixels.copy()
        criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 50, 1e-4)
        # Recovery already centers each saddle on the native image. A second
        # pass with a smaller window can undo that subpixel estimate.
        windows = (
            () if view.quality.get("recovered") == "Small markers" else np.unique(sizes[sizes >= 2])
        )
        for size in windows:
            radius = int(size)
            indices = np.flatnonzero(sizes == size)
            before = view.pixels[indices]
            if board.kind == "charuco":
                after = symmetric_corners(gray, before, radius)
            else:
                pts = before.astype(np.float32).reshape(-1, 1, 2)
                cv.cornerSubPix(gray, pts, (radius, radius), (-1, -1), criteria)
                after = pts.reshape(-1, 2)
            # Reject a displaced saddle, a marker edge or an out-of-image optimum.
            limit = radius * (0.65 if board.kind == "checkerboard" else 0.4)
            keep = (np.linalg.norm(after - before, axis=1) <= limit) & (
                (after >= 0) & (after < view.size)
            ).all(axis=1)
            view.pixels[indices[keep]] = after[keep]
        view.quality["refined"] = int(
            np.count_nonzero(np.any(view.pixels != view.raw_pixels, axis=1))
        )
        view.quality["median_refinement_px"] = float(
            np.median(np.linalg.norm(view.pixels - view.raw_pixels, axis=1))
        )
    if weighted:
        # The local gradient second moment approximates translation information.
        # Use patch means to avoid giving large windows more weight by construction.
        gx = cv.Sobel(gray, cv.CV_32F, 1, 0, scale=1 / 8)
        gy = cv.Sobel(gray, cv.CV_32F, 0, 1, scale=1 / 8)
        tensors = []
        for xy, radius in zip(view.pixels, np.clip(sizes, 2, 6)):
            width = 2 * int(radius) + 1
            grad = np.stack(
                [cv.getRectSubPix(g, (width, width), tuple(xy)).ravel() for g in (gx, gy)]
            ).astype(float)
            tensors.append(grad @ grad.T / width**2)
        view.information = np.stack(tensors)
        strength = np.linalg.eigvalsh(view.information)
        view.quality["median_weak_gradient"] = float(
            np.median(np.sqrt(np.maximum(0, strength[:, 0])))
        )


def whiteners(views):
    """Return relative square-root information, normalized on the training partition only."""
    spectra = []
    for view in views:
        m = view.information
        if (
            m is None
            or m.shape != (len(view.ids), 2, 2)
            or not np.isfinite(m).all()
            or not np.allclose(m, m.transpose(0, 2, 1))
        ):
            raise ValueError(
                f"Missing or invalid corner information in {view.path.name}. "
                "Run detection with weighted=True."
            )
        values, vectors = np.linalg.eigh(m)
        if values.min() < -1e-6:
            raise ValueError("Corner information must be positive semidefinite.")
        spectra.append((values, vectors))
    scale = np.median(np.concatenate([values.mean(axis=1) for values, _ in spectra]))
    if scale <= 1e-10:
        raise ValueError("No usable corner contrast. Check the target and exposure.")
    # Bound leverage for clipped, saturated or highly anisotropic measurements.
    return [
        np.sqrt(np.clip(values / scale, 0.0625, 4.0))[:, :, None] * axes.transpose(0, 2, 1)
        for values, axes in spectra
    ]
