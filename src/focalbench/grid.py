"""Half-open image grids shared by the solver, validation and interactive maps."""

import numpy as np

FULL = (0.0, 0.0, 1.0, 1.0)


def relative(pixels, size, region=FULL):
    """Convert original sensor centers to fractions of the selected working area."""
    r = np.asarray(region)
    return ((np.asarray(pixels) + 0.5) / size - r[:2]) / (r[2:] - r[:2])


def corner_box(size, region, zone):
    """Half-open corner box in sensor pixels, with the first pixel centered at (0, 0)."""
    area = np.asarray(region).reshape(2, 2) * size - 0.5
    side = (area[1] - area[0]) * 0.1
    start = area[0] + 9 * side * [zone % 2, zone // 2]
    return np.stack((start, start + side))


def cell_indices(pixels, size, region=FULL, cols=12, rows=8):
    """Row-major cell ID per point. Negative IDs fall outside the area."""
    xy = relative(pixels, size, region)
    inside = ((xy >= 0) & (xy < 1)).all(axis=1)
    cells = np.full(len(xy), -1, dtype=int)
    x, y = np.floor(xy[inside] * [cols, rows]).astype(int).T
    cells[inside] = y * cols + x
    return cells


def counts(cells, cols=12, rows=8):
    return np.bincount(cells[cells >= 0], minlength=cols * rows).reshape(rows, cols)
