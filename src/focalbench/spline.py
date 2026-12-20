"""Tensor-product cubic B-spline pixel correction after the global lens projection."""

from dataclasses import dataclass

import numpy as np


def _axis(x, limit, cells):
    pos = (x + 0.5) * cells / limit
    u = np.clip(pos, 0.0, cells)
    start = np.minimum(u.astype(int), cells - 1)
    t = u - start
    weights = (
        np.column_stack(
            ((1 - t) ** 3, 4 - 6 * t**2 + 3 * t**3, 1 + 3 * t + 3 * t**2 - 3 * t**3, t**3)
        )
        / 6
    )
    derivative = (
        np.column_stack((-((1 - t) ** 2), 3 * t**2 - 4 * t, 1 + 2 * t - 3 * t**2, t**2)) / 2
    )
    derivative *= ((pos >= 0) & (pos <= cells))[:, None] * (cells / limit)
    return start, weights, derivative


@dataclass(frozen=True)
class Spline:
    """Control displacements in sensor px. One extra support knot on either side."""

    size: tuple[int, int]
    controls: np.ndarray

    def __post_init__(self):
        c = self.controls
        if (
            c.ndim != 3
            or c.shape[2] != 2
            or min(c.shape[:2]) < 5
            or max(c.shape[:2]) > 15
            or not np.isfinite(c).all()
            or len(self.size) != 2
            or min(self.size) <= 0
        ):
            raise ValueError("Invalid 2D spline control grid or camera size.")

    @classmethod
    def create(cls, size, cells):
        cols, rows = np.maximum(2, np.rint(np.asarray(size) * cells / max(size))).astype(int)
        return cls(size, np.zeros((rows + 3, cols + 3, 2)))

    def shifted(self, delta):
        return Spline(self.size, self.controls + delta.reshape(self.controls.shape))

    def _evaluate(self, uv, jacobian):
        if not np.isfinite(uv).all():
            raise ValueError("Non-finite coordinates for spline correction.")
        rows, cols, _ = self.controls.shape
        x, a, da = _axis(uv[:, 0], self.size[0], cols - 3)
        y, b, db = _axis(uv[:, 1], self.size[1], rows - 3)
        indices = (
            (y * cols + x)[:, None, None] + cols * np.arange(4)[None, :, None] + np.arange(4)
        ).reshape(-1, 16)
        weights = (b[:, :, None] * a[:, None, :]).reshape(-1, 16)
        c = self.controls.reshape(-1, 2)[indices]
        out = uv + np.einsum("ij,ijk->ik", weights, c)
        if not jacobian:
            return out
        dx = (b[:, :, None] * da[:, None, :]).reshape(-1, 16)
        dy = (db[:, :, None] * a[:, None, :]).reshape(-1, 16)
        j = np.eye(2) + np.stack(
            (np.einsum("ij,ijk->ik", dx, c), np.einsum("ij,ijk->ik", dy, c)), axis=2
        )
        return out, j, indices, weights

    def pixel_jacobian(self, uv):
        """Derivative of observed sensor pixels with respect to base pixels."""
        return self._evaluate(uv, True)[1]

    def warp(self, points):
        """Base pixels to observed sensor pixels. Bound temporary storage for full maps."""
        uv = np.asarray(points, dtype=float).reshape(-1, 2)
        out = np.empty_like(uv)
        for i in range(0, len(uv), 32768):
            out[i : i + 32768] = self._evaluate(uv[i : i + 32768], False)
        return out.reshape(points.shape)

    def inverse(self, points, *, partial=False):
        """Undo the sensor warp. Mask folded or unconverged grid points only on request."""
        points = np.asarray(points, dtype=float)
        xy = points.copy()
        valid = np.isfinite(xy).all(axis=1)
        if partial:
            xy[~valid] = 0
        for _ in range(15):
            uv, jac, _, _ = self._evaluate(xy, True)
            delta = points - uv
            valid &= np.linalg.det(jac) > 0
            if not partial and not valid.all():
                raise ValueError("Spline folds in the measured field.")
            converged = np.max(abs(delta), axis=1) < 1e-8
            if (converged | ~valid).all():
                xy[~valid] = np.nan
                return xy
            if valid.all():
                xy += np.linalg.solve(jac, delta[..., None])[..., 0]
            else:
                xy[valid] += np.linalg.solve(jac[valid], delta[valid, :, None])[..., 0]
        if partial:
            xy[~(valid & converged)] = np.nan
            return xy
        raise ValueError("Cannot invert spline correction. Use a coarser grid.")

    def project(self, xy, intr, extr, *, pose_only=False):
        """Chain the pixel warp and append analytic control-point derivatives."""
        uv, jac, indices, weights = self._evaluate(xy, True)

        def chain(j):
            return (jac @ j.reshape(len(xy), 2, -1)).reshape(j.shape)

        if pose_only:
            return uv, None, chain(extr)
        # Each point sees only 16 control pairs. Fill those columns directly,
        # without constructing a Kronecker product for every board pose.
        base = intr.shape[1]
        full = np.zeros((2 * len(xy), base + self.controls.size))
        full[:, :base] = chain(intr)
        rows = 2 * np.arange(len(xy))[:, None]
        cols = base + 2 * indices
        full[rows, cols] = weights
        full[rows + 1, cols + 1] = weights
        return uv, full, chain(extr)

    def penalty(self, strength):
        """Second differences penalize curvature. A small ridge anchors affine gauge freedom."""
        rows, cols = self.controls.shape[:2]
        grid = np.eye(rows * cols).reshape(rows, cols, -1)
        d = np.vstack([np.diff(grid, n=2, axis=k).reshape(-1, rows * cols) for k in (0, 1)])
        return strength * np.kron(d.T @ d + 0.05 * np.eye(rows * cols), np.eye(2))

    def min_determinant(self):
        w, h = self.size
        y, x = np.mgrid[0:h:41j, 0:w:41j]
        pts = np.column_stack((x.ravel(), y.ravel())) - 0.5
        return float(np.min(np.linalg.det(self.pixel_jacobian(pts))))
