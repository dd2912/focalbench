"""Screen for print flex using alternating corners within a single photograph."""

import cv2 as cv
import numpy as np

from .calibration import FLEX_TERMS, bent_points, project, shape_profile
from .geometry import fit_pose


def _flex_pose(obj, xy, pose, board, lens):
    """Fit a board-to-camera pose and regularized print offsets using anchors only."""
    profile = shape_profile(obj, board, "flexible")
    # Allow a change of 2% of the long side at a reference scale of 0.2 px.
    # Scaling with the print makes this diagnostic independent of the pitch unit.
    prior = 0.2 / (0.02 * max(board.size_mm))
    shape = np.zeros(len(FLEX_TERMS))
    penalty = np.column_stack((np.zeros((len(shape), 6)), prior * np.eye(len(shape))))
    best = np.inf
    result = None
    for _ in range(20):
        points = obj.copy()
        points[:, 2] += profile @ shape
        predicted, _, jac = project(points, pose, *lens, pose_only=True)
        gap = (xy - predicted).ravel()
        cost = gap @ gap + prior**2 * (shape @ shape)
        if not np.isfinite(cost) or cost >= best:
            break
        rotation = cv.Rodrigues(pose[:3])[0]
        normal = rotation[:, 2]
        if lens[1] != "stereographic" and np.min(points @ rotation[2] + pose[5]) <= 0:
            break
        result = pose, shape
        if best - cost < 1e-10 * max(1, cost):
            break
        best = cost
        dz = (jac[:, 3:] @ normal)[:, None] * profile.repeat(2, axis=0)
        system = np.vstack((np.column_stack((jac, dz)), penalty))
        step, _, rank, _ = np.linalg.lstsq(system, np.r_[gap, -prior * shape], rcond=None)
        if rank < system.shape[1]:
            return None
        pose = pose + step[:6]
        shape = shape + step[6:]
    return result


def _rms(residual):
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def check_flex(view, board, camera, bow_mm=0.0):
    """Flag repeatable within-photo improvement. The camera and main scores stay fixed.

    This is a reason to inspect or reshoot. Motion, systematic lens error or
    a bad detection can mimic deformation. Never use it to discard a view.
    """
    if not view.usable or view.size != camera.size or len(view.ids) < 16:
        return None
    threshold = max(0.25, camera.settings.tolerance_px)
    obj = bent_points(board.points(view.ids), board, bow_mm)
    lens = camera.params, camera.settings.model, camera.spline
    row, col = np.divmod(view.ids, board.columns - 1)
    sides = (row + col) % 2 == 0
    if min(sides.sum(), (~sides).sum()) < 8:
        return None
    rigid, flexible = [], []
    try:
        for keep in (sides, ~sides):
            anchors, xy = obj[keep], view.original[keep]
            pose, _ = fit_pose(anchors, xy, *lens)
            check, uv = obj[~keep], view.original[~keep]
            rigid.append(uv - project(check, pose, *lens, pose_only=True)[0])
            before = _rms(rigid[-1])
            if before <= threshold:
                return None
            alternative = _flex_pose(anchors, xy, pose, board, lens)
            if alternative is None:
                return None
            pose, shape = alternative
            check = bent_points(check, board, shape)
            flexible.append(uv - project(check, pose, *lens, pose_only=True)[0])
            after = _rms(flexible[-1])
            # Require a material gain on each half so a single lucky split
            # or a tiny improvement within localization noise cannot trigger it.
            if not np.isfinite([before, after]).all() or after > min(0.75 * before, before - 0.1):
                return None
    except (ValueError, cv.error, np.linalg.LinAlgError):
        return None
    return {
        "image": view.path.name,
        "rigid_rms_px": _rms(np.vstack(rigid)),
        "flexible_rms_px": _rms(np.vstack(flexible)),
        "corners_by_half": [int(sides.sum()), int((~sides).sum())],
    }
