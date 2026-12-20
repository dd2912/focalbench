"""Identity and spatial similarity of observed target poses."""

from hashlib import sha256

import numpy as np

MIN_CAPTURE_DISTANCE = 0.014
NEAR_DUPLICATE = 0.012


def signature(ids, uv):
    # Exact coordinates survive a rename. Store hashes also for automatically filtered images.
    points = np.column_stack((ids, uv)).astype("<f8")
    return sha256(points[np.argsort(points[:, 0])].tobytes()).hexdigest()


def pose_distance(a, b, board):
    """Normalized RMS displacement of common corner IDs, allowing checkerboard flips."""
    if a.size != b.size or not a.usable or not b.usable:
        return np.inf
    if board.kind == "checkerboard":
        rows, cols = board.rows - 1, board.columns - 1
        if len(a.ids) == len(b.ids) == board.corner_count:
            left = a.original[np.argsort(a.ids)].reshape(rows, cols, 2)
            right = b.original[np.argsort(b.ids)].reshape(rows, cols, 2)
            choices = [right, right[::-1, ::-1]]
            if rows == cols:
                choices.extend([np.rot90(right), np.rot90(right, 3)])
            return min(
                float(np.sqrt(np.mean(np.sum((left - r) ** 2, axis=2)))) for r in choices
            ) / np.hypot(*a.size)
    ids, ia, ib = np.intersect1d(a.ids, b.ids, assume_unique=True, return_indices=True)
    if len(ids) < max(6, 0.65 * min(len(a.ids), len(b.ids))):
        return np.inf
    return float(
        np.sqrt(np.mean(np.sum((a.original[ia] - b.original[ib]) ** 2, axis=1))) / np.hypot(*a.size)
    )


def pose_groups(views, board, group_folders=False):
    """Connected components of similar target placements, optionally joined by session."""
    groups = list(range(len(views)))
    for i, a in enumerate(views):
        for j in range(i):
            if groups[i] == groups[j]:
                continue
            b = views[j]
            together = group_folders and a.path.parent == b.path.parent
            if together or pose_distance(a, b, board) < NEAR_DUPLICATE:
                before, after = groups[i], groups[j]
                groups = [after if v == before else v for v in groups]
    return groups


def grouped_indices(views, board, group_folders=False):
    """Keep related frames together, in first-seen order, for splitting and resampling."""
    members = {}
    for i, key in enumerate(pose_groups(views, board, group_folders)):
        members.setdefault(key, []).append(i)
    return list(members.values())
