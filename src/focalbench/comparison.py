"""Paired comparisons of two frozen calibrations of one camera and print."""

import numpy as np

from .board import detect_files
from .files import report
from .geometry import ray_shift, unit_rays
from .grid import cell_indices
from .quality import pixel_grid
from .validation import _camera, _statistics, _validate_views


def _check_pair(baseline, current):
    if baseline.size != current.size:
        raise ValueError("Compare runs at the same resolution.")
    if baseline.board != current.board:
        raise ValueError("Compare runs made with the same target.")


def projection_difference(baseline, current):
    """Rotate baseline rays into the current camera frame and measure shifts in current px."""
    _check_pair(baseline, current)
    grid = pixel_grid(current.size, current.settings.region)
    rays = unit_rays(current, grid, partial=True)
    shift = ray_shift(current, grid, rays, baseline, partial=True)
    return shift.reshape(30, 40)


def _paired_scores(left, right, size, region, *, separate=False):
    """Pool the very same corners. A failed prediction never counts as a win."""
    key = ("crossfit_" if separate else "") + "residual_measured_minus_projected_px"
    a = {v["source_index"]: v for v in left["views"] if key in v}
    rows, errors = [], []
    for new in right["views"]:
        old = a.get(new["source_index"])
        if old is None or key not in new:
            continue
        # Both validation passes received the same list of detections in the same order.
        mask = cell_indices(new["measured_px"], size, region) >= 0
        if not mask.any():
            continue
        pair = np.linalg.norm(np.array([old[key], new[key]])[:, mask], axis=2)
        rms = np.sqrt(np.mean(pair**2, axis=1))
        worst = np.argmax(abs(pair[1] - pair[0]))
        rows.append(
            {
                "image": new["image"],
                "source_index": new["source_index"],
                "point_index": int(np.flatnonzero(mask)[worst]),
                "corners": int(mask.sum()),
                "baseline_px": float(rms[0]),
                "current_px": float(rms[1]),
                "delta_px": float(rms[1] - rms[0]),
            }
        )
        errors.append(pair)
    if not rows:
        return None
    before, after = np.concatenate(errors, axis=1)
    return {
        "baseline": _statistics(before),
        "current": _statistics(after),
        "photos": sorted(rows, key=lambda row: -abs(row["delta_px"])),
    }


def paired_validation(baseline, current, paths, progress=None):
    """Detect once and test both frozen fits on fresh photos of the same print.

    Combine training exclusions *before* scoring so that even a photo filtered by
    one run cannot help the other. Board poses are estimated separately.
    """
    _check_pair(baseline, current)
    reports = [report(fit) for fit in (baseline, current)]
    left, right = map(_camera, reports)
    left.signatures = right.signatures = left.signatures | right.signatures
    views = detect_files(
        paths, current.board, progress, recover_markers=current.settings.recover_markers
    )
    results = []
    for camera, data, name in zip((left, right), reports, ("Baseline", "Current")):

        def update(index, count, message, name=name):
            if progress:
                progress(index, count, f"{name} · {message}")

        result = _validate_views(data, camera, views, update)
        result["settings"] = data["settings"]
        result["training_images"] = [row["image"] for row in data["views"]]
        results.append(result)
    a, b = results
    region = current.settings.region
    paired = _paired_scores(a, b, current.size, region)
    if paired is None:
        raise ValueError(
            "No common check points in the current working area. Try different photos."
        )
    return {
        "format": "focalbench-comparison-v1",
        "versions": reports[1]["versions"],
        "region": list(region),
        "input_photos": len(views),
        "baseline": a,
        "current": b,
        "paired": paired,
        "separate": _paired_scores(a, b, current.size, region, separate=True),
    }
