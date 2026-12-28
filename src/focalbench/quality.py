"""Spatial support and repeatability of a fixed lens model under grouped resampling."""

from collections import Counter

import cv2 as cv
import numpy as np

from .calibration import bent_points, calibrate
from .geometry import ray_shift, unit_rays
from .grid import FULL, cell_indices, counts, relative
from .poses import grouped_indices, pose_groups

CORNERS = ("Top left", "Top right", "Bottom left", "Bottom right")
MIN_COVERED_CELLS = 48


def pixel_grid(size, region=FULL, cols=40, rows=30):
    """Cell centers in stored image coordinates. Pixels are centered on integers."""
    x0, y0, x1, y1 = region
    x = x0 + (np.arange(cols) + 0.5) * (x1 - x0) / cols
    y = y0 + (np.arange(rows) + 0.5) * (y1 - y0) / rows
    return np.stack(np.meshgrid(x, y), axis=2).reshape(-1, 2) * size - 0.5


def projection_samples(fit, region=FULL, cols=40, rows=30):
    """Sample sensor pixels, invert to camera rays and hold those rays fixed.

    Report unavailable inverses separately from spline extrapolation. A spline
    coefficient with no effect on any fitted observation can still change the
    queried projection. Its smoothing penalty is not an observation.
    """
    grid = pixel_grid(fit.size, region, cols, rows)
    rays = unit_rays(fit, grid, partial=True)
    valid = np.isfinite(rays).all(axis=1)
    cov = np.full((len(grid), 2, 2), np.nan)
    extrapolated = np.zeros(len(grid), dtype=bool)
    if valid.any():
        _, jac, _ = fit.project(rays[valid], np.zeros(6))
        cov[valid] = fit.projection_covariance(jac)
        if fit.spline is not None:
            start = len(fit.params)
            seen = np.zeros(fit.spline.controls.size, dtype=bool)
            for i, (view, pose) in enumerate(zip(fit.views, fit.poses)):
                points = fit.board.points(view.ids)
                if fit.bows_mm is not None:
                    points = bent_points(points, fit.board, fit.bows_mm[i])
                _, data, _ = fit.project(points, pose)
                seen |= np.any(data[:, start:] != 0, axis=0)
                if seen.all():
                    break
            indirect = np.any(jac[:, start:][:, ~seen] != 0, axis=1)
            extrapolated[valid] = indirect.reshape(-1, 2).any(axis=1)
    return grid, cov, extrapolated


def corner_masks(pixels, size, region=FULL):
    x, y = relative(pixels, size, region).T
    return np.stack(
        [
            i & j
            for j in ((y >= 0) & (y < 0.1), (y >= 0.9) & (y < 1))
            for i in ((x >= 0) & (x < 0.1), (x >= 0.9) & (x < 1))
        ]
    )


def support(pixels, size, region=FULL, errors=None, *, tolerance_px=None):
    cells = cell_indices(pixels, size, region)
    inside = cells >= 0
    grid = counts(cells)
    masks = corner_masks(pixels, size, region)
    result = {
        "region": list(region),
        "points": int(inside.sum()),
        "grid": grid.tolist(),
        "occupied": int(np.count_nonzero(grid)),
        "corner_counts": masks.sum(axis=1).tolist(),
    }
    if errors is not None:
        errors = np.asarray(errors)

        def p95(valid):
            return float(np.percentile(errors[valid], 95)) if valid.any() else None

        result["p95_px"] = p95(inside)
        if tolerance_px is not None:
            result["tolerance_px"] = float(tolerance_px)
            result["points_over_limit"] = int(np.count_nonzero(errors[inside] > tolerance_px))
        result["corner_p95_px"] = [p95(mask) for mask in masks]
        result["grid_p95_px"] = [[p95(cells == 12 * i + j) for j in range(12)] for i in range(8)]
    return result


def training_support(fit):
    return support(
        np.vstack([v.pixels for v in fit.views]),
        fit.size,
        fit.settings.region,
        fit.errors,
        tolerance_px=fit.settings.tolerance_px,
    )


def highest_p95(area):
    """Return the worst measured checklist region, including the whole working area."""
    values = [area["p95_px"], *area["corner_p95_px"]]
    names = ("Working area", *CORNERS)
    return max(
        ((name, v) for name, v in zip(names, values) if v is not None),
        default=("Working area", None),
        key=lambda pair: pair[1],
    )


def checklist_mask(pixels, size, region, where):
    """Select the same observations used for a working-area or corner P95."""
    if where in CORNERS:
        return corner_masks(pixels, size, region)[CORNERS.index(where)]
    if where == "Working area":
        return cell_indices(pixels, size, region) >= 0
    raise ValueError(f"Unknown checklist region {where!r}.")


def error_details(fit):
    """Locate the largest training miss and summarize recurring sensor-space offsets.

    A burst contributes one mean vector per occupied cell. Average these vectors
    across distinct pose groups so a dense board or repeated frames cannot
    dominate. These are descriptive training residuals, not an accuracy bound.
    """
    groups = pose_groups(fit.views, fit.board)
    bins = {}
    biggest = None
    for index, (view, residual, group) in enumerate(zip(fit.views, fit.residuals, groups)):
        norms = np.linalg.norm(residual, axis=1)
        point = int(np.argmax(norms))
        if biggest is None or norms[point] > biggest["error_px"]:
            biggest = {
                "view_index": index,
                "point_index": point,
                "corner_id": int(view.ids[point]),
                "image": view.path.name,
                "measured_px": view.pixels[point].tolist(),
                "delta_px": residual[point].tolist(),
                "error_px": float(norms[point]),
            }
        indices = cell_indices(view.pixels, fit.size)
        for cell in np.unique(indices[indices >= 0]):
            means = bins.setdefault(int(cell), {}).setdefault(group, [])
            means.append(residual[indices == cell].mean(axis=0))
    cells = []
    for cell, by_group in sorted(bins.items()):
        if len(by_group) < 3:
            continue
        directions = [np.mean(means, axis=0) for means in by_group.values()]
        mean = np.mean(directions, axis=0)
        cells.append(
            {
                "row": 1 + cell // 12,
                "column": 1 + cell % 12,
                "poses": len(by_group),
                "mean_delta_px": mean.tolist(),
                "magnitude_px": float(np.linalg.norm(mean)),
            }
        )
    return {"largest": biggest, "pose_means_12x8": cells}


def local_errors(area, tolerance_px):
    """Describe high grid values together with the number of measured points."""
    cells = [
        {"row": i + 1, "column": j + 1, "p95_px": value, "points": area["grid"][i][j]}
        for i, row in enumerate(area["grid_p95_px"])
        for j, value in enumerate(row)
        if value is not None
    ]
    return {
        "tolerance_px": tolerance_px,
        "above_tolerance": sum(c["p95_px"] > tolerance_px for c in cells),
        "highest": max(cells, key=lambda c: c["p95_px"], default=None),
    }


def bootstrap(fit, samples=None, seed=None, progress=None):
    """Resample groups with replacement, keeping the original lens choice and detections."""
    config = fit.settings
    samples = config.samples if samples is None else samples
    seed = config.seed if seed is None else seed
    if type(samples) is not int or not 10 <= samples <= 10000:
        raise ValueError("Use 10–10000 whole-view bootstrap samples.")
    groups = grouped_indices(fit.views, fit.board, config.group_by == "folder")
    n = len(groups)
    if n < 2:
        raise ValueError(
            "Only one group to resample. Add distinct poses or check the folder grouping."
        )
    region = config.region
    grid = pixel_grid(fit.size, region)
    center = (abs(relative(grid, fit.size, region) - 0.5) < 0.1).all(axis=1)
    masks = corner_masks(grid, fit.size, region)
    rays = unit_rays(fit, grid, partial=True)
    if not np.isfinite(rays).any():
        raise ValueError("No valid rays in the working area. Move the area inside the lens image.")
    rng = np.random.default_rng(seed)
    failures, warnings = Counter(), Counter()
    shifts = []
    for i in range(samples):
        if progress:
            progress(i, samples, f"Resampling views · {i + 1} of {samples}")
        # A burst appears as a unit each time its group is drawn. The number
        # of photos may vary. With singleton groups this is whole-photo sampling.
        draws = rng.integers(n, size=n)
        batch = [fit.views[j] for index in draws for j in groups[index]]

        def checkpoint(*_, i=i):
            if progress:
                progress(i, samples, f"Resampling views · {i + 1} of {samples}")

        try:
            sample = calibrate(batch, fit.board, config, checkpoint if progress else None)
            warnings.update(sample.warnings)
            shifts.append(ray_shift(fit, grid, rays, sample, partial=True))
        except (ValueError, np.linalg.LinAlgError, cv.error) as error:
            failures[str(error)] += 1
    if len(shifts) < max(5, samples // 2):
        raise ValueError(
            f"Only {len(shifts)} of {samples} refits succeeded. Add diverse views or simplify the model."
        )
    # A circular lens may not image the sensor corners. Never fill missing
    # shifts with zero or vary the sample count from one cell to another.
    shifts = np.asarray(shifts)
    valid = np.isfinite(shifts).all(axis=0)
    if not valid.any():
        raise ValueError("Refits have no common valid area. Check the lens and use a smaller area.")
    field = np.full(len(grid), np.nan)
    field[valid] = np.percentile(shifts[:, valid], 95, axis=0)

    def median(mask):
        return float(np.median(field[mask])) if valid[mask].all() else None

    return {
        "region": list(region),
        "seed": seed,
        "group_by": config.group_by,
        "groups": n,
        "group_sizes": [len(g) for g in groups],
        "requested": samples,
        "usable": len(shifts),
        "failures": dict(failures),
        "warnings": dict(warnings),
        "center_median_px": median(center),
        "corner_medians_px": [median(mask) for mask in masks],
        "corners_median_px": median(masks.any(axis=0)),
        "missing_cells": int((~valid).sum()),
        "peak_px": float(np.max(field[valid])),
        "p95_px": np.where(valid, field, None).reshape(30, 40).tolist(),
    }


def assessment(fit, validation=None, stability=None):
    """Conservative evidence checklist for a user-specified pixel tolerance."""
    return evaluate_checks(fit.settings, training_support(fit), fit.warnings, validation, stability)


def evaluate_checks(settings, train, warnings, validation, stability):
    """Apply identical criteria to stored camera exports and in-memory fits."""
    sections = checklist_sections(settings, train, validation, stability)
    issues = [issue for group in sections.values() for issue in group]
    issues.extend(warnings)
    return {
        "tolerance_px": settings.tolerance_px,
        "region": list(settings.region),
        "meets_checks": not issues,
        "issues": issues,
    }


def checklist_sections(settings, train, validation, stability):
    """Group open checks by the evidence that raised them, in report order."""
    tol = settings.tolerance_px
    sections = {
        "training_coverage": [],
        "validation_coverage": [],
        "training_error": [],
        "validation_error": [],
        "stability": [],
    }

    def check_p95(issues, label, area):
        values = [area.get("p95_px"), *area.get("corner_p95_px", [])]
        observed = [area["occupied"], *area["corner_counts"]]
        if (
            len(values) != 5
            or len(observed) != 5
            or any(
                count and (v is None or not 0 <= v < np.inf) for v, count in zip(values, observed)
            )
        ):
            issues.append(
                f"{label} · Regional error data are missing or invalid. Recheck the photos."
            )
            return
        name, value = highest_p95(area)
        if value is not None and value > tol:
            issues.append(f"{label} · {name} P95 is {value:.4f} px, above your {tol:g} px limit.")

    for label, data, issues in (
        ("Training", train, sections["training_coverage"]),
        ("Validation", validation and validation["support"], sections["validation_coverage"]),
    ):
        if data is None:
            issues.append(
                "Validate on separate images."
                if label == "Validation"
                else "Re-export the camera to include training coverage."
            )
            continue
        missing = [name.lower() for name, count in zip(CORNERS, data["corner_counts"]) if not count]
        if missing:
            issues.append(f"{label} lacks points in the " + ", ".join(missing) + ".")
        if data["occupied"] < MIN_COVERED_CELLS:
            issues.append(f"{label} covers only {data['occupied']} of 96 cells.")
    if train is not None:
        check_p95(sections["training_error"], "Fitted photos", train)
    if validation:
        issues = sections["validation_error"]
        if validation.get("skipped"):
            issues.append("Review skipped photos. Only successfully scored photos count here.")
        if any(v.get("possible_flex") for v in validation["views"]):
            issues.append(
                "Possible flex or motion in check photos. Repeat with a rigid, still target."
            )
        check_p95(issues, "New photos", validation["support"])
        if area := validation.get("crossfit_support"):
            check_p95(issues, "Corners kept out of pose fitting", area)
        elif validation.get("crossfit") is not None:
            issues.append("Separate corners lack regional error data. Repeat the check.")
        if validation.get("independent_pose_groups", len(validation["views"])) < 3:
            issues.append("Check at least three independent target poses.")
        if validation.get("training_pose_matches"):
            issues.append(
                "Some validation poses closely match training poses. Capture fresh viewpoints."
            )
        if validation.get("crossfit") is None:
            issues.append("Capture enough visible corners for a disjoint pose and error check.")
        elif validation.get("crossfit_views", len(validation["views"])) < len(validation["views"]):
            issues.append("Some photos lacked enough corners for a separate prediction check.")
        geometry = validation.get("geometry")
        if geometry and geometry["within_tolerance"] is False:
            issues.append(
                "Measured span exceeds its millimetre limit including reference uncertainty."
            )
        if geometry and geometry["unavailable"]:
            issues.append("Check both endpoints are visible in every measurement photo.")
    issues = sections["stability"]
    if stability is None:
        issues.append("Run a stability check.")
    else:
        if stability.get("missing_cells"):
            issues.append(
                "Some pixels cannot be projected in every refit. Check the lens or narrow the working area."
            )
        if stability["usable"] < 0.9 * stability["requested"]:
            issues.append("More than 10% of resampled fits failed.")
        if stability["peak_px"] > tol:
            issues.append("Projection shifts exceed the tolerance. Capture more varied views.")
        if stability.get("warnings"):
            issues.append(
                "Some resampled fits raised solver warnings. Review the stability report."
            )
    return sections
