"""Model comparison on grouped, held-out views. No fitting on external validation data."""

from dataclasses import replace

import cv2 as cv
import numpy as np

from .board import View
from .calibration import MIN_VIEWS, Settings, _validate, bent_points, calibrate, project
from .geometry import fit_pose, ray_shift, unit_rays
from .poses import grouped_indices, pose_groups, signature
from .quality import corner_masks, pixel_grid, support
from .spline import Spline
from .validation import disjoint_errors

DEFAULTS = Settings()


# Only candidates estimable from conventional targets are eligible for automatic use.
CANDIDATES = (
    ("Pinhole · fixed k3", "pinhole", ("k3",)),
    ("Pinhole · free k3", "pinhole", ()),
    ("Fisheye", "fisheye", ()),
    ("Rational", "rational", ()),
)
EXPERIMENTAL = (
    ("Pinhole spline", "spline", ("k3",)),
    ("Stereographic spline", "stereographic", ()),
)
LOW_ORDER = (
    ("Pinhole · no distortion", "pinhole", ("k1", "k2", "p1", "p2", "k3")),
    ("Pinhole · k1 only", "pinhole", ("k2", "p1", "p2", "k3")),
)
WIDE_SIMPLE = ("Fisheye · fixed k3 k4", "fisheye", ("k3", "k4"))
WIDE_GRID = ("Stereographic spline · fixed k3", "stereographic", ("k3",))


def _candidates(board, settings, include_spline, *, sparse=False, limited_coverage=False):
    """Precision compares a rigid flat print with one fixed non-planar alternative."""
    choices = list(CANDIDATES)
    precision = settings.mode == "precision"
    if precision:
        if sparse or limited_coverage:
            choices.insert(2, WIDE_SIMPLE)
            choices[:0] = LOW_ORDER
        if not limited_coverage:
            choices.append(WIDE_GRID)
    if (include_spline or precision) and not limited_coverage:
        choices.extend(EXPERIMENTAL)
    if precision:
        square = board.kind == "checkerboard" and board.columns == board.rows
        shapes = [("flat", ""), ("shared", " + bow") if square else ("quadratic", " + bend")]
    else:
        shapes = [(settings.deformation, "")]
    for shape, suffix in shapes:
        for label, model, fixed in choices:
            prior = limited_coverage and (label, model, fixed) in LOW_ORDER
            cfg = replace(
                settings,
                model=model,
                fixed=fixed,
                deformation=shape,
                sensor_prior=prior if precision else settings.sensor_prior,
            )
            yield label + (" + sensor prior" if cfg.sensor_prior else "") + suffix, cfg


def _check_bends(rows):
    """Require repeatable improvement against the same flat-board lens before selection."""
    flat = {(r["model"], tuple(r["fixed"])): r for r in rows if r["deformation"] == "flat"}
    for row in rows:
        if row["deformation"] == "flat" or not row["eligible"]:
            continue
        base = flat[row["model"], tuple(row["fixed"])]
        reason = None
        if not base["eligible"]:
            reason = "No reliable flat-board result for this lens to verify the bend."
        else:
            gains = [a["rms_px"] - b["rms_px"] for a, b in zip(base["folds"], row["folds"])]
            wins = sum(g > 0 for g in gains)
            row["flat_comparison"] = {
                "label": base["label"],
                "gain_px": base["rms_px"] - row["rms_px"],
                "improved_folds": wins,
            }
            if row["rms_px"] >= base["rms_px"]:
                reason = "Board bend did not lower the pooled RMS for this lens."
            elif 4 * wins < 3 * len(gains):
                reason = f"Board bend helped in {wins} of {len(gains)} folds. Keep a flat print unless the gain repeats."
            elif row["disjoint_rms_px"] is None or base["disjoint_rms_px"] is None:
                reason = "Too few independent check corners to verify a board bend."
            elif row["disjoint_rms_px"] >= base["disjoint_rms_px"]:
                reason = "Board bend did not improve predictions on separate corners."
        if reason:
            row.update(eligible=False, reason=reason)


def grouped_folds(views, board, settings):
    """Connected groups ensure near duplicates never straddle a split."""
    units = grouped_indices(views, board, settings.group_by == "folder")
    if len(units) < 4:
        raise ValueError(
            "Need at least four distinct groups for lens comparison. Check grouping and add poses."
        )
    count = min(settings.folds, len(units))
    folds = [[] for _ in range(count)]
    rng = np.random.default_rng(settings.seed)
    rng.shuffle(units)
    for unit in sorted(units, key=len, reverse=True):
        min(folds, key=len).extend(unit)
    if len(views) - max(map(len, folds)) < MIN_VIEWS:
        raise ValueError(
            "Too few independent training poses in a fold. Capture more distinct views."
        )
    return [sorted(f) for f in folds]


def _danger(fit):
    return [
        w
        for w in fit.warnings
        if w.startswith(
            (
                "Weakly",
                "Covariance unavailable",
                "Iteration limit",
                "Unusual",
                "Radial",
                "Rational",
                "Little change",
                "Large fitted",
            )
        )
    ]


def _protected(views, index, region):
    """Protect the last observation in every occupied target-area grid cell and corner."""
    v = views[index]
    others = np.vstack([a.pixels for j, a in enumerate(views) if j != index])
    unique = support(v.pixels, v.size, region)
    rest = support(others, v.size, region)
    return any(
        np.any((np.array(unique[k]) > 0) & (np.array(rest[k]) == 0))
        for k in ("grid", "corner_counts")
    )


def _screen(views, board, cfg, progress):
    kept = list(views)
    removed, protected = [], []
    fit = calibrate(kept, board, cfg, progress)
    if cfg.auto_filter:
        # Never silently trim a large part of a session, even with a bad initialization.
        while len(kept) >= 8 and len(removed) < len(views) // 5:
            rms = fit.per_view
            median = np.median(rms)
            cutoff = max(0.15, 2.5 * median, median + 4 * 1.4826 * np.median(abs(rms - median)))
            for index in np.argsort(-rms):
                if rms[index] <= cutoff:
                    return fit, removed, protected
                v = kept[index]
                if _protected(kept, index, cfg.region):
                    if v.path.name not in protected:
                        protected.append(v.path.name)
                    continue
                candidate = kept[:index] + kept[index + 1 :]
                try:
                    updated = calibrate(candidate, board, cfg, progress)
                except (ValueError, cv.error, np.linalg.LinAlgError):
                    continue
                if _danger(updated) and not _danger(fit):
                    continue
                removed.append(
                    {
                        "image": v.path.name,
                        "rms_px": float(rms[index]),
                        "cutoff_px": float(cutoff),
                        "reason": "Unusually high training error",
                    }
                )
                kept = candidate
                fit = updated
                break
            else:
                break
    return fit, removed, protected


def _misses(row, tolerance_px):
    """Check the same working area as validation, plus the pooled selection score."""
    checks = [
        ("held-out RMS", row["rms_px"]),
        ("regional P95", row["region_p95_px"]),
        ("corner P95", max((p for p in row["corner_p95_px"] if p is not None), default=None)),
        ("corner shift", row["corner_shift_px"]),
        ("disjoint RMS", row.get("disjoint_rms_px")),
    ]
    misses = [f"{name} {px:.4f} px" for name, px in checks if px is not None and px > tolerance_px]
    if row["region_p95_px"] is None:
        misses.append("no measurements in the working area")
    if row.get("large_bend"):
        misses.append("large estimated bend, verify on a second flat print")
    if row.get("limited_tilt_folds"):
        misses.append("some training groups lack tilt, add angled views")
    if row.get("limited_coverage"):
        misses.append("less than a quarter of the sensor observed, add edge views")
    if "disjoint_rms_px" in row:
        if row["disjoint_rms_px"] is None:
            misses.append("not enough separate check corners")
        if row["min_corner_boxes"] < 4:
            misses.append("incomplete corner coverage")
    return misses


def _choose(rows, tolerance_px):
    """Bound the price of stability. Never trade a large RMS gap for a steadier fit."""
    scored = [r for r in rows if r["eligible"]]
    if not scored:
        return None, "No stable lens passed every fold."
    best = min(scored, key=lambda r: r["rms_px"])
    rms = best["rms_px"]
    tie = max(0.001, 0.01 * rms)
    near = []
    for row in scored:
        row["tolerance_issues"] = _misses(row, tolerance_px)
        margin = tie
        if min(best["min_corner_boxes"], row["min_corner_boxes"]) < 4:
            # Paired differences cancel much of the variation in fold difficulty.
            # Folds share training data, so this is a heuristic, not a confidence interval.
            differences = [a["rms_px"] - b["rms_px"] for a, b in zip(row["folds"], best["folds"])]
            spread = float(np.std(differences, ddof=1) / np.sqrt(len(differences)))
            margin = max(tie, min(2 * spread, 0.05 * rms))
        limit = rms + margin
        if rms <= tolerance_px:
            limit = min(limit, tolerance_px)
        if row["rms_px"] > limit:
            row.update(eligible=False, reason=f"Held-out RMS exceeds the {limit:.5f} px limit.")
        else:
            near.append(row)

    passing = [r for r in near if not r["tolerance_issues"]]
    pool = passing or near
    stable_limit = max(0.02, 1.5 * min(r["corner_shift_px"] for r in pool))
    stable = [r for r in pool if r["corner_shift_px"] <= stable_limit]
    # Only use the wider sparse-data margin for stability, never for simplicity alone.
    cutoff = min(r["rms_px"] for r in stable) + tie
    selected = next(r for r in stable if r["rms_px"] <= cutoff)
    for row in near:
        if row not in pool:
            row.update(
                eligible=False, reason="Outside tolerance · " + ", ".join(row["tolerance_issues"])
            )
        elif row not in stable:
            row.update(
                eligible=False,
                reason=f"Corner shift exceeds {stable_limit:.4f} px among comparable fits.",
            )
        elif row is not selected:
            row["reason"] = "Another stable model has a lower RMS or is simpler within a tie."
    if passing:
        return selected, None
    return selected, (
        f"Checks remain open at the {tolerance_px:g} px tolerance. "
        f"Review {selected['label']} · " + ", ".join(selected["tolerance_issues"]) + "."
    )


def _comparison_grid(views, folds, requested):
    """Use one grid that the smallest training split can support.

    Match the solver's observation minimum. Only counts are used, and the
    chosen spacing stays identical in every fold, final fit and resample.
    """
    count = sum(len(v.ids) for v in views)
    fewest = count - max(sum(len(views[i].ids) for i in fold) for fold in folds)
    for cells in range(requested, 1, -1):
        if fewest >= 2 * Spline.create(views[0].size, cells).controls.size:
            return cells, cells < requested
    # Even a two-interval grid can fail. Retain the reason in the report
    # alongside the lower-order fisheye and the other parametric lenses.
    return 2, True


def _compare(views, board, settings, progress, include_spline):
    precision = settings.mode == "precision"
    if len(views) < (5 if precision else 6):
        number = "five" if precision else "six"
        raise ValueError(f"Use at least {number} views for lens comparison.")
    folds = grouped_folds(views, board, settings)
    sparse = False
    pixels = np.vstack([views[j].original for fold in folds for j in fold])
    # Dense clusters of small boards can supply hundreds of corners without
    # constraining a local correction over the sensor. Count full-frame cells
    # even if the requested working area is smaller.
    occupied = support(pixels, views[0].size)["occupied"]
    limited = precision and occupied < 24
    requested = settings.spline_cells
    if precision:
        cells, sparse = _comparison_grid(views, folds, requested)
        settings = replace(settings, spline_cells=cells)
    candidates = list(
        _candidates(board, settings, include_spline, sparse=sparse, limited_coverage=limited)
    )
    rows = []
    grid = pixel_grid(views[0].size, settings.region, 20, 20)
    extremes = corner_masks(grid, views[0].size, settings.region).any(axis=0)
    for number, (label, cfg) in enumerate(candidates):
        row = {
            "label": label,
            "model": cfg.model,
            "fixed": list(cfg.fixed),
            "deformation": cfg.deformation,
            "folds": [],
            "eligible": False,
        }
        if limited:
            row["limited_coverage"] = True
        if cfg.sensor_prior:
            row["sensor_prior"] = True
        if cfg.model in ("spline", "stereographic"):
            row["spline_cells"] = cfg.spline_cells
        rows.append(row)
        errors, shifts, checks = [], [], []
        try:
            for i, test in enumerate(folds):

                def checkpoint(*_, number=number, i=i, label=label):
                    if progress:
                        progress(
                            number * len(folds) + i,
                            len(candidates) * len(folds),
                            f"{label} · fold {i + 1} of {len(folds)}",
                        )

                checkpoint()
                train = [v for j, v in enumerate(views) if j not in test]
                fit, removed, protected = _screen(train, board, cfg, checkpoint)
                for warning in _danger(fit):
                    # A large bend is only provisional in Precision. _check_bends
                    # also requires matched gains on poses and separate corners.
                    if precision and warning.startswith("Large fitted"):
                        row["large_bend"] = True
                    elif precision and warning.startswith("Little change"):
                        # Removing a pose group can leave one split with little
                        # tilt. Keep its entire test error and require review,
                        # instead of defaulting to an unevaluated lens.
                        row.setdefault("limited_tilt_folds", []).append(i + 1)
                    else:
                        raise ValueError(warning)
                counts = corner_masks(
                    np.vstack([v.original for v in fit.views]), fit.size, cfg.region
                ).sum(axis=1)
                # Each candidate sees identical held-out measurements before refinement.
                bow = fit.shared_bow_mm
                held = []
                for j in test:
                    view = views[j]
                    obj = bent_points(board.points(view.ids), board, bow)
                    _, err = fit_pose(obj, view.original, fit.params, cfg.model, fit.spline)
                    held.append(err)
                    if precision:
                        check = disjoint_errors(obj, view, board, fit.params, cfg.model, fit.spline)
                        if check is not None:
                            checks.append(check)
                errors.extend(held)
                if i == 0:
                    reference = fit
                    rays = unit_rays(reference, grid)
                else:
                    shift = ray_shift(reference, grid, rays, fit)
                    shifts.append(float(np.sqrt(np.mean(shift[extremes] ** 2))))
                row["folds"].append(
                    {
                        "held_out": [views[j].path.name for j in test],
                        "training_views": len(fit.views),
                        "corner_counts": counts.tolist(),
                        "excluded": removed,
                        "protected": protected,
                        "shared_bow_mm": np.asarray(bow).tolist(),
                        "rms_px": float(np.sqrt(np.mean(np.concatenate(held) ** 2))),
                    }
                )
            values = np.concatenate(errors)
            area = support(pixels, views[0].size, settings.region, values)
            row.update(
                rms_px=float(np.sqrt(np.mean(values**2))),
                p95_px=float(np.percentile(values, 95)),
                region_p95_px=area["p95_px"],
                corner_p95_px=area["corner_p95_px"],
                min_corner_boxes=min(sum(n > 0 for n in f["corner_counts"]) for f in row["folds"]),
                corner_shift_px=max(shifts),
                eligible=True,
            )
            if precision:
                row["disjoint_rms_px"] = (
                    float(np.sqrt(np.mean(np.concatenate(checks) ** 2)))
                    if len(checks) == len(views)
                    else None
                )
        except (ValueError, cv.error, np.linalg.LinAlgError) as exc:
            row["reason"] = f"Fold {i + 1} failed · {str(exc).splitlines()[0]}"
    if precision:
        _check_bends(rows)
    for row in rows:
        row["passed_folds"] = row["eligible"]
    comparison = {
        "folds": len(folds),
        "group_by": settings.group_by,
        "seed": settings.seed,
        "tolerance_px": settings.tolerance_px,
        "candidates": rows,
        "measurements": "original",
        "views": len(views),
    }
    if precision:
        comparison.update(
            requested_spline_cells=requested,
            spline_cells=settings.spline_cells,
            sparse=sparse,
            occupied_sensor_cells=occupied,
            limited_coverage=limited,
        )
    _rank(comparison)
    return comparison


def _rank(comparison):
    """Reconsider the remaining scored models if one fails the final refit."""
    rows = comparison["candidates"]
    for row in rows:
        if row["passed_folds"] and "refit_error" not in row:
            row["eligible"] = True
            row.pop("reason", None)
    winner, review = _choose(rows, comparison["tolerance_px"])
    comparison.update(
        selected=winner["label"] if winner else None,
        review_required=review is not None,
        review_reason=review,
    )


def compare_models(views, board, settings=DEFAULTS, progress=None, *, include_spline=False):
    """Score lenses without changing the active fit. All folds share the same pose groups."""
    views = list(views)
    _validate(views, board)
    if settings.selects_model:
        settings = settings.with_mode(settings.mode)
    return _compare(views, board, settings, progress, include_spline)


def _candidate_settings(settings, row):
    return replace(
        settings,
        model=row["model"],
        fixed=tuple(row["fixed"]),
        sensor_prior=row.get("sensor_prior", False),
        deformation=row["deformation"],
        spline_cells=row.get("spline_cells", settings.spline_cells),
    )


def eligible_alternatives(fit):
    """Keep only comparable candidates distinct from the current configuration."""
    data = fit.diagnostics
    comparison = data.get("comparison", data.get("selection", {}))
    alternatives = []
    for row in comparison.get("candidates", []):
        if not row["eligible"]:
            continue
        cfg = _candidate_settings(fit.settings, row)
        if cfg != fit.settings:
            alternatives.append((row["label"], cfg))
    return alternatives


def model_disagreement(fit, progress=None):
    """Maximum aligned ray shift from the active lens on identical retained views."""
    alternatives = eligible_alternatives(fit)
    if not alternatives:
        raise ValueError("No other eligible model. Check the lens comparison for rejected fits.")
    grid = pixel_grid(fit.size, fit.settings.region)
    reference = unit_rays(fit, grid, partial=True)
    shifts, names, failed = [], [], {}
    for i, (name, cfg) in enumerate(alternatives):

        def notify(*_, i=i, name=name):
            if progress:
                progress(i, len(alternatives), f"Comparing rays · {name}")

        notify()
        try:
            other = calibrate(fit.views, fit.board, cfg, notify)
            shifts.append(ray_shift(fit, grid, reference, other, partial=True))
            names.append(name)
        except (ValueError, cv.error, np.linalg.LinAlgError) as error:
            failed[name] = str(error)
    if not shifts:
        raise ValueError("No alternative fit could be compared on the retained photos.")
    # A missing ray in any compared model leaves the location unknown.
    peak = np.max(shifts, axis=0)
    valid = np.isfinite(peak)
    if not valid.any():
        raise ValueError("The compared lenses have no common rays in the working area.")
    return {
        "models": names,
        "failures": failed,
        "max_shift_px": np.where(valid, peak, None).reshape(30, 40).tolist(),
    }


def _corner_splits(views, board, settings, progress):
    """Refit the lens and all poses on alternate original corners, then score the rest."""
    scores = []
    for parity in (0, 1):
        training, checks = [], []
        for v in views:
            row, col = np.divmod(v.ids, board.columns - 1)
            keep = (row + col) % 2 == parity
            if min(keep.sum(), (~keep).sum()) < 6:
                raise ValueError(
                    f"{v.path.name} needs six corners on each half of the board pattern."
                )
            training.append(View(v.path, v.size, v.ids[keep], v.original[keep]))
            checks.append((board.points(v.ids[~keep]), v.original[~keep]))
        cfg = replace(settings, refine=False, weighted=False)
        fit = calibrate(training, board, cfg, progress)
        if cfg.model != "pinhole":
            _verify_wide_fit(fit)
        lens = fit.params, cfg.model, fit.spline
        errors = [
            xy - project(obj, pose, *lens, pose_only=True)[0]
            for (obj, xy), pose in zip(checks, fit.poses)
        ]
        score = float(np.sqrt(np.mean(np.sum(np.vstack(errors) ** 2, axis=1))))
        if not np.isfinite(score):
            raise ValueError("Invalid corner prediction.")
        scores.append(score)
    return scores


def _verify_wide_fit(fit):
    unit_rays(fit, pixel_grid(fit.size, fit.settings.region, 20, 20))
    for warning in _danger(fit):
        if not warning.startswith("Little change"):
            raise ValueError(warning)


def _provisional_lens(baseline, comparison, progress):
    """Test for severe projection mismatch when too few poses allow a full comparison."""
    cfg, views, board = baseline.settings, baseline.views, baseline.board
    if (
        cfg.mode != "precision"
        or cfg.group_by != "pose"
        or comparison["candidates"]
        or baseline.rms <= cfg.tolerance_px
        or len(set(pose_groups(views, board))) < MIN_VIEWS
    ):
        return baseline
    # This is a within-photo safeguard. It cannot verify generalization to
    # new poses and must never be reported as a successful pose comparison.
    winner, best = baseline, np.inf
    check = {"chosen": CANDIDATES[0][0], "methods": []}
    comparison["corner_check"] = check
    for label, model, fixed in (CANDIDATES[0], WIDE_SIMPLE, WIDE_GRID):
        trial = replace(cfg, model=model, fixed=fixed, spline_cells=2)
        row = {"label": label}
        check["methods"].append(row)
        try:
            scores = _corner_splits(views, board, trial, progress)
            row["rms_px_by_half"] = scores
            if model == "pinhole":
                reference = scores
                continue
            if any(2 * s > r for s, r in zip(scores, reference)):
                row["reason"] = "Must halve the pinhole error on both sets of corners."
                continue
            fit = calibrate(views, board, trial, progress)
            _verify_wide_fit(fit)
            if fit.rms >= baseline.rms:
                row["reason"] = "No improvement after fitting all corners."
            elif max(scores) < best:
                winner, best = fit, max(scores)
                check["chosen"] = label
        except (ValueError, cv.error, np.linalg.LinAlgError) as error:
            row["reason"] = str(error).splitlines()[0]
            if model == "pinhole":
                break
    return winner


def solve(views, board, settings=DEFAULTS, progress=None):
    """Run the user-selected workflow. Low-level calibrate always fits one specified model."""
    views = list(views)
    if not settings.selects_model:
        return calibrate(views, board, settings, progress)
    settings = settings.with_mode(settings.mode)
    _validate(views, board)
    fallback = None
    try:
        comparison = _compare(views, board, settings, progress, False)
    except ValueError as error:
        comparison = {"selected": None, "candidates": [], "views": len(views)}
        fallback = str(error)
    while comparison["selected"] is not None:
        winner = next(c for c in comparison["candidates"] if c["label"] == comparison["selected"])
        cfg = _candidate_settings(settings, winner)
        try:
            fit, removed, protected = _screen(views, board, cfg, progress)
            if settings.mode == "precision":
                unit_rays(fit, pixel_grid(fit.size, cfg.region, 20, 20))
                for warning in _danger(fit):
                    if not warning.startswith(("Little change", "Large fitted")):
                        raise ValueError(warning)
                    if not comparison["review_required"]:
                        comparison.update(review_required=True, review_reason=warning)
            break
        except (ValueError, cv.error, np.linalg.LinAlgError) as exc:
            message = str(exc).splitlines()[0]
            winner.update(
                eligible=False, refit_error=message, reason=f"Final fit failed · {message}"
            )
            _rank(comparison)
    else:
        cfg = replace(
            settings,
            model="pinhole",
            fixed=("k3",),
            deformation="flat" if settings.mode == "precision" else settings.deformation,
        )
        fallback = fallback or comparison["review_reason"]
        comparison.update(fallback=fallback, review_required=True, review_reason=fallback)
        fit, removed, protected = _screen(views, board, cfg, progress)
        fit = _provisional_lens(fit, comparison, progress)
        if settings.mode == "precision":
            try:
                unit_rays(fit, pixel_grid(fit.size, cfg.region, 20, 20))
            except (ValueError, cv.error, np.linalg.LinAlgError) as error:
                message = (
                    f"Cannot recover rays across the working area. {str(error).splitlines()[0]}"
                )
                comparison["inversion_error"] = message
                fit.warnings.append(message)
    if fallback:
        if "corner_check" in comparison:
            check = comparison["corner_check"]
            reason = check["methods"][0].get("reason")
            evidence = (
                f"The corner check also failed. {reason}"
                if reason
                else "Only corners within the same photos could be compared."
            )
            message = f"{fallback} Provisional {check['chosen']}. {evidence}"
            comparison.update(fallback=message, review_reason=message)
            fit.warnings.append(message)
        else:
            fit.warnings.append(f"{fallback} Using pinhole with k3 fixed.")
    elif comparison["review_required"] and comparison["review_reason"] not in fit.warnings:
        fit.warnings.append(comparison["review_reason"])
    kept = {id(v) for v in fit.views}
    fit.diagnostics["excluded_signatures"] = [
        signature(v.ids, v.original) for v in views if id(v) not in kept
    ]
    comparison.update(excluded=removed, protected=protected)
    fit.diagnostics["selection"] = comparison
    if protected:
        fit.warnings.append(
            "High-error views retained for unique coverage. Inspect " + ", ".join(protected) + "."
        )
    return fit
