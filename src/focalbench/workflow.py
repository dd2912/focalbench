"""Shared headless and desktop workflow. Extras leave solved parameters untouched."""

from dataclasses import replace

import cv2 as cv
import numpy as np

from .calibration import Settings
from .flex import check_flex
from .guidance import plan_views
from .quality import assessment, bootstrap, error_details
from .selection import compare_models, model_disagreement, solve

DEFAULTS = Settings()


def analyze(fit, tasks, progress=None, *, allow_partial=False):
    """Return a new report. Cancellation leaves the previously displayed results intact."""
    diagnostics = dict(fit.diagnostics)
    if "errors" not in diagnostics:
        diagnostics["errors"] = error_details(fit)
        flagged = []
        for i, rms in enumerate(fit.per_view):
            if rms <= max(fit.settings.tolerance_px, 0.25) and not fit.settings.local_terms:
                continue
            if progress:
                progress(i, len(fit.views), "Checking for print flex")
            evidence = check_flex(fit.views[i], fit.board, fit, fit.shared_bow_mm)
            if evidence:
                flagged.append(dict(evidence, view_index=i))
        diagnostics["errors"]["possible_flex"] = flagged
        if flagged:
            issue = (
                f"Possible print flex or motion in {len(flagged)} "
                f"{'photo' if len(flagged) == 1 else 'photos'}. "
                "Mount the entire print on a rigid backing and hold it still."
            )
            fit = replace(fit, warnings=[*fit.warnings, issue])
    for key in tasks:
        try:
            if key == "stability":
                value = bootstrap(fit, progress=progress)
            elif key == "disagreement":
                value = model_disagreement(replace(fit, diagnostics=diagnostics), progress)
            elif key == "guide":
                value = plan_views(fit, progress)
            elif key == "comparison":
                if fit.settings.selects_model and "selection" in diagnostics:
                    # Selection already scored every input. Doing it again on
                    # just the retained views would filter before splitting.
                    continue
                value = compare_models(
                    fit.views,
                    fit.board,
                    fit.settings,
                    progress,
                    include_spline=fit.settings.mode == "research",
                )
                diagnostics.pop("disagreement", None)
            else:
                raise ValueError(f"Unknown analysis {key}.")
            diagnostics[key] = value
            diagnostics.pop(key + "_error", None)
        except (ValueError, cv.error, np.linalg.LinAlgError) as error:
            if not allow_partial:
                raise
            diagnostics[key + "_error"] = str(error)
    diagnostics["assessment"] = assessment(
        fit, diagnostics.get("validation"), diagnostics.get("stability")
    )
    if "validation" in diagnostics:
        diagnostics["validation"] = dict(
            diagnostics["validation"], assessment=diagnostics["assessment"]
        )
    return replace(fit, diagnostics=diagnostics)


def run_session(
    views, board, settings=DEFAULTS, progress=None, *, guide=None, stability=None, compare=None
):
    fit = solve(views, board, settings, progress)
    auto = settings.selects_model
    research = settings.mode == "research"
    requested = []
    defaults = []
    for name, choice, default in [
        ("guide", guide, auto or research),
        ("comparison", compare, research),
        ("stability", stability, auto),
    ]:
        if choice is True:
            requested.append(name)
        elif choice is None and default:
            defaults.append(name)
    fit = analyze(fit, requested, progress)
    return analyze(fit, defaults, progress, allow_partial=True)
