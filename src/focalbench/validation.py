"""Score a frozen camera on external photos, disjoint corners and measured distances."""

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from .board import Board, View, detect_files
from .calibration import (
    DISTORTION,
    QUADRATIC_TERMS,
    SPLINE_MODELS,
    Settings,
    bent_points,
    matrix,
)
from .flex import check_flex
from .geometry import fit_pose, project_rays, sensor_rays
from .poses import NEAR_DUPLICATE, pose_distance, pose_groups, signature
from .quality import evaluate_checks, local_errors, support
from .spline import Spline


@dataclass(frozen=True)
class Reference:
    """A measured span on an independent flat board, with both endpoints held out."""

    first: int
    second: int
    distance_mm: float
    uncertainty_mm: float = 0.0
    tolerance_mm: float | None = None

    def __post_init__(self):
        if (
            type(self.first) is not int
            or type(self.second) is not int
            or self.first == self.second
            or min(self.first, self.second) < 0
            or not 0 < self.distance_mm < np.inf
            or not 0 <= self.uncertainty_mm < np.inf
            or (self.tolerance_mm is not None and not 0 < self.tolerance_mm < np.inf)
        ):
            raise ValueError(
                "Use two distinct corner IDs, a positive measured span and valid uncertainties."
            )


@dataclass
class Camera:
    board: Board
    size: tuple[int, int]
    model: str
    params: np.ndarray
    spline: Spline | None
    settings: Settings
    bow_mm: float | list[float]
    signatures: set
    training_views: list[View]
    training_rms: float


def _camera(report):
    try:
        model = report["model"]
        version = "focalbench-camera-v2" if model in SPLINE_MODELS else "focalbench-camera-v1"
        if report["format"] != version:
            raise ValueError("Expected a FocalBench camera report.")
        board = Board(**report["board"])
        cfg = Settings(**report.get("settings", {"model": model}))
        size = (report["image_width"], report["image_height"])
        if any(type(n) is not int or n < 1 for n in size) or cfg.model != model:
            raise ValueError("Invalid image dimensions or inconsistent lens settings.")
        k = np.array(report["camera_matrix"], dtype=float)
        d = np.array(report["distortion_coefficients"], dtype=float)
        if k.shape != (3, 3) or d.shape != (len(DISTORTION[model]),):
            raise ValueError("Unexpected camera matrix or distortion shape.")
        params = np.r_[k[0, 0], k[1, 1], k[:2, 2], d]
        if (
            not np.isfinite(params).all()
            or min(params[:2]) <= 0
            or not np.allclose(matrix(params), k)
            or tuple(report["distortion_order"]) != DISTORTION[model]
        ):
            raise ValueError("Invalid intrinsics or distortion order.")
        spline = None
        if model in SPLINE_MODELS:
            if report["spline"]["basis"] != "cubic-uniform-pixel-v1":
                raise ValueError("Unsupported spline basis.")
            spline = Spline(size, np.array(report["spline"]["controls_px"], dtype=float))
            if spline.min_determinant() <= 0:
                raise ValueError("Invalid spline correction.")
        training = {
            signature(v["corner_ids"], v[key])
            for v in report["views"]
            for key in ("measured_px", "original_px")
            if key in v
        }
        training.update(report.get("diagnostics", {}).get("excluded_signatures", []))
        training_views = [
            View(
                Path(v["image"]),
                size,
                np.asarray(v["corner_ids"]),
                np.asarray(v.get("original_px", v["measured_px"]), dtype=float),
            )
            for v in report["views"]
        ]
        if any(
            v.pixels.shape != (len(v.ids), 2) or v.ids.ndim != 1 or not np.isfinite(v.pixels).all()
            for v in training_views
        ):
            raise ValueError("Invalid training observations in camera report.")
        training_rms = float(report["rms_px"])
        bow = 0.0
        if cfg.shared_terms:
            bends = np.asarray(report["bow_mm"], dtype=float)
            expected = (len(training_views),)
            if cfg.deformation == "quadratic":
                if tuple(report["bow_order"]) != QUADRATIC_TERMS:
                    raise ValueError("Invalid quadratic target coefficient order.")
                expected += (cfg.shared_terms,)
            if not len(training_views) or bends.shape != expected or not np.all(bends == bends[0]):
                raise ValueError("Expected the same fitted print shape for every training view.")
            bow = bends[0].tolist()
        if not 0 <= training_rms < np.inf or not np.isfinite(bow).all():
            raise ValueError("Invalid training RMS or target shape.")
        return Camera(
            board, size, model, params, spline, cfg, bow, training, training_views, training_rms
        )
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError(f"Invalid FocalBench camera report. {error}") from error


def _pose_errors(obj, pixels, params, model, spline=None):
    return fit_pose(obj, pixels, params, model, spline)[1]


def _statistics(errors):
    return {
        "corners": len(errors),
        "rms_px": float(np.sqrt(np.mean(errors**2))),
        "median_px": float(np.median(errors)),
        "p95_px": float(np.percentile(errors, 95)),
        "max_px": float(np.max(errors)),
    }


def disjoint_errors(obj, view, board, params, model, spline, *, vectors=False):
    """Fit on one checker parity and predict the other, then swap without refitting intrinsics."""
    row, col = np.divmod(view.ids, board.columns - 1)
    offsets = np.empty((len(obj), 2))
    for parity in (0, 1):
        anchors = (row + col) % 2 == parity
        if anchors.sum() < 4 or (~anchors).sum() < 4:
            return None
        try:
            pose, _ = fit_pose(obj[anchors], view.original[anchors], params, model, spline)
            check = obj[~anchors]
            xyz = check @ cv.Rodrigues(pose[:3])[0].T + pose[3:]
            if model != "stereographic" and np.min(xyz[:, 2]) <= 0:
                return None
            xy = project_rays(xyz, params, model, spline)
            if not np.isfinite(xy).all():
                return None
            offsets[~anchors] = view.original[~anchors] - xy
        except (ValueError, cv.error, np.linalg.LinAlgError):
            return None
    return offsets if vectors else np.linalg.norm(offsets, axis=1)


def measure_span(camera, board, view, reference):
    """Intersect held-out rays with the anchor plane in the camera frame, in mm."""
    ends = np.array([reference.first, reference.second])
    indices = np.flatnonzero(np.isin(view.ids, ends))
    if len(indices) != 2:
        raise ValueError("Both measured endpoints must be visible.")
    anchors = ~np.isin(view.ids, ends)
    pose, _ = fit_pose(
        board.points(view.ids[anchors]),
        view.original[anchors],
        camera.params,
        camera.model,
        camera.spline,
    )
    uv = view.original[indices]
    rays = sensor_rays(uv, camera.params, camera.model, camera.spline)
    normal = cv.Rodrigues(pose[:3])[0][:, 2]
    denom = rays @ normal
    if np.min(abs(denom)) < 1e-6:
        raise ValueError("Check rays are parallel to the board.")
    depth = (pose[3:] @ normal) / denom
    if np.min(depth) <= 0 or not np.isfinite(depth).all():
        raise ValueError("Invalid distance to the check plane.")
    a, b = rays * depth[:, None]
    distance = float(np.linalg.norm(a - b))
    midpoint = uv.mean(axis=0)
    return {
        "image": view.path.name,
        "anchors": int(anchors.sum()),
        "midpoint_px": midpoint.tolist(),
        "depth_mm": float((a[2] + b[2]) / 2),
        "distance_mm": distance,
        "error_mm": distance - reference.distance_mm,
    }


def validate(report, paths, progress=None, *, reference=None, board=None):
    """Freeze all lens parameters and use the same original detector for every comparison."""
    camera = _camera(report)
    if reference and max(reference.first, reference.second) >= (board or camera.board).corner_count:
        raise ValueError("Reference corner ID outside the target.")
    options = {"refine": True} if camera.settings.refine else {}
    if camera.settings.recover_markers:
        options["recover_markers"] = True
    views = detect_files(paths, board or camera.board, progress, **options)
    return _validate_views(report, camera, views, progress, reference=reference, board=board)


def _validate_views(report, camera, views, progress, *, reference=None, board=None):
    """Score previously detected observations without changing their coordinates."""
    # An independent reference print has its own dimensions and must be flat.
    frozen = bool(camera.settings.shared_terms and reference is None and board is None)
    bow = camera.bow_mm if frozen else 0.0
    board = board or camera.board
    accepted, skipped, all_errors, positions, disjoint = [], [], [], [], []
    validation_views = []
    separate_positions = []
    checks, unavailable, refined = [], [], []
    seen = camera.signatures.copy()
    for source_index, view in enumerate(views):
        if progress:
            progress(source_index, len(views), f"Checking {view.path.name}")
        try:
            if not view.usable:
                raise ValueError(view.problem)
            if view.size != camera.size:
                raise ValueError(f"Expected resolution {camera.size}, got {view.size}.")
            key = signature(view.ids, view.original)
            if key in seen or signature(view.ids, view.pixels) in seen:
                raise ValueError("Identical detections already used for fitting or validation.")
            obj = bent_points(board.points(view.ids), board, bow)
            args = (camera.params, camera.model, camera.spline)
            _, offsets = fit_pose(obj, view.original, *args, vectors=True)
            errors = np.linalg.norm(offsets, axis=1)
            row = {
                "image": view.path.name,
                "source_index": source_index,
                "corner_ids": view.ids.tolist(),
                "measured_px": view.original.tolist(),
                "residual_measured_minus_projected_px": offsets.tolist(),
                **_statistics(errors),
            }
            if view.quality.get("recovered"):
                row["measurement_quality"] = view.quality
            independent = disjoint_errors(obj, view, board, *args, vectors=True)
            if independent is not None:
                split = np.linalg.norm(independent, axis=1)
                disjoint.append(split)
                separate_positions.append(view.original)
                row["crossfit_rms_px"] = _statistics(split)["rms_px"]
                row["crossfit_residual_measured_minus_projected_px"] = independent.tolist()
                if row["rms_px"] > max(camera.settings.tolerance_px, 0.25) and (
                    evidence := check_flex(view, board, camera, bow)
                ):
                    row["possible_flex"] = evidence
            if view.raw_pixels is not None:
                try:
                    refined.append(_pose_errors(obj, view.pixels, *args))
                except (ValueError, cv.error, np.linalg.LinAlgError):
                    pass
            if reference:
                try:
                    checks.append(measure_span(camera, board, view, reference))
                except (ValueError, cv.error, np.linalg.LinAlgError) as error:
                    unavailable.append({"image": view.path.name, "reason": str(error)})
            seen.add(key)
            accepted.append(row)
            validation_views.append(view)
            positions.append(view.original)
            all_errors.append(errors)
        except (ValueError, cv.error, np.linalg.LinAlgError) as error:
            skipped.append({"image": view.path.name, "reason": str(error)})
    if not all_errors:
        detail = skipped[0]["reason"] if skipped else "No images supplied."
        raise ValueError(f"No usable independent images. {detail}")
    # A burst of visually identical shots is weak evidence. Preserve their scores
    # and count distinct held-out placements separately in the quality checks.
    groups = pose_groups(validation_views, board)
    repeated = set()
    if board == camera.board:
        for i, v in enumerate(validation_views):
            if any(pose_distance(v, t, board) < NEAR_DUPLICATE for t in camera.training_views):
                repeated.add(groups[i])
    errors = np.concatenate(all_errors)
    result = {
        "format": "focalbench-validation-v1",
        "model": camera.model,
        "image_size_px": list(camera.size),
        "training_rms_px": camera.training_rms,
        "board": asdict(board),
        "bow_mm": bow,
        "frozen_shape": frozen,
        **({"bow_order": QUADRATIC_TERMS} if isinstance(bow, list) else {}),
        "measurements": "original",
        "independent_pose_groups": len(set(groups) - repeated),
        "training_pose_matches": [
            v.path.name for v, g in zip(validation_views, groups) if g in repeated
        ],
        **_statistics(errors),
        "crossfit": _statistics(np.concatenate(disjoint)) if disjoint else None,
        "crossfit_views": len(disjoint),
        "crossfit_support": support(
            np.vstack(separate_positions),
            camera.size,
            camera.settings.region,
            np.concatenate(disjoint),
            tolerance_px=camera.settings.tolerance_px,
        )
        if disjoint
        else None,
        "support": support(
            np.vstack(positions),
            camera.size,
            camera.settings.region,
            errors,
            tolerance_px=camera.settings.tolerance_px,
        ),
        "views": accepted,
        "skipped": skipped,
    }
    result["local_errors"] = local_errors(result["support"], camera.settings.tolerance_px)
    if result["crossfit_support"]:
        result["crossfit_local_errors"] = local_errors(
            result["crossfit_support"], camera.settings.tolerance_px
        )
    if refined and len(refined) == len(accepted):
        result["refined"] = _statistics(np.concatenate(refined))
    if reference:
        if not checks:
            raise ValueError(
                "No independent distance could be measured. " + unavailable[0]["reason"]
            )
        mm = np.array([v["error_mm"] for v in checks])
        result["geometry"] = {
            "reference": asdict(reference),
            "checks": checks,
            "unavailable": unavailable,
            "rms_mm": float(np.sqrt(np.mean(mm**2))),
            "bias_mm": float(np.mean(mm)),
            "max_abs_mm": float(np.max(abs(mm))),
            "within_tolerance": None
            if reference.tolerance_mm is None
            else bool(np.max(abs(mm)) + reference.uncertainty_mm <= reference.tolerance_mm),
        }
    try:
        training = report.get("support")
        if camera.training_views and (training is None or "corner_p95_px" not in training):
            # Legacy reports can lack regional summaries. Pair every fitted
            # residual with its measured position, including refined points.
            key = "residual_measured_minus_projected_px"
            pixels = np.vstack([v["measured_px"] for v in report["views"]])
            norms = None
            if all(key in v for v in report["views"]):
                vectors = [np.asarray(v[key], dtype=float) for v in report["views"]]
                if any(
                    r.shape != (len(v.ids), 2) or not np.isfinite(r).all()
                    for r, v in zip(vectors, camera.training_views)
                ):
                    raise ValueError("Invalid fitted residuals.")
                norms = np.linalg.norm(np.vstack(vectors), axis=1)
            training = support(
                pixels,
                camera.size,
                camera.settings.region,
                norms,
                tolerance_px=camera.settings.tolerance_px,
            )
        result["assessment"] = evaluate_checks(
            camera.settings,
            training,
            report.get("warnings", []),
            result,
            report.get("diagnostics", {}).get("stability"),
        )
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError("Invalid calibration quality data in the camera report.") from error
    return result
