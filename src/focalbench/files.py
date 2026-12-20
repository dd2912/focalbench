"""Portable calibration exports and editable, image-referenced projects."""

import csv
import json
import os
from dataclasses import asdict
from io import StringIO
from pathlib import Path

import cv2 as cv
import numpy as np

from . import __version__
from .board import EXTENSIONS, Board
from .calibration import FLEX_TERMS, QUADRATIC_TERMS, Calibration, Settings
from .quality import training_support


def report(fit: Calibration):
    errors = fit.errors
    grid = fit.coverage()
    names = fit.settings.names
    return {
        "format": "focalbench-camera-v2" if fit.spline is not None else "focalbench-camera-v1",
        "image_width": fit.size[0],
        "image_height": fit.size[1],
        "model": fit.settings.model,
        "camera_matrix": fit.K.tolist(),
        "distortion_coefficients": fit.D.tolist(),
        "distortion_order": names[4:],
        "spline": None
        if fit.spline is None
        else {
            "basis": "cubic-uniform-pixel-v1",
            "controls_px": fit.spline.controls.tolist(),
            "min_determinant": fit.spline.min_determinant(),
        },
        "bow_mm": None if fit.bows_mm is None else fit.bows_mm.tolist(),
        **({"bow_order": QUADRATIC_TERMS} if fit.settings.deformation == "quadratic" else {}),
        **({"bow_order": FLEX_TERMS} if fit.settings.deformation == "flexible" else {}),
        "detection": {
            "adaptive": fit.settings.refine,
            "weighted": fit.settings.weighted,
            "recover_markers": fit.settings.recover_markers,
        },
        "support": training_support(fit),
        "diagnostics": fit.diagnostics,
        "versions": {"focalbench": __version__, "opencv": cv.__version__, "numpy": np.__version__},
        "board": asdict(fit.board),
        "settings": asdict(fit.settings),
        "rms_px": fit.rms,
        "mean_px": float(errors.mean()),
        "median_px": float(np.median(errors)),
        "p95_px": float(np.percentile(errors, 95)),
        "max_px": float(errors.max()),
        "corner_count": len(errors),
        "coverage_12x8": float(np.mean(grid > 0)),
        "cost_history": fit.costs,
        "covariance_order": [names[j] for j in fit.settings.free],
        "intrinsic_covariance": fit.covariance.tolist() if fit.covariance is not None else None,
        "intrinsic_correlation": fit.correlation.tolist() if fit.correlation is not None else None,
        "warnings": fit.warnings,
        "pose_convention": "X_camera_mm = Rodrigues(rvec_rad) @ X_board_mm + tvec_mm",
        "views": [
            {
                "image": view.path.name,
                "corner_ids": view.ids.tolist(),
                "measured_px": view.pixels.tolist(),
                **({"original_px": view.original.tolist()} if view.raw_pixels is not None else {}),
                "measurement_quality": view.quality,
                **(
                    {"gradient_information": view.information.tolist()}
                    if fit.settings.weighted and view.information is not None
                    else {}
                ),
                "residual_measured_minus_projected_px": residuals.tolist(),
                "rvec_rad": pose[:3].tolist(),
                "tvec_mm": pose[3:].tolist(),
                "rms_px": float(rms),
            }
            for view, pose, residuals, rms in zip(fit.views, fit.poses, fit.residuals, fit.per_view)
        ],
    }


def _yaml(fit):
    if fit.spline is not None:
        raise ValueError(
            "OpenCV lens coefficients cannot encode a spline. Export JSON or NPZ maps."
        )
    store = cv.FileStorage("camera.yml", cv.FILE_STORAGE_WRITE | cv.FILE_STORAGE_MEMORY)
    store.write("image_width", fit.size[0])
    store.write("image_height", fit.size[1])
    store.write("model", fit.settings.model)
    store.write("camera_matrix", fit.K)
    store.write("distortion_coefficients", fit.D.reshape(1, -1))
    store.write("rms_px", fit.rms)
    return store.releaseAndGetString()


def _csv(fit):
    file = StringIO()
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["view", "image", "id", "u_px", "v_px", "du_px", "dv_px", "error_px"])
    for idx, (view, delta) in enumerate(zip(fit.views, fit.residuals), 1):
        for number, uv, d in zip(view.ids, view.pixels, delta):
            writer.writerow([idx, view.path.name, number, *uv, *d, np.linalg.norm(d)])
    return file.getvalue()


def write_json_report(path, data, sources=()):
    """Keep diagnostics separate from editable projects and their inputs."""
    path = Path(path)
    if (
        path.suffix.lower() != ".json"
        or path.name.lower().endswith(".focal.json")
        or path.resolve() in {Path(p).resolve() for p in sources if p is not None}
    ):
        raise ValueError("Choose a separate JSON file for the results.")
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export(path, fit: Calibration):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".json":
        return write_json_report(path, report(fit))
    elif suffix in (".yml", ".yaml"):
        text = _yaml(fit)
    elif suffix == ".csv":
        text = _csv(fit)
    elif suffix == ".npz":
        mx, my = fit.maps()
        with path.open("wb") as f:
            np.savez_compressed(f, map_x=mx, map_y=my, camera_matrix=fit.K)
        return
    else:
        raise ValueError("Export to .json, .yml, .yaml, .csv or .npz.")
    path.write_text(text, encoding="utf-8")


def save_project(path, board, settings, views, excluded, demo=False):
    path = Path(path)
    paths = []
    if not demo:
        for view in views:
            try:
                paths.append(os.path.relpath(view.path, path.parent))
            except ValueError:  # Windows volumes
                paths.append(str(view.path.resolve()))
    data = {
        "format": "focalbench-project-v1",
        "board": asdict(board),
        "settings": asdict(settings),
        "images": paths,
        "demo": demo,
        "excluded_indices": sorted(excluded),
    }
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_project(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != "focalbench-project-v1":
        raise ValueError("Choose a FocalBench project, not a camera export.")
    try:
        board = Board(**data["board"])
        settings = Settings(**data["settings"])
        if not isinstance(data["images"], list) or not all(
            isinstance(name, str) for name in data["images"]
        ):
            raise ValueError("Project images must be a list of filenames.")
        paths = [(path.parent / name).resolve() for name in data["images"]]
        if not all(
            p.suffix.lower() in EXTENSIONS and (not p.exists() or p.is_file()) for p in paths
        ):
            raise ValueError("Project contains an unsupported image path.")
        demo = data["demo"]
        excluded = set(data["excluded_indices"])
        if not isinstance(demo, bool) or any(not isinstance(i, int) or i < 0 for i in excluded):
            raise ValueError("Invalid project selection.")
        if demo == bool(paths):
            raise ValueError("Choose either a sample project or a list of image paths.")
        return board, settings, paths, excluded, demo
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Invalid project data. {error}") from error
