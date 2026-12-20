"""Live frame checks, rapid replanning and lossless local capture."""

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

from .board import View, detect
from .calibration import MIN_VIEWS, SPLINE_MODELS, calibrate
from .flex import check_flex
from .grid import corner_box
from .guidance import plan_views
from .measurements import spacing
from .poses import MIN_CAPTURE_DISTANCE, pose_distance
from .quality import CORNERS, corner_masks


@dataclass
class Frame:
    image: np.ndarray
    view: View
    contrast: float
    sharpness: float
    pitch_px: float


def inspect_frame(image, board, settings):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    view = detect(
        gray, board, refine=settings.refine, weighted=True, recover_markers=settings.recover_markers
    )
    if not view.usable:
        return Frame(image, view, 0.0, 0.0, 0.0)
    # Estimate contrast over the detected footprint, excluding most of the background.
    x, y, w, h = cv.boundingRect(view.pixels.astype(np.float32))
    values = gray[max(0, y) : y + h, max(0, x) : x + w]
    contrast = float(np.ptp(np.percentile(values, [5, 95])))
    pitch = spacing(view, board)
    known = pitch[np.isfinite(pitch)]
    return Frame(
        image,
        view,
        contrast,
        view.quality["median_weak_gradient"],
        float(np.percentile(known, 10)) if len(known) else 0.0,
    )


def preview_corner(zone, mirrored):
    """Map a camera corner to the screen. Each row lists left, then right."""
    return CORNERS[zone ^ 1 if mirrored else zone]


def _alignment_prompt(view, goal, tolerance_px, mirrored):
    """Compare visible IDs in camera pixels and describe the move in preview axes."""
    _, ia, ib = np.intersect1d(view.ids, goal.ids, assume_unique=True, return_indices=True)
    if len(ia) < 4:
        return "Bring more of the target into view."
    current, target = view.original[ia], goal.original[ib]
    delta = target.mean(axis=0) - current.mean(axis=0)
    if mirrored:
        delta[0] *= -1
    # If translation alone exceeds the allowed RMS, correct that before tilt.
    if np.linalg.norm(delta) > tolerance_px:
        axis = int(np.argmax(np.abs(delta)))
        direction = (("left", "right"), ("up", "down"))[axis][int(delta[axis] > 0)]
        return f"Move the pattern {direction} in the preview."
    scale = np.linalg.norm(current - current.mean(axis=0)) / max(
        1e-6, np.linalg.norm(target - target.mean(axis=0))
    )
    if scale < 0.85:
        return "Move the pattern closer to the camera."
    if scale > 1.15:
        return "Move the pattern farther from the camera."
    return "Adjust the tilt and rotation to match the outline."


def corner_prompt(view, region, zone, *, mirrored=False):
    """Find the nearest crossing in camera pixels. Only the directions follow the preview."""
    if corner_masks(view.original, view.size, region)[zone].any():
        return ""
    lo, hi = corner_box(view.size, region, zone)
    inset = np.minimum(2.0, (hi - lo) / 4)
    moves = np.clip(view.original, lo + inset, hi - inset) - view.original
    dx, dy = np.rint(moves[np.argmin(np.linalg.norm(moves, axis=1))]).astype(int)
    if mirrored:
        dx = -dx
    directions = []
    if dx:
        directions.append(f"{abs(dx)} px {'left' if dx < 0 else 'right'}")
    if dy:
        directions.append(f"{abs(dy)} px {'up' if dy < 0 else 'down'}")
    box = preview_corner(zone, mirrored).lower()
    if not directions:
        return f"Move a detected point inside the {box} box."
    return f"Fill the {box} box. Move the pattern about {' and '.join(directions)}."


def check_frame(
    frame, board, views, previous=None, goal=None, *, corner=None, camera=None, mirrored=False
):
    """Return manual eligibility and separate, stricter reasons to defer auto-save."""
    v = frame.view
    if not v.usable:
        return False, v.problem
    if views and views[0].size != v.size:
        w, h = views[0].size
        return False, f"Use {w} × {h} px to append to this session."
    if any(pose_distance(v, used, board) < MIN_CAPTURE_DISTANCE for used in views):
        return False, "Similar pose already saved. Change the angle or position."
    if frame.contrast < 45:
        return True, "Low contrast. Check exposure and lighting."
    if frame.sharpness < 5:
        return True, "Soft edges. Check focus and hold still."
    if 0 < frame.pitch_px < 7:
        return True, "Small squares. Move closer."
    if camera is not None and check_flex(v, board, camera, camera.shared_bow_mm):
        return True, "Possible flex or motion. Mount the whole print flat and hold it still."
    if goal is not None:
        # A percentage of the frame alone is too permissive for small targets.
        diagonal_px = np.hypot(*v.size)
        radius = np.sqrt(np.var(goal.original, axis=0).sum()) / diagonal_px
        tolerance = min(0.035, 0.2 * radius)
        if pose_distance(v, goal, board) > tolerance:
            return True, _alignment_prompt(v, goal, tolerance * diagonal_px, mirrored)
    if corner is not None and (prompt := corner_prompt(v, *corner, mirrored=mirrored)):
        return True, prompt
    if previous is None or pose_distance(v, previous, board) > 0.002:
        return True, "Hold the target still."
    return True, ""


def replan(views, board, settings, progress):
    """Lightweight preview. The full selected workflow runs on import."""
    if len(views) < MIN_VIEWS:
        return None, []
    cfg = settings
    if cfg.model in SPLINE_MODELS or cfg.selects_model:
        cfg = replace(cfg, model="pinhole", fixed=("k3",))
    cfg = replace(cfg, mode="professional", iterations=min(cfg.iterations, 35))
    fit = calibrate(views, board, cfg, progress)
    if any(w.startswith(("Little change", "Unusual", "Radial", "Rational")) for w in fit.warnings):
        raise ValueError("More tilt variation needed. Follow the starting poses.")
    return fit, plan_views(fit, progress, attempts=64)["suggestions"]


def store_frame(frame, folder):
    """Write the unannotated full frame exactly once. Never replace a previous capture."""
    if not frame.view.usable:
        raise ValueError("No usable detection to save.")
    ok, encoded = cv.imencode(".png", frame.image, [cv.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise ValueError("Cannot encode the captured image.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("capture_%Y%m%d_%H%M%S_%f")
    for counter in range(100):
        path = folder / f"{stem}_{counter:02d}.png"
        try:
            with path.open("xb") as output:
                output.write(encoded.tobytes())
        except FileExistsError:
            continue
        return replace(frame.view, path=path.resolve())
    raise OSError("Unable to reserve a new capture name.")
