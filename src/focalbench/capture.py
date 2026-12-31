"""Live frame checks, rapid replanning and lossless local capture."""

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

from .board import View, detect
from .calibration import MIN_VIEWS, SPLINE_MODELS, calibrate
from .flex import check_flex
from .guidance import plan_views
from .measurements import spacing
from .poses import MIN_CAPTURE_DISTANCE, pose_distance
from .quality import CORNERS


@dataclass
class Frame:
    image: np.ndarray
    view: View
    contrast: float
    sharpness: float
    pitch_px: float


@dataclass
class SteadyBurst:
    """Keep just the strongest frame from three consecutive eligible exposures."""

    count: int = 0
    best: Frame | None = None

    def offer(self, frame: Frame) -> Frame | None:
        # Compare the same pose over a short interval. The weak gradient
        # measures contrast along the less distinct axis of a crossing.
        if self.best is None or frame.sharpness >= self.best.sharpness:
            self.best = frame
        self.count += 1
        return self.best if self.count == 3 else None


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


def alignment(view, goal, board):
    """Match visible corner IDs in sensor pixels, including partial ChArUco detections."""
    _, ia, ib = np.intersect1d(view.ids, goal.ids, assume_unique=True, return_indices=True)
    if len(ia) < 4:
        return None
    current, target = view.original[ia], goal.original[ib]
    start, end = current.mean(axis=0), target.mean(axis=0)
    a, b = current - start, target - end
    scale = np.linalg.norm(a) / max(1e-6, np.linalg.norm(b))
    cross = np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    turn = np.degrees(np.arctan2(cross, np.sum(a * b)))
    if board.kind == "checkerboard":
        # The same print can be detected in either order, or at quarter
        # turns for a square grid, just as in pose_distance.
        period = 90 if board.rows == board.columns else 180
        turn = (turn + period / 2) % period - period / 2
    return start, end, scale, turn


def _tolerance_px(goal):
    # A percentage of the frame alone is too permissive for small targets.
    radius = np.sqrt(np.var(goal.original, axis=0).sum())
    return min(0.035 * np.hypot(*goal.size), 0.2 * radius)


def off_target(view, goal, board):
    return pose_distance(view, goal, board) * np.hypot(*goal.size) > _tolerance_px(goal)


def _alignment_prompt(view, goal, board, mirrored):
    """Describe the move in preview axes. Image y increases downwards."""
    match = alignment(view, goal, board)
    if match is None:
        return "Bring more of the target into view."
    start, end, scale, turn = match
    delta = end - start
    if mirrored:
        delta[0] *= -1
        turn *= -1
    # If translation alone exceeds the allowed RMS, correct that before tilt.
    if np.linalg.norm(delta) > _tolerance_px(goal):
        axis = int(np.argmax(np.abs(delta)))
        direction = (("left", "right"), ("up", "down"))[axis][int(delta[axis] > 0)]
        return f"Move the pattern {direction} in the preview."
    if scale < 0.85:
        return "Move the pattern closer to the camera."
    if scale > 1.15:
        return "Move the pattern farther from the camera."
    if abs(turn) >= 6:
        direction = "clockwise" if turn > 0 else "counterclockwise"
        return f"Rotate {abs(turn):.0f}° {direction} in the preview, then match the tilt."
    return "Adjust the tilt until the rows follow the gold outline."


def check_frame(frame, board, views, previous=None, goal=None, *, camera=None, mirrored=False):
    """Return manual eligibility and separate, stricter reasons to defer auto-save."""
    v = frame.view
    if not v.usable:
        return False, v.problem
    if views and views[0].size != v.size:
        w, h = views[0].size
        return False, f"Use {w} × {h} px to append to this session."
    duplicate = any(pose_distance(v, used, board) < MIN_CAPTURE_DISTANCE for used in views)
    if duplicate:
        move = "Change the angle or position."
        if goal is not None and off_target(v, goal, board):
            move = _alignment_prompt(v, goal, board, mirrored)
        return False, f"Similar pose already saved. {move}"
    if frame.contrast < 45:
        return True, "Low contrast. Check exposure and lighting."
    if frame.sharpness < 5:
        return True, "Soft edges. Check focus and hold still."
    if 0 < frame.pitch_px < 7:
        return True, "Small squares. Move closer."
    if camera is not None and check_flex(v, board, camera, camera.shared_bow_mm):
        return True, "Possible flex or motion. Mount the whole print flat and hold it still."
    if goal is not None and off_target(v, goal, board):
        return True, _alignment_prompt(v, goal, board, mirrored)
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
    return fit, plan_views(fit, progress, attempts=96, live=True)["suggestions"]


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
