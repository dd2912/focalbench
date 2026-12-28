"""Single-camera bundle adjustment with independent per-view target poses."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import cv2 as cv
import numpy as np

from . import stereographic
from .board import Board, View
from .grid import cell_indices, counts
from .measurements import whiteners
from .spline import Spline

DISTORTION = {
    "pinhole": ("k1", "k2", "p1", "p2", "k3"),
    "rational": ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"),
    "fisheye": ("k1", "k2", "k3", "k4"),
    "spline": ("k1", "k2", "p1", "p2", "k3"),
    "stereographic": ("k1", "k2", "p1", "p2", "k3"),
}
SPLINE_MODELS = ("spline", "stereographic")
SHAPES = ("flat", "shared", "quadratic", "per_view", "flexible")
QUADRATIC_TERMS = ("center", "axis_difference", "twist")
FLEX_TERMS = (*QUADRATIC_TERMS, "horizontal_cubic", "vertical_cubic")
MODES = ("automatic", "precision", "professional", "research")
MIN_VIEWS = 3


@dataclass(frozen=True)
class Settings:
    model: str = "pinhole"
    fixed: tuple[str, ...] = ()
    huber_px: float = 1.0
    iterations: int = 60
    mode: str = "professional"
    refine: bool = False
    weighted: bool = False
    deformation: str = "flat"
    bow_sigma_mm: float = 0.5
    spline_cells: int = 6
    smoothing: float = 1.0
    auto_filter: bool = True
    group_by: str = "pose"
    folds: int = 4
    samples: int = 60
    seed: int = 117
    tolerance_px: float = 0.5
    region: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    recover_markers: bool = False
    sensor_prior: bool = False

    def __post_init__(self):
        object.__setattr__(self, "fixed", tuple(self.fixed))
        if self.model not in DISTORTION:
            raise ValueError(f"Unknown lens model {self.model}.")
        if not set(self.fixed) <= set(self.names[2:]):
            raise ValueError(f"Can only fix coefficients from {', '.join(self.names[2:])}.")
        if (
            not 0 <= self.huber_px < np.inf
            or type(self.iterations) is not int
            or self.iterations < 1
        ):
            raise ValueError("Use a nonnegative Huber threshold and a positive iteration limit.")
        if self.mode not in MODES or self.deformation not in SHAPES:
            raise ValueError("Unknown workspace mode or target deformation model.")
        if self.group_by not in ("pose", "folder"):
            raise ValueError("Group cross-validation by pose or folder.")
        if any(
            type(flag) is not bool
            for flag in (
                self.refine,
                self.weighted,
                self.auto_filter,
                self.recover_markers,
                self.sensor_prior,
            )
        ):
            raise ValueError("Use boolean measurement, filtering and prior options.")
        for value, low, high, name in [
            (self.spline_cells, 2, 12, "spline intervals"),
            (self.folds, 2, 20, "folds"),
            (self.samples, 10, 10000, "bootstrap samples"),
            (self.seed, 0, 2147483647, "seed"),
        ]:
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Use {low}–{high} for {name}.")
        if not all(0 < x < np.inf for x in (self.bow_sigma_mm, self.smoothing, self.tolerance_px)):
            raise ValueError("Bow scale, spline smoothing and pixel tolerance must be positive.")
        object.__setattr__(self, "region", tuple(self.region))
        left, top, right, bottom = self.region
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("Region must be ordered left, top, right, bottom within 0–1.")

    @property
    def selects_model(self):
        return self.mode in ("automatic", "precision")

    def with_mode(self, mode):
        """Switch workflows without applying a manual sensor assumption to model selection."""
        return replace(
            self,
            mode=mode,
            sensor_prior=self.sensor_prior and mode in ("professional", "research"),
        )

    @property
    def bow_weight(self):
        """Zero-centered bow prior expressed at a reference residual scale of 0.2 px."""
        return (0.2 / self.bow_sigma_mm) ** 2

    @property
    def shared_terms(self):
        """Number of board-shape coefficients optimized jointly with the lens."""
        return {"shared": 1, "quadratic": 3}.get(self.deformation, 0)

    @property
    def local_terms(self):
        """Number of shape coefficients specific to each exposure."""
        return {"per_view": 1, "flexible": len(FLEX_TERMS)}.get(self.deformation, 0)

    @property
    def detection(self):
        return {
            "refine": self.refine,
            "weighted": self.weighted,
            "recover_markers": self.recover_markers,
        }

    @property
    def names(self):
        return ("fx", "fy", "cx", "cy") + DISTORTION[self.model]

    @property
    def free(self):
        return np.array([i for i, name in enumerate(self.names) if name not in self.fixed])


def matrix(params):
    fx, fy, cx, cy = params[:4]
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def project(xyz, pose, params, model, spline=None, *, pose_only=False):
    """Return pixel locations and Jacobians for intrinsics and board-to-camera pose."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 1, 3)
    if model == "stereographic":
        base = stereographic.project(xyz, pose, matrix(params), params[4:])
        return spline.project(*base, pose_only=pose_only) if spline is not None else base
    args = (xyz, pose[:3], pose[3:], matrix(params), params[4:])
    if model == "fisheye":
        xy, jac = cv.fisheye.projectPoints(*args)
        return xy.reshape(-1, 2), jac[:, :8], jac[:, 8:14]
    xy, jac = cv.projectPoints(*args)
    if model == "spline":
        if spline is None:
            raise ValueError("Spline projection needs a control grid.")
        return spline.project(xy.reshape(-1, 2), jac[:, 6:], jac[:, :6], pose_only=pose_only)
    return xy.reshape(-1, 2), jac[:, 6:], jac[:, :6]


def shape_profile(xyz, board, deformation="shared"):
    """Dimensionless basis for displacement along board +Z in millimetres.

    The outer print edges are at ±1. The mean of the four vertex heights is
    zero. Constant and linear terms would duplicate the board-to-camera pose.
    Shared terms are invariant to reversing a rectangular checkerboard by 180°.
    The odd cubic terms describe S-shaped flex separately for each exposure.
    """
    u, v = (2 * xyz[:, :2] / board.size_mm - 1).T
    center = 1 - (u**2 + v**2) / 2
    if deformation == "flexible":
        return np.column_stack((center, (v**2 - u**2) / 2, u * v, u**3, v**3))
    if deformation == "quadratic":
        return np.column_stack((center, (v**2 - u**2) / 2, u * v))
    return center[:, None]


def bent_points(xyz, board, bow_mm):
    """Apply a scalar bow or a vector in QUADRATIC_TERMS or FLEX_TERMS order."""
    bow = np.atleast_1d(bow_mm)
    if not np.any(bow):
        return xyz
    obj = xyz.copy()
    mode = {1: "shared", 3: "quadratic", 5: "flexible"}[bow.size]
    obj[:, 2] += shape_profile(obj, board, mode) @ bow
    return obj


@dataclass
class Calibration:
    board: Board
    settings: Settings
    views: list[View]
    params: np.ndarray
    poses: np.ndarray
    residuals: list[np.ndarray]
    costs: list[float]
    covariance: np.ndarray | None
    warnings: list[str]
    spline: Spline | None = None
    bows_mm: np.ndarray | None = None
    joint_covariance: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)

    def project(self, xyz, pose):
        return project(xyz, pose, self.params, self.settings.model, self.spline)

    @property
    def size(self):
        return self.views[0].size

    @property
    def shared_bow_mm(self):
        """Frozen print shape for unseen views. A per-view bend cannot be transferred."""
        return self.bows_mm[0] if self.settings.shared_terms else 0.0

    @property
    def K(self):
        return matrix(self.params)

    @property
    def D(self):
        return self.params[4:]

    @property
    def errors(self):
        return np.linalg.norm(np.vstack(self.residuals), axis=1)

    @property
    def rms(self):
        return float(np.sqrt(np.mean(self.errors**2)))

    @property
    def per_view(self):
        return np.array([np.sqrt(np.sum(r**2) / len(r)) for r in self.residuals])

    @property
    def correlation(self):
        if self.covariance is None:
            return None
        std = np.sqrt(np.diag(self.covariance))
        denom = np.outer(std, std)
        return np.divide(self.covariance, denom, out=np.zeros_like(denom), where=denom > 0)

    def coverage(self, cols=12, rows=8):
        pixels = np.vstack([v.pixels for v in self.views])
        return counts(cell_indices(pixels, self.size, cols=cols, rows=rows), cols, rows)

    def maps(self):
        """Undistorted output pixel to distorted source pixel, retaining K and size."""
        if self.settings.model == "stereographic":
            w, h = self.size
            mx = np.empty((h, w), dtype=np.float32)
            my = np.empty_like(mx)
            inverse = np.linalg.inv(self.K)
            for start in range(0, h, 32):
                y, x = np.mgrid[start : min(start + 32, h), :w]
                rays = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size))) @ inverse.T
                uv = stereographic.pixels(rays, self.K, self.D)
                observed = self.spline.warp(uv).reshape(*x.shape, 2)
                mx[start : start + 32], my[start : start + 32] = (
                    observed[:, :, 0],
                    observed[:, :, 1],
                )
            return mx, my
        module = cv.fisheye if self.settings.model == "fisheye" else cv
        mx, my = module.initUndistortRectifyMap(
            self.K, self.D, np.eye(3), self.K, self.size, cv.CV_32FC1
        )
        if self.spline is not None:
            for start in range(0, len(mx), 32):
                rows = slice(start, start + 32)
                warped = self.spline.warp(np.dstack((mx[rows], my[rows])))
                mx[rows], my[rows] = warped[:, :, 0], warped[:, :, 1]
        return mx, my

    def undistort(self, image):
        if image.shape[:2][::-1] != self.size:
            raise ValueError(f"Expected an image of size {self.size}.")
        return cv.remap(image, *self.maps(), cv.INTER_LINEAR)

    def projection_grid(self, cols=12, rows=8):
        """One-sigma pixel covariance of fixed ideal rays from intrinsic uncertainty."""
        w, h = self.size
        x, y = np.meshgrid((np.arange(cols) + 0.5) * w / cols, (np.arange(rows) + 0.5) * h / rows)
        rays = np.column_stack((x.ravel(), y.ravel(), np.ones(x.size))) @ np.linalg.inv(self.K).T
        xy, jac, _ = self.project(rays, np.zeros(6))
        return xy, self.projection_covariance(jac)

    def projection_covariance(self, jac):
        """Propagate the fitted lens covariance through fixed-ray pixel Jacobians."""
        if self.covariance is None:
            raise ValueError("Intrinsic covariance is unavailable.")
        free = np.r_[self.settings.free, np.arange(len(self.params), jac.shape[1])]
        j = jac[:, free].reshape(-1, 2, len(free))
        cov = (
            self.covariance
            if self.spline is None
            else self.joint_covariance[: len(free), : len(free)]
        )
        return j @ cov @ j.transpose(0, 2, 1)


def _initialize(objects, views, settings):
    w, h = views[0].size
    scale = max(w, h)
    initial = cv.initCameraMatrix2D(
        [obj.astype(np.float32) for obj in objects],
        [v.pixels.astype(np.float32) for v in views],
        (w, h),
        aspectRatio=1.0,
    )
    f = initial[0, 0]
    if not 0.15 * scale < f < 8 * scale:
        f = float(scale)
    params = np.zeros(len(settings.names))
    params[:4] = (f, f, (w - 1) / 2, (h - 1) / 2)
    if settings.model == "stereographic":
        return stereographic.initialize(objects, views, params)
    poses = []
    for obj, view in zip(objects, views):
        ok, r, t = cv.solvePnP(obj, np.ascontiguousarray(view.pixels), matrix(params), None)
        if not ok or not np.isfinite([r, t]).all() or t[2, 0] <= 0:
            raise ValueError(f"Cannot initialize pose for {view.path.name}. Check board settings.")
        poses.append(np.r_[r.ravel(), t.ravel()])
    return params, np.array(poses)


@dataclass
class _State:
    params: np.ndarray
    poses: np.ndarray
    spline: Spline | None
    bows: np.ndarray

    def step(self, settings, delta, local):
        params = self.params.copy()
        free = settings.free
        params[free] += delta[: len(free)]
        grid = self.spline
        if grid is not None:
            grid = grid.shifted(delta[len(free) : len(free) + grid.controls.size])
        bows = self.bows
        if settings.shared_terms:
            bows = bows + delta[-settings.shared_terms :]
        elif settings.local_terms:
            bows = bows + local[:, 6:]
        return _State(params, self.poses + local[:, :6], grid, bows)


def model_jacobians(intr, extr, settings, pose, profile):
    """Select the optimized camera, lens grid, pose and target-shape variables."""
    if settings.fixed:
        intr = np.column_stack((intr[:, settings.free], intr[:, len(settings.names) :]))
    if settings.deformation != "flat":
        # A unit bow moves each point along the board normal in camera axes.
        normal = cv.Rodrigues(pose[:3])[0][:, 2]
        db = (extr[:, 3:6] @ normal)[:, None] * profile.repeat(2, axis=0)
        if settings.shared_terms:
            intr = np.column_stack((intr, db))
        else:
            extr = np.column_stack((extr, db))
    return intr, extr


def sensor_penalty(params, size):
    """Soft preference for square pixels and a principal point near the sensor center.

    One percent log-aspect or 3% of either image dimension has the same
    cost as a 0.5 px miss. Both focal lengths remain free to change.
    """
    w, h = size
    fx, fy, cx, cy = params[:4]
    weights = 0.5 / np.array([0.01, 0.03 * w, 0.03 * h])
    residual = np.array([np.log(fx / fy), cx - (w - 1) / 2, cy - (h - 1) / 2])
    jac = np.zeros((3, len(params)))
    jac[0, :2] = (1 / fx, -1 / fy)
    jac[1, 2] = jac[2, 3] = 1
    return residual * weights, jac * weights[:, None]


def _linearize(objects, profiles, views, state, settings, transforms, penalty):
    # Global variables are free intrinsics, optional spline and shared bow, in that
    # order. Each frame contributes six pose variables and optionally its own bow.
    free = settings.free
    threshold = settings.huber_px
    n = len(free) + (0 if state.spline is None else state.spline.controls.size)
    n += settings.shared_terms
    camera = np.zeros((n, n + 1))
    cross, local, residuals = [], [], []
    cost = 0.0
    bow_weight = settings.bow_weight
    for i, (obj, view, pose) in enumerate(zip(objects, views, state.poses)):
        if settings.deformation != "flat":
            obj = obj.copy()
            obj[:, 2] = profiles[i] @ state.bows[i]
        predicted, intr, extr = project(obj, pose, state.params, settings.model, state.spline)
        residual = view.pixels - predicted
        residuals.append(residual)
        intr, extr = model_jacobians(intr, extr, settings, pose, profiles[i])
        j = np.column_stack((intr, extr, residual.ravel()))
        if transforms is not None:
            j = (transforms[i] @ j.reshape(-1, 2, j.shape[1])).reshape(j.shape)
        norms = np.linalg.norm(j[:, -1].reshape(-1, 2), axis=1)
        if threshold:
            core = np.minimum(norms, threshold)
            cost += float(np.sum(core * (2 * norms - core)))
            j *= np.sqrt(threshold / np.maximum(norms, threshold)).repeat(2)[:, None]
        else:
            cost += float(norms @ norms)
        block = j.T @ j
        if settings.local_terms:
            indices = np.arange(n + 6, n + 6 + settings.local_terms)
            cost += bow_weight * (state.bows[i] @ state.bows[i])
            block[indices, indices] += bow_weight
            block[indices, -1] -= bow_weight * state.bows[i]
        camera[:, :n] += block[:n, :n]
        camera[:, -1] += block[:n, -1]
        cross.append(block[:n, n:-1].copy())
        local.append(block[n:-1, n:].copy())
    if settings.sensor_prior:
        error, jac = sensor_penalty(state.params, views[0].size)
        jac = jac[:, free]
        camera[: len(free), : len(free)] += jac.T @ jac
        camera[: len(free), -1] -= jac.T @ error
        cost += error @ error
    if settings.shared_terms:
        indices = np.arange(n - settings.shared_terms, n)
        camera[indices, indices] += bow_weight
        camera[indices, -1] -= bow_weight * state.bows[0]
        cost += bow_weight * (state.bows[0] @ state.bows[0])
    if state.spline is not None:
        field = state.spline.controls.ravel()
        cells = slice(len(free), len(free) + len(field))
        camera[cells, cells] += penalty
        camera[cells, -1] -= penalty @ field
        cost += field @ penalty @ field
    return float(cost), residuals, (camera, np.stack(cross), np.stack(local))


def _reduced(blocks, damping):
    # Schur elimination. Store one global normal matrix even for dense grids.
    global_block, cross, local = blocks
    camera, pose = global_block.copy(), local.copy()
    for block in (camera, pose):
        d = np.arange(block.shape[-2])
        block[..., d, d] *= 1 + damping
    terms = np.concatenate([cross.transpose(0, 2, 1), pose[:, :, -1:]], axis=2)
    solved = np.linalg.solve(pose[:, :, :-1], terms)
    camera -= np.einsum("ijk,ikl->jl", cross, solved)
    return camera[:, :-1], camera[:, -1], solved


def fit_information(fit):
    """Pose-marginalized normal matrix at a finished fit, with the same weights and priors."""
    settings = fit.settings
    objects = [fit.board.points(v.ids) for v in fit.views]
    profiles = [shape_profile(o, fit.board, settings.deformation) for o in objects]
    transforms = whiteners(fit.views) if settings.weighted else None
    penalty = fit.spline.penalty(settings.smoothing) if fit.spline is not None else None
    bows = fit.bows_mm if fit.bows_mm is not None else np.zeros(len(fit.views))
    state = _State(fit.params, fit.poses, fit.spline, bows.reshape(len(fit.views), -1))
    _, _, blocks = _linearize(objects, profiles, fit.views, state, settings, transforms, penalty)
    reduced, _, _ = _reduced(blocks, 0.0)
    return (reduced + reduced.T) / 2


def _covariance(blocks, cost, dof, warnings):
    try:
        reduced, _, _ = _reduced(blocks, 0.0)
        reduced = (reduced + reduced.T) / 2
        scale = np.sqrt(np.maximum(np.diag(reduced), 0))
        if np.any(scale == 0):
            raise np.linalg.LinAlgError
        normalized = reduced / np.outer(scale, scale)
        eig = np.linalg.eigvalsh(normalized)
        if eig[0] <= 1e-13 * eig[-1]:
            raise np.linalg.LinAlgError
        if eig[0] < 1e-7 * eig[-1]:
            warnings.append(
                "Weakly constrained lens terms. Try fewer coefficients or more varied poses."
            )
        return np.linalg.inv(normalized) / np.outer(scale, scale) * (cost / dof)
    except np.linalg.LinAlgError:
        warnings.append(
            "Covariance unavailable. Add distinct tilted views or simplify the lens model."
        )
        return None


def distinct_detections(views):
    """Count exact repeats once, before pose similarity and folder grouping."""
    return len({(v.ids.tobytes(), v.pixels.tobytes()) for v in views})


def _validate(views, board):
    if len(views) < MIN_VIEWS:
        raise ValueError(f"Need at least {MIN_VIEWS} usable images from different angles.")
    objects = []
    for view in views:
        if view.size != views[0].size:
            raise ValueError(
                f"{view.path.name} is {view.size}. All views must match {views[0].size}."
            )
        if not view.usable or min(view.size) <= 0:
            raise ValueError(f"Unusable view {view.path.name}. {view.problem}")
        if (
            view.pixels.shape != (len(view.ids), 2)
            or not np.isfinite(view.pixels).all()
            or view.original.shape != view.pixels.shape
            or not np.isfinite(view.original).all()
            or view.ids.ndim != 1
            or not np.issubdtype(view.ids.dtype, np.integer)
            or len(np.unique(view.ids)) != len(view.ids)
            or np.min(view.ids) < 0
            or np.max(view.ids) >= board.corner_count
        ):
            raise ValueError(f"Invalid corner coordinates or IDs in {view.path.name}.")
        points = board.points(view.ids)
        if np.linalg.matrix_rank(np.diff(points, axis=0)) < 2:
            raise ValueError(f"Collinear target points in {view.path.name}.")
        if np.linalg.matrix_rank(np.diff(view.pixels, axis=0)) < 2:
            raise ValueError(f"Collinear image points in {view.path.name}.")
        objects.append(points)
    if distinct_detections(views) < MIN_VIEWS:
        raise ValueError(
            "Use at least three distinct target poses. Repeated frames are insufficient."
        )
    return objects


def _check_geometry(fit):
    """Warn about physically dubious fits even if training reprojection error is small."""
    normals = np.stack([cv.Rodrigues(pose[:3])[0][:, 2] for pose in fit.poses])
    # In-plane rotations and changes of distance leave the plane normal unchanged.
    # Comparing just the first photo with the rest makes this warning depend
    # on input order. Stop as soon as any pair spans ten degrees.
    if not any(np.any(np.abs(normals @ n) <= np.cos(np.deg2rad(10))) for n in normals):
        fit.warnings.append(
            "Little change in board tilt. Focal length is unreliable. Tilt the board about both axes."
        )
    w, h = fit.size
    fx, fy, cx, cy = fit.params[:4]
    if not (0 <= cx < w and 0 <= cy < h) or max(fx, fy) > 6 * max(w, h):
        fit.warnings.append("Unusual focal length or principal point. Check angles and lens model.")
    # Check the radial mapping over the ideal rectified image used by maps().
    radius = np.hypot(max(cx, w - 1 - cx) / fx, max(cy, h - 1 - cy) / fy)
    r = np.linspace(0, radius, 512)
    if fit.settings.model == "fisheye":
        theta = np.arctan(r)
        mapped = theta * np.polynomial.polynomial.polyval(theta**2, np.r_[1, fit.D])
    else:
        if fit.settings.model == "stereographic":
            r = 2 * np.tan(np.arctan(r) / 2)
        num = np.polynomial.polynomial.polyval(r**2, np.r_[1, fit.D[[0, 1, 4]]])
        den = np.polynomial.polynomial.polyval(r**2, np.r_[1, fit.D[5:]])
        if np.any(den <= 0):
            fit.warnings.append(
                "Rational model has a pole in the output field. Simplify the lens model."
            )
            return
        mapped = r * num / den
    if np.any(np.diff(mapped) <= 0):
        fit.warnings.append(
            "Radial distortion folds in the output field. Add edge observations or fix higher terms."
        )


def _optimize(state, objects, profiles, views, board, settings, transforms, warnings, progress):
    penalty = state.spline.penalty(settings.smoothing) if state.spline is not None else None

    def linearize(point):
        return _linearize(objects, profiles, views, point, settings, transforms, penalty)

    cost, residuals, blocks = linearize(state)
    costs = [cost]
    damping = 1e-3
    for i in range(settings.iterations):
        if progress:
            progress(i, settings.iterations, f"Optimizing · iteration {i + 1}")
        try:
            a, b, solved = _reduced(blocks, damping)
            delta = np.linalg.solve(a, b)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                "Degenerate geometry. Add more images from different angles."
            ) from error
        local = solved[:, :, -1] - solved[:, :, :-1] @ delta
        if not np.isfinite(delta).all() or not np.isfinite(local).all():
            raise ValueError("Nonfinite solver step. Check angles, lens and target geometry.")
        candidate = state.step(settings, delta, local)
        # A stereographic image can include a board whose top-left vertex
        # is behind the camera even when every measured corner is in front.
        forward = settings.model == "stereographic" or np.all(candidate.poses[:, 5] > 0)
        if np.all(candidate.params[:2] > 0) and forward:
            new = linearize(candidate)
            if np.isfinite(new[0]) and new[0] < cost:
                state = candidate
                cost, residuals, blocks = new
                costs.append(cost)
                damping = max(damping / 3, 1e-12)
                if costs[-2] - cost < 1e-10 * max(1, costs[-2]):
                    break
                continue
        damping *= 10
        if damping > 1e10:
            break
    else:
        warnings.append("Iteration limit reached. Check the cost curve before using this fit.")
    params, poses = state.params, state.poses
    if not np.isfinite(cost) or not np.isfinite(params).all():
        raise ValueError("Calibration diverged. Check the target geometry and point detections.")
    if len(costs) == 1 and cost > 1e-6:
        raise ValueError(
            "No improvement from initialization. Check board settings and camera model."
        )
    for obj, pose, bow in zip(objects, poses, state.bows):
        obj = bent_points(obj, board, bow)
        depths = obj @ cv.Rodrigues(pose[:3])[0][2] + pose[5]
        if (np.max(depths) if settings.model == "stereographic" else np.min(depths)) <= 0:
            raise ValueError("Estimated target behind the camera. Review the detections.")
    return state, costs, residuals, blocks


def calibrate(
    views: Sequence[View], board: Board, settings=Settings(), progress: Callable | None = None
) -> Calibration:
    """Fit all selected views. Reprojection errors are measured minus predicted, in px."""
    views = list(views)
    objects = _validate(views, board)
    if settings.refine and any(view.raw_pixels is None for view in views):
        raise ValueError("Missing original corners. Run detection with refine=True.")
    free = settings.free
    warnings = []
    if len(views) < 8:
        warnings.append(
            "Few views. Capture more tilted boards across the frame before relying on this fit."
        )
    transforms = whiteners(views) if settings.weighted else None
    if (
        settings.deformation == "quadratic"
        and board.kind == "checkerboard"
        and board.columns == board.rows
    ):
        raise ValueError(
            "A square checkerboard can swap axes between images. Use shared bow or a marked target."
        )
    profiles = [shape_profile(obj, board, settings.deformation) for obj in objects]
    params, poses = _initialize(objects, views, settings)
    terms = max(1, settings.shared_terms, settings.local_terms)
    state = _State(params, poses, None, np.zeros((len(views), terms)))
    if settings.model in SPLINE_MODELS:
        # Fit the global projection before allowing local controls to absorb pose errors.
        grid = Spline.create(views[0].size, settings.spline_cells)
        if sum(len(v.ids) for v in views) < 2 * grid.controls.size:
            raise ValueError(
                "Too few points for this spline grid. Use fewer intervals or more views."
            )
        base = replace(settings, model="pinhole") if settings.model == "spline" else settings
        state, *_ = _optimize(
            state, objects, profiles, views, board, base, transforms, [], progress
        )
        state.spline = grid
    state, costs, residuals, blocks = _optimize(
        state, objects, profiles, views, board, settings, transforms, warnings, progress
    )
    params, poses, cost = state.params, state.poses, costs[-1]
    dof = 2 * sum(map(len, residuals)) - len(blocks[0]) - blocks[2].shape[1] * len(views)
    if dof <= 0:
        raise ValueError("Insufficient observations for the selected model.")
    joint = _covariance(blocks, cost, dof, warnings)
    covariance = None if joint is None else joint[: len(free), : len(free)]
    result = Calibration(
        board,
        settings,
        views,
        params,
        poses,
        residuals,
        costs,
        covariance,
        warnings,
        spline=state.spline,
        bows_mm=state.bows.squeeze(axis=1)
        if settings.deformation in ("per_view", "shared")
        else state.bows
        if terms > 1
        else None,
        joint_covariance=joint if state.spline is not None else None,
    )
    if result.spline is not None:
        if result.spline.min_determinant() <= 0:
            raise ValueError(
                "Spline folds inside the image. Increase smoothing or reduce the grid."
            )
        if np.mean(result.coverage(settings.spline_cells, settings.spline_cells) > 0) < 0.8:
            warnings.append(
                "Sparse spline coverage. Test the correction on independent edge views."
            )
    if np.max(np.abs(state.bows)) > 3 * settings.bow_sigma_mm:
        warnings.append("Large fitted target bow. Verify target rigidity and dimensions.")
    _check_geometry(result)
    if result.rms > 1.0:
        warnings.append("RMS exceeds 1 px. Inspect high-error views and target dimensions.")
    if np.mean(result.coverage() > 0) < 0.5:
        warnings.append("Corners cover less than half of the grid. Add views near image edges.")
    return result
