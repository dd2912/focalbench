"""Seeded synthetic benchmark with known ray directions, target shape and corner noise."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2 as cv
import numpy as np

from . import __version__
from .board import Board, View
from .calibration import Settings
from .demo import POSES, SIZE, D, K
from .geometry import ray_rotation, unit_rays
from .quality import corner_masks, pixel_grid
from .selection import solve

DEPTHS_MM = (350, 700, 1400)
BASELINE_MM = 100


@dataclass(frozen=True)
class Scenario:
    trials: int = 3
    seed: int = 117
    noise_px: float = 0.12
    bow_mm: float = 0.5
    variation_mm: float = 0.15
    ripple_px: float = 0.45
    axis_difference_mm: float = 0.0
    twist_mm: float = 0.0
    include_selection: bool = False

    def __post_init__(self):
        if type(self.trials) is not int or not 1 <= self.trials <= 1000:
            raise ValueError("Use 1–1000 benchmark trials.")
        if type(self.seed) is not int or not 0 <= self.seed <= 2147483647:
            raise ValueError("Use a nonnegative 32-bit seed.")
        if not (
            0 <= self.noise_px <= 5
            and abs(self.bow_mm) <= 10
            and 0 <= self.variation_mm <= 10
            and 0 <= self.ripple_px <= 10
            and abs(self.axis_difference_mm) <= 10
            and abs(self.twist_mm) <= 10
            and type(self.include_selection) is bool
        ):
            raise ValueError("Invalid simulated noise, target bow or lens ripple.")


def _pixels(xyz, ripple):
    """Known independent generating camera with a non-polynomial field in pixel axes."""
    xy = cv.projectPoints(np.ascontiguousarray(xyz), np.zeros(3), np.zeros(3), K, D)[0].reshape(
        -1, 2
    )
    u, v = ((xy + 0.5) * (2 * np.pi) / SIZE).T
    return xy + ripple * np.column_stack((np.sin(1.4 * u) * np.cos(v), np.cos(u) * np.sin(1.3 * v)))


def synthetic_views(case, rng):
    """Return the configured board observations without a control."""
    board, views, _ = _observations(case, rng, paired=False)
    return board, views


def _observations(case, rng, *, paired):
    """Use identical poses, corner IDs, weights and noise for the flat control."""
    board = Board("checkerboard", 14, 11, 16.0)
    ids = np.arange(board.corner_count)
    points = board.points(ids)
    mid = np.array([*board.size_mm, 0.0]) * 0.5
    centered = points - mid
    profile = 1 - 0.5 * np.sum((centered[:, :2] / mid[:2]) ** 2, axis=1)
    u, v = (centered[:, :2] / mid[:2]).T
    static = (v**2 - u**2) * case.axis_difference_mm / 2 + u * v * case.twist_mm
    views, control = [], []
    for i, (rx, ry, rz, x, y, z) in enumerate(POSES):
        angles = np.array([rx, ry, rz]) + rng.normal(0, 1, 3)
        r = cv.Rodrigues(np.deg2rad(angles))[0]
        target = centered.copy()
        target[:, 2] = static + profile * (case.bow_mm + rng.normal(0, case.variation_mm))
        uv = _pixels(target @ r.T + [x, y, z], case.ripple_px)
        keep = ((uv >= 4) & (uv < np.asarray(SIZE) - 4)).all(axis=1)
        if paired:
            flat = _pixels(centered @ r.T + [x, y, z], case.ripple_px)
            keep &= ((flat >= 4) & (flat < np.asarray(SIZE) - 4)).all(axis=1)
        # Direction and strength of the simulated uncertainty are known. These
        # are oracle weights to test the solver, independent of image estimation.
        count = int(keep.sum())
        angle = rng.uniform(0, np.pi, count)
        c, s = np.cos(angle), np.sin(angle)
        axes = np.stack((c, -s, s, c), axis=1).reshape(-1, 2, 2)
        std = rng.choice((0.5, 1.0, 2.5), size=(count, 2), p=(0.35, 0.5, 0.15))
        noise = np.einsum("ijk,ik->ij", axes, std * rng.normal(size=std.shape)) * case.noise_px
        info = (axes / std[:, None, :] ** 2) @ axes.transpose(0, 2, 1)
        view = View(
            Path(f"simulation-{i:02d}.png"), SIZE, ids[keep], uv[keep] + noise, information=info
        )
        views.append(view)
        if paired:
            control.append(replace(view, pixels=flat[keep] + noise))
    return board, views, control


def _reconstruct(fit, ripple, rotation):
    """Triangulate independent virtual landmarks after a known X translation.

    The world frame is halfway between the two camera centers, with axes
    parallel to both. The orientation alignment comes from a separate grid.
    No target observations, pose fitting or noise enter the landmark test.
    """
    y, x = np.mgrid[-0.38:0.38:13j, -0.43:0.43:17j]
    directions = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)])
    baseline = np.array([BASELINE_MM, 0.0, 0.0])
    results = []
    for z in DEPTHS_MM:
        world = directions * z
        left = _pixels(world + baseline / 2, ripple)
        right = _pixels(world - baseline / 2, ripple)
        if not all(((p >= 0) & (p < SIZE)).all() for p in (left, right)):
            raise ValueError("Synthetic landmarks outside the sensor.")
        a = unit_rays(fit, left) @ rotation
        b = unit_rays(fit, right) @ rotation
        cross = np.sum(a * b, axis=1)
        det = 1 - cross**2
        if np.any(det <= 1e-10):
            raise ValueError("Synthetic landmark rays are parallel.")
        da, db = a @ baseline, b @ baseline
        first = (da - cross * db) / det
        second = (cross * da - db) / det
        if min(first.min(), second.min()) <= 0:
            raise ValueError("Synthetic reconstruction falls behind the camera.")
        p = first[:, None] * a - baseline / 2
        q = second[:, None] * b + baseline / 2
        miss = np.linalg.norm((p + q) / 2 - world, axis=1)
        results.append(
            {
                "depth_mm": z,
                "points": len(world),
                "rms_mm": float(np.sqrt(np.mean(miss**2))),
                "p95_mm": float(np.percentile(miss, 95)),
                "ray_gap_rms_mm": float(np.sqrt(np.mean(np.sum((p - q) ** 2, axis=1)))),
            }
        )
    return results


def _ray_errors(fit, ripple):
    # Sample known incident rays independently of any target corner. Align only
    # a common rotation, which can otherwise be absorbed into the board poses.
    ideal = pixel_grid(SIZE)
    directions = np.column_stack((ideal, np.ones(len(ideal)))) @ np.linalg.inv(K).T
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    pixels = _pixels(directions, ripple)
    rays = unit_rays(fit, pixels)
    rotation = ray_rotation(rays, directions)
    aligned = rays @ rotation
    errors = np.linalg.norm(_pixels(aligned, ripple) - pixels, axis=1)
    # atan2 retains accuracy for the tiny differences in noiseless trials.
    sine = np.linalg.norm(np.cross(aligned, directions), axis=1)
    cosine = np.sum(aligned * directions, axis=1)
    angles = np.degrees(np.arctan2(sine, cosine))
    corners = corner_masks(ideal, SIZE).any(axis=0)
    return {
        "training_rms_px": fit.rms,
        "ray_rms_px": float(np.sqrt(np.mean(errors**2))),
        "corner_ray_rms_px": float(np.sqrt(np.mean(errors[corners] ** 2))),
        "angular_mean_deg": float(np.mean(angles)),
        "angular_p95_deg": float(np.percentile(angles, 95)),
        "corner_angular_mean_deg": float(np.mean(angles[corners])),
        "corner_angular_p95_deg": float(np.percentile(angles[corners], 95)),
        "reconstruction": _reconstruct(fit, ripple, rotation),
    }


def _summarize(row):
    valid = [t for t in row["trials"] if "failure" not in t]
    row["successful"] = len(valid)
    for key in (
        "training_rms_px",
        "ray_rms_px",
        "corner_ray_rms_px",
        "angular_mean_deg",
        "angular_p95_deg",
        "corner_angular_mean_deg",
        "corner_angular_p95_deg",
    ):
        row[key] = float(np.median([t[key] for t in valid])) if valid else None
    row["reconstruction"] = [
        {
            "depth_mm": depth,
            **{
                key: float(np.median([t["reconstruction"][i][key] for t in valid]))
                if valid
                else None
                for key in ("rms_mm", "p95_mm", "ray_gap_rms_mm")
            },
        }
        for i, depth in enumerate(DEPTHS_MM)
    ]


def benchmark(case=Scenario(), progress=None):
    """Compare methods on the same random photo measurements in every trial."""
    base = Settings(mode="research")
    weighted = replace(base, weighted=True)
    flexible = replace(weighted, deformation="per_view")
    methods = [
        ("Pinhole", base),
        ("Weighted", weighted),
        ("Weighted + shared bow", replace(weighted, deformation="shared")),
        ("Weighted + per-view bow", flexible),
        ("Weighted + bow + spline", replace(flexible, model="spline", smoothing=0.3)),
    ]
    if case.axis_difference_mm or case.twist_mm or case.include_selection:
        methods.append(("Shared bend and twist", replace(base, deformation="quadratic")))
    if case.include_selection:
        methods.extend(
            [("Automatic", Settings(mode="automatic")), ("Precision", Settings(mode="precision"))]
        )
    rng = np.random.default_rng(case.seed)
    paired = bool(case.bow_mm or case.variation_mm or case.axis_difference_mm or case.twist_mm)
    shapes = ("deformed", "flat") if paired else ("flat",)
    results = {
        shape: [{"label": name, "settings": asdict(cfg), "trials": []} for name, cfg in methods]
        for shape in shapes
    }
    per_trial = len(methods) * len(shapes)
    for trial in range(case.trials):
        board, views, flat = _observations(case, rng, paired=paired)
        for group, (shape, data) in enumerate(zip(shapes, (views, flat))):
            for index, (name, cfg) in enumerate(methods):
                step = trial * per_trial + group * len(methods) + index
                title = f"Trial {trial + 1} of {case.trials} · {shape} board · {name}"

                def check(*_, step=step, title=title):
                    if progress:
                        progress(step, case.trials * per_trial, title)

                check()
                row = results[shape][index]
                try:
                    fit = solve(data, board, cfg, check)
                    metrics = _ray_errors(fit, case.ripple_px)
                    row["trials"].append(
                        dict(
                            metrics,
                            warnings=fit.warnings,
                            selected=fit.diagnostics.get("selection", {}).get("selected"),
                        )
                    )
                except (ValueError, cv.error, np.linalg.LinAlgError) as error:
                    row["trials"].append({"failure": str(error)})
    for rows in results.values():
        for row in rows:
            _summarize(row)
    return {
        "format": "focalbench-benchmark-v1",
        "scenario": asdict(case),
        "camera_matrix": K.tolist(),
        "distortion_coefficients": D.tolist(),
        "size": list(SIZE),
        "baseline_mm": BASELINE_MM,
        "board": asdict(board),
        "versions": {"focalbench": __version__, "opencv": cv.__version__, "numpy": np.__version__},
        "weights": "known synthetic relative precision",
        "target_shape": shapes[0],
        "methods": results[shapes[0]],
        "flat_control": {
            "scenario": asdict(
                replace(case, bow_mm=0.0, variation_mm=0.0, axis_difference_mm=0.0, twist_mm=0.0)
            ),
            "target_shape": "flat",
            "methods": results["flat"],
        }
        if paired
        else None,
    }
