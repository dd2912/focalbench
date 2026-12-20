"""Next-view planning from the fitted camera, observed poses and target shape."""

from pathlib import Path

import cv2 as cv
import numpy as np

from .board import View
from .calibration import bent_points, fit_information, model_jacobians, shape_profile
from .geometry import project_rays, unit_rays
from .poses import MIN_CAPTURE_DISTANCE, pose_distance
from .quality import CORNERS, corner_masks, pixel_grid, relative


def board_mesh(board, step=1):
    """Printed pattern vertices in the board frame in mm, including the outer border."""
    y, x = np.mgrid[0 : board.rows + 0.1 : step, 0 : board.columns + 0.1 : step]
    return np.stack([x, y, np.zeros_like(x)], axis=2).astype(float) * board.square_mm


def _expected_bow(fit):
    """Use the fitted print, or the median observed shape for time-varying bends."""
    if fit.bows_mm is None:
        return 0.0
    return np.median(fit.bows_mm, axis=0).tolist()


def project_board(board, size, pose, fit=None, *, mesh=None):
    """Project an overlay, using approximate perspective only for pre-calibration hints."""
    obj = board_mesh(board) if mesh is None else mesh
    if fit is None:
        w, h = size
        f = float(max(size))
        k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        xy = cv.projectPoints(obj.reshape(-1, 3), pose[:3], pose[3:], k, None)[0]
    else:
        if fit.bows_mm is not None:
            obj = bent_points(obj.reshape(-1, 3), board, _expected_bow(fit)).reshape(obj.shape)
        camera = obj.reshape(-1, 3) @ cv.Rodrigues(pose[:3])[0].T + pose[3:]
        xy = project_rays(camera, fit.params, fit.settings.model, fit.spline)
    return xy.reshape(*obj.shape[:-1], 2)


def guide_target(board, size, spec, fit):
    """Project the board and its interior IDs for both guidance and live matching."""
    mesh = project_board(board, size, np.asarray(spec["pose"]), fit)
    goal = View(
        Path("suggestion"), size, np.arange(board.corner_count), mesh[1:-1, 1:-1].reshape(-1, 2)
    )
    return mesh, goal


def _pose(board, angles, center):
    """A board-center position and XYZ Euler angles to a board-to-camera Rodrigues pose."""
    x, y, z = np.deg2rad(angles)
    rot = (
        cv.Rodrigues(np.array([0.0, 0.0, z]))[0]
        @ cv.Rodrigues(np.array([0.0, y, 0.0]))[0]
        @ cv.Rodrigues(np.array([x, 0.0, 0.0]))[0]
    )
    mid = np.r_[board.size_mm, 0.0] * 0.5
    return np.r_[cv.Rodrigues(rot)[0].ravel(), center - rot @ mid], rot


def starter(board, size, index):
    """A varied first set before intrinsics can be estimated. Depth is illustrative."""
    steps = [
        (0, 0, 0, 0, 0),
        (-24, 14, 6, -0.12, -0.08),
        (14, 28, -8, 0.12, 0.07),
        (25, -15, 22, -0.1, 0.05),
        (-15, -30, -12, 0.1, -0.07),
        (25, 20, 85, 0, 0),
    ]
    a, b, c, x, y = steps[index % len(steps)]
    depth = max(np.asarray(board.size_mm) / size) * max(size) * 1.75
    center = np.r_[np.array([x, y]) * size * depth / max(size), depth]
    pose, rot = _pose(board, [a, b, c], center)
    for _ in range(8):
        xy = project_board(board, size, pose)
        if (xy > 10).all() and (xy < np.asarray(size) - 11).all():
            break
        pose[5] += depth * 0.12
    return {
        "target": "Starting pose",
        "pose": pose.tolist(),
        "tilt_deg": float(np.degrees(np.arccos(rot[2, 2]))),
        "roll_deg": c,
    }


def _candidate_info(fit, obj, pose, basis, multiplicity):
    """Marginalize pose and any independent bow, assuming typical corner precision."""
    cfg = fit.settings
    profile = shape_profile(obj, fit.board, cfg.deformation)
    obj = bent_points(obj, fit.board, _expected_bow(fit))
    _, j, local = fit.project(obj, pose)
    j, local = model_jacobians(j, local, cfg, pose, profile)
    j = (j @ basis) * np.sqrt(multiplicity)
    local = local * np.sqrt(multiplicity)
    if terms := cfg.local_terms:
        prior = np.zeros((terms, local.shape[1]))
        prior[:, 6:] = np.sqrt(cfg.bow_weight) * np.eye(terms)
        local = np.vstack((local, prior))
        j = np.vstack((j, np.zeros((terms, j.shape[1]))))
    q = np.linalg.qr(local, mode="reduced")[0]
    j -= q @ (q.T @ j)
    return j.T @ j


def _planning_basis(fit):
    """Whiten the current normal matrix and rank directions by corner variance."""
    cfg = fit.settings
    grid = pixel_grid(fit.size, cfg.region)
    directions = unit_rays(fit, grid)
    _, j, local = fit.project(directions, np.zeros(6))
    # The measured ray depends on camera parameters only. Its derivative
    # with respect to shared print shape is zero, but correlations still matter.
    zero_profile = np.zeros((len(grid), max(1, cfg.shared_terms, cfg.local_terms)))
    j, _ = model_jacobians(j, local, cfg, np.zeros(6), zero_profile)
    rotation = local[:, :3]
    j -= rotation @ np.linalg.lstsq(rotation, j, rcond=None)[0]
    masks = corner_masks(grid, fit.size, cfg.region)
    j = j[masks.any(axis=0).repeat(2)] / np.sqrt(masks.sum())
    normal = fit_information(fit)
    scale = np.sqrt(np.maximum(np.diag(normal), 1e-20))
    identity = np.eye(len(scale))
    # Remove the effect of mixed physical units before numerical stabilization.
    scaled = normal / np.outer(scale, scale) + 1e-12 * identity
    factor = np.linalg.cholesky(scaled)
    basis = np.linalg.solve(factor.T, identity) / scale[:, None]
    _, strength, modes = np.linalg.svd(j @ basis, full_matrices=False)
    total = np.sum(strength**2)
    if not np.isfinite(total) or total < 1e-28:
        raise ValueError("Insufficient information for guidance. Capture different tilts first.")
    # Bound memory for spline grids. Keep every mode for the parametric lenses.
    count = min(len(modes), 24)
    variance = strength[:count] ** 2
    return basis @ modes[:count].T, np.diag(variance), float(variance.sum() / total)


def _edge_poses(fit, zone, scale, needed_pitch):
    """Seed the search with shallow tilts and a nearly frame-parallel edge."""
    right, lower = zone % 2, zone // 2
    area = np.array(fit.settings.region).reshape(2, 2)
    edge = np.array([area[right, 0], area[lower, 1]]) * fit.size
    x, y = (edge - fit.params[2:4]) / fit.params[:2]
    a = -17 if lower else 17
    b = 17 if right else -17
    # In normalized camera coordinates a horizontal projected edge needs
    # R_yx = y * R_zx. For a vertical edge and zero yaw, R_xy = x * R_zy.
    # Check each approximate roll against the actual curved outline below.
    roll = np.rad2deg(np.arcsin(np.clip(-y * np.tan(np.deg2rad(b)), -0.5, 0.5)))
    side = np.rad2deg(np.arcsin(np.clip(-x * np.tan(np.deg2rad(a)), -0.5, 0.5)))
    pitch_depth = min(fit.params[:2]) * fit.board.square_mm / needed_pitch
    for fraction in (0.75, 0.85, 0.93, 1.0):
        depth = fraction * min(2.5 * scale, pitch_depth)
        yield -a, b, roll, depth
        yield -a, b, roll / 2, depth
        yield a, b / 3, 0, depth
        yield a, 0, side if fit.size[1] > fit.size[0] else 0, depth
    # When two whole squares cannot fit in the short side of a corner box,
    # try a flatter print to reduce foreshortening. Prefer tilted views if
    # they can reach the same box with room for positioning error.
    if 0.1 * min(fit.size) < 2 * needed_pitch:
        for fraction in (0.995, 0.95, 0.9, 0.85, 0.8):
            depth = fraction * pitch_depth
            yield 0, 0, 0, depth
            yield 0, 0, 3 if right == lower else -3, depth
            yield 0, 6 if right else -6, 0, depth


def _placements(fit, attempts, progress, basis):
    """Sample a physically feasible family near each corner of the requested area."""
    board, size = fit.board, np.array(fit.size)
    cfg = fit.settings
    # Sample half-square intervals so the lens can curve the printed edges.
    mesh = board_mesh(board, 0.5)
    border = np.vstack([mesh[0], mesh[-1], mesh[1:-1, 0], mesh[1:-1, -1]])
    focal = fit.params[:2]
    scale = max(np.array(board.size_mm) * focal / size)
    needed_pitch = (
        10
        if board.kind == "checkerboard"
        else max(
            14, (board.marker_dictionary().markerSize + 2) * 2.8 * board.square_mm / board.marker_mm
        )
    )
    # A corner box spans only 10% of each dimension. When space is tight,
    # split the spare room between keeping the print in frame and placing
    # its first interior crossing inside the box. Keep the pitch floor.
    spare = 0.1 * min(size) - 1.15 * needed_pitch
    margin = max(6, round(min(min(size) * 0.025, spare / 2)))
    rng = np.random.default_rng(cfg.seed)
    points = board.points(np.arange(board.corner_count))
    # Very large targets need only a sample of points to rank poses.
    sample = points[np.linspace(0, len(points) - 1, min(len(points), 300), dtype=int)]
    area = np.array(cfg.region).reshape(2, 2)
    center = np.r_[np.array(board.size_mm) * 0.5, np.atleast_1d(_expected_bow(fit))[0]]
    candidates = []
    for zone in range(4):
        right, lower = zone % 2, zone // 2
        seeds = _edge_poses(fit, zone, scale, needed_pitch)
        for i in range(attempts):
            if progress and i % 24 == 0:
                progress(zone * attempts + i, 4 * attempts, f"Planning · {CORNERS[zone].lower()}")
            a, b = rng.uniform(-42, 42, 2)
            roll = rng.uniform(-15, 15) + (90 if i % 2 else 0)
            depth = scale * rng.uniform(0.94, 2.25)
            seed = next(seeds, None) if i < attempts // 2 else None
            if seed is not None:
                a, b, roll, depth = seed
            pose, rot = _pose(board, [a, b, roll], np.array([0.0, 0.0, depth]))
            tilt = np.rad2deg(np.arccos(rot[2, 2]))
            if seed is None and not 16 <= tilt <= 46:
                continue
            if np.min(border @ rot[2] + pose[5]) <= 0:
                continue
            # Interior regions can straddle the pattern. Aim the first inner
            # intersections at their boundary while keeping the print on the sensor.
            padding = board.square_mm * focal / depth
            inset = margin + (1 if tilt < 16 else 2)
            aim = np.where(
                [right, lower],
                np.minimum(area[1] * size - 1 + padding, size - 1 - inset),
                np.maximum(area[0] * size - padding, inset),
            )
            # Iteratively place the curved outer border near two frame edges.
            for _ in range(6):
                edge = project_board(board, size, pose, fit, mesh=border)
                if not np.isfinite(edge).all() or abs(edge).max() > 10 * max(size):
                    break
                current = np.where([right, lower], edge.max(0), edge.min(0))
                if np.max(abs(aim - current)) < 0.75:
                    break
                pose[3:5] += (aim - current) * depth / focal
            edge = project_board(board, size, pose, fit, mesh=border)
            if not ((edge >= margin).all() and (edge <= size - 1 - margin).all()):
                continue
            xy = project_board(board, size, pose, fit)
            if not ((xy >= margin).all() and (xy <= size - 1 - margin).all()):
                continue
            uv = xy[1:-1, 1:-1].reshape(-1, 2)
            pitch = min(float(np.min(np.linalg.norm(np.diff(xy, axis=k), axis=2))) for k in (0, 1))
            if pitch < needed_pitch:
                continue
            coords = relative(uv, size, cfg.region)
            distance = float(np.min(np.max(abs(coords - [right, lower]), axis=1)))
            hits = corner_masks(uv, size, cfg.region).sum(axis=1)
            if distance > 0.24:
                continue
            offset = np.where([right, lower], 1 - coords, coords)
            clearance = np.minimum(offset, 0.1 - offset) * (area[1] - area[0]) * size
            info = _candidate_info(fit, sample, pose, basis, len(points) / len(sample))
            if not np.isfinite(info).all():
                continue
            spec = {
                "target": CORNERS[zone],
                "zone": zone,
                "pose": pose.tolist(),
                "tilt_deg": float(tilt),
                "roll_deg": float(roll),
                "center_z_mm": float(rot[2] @ center + pose[5]),
                "min_pitch_px": pitch,
                "added": hits.tolist(),
                "nearest_fraction": distance,
                "clearance_px": max(0.0, float(clearance.min(axis=1).max())),
            }
            candidates.append((spec, info))
    return candidates


def _spread(info, metric):
    # NumPy 1.x treats a 2D right-hand side as a batch of vectors for 3D A.
    # Spell out the batch to keep the matrix solve identical on NumPy 1 and 2.
    solution = np.linalg.solve(info, np.broadcast_to(metric, info.shape))
    return np.sqrt(np.maximum(0, np.trace(solution, axis1=-1, axis2=-2)))


def plan_views(fit, progress=None, *, attempts=320):
    """Greedy, pose-marginalized predictions. No synthetic pixels enter the fit."""
    if type(attempts) is not int or attempts < 1:
        raise ValueError("Use a positive number of candidate poses.")
    cfg = fit.settings
    basis, metric, retained = _planning_basis(fit)
    info = np.eye(len(metric))
    baseline = float(_spread(info, metric))
    candidates = _placements(fit, attempts, progress, basis)
    if not candidates:
        raise ValueError(
            "No reliable full-board placement found. Try larger printed features or higher resolution."
        )
    counts = corner_masks(np.vstack([v.pixels for v in fit.views]), fit.size, cfg.region).sum(
        axis=1
    )
    result = {
        "candidates": len(candidates),
        "attempts": 4 * attempts,
        "region": list(cfg.region),
        "deformation": cfg.deformation,
        "expected_bow_mm": _expected_bow(fit),
        "planning_modes": len(metric),
        "variance_retained": min(1.0, retained),
        "before": counts.tolist(),
        "suggestions": [],
    }
    # When a region is hard to reach, prefer a near miss to claiming false coverage.
    for zone in range(4):
        group = [s for s, _ in candidates if s["zone"] == zone]
        if not group:
            continue
        tilted = [s for s in group if s["tilt_deg"] >= 16]
        if any(s["clearance_px"] >= 0.005 * min(fit.size) for s in tilted):
            group = tilted
            candidates = [(s, m) for s, m in candidates if s["zone"] != zone or s["tilt_deg"] >= 16]
        nearest = min(s["nearest_fraction"] for s in group)
        # Leave room for a small positioning or detection error, especially
        # when there is only one intersection in the entire corner box.
        room = min(0.01 * min(fit.size), max(s["clearance_px"] for s in group))
        cutoff = min(2, max(s["added"][zone] for s in group if s["clearance_px"] >= room))
        candidates = [
            (s, m)
            for s, m in candidates
            if s["zone"] != zone
            or (cutoff and s["added"][zone] >= cutoff and s["clearance_px"] >= room)
            or (not cutoff and s["nearest_fraction"] <= nearest + 0.02)
        ]
    seen = list(fit.views)
    while candidates:
        spread = _spread(info + np.stack([m for _, m in candidates]), metric)
        # Address empty boxes first. Then choose by expected reduction in ray variance.
        pool = [
            i
            for i, (s, _) in enumerate(candidates)
            if counts[s["zone"]] == 0 and s["added"][s["zone"]]
        ]
        # A pose judged as a duplicate by live capture cannot be the next goal.
        order = sorted(range(len(candidates)), key=lambda j: spread[j])
        priority = set(pool)
        for index in sorted(order, key=lambda j: j not in priority):
            spec, contribution = candidates[index]
            _, goal = guide_target(fit.board, fit.size, spec, fit)
            if all(pose_distance(goal, v, fit.board) >= MIN_CAPTURE_DISTANCE for v in seen):
                break
        else:
            break
        seen.append(goal)
        info += contribution
        spec.update(before=counts.tolist(), predicted_spread_ratio=float(spread[index] / baseline))
        counts += spec["added"]
        spec["after"] = counts.tolist()
        result["suggestions"].append(spec)
        candidates = [(s, m) for s, m in candidates if s["zone"] != spec["zone"]]
    if not result["suggestions"]:
        raise ValueError("These poses are already covered. Try a different distance or tilt.")
    return result
