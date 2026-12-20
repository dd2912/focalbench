"""Cross-check camera estimates against real METRIC encoder poses on grouped splits."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

from focalbench import Board, Settings, View, solve
from focalbench.calibration import bent_points
from focalbench.geometry import fit_pose
from focalbench.poses import pose_groups


def register(camera_mm, tool_to_base):
    """Fit camera-to-base R,t and the fixed board center at the stated print scale."""
    return registration(camera_mm, tool_to_base, estimate_scale=False)[0]


def registration(camera_mm, tool_to_base, *, estimate_scale):
    """Fit s R c + t = G a + g. Subtract means to eliminate t.

    Each image supplies board center c in camera coordinates, the robot
    supplies tool-to-base [G|g]. The primary score keeps s=1. An optional
    training-only check lets s vary to diagnose sensitivity to scale.
    """
    rotations, translations = tool_to_base[:, :3, :3], tool_to_base[:, :3, 3]
    q = camera_mm - camera_mm.mean(axis=0)
    x = translations - translations.mean(axis=0)
    h = rotations - rotations.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ q)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    offset_mm = np.zeros(3)
    scale = 1.0
    best = np.inf
    solution = None
    for _ in range(40):
        projected = q @ rotation.T
        p = scale * projected
        residual = x + h @ offset_mm - p
        cost = np.sum(residual**2)
        if not np.isfinite(cost) or cost >= best:
            break
        translation_mm = (
            translations.mean(axis=0)
            + rotations.mean(axis=0) @ offset_mm
            - scale * (rotation @ camera_mm.mean(axis=0))
        )
        solution = (rotation, translation_mm, offset_mm), float(scale)
        best = cost
        # Infinitesimal left rotation around each base-frame axis, then the tool offset.
        axes = np.cross(np.eye(3), p[:, None, :]).transpose(0, 2, 1)
        jac = np.concatenate((axes, -h), axis=2).reshape(-1, 6)
        if estimate_scale:
            jac = np.column_stack((jac, projected.ravel()))
        step, _, rank, _ = np.linalg.lstsq(jac, residual.ravel(), rcond=None)
        if rank < jac.shape[1]:
            raise ValueError("Insufficient variation in tool pose to identify the mounting offset.")
        rotation = cv.Rodrigues(step[:3])[0] @ rotation
        offset_mm = offset_mm + step[3:6]
        if estimate_scale:
            scale += step[6]
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("No positive scale supported by these poses.")
        if np.linalg.norm(step) < 1e-8:
            break
    if solution is None:
        raise ValueError("Registration failed.")
    return solution


def discrepancies(camera_mm, tool_to_base, transform):
    """Euclidean disagreement in the robot base frame, in millimetres."""
    rotation, translation, offset = transform
    observed = camera_mm @ rotation.T + translation
    expected = tool_to_base[:, :3, :3] @ offset + tool_to_base[:, :3, 3]
    return np.linalg.norm(observed - expected, axis=1)


def read_measurements(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    board = Board(**data["board"])
    frames = data["frames"]
    if not frames:
        raise ValueError("No usable detections for the requested board.")
    views = [
        View(
            Path(k + ".png"), tuple(data["image_size_px"]), np.array(v["ids"]), np.array(v["xy_px"])
        )
        for k, v in frames.items()
    ]
    poses = np.array([v["tool_to_base_mm"] for v in frames.values()], dtype=float)
    if poses.shape != (len(views), 4, 4):
        raise ValueError("Expected one rigid tool-to-base transform per image.")
    rotation = poses[:, :3, :3]
    if (
        not np.isfinite(poses).all()
        or not np.allclose(poses[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-8)
        or not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), rtol=0, atol=1e-6)
        or not np.allclose(np.linalg.det(rotation), 1.0, rtol=0, atol=1e-6)
    ):
        raise ValueError("Expected one rigid tool-to-base transform per image.")
    return board, views, poses, np.array(data["recorded_intrinsics"])


def score(path, method, splits=None, *, scale_check=False):
    board, views, robot, recorded = read_measurements(path)
    reference, same, poses, _ = read_measurements(splits or path)
    if (
        board != reference
        or [v.path for v in views] != [v.path for v in same]
        or not np.array_equal(poses, robot)
    ):
        raise ValueError(
            "Grouping and measurements must cover the same board, images and robot poses."
        )
    # Keep the same outer split when comparing two versions of the detector.
    groups = pose_groups(same, board)
    order = {key: i for i, key in enumerate(dict.fromkeys(groups))}
    if len(order) < 4:
        raise ValueError("Need at least four distinct pose groups.")
    split = np.array([order[key] % 4 for key in groups])
    results, checks, misses = [], [], []
    sensitivity = []
    for fold in range(4):
        train = split != fold
        if method == "recorded":
            lens, bow = (recorded, "pinhole", None), 0.0
            choice = "Recorded intrinsics"
        else:
            fit = solve([v for v, keep in zip(views, train) if keep], board, Settings(mode=method))
            lens = fit.params, fit.settings.model, fit.spline
            bow = fit.bows_mm[0] if fit.settings.deformation in ("shared", "quadratic") else 0.0
            choice = fit.diagnostics["selection"]["selected"] or "Provisional fallback"
        # Center is invariant to a 180-degree change in checkerboard numbering.
        center = bent_points(np.array([[*np.divide(board.size_mm, 2), 0]]), board, bow)[0]
        camera = []
        for v, held in zip(views, ~train):
            obj = bent_points(board.points(v.ids), board, bow)
            pose, error = fit_pose(obj, v.original, *lens)
            camera.append(cv.Rodrigues(pose[:3])[0] @ center + pose[3:])
            if held:
                misses.extend(error)
        camera = np.array(camera)
        transform = register(camera[train], robot[train])
        errors = discrepancies(camera[~train], robot[~train], transform)
        checks.extend(errors)
        if scale_check:
            alternative, scale = registration(camera[train], robot[train], estimate_scale=True)
            alternative_errors = discrepancies(scale * camera[~train], robot[~train], alternative)
            sensitivity.append(
                {
                    "scale": scale,
                    "effective_pitch_mm": scale * board.square_mm,
                    "error_mm": alternative_errors.tolist(),
                    "camera_to_base_R": alternative[0].tolist(),
                    "camera_to_base_t_mm": alternative[1].tolist(),
                    "board_center_in_tool_mm": alternative[2].tolist(),
                }
            )
        results.append(
            {
                "lens": choice,
                "held_out": [v.path.name for v, keep in zip(views, ~train) if keep],
                "depth_mm": camera[~train, 2].tolist(),
                "error_mm": errors.tolist(),
                "camera_to_base_R": transform[0].tolist(),
                "camera_to_base_t_mm": transform[1].tolist(),
                "board_center_in_tool_mm": transform[2].tolist(),
            }
        )
    report = {
        "method": method,
        "board": board.kind,
        "held_out_views": len(checks),
        "groups": len(order),
        "measurements_sha256": sha256(path.read_bytes()).hexdigest(),
        "splits_from_sha256": sha256((splits or path).read_bytes()).hexdigest(),
        "rms_px": float(np.sqrt(np.mean(np.square(misses)))),
        "center_rms_mm": float(np.sqrt(np.mean(np.square(checks)))),
        "center_median_mm": float(np.median(checks)),
        "center_p95_mm": float(np.percentile(checks, 95)),
        "folds": results,
    }
    if sensitivity:
        errors = np.concatenate([f["error_mm"] for f in sensitivity])
        report["scale_check"] = {
            "folds": sensitivity,
            "nominal_pitch_mm": board.square_mm,
            "mean_scale": float(np.mean([f["scale"] for f in sensitivity])),
            "center_rms_mm": float(np.sqrt(np.mean(errors**2))),
            "center_p95_mm": float(np.percentile(errors, 95)),
        }
    return report


def compare_pose(folds, reference):
    """RMS camera origin and rotation disagreements across training registrations."""
    centers = np.array([f["camera_to_base_t_mm"] for f in folds])
    rotations = np.array([f["camera_to_base_R"] for f in folds])
    # The dataset's reference matrices contain slight stretch (up to
    # 1.000123 singular value). Its trace can hide sub-degree rotations.
    # Project onto SO(3) without changing the reference translation.
    if (
        reference.shape != (4, 4)
        or not np.isfinite(reference).all()
        or not np.allclose(reference[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
    ):
        raise ValueError("Expected a camera-to-base reference transform.")
    u, singular, vt = np.linalg.svd(reference[:3, :3])
    nearest = u @ vt
    if np.linalg.det(nearest) < 0 or np.max(abs(singular - 1)) > 1e-3:
        raise ValueError("The camera reference is too far from a rotation.")
    trace = np.trace(rotations @ nearest.T, axis1=1, axis2=2)
    angles = np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    return {
        "reference_rotation_max_stretch": float(np.max(abs(singular - 1))),
        "camera_position_rms_mm": float(
            np.sqrt(np.mean(np.sum((centers - reference[:3, 3]) ** 2, axis=1)))
        ),
        "camera_angle_rms_deg": float(np.sqrt(np.mean(angles**2))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--method", choices=("automatic", "precision", "recorded"), required=True)
    parser.add_argument(
        "--groups-from", type=Path, help="Fixed grouping for a detector comparison."
    )
    parser.add_argument(
        "--reference-dir", type=Path, help="METRIC archive directory with separate GT ranges."
    )
    parser.add_argument(
        "--scale-check",
        action="store_true",
        help="Also estimate a depth multiplier from the training movements only.",
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new score file.")
    cv.setNumThreads(1)
    result = score(args.measurements, args.method, args.groups_from, scale_check=args.scale_check)
    result["camera"] = json.loads(args.measurements.read_text(encoding="utf-8"))["camera"]
    if args.reference_dir:
        from prepare_metric import reference_pose

        gt = reference_pose(args.reference_dir, result["board"], result["camera"])
        absolute = compare_pose(result["folds"], gt)
        result["apriltag"] = absolute
        if args.scale_check:
            other = result["scale_check"]
            other["apriltag"] = compare_pose(other["folds"], gt)
        print(
            f"AprilTag reference · camera position {absolute['camera_position_rms_mm']:.2f} mm RMS · rotation {absolute['camera_angle_rms_deg']:.3f}° RMS"
        )
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, allow_nan=False, indent=2)
    print(
        f"{args.method} · {result['rms_px']:.4f} px RMS · center disagreement {result['center_rms_mm']:.3f} mm RMS · {result['center_p95_mm']:.3f} mm P95"
    )
    if args.scale_check:
        other = result["scale_check"]
        print(
            f"Scale sensitivity only · mean multiplier {other['mean_scale']:.4f} · "
            f"center disagreement {other['center_rms_mm']:.3f} mm RMS"
        )


if __name__ == "__main__":
    main()
