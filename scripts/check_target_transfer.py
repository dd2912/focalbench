"""Freeze the lens from one Caliscope clip and measure a separate physical print."""

import argparse
import json
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

from focalbench import Settings, solve
from focalbench.geometry import fit_pose, project_rays

OUTER = np.array([[0.0, 0], [6.0, 0], [6.0, 6], [0.0, 6]])
# The three checker crossings in DICT_4X4_50 marker 0, including its black border.
INNER = np.array([[2.0, 2], [3.0, 2], [3.0, 3]])


def crossings(gray, corners):
    """Use the four decoded corners to find patches, then fit native image intensities."""
    if np.min(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)) < 18:
        return []
    lo = np.maximum(0, np.floor(corners.min(axis=0)).astype(int))
    hi = np.minimum(gray.shape[::-1], np.ceil(corners.max(axis=0)).astype(int) + 1)
    y, x = np.mgrid[lo[1] : hi[1], lo[0] : hi[0]]
    uv = np.column_stack([x.ravel(), y.ravel()]).astype(float)
    transform = cv.getPerspectiveTransform(OUTER.astype(np.float32), corners.astype(np.float32))
    inverse = np.linalg.inv(transform)
    modules = cv.perspectiveTransform(uv[:, None], inverse)[:, 0]
    expected = cv.perspectiveTransform(INNER[:, None], transform)[:, 0]
    samples = gray[y, x].ravel().astype(float)
    found = []
    for i, point in enumerate(INNER):
        offsets = modules - point
        nearby = np.max(np.abs(offsets), axis=1) <= 0.75
        if nearby.sum() < 12:
            continue
        a, b = offsets[nearby].T
        crop = samples[nearby]
        # Opposite quadrants must agree with the actual decoded bit pattern.
        levels = []
        for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            mask = (a * s >= 0.15) & (b * t >= 0.15)
            if mask.any():
                levels.append(np.mean(crop[mask]))
        if len(levels) != 4:
            continue
        bright, dark = (levels[1::2], levels[::2]) if i == 1 else (levels[::2], levels[1::2])
        if min(bright) - max(dark) < 12:
            continue
        # Fit intensity in sensor coordinates. Retain only genuine saddles.
        u, v = (uv[nearby] - expected[i]).T
        design = np.column_stack((u * u, u * v, v * v, u, v, np.ones(len(u))))
        coefficients, _, rank, _ = np.linalg.lstsq(design, crop, rcond=None)
        p, q, r, l, m, _ = coefficients
        hessian = np.array([[2 * p, q], [q, 2 * r]])
        if rank != 6 or np.linalg.det(hessian) >= 0 or np.linalg.cond(hessian) > 10:
            continue
        measured = expected[i] - np.linalg.solve(hessian, [l, m])
        position = cv.perspectiveTransform(measured[None, None], inverse)[0, 0]
        if np.max(abs(position - point)) <= 0.45:
            found.append((i, measured, expected[i]))
    return found


def marker_frames(archive, camera, size):
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    options = cv.aruco.DetectorParameters()
    options.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
    detector = cv.aruco.ArucoDetector(dictionary, options)
    expected = (1463, 1443, 1468, 1467, 1443)[camera]
    decoded = 0
    frames = []
    with tempfile.TemporaryDirectory() as folder:
        filename = Path(folder) / f"cam_{camera}.mp4"
        with zipfile.ZipFile(archive) as z:
            filename.write_bytes(z.read(f"lab_test_sample/calibration/extrinsic/{filename.name}"))
        reader = cv.VideoCapture(str(filename))
        try:
            if int(reader.get(cv.CAP_PROP_FRAME_COUNT)) != expected:
                raise ValueError("Expected the Caliscope v0.8.0 extrinsic video.")
            for index in range(expected):
                if not reader.grab():
                    raise ValueError(f"Cannot read frame {index}.")
                if index % 15:
                    continue
                ok, image = reader.retrieve()
                if not ok or image.shape[:2][::-1] != size:
                    raise ValueError("Both videos must decode at the same image dimensions.")
                gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
                polygons, ids, _ = detector.detectMarkers(gray)
                if ids is None or (ids == 0).sum() != 1:
                    continue
                decoded += 1
                corners = (
                    polygons[int(np.flatnonzero(ids.ravel() == 0)[0])].reshape(4, 2).astype(float)
                )
                found = crossings(gray, corners)
                if len(found) == 3:
                    frames.append(
                        (
                            index,
                            corners,
                            np.array([m for _, m, _ in found]),
                            np.array([p for _, _, p in found]),
                        )
                    )
        finally:
            reader.release()
    if not frames:
        raise ValueError("No complete independent marker measurements.")
    return len(range(0, expected, 15)), decoded, frames


def transfer(lens, frames):
    """Fit only the square's four outer corners. Use module units in the new print frame."""
    outer = np.column_stack((OUTER, np.zeros(len(OUTER))))
    inner = np.column_stack((INNER, np.zeros(len(INNER))))
    measurements = []
    digest = sha256()
    for index, corners, measured, planar in frames:
        digest.update(np.r_[index, corners.ravel(), measured.ravel()].astype("<f8").tobytes())
        pose, _ = fit_pose(outer, corners, *lens)
        camera = inner @ cv.Rodrigues(pose[:3])[0].T + pose[3:]
        predicted = project_rays(camera, *lens)
        measurements.append(
            {
                "frame": index,
                "error_px": np.linalg.norm(measured - predicted, axis=1).tolist(),
                "homography_error_px": np.linalg.norm(measured - planar, axis=1).tolist(),
            }
        )
    result = {"test_sha256": digest.hexdigest(), "frames": measurements}
    for name in ("", "homography_"):
        errors = np.array([m[name + "error_px"] for m in measurements])
        result[name + "rms_px"] = float(np.sqrt(np.mean(errors**2)))
        result[name + "p95_px"] = float(np.percentile(errors, 95))
    return result


def main():
    if __package__:
        from .check_selection import lab_observations, observation_digest
    else:
        from check_selection import lab_observations, observation_digest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--camera", type=int, choices=range(5), required=True)
    parser.add_argument("--method", choices=("automatic", "precision"), required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path.")
    cv.setNumThreads(1)
    board, views = lab_observations(args.archive, f"lab-{args.camera}")
    digest = observation_digest(board, views)
    fit = solve(views, board, Settings(mode=args.method))
    sampled, decoded, frames = marker_frames(args.archive, args.camera, fit.size)
    score = transfer((fit.params, fit.settings.model, fit.spline), frames)
    score.update(
        method=args.method,
        camera=args.camera,
        training_sha256=digest,
        training_views=len(views),
        model=fit.settings.model,
        deformation=fit.settings.deformation,
        sampled=sampled,
        decoded=decoded,
        checked=len(frames),
        crossings=len(frames) * 3,
        opencv=cv.__version__,
    )
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(score, out, indent=2, allow_nan=False)
    print(
        f"{args.camera} · {args.method} · {len(frames)}/{sampled} frames · {score['rms_px']:.4f} px RMS · {score['p95_px']:.4f} px P95"
    )


if __name__ == "__main__":
    main()
