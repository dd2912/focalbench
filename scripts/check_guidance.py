"""Count live guide placements that transfer to a rendered ChArUco photo."""

from itertools import product
from pathlib import Path

import cv2 as cv
import numpy as np

from focalbench import Board, Settings, View, calibrate, plan_views
from focalbench.capture import check_frame, inspect_frame
from focalbench.demo import POSES
from focalbench.guidance import guide_target
from focalbench.quality import corner_masks


def setup(size, focal, distortion, *, noise_px=0, seed=117, vary_center=False):
    """Create seven central training views. The camera frame uses positive Z forward."""
    board = Board()
    w, h = size
    f = max(size) * focal
    k = np.array([[f, 0, w * 0.5 - 1], [0, f, h * 0.48 - 1], [0, 0, 1]])
    rng = np.random.default_rng(seed)
    if vary_center:
        k[:2, 2] = rng.uniform(0.46, 0.54, 2) * size
        k[1, 1] *= rng.uniform(0.985, 1.015)
    d = np.asarray(distortion, float)
    ids = np.arange(board.corner_count)
    xyz = board.charuco().getChessboardCorners().astype(float)
    center = np.array([*board.size_mm, 0.0]) / 2
    views = []
    for i, (rx, ry, rz, x, y, z) in enumerate(POSES[:7]):
        r = np.deg2rad([rx, ry, rz])
        depth_mm = 1.5 * z * (480 / min(size)) * (f / 640)
        t = [x * 0.5, y * 0.5, depth_mm] - cv.Rodrigues(r)[0] @ center
        pixels = cv.projectPoints(xyz, r, t, k, d)[0].reshape(-1, 2)
        keep = ((pixels > 4) & (pixels < [w - 5, h - 5])).all(axis=1)
        uv = pixels[keep] + rng.normal(0, noise_px, (keep.sum(), 2))
        views.append(View(Path(f"{i}.png"), size, ids[keep], uv))
    cfg = Settings(mode="professional", fixed=("k3",), iterations=35)
    return calibrate(views, board, cfg), k, d


def render_poses(fit, k, d, specs, *, noise=0, seed=117):
    """Inverse-map the known camera's rays to the flat print at each suggested pose."""
    board = fit.board
    step = 120
    paper = np.pad(board.render(step), step // 2, constant_values=255)
    q = board.square_mm / step
    origin = (-step / 2 + 0.5) * q
    plane = np.array([[q, 0, origin], [0, q, origin], [0, 0, 1]])
    grid = np.indices(fit.size[::-1], dtype=np.float32)
    uv = np.moveaxis(grid[::-1], 0, -1).copy()
    rays = cv.undistortPointsIter(
        uv.reshape(-1, 1, 2),
        k,
        d,
        None,
        None,
        (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 24, 1e-6),
    ).reshape(uv.shape)
    for spec in specs:
        pose = np.asarray(spec["pose"])
        rotation = cv.Rodrigues(pose[:3])[0]
        transform = np.column_stack((rotation[:, :2], pose[3:])) @ plane
        xy = cv.perspectiveTransform(rays, np.linalg.inv(transform))
        gray = cv.remap(paper, xy, None, cv.INTER_LINEAR, borderValue=187)
        gray = cv.GaussianBlur(gray, (5, 5), 0.82)
        if noise:
            rng = np.random.default_rng(seed + spec["zone"])
            gray = np.clip(gray + rng.normal(0, noise, gray.shape), 0, 255).astype(np.uint8)
        yield spec, inspect_frame(gray, board, fit.settings)


def score(fit, k, d, *, noise=0, seed=117):
    """Record predicted hits, measured hits and frames eligible after holding still."""
    counts = np.zeros((4, 3), int)
    specs = plan_views(fit, attempts=64)["suggestions"]
    for spec, frame in render_poses(fit, k, d, specs, noise=noise, seed=seed):
        zone = spec["zone"]
        _, goal = guide_target(fit.board, fit.size, spec, fit)
        ok, reason = check_frame(
            frame, fit.board, fit.views, frame.view, goal, corner=(fit.settings.region, zone)
        )
        hit = corner_masks(frame.view.original, fit.size, fit.settings.region)[zone].any()
        counts[zone] = (spec["added"][zone] > 0, hit, ok and not reason)
    return counts.sum(axis=0)


def sweep(cases, *, noise_px=0, noise=0, vary_center=False):
    total = np.zeros(3, int)
    requested = 0
    for i, (size, f, d) in enumerate(cases):
        requested += 4
        seed = 117 + 4 * i
        try:
            camera = setup(size, f, d, noise_px=noise_px, seed=seed, vary_center=vary_center)
            counts = score(*camera, noise=noise, seed=seed)
        except (ValueError, cv.error, np.linalg.LinAlgError) as error:
            print(size, f, d, "failed", error)
            continue
        print(size, f, d, *counts)
        total += counts
    print(
        f"Requested {requested}     predicted {total[0]}     detected {total[1]}     eligible {total[2]}"
    )


def random_cameras():
    """Additional sizes and intrinsics reserved until after fixing the sampling rules."""
    rng = np.random.default_rng(20261218)
    sizes = [
        (752, 480),
        (512, 512),
        (640, 512),
        (640, 360),
        (960, 600),
        (1366, 768),
        (768, 1024),
        (1080, 810),
    ]
    for size in sizes:
        for _ in range(6):
            f = rng.uniform(0.6, 1.45)
            k1 = rng.uniform(-0.16, 0.08)
            k2 = rng.uniform(0.2, 0.5) * abs(k1)
            p1, p2 = rng.uniform(-0.0013, 0.0013, 2)
            yield size, f, (k1, k2, float(p1), float(p2), 0)


if __name__ == "__main__":
    cv.setNumThreads(1)
    print("Development simulation")
    sweep(
        product(
            [(640, 480), (480, 640), (852, 480), (800, 600), (1280, 720)],
            (0.65, 1.0, 1.5),
            [(0, 0, 0, 0, 0), (-0.15, 0.045, 0, 0, 0)],
        )
    )
    print("Additional noisy simulation")
    sweep(
        product(
            [(720, 504), (576, 768), (960, 540), (1024, 768), (1280, 800), (640, 400)],
            (0.60, 0.85, 1.25),
            [(-0.20, 0.08, 0.001, -0.001, 0), (0.055, -0.019, -0.001, 0.001, 0)],
        ),
        noise_px=0.08,
        noise=1.5,
    )
    print("New cameras with randomized intrinsics")
    sweep(random_cameras(), noise_px=0.1, noise=2, vary_center=True)
