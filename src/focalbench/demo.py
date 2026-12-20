"""Render a reproducible set of raw images for the normal detection pipeline."""

from pathlib import Path

import cv2 as cv
import numpy as np

from .board import Board

SIZE = (1080, 800)
K = np.array([[905.0, 0.0, 532.0], [0.0, 890.0, 405.0], [0.0, 0.0, 1.0]])
D = np.array([-0.225, 0.092, 0.0015, -0.001, -0.024])
# Rotation about camera X, Y, Z in degrees and board center in millimetres.
POSES = (
    (-24, 19, -11, -5, 0, 305),
    (18, -25, 8, -94, -55, 365),
    (-26, -12, 20, 86, 48, 335),
    (8, 23, -3, -75, 57, 340),
    (-15, 23, -17, 80, -60, 340),
    (33, 6, 18, 5, 40, 330),
    (5, -32, -22, 46, -20, 285),
    (-28, 4, 7, -8, -54, 314),
    (20, 19, 24, 70, 66, 365),
    (-12, -23, -7, -84, -45, 308),
    (17, -18, 9, -54, 48, 290),
    (-8, 10, 4, 12, 0, 241),
)

# Fresh positions for a check of the synthetic camera. Include partial
# targets in each corner and never append these images to the training set.
CHECK_POSES = (
    (12, -17, 9, -334, -257, 716),
    (9, 21, -6, 373, -282, 750),
    (-18, -12, -8, -339, 253, 718),
    (-17, 14, 5, 343, 259, 715),
    (24, 9, -13, -48, 20, 350),
    (-16, 25, 18, 55, 3, 356),
    (19, -18, 7, 12, 56, 285),
    (-11, -19, 5, 32, -60, 280),
)


def generate(folder, progress=None, *, validation=False):
    """Write synthetic photos to a new or empty directory. Never replace user captures."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise ValueError("Choose an empty folder for demo images.")
    poses = CHECK_POSES if validation else POSES
    prefix = "check" if validation else "frame"
    rng = np.random.default_rng(2703 if validation else 742)
    board = Board()
    step = 160
    mm_per_pixel = board.square_mm / step
    margin = step // 2
    paper = cv.copyMakeBorder(
        board.render(step), margin, margin, margin, margin, cv.BORDER_CONSTANT, value=255
    )
    cv.putText(
        paper,
        "FOCALBENCH    /    09 x 06     +     25 mm",
        (margin, paper.shape[0] - 29),
        cv.FONT_HERSHEY_SIMPLEX,
        0.72,
        70,
        2,
        cv.LINE_AA,
    )
    paper = (14 + 0.885 * paper).astype(np.uint8)
    paper = cv.GaussianBlur(paper, (7, 7), 1.35)
    width, height = SIZE
    y, x = np.indices((height, width), dtype=np.float32)
    uv = np.dstack([x, y])
    rays = cv.undistortPoints(uv.reshape(-1, 1, 2), K, D).reshape(uv.shape)
    lighting = 1.04 - 0.16 * x / width - 0.08 * y / height
    lighting -= 0.13 * ((x / width - 0.5) ** 2 + (y / height - 0.5) ** 2)
    background = np.empty((height, width, 3), np.float32)
    background[:] = (104, 90, 73)
    grain = cv.resize(
        rng.normal(0, 6, (28, 42)).astype(np.float32), SIZE, interpolation=cv.INTER_CUBIC
    )
    background += (grain + rng.normal(0, 2, (height, width)))[:, :, None]
    center = np.array([*board.size_mm, 0.0]) / 2
    origin = (margin - 0.5) * mm_per_pixel
    plane = np.array([[mm_per_pixel, 0, -origin], [0, mm_per_pixel, -origin], [0, 0, 1.0]])
    paths = []
    for number, (rx, ry, rz, tx, ty, tz) in enumerate(poses, 1):
        if progress:
            progress(number - 1, len(poses), f"Rendering sample {number:02d}")
        rot = cv.Rodrigues(np.deg2rad([rx, ry, rz]))[0]
        homography = np.column_stack((rot[:, :2], [tx, ty, tz] - rot @ center)) @ plane
        # Inverse map through the distorted camera onto the actual plane of the paper.
        coords = cv.perspectiveTransform(rays, np.linalg.inv(homography))
        gray = cv.remap(paper, coords, None, cv.INTER_LINEAR)
        mask = (gray > 0).astype(np.float32)
        shadow = cv.GaussianBlur(np.roll(mask, (7, 5), (0, 1)), (29, 29), 6.0)
        image = background * (1.0 - shadow[:, :, None] * 0.35)
        image[gray > 0] = gray[gray > 0, None] * np.array([0.97, 0.99, 1.0])
        image = cv.GaussianBlur(image, (5, 5), 0.72 + 0.12 * (number % 3))
        image *= lighting[:, :, None]
        image += rng.normal(0, 1.55, (height, width, 1))
        path = folder / f"{prefix}_{number:02d}.jpg"
        if not cv.imwrite(
            str(path), image.clip(0, 255).astype(np.uint8), [cv.IMWRITE_JPEG_QUALITY, 96]
        ):
            raise OSError(f"Could not write {path}.")
        paths.append(path)
    return paths
