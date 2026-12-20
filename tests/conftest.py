"""Independent projections and rendered images for numerical and end-to-end tests."""

from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, View, calibrate, detect_files
from focalbench.demo import POSES, generate


@pytest.fixture(scope="session")
def samples(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("demo"))


@pytest.fixture(scope="session")
def sample_fit(samples):
    board = Board()
    return calibrate(detect_files(samples, board), board)


@pytest.fixture
def simulate():
    def build(model="pinhole", *, focal=850.0, noise=0.0, outliers=False, tilt=True):
        board = Board()
        rng = np.random.default_rng(706)
        k = np.array([[focal, 0, 489.2], [0, focal * 1.02, 381.3], [0, 0, 1.0]])
        d = np.array(
            {
                "pinhole": [-0.17, 0.074, 0.001, -0.0007, -0.012],
                "fisheye": [-0.06, 0.02, -0.001, 0.00015],
                "rational": [-0.1, -0.01, 0.001, -0.002, 0.01, 0.05, 0.08, 0.02],
            }[model]
        )
        views = []
        for i, (rx, ry, rz, x, y, z) in enumerate(POSES):
            rvec = np.deg2rad([rx, ry, rz]) if tilt else np.zeros(3)
            tvec = [x, y, z] - cv.Rodrigues(rvec)[0] @ (np.array([*board.size_mm, 0.0]) / 2)
            ids = np.arange(board.corner_count, dtype=np.int32)
            # Use OpenCV's board coordinates and projection API independently of the solver.
            xyz = board.charuco().getChessboardCorners().astype(float).reshape(-1, 1, 3)
            module = cv.fisheye if model == "fisheye" else cv
            uv = module.projectPoints(xyz, rvec, tvec, k, d)[0].reshape(-1, 2)
            keep = ((uv > 5) & (uv < [995, 745])).all(axis=1)
            uv = uv[keep] + rng.normal(0, noise, (keep.sum(), 2))
            if outliers and i % 2:
                uv[0] += [20, -20]
            views.append(View(Path(f"{i:02d}.png"), (1000, 750), ids[keep], uv))
        return k, d, views

    return build
