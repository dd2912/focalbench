"""Independent ground truth for the stereographic base of the wide-angle spline."""

from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings, View, calibrate
from focalbench.geometry import fit_pose, normalized, project_rays, sensor_rays
from focalbench.spline import Spline


def test_stereographic_projection_and_inverse_match_half_angle_formula():
    params = np.array([350.0, 360.0, 489.0, 372.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    theta = np.array([0.0, 0.4, 0.7, 1.45, 1.55])
    phi = np.arange(len(theta))
    xy = np.column_stack((np.cos(phi), np.sin(phi)))
    rays = np.column_stack((xy * np.sin(theta[:, None]), np.cos(theta)))
    grid = Spline.create((1000, 750), 6)
    uv = xy * (2 * np.tan(theta[:, None] / 2)) * params[:2] + params[2:4]
    # A zero control field leaves only double-precision roundoff, including near the horizon.
    np.testing.assert_allclose(
        project_rays(rays, params, "stereographic", grid), uv, atol=1e-10, rtol=0
    )
    plane = normalized(uv, params, "stereographic", grid)
    np.testing.assert_allclose(plane, rays[:, :2] / rays[:, 2:], atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="hemisphere"):
        normalized([[1189.0, 372.0]], params, "stereographic", grid)


def test_recovers_known_wide_stereographic_camera():
    board = Board("checkerboard", 11, 8, 22.0)
    ids = np.arange(board.corner_count)
    centered = board.points(ids) - np.r_[np.array(board.size_mm) / 2, 0.0]
    rng = np.random.default_rng(12)
    intrinsics = np.array([380.0, 390.0, 502.0, 365.0])
    views = []
    for i in range(20):
        rot = cv.Rodrigues(rng.uniform(-0.45, 0.45, 3))[0]
        xyz = centered @ rot.T + rng.uniform([-190, -135, 155], [190, 135, 235])
        azimuth = np.arctan2(xyz[:, 1], xyz[:, 0])
        theta = np.arctan2(np.hypot(*xyz[:, :2].T), xyz[:, 2])
        radius = 2 * np.tan(theta / 2)
        uv = np.column_stack((np.cos(azimuth), np.sin(azimuth))) * radius[:, None]
        uv = uv * intrinsics[:2] + intrinsics[2:]
        keep = ((uv >= 0) & (uv < [1000, 750])).all(axis=1)
        views.append(View(Path(f"frame-{i}.png"), (1000, 750), ids[keep], uv[keep]))
    fit = calibrate(views, board, Settings("stereographic"))
    # The exact camera has no Brown or spline correction. Leave room for solver stopping error.
    assert fit.rms < 1e-5
    np.testing.assert_allclose(fit.params[:4], intrinsics, atol=1e-3, rtol=0)
    assert abs(fit.spline.controls).max() < 1e-4


def test_oriented_rays_and_pose_recovery_across_the_horizon():
    board = Board("checkerboard", 11, 7, 20)
    points = board.points(np.arange(board.corner_count))
    pose = np.array([0.0, 1.05, 0.0, 145.0, -70.0, 98.0])
    xyz = points @ cv.Rodrigues(pose[:3])[0].T + pose[3:]
    assert xyz[:, 2].min() < 0 < xyz[:, 2].max()
    params = np.array([180.0, 185.0, 559.5, 374.5, 0, 0, 0, 0, 0])
    grid = Spline.create((1120, 750), 4)
    radius = np.linalg.norm(xyz[:, :2], axis=1)
    angle = np.arctan2(radius, xyz[:, 2])
    xy = xyz[:, :2] * (2 * np.tan(angle / 2) / radius)[:, None]
    pixels = xy * params[:2] + params[2:4]
    assert np.all((pixels >= 0) & (pixels < grid.size))
    rays = sensor_rays(pixels, params, "stereographic", grid)
    # Bearings from the half-angle formula match to double precision. The
    # eigensolve and pixel refinement may lose several more decimal places.
    expected = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    np.testing.assert_allclose(rays, expected, atol=2e-14, rtol=0)
    recovered, errors = fit_pose(points, pixels, params, "stereographic", grid)
    np.testing.assert_allclose(recovered, pose, atol=1e-8, rtol=0)
    assert errors.max() < 1e-8
    with pytest.raises(ValueError, match="hemisphere"):
        normalized(pixels, params, "stereographic", grid)


@pytest.mark.parametrize("columns,rows", [(2, 2), (2, 3), (3, 4), (6, 5)])
def test_distant_planar_pose_does_not_stop_at_the_first_overshoot(columns, rows):
    x, y = np.meshgrid(np.linspace(-35, 35, columns), np.linspace(-35, 35, rows))
    obj = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    params = np.array([606.0, 614.0, 512.0, 288.0, 0, 0, 0, 0, 0])
    grid = Spline.create((1024, 576), 4)

    def project(rotation, translation):
        xyz = obj @ cv.Rodrigues(rotation)[0].T + translation
        radius = np.linalg.norm(xyz, axis=1) + xyz[:, 2]
        return params[:2] * (2 * xyz[:, :2] / radius[:, None]) + params[2:4]

    rng = np.random.default_rng(119)
    for _ in range(18):
        depth_mm = rng.uniform(800, 2800)
        r = rng.uniform(-0.65, 0.65, 3)
        t = np.r_[depth_mm * rng.uniform([-0.55, -0.33], [0.55, 0.33]), depth_mm]
        truth = project(r, t)
        observed = truth + rng.normal(0, 0.32, truth.shape)
        pose, offsets = fit_pose(obj, observed, params, "stereographic", grid, vectors=True)
        estimated = project(pose[:3], pose[3:])
        # The analytic formula and signed offsets should agree to roundoff.
        # Allow each recovered view an RMS of 2.1 times the per-axis noise
        # against the noiseless truth, including almost front-facing views.
        np.testing.assert_allclose(observed - offsets, estimated, atol=1e-9, rtol=0)
        assert np.sqrt(np.mean(np.sum((estimated - truth) ** 2, axis=1))) < 2.1 * 0.32


def test_noninvertible_circular_lens_regions_are_explicitly_missing():
    params = np.array([400.0, 400, 500, 375, -0.2, 0, 0, 0, 0])
    # The maximum of r(1 − 0.2r²) is roughly 0.86, i.e. 344 camera pixels.
    pixels = np.array([[500, 375], [800, 375], [900, 375]])
    rays = sensor_rays(pixels, params, "stereographic", partial=True)
    np.testing.assert_allclose(rays[0], [0, 0, 1], atol=1e-14)
    assert np.isfinite(rays[1]).all() and np.isnan(rays[2]).all()
    with pytest.raises(ValueError, match="reliable ray"):
        sensor_rays(pixels, params, "stereographic")
