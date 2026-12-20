"""Forward-hemisphere limits and pixel round trips for the angle polynomial."""

import cv2 as cv
import numpy as np
import pytest

from focalbench.calibration import matrix
from focalbench.geometry import normalized, sensor_rays
from focalbench.spline import Spline


def test_distorted_radius_can_exceed_half_pi():
    params = np.array([2083.0, 2088.0, 2954.0, 1667.0, 0.035, 0.013, -0.003, 0.00058])
    theta = np.array([0, 1e-9, 0.4, 1.41, 1.50, np.pi / 2 - 1e-6])
    azimuth = np.arange(len(theta)) * 1.75
    rays = np.column_stack(
        (np.cos(azimuth) * np.sin(theta), np.sin(azimuth) * np.sin(theta), np.cos(theta))
    )

    def project(xyz):
        return cv.fisheye.projectPoints(
            xyz[:, None, :], np.zeros(3), np.zeros(3), matrix(params), params[4:]
        )[0].reshape(-1, 2)

    uv = project(rays)
    assert np.max(np.linalg.norm((uv - params[2:4]) / params[:2], axis=1)) > np.pi / 2
    recovered = np.column_stack((normalized(uv, params, "fisheye"), np.ones(len(uv))))
    # Require 0.0001 px over the full field and verify the actual direction too.
    assert np.max(np.linalg.norm(project(recovered) - uv, axis=1)) < 1e-4
    recovered /= np.linalg.norm(recovered, axis=1, keepdims=True)
    np.testing.assert_allclose(recovered, rays, rtol=0, atol=1e-12)


def test_fisheye_rejects_ambiguous_radii_but_accepts_unique_inner_rays():
    # theta - 0.2 theta^3 peaks at 0.861, then falls to 0.796 at the horizon.
    params = np.array([500.0, 500.0, 0, 0, -0.2, 0, 0, 0])
    inner = normalized([[350, 0]], params, "fisheye")
    theta = np.arctan(inner[0, 0])
    assert theta - 0.2 * theta**3 == pytest.approx(0.7, abs=1e-12)
    with pytest.raises(ValueError, match="Ambiguous"):
        normalized([[350, 0], [0, 410]], params, "fisheye")
    with pytest.raises(ValueError, match="outside"):
        normalized([[450, 0]], params, "fisheye")
    masked = sensor_rays([[350, 0], [0, 410], [450, 0]], params, "fisheye", partial=True)
    # Masking a different pixel must not perturb the unique ray.
    np.testing.assert_array_equal(masked[:1], sensor_rays([[350, 0]], params, "fisheye"))
    assert np.isnan(masked[1:]).all()


def test_spline_checks_for_a_fold_even_at_a_zero_displacement():
    grid = Spline.create((100, 100), 4)
    # The control field reflects x about the image center. A Newton iteration
    # starting at the center sees zero displacement there but negative slope.
    grid.controls[:, :, 0] = -50.0 * (np.arange(7) - 3)
    uv = np.array([[49.5, 49.5], [500, 49.5]])
    with pytest.raises(ValueError, match="folds"):
        grid.inverse(uv[:1])
    base = grid.inverse(uv, partial=True)
    assert np.isnan(base[0]).all()
    # Beyond the grid the displacement is constant. The prescribed 1e-8 px
    # inverse tolerance is tighter than the lens round-trip threshold.
    np.testing.assert_allclose(grid.warp(base[1:]), uv[1:], atol=1e-8, rtol=0)


def test_fisheye_detects_an_interior_fold_even_if_the_horizon_is_higher():
    # Derivative (1 - theta²)(1 - 2 theta²) is negative only between the roots.
    params = np.array([1.0, 1.0, 0, 0, -1, 0.4, 0, 0])
    with pytest.raises(ValueError, match="Ambiguous"):
        normalized([[0.41, 0]], params, "fisheye")
    with pytest.raises(ValueError, match="outside"):
        normalized([[0.6, 0]], params, "fisheye")


@pytest.mark.parametrize("radius", [np.pi / 2, 1.7, np.nan])
def test_equidistant_horizon_is_excluded(radius):
    params = np.array([1.0, 1.0, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="outside"):
        normalized([[radius, 0]], params, "fisheye")
