from dataclasses import replace

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings, calibrate
from focalbench.calibration import project
from focalbench.demo import SIZE, D, K


@pytest.mark.parametrize("model", ["pinhole", "rational", "fisheye"])
def test_recovers_noiseless_camera_with_partial_views(simulate, model):
    k, d, views = simulate(model)
    fit = calibrate(views, Board(), Settings(model))
    # Smaller than a detector's subpixel uncertainty, but tolerant of floating-point solvers.
    assert fit.rms < 1e-4
    np.testing.assert_allclose(fit.K, k, atol=0.005)
    if model != "rational":  # Rational numerator/denominator pairs can be nearly equivalent.
        np.testing.assert_allclose(fit.D, d, atol=1e-4)
    assert np.all(np.diff(fit.costs) < 0)
    assert fit.per_view.shape == (len(views),)
    assert sum(len(v.ids) for v in views) == fit.coverage().sum()
    mx, my = fit.maps()
    assert mx.shape == my.shape == (750, 1000)
    assert np.isfinite(mx).all() and np.isfinite(my).all()


@pytest.mark.parametrize("model", ["pinhole", "rational", "fisheye"])
def test_analytic_jacobians_match_central_differences(simulate, model):
    k, d, _ = simulate(model)
    params = np.r_[k[0, 0], k[1, 1], k[:2, 2], d]
    pose = np.array([0.3, -0.4, 0.05, -100.0, -70.0, 340.0])
    xyz = Board().points([0, 4, 8, 13, 29, 39])
    _, ji, je = project(xyz, pose, params, model)
    state = np.r_[pose, params]
    for i, expected in enumerate(np.column_stack((je, ji)).T):
        step = np.zeros_like(state)
        step[i] = 1e-6
        plus, minus = state + step, state - step
        numeric = (
            project(xyz, plus[:6], plus[6:], model)[0]
            - project(xyz, minus[:6], minus[6:], model)[0]
        ) / (2 * step[i])
        np.testing.assert_allclose(numeric.ravel(), expected, rtol=1e-5, atol=2e-6)


def test_robust_fit_limits_outlier_bias_without_hiding_bad_points(simulate):
    k, _, views = simulate(noise=0.01, focal=650.0, outliers=True)
    robust = calibrate(views, Board())
    least_squares = calibrate(views, Board(), Settings(huber_px=0))
    assert np.linalg.norm(robust.K - k) < 0.15 * np.linalg.norm(least_squares.K - k)
    assert robust.errors.max() > 20
    assert robust.rms > 1
    assert np.median(robust.errors) < 0.15


def test_covariance_agrees_with_opencv_in_least_squares_mode(simulate):
    _, _, views = simulate(noise=0.1)
    board = Board()
    fit = calibrate(views, board, Settings(huber_px=0))
    rms, k, d, _, _, std, _, per_view = cv.calibrateCameraExtended(
        [board.points(v.ids).astype(np.float32) for v in views],
        [v.pixels.astype(np.float32) for v in views],
        views[0].size,
        None,
        None,
    )
    assert fit.rms == pytest.approx(rms, abs=1e-5)
    np.testing.assert_allclose(fit.K, k, atol=0.002)
    np.testing.assert_allclose(fit.D, d.ravel(), atol=0.0001)
    np.testing.assert_allclose(fit.per_view, per_view.ravel(), atol=0.00002)
    np.testing.assert_allclose(fit.covariance.diagonal() ** 0.5, std.ravel()[:9], rtol=0.001)
    np.testing.assert_allclose(fit.correlation.diagonal(), 1)
    assert np.all(np.linalg.eigvalsh(fit.covariance) > 0)
    loc, cov = fit.projection_grid()
    assert loc.shape == (96, 2)
    assert cov.shape == (96, 2, 2)
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_fixed_intrinsics_and_covariance_dimensions(simulate):
    _, _, views = simulate()
    fit = calibrate(views, Board(), Settings(fixed=("cx", "p1", "p2", "k3")))
    assert fit.K[0, 2] == 499.5
    assert np.all(fit.D[2:] == 0)
    assert fit.covariance.shape == (5, 5)
    assert fit.projection_grid()[1].shape[-2:] == (2, 2)


def test_weak_geometry_warns_even_with_low_rms(simulate):
    _, _, views = simulate(tilt=False)
    fit = calibrate(views, Board())
    assert fit.rms < 0.001
    assert any("tilt" in note for note in fit.warnings)


def test_invalid_input_is_rejected_before_optimizer(simulate):
    _, _, views = simulate()
    with pytest.raises(ValueError, match="at least 3"):
        calibrate(views[:2], Board())
    with pytest.raises(ValueError, match="distinct"):
        calibrate([views[0]] * 5, Board())
    with pytest.raises(ValueError, match="must match"):
        calibrate([replace(views[0], size=(1000, 751)), *views[1:]], Board())
    with pytest.raises(ValueError, match="Invalid corner"):
        calibrate([replace(views[0], ids=np.zeros_like(views[0].ids)), *views[1:]], Board())
    with pytest.raises(ValueError, match="Collinear"):
        calibrate(
            [replace(views[0], ids=np.arange(6), pixels=views[0].pixels[:6]), *views[1:]], Board()
        )


def test_rendered_demo_detects_and_solves(sample_fit):
    assert sample_fit.size == SIZE and len(sample_fit.views) == 12
    assert len(sample_fit.errors) > 430 and sample_fit.rms < 0.25
    # Detector corner interpolation varies slightly across OpenCV builds and JPEG codecs.
    np.testing.assert_allclose(sample_fit.K, K, atol=1.5)
    assert sample_fit.D[0] == pytest.approx(D[0], abs=0.015)
    image = cv.imread(str(sample_fit.views[0].path))
    np.testing.assert_allclose(
        sample_fit.undistort(image), cv.undistort(image, sample_fit.K, sample_fit.D), atol=8
    )
    with pytest.raises(ValueError, match="Expected"):
        sample_fit.undistort(image[:50])
