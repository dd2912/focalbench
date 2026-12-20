"""Independent pose fitting and comparisons of camera rays in a common orientation."""

import cv2 as cv
import numpy as np

from . import stereographic
from .calibration import SPLINE_MODELS, matrix, project


def project_rays(rays, params, model, spline=None):
    """Unit directions in camera axes to distorted sensor coordinates in pixels."""
    if model == "stereographic":
        uv = stereographic.pixels(rays, matrix(params), params[4:])
        return spline.warp(uv) if spline is not None else uv
    module = cv.fisheye if model == "fisheye" else cv
    uv = module.projectPoints(
        np.ascontiguousarray(rays, dtype=float).reshape(-1, 1, 3),
        np.zeros(3),
        np.zeros(3),
        matrix(params),
        params[4:],
    )[0].reshape(-1, 2)
    return spline.warp(uv) if spline is not None else uv


def _fisheye_plane(pixels, params, *, partial=False):
    """Invert distorted radius on the increasing branch from the optical axis."""
    if not np.isfinite(params).all() or min(params[:2]) <= 0:
        raise ValueError("Invalid fisheye intrinsics.")
    xy = (pixels - params[2:4]) / params[:2]
    radius = np.hypot(*xy.T)
    coefficients = np.r_[1.0, params[4:]]

    def forward(theta):
        return theta * np.polynomial.polynomial.polyval(theta**2, coefficients)

    # Only the incident angle is bounded by the horizon. The observed
    # radius can exceed pi/2. The derivative is quartic in theta squared.
    derivative = coefficients * np.arange(1, 10, 2)
    roots = np.polynomial.polynomial.polyroots(derivative)
    stationary = np.sqrt(roots.real[(roots.imag == 0) & (roots.real > 0)])
    horizon = np.pi / 2
    bounds = np.r_[0.0, np.sort(stationary[stationary < horizon]), horizon]
    midpoints = (bounds[1:] + bounds[:-1]) / 2
    decreasing = np.flatnonzero(np.polynomial.polynomial.polyval(midpoints**2, derivative) < 0)
    end = decreasing[0] if len(decreasing) else len(bounds) - 1
    limit = bounds[end]
    valid = radius < forward(limit)
    if not partial and not valid.all():
        raise ValueError("Pixel outside the increasing forward fisheye branch.")
    # A later branch may cover part of the same interval. A round trip
    # alone cannot distinguish two different rays for the same pixel.
    if len(decreasing):
        valid &= radius < np.min(forward(bounds[end + 1 :]))
        if not partial and not valid.all():
            raise ValueError(
                "Ambiguous fisheye inversion. Multiple forward rays reach this radius."
            )

    lo = np.zeros_like(radius)
    hi = np.full_like(radius, limit)
    for _ in range(54):  # Bisect to double precision, even near a flat derivative.
        theta = (lo + hi) / 2
        below = forward(theta) < radius
        lo = np.where(below, theta, lo)
        hi = np.where(below, hi, theta)
    scale = np.divide(np.tan(theta), radius, out=np.ones_like(radius), where=radius > 0)
    plane = xy * scale[:, None]
    plane[~valid] = np.nan
    return plane


def normalized(pixels, params, model, spline=None, *, partial=False):
    """Sensor pixels to camera Z=1. Only diagnostic grids may mask failed inverses."""
    sensor = np.ascontiguousarray(pixels, dtype=float).reshape(-1, 2)
    if model == "stereographic":
        rays = sensor_rays(sensor, params, model, spline, partial=partial)
        behind = rays[:, 2] <= 0
        if not partial and behind.any():
            raise ValueError("Pixel outside the forward stereographic hemisphere.")
        rays[behind] = np.nan
        return rays[:, :2] / rays[:, 2:]
    xy = sensor
    if spline is not None:
        xy = spline.inverse(xy, partial=partial)
    if model == "fisheye":
        points = _fisheye_plane(xy, params, partial=partial)
    else:
        criteria = (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 80, 1e-11)
        points = cv.undistortPointsIter(
            xy[:, None, :], matrix(params), params[4:], None, None, criteria
        ).reshape(-1, 2)
    # Perspective coordinates can legitimately diverge when approaching a
    # wide-angle model's horizon. Retain the magnitude guard for Brown inverses.
    valid = np.isfinite(points).all(axis=1)
    if model != "fisheye":
        valid &= (abs(points) <= 1e5).all(axis=1)
    if not partial and not valid.all():
        raise ValueError("Cannot invert the lens at these pixels. Review field coverage.")
    # OpenCV's inverse iteration can return a finite point even when it did
    # not converge. Check physical measurement endpoints as well as map rays.
    rays = np.column_stack((points, np.ones(len(points))))
    # Keep invalid rows out of the spline evaluator and retain their mask.
    if partial:
        rays[~valid] = [0, 0, 1]
    delta = project_rays(rays, params, model, spline) - sensor
    valid &= np.linalg.norm(delta, axis=1) <= 1e-4
    if not partial and not valid.all():
        raise ValueError(
            "Lens inversion failed in this area. Reduce the region or simplify the model."
        )
    if partial:
        points[~valid] = np.nan
    return points


def sensor_rays(pixels, params, model, spline=None, *, partial=False):
    """Back-project sensor pixels into camera axes. Invalid grid cells can be masked."""
    if model == "stereographic":
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
        uv = spline.inverse(pixels, partial=partial) if spline is not None else pixels
        rays, valid = stereographic.unproject(uv, params)
        rays[~valid] = [0, 0, 1]
        check = project_rays(rays, params, model, spline)
        valid &= np.linalg.norm(check - pixels, axis=1) <= 1e-4
        if not partial and not valid.all():
            raise ValueError(
                "Cannot recover a reliable ray here. Check coverage or reduce the working area."
            )
        rays[~valid] = np.nan
        return rays
    xy = normalized(pixels, params, model, spline, partial=partial)
    rays = np.column_stack((xy, np.ones(len(xy))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays


def unit_rays(fit, pixels, *, partial=False):
    """Back-project measured pixels and verify the forward round trip."""
    return sensor_rays(pixels, fit.params, fit.settings.model, fit.spline, partial=partial)


def ray_rotation(rays, directions):
    """Right-multiply row bearings by this rotation to enter the reference camera frame."""
    u, _, vt = np.linalg.svd(rays.T @ directions)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def aligned_rays(rays, directions, *, allow_rear=False):
    """Rotate another camera's row-vector rays into the fixed reference orientation."""
    aligned = rays @ ray_rotation(rays, directions)
    if not allow_rear and (aligned[:, 2] <= 0).any():
        raise ValueError("Ray alignment crosses the camera plane.")
    return aligned


def ray_shift(reference, pixels, directions, other, *, partial=False):
    """Projection shift in reference sensor px after removing one rigid pointing change."""
    rays = unit_rays(other, pixels, partial=partial)
    valid = np.isfinite(rays).all(axis=1) & np.isfinite(directions).all(axis=1)
    if not valid.any() or (not partial and not valid.all()):
        raise ValueError("No matching rays. Check the lens and working area.")
    rear = reference.settings.model == "stereographic"
    aligned = aligned_rays(rays[valid], directions[valid], allow_rear=partial or rear)
    if partial and not rear:
        forward = aligned[:, 2] > 0
        if not forward.any():
            raise ValueError("Ray alignment crosses the camera plane.")
        valid[valid] = forward
        aligned = aligned[forward]
    projected = project_rays(aligned, reference.params, reference.settings.model, reference.spline)
    if not np.isfinite(projected).all():
        raise ValueError("Invalid projection after ray alignment.")
    offsets = np.full(len(pixels), np.nan)
    offsets[valid] = np.linalg.norm(projected - pixels[valid], axis=1)
    return offsets


def _planar_seeds(planar, rays):
    """Fit both IPPE poses in a virtual camera facing the patch, then return to camera axes."""
    # Stereographic rays may lie beyond the camera's forward hemisphere.
    # Rotate the patch toward +Z before using a local perspective plane.
    z = rays.mean(axis=0)
    if np.linalg.norm(z) < 1e-8:
        return
    z /= np.linalg.norm(z)
    x = np.cross(np.eye(3)[np.argmin(abs(z))], z)
    x /= np.linalg.norm(x)
    to_camera = np.column_stack((x, np.cross(z, x), z))
    local = rays @ to_camera
    if np.any(local[:, 2] <= 0.05):
        return
    xy = local[:, :2] / local[:, 2:]
    _, rotations, translations, _ = cv.solvePnPGeneric(
        planar, xy, np.eye(3), None, flags=cv.SOLVEPNP_IPPE
    )
    for r, t in zip(rotations, translations):
        if np.isfinite(r).all() and np.isfinite(t).all():
            rotation = to_camera @ cv.Rodrigues(r)[0]
            yield np.r_[cv.Rodrigues(rotation)[0].ravel(), (to_camera @ t).ravel()]


def _refine_pose(obj, pixels, params, model, spline, pose, bearings):
    """Minimize pixel error with backtracking on weakly constrained depth and tilt."""
    best = None
    step = None
    retried = False
    halves = 0
    for _ in range(30):
        camera = obj @ cv.Rodrigues(pose[:3])[0].T + pose[3:]
        depth = camera[:, 2] if bearings is None else np.sum(camera * bearings, axis=1)
        cost = np.inf
        if np.all(depth > 0):
            xy, _, jac = project(obj, pose, params, model, spline, pose_only=True)
            residual = pixels - xy
            cost = float(np.sum(residual**2))
        if not np.isfinite(cost) or (best is not None and cost >= best[0]):
            if best is None or halves >= 10 or abs(cost - best[0]) <= 1e-10 * max(1, best[0]):
                break
            retried = True
            halves += 1
            step *= 0.5
            pose = best[1] + step
            continue
        previous = best[0] if best is not None else np.inf
        best = cost, pose, residual
        if previous - cost < 1e-10 * max(1, cost):
            break
        halves = 0
        step = np.linalg.lstsq(jac, residual.ravel(), rcond=None)[0]
        pose = pose + step
    return best, retried


def fit_pose(obj, pixels, params, model, spline=None, *, vectors=False):
    """Fit only a board-to-camera pose. Return its parameters and sensor errors.

    Errors are distances in pixels or, with vectors=True, detected minus
    projected horizontal and vertical offsets in the original image.
    """
    obj = np.ascontiguousarray(obj, dtype=float)
    pixels = np.ascontiguousarray(pixels, dtype=float)
    if len(obj) < 4 or np.linalg.matrix_rank(obj[:, :2] - obj[0, :2]) < 2:
        raise ValueError("Pose needs at least four non-collinear anchors.")
    planar = obj.copy()
    planar[:, 2] = 0
    bearings = None
    if model == "stereographic":
        bearings = sensor_rays(pixels, params, model, spline)
        pose = stereographic.bearing_pose(planar, bearings)
    else:
        if model == "fisheye" or model in SPLINE_MODELS:
            xy = normalized(pixels, params, model, spline)
            ok, r, t = cv.solvePnP(planar, xy, np.eye(3), None)
        else:
            ok, r, t = cv.solvePnP(planar, pixels, matrix(params), params[4:])
        if not ok:
            raise ValueError("Pose could not be estimated.")
        pose = np.r_[r.ravel(), t.ravel()]
    result, retried = _refine_pose(obj, pixels, params, model, spline, pose, bearings)
    # Small prints approach an affine image. Both tilts can explain almost
    # the same pixels. Compare using only the supplied pose anchors, even
    # when the caller later scores a different set of intersections.
    small = np.all(np.ptp(pixels, axis=0) < 0.15 * params[:2])
    if result is None or retried or len(obj) == 4 or small:
        try:
            rays = bearings if bearings is not None else sensor_rays(pixels, params, model, spline)
            for seed in _planar_seeds(planar, rays):
                other, _ = _refine_pose(obj, pixels, params, model, spline, seed, bearings)
                if other is not None and (result is None or other[0] < result[0]):
                    result = other
        except (cv.error, ValueError, np.linalg.LinAlgError):
            # A degenerate local perspective plane need not invalidate a
            # successful fit obtained directly in sensor coordinates.
            if result is None:
                raise
    if result is None:
        raise ValueError("Pose has invalid projection or depth.")
    _, pose, residual = result
    return pose, residual if vectors else np.linalg.norm(residual, axis=1)
