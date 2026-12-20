"""Stereographic projection followed by a global radial/tangential distortion."""

import cv2 as cv
import numpy as np


def _plane(camera):
    """Camera directions to the stereographic plane, radius 2 tan(theta / 2)."""
    norm = np.linalg.norm(camera, axis=1, keepdims=True)
    denominator = norm + camera[:, 2:]
    xy = 2 * camera[:, :2] / denominator
    return np.column_stack((xy, np.ones(len(xy)))), norm, denominator


def pixels(rays, k, distortion):
    """Camera directions to base pixels before the cubic sensor correction."""
    plane, _, _ = _plane(np.asarray(rays, dtype=float).reshape(-1, 3))
    return cv.projectPoints(plane, np.zeros(3), np.zeros(3), k, distortion)[0].reshape(-1, 2)


def project(xyz, pose, k, distortion):
    """Board mm to base pixels, with intrinsic and board-to-camera pose derivatives."""
    xyz = xyz.reshape(-1, 3)
    rotation, dr = cv.Rodrigues(pose[:3])
    camera = xyz @ rotation.T + pose[3:]
    plane, norm, denominator = _plane(camera)
    uv, jac = cv.projectPoints(plane, np.zeros(3), np.zeros(3), k, distortion)
    # The first two translation columns differentiate Brown projection at Z=1
    # with respect to stereographic x,y. Chain through 2 (X,Y) / (norm + Z).
    gradient = camera / norm
    gradient[:, 2] += 1
    dplane = (2 * np.eye(2, 3) - plane[:, :2, None] * gradient[:, None, :]) / denominator[:, None]
    translation = jac[:, 3:5].reshape(-1, 2, 2) @ dplane
    dcamera = np.einsum("rij,nj->nir", dr.reshape(3, 3, 3), xyz)
    extr = np.concatenate((translation @ dcamera, translation), axis=2)
    return uv.reshape(-1, 2), jac[:, 6:], extr.reshape(-1, 6)


def bearing_pose(xyz, rays):
    """Fit a planar board-to-camera pose from unit bearings, including Z ≤ 0.

    Solve (I − rrᵀ) H [x y 1]ᵀ = 0 in a centered board frame. Only the
    initial pose ignores board bend. A metric rotation and a translation
    in the original board units are recovered before pixel refinement.
    """
    center = xyz[:, :2].mean(axis=0)
    local = xyz[:, :2] - center
    data = np.column_stack((local / np.sqrt(np.mean(local**2)), np.ones(len(local))))
    design = (rays[:, :, None] * data[:, None, :]).reshape(-1, 9)
    normal = np.kron(np.eye(3), data.T @ data) - design.T @ design
    h = np.linalg.eigh(normal)[1][:, 0].reshape(3, 3)
    if np.median(np.sum(rays * (data @ h.T), axis=1)) < 0:
        h = -h
    u, _, vt = np.linalg.svd(h[:, :2], full_matrices=False)
    axes = u @ vt
    rotation = np.column_stack((axes, np.cross(axes[:, 0], axes[:, 1])))
    points = local @ axes.T
    rhs = np.sum(rays * np.sum(rays * points, axis=1, keepdims=True) - points, axis=0)
    translation = np.linalg.solve(len(rays) * np.eye(3) - rays.T @ rays, rhs)
    return np.r_[cv.Rodrigues(rotation)[0].ravel(), translation - axes @ center]


def _directions(xy):
    """Stereographic plane coordinates to oriented 3D rays in camera axes."""
    radius_sq = np.sum(xy**2, axis=1, keepdims=True) / 4
    return np.column_stack((xy, 1 - radius_sq)) / (1 + radius_sq)


def initialize(objects, views, params):
    """Choose a focal seed using training photos only, before distortion is fitted."""
    center = params[2:4]
    radius = max(np.linalg.norm(v.pixels - center, axis=1).max() for v in views)
    sample = np.linspace(0, len(views) - 1, min(len(views), 6), dtype=int)

    def seed(index, focal):
        rays = _directions((views[index].pixels - center) / focal)
        return bearing_pose(objects[index], rays)

    def score(focal):
        offsets = []
        for i in sample:
            pose = seed(i, focal)
            camera = objects[i] @ cv.Rodrigues(pose[:3])[0].T + pose[3:]
            xy = _plane(camera)[0][:, :2] * focal + center
            offsets.append(np.median(np.linalg.norm(xy - views[i].pixels, axis=1)))
        return np.median(offsets)

    # At θ = 90° the undistorted stereographic radius equals 2f. Include
    # narrower alternatives as well as the perspective homography estimate.
    choices = [params[0], radius * 0.55, radius * 0.75, radius, radius * 1.5]
    focal = min(choices, key=score)
    params[:2] = focal
    return params, np.array([seed(i, focal) for i in range(len(views))])


def unproject(pixels, params):
    """Invert the Brown correction on its central branch, then recover unit rays.

    Return a validity mask because a rectangular sensor can extend past a
    circular image. A failed inverse must never be interpreted as a zero error.
    """
    observed = (pixels - params[2:4]) / params[:2]
    k1, k2, p1, p2, k3 = params[4:]
    tangent = np.array([p2, p1])
    roots = np.polynomial.polynomial.polyroots([1, 3 * k1, 5 * k2, 7 * k3])
    turning = roots.real[(roots.imag == 0) & (roots.real > 0)]
    limit = np.min(turning, initial=np.inf)
    xy = observed.copy()
    valid = np.isfinite(xy).all(axis=1)
    for _ in range(30):
        r2 = np.sum(xy**2, axis=1)
        scale = 1 + r2 * (k1 + r2 * (k2 + r2 * k3)) + 2 * (xy @ tangent)
        residual = observed - xy * scale[:, None] - r2[:, None] * tangent
        slope = 2 * (k1 + r2 * (2 * k2 + 3 * k3 * r2))
        x, y = xy.T
        a = scale + slope * x * x + 4 * x * p2
        b = slope * x * y + 2 * (x * p1 + y * p2)
        c = scale + slope * y * y + 4 * y * p1
        det = a * c - b * b
        valid &= (r2 < limit) & (a > 0) & (det > 1e-12)
        pending = valid & (np.max(np.abs(residual), axis=1) > 1e-13)
        if not pending.any():
            break
        u, v = residual.T
        step = np.column_stack((c * u - b * v, a * v - b * u))[pending] / det[pending, None]
        xy[pending] += step / np.maximum(1.0, 2 * np.linalg.norm(step, axis=1, keepdims=True))
    else:
        valid[pending] = False
    return _directions(xy), valid
