"""Matched mrcal fits using its Python API, following mrcal-calibrate-cameras 2.5.2."""

from importlib.metadata import version

import cv2 as cv
import mrcal
import numpy as np
from scipy.optimize import least_squares

from focalbench.stereographic import bearing_pose


def fit_mrcal(board, views, family):
    cols, rows = board.columns - 1, board.rows - 1
    points = np.ones((len(views), rows, cols, 3), dtype=float)
    for i, v in enumerate(views):
        obs = points[i].reshape(-1, 3)
        obs[:, 2] = -1
        obs[v.ids, :2] = v.original
        obs[v.ids, 2] = 1
    sizes = np.array([views[0].size], dtype=np.int32)
    indices = np.zeros((len(views), 3), dtype=np.int32)
    indices[:, 0] = np.arange(len(views))
    indices[:, 2] = -1
    spacing = board.square_mm / 1000
    # The Samyang tour supplies its 1900 px starting focal length.
    focal = 1900 if views[0].size == (6000, 3376) else 0.8 * sizes[0, 0]
    intr, ext, frames = mrcal.seed_stereographic(
        imagersizes=sizes,
        focal_estimate=focal,
        indices_frame_camera=indices[:, :2].copy(),
        observations=points,
        object_spacing=spacing,
    )
    args = {
        "intrinsics": intr,
        "rt_cam_ref": ext,
        "rt_ref_frame": frames,
        "observations_board": points,
        "indices_frame_camintrinsics_camextrinsics": indices,
        "lensmodel": "LENSMODEL_STEREOGRAPHIC",
        "imagersizes": sizes,
        "do_optimize_intrinsics_core": False,
        "do_optimize_intrinsics_distortions": False,
        "do_optimize_calobject_warp": False,
        "calibration_object_spacing": spacing,
        "do_apply_outlier_rejection": False,
        "do_apply_regularization": False,
        "verbose": False,
    }
    mrcal.optimize(**args)
    args.update(do_optimize_intrinsics_core=True)
    mrcal.optimize(**args)
    if family == "splined":
        # Six horizontal intervals. Set the domain only from the training stereo seed.
        w, h = sizes[0]
        fx, fy, cx, cy = intr[0]
        nx = 9
        ny = 3 + int(np.ceil((nx - 3) * h / w))
        half = max(max(cx, w - cx) / fx, max(cy, h - cy) / fy * (nx - 3) / (ny - 3))
        fov = int(np.ceil(4 * np.degrees(np.arctan(1.1 * half / 2))))
        lm = f"LENSMODEL_SPLINED_STEREOGRAPHIC_order=3_Nx={nx}_Ny={ny}_fov_x_deg={fov}"
    elif family == "opencv8":
        lm = "LENSMODEL_OPENCV8"
    else:
        raise ValueError(family)
    noise = np.random.default_rng(117).uniform(-1e-6, 1e-6, (1, mrcal.lensmodel_num_params(lm) - 4))
    if family == "opencv8":
        noise[:, 5:8] *= 0.001
    params = np.hstack((intr, noise))
    args.update(
        intrinsics=params,
        lensmodel=lm,
        do_optimize_intrinsics_core=family != "splined",
        do_optimize_intrinsics_distortions=True,
        do_apply_outlier_rejection=True,
        do_apply_regularization=True,
    )
    mrcal.optimize(**args)
    shape = np.zeros(2)
    args.update(calobject_warp=shape, do_optimize_calobject_warp=True)
    stats = mrcal.optimize(**args)
    if not np.isfinite(params).all():
        raise ValueError("Non-finite mrcal fit.")
    return (
        lm,
        params[0],
        shape,
        {
            "calobject_warp_mm": (shape * 1000).tolist(),
            "outliers": sum(len(v.ids) for v in views) - int((points[..., 2] > 0).sum()),
            "train_internal": float(stats["rms_reproj_error__pixels"]),
        },
    )


def residuals(obj, pixels, lm, params, anchors=None):
    if anchors is None:
        anchors = np.ones(len(pixels), dtype=bool)
    rays = mrcal.unproject(pixels[anchors], lm, params)
    flat = obj[anchors].copy()
    flat[:, 2] = 0
    spherical = lm.startswith("LENSMODEL_SPLINED_STEREOGRAPHIC")
    if spherical:
        rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        initial = bearing_pose(flat, rays)
    else:
        normalized = np.ascontiguousarray(rays[:, :2] / rays[:, 2:])
        ok, r, t = cv.solvePnP(flat, normalized, np.eye(3), None)
        if not ok:
            raise ValueError("Could not initialize held-out target pose.")
        initial = np.r_[r.ravel(), t.ravel()]

    def error(rt):
        xyz = obj @ cv.Rodrigues(rt[:3])[0].T + rt[3:]
        return mrcal.project(xyz, lm, params) - pixels

    opt = least_squares(
        lambda rt: error(rt)[anchors].ravel(),
        initial,
        method="lm",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    camera = obj @ cv.Rodrigues(opt.x[:3])[0].T + opt.x[3:]
    depth = np.sum(camera[anchors] * rays, axis=1) if spherical else camera[:, 2]
    if not opt.success or np.min(depth) <= 0:
        raise ValueError("Failed held-out pose or nonpositive depth.")
    e = np.linalg.norm(error(opt.x), axis=1)
    if not np.isfinite(e).all():
        raise ValueError("Invalid mrcal projection.")
    return e


def score_mrcal(board, train, test, reference):
    """Hold the two-axis target warp and lens fixed. Only estimate test poses."""
    family = "splined" if reference == "mrcal-spline" else "opencv8"
    lm, params, warp, info = fit_mrcal(board, train, family)
    info.update(model=lm, mrcal=version("mrcal"))
    obj = mrcal.ref_calibration_object(
        board.columns - 1, board.rows - 1, board.square_mm / 1000, calobject_warp=warp
    ).reshape(-1, 3)
    main, strict = [], []
    for view in test:
        xyz = obj[view.ids]
        main.append(residuals(xyz, view.original, lm, params))
        r, c = np.divmod(view.ids, board.columns - 1)
        errors = np.empty(len(xyz))
        for parity in (0, 1):
            anchors = (r + c) % 2 == parity
            errors[~anchors] = residuals(xyz, view.original, lm, params, anchors)[~anchors]
        strict.append(errors)
    return info, main, strict
