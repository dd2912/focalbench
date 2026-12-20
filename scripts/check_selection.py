"""Compare camera estimators on four pose splits or the supplied BabelCalib test sets."""

import argparse
import json
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

from focalbench import Board, Settings, View, detect, detect_files, solve
from focalbench.calibration import bent_points
from focalbench.geometry import fit_pose
from focalbench.poses import pose_groups, signature
from focalbench.validation import disjoint_errors

OV = ("130108MP", "2012-A0", "3136-H0", "5501-C4")
# OCamCalib checkerboard columns and rows count squares. The .dsc format
# lists the first point index as the slow one, following MATLAB order.
OCAM = {
    "Fisheye1": (9, 7, 10, 5),
    "Fisheye2": (9, 7, 11, 5),
    "Fisheye190deg": (7, 8, 5, 3),
    "GOPR": (9, 7, 7, 4),
    "Ladybug": (6, 9, 9, 4),
}
FISHEYE = ("fisheye-left", "fisheye-right")
CALISCOPE = {f"lab-{n}": count for n, count in enumerate((596, 811, 885, 1169, 821))}
REFERENCE = ("opencv", "opencv-fisheye", "mrcal-opencv8", "mrcal-spline")


def lab_observations(archive, dataset):
    """Read only the intrinsic video. Sample every half-second before detecting corners."""
    board = Board("checkerboard", 10, 7, 25)  # Nominal pitch for a pixel-only comparison.
    views = []
    count = CALISCOPE[dataset]
    with tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / f"cam_{dataset[-1]}.mp4"
        with zipfile.ZipFile(archive) as z:
            video.write_bytes(z.read(f"lab_test_sample/calibration/intrinsic/{video.name}"))
        reader = cv.VideoCapture(str(video))
        try:
            if int(reader.get(cv.CAP_PROP_FRAME_COUNT)) != count:
                raise ValueError(f"Expected {count} frames in the Caliscope v0.8.0 sample.")
            for i in range(count):
                if not reader.grab():
                    raise ValueError(f"Cannot read frame {i}.")
                if i % 15:
                    continue
                ok, image = reader.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {i}.")
                view = detect(image, board, Path(f"{dataset}-{i:04d}.png"))
                if view.usable:
                    views.append(view)
        finally:
            reader.release()
    print(f"{dataset} · {len(views)} of {len(range(0, count, 15))} sampled frames usable.")
    return board, views


def fisheye_observations(root, dataset):
    """OpenCV fisheye test coordinates, ordered exactly as in the published XML."""
    board = Board("checkerboard", 9, 7, 24.4)
    ids = np.arange(board.corner_count)
    points = board.points(ids)
    expected = points - points[0]
    side = dataset.split("-")[1]

    def read(name, dim):
        data = cv.FileStorage(str(root / f"{name}.xml"), cv.FILE_STORAGE_READ)
        if not data.isOpened():
            raise ValueError(f"Missing {name}.xml. See docs/precision.md.")
        try:
            for i in range(34):
                node = data.getNode(f"image_{i}")
                if node.size() != len(ids) * dim:
                    raise ValueError(f"Incomplete {name}.xml, image {i}.")
                yield np.array([node.at(j).real() for j in range(node.size())]).reshape(-1, dim)
        finally:
            data.release()

    views = []
    for i, (obj, uv) in enumerate(zip(read("object", 3), read(side, 2), strict=True)):
        # The archive stores the coordinates in metres with float32 roundoff.
        if not np.allclose(obj * 1000, expected, rtol=0, atol=1e-5):
            raise ValueError("Unexpected checkerboard pitch or point order.")
        views.append(View(Path(f"{side}-{i:02d}"), (1280, 800), ids, uv))
    return board, views


def indexed_observations(archive, camera):
    """Read indexed Deltille detections, preserving the original train/test split."""
    # OV has 22x22 indexed corners, with pitch from the project website.
    # Use the nominal pitch in the .dsc files for OCamCalib. Neither source
    # provides an independently measured metric reference.
    if camera in OV:
        board = Board("checkerboard", 23, 23, 40.0)
        expected = ((35, 15), (30, 13), (19, 9), (8, 4))[OV.index(camera)]
        folder, suffix = "OV/single_plane", ".png"
    else:
        cols, rows, train, test = OCAM[camera]
        board = Board("checkerboard", cols, rows, 30.0)
        expected = (train, test)
        folder, suffix = "OCamCalib", ".jpg"
    views = []
    with zipfile.ZipFile(archive) as data:
        for name in sorted(data.namelist()):
            if not name.startswith(f"{folder}/{camera}/") or not name.endswith(".orpc"):
                continue
            lines = data.read(name).decode("ascii").splitlines()
            header = dict(line.split(": ", 1) for line in lines[:5])
            points = np.loadtxt(lines[5:], delimiter=",", ndmin=2)
            ids = points[:, 1].astype(int)
            if (
                points.shape != (int(header["num_corners"]), 5)
                or not np.all(points[:, 0] == 0)
                or not np.all(points[:, 2] == 1)
                or not np.array_equal(ids, points[:, 1])
                or len(np.unique(ids)) != len(ids)
                or min(ids) < 0
                or max(ids) >= board.corner_count
                or not np.isfinite(points).all()
            ):
                raise ValueError(f"Unexpected corner file {name}.")
            path = Path(name).with_suffix(suffix)
            size = int(header["width"]), int(header["height"])
            views.append(View(path, size, ids, points[:, 3:].copy()))
    counts = tuple(sum(v.path.parent.name == part for v in views) for part in ("train", "test"))
    if counts != expected or sum(counts) != len(views):
        raise ValueError(f"Incomplete train/test split for {camera}.")
    return board, views


def observations(dataset):
    root = Path("captures/comparison")
    if dataset in CALISCOPE:
        return lab_observations(root / "lab_test_data.zip", dataset)
    if dataset in OV:
        return indexed_observations(root / "OV-single-plane.zip", dataset)
    if dataset in OCAM:
        return indexed_observations(root / "OCamCalib.zip", dataset)
    if dataset in FISHEYE:
        return fisheye_observations(root / "opencv-fisheye", dataset)
    if dataset == "samyang":
        board = Board("checkerboard", 15, 15, 58.8)
        grouped = {}
        for line in (root / "mrcal/corners.vnl").read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            name, x, y, _ = line.split()
            if x != "-":
                grouped.setdefault(name, []).append((float(x), float(y)))
        views = [
            View(Path(name), (6000, 3376), np.arange(board.corner_count), np.array(xy))
            for name, xy in grouped.items()
        ]
        expected = 84
    else:
        if dataset == "bouguet":
            board = Board("checkerboard", 14, 13, 30)
            paths = [
                Path("captures/bouguet")
                / ("calibration" if i <= 20 else "validation")
                / f"Image{i}.tif"
                for i in range(1, 26)
            ]
            expected = 23
        elif dataset == "opencalib":
            board = Board("checkerboard", 18, 16, 50)
            paths = [root / "opencalib" / f"{i}.png" for i in range(2, 24)]
            expected = 22
        else:
            source, side = dataset.split("-")
            if source == "ros":
                board = Board("checkerboard", 9, 7, 108)
                paths = [root / source / f"{side}{i:04d}.pgm" for i in range(3, 15)]
                expected = 12
            else:
                board = Board("checkerboard", 10, 7, 30)
                paths = [root / source / f"{side}{i:02d}.jpg" for i in range(1, 15) if i != 10]
                expected = 11
        if not all(p.is_file() for p in paths):
            raise ValueError(f"Missing {dataset} images. See docs/quality.md.")
        views = [v for v in detect_files(paths, board) if v.usable]
    if len(views) != expected or any(len(v.pixels) != board.corner_count for v in views):
        raise ValueError(f"Expected {expected} complete detections for {dataset}.")
    return board, views


def rms(errors):
    return float(np.sqrt(np.mean(np.concatenate(errors) ** 2)))


def observation_digest(board, views):
    """Identify target geometry, image order, dimensions, detected IDs and original pixels."""
    inputs = {
        "board": asdict(board),
        "views": [(v.path.name, v.size, signature(v.ids, v.original)) for v in views],
    }
    return sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def score_split(board, train, test, settings, reference):
    """Fit on train and score fixed intrinsics and shape on all original test detections."""
    if reference and reference.startswith("mrcal-"):
        if __package__:
            from .reference_mrcal import score_mrcal
        else:
            from reference_mrcal import score_mrcal

        return score_mrcal(board, train, test, reference)

    if reference == "opencv-fisheye":
        flags = (
            cv.fisheye.CALIB_RECOMPUTE_EXTRINSIC
            | cv.fisheye.CALIB_CHECK_COND
            | cv.fisheye.CALIB_FIX_SKEW
        )
        train_rms, k, d, _, _ = cv.fisheye.calibrate(
            [board.points(v.ids)[:, None, :] for v in train],
            [np.ascontiguousarray(v.original)[:, None, :] for v in train],
            train[0].size,
            None,
            None,
            flags=flags,
            criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 20, 1e-6),
        )
        lens = (np.r_[k[0, 0], k[1, 1], k[:2, 2], d.ravel()], "fisheye", None)
        bow = 0.0
        info = {"model": reference, "training_rms_px": train_rms}
    elif reference == "opencv":
        train_rms, k, d, _, _ = cv.calibrateCamera(
            [board.points(v.ids).astype(np.float32) for v in train],
            [v.original.astype(np.float32) for v in train],
            train[0].size,
            None,
            None,
        )
        lens = (np.r_[k[0, 0], k[1, 1], k[:2, 2], d.ravel()], "pinhole", None)
        bow = 0.0
        info = {"model": "opencv", "training_rms_px": train_rms}
    else:
        fit = solve(train, board, settings)
        lens = (fit.params, fit.settings.model, fit.spline)
        bow = fit.bows_mm[0] if fit.settings.deformation in ("shared", "quadratic") else 0.0
        info = {
            "model": fit.settings.model,
            "fixed": fit.settings.fixed,
            "deformation": fit.settings.deformation,
            "shared_bow_mm": np.asarray(bow).tolist(),
            "selection": fit.diagnostics.get("selection"),
            "warnings": fit.warnings,
            "training_rms_px": fit.rms,
        }
    held, disjoint = [], []
    for v in test:
        obj = bent_points(board.points(v.ids), board, bow)
        held.append(fit_pose(obj, v.original, *lens)[1])
        check = disjoint_errors(obj, v, board, *lens)
        if check is None:
            raise ValueError(f"Disjoint check failed for {v.path.name}.")
        disjoint.append(check)
    return info, held, disjoint


def evaluate(board, views, settings, *, official=False, reference=None, jobs=1):
    groups = pose_groups(views, board)
    order = {key: i for i, key in enumerate(dict.fromkeys(groups))}
    if not official and len(order) < 4:
        raise ValueError("Four grouped splits require at least four distinct poses.")
    group_id = {id(v): g for v, g in zip(views, groups)}
    splits = []
    errors, strict = [], []
    for i in range(1 if official else 4):
        if official:
            train = [v for v in views if v.path.parent.name == "train"]
            test = [v for v in views if v.path.parent.name == "test"]
        else:
            train = [v for v, g in zip(views, groups) if order[g] % 4 != i]
            test = [v for v, g in zip(views, groups) if order[g] % 4 == i]
        if not train or not test or len(train) + len(test) != len(views):
            raise ValueError("Expected disjoint, nonempty training and test sets.")
        splits.append((board, train, test, settings, reference))
    if jobs > 1 and len(splits) > 1:
        # One independent fit per outer split. Preserve the order for pooling.
        with ProcessPoolExecutor(
            min(jobs, len(splits)), initializer=cv.setNumThreads, initargs=(1,)
        ) as pool:
            results = list(pool.map(score_split, *zip(*splits)))
    else:
        results = [score_split(*args) for args in splits]
    folds = []
    for i, (info, held, disjoint) in enumerate(results):
        train, test = splits[i][1:3]
        train_groups = {group_id[id(v)] for v in train}
        similar = [v.path.name for v in test if group_id[id(v)] in train_groups]
        if similar:
            print(
                f"Fold {i + 1} · {len(similar)} of {len(test)} photos share a training pose group."
            )
        errors.extend(held)
        strict.extend(disjoint)
        folds.append(
            dict(
                info,
                held_out=[v.path.name for v in test],
                shared_pose_group=similar,
                rms_px=rms(held),
                disjoint_rms_px=rms(disjoint),
                per_image=[
                    {
                        "image": v.path.name,
                        "corners": len(e),
                        "rms_px": rms([e]),
                        "disjoint_rms_px": rms([d]),
                    }
                    for v, e, d in zip(test, held, disjoint, strict=True)
                ],
            )
        )
        print(f"Fold {i + 1} · {info['model']} · {rms(held):.6f} px", flush=True)
    return {
        "observations_sha256": observation_digest(board, views),
        "views": len(views),
        "groups": len(order),
        "split": "official" if official else "four grouped folds",
        "corners": sum(map(len, errors)),
        "rms_px": rms(errors),
        "p95_px": float(np.percentile(np.concatenate(errors), 95)),
        "disjoint_rms_px": rms(strict),
        "folds": folds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        choices=(
            "samyang",
            "ros-left",
            "ros-right",
            "opencv-left",
            "opencv-right",
            "opencalib",
            "bouguet",
            *FISHEYE,
            *OV,
            *OCAM,
            *CALISCOPE,
        ),
    )
    parser.add_argument(
        "--method",
        choices=("automatic", "precision", "fisheye", "spline", "stereographic", *REFERENCE),
        default="automatic",
    )
    parser.add_argument(
        "--fix-k3",
        action=argparse.BooleanOptionalAction,
        help="Override the Research candidate's k3 setting for a matched spline comparison.",
    )
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument(
        "--grouped",
        action="store_true",
        help="Use four pose-grouped splits even when the archive includes a train/test split.",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, choices=range(1, 5), help="Parallel outer folds."
    )
    args = parser.parse_args()
    cv.setNumThreads(1)
    if args.output and args.output.exists():
        parser.error("Choose a new score file. The output already exists.")
    if args.fix_k3 is not None and args.method not in ("spline", "stereographic"):
        parser.error("Use --fix-k3 or --no-fix-k3 with a spline method.")
    fixed = args.method == "spline" if args.fix_k3 is None else args.fix_k3
    reference = args.method if args.method in REFERENCE else None
    if reference:
        settings = None
    elif args.method in ("automatic", "precision"):
        settings = Settings(mode=args.method)
    else:
        settings = Settings(args.method, ("k3",) if fixed else ())
    data = evaluate(
        *observations(args.dataset),
        settings,
        official=not args.grouped and args.dataset in (*OV, *OCAM),
        reference=reference,
        jobs=args.jobs,
    )
    print(
        f"{args.dataset} · {args.method} · {data['rms_px']:.6f} px RMS · {data['disjoint_rms_px']:.6f} px disjoint"
    )
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(
                dict(dataset=args.dataset, method=args.method, opencv=cv.__version__, **data),
                output,
                allow_nan=False,
                indent=2,
            )


if __name__ == "__main__":
    main()
