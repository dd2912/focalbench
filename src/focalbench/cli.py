"""Command-line interface. Calibration and target generation run without a display."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2 as cv
import numpy as np

from . import __version__
from .benchmark import Scenario, benchmark
from .board import DICTIONARIES, Board, detect_files, images_in
from .calibration import DISTORTION, MODES, QUADRATIC_TERMS, SHAPES, SPLINE_MODELS, Settings
from .demo import generate
from .files import export, load_project, write_json_report
from .quality import training_support
from .validation import Reference, validate
from .workflow import run_session


def _board_options(parser):
    defaults = Board()
    parser.add_argument("--kind", choices=("charuco", "checkerboard"), default=defaults.kind)
    parser.add_argument("--columns", type=int, default=defaults.columns, help="Horizontal squares")
    parser.add_argument("--rows", type=int, default=defaults.rows, help="Vertical squares")
    parser.add_argument("--square-mm", type=float, default=defaults.square_mm)
    parser.add_argument("--marker-mm", type=float, default=defaults.marker_mm)
    parser.add_argument(
        "--dictionary", type=str.upper, choices=DICTIONARIES, default=defaults.dictionary
    )
    parser.add_argument("--first-id", type=int, default=0)
    parser.add_argument("--legacy", action="store_true", help="Old even-row ChArUco layout")


def _parser():
    parser = argparse.ArgumentParser(prog="focalbench", description=__doc__)
    parser.add_argument("--version", action="version", version=f"FocalBench {__version__}")
    commands = parser.add_subparsers(dest="command")
    gui = commands.add_parser("gui", help="Launch the desktop workspace (default)")
    gui.add_argument("--mode", choices=MODES, help="Override the initial workspace mode")
    start = gui.add_mutually_exclusive_group()
    start.add_argument("--demo", action="store_true", help="Render and solve the built-in dataset")
    start.add_argument("--project", type=Path)
    demo = commands.add_parser("demo", help="Generate a local sample image set")
    demo.add_argument("directory", type=Path)
    demo.add_argument(
        "--with-validation",
        action="store_true",
        help="Also render eight fresh poses in a validation subfolder",
    )
    board = commands.add_parser("board", help="Write a print-size SVG target")
    _board_options(board)
    board.add_argument("output", type=Path)
    cal = commands.add_parser("calibrate", help="Calibrate a folder or list of photos")
    _board_options(cal)
    cal.add_argument("images", nargs="+", type=Path)
    project = commands.add_parser("solve", help="Recompute an editable GUI project")
    project.add_argument("project", type=Path)
    check = commands.add_parser("validate", help="Check a camera JSON on a separate image set")
    check.add_argument("camera", type=Path)
    check.add_argument("images", type=Path, nargs="+")
    check.add_argument("-o", "--output", type=Path, help="Optional validation JSON")
    check.add_argument(
        "--board-project", type=Path, help="Use a separate flat target from this project"
    )
    check.add_argument(
        "--span",
        type=int,
        nargs=2,
        metavar=("ID1", "ID2"),
        help="Two check corners held out from the pose",
    )
    check.add_argument(
        "--distance-mm", type=float, help="Independently measured distance between check corners"
    )
    check.add_argument("--uncertainty-mm", type=float, default=0.0)
    check.add_argument("--tolerance-mm", type=float)
    bench = commands.add_parser(
        "benchmark", help="Compare estimators against a known synthetic camera"
    )
    bench.add_argument("--trials", type=int, default=3)
    bench.add_argument("--seed", type=int, default=117)
    bench.add_argument("--noise-px", type=float, default=0.12)
    bench.add_argument("--bow-mm", type=float, default=0.5)
    bench.add_argument("--variation-mm", type=float, default=0.15)
    bench.add_argument("--ripple-px", type=float, default=0.45)
    bench.add_argument(
        "--axis-difference-mm",
        type=float,
        default=0.0,
        help="Difference between horizontal and vertical board bows",
    )
    bench.add_argument(
        "--twist-mm", type=float, default=0.0, help="Signed offset at diagonally opposite vertices"
    )
    bench.add_argument(
        "--include-selection",
        action="store_true",
        help="Also run Automatic and Precision on each simulated session",
    )
    bench.add_argument("-o", "--output", type=Path, help="Optional benchmark JSON")
    for command in (cal, project):
        _solver_options(command)
        command.add_argument(
            "-o",
            "--output",
            type=Path,
            action="append",
            required=True,
            help="Write JSON, OpenCV YAML, CSV or NPZ. Repeat for multiple files.",
        )
    return parser


def _solver_options(parser):
    solver = parser.add_argument_group("Lens and measurements")
    solver.add_argument(
        "--mode",
        choices=MODES,
        help="Automatic selects an OpenCV lens. Precision also tests splines and a fixed target bend.",
    )
    solver.add_argument(
        "--model", choices=DISTORTION, help="Manual lens choice in professional or research mode"
    )
    terms = solver.add_mutually_exclusive_group()
    terms.add_argument(
        "--fix", action="append", metavar="NAME", help="Fix a coefficient. Repeat as needed."
    )
    terms.add_argument(
        "--free-all", action="store_true", help="Free all coefficients in a saved project"
    )
    solver.add_argument("--huber-px", type=float, help="Use 0 for squared loss")
    solver.add_argument("--iterations", type=int, help="Positive step limit, with early stopping")
    solver.add_argument(
        "--refine",
        action=argparse.BooleanOptionalAction,
        help="Adapt subpixel windows to local pitch",
    )
    solver.add_argument(
        "--sensor-prior",
        action=argparse.BooleanOptionalAction,
        help="Prefer square pixels and an optical center near the image center in a manual fit",
    )
    solver.add_argument(
        "--recover-markers",
        action=argparse.BooleanOptionalAction,
        help="Retry small ChArUco markers when ordinary detection finds fewer than six corners",
    )
    solver.add_argument(
        "--weighted",
        action=argparse.BooleanOptionalAction,
        help="Use directional corner information",
    )
    solver.add_argument(
        "--deformation",
        choices=SHAPES,
        help="Target shape. Quadratic fits one fixed bend and twist.",
    )
    solver.add_argument("--bow-sigma-mm", type=float, help="Target bow prior scale")
    solver.add_argument(
        "--spline-cells",
        type=int,
        help="Spline intervals on the long axis (2–12). Precision can reduce this limit for sparse inputs.",
    )
    solver.add_argument("--smoothing", type=float, help="Positive spline curvature penalty")
    quality = parser.add_argument_group("Quality checks")
    quality.add_argument(
        "--auto-filter",
        action=argparse.BooleanOptionalAction,
        help="Screen training outliers during lens selection",
    )
    quality.add_argument(
        "--compare",
        action=argparse.BooleanOptionalAction,
        help="Compare lenses on matched held-out folds",
    )
    quality.add_argument("--folds", type=int, help="Requested cross-validation folds")
    quality.add_argument(
        "--group-by",
        choices=("pose", "folder"),
        help="Keep similar poses or session folders together in folds and stability resamples",
    )
    quality.add_argument(
        "--guide",
        action=argparse.BooleanOptionalAction,
        help="Plan the next four target placements",
    )
    quality.add_argument(
        "--bootstrap",
        type=int,
        metavar="N",
        help="Number of resampled fits (10–10000), or 0 to skip",
    )
    quality.add_argument("--seed", type=int)
    quality.add_argument(
        "--region",
        nargs=4,
        type=float,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Working area fractions, from 0 to 1",
    )
    quality.add_argument(
        "--tolerance-px", type=float, help="Desired validation and stability limit"
    )


def _config(base, args):
    keys = (
        "mode",
        "model",
        "huber_px",
        "iterations",
        "refine",
        "recover_markers",
        "sensor_prior",
        "weighted",
        "deformation",
        "bow_sigma_mm",
        "spline_cells",
        "smoothing",
        "auto_filter",
        "folds",
        "group_by",
        "seed",
        "region",
        "tolerance_px",
    )
    overrides = {key: getattr(args, key) for key in keys if getattr(args, key) is not None}
    if args.bootstrap:
        overrides["samples"] = args.bootstrap
    if args.fix or args.free_all or (args.model and args.model != base.model):
        overrides["fixed"] = tuple(args.fix or ())
    result = replace(base, **overrides)
    if result.selects_model and (args.model or args.fix or args.free_all or args.sensor_prior):
        raise ValueError(
            f"{result.mode.title()} mode selects the lens. Use --mode professional to choose a model or fix terms."
        )
    if result.mode == "precision" and args.deformation:
        raise ValueError(
            "Precision compares target shapes. Use --mode professional to specify one."
        )
    return result.with_mode(result.mode)


def _run(args):
    if args.command in (None, "gui"):
        try:
            from .ui.window import launch
        except ModuleNotFoundError as error:
            if error.name != "PySide6":
                raise
            raise ValueError("Install desktop support with python -m pip install -e '.[gui]'.")
        return launch(
            getattr(args, "demo", False),
            getattr(args, "project", None),
            getattr(args, "mode", None),
        )
    if args.command == "demo":
        paths = generate(args.directory)
        print(f"Created {len(paths)} sample images in {args.directory}.")
        if args.with_validation:
            check = args.directory / "validation"
            paths = generate(check, validation=True)
            print(f"Created {len(paths)} synthetic check images in {check}.")
        return 0
    if args.command == "validate":
        ref = None
        if (
            args.span
            or args.distance_mm is not None
            or args.uncertainty_mm
            or args.tolerance_mm is not None
        ):
            if not args.span or args.distance_mm is None:
                raise ValueError("Provide --span ID1 ID2 and --distance-mm together.")
            ref = Reference(*args.span, args.distance_mm, args.uncertainty_mm, args.tolerance_mm)
        target = load_project(args.board_project)[0] if args.board_project else None
        data = validate(
            json.loads(args.camera.read_text(encoding="utf-8")),
            images_in(args.images),
            reference=ref,
            board=target,
        )
        for row in data["skipped"]:
            print(f"Skipping {row['image']} — {row['reason']}", file=sys.stderr)
        for row in data["views"]:
            print(f"{row['image']}   {row['rms_px']:.4f} px RMS")
            if row.get("possible_flex"):
                print("  Possible print flex or motion. Repeat this photo with a rigid target.")
        print(
            f"Validation {data['rms_px']:.4f} px RMS · Training {data['training_rms_px']:.4f} px RMS"
        )
        print(
            f"95% of validation corners within {data['p95_px']:.4f} px · "
            + ("using the fitted print shape" if data["frozen_shape"] else "assuming a flat print")
        )
        _area_counts("New photos", data["support"])
        if data["crossfit"]:
            print(
                f"Disjoint corners {data['crossfit']['rms_px']:.4f} px RMS · "
                f"{data['crossfit_views']}/{len(data['views'])} photos"
            )
            _area_counts("Separate corners", data["crossfit_support"])
        if data.get("refined"):
            print(f"Adaptive measurements {data['refined']['rms_px']:.4f} px RMS")
        print(f"Distinct held-out poses {data['independent_pose_groups']} of {len(data['views'])}")
        print("Validation points in corner regions", *data["support"]["corner_counts"])
        local = data["local_errors"]
        highest = local["highest"]
        if highest:
            print(
                f"Grid P95 above {local['tolerance_px']:g} px in {local['above_tolerance']} of "
                f"{data['support']['occupied']} observed cells · highest {highest['p95_px']:.4f} px "
                f"at row {highest['row']}, column {highest['column']} · n = {highest['points']}"
            )
        checks = data["assessment"]
        if checks["meets_checks"]:
            print(f"Observed quality checks passed at {checks['tolerance_px']:g} px.")
        for reason in checks["issues"]:
            print(f"Review · {reason}")
        if "geometry" in data:
            print(
                f"Measured span {data['geometry']['rms_mm']:.4f} mm RMS · {len(data['geometry']['checks'])} checks"
            )
        if args.output:
            write_json_report(args.output, data, (args.camera, args.board_project))
        return 0
    if args.command == "benchmark":
        result = benchmark(
            Scenario(
                args.trials,
                args.seed,
                args.noise_px,
                args.bow_mm,
                args.variation_mm,
                args.ripple_px,
                args.axis_difference_mm,
                args.twist_mm,
                args.include_selection,
            )
        )
        print(
            "Synthetic camera · medians over successful trials · weighted fits use known relative noise"
        )
        print(
            f"3D check · known {result['baseline_mm']} mm translation · reconstruction RMS at each depth"
        )
        for group in (result, result["flat_control"]):
            if group is None:
                continue
            print(f"{group['target_shape'].title()} board · angular mean / P95")
            for row in group["methods"]:
                score = "failed"
                if row["successful"]:
                    score = (
                        f"{row['ray_rms_px']:.4f} px RMS · "
                        f"{row['angular_mean_deg']:.5f}° / {row['angular_p95_deg']:.5f}° · "
                        f"corners {row['corner_angular_mean_deg']:.5f}° / {row['corner_angular_p95_deg']:.5f}°"
                    )
                    score += " · " + ", ".join(
                        f"{r['rms_mm']:.4f} mm at {r['depth_mm']} mm" for r in row["reconstruction"]
                    )
                print(f"{row['label']:28} {score} · {row['successful']}/{args.trials} fits")
        if args.output:
            write_json_report(args.output, result)
        return 0
    if args.command == "solve":
        import tempfile

        board, settings, paths, excluded, demo = load_project(args.project)
        if demo:
            with tempfile.TemporaryDirectory() as folder:
                return _solve(args, board, settings, generate(folder), excluded)
        return _solve(args, board, settings, paths, excluded)

    board = Board(
        args.kind,
        args.columns,
        args.rows,
        args.square_mm,
        args.marker_mm,
        args.dictionary,
        args.first_id,
        args.legacy,
    )
    if args.command == "board":
        if args.output.suffix.lower() != ".svg":
            raise ValueError("Use a .svg filename.")
        args.output.write_text(board.svg(), encoding="utf-8")
        w, h = board.size_mm
        print(f"{w:g} × {h:g} mm pattern plus margins. Print at 100% and measure the squares.")
        return 0
    return _solve(args, board, Settings(), images_in(args.images), set())


def _pixels(value):
    return "unavailable" if value is None else f"{value:.4f} px"


def _area_counts(name, area):
    total, over = area["points"], area["points_over_limit"]
    if total:
        print(
            f"{name} · working-area P95 {_pixels(area['p95_px'])} · "
            f"{total - over} of {total} points within {area['tolerance_px']:g} px · {over} above"
        )
    else:
        print(f"{name} · no measured points in the working area")


def _solve(args, board, settings, paths, excluded):
    settings = _config(settings, args)
    for path in args.output:
        if path.name.lower().endswith(".focal.json"):
            raise ValueError("Use a camera export filename separate from editable projects.")
        if path.suffix.lower() not in (".json", ".yml", ".yaml", ".npz", ".csv"):
            raise ValueError("Export to .json, .yml, .yaml, .csv or .npz.")
        if args.command == "solve" and path.resolve() == args.project.resolve():
            raise ValueError("Choose a different output file to preserve your project.")
        if path.resolve() in {p.resolve() for p in paths}:
            raise ValueError("Choose an output file separate from the source images.")
        if (
            settings.mode == "precision"
            or (settings.model in SPLINE_MODELS and not settings.selects_model)
        ) and path.suffix.lower() in (".yml", ".yaml"):
            raise ValueError(
                "Use JSON or NPZ for splines and Precision mode. Use --mode automatic for OpenCV YAML."
            )
    views = detect_files(
        [p for i, p in enumerate(paths) if i not in excluded], board, **settings.detection
    )
    if any(view.quality.get("retry_markers") for view in views):
        print(
            "Small markers detected. Try --recover-markers and inspect the recovered corners.",
            file=sys.stderr,
        )
    for view in views:
        if not view.usable:
            print(f"Skipping {view.path.name} — {view.problem}", file=sys.stderr)
        elif view.quality.get("recovered"):
            print(
                f"Recovered {view.path.name} · {view.quality['recovered']} · Inspect the detected corners."
            )
    fit = run_session(
        [v for v in views if v.usable],
        board,
        settings,
        guide=args.guide,
        stability=None if args.bootstrap is None else args.bootstrap > 0,
        compare=args.compare,
    )
    print(
        f"{fit.settings.mode.title()} · {fit.settings.model} · fixed {', '.join(fit.settings.fixed) or 'none'}"
    )
    print(f"{len(fit.views)} views · {len(fit.errors)} corners · {fit.rms:.4f} px RMS")
    if fit.settings.sensor_prior:
        print(
            "Sensor prior · prefers nearly square pixels and an optical center close to the image center"
        )
    largest = fit.diagnostics["errors"]["largest"]
    print(
        f"Median {np.median(fit.errors):.4f} px · 95% within {np.percentile(fit.errors, 95):.4f} px "
        f"· largest miss {largest['error_px']:.4f} px at corner {largest['corner_id']} in {largest['image']}"
    )
    _area_counts("Fitted photos", training_support(fit))
    for name, value in zip(fit.settings.names, fit.params):
        print(f"{name:>4}  {value:.9g}")
    if fit.settings.deformation == "quadratic":
        print(
            "Shared target shape · "
            + " · ".join(
                f"{name.replace('_', ' ')} {value:+.4f} mm"
                for name, value in zip(QUADRATIC_TERMS, fit.shared_bow_mm)
            )
        )
    elif fit.settings.deformation == "flexible":
        print(
            f"Estimated per-photo center bend {fit.bows_mm[:, 0].min():+.4f} to "
            f"{fit.bows_mm[:, 0].max():+.4f} mm · check on a separate rigid print"
        )
    elif fit.bows_mm is not None:
        print(f"Estimated target bow {fit.bows_mm.min():+.4f} to {fit.bows_mm.max():+.4f} mm")
    for name, data in fit.diagnostics.items():
        if name == "errors":
            for check in data.get("possible_flex", []):
                print(
                    f"Possible flex or motion · {check['image']} · same-photo corner RMS "
                    f"{check['rigid_rms_px']:.4f} → {check['flexible_rms_px']:.4f} px allowing flex"
                )
        if name in ("selection", "comparison"):
            if "corner_check" in data:
                for check in data["corner_check"]["methods"]:
                    scores = " / ".join(f"{v:.4f} px" for v in check.get("rms_px_by_half", []))
                    print(f"Same photos · {check['label']} · {scores or check.get('reason')}")
            if data.get("limited_coverage"):
                print(
                    f"Only {data['occupied_sensor_cells']}/96 sensor cells observed · skipped local splines"
                )
            elif data.get("sparse"):
                print(
                    f"Limited training points · tested {data['spline_cells']} spline intervals "
                    "and a simpler fisheye model"
                )
            for row in data["candidates"]:
                outcome = "Eligible" if row["eligible"] else "Rejected"
                if row["label"] == data["selected"]:
                    outcome = "Provisional" if data["review_required"] else "Suggested"
                parts = ["Cross-validation", row["label"], outcome]
                if "rms_px" in row:
                    parts.extend(
                        [
                            f"{row['rms_px']:.5f} px RMS",
                            f"corner shift {row['corner_shift_px']:.4f} px",
                            f"minimum corner coverage {row['min_corner_boxes']}/4 boxes",
                        ]
                    )
                if "reason" in row:
                    parts.append(row["reason"])
                if row.get("disjoint_rms_px") is not None:
                    parts.append(f"separate corners {row['disjoint_rms_px']:.5f} px RMS")
                print(" · ".join(parts))
            if data.get("review_required") and name == "comparison":
                print(f"Review · {data['review_reason']}", file=sys.stderr)
            for row in data.get("excluded", []):
                print(f"Filtered {row['image']} · {row['reason']}", file=sys.stderr)
        if name == "guide":
            for row in data["suggestions"]:
                added = row["added"][row["zone"]]
                message = (
                    f"{added} predicted {'point' if added == 1 else 'points'} in box"
                    if added
                    else "No predicted point in box. Try higher resolution."
                )
                print(
                    f"{row['target']} · tilt {row['tilt_deg']:.1f}° · roll {row['roll_deg']:.1f}° · "
                    f"depth {row['center_z_mm']:.0f} mm · {message}"
                )
        if name == "stability":
            print(
                f"Resampling · {len(fit.views)} photos in {data['groups']} groups · "
                f"largest group {max(data['group_sizes'])} · {data['missing_cells']} unavailable cells"
            )
            print(
                f"Stability · center {_pixels(data['center_median_px'])} · corners {_pixels(data['corners_median_px'])} · peak {data['peak_px']:.4f} px · {data['usable']}/{data['requested']} fits"
            )
        if name.endswith("_error"):
            print(f"{name} · {data}", file=sys.stderr)
    for warning in fit.warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    for path in args.output:
        export(path, fit)
        print(f"Wrote {path}")
    return 0


def main(argv=None):
    parser = _parser()
    try:
        return _run(parser.parse_args(argv))
    except (ValueError, OSError, cv.error, np.linalg.LinAlgError) as error:
        parser.exit(2, f"focalbench: {error}\n")
