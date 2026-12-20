"""Compare two matched check_selection reports, or two directories of such reports."""

import argparse
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import median


def _load(path):
    paths = sorted(path.glob("*.json")) if path.is_dir() else [path]
    if not paths:
        raise ValueError(f"No scores in {path}.")
    reports = {}
    for source in paths:
        data = json.loads(source.read_text(encoding="utf-8"))
        camera = data["dataset"]
        if camera in reports:
            raise ValueError(f"Duplicate scores for {camera} in {path}.")
        reports[camera] = data
    methods = {r["method"] for r in reports.values()}
    if len(methods) != 1:
        raise ValueError(f"Mixed methods in {path}. Use one directory per method.")
    return methods.pop(), reports


def _sample(report):
    """Verify both fold and pooled scores from per-image RMS and corner counts."""
    test = []
    seen = set()
    grouped = report["split"] == "four grouped folds"
    if len(report["folds"]) != (4 if grouped else 1):
        raise ValueError("Missing or unexpected folds.")
    totals = {"rms_px": 0.0, "disjoint_rms_px": 0.0}
    count = 0
    for fold in report["folds"]:
        images = fold["per_image"]
        if not images or [v["image"] for v in images] != fold["held_out"]:
            raise ValueError("The held-out photos and per-image measurements differ.")
        shared = fold.get("shared_pose_group", [])
        if grouped and shared:
            raise ValueError("A grouped fold shares a training pose.")
        test.append(([(v["image"], v["corners"]) for v in images], shared))
        sums = dict.fromkeys(totals, 0.0)
        points = 0
        for v in images:
            if v["image"] in seen:
                raise ValueError(f"Repeated held-out photo {v['image']}.")
            seen.add(v["image"])
            n = v["corners"]
            if type(n) is not int or n <= 0:
                raise ValueError("Missing corners in a scored photo.")
            points += n
            for key in totals:
                if not 0 <= v[key] < float("inf"):
                    raise ValueError(f"Invalid per-image {key}.")
                sums[key] += n * v[key] ** 2
        count += points
        for key, value in sums.items():
            if not isclose(fold[key], sqrt(value / points), abs_tol=1e-12):
                raise ValueError(f"Inconsistent fold {key}.")
            totals[key] += value
    if grouped and len(seen) != report["views"]:
        raise ValueError("Each photo must be held out once across the four folds.")
    if not count or count != report["corners"]:
        raise ValueError("Pooled corner count differs from the per-image counts.")
    for key, value in totals.items():
        if not isclose(report[key], sqrt(value / count), abs_tol=1e-12):
            raise ValueError(f"Inconsistent pooled {key}.")
    if not isfinite(report["p95_px"]) or report["p95_px"] < 0:
        raise ValueError("Invalid P95.")
    return report["observations_sha256"], report["split"], report["views"], test


def compare(before, after, *, common=False):
    first, baseline = _load(before)
    second, candidate = _load(after)
    matched = sorted(baseline.keys() & candidate.keys())
    missing = sorted(baseline.keys() ^ candidate.keys())
    if not matched or (missing and not common):
        raise ValueError(f"Unmatched cameras ({', '.join(missing)}). Report failures separately.")
    unit = "camera set" if len(matched) == 1 else "camera sets"
    lines = [f"Compared {first} → {second} on {len(matched)} {unit}. All errors are in pixels."]
    if missing:
        for data, method in ((baseline, first), (candidate, second)):
            if absent := [name for name in missing if name not in data]:
                lines.append(
                    f"Missing {method} scores for {', '.join(absent)}. Excluded from pairs."
                )
    lines.extend(
        [
            "",
            "| Camera | Corners | RMS before | RMS after | P95 before | P95 after | Separate before | Separate after |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    metrics = {"rms_px": "Held-out RMS", "p95_px": "P95", "disjoint_rms_px": "Separate-corner RMS"}
    for camera in matched:
        a, b = baseline[camera], candidate[camera]
        if _sample(a) != _sample(b):
            raise ValueError(f"Different measurements, folds or check points for {camera}.")
        values = [r[k] for k in metrics for r in (a, b)]
        lines.append(
            f"| {camera} | {a['corners']} | " + " | ".join(f"{v:.4f}" for v in values) + " |"
        )
    for key, label in metrics.items():
        changes, gains = [], []
        for name in matched:
            previous = baseline[name][key]
            delta = candidate[name][key] - previous
            changes.append(0 if abs(delta) <= 1e-12 else delta)
            if previous > 0:
                gains.append(-100 * delta / previous)
        note = (
            f"{label} improved on {sum(c < 0 for c in changes)}, "
            f"tied on {changes.count(0)} and worsened on {sum(c > 0 for c in changes)}."
        )
        if len(gains) == len(changes):
            note += f" Median per-camera reduction was {median(gains):+.2f}%."
        lines.extend(["", note])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--common",
        action="store_true",
        help="List unmatched cameras and summarize only the remaining pairs.",
    )
    args = parser.parse_args()
    try:
        print(compare(args.before, args.after, common=args.common))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
