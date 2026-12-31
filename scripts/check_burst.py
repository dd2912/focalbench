"""Compare the final and strongest qualifying exposures at identical sample poses."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from focalbench import Board, Settings, calibrate
from focalbench.benchmark import _ray_errors
from focalbench.board import read_image
from focalbench.capture import SteadyBurst, check_frame, inspect_frame
from focalbench.comparison import paired_validation
from focalbench.demo import generate


def exposure(image, profile, level, index):
    if profile == "horizontal":
        return cv.blur(image, (int(3 * level + 1), 1))
    blurred = cv.GaussianBlur(image, (0, 0), float(level)) if level else image
    if profile == "noisy":
        rng = np.random.default_rng(3 * index + level)
        blurred = np.clip(blurred + rng.normal(0, 6, image.shape), 0, 255).astype(np.uint8)
    return blurred


def compare(profile, training, checks):
    board, cfg = Board(), Settings(fixed=("k3",))
    last, strongest = [], []
    for i, path in enumerate(training):
        image = read_image(path)
        target = previous = inspect_frame(image, board, cfg).view
        burst = SteadyBurst()
        # Rotate the order so that each blur level is last at four poses.
        for level in np.roll([0, 1, 2], i % 3):
            frame = inspect_frame(exposure(image, profile, level, i), board, cfg)
            frame.view.path = path
            for saved in (last, strongest):
                _, reason = check_frame(frame, board, saved, previous, goal=target)
                if reason:
                    raise ValueError(f"{profile} · {path.name} · {reason}")
            best = burst.offer(frame)
            previous = frame.view
        last.append(frame.view)
        strongest.append(best.view)
    a, b = (calibrate(views, board, cfg) for views in (last, strongest))
    result = paired_validation(a, b, checks)
    print(f"{profile} · {len(training)} poses · errors in pixels")
    for name, fit in (("baseline", a), ("current", b)):
        scores = result["paired"][name]
        truth = _ray_errors(fit, ripple=0)
        print(
            f"  {name} · fit {fit.rms:.5f} · held out {scores['rms_px']:.5f} · "
            f"P95 {scores['p95_px']:.5f} · separate {result['separate'][name]['rms_px']:.5f} · "
            f"known rays {truth['ray_rms_px']:.5f}"
        )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="focalbench-burst-") as folder:
        training = generate(folder)
        checks = generate(Path(folder) / "validation", validation=True)
        for profile in ("gaussian", "horizontal", "noisy"):
            compare(profile, training, checks)
