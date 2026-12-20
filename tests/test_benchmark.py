"""Paired geometry and angular statistics for the seeded benchmark."""

from dataclasses import replace

import numpy as np

from focalbench.benchmark import DEPTHS_MM, Scenario, _observations, _reconstruct, benchmark
from focalbench.demo import K


def test_flat_control_keeps_the_same_noise_and_visible_corner_ids():
    scenario = Scenario(trials=1, bow_mm=2, variation_mm=0.4)
    _, noisy, control = _observations(scenario, np.random.default_rng(6), paired=True)
    _, clean, reference = _observations(
        replace(scenario, noise_px=0), np.random.default_rng(6), paired=True
    )
    for a, b, c, d in zip(noisy, control, clean, reference):
        np.testing.assert_array_equal(a.ids, b.ids)
        np.testing.assert_array_equal(a.information, b.information)
        # Subtracting pixels near 1000 px loses about 1e-13 px of precision.
        np.testing.assert_allclose(a.pixels - c.pixels, b.pixels - d.pixels, atol=1e-12, rtol=0)
        assert np.max(abs(a.pixels - b.pixels)) > 0.1


def test_angular_metrics_separate_deformation_from_a_flat_control():
    result = benchmark(Scenario(trials=2, noise_px=0, ripple_px=0, bow_mm=0.6, variation_mm=0))
    bent = result["methods"][0]
    flat = result["flat_control"]["methods"][0]
    assert bent["successful"] == flat["successful"] == 2
    for key in (
        "angular_mean_deg",
        "angular_p95_deg",
        "corner_angular_mean_deg",
        "corner_angular_p95_deg",
    ):
        assert bent[key] == np.median([t[key] for t in bent["trials"]])
        # With exact Brown geometry only the solver stopping tolerance remains.
        assert flat[key] < 1e-5 < bent[key]
    for z, control, distorted in zip(DEPTHS_MM, flat["reconstruction"], bent["reconstruction"]):
        assert control["depth_mm"] == distorted["depth_mm"] == z
        # The depth estimate amplifies small solver errors with distance.
        assert control["rms_mm"] < 1e-4 < distorted["rms_mm"]
        assert control["ray_gap_rms_mm"] < 1e-4


def test_intersecting_rays_can_reconstruct_the_wrong_depth(sample_fit, monkeypatch):
    def ideal(xyz, ripple):
        uv = xyz @ K.T
        return uv[:, :2] / uv[:, 2:]

    monkeypatch.setattr("focalbench.benchmark._pixels", ideal)
    p = np.r_[K[0, 0] * 1.01, K[1, 1] * 1.01, K[:2, 2], np.zeros(5)]
    biased = replace(sample_fit, params=p)
    for scene in _reconstruct(biased, 0, np.eye(3)):
        assert scene["points"] == 221
        # Parallel pinhole cameras with an identical focal bias still yield
        # intersecting rays, with exactly 1% depth error up to roundoff.
        assert scene["ray_gap_rms_mm"] < 1e-8
        for key in ("rms_mm", "p95_mm"):
            assert abs(scene[key] - scene["depth_mm"] * 0.01) < 1e-8


def test_selection_trials_include_known_shape_and_matching_flat_control():
    case = Scenario(
        trials=1,
        include_selection=True,
        axis_difference_mm=0.5,
        twist_mm=0.3,
        variation_mm=0,
        ripple_px=0,
        noise_px=0,
    )
    result = benchmark(case)
    assert result["baseline_mm"] == 100
    assert result["flat_control"]["scenario"]["twist_mm"] == 0
    for group in (result, result["flat_control"]):
        automatic, precision = group["methods"][-2:]
        assert automatic["label"] == "Automatic" and precision["label"] == "Precision"
        assert automatic["successful"] == precision["successful"] == 1
        assert precision["trials"][0]["selected"]
        if group["target_shape"] == "deformed":
            assert (
                precision["reconstruction"][-1]["rms_mm"]
                < automatic["reconstruction"][-1]["rms_mm"]
            )
