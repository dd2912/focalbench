"""Matched predictions use raw sensor pixels and never change either lens."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from focalbench import Board, calibrate
from focalbench.comparison import paired_validation, projection_difference
from focalbench.grid import cell_indices
from focalbench.poses import signature


def test_same_lens_has_zero_shift_and_changed_focal_length_moves_rays(simulate):
    k, d, views = simulate()
    fit = calibrate(views, Board())
    # Ground truth is independent of the fit. Inverse projection checks a 1e-4 px
    # round trip, so an aligned self-comparison must stay within that tolerance.
    a = replace(fit, params=np.r_[k[0, 0], k[1, 1], k[:2, 2], d])
    np.testing.assert_allclose(projection_difference(a, a), 0, atol=1e-4)
    b = replace(a, params=a.params.copy())
    b.params[:2] *= 1.02
    shift = projection_difference(a, b)
    assert shift.shape == (30, 40)
    assert shift[0, 0] > 5 and shift[0, 0] > shift[15, 20]
    with pytest.raises(ValueError, match="resolution"):
        projection_difference(a, replace(b, views=[replace(views[0], size=(900, 600))]))
    with pytest.raises(ValueError, match="target"):
        paired_validation(a, replace(b, board=Board(square_mm=28)), [])


def test_both_runs_use_identical_fresh_detections_and_current_region(monkeypatch, simulate):
    _, _, views = simulate()
    first = calibrate(views[:7], Board())
    second = calibrate(views[1:8], Board())
    first.diagnostics["excluded_signatures"] = [signature(views[8].ids, views[8].pixels)]
    second = replace(second, settings=replace(second.settings, region=(0, 0, 0.5, 1)))
    second.params[0] *= 1.1
    frozen = second.params.copy()
    # Same names in different folders must remain distinct. A genuinely reused
    # observation still counts as training even under a new name.
    incoming = [replace(v, path=Path(str(i)) / "photo.jpg") for i, v in enumerate(views)]
    calls = []

    def detect(*args, **kwargs):
        calls.append(args)
        return incoming

    monkeypatch.setattr("focalbench.comparison.detect_files", detect)
    result = paired_validation(first, second, [])
    assert len(calls) == 1
    np.testing.assert_array_equal(second.params, frozen)
    assert "validation" not in first.diagnostics and "validation" not in second.diagnostics
    for key in ("baseline", "current"):
        assert [r["source_index"] for r in result[key]["views"]] == [9, 10, 11]
    for method, prefix in (("paired", ""), ("separate", "crossfit_")):
        scores = result[method]
        # With noiseless observations, 0.001 px covers subpixel solver termination.
        assert scores["baseline"]["rms_px"] < 0.001
        assert scores["current"]["rms_px"] > 1.0
        errors = []
        for row in result["current"]["views"]:
            inside = cell_indices(row["measured_px"], second.size, second.settings.region) >= 0
            offsets = np.asarray(row[prefix + "residual_measured_minus_projected_px"])
            errors.extend(np.linalg.norm(offsets[inside], axis=1))
        assert scores["current"]["corners"] == len(errors)
        assert scores["current"]["rms_px"] == pytest.approx(np.sqrt(np.mean(np.square(errors))))
        assert scores["current"]["p95_px"] == pytest.approx(np.percentile(errors, 95))
        for photo in scores["photos"]:
            row = next(
                v for v in result["current"]["views"] if v["source_index"] == photo["source_index"]
            )
            assert row["measured_px"][photo["point_index"]][0] < 499.5
    incoming[:] = incoming[:9]
    with pytest.raises(ValueError, match="independent images"):
        paired_validation(first, second, [])


def test_unscorable_photo_or_split_is_never_counted_as_a_win(monkeypatch, simulate):
    from focalbench import validation

    _, _, views = simulate(noise=0.07)
    a = calibrate(views[:8], Board())
    b = calibrate(views[:9], Board())
    monkeypatch.setattr("focalbench.comparison.detect_files", lambda *args, **kw: views[9:])
    original = validation.fit_pose

    def fail_one_pose(obj, uv, params, *args, **kwargs):
        if params[0] == b.params[0] and uv is views[9].pixels:
            raise ValueError("Pose unavailable")
        return original(obj, uv, params, *args, **kwargs)

    monkeypatch.setattr(validation, "fit_pose", fail_one_pose)
    monkeypatch.setattr(validation, "disjoint_errors", lambda *args, **kwargs: None)
    result = paired_validation(a, b, [])
    assert result["current"]["skipped"][0]["reason"] == "Pose unavailable"
    assert result["separate"] is None
    assert len(result["paired"]["photos"]) == 2
    assert result["paired"]["baseline"]["corners"] == sum(len(v.ids) for v in views[10:])
