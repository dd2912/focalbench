"""Exercise installed command workflows and JSON interchange without a desktop."""

import json

import numpy as np
import pytest

from focalbench import Board, Settings
from focalbench.cli import main
from focalbench.files import load_project, save_project


def test_automatic_workflow_and_external_distance(samples, tmp_path, capsys):
    path = tmp_path / "camera.json"
    check = tmp_path / "validation.json"
    assert (
        main(
            [
                "calibrate",
                *map(str, samples[:9]),
                "--mode",
                "automatic",
                "--bootstrap",
                "10",
                "--seed",
                "5",
                "--iterations",
                "800",
                "-o",
                str(path),
            ]
        )
        == 0
    )
    data = json.loads(path.read_text())
    assert "Fitted photos · working-area P95" in capsys.readouterr().out
    details = data["diagnostics"]
    assert details["guide"]["suggestions"]
    assert details["selection"]["folds"] == 4
    assert details["stability"]["requested"] == 10
    assert not details["assessment"]["meets_checks"]
    assert data["settings"]["seed"] == 5
    span = np.linalg.norm(np.diff(Board().points([9, 29]), axis=0))
    assert (
        main(
            [
                "validate",
                str(path),
                *map(str, samples[9:]),
                "--span",
                "9",
                "29",
                "--distance-mm",
                str(span),
                "--tolerance-mm",
                "1",
                "-o",
                str(check),
            ]
        )
        == 0
    )
    out = json.loads(check.read_text())
    printed = capsys.readouterr().out
    for name, key in (("New photos", "support"), ("Separate corners", "crossfit_support")):
        area = out[key]
        n, over = area["points"], area["points_over_limit"]
        assert f"{name} · working-area P95" in printed
        assert f"{n - over} of {n} points within 0.5 px · {over} above" in printed
    assert out["geometry"]["within_tolerance"]
    assert out["geometry"]["rms_mm"] < 0.2
    assert out["crossfit_local_errors"]["highest"]["points"] > 0
    assert out["crossfit_support"]["points"] == out["corners"]
    with pytest.raises(SystemExit):
        main(["validate", str(path), str(samples[-1]), "--span", "9", "29"])


def test_spline_project_and_synthetic_benchmark(sample_fit, tmp_path, capsys):
    cfg = Settings(
        model="spline",
        mode="research",
        refine=True,
        weighted=True,
        deformation="shared",
        spline_cells=4,
        seed=3,
        region=(0.12, 0.08, 0.88, 0.95),
    )
    project = tmp_path / "session.focal.json"
    save_project(project, Board(), cfg, sample_fit.views, set())
    assert load_project(project)[1] == cfg
    camera = tmp_path / "profile.json"
    assert main(["solve", str(project), "--no-guide", "--no-compare", "-o", str(camera)]) == 0
    data = json.loads(camera.read_text())
    assert data["spline"]["min_determinant"] > 0
    assert data["bow_mm"] is not None
    assert "original_px" in data["views"][0]
    assert "gradient_information" in data["views"][0]
    synthetic = tmp_path / "trials.json"
    assert main(["benchmark", "--trials", "1", "--seed", "91", "-o", str(synthetic)]) == 0
    sim = json.loads(synthetic.read_text())
    assert sim["scenario"]["seed"] == 91
    assert len(sim["methods"]) == 5
    output = capsys.readouterr().out
    assert "Flat board" in output and "Deformed board" in output and "°" in output
    assert "mm at 1400 mm" in output
    assert sim["flat_control"]["scenario"]["bow_mm"] == 0
    assert sim["flat_control"]["scenario"]["variation_mm"] == 0
    for group in (sim, sim["flat_control"]):
        for row in group["methods"]:
            assert row["angular_mean_deg"] > 0
            assert row["angular_p95_deg"] == row["trials"][0]["angular_p95_deg"]
            assert row["corner_angular_p95_deg"] > 0
    assert all(row["successful"] == 1 for row in sim["methods"])


def test_reject_unsafe_or_ambiguous_requests(tmp_path, samples):
    path = tmp_path / "camera.json"
    base = ["calibrate", str(samples[0].parent), "-o", str(path)]
    for args in (
        ["--mode", "automatic", "--model", "spline"],
        ["--mode", "precision", "--fix", "k3"],
        ["--mode", "precision", "--deformation", "flat"],
        ["--mode", "precision", "-o", str(tmp_path / "bad.yaml")],
        ["--bootstrap", "2"],
        ["--model", "spline", "-o", str(tmp_path / "bad.yaml")],
        ["--region", "0.3", "0.2", "0.1", "0.8"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(base + args)
        assert exc.value.code == 2 and not path.exists()
    with pytest.raises(SystemExit):
        main(["calibrate", str(samples[0]), "-o", str(samples[0])])


def test_report_exports_protect_editable_projects(sample_fit, tmp_path):
    from focalbench.files import export, write_json_report

    project = tmp_path / "session.focal.json"
    save_project(project, Board(), sample_fit.settings, sample_fit.views, set())
    original = project.read_bytes()
    with pytest.raises(ValueError, match="separate"):
        write_json_report(project, {"result": 1})
    with pytest.raises(ValueError, match="separate"):
        export(project, sample_fit)
    assert project.read_bytes() == original


def test_precision_keeps_full_export_and_prints_error_locations(samples, tmp_path, capsys):
    path = tmp_path / "camera.json"
    assert (
        main(
            [
                "calibrate",
                *map(str, samples[:5]),
                "--mode",
                "precision",
                "--bootstrap",
                "0",
                "--no-guide",
                "-o",
                str(path),
            ]
        )
        == 0
    )
    data = json.loads(path.read_text())
    details = data["diagnostics"]
    assert data["settings"]["mode"] == "precision"
    assert details["selection"]["sparse"]
    assert details["selection"]["spline_cells"] < 6
    assert details["selection"]["views"] == 5
    assert any(c["fixed"] == ["k3", "k4"] for c in details["selection"]["candidates"])
    assert details["errors"]["largest"]["error_px"] == data["max_px"]
    assert data["median_px"] <= data["p95_px"] <= data["max_px"]
    assert not details["assessment"]["meets_checks"]
    output = capsys.readouterr().out
    assert "95% within" in output and details["errors"]["largest"]["image"] in output
