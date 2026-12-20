import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, Settings
from focalbench.cli import main
from focalbench.files import export, load_project, save_project


def test_calibration_exports_roundtrip(tmp_path, sample_fit):
    fit = sample_fit
    for suffix in (".json", ".yaml", ".csv", ".npz"):
        export(tmp_path / ("camera" + suffix), fit)
    report = json.loads((tmp_path / "camera.json").read_text())
    np.testing.assert_array_equal(report["camera_matrix"], fit.K)
    np.testing.assert_array_equal(report["distortion_coefficients"], fit.D)
    assert report["distortion_order"] == ["k1", "k2", "p1", "p2", "k3"]
    assert report["views"][0]["image"] == fit.views[0].path.name
    assert "focalbench-camera-v1" == report["format"]
    assert report["rms_px"] == fit.rms
    store = cv.FileStorage(str(tmp_path / "camera.yaml"), cv.FILE_STORAGE_READ)
    assert store.isOpened()
    np.testing.assert_allclose(store.getNode("camera_matrix").mat(), fit.K)
    np.testing.assert_allclose(store.getNode("distortion_coefficients").mat().ravel(), fit.D)
    assert store.getNode("model").string() == "pinhole"
    store.release()
    with (tmp_path / "camera.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(fit.errors)
    assert float(rows[0]["du_px"]) == fit.residuals[0][0, 0]
    with np.load(tmp_path / "camera.npz") as maps:
        mx, my = fit.maps()
        np.testing.assert_array_equal(maps["map_x"], mx)
        np.testing.assert_array_equal(maps["map_y"], my)


def test_project_is_relative_and_reruns_with_exclusions(tmp_path, sample_fit):
    project = tmp_path / "a.focal.json"
    settings = Settings(fixed=("k3",), huber_px=0.75)
    save_project(project, Board(), settings, sample_fit.views, {1, 3})
    assert all(not Path(p).is_absolute() for p in json.loads(project.read_text())["images"])
    board, config, paths, excluded, demo = load_project(project)
    assert board == Board() and config == settings
    assert paths == [v.path for v in sample_fit.views]
    assert excluded == {1, 3} and not demo
    report = tmp_path / "rerun.json"
    assert main(["solve", str(project), "-o", str(report)]) == 0
    data = json.loads(report.read_text())
    assert len(data["views"]) == 10
    assert data["views"][1]["image"] == "frame_03.jpg"
    assert data["distortion_coefficients"][-1] == 0


def test_sample_project_does_not_save_temporary_paths(tmp_path, sample_fit):
    project = tmp_path / "sample.focal.json"
    save_project(project, Board(), Settings(), sample_fit.views, {4}, demo=True)
    assert load_project(project)[2:] == ([], {4}, True)
    assert "frame_" not in project.read_text()


def test_cli_import_and_target(tmp_path, samples, capsys):
    svg = tmp_path / "target.svg"
    assert main(["board", str(svg)]) == 0
    assert "250mm" in svg.read_text()
    report, yaml = tmp_path / "r.json", tmp_path / "k.yml"
    bad = tmp_path / "broken.JPG"
    bad.write_text("invalid image")
    assert (
        main(["calibrate", str(samples[0].parent), str(bad), "-o", str(report), "-o", str(yaml)])
        == 0
    )
    assert json.loads(report.read_text())["rms_px"] < 0.25
    assert yaml.read_text().startswith("%YAML")
    assert "Skipping broken.JPG" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        main(["calibrate", str(samples[0]), "-o", str(report)])
    assert exc.value.code == 2


def test_invalid_project_and_unsupported_export_fail_cleanly(tmp_path, sample_fit):
    file = tmp_path / "report.json"
    export(file, sample_fit)
    with pytest.raises(ValueError, match="project"):
        load_project(file)
    with pytest.raises(ValueError):
        export(tmp_path / "frame.png", sample_fit)
    assert not (tmp_path / "frame.png").exists()
