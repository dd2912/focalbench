"""Run the real widgets with Qt's offscreen platform. No camera or display needed."""

import os
import time
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QLabel,
    QLineEdit,
    QListView,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTreeView,
)

from focalbench import Board, Settings
from focalbench.ui import window as gui
from focalbench.ui.dialogs import BoardDialog, ModelDialog, PrintSizeDialog
from focalbench.ui.errors import GapDiagram
from focalbench.ui.window import Window, application


def test_linux_keyboard_data_is_ready_before_qt_starts(monkeypatch, tmp_path):
    # Offscreen Qt never creates a Wayland keyboard, so check the construction boundary.
    monkeypatch.setattr(gui.sys, "platform", "linux")
    monkeypatch.setattr(gui.sys, "base_prefix", str(tmp_path / "conda"))
    monkeypatch.setattr(os, "environ", {"QT_QPA_PLATFORM": "wayland"})
    root = tmp_path / "xkb"
    (root / "rules").mkdir(parents=True)
    (root / "rules/evdev").touch()
    (root / "symbols").mkdir()
    monkeypatch.setattr(gui, "_SYSTEM_XKB_ROOTS", (tmp_path / "missing", root))

    def create_app(_argv):
        assert os.environ["XKB_CONFIG_ROOT"] == str(root)
        assert os.environ["QT_QPA_PLATFORM"] == "wayland"
        return Mock()

    constructor = Mock(side_effect=create_app)
    constructor.instance.return_value = None
    monkeypatch.setattr(gui, "QApplication", constructor)
    application()
    constructor.assert_called_once()


@pytest.mark.parametrize("case", ["custom", "base", "missing", "non-linux"])
def test_keyboard_fallback_leaves_other_setups_alone(monkeypatch, tmp_path, case):
    monkeypatch.setattr(gui.sys, "platform", "darwin" if case == "non-linux" else "linux")
    monkeypatch.setattr(gui.sys, "base_prefix", str(tmp_path))
    monkeypatch.setattr(os, "environ", {})
    root = tmp_path / "system"
    (root / "rules").mkdir(parents=True)
    (root / "rules/evdev").touch()
    if case != "missing":
        (root / "symbols").mkdir()
    monkeypatch.setattr(gui, "_SYSTEM_XKB_ROOTS", (root,))
    if case == "custom":
        monkeypatch.setenv("XKB_CONFIG_ROOT", str(tmp_path / "custom"))
    if case == "base":
        rules = tmp_path / "share/X11/xkb/rules"
        rules.mkdir(parents=True)
        (rules / "evdev").touch()

    before = os.environ.get("XKB_CONFIG_ROOT")
    gui._configure_xkb()
    assert os.environ.get("XKB_CONFIG_ROOT") == before


@pytest.fixture
def desktop(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = application()
    window = Window()
    errors = []
    window.error = errors.append
    window.resize(1180, 750)
    window.show()
    app.processEvents()

    def wait():
        deadline = time.monotonic() + 30
        while window.job and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert window.job is None
        assert not errors

    yield app, window, wait
    window.close()
    wait()


def test_file_picker_text_contrast_on_dark_desktops(desktop, tmp_path, monkeypatch):
    def luminance(color):
        r, g, b = (
            c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in color.getRgbF()[:3]
        )
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    app, window, _ = desktop
    # Let Qt save its last directory and dialog geometry in the test directory.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    original = app.palette()
    dark = QPalette(original)
    dark.setColor(QPalette.Base, QColor("#111113"))
    dark.setColor(QPalette.AlternateBase, QColor("#202328"))
    dark.setColor(QPalette.Text, QColor("#efefef"))
    app.setPalette(dark)
    picker = QFileDialog(window)
    try:
        picker.setOption(QFileDialog.DontUseNativeDialog)
        picker.setDirectory(str(tmp_path))
        picker.show()
        app.processEvents()
        field = picker.findChild(QLineEdit, "fileNameEdit")
        for widget in (
            picker.findChild(QListView, "listView"),
            picker.findChild(QTreeView, "treeView"),
            picker.findChild(QListView, "sidebar"),
            field,
            field.completer().popup(),
        ):
            widget.ensurePolished()
            palette = widget.palette()
            for group in (QPalette.Active, QPalette.Inactive):
                for text, background in (
                    (QPalette.Text, QPalette.Base),
                    (QPalette.Text, QPalette.AlternateBase),
                    (QPalette.HighlightedText, QPalette.Highlight),
                ):
                    levels = [luminance(palette.color(group, role)) for role in (text, background)]
                    contrast = (max(levels) + 0.05) / (min(levels) + 0.05)
                    assert contrast >= 4.5, (widget.objectName(), group, background, contrast)
    finally:
        picker.reject()
        app.setPalette(original)


def test_image_selection_charts_exclusions_and_export(desktop, samples, tmp_path, monkeypatch):
    app, window, wait = desktop
    assert not window.solve.isEnabled()
    window.import_paths(samples)
    wait()
    assert window.solve.isEnabled() and window.fit is None
    window.solve.click()
    wait()
    assert window.output.isEnabled()
    assert window.fit.rms < 0.25
    panel = window.workspace
    chart = panel.diagnostics.chart
    panel.grab()
    assert len(chart.hits) == 12
    point = chart.hits[4][0].center().toPoint()
    QTest.mouseClick(chart, Qt.LeftButton, pos=point)
    assert window.sidebar.table.currentRow() == 4
    assert panel.scene.scene.index == panel.image.canvas.index == 4
    for i in range(panel.diagnostics.tabs.count()):
        panel.diagnostics.tabs.setCurrentIndex(i)
        app.processEvents()
        assert not panel.diagnostics.grab().isNull()
    for choice in panel.image.views.values():
        assert choice.isVisible()
        choice.click()
        app.processEvents()
        assert not panel.image.canvas.image.isNull()
    panel.scene.mode.setCurrentIndex(0)
    panel.scene.grab()
    assert len(panel.scene.scene.targets) == 12

    window.sidebar.table.item(4, 0).setCheckState(Qt.Unchecked)
    assert not window.output.isEnabled() and window.fit is None
    assert panel.image.canvas.layers == {"Corners"}
    window.run_calibration()
    wait()
    assert len(window.fit.views) == 11
    window.select_fit(4)
    assert window.sidebar.table.currentRow() == 5
    saved = tmp_path / "my.focal.json"
    with monkeypatch.context() as patch:
        patch.setattr(
            "focalbench.ui.window.QFileDialog.getSaveFileName", lambda *_: (str(saved), "")
        )
        window.save()
    window.new()
    assert not window.views and not window.output.isEnabled()
    window.open_path(saved)
    wait()
    assert len(window.fit.views) == 11
    assert window.exclusions() == {4}
    with monkeypatch.context() as patch:
        patch.setattr(
            "focalbench.ui.window.QFileDialog.getSaveFileName",
            lambda *_: (str(tmp_path / "out.png"), ""),
        )
        window.export_file("png")
    assert (tmp_path / "out.png").is_file()


def test_cancel_does_not_replace_active_selection(desktop, samples):
    _, window, wait = desktop
    window.import_paths(samples[:4])
    wait()
    window.sample()
    window.cancel_job()
    wait()
    assert not window.is_demo
    assert len(window.views) == 4 and window.badge.text() == "Canceled"
    window.sidebar.check_all(False)
    assert not window.solve.isEnabled()
    window.sidebar.check_all(True)
    assert window.solve.isEnabled()
    window.remove_image()
    assert len(window.views) == 3


def test_photo_check_links_cells_and_prevents_invalid_fits(desktop, samples):
    app, window, wait = desktop
    window.import_paths(samples[:6])
    wait()
    panel = window.workspace
    grid = panel.coverage.map
    check = panel.check
    assert grid.isVisible() and check.isVisible()
    assert grid.grid.sum() == sum(len(v.ids) for v in window.views)
    grid.grab()
    cell = next(c for c, rows in grid.owners.items() if 0 not in rows)
    row = grid.owners[cell][0]
    i, j = divmod(int(cell), 12)
    point = grid.area.topLeft() + QPointF(
        (j + 0.5) * grid.area.width() / 12, (i + 0.5) * grid.area.height() / 8
    )
    QTest.mouseClick(grid, Qt.LeftButton, pos=point.toPoint())
    assert window.sidebar.table.currentRow() == row
    assert grid.highlight is window.views[row]
    window.sidebar.table.item(0, 0).setCheckState(Qt.Unchecked)
    assert grid.grid.sum() == sum(len(v.ids) for v in window.views[1:])
    window.views[-1] = replace(window.views[-1], size=(340, 220))
    window.invalidate()
    assert not window.solve.isEnabled() and grid.size_px is None
    check.action.click()
    app.processEvents()
    assert window.exclusions() == {0, 5} and window.solve.isEnabled()
    for i in (2, 3, 4):
        window.views[i] = replace(window.views[1], path=window.views[i].path)
    window.invalidate()
    assert not window.solve.isEnabled()
    assert "Repeated" in check.message.text()
    window.sidebar.check_all(False)
    assert grid.size_px is None and not grid.grid.any()


def test_quality_actions_link_uncertainty_to_the_nearest_guide_pose(desktop, samples):
    from focalbench.guidance import project_board
    from focalbench.quality import pixel_grid

    app, window, wait = desktop
    window.configure(Settings(region=(0.05, 0.1, 0.92, 0.86)))
    window.import_paths(samples)
    wait()
    window.workspace.check.action.click()
    wait()
    fit = window.fit
    actions = window.sidebar.quality
    review = window.review
    assert actions.isVisible() and not window.workspace.check.isVisible()
    assert "guide" not in fit.diagnostics
    actions.shift.click()
    assert review.tabs.currentIndex() == 1 and review.choice.currentIndex() == 0
    window.inspect_page()
    panel = window.workspace.diagnostics
    panel.tabs.setCurrentIndex(4)
    assert panel.uncertainty.isVisible()
    panel.uncertainty.click()
    assert review.tabs.currentIndex() == 1 and review.choice.currentIndex() == 1
    app.processEvents()
    assert review.canvas.field.shape == (30, 40)
    peak = np.nanargmax(review.canvas.field)
    target = pixel_grid(fit.size, fit.settings.region)[peak]
    review.weakest.click()
    wait()
    assert window.fit is fit and review.tabs.currentIndex() == 0
    requested, closest = review.canvas.focused
    np.testing.assert_allclose(requested, target)
    distances = []
    for shot in fit.diagnostics["guide"]["suggestions"]:
        mesh = project_board(fit.board, fit.size, np.array(shot["pose"]), fit)
        distances.append(np.linalg.norm(mesh[1:-1, 1:-1] - target, axis=2).min())
    assert review.choice.currentIndex() == np.argmin(distances)
    assert np.linalg.norm(closest - target) == pytest.approx(min(distances))
    assert "nearest" in review.detail.text()
    review.tabs.setCurrentIndex(2)
    app.processEvents()
    review.canvas.grab()
    QTest.mouseClick(review.canvas, Qt.LeftButton, pos=review.canvas.rect_px.center().toPoint())
    assert review.tabs.currentIndex() == 0 and review.canvas.focused is not None
    window.inspect_page()
    actions.checks.click()
    assert review.tabs.currentIndex() == 4
    window.invalidate()
    assert review.canvas.samples is None and not actions.isVisible()


def test_settings_validate_and_match_models(desktop):
    app, window, _ = desktop
    target = BoardDialog(window, Board())
    assert target.value() == Board() and target.apply.isEnabled()
    target.marker.setValue(26.0)
    assert not target.apply.isEnabled()
    target.kind.setCurrentIndex(1)
    assert target.apply.isEnabled() and target.value().kind == "checkerboard"
    lens = ModelDialog(window, Settings())
    lens.model.setCurrentIndex(lens.model.findData("fisheye"))
    lens.coefficients["k4"].setChecked(False)
    lens.coefficients["p1"].setChecked(False)
    assert lens.value() == Settings("fisheye", ("k4",))
    lens.sensor_prior.setChecked(True)
    assert lens.value().sensor_prior
    lens.mode.setCurrentIndex(lens.mode.findData("automatic"))
    assert not lens.value().sensor_prior
    lens.show()
    app.processEvents()
    lens.mode.setCurrentIndex(lens.mode.findData("professional"))
    for model in ("rational", "stereographic"):
        lens.model.setCurrentIndex(lens.model.findData(model))
        app.processEvents()
        for toggle in lens.coefficients.values():
            if toggle.isVisible():
                assert toggle.height() >= toggle.sizeHint().height()
        assert lens.sensor_prior.isVisible()
    lens.close()


def test_print_size_check_explains_scale_and_requires_agreement(desktop, monkeypatch):
    app, window, _ = desktop
    target = BoardDialog(window, Board())
    target.show()

    def enter_measurements(dialog):
        dialog.show()
        app.processEvents()
        assert not dialog.use.isEnabled()
        dialog.width_mm.setValue(216)
        assert not dialog.use.isEnabled()
        dialog.height_mm.setValue(150)
        assert not dialog.use.isEnabled() and "reprint" in dialog.message.text()
        dialog.height_mm.setValue(144)
        app.processEvents()
        assert "4.17% too long" in dialog.message.text()
        assert "16.8 mm" in dialog.message.text()
        assert dialog.use.isEnabled() and not dialog.grab().isNull()
        assert dialog.message.heightForWidth(dialog.message.width()) <= dialog.message.height()
        dialog.use.click()
        return dialog.result()

    monkeypatch.setattr(PrintSizeDialog, "exec", enter_measurements)
    target.measure.click()
    assert target.value() == Board().measured(216, 144, 0.5)
    assert window.board == Board()
    target.reject()
    assert window.board == Board()
    large = PrintSizeDialog(window, Board("checkerboard", 10, 7, 25))
    large.width_mm.setValue(260)
    large.height_mm.setValue(182)
    assert "too short" in large.message.text() and large.measured.square_mm == 26
    assert "marker" not in large.message.text()


def test_retry_small_markers_keeps_exclusions_and_cycles_recovered_photos(
    desktop, samples, monkeypatch
):
    _, window, wait = desktop
    detect_files = gui.detect_files

    def tiny_boards(paths, board, progress, **kwargs):
        views = detect_files(paths, board, progress, **kwargs)
        for i in [1, 3]:
            if kwargs.get("recover_markers"):
                views[i].quality["recovered"] = "Small markers"
            else:
                views[i].quality["retry_markers"] = True
                views[i].problem = "Only 4 corners found."
        return views

    monkeypatch.setattr(gui, "detect_files", tiny_boards)
    window.import_paths(samples[:4])
    wait()
    sidebar = window.sidebar
    sidebar.table.item(0, 0).setCheckState(Qt.Unchecked)
    assert window.exclusions() == {0}
    assert sidebar.recovery.isVisible() and sidebar.recovery.text() == "Retry small markers (2)"
    sidebar.recovery.click()
    wait()
    assert window.settings.recover_markers and window.exclusions() == {0}
    assert sidebar.recovery.text() == "Review recovered photos (2)"
    sidebar.table.selectRow(0)
    for expected in [1, 3, 1]:
        sidebar.recovery.click()
        assert sidebar.table.currentRow() == expected
        assert window.workspace.image.canvas.layers == {"Corners"}
        assert window.exclusions() == {0}
        canvas = window.workspace.image.canvas
        assert not canvas.grab().isNull()
        assert canvas.zoom >= 1
        origin = canvas.origin()
        pixels = (canvas.view.pixels + 0.5) * canvas.scale() + [origin.x(), origin.y()]
        assert (pixels >= 0).all() and (pixels < [canvas.width(), canvas.height()]).all()
        assert "Review recovered" in window.workspace.check.message.text()
    window.configure(replace(window.settings, recover_markers=False))
    wait()
    assert sidebar.recovery.text() == "Retry small markers (2)"
    assert window.exclusions() == {0}


def test_independent_validation_does_not_replace_active_fit(desktop, samples, monkeypatch):
    app, window, wait = desktop
    window.import_paths(samples[:9])
    wait()
    assert not window.validation_action.isEnabled()
    window.run_calibration()
    wait()
    assert window.validation_action.isEnabled()
    fit = window.fit
    results = []

    def inspect_dialog(dialog):
        results.append(dialog.result)
        assert not dialog.grab().isNull()

    monkeypatch.setattr(
        "focalbench.ui.window.QFileDialog.getOpenFileNames",
        lambda *_: (list(map(str, samples[9:])), ""),
    )
    monkeypatch.setattr("focalbench.ui.window.ValidationDialog.exec", inspect_dialog)
    window.validation_action.trigger()
    wait()
    assert window.fit is fit and len(window.views) == 9
    assert len(results[0]["views"]) == 3 and results[0]["rms_px"] < 0.25
    assert window.review.outcome == results[0]["assessment"] == fit.diagnostics["assessment"]
    assert window.review.status.toolTip().splitlines() == results[0]["assessment"]["issues"]
    assert "New photos" in window.sidebar.quality.validation.text()
    window.sidebar.quality.validation.click()
    assert window.review.tabs.currentIndex() == 2
    assert window.review.choice.currentIndex() == 3
    window.inspect_page()
    window.show_review()
    window.review.tabs.setCurrentIndex(2)
    window.review.choice.setCurrentIndex(2)
    assert window.review.canvas.observations.sum() == results[0]["corners"]
    assert window.review.values[-1][1].text() == str(
        results[0]["local_errors"]["highest"]["points"]
    )
    window.review.show_error_map()
    assert window.review.choice.currentIndex() == 3
    assert window.review.canvas.observations.sum() == results[0]["crossfit"]["corners"]
    assert "Separate" in window.review.canvas.legend
    assert window.review.report.isVisible()
    assert window.badge.text() == "Needs review"
    assert window.badge.objectName() == "warning"
    window.explain_errors()
    app.processEvents()
    bars = window.review.guide.findChildren(QProgressBar, "withinLimit")
    assert len(bars) == 3
    for bar, data in zip(
        bars,
        (window.review.canvas.train, results[0]["support"], results[0]["crossfit_support"]),
    ):
        assert bar.maximum() == data["points"]
        assert bar.value() == data["points"] - data["points_over_limit"]
    actions = {b.text(): b for b in window.review.guide.findChildren(QPushButton)}
    actions["See error map"].click()
    assert window.review.choice.currentIndex() == 2
    window.explain_errors()
    actions["See separate corners"].click()
    assert window.review.choice.currentIndex() == 3
    app.processEvents()
    canvas = window.review.canvas
    assert len(canvas.targets) == results[0]["crossfit_support"]["occupied"]
    opened = []

    def inspect_cell(photo):
        photo.show()
        app.processEvents()
        opened.append(
            (photo.canvas.view.path, photo.canvas.focus_point, photo.method.currentIndex())
        )
        photo.close()

    monkeypatch.setattr("focalbench.ui.review.ValidationPhoto.exec", inspect_cell)
    (i, j), (_, view, point) = next(iter(canvas.targets.items()))
    rect = canvas.rect_px
    pos = rect.topLeft() + QPointF((j + 0.5) * rect.width() / 12, (i + 0.5) * rect.height() / 8)
    QTest.mouseClick(canvas, Qt.LeftButton, pos=pos.toPoint())
    assert opened == [(samples[9 + view], point, 1)]
    assert window.review.action.text() == "Inspect highest P95 cell"
    window.review.action.click()
    i, j = np.unravel_index(np.nanargmax(canvas.field), canvas.field.shape)
    _, view, point = canvas.targets[i, j]
    assert opened[-1] == (samples[9 + view], point, 1)
    assert window.fit is fit


def test_sample_checks_new_poses_without_a_file_dialog_and_preserves_fit(desktop, monkeypatch):
    app, window, wait = desktop
    reports = []
    monkeypatch.setattr(
        QFileDialog, "getOpenFileNames", lambda *_: pytest.fail("Unexpected file chooser")
    )
    monkeypatch.setattr(
        "focalbench.ui.window.ValidationDialog.exec",
        lambda dialog: reports.append((dialog.windowTitle(), dialog.result)),
    )
    window.sample()
    wait()
    fit = window.fit
    assert window.is_demo and len(fit.views) == 12
    window.workspace.summary.explain.click()
    app.processEvents()
    guide = window.review.guide
    assert window.review.validate.text() == "Test sample photos"
    button = next(
        b for b in guide.findChildren(QPushButton) if b.text() == window.review.validate.text()
    )
    button.click()
    wait()
    title, check = reports[0]
    assert "synthetic" in title and check["synthetic_sample"]
    assert window.fit is fit and len(window.views) == 12
    assert len(check["views"]) == check["independent_pose_groups"] == 8
    assert not check["skipped"]
    assert all(check["support"]["corner_counts"])
    assert all(check["crossfit_support"]["corner_counts"])
    # A subpixel tolerance allows for JPEG and corner localization differences.
    assert check["rms_px"] < 0.25 and check["crossfit"]["rms_px"] < 0.4
    assert not check["assessment"]["meets_checks"]  # training lacks corner coverage
    paths = list(window.validation_paths)
    assert all(path.is_file() for path in paths)
    assert not set(paths).intersection(v.path for v in window.views)
    window.review.report.click()
    assert reports[1][1] is check
    # A tight limit exercises the direct link even on a different detector build.
    fit.settings = replace(fit.settings, tolerance_px=0.01)
    window.review.display(fit)
    opened = []
    monkeypatch.setattr(
        window.review,
        "inspect_cell",
        lambda index, point, separate: opened.append((index, point, separate)),
    )
    next(b for b in guide.findChildren(QPushButton) if b.text() == "Inspect flagged area").click()
    ((index, point, separate),) = opened
    assert separate
    area = check["crossfit_support"]
    highest = np.nanargmax([area["p95_px"], *area["corner_p95_px"]])
    misses = []
    for i, row in enumerate(check["views"]):
        errors = np.linalg.norm(row["crossfit_residual_measured_minus_projected_px"], axis=1)
        for j, (x, y) in enumerate((np.asarray(row["measured_px"]) + 0.5) / fit.size):
            if [
                True,
                x < 0.1 and y < 0.1,
                x >= 0.9 and y < 0.1,
                x < 0.1 and y >= 0.9,
                x >= 0.9 and y >= 0.9,
            ][highest]:
                misses.append((errors[j], i, j))
    assert (index, point) == max(misses)[1:]
    window.new()
    assert not window.validation_paths and window.validation_dir is None
    assert window.review.validate.text() == "Validate photos…"


def test_error_guide_navigates_to_actual_corner_and_keeps_exclusions(desktop, samples):
    app, window, wait = desktop
    window.resize(980, 650)
    window.configure(Settings(mode="precision", samples=10, spline_cells=3, folds=3))
    window.import_paths(samples)
    wait()
    window.sidebar.table.item(0, 0).setCheckState(Qt.Unchecked)
    window.solve.click()
    wait()
    fit, panel = window.fit, window.workspace
    assert fit.settings.mode == "precision"
    assert fit.diagnostics["selection"]["selected"]
    assert panel.summary.metrics[2].text() == f"{np.percentile(fit.errors, 95):.3f} px"
    assert panel.summary.metrics[3].text() == f"{fit.errors.max():.3f} px"
    worst = fit.diagnostics["errors"]["largest"]
    panel.summary.explain.click()
    app.processEvents()
    guide = window.review.guide
    assert guide.isVisible() and guide.verticalScrollBar().value() == 0
    assert guide.horizontalScrollBar().maximum() == 0
    labels = "\n".join(w.text() for w in guide.findChildren(QLabel))
    assert worst["image"] in labels and "Root mean square" in labels
    assert "95% within" in labels and "Next step" in labels
    picker = next(
        c
        for c in guide.findChildren(QComboBox)
        if c.accessibleName().startswith("Choose an example")
    )
    diagram = guide.findChild(GapDiagram)
    for option, percentile in [(1, 95), (2, 50)]:
        picker.setCurrentIndex(option)
        app.processEvents()
        # A percentile interpolates adjacent values. The inspection must open
        # the nearest actual measured corner with its original signed vector.
        target = np.percentile(fit.errors, percentile)
        flat = int(np.argmin(abs(fit.errors - target)))
        expected = np.vstack(fit.residuals)[flat]
        np.testing.assert_array_equal(diagram.delta, expected)
        assert diagram.isVisible() and not diagram.grab().isNull()
        next(
            b for b in guide.findChildren(QPushButton) if b.text() == "Inspect this corner"
        ).click()
        app.processEvents()
        canvas = panel.image.canvas
        assert canvas.focus_point is not None and "Residuals" in canvas.layers
        np.testing.assert_array_equal(canvas.offsets[canvas.focus_point], expected)
        panel.summary.explain.click()
        app.processEvents()
    picker.setCurrentIndex(0)
    next(b for b in guide.findChildren(QPushButton) if b.text() == "Inspect largest miss").click()
    app.processEvents()
    canvas = panel.image.canvas
    assert panel.isVisible() and "Residuals" in canvas.layers
    assert canvas.view.path.name == worst["image"]
    assert window.sidebar.table.currentRow() == worst["view_index"] + 1
    assert canvas.focus_point == worst["point_index"] and canvas.zoom > 1
    assert "Double-click to reset" in panel.image.caption.text()
    assert int(canvas.view.ids[canvas.focus_point]) == worst["corner_id"]
    origin = canvas.origin()
    center = (np.array(worst["measured_px"]) + 0.5) * canvas.scale() + [origin.x(), origin.y()]
    # The pixel-to-screen transform puts the selected pixel at the exact center.
    np.testing.assert_allclose(center, [canvas.width() / 2, canvas.height() / 2], atol=1e-8, rtol=0)
    QTest.mouseDClick(canvas, Qt.LeftButton)
    assert canvas.zoom == 1 and canvas.focus_point is None
    assert "RMS" in panel.image.caption.text()
    panel.diagnostics.tabs.setCurrentIndex(1)
    panel.diagnostics.by_area.click()
    app.processEvents()
    assert panel.diagnostics.chart.by_area
    assert not panel.diagnostics.chart.grab().isNull()
    assert len(panel.diagnostics.chart.hits) == len(fit.diagnostics["errors"]["pose_means_12x8"])
    assert 0 not in window.sidebar.checked() and window.fit is fit


def test_explanations_use_the_selected_area_for_the_limit_and_photo_action(
    desktop, sample_fit, monkeypatch
):
    from focalbench.grid import cell_indices

    app, window, _ = desktop
    region = (0.3, 0.35, 0.7, 0.65)
    residuals = []
    hits = []
    for i, view in enumerate(sample_fit.views):
        inside = cell_indices(view.pixels, sample_fit.size, region) >= 0
        # The largest miss overall is outside the area. Every crossing
        # inside is within the limit, including ones exactly on the limit.
        residuals.append(np.column_stack((np.where(inside, 0.5, 5.0), np.zeros(len(inside)))))
        hits.extend((i, int(j)) for j in np.flatnonzero(inside))
    fit = replace(
        sample_fit, settings=replace(sample_fit.settings, region=region), residuals=residuals
    )
    window.review.display(fit)
    guide = window.review.guide
    bar = guide.findChild(QProgressBar, "withinLimit")
    assert bar.value() == bar.maximum() == len(hits)
    assert not any(b.text() == "Inspect worst in area" for b in guide.findChildren(QPushButton))
    for i, j in hits:
        residuals[i][j, 0] = 0.8
    residuals[i][j, 0] = 1.5
    window.review.display(fit)
    app.processEvents()
    assert guide.findChild(QProgressBar, "withinLimit").value() == 0
    inspect = next(
        b for b in guide.findChildren(QPushButton) if b.text() == "Inspect worst in area"
    )
    clicked = []
    monkeypatch.setattr(window, "inspect_residuals", lambda *args: clicked.append(args))
    inspect.click()
    assert clicked == [hits[-1]]


def test_inspect_fitted_corner_opens_its_miss_even_with_a_larger_one_elsewhere(
    desktop, sample_fit, monkeypatch
):
    app, window, _ = desktop
    # One point in the top left, plus a larger isolated miss in the center.
    # Both are below 5% of observations, so only the top-left P95 fails.
    residuals = [np.zeros_like(v.pixels) for v in sample_fit.views]
    views = [replace(v, pixels=np.full_like(v.pixels, 300.0)) for v in sample_fit.views]
    views[0].pixels[1] = [5.0, 5.0]
    residuals[0][1] = [0.8, 0.0]
    residuals[1][0] = [0.0, 5.0]
    fit = replace(sample_fit, views=views, residuals=residuals)
    window.review.display(fit)
    app.processEvents()
    guide = window.review.guide
    assert any(
        "top left P95 is 0.8000 px (1 point)" in w.text() for w in guide.findChildren(QLabel)
    )
    clicked = []
    monkeypatch.setattr(window, "inspect_residuals", lambda *args: clicked.append(args))
    next(b for b in guide.findChildren(QPushButton) if b.text() == "Inspect worst in area").click()
    assert clicked == [(0, 1)]


def test_flex_review_opens_flagged_photos_in_severity_order_after_exclusions(desktop, samples):
    app, window, wait = desktop
    window.resize(980, 650)
    window.detect_set(Board(), Settings(), samples, {0, 3}, auto=True)
    wait()
    fit = window.fit
    # Inject the advisory only. The numerical test covers actual deformed boards.
    fit.diagnostics["errors"]["possible_flex"] = [
        {
            "image": fit.views[i].path.name,
            "view_index": i,
            "rigid_rms_px": rms,
            "flexible_rms_px": 0.25,
        }
        for i, rms in [(0, 1.3), (3, 2.5)]
    ]
    window.review.display(fit)
    window.explain_errors()
    app.processEvents()
    guide = window.review.guide
    choice = guide.findChild(QComboBox)
    inspect = next(b for b in guide.findChildren(QPushButton) if b.text() == "Inspect photo")
    assert choice.count() == 2 and guide.horizontalScrollBar().maximum() == 0
    for index, original in enumerate([5, 1]):
        choice.setCurrentIndex(index)
        assert choice.toolTip() == f"Photo {original + 1}  ·  {samples[original].name}"
        inspect.click()
        app.processEvents()
        image = window.workspace.image.canvas
        assert "Residuals" in image.layers and image.view.path == samples[original]
        assert image.focus_point is None and image.zoom == 1
        assert window.fit is fit and window.exclusions() == {0, 3}
        window.explain_errors()


def test_validation_photo_shows_both_predictions_and_skips_reused_photo(
    desktop, samples, monkeypatch
):
    from focalbench.files import report
    from focalbench.ui.dialogs import ValidationDialog
    from focalbench.ui.image import ValidationPhoto
    from focalbench.validation import validate

    app, window, wait = desktop
    window.configure(Settings(deformation="quadratic"))
    window.import_paths(samples[:9])
    wait()
    window.run_calibration()
    wait()
    assert window.flat_action.isEnabled()
    fit = window.fit
    tabs = window.workspace.diagnostics.tabs
    tabs.setCurrentIndex(7)
    app.processEvents()
    assert not window.workspace.diagnostics.chart.grab().isNull()
    assert len(window.workspace.diagnostics.chart.hits) == 600
    window.validation_paths = [samples[1], *samples[9:]]
    data = validate(report(fit), window.validation_paths, board=fit.board)
    assert not data["frozen_shape"]
    dialog = ValidationDialog(window, data)
    dialog.show()
    app.processEvents()
    assert dialog.inspect.isEnabled()
    dialog.photos.selectRow(3)
    assert not dialog.inspect.isEnabled()
    dialog.photos.selectRow(0)
    inspected = []

    def inspect(photo):
        photo.show()
        app.processEvents()
        inspected.append(photo.canvas.view.path)
        assert photo.scale.auto.isChecked()
        photo.scale.value.setValue(10)
        for index, key in enumerate(("rms_px", "crossfit_rms_px")):
            photo.method.setCurrentIndex(index)
            assert photo.canvas.magnification == 10
            distances = np.linalg.norm(photo.canvas.offsets, axis=1)
            assert photo.canvas.focus_point == np.argmax(distances)
            assert np.sqrt(np.mean(distances**2)) == pytest.approx(data["views"][0][key])
            assert not photo.grab().isNull()
        photo.accept()

    monkeypatch.setattr(ValidationPhoto, "exec", inspect)
    dialog.inspect.click()
    assert inspected == [samples[9]] and window.fit is fit
    dialog.close()
    window.invalidate()
    assert not window.validation_paths and not window.flat_action.isEnabled()


def _until(app, condition):
    deadline = time.monotonic() + 20
    while not condition() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert condition()


def test_workflow_modes_quality_and_invalidating_results(desktop, samples):
    from dataclasses import replace

    app, window, wait = desktop
    window.configure(replace(window.settings, samples=10))
    assert window.mode.currentData() == "automatic"
    window.import_paths(samples)
    wait()
    window.run_calibration()
    wait()
    assert {"guide", "selection", "stability"} <= window.fit.diagnostics.keys()
    window.quality_button.click()
    assert window.pages.currentWidget() is window.review
    review = window.review
    for index in range(review.tabs.count()):
        review.tabs.setCurrentIndex(index)
        app.processEvents()
        assert not review.grab().isNull()
    review.tabs.setCurrentIndex(0)
    review.choice.setCurrentIndex(1)
    assert review.canvas.overlay is not None
    review.overlay.setChecked(False)
    assert review.canvas.overlay is None
    review.tabs.setCurrentIndex(1)
    assert review.canvas.field.shape == (30, 40)
    window.mode.setCurrentIndex(window.mode.findData("research"))
    assert window.fit is None and not window.quality_button.isEnabled()
    assert review.fit is None and window.pages.currentWidget() is window.workspace
    assert review.canvas.field is None and review.comparison.chosen is None
    assert review.comparison.models.rowCount() == 0 and not review.comparison.use.isEnabled()
    settings = replace(
        window.settings,
        model="spline",
        spline_cells=4,
        deformation="shared",
        weighted=True,
        refine=True,
    )
    window.configure(settings)
    wait()
    assert all(v.raw_pixels is not None for v in window.views)
    window.run_calibration()
    wait()
    assert "comparison" in window.fit.diagnostics
    assert any(
        c["model"] == "stereographic" for c in window.fit.diagnostics["comparison"]["candidates"]
    )
    assert window.fit.bows_mm is not None and window.fit.spline is not None
    assert not window.yaml_action.isEnabled()
    for i in (7, 8):
        tabs = window.workspace.diagnostics.tabs
        assert tabs.isTabVisible(i)
        tabs.setCurrentIndex(i)
        app.processEvents()
        assert not window.workspace.diagnostics.grab().isNull()
        assert window.workspace.diagnostics.chart.hits
    for name in ("Refinement", "Corner weights"):
        image = window.workspace.image
        assert image.overlays[name].isVisible()
        image.overlays[name].click()
        app.processEvents()
        assert not image.grab().isNull()
    window.show_review()
    review.tabs.setCurrentIndex(3)
    assert review.comparison.bench.isVisible()
    window.fit_choice({"model": "pinhole", "fixed": ["k3"]})
    wait()
    assert window.settings.mode == "professional"
    assert window.fit.spline is None and window.fit.settings.fixed == ("k3",)


def test_reference_options_and_benchmark_render(desktop, monkeypatch):
    from focalbench.ui.benchmark import BenchmarkDialog, BenchmarkResults
    from focalbench.ui.dialogs import ReferenceDialog

    app, window, wait = desktop
    check = ReferenceDialog(window, Board())
    assert not check.apply.isEnabled()
    check.distance.setValue(190.123)
    assert check.apply.isEnabled()
    check.first.setValue(check.second.value())
    assert not check.apply.isEnabled()
    check.reject()
    out = []

    def options(dialog):
        dialog.trials.setValue(1)
        return 1

    def results(dialog):
        out.append(dialog.result)
        dialog.show()
        app.processEvents()
        tabs = dialog.findChild(QTabWidget)
        assert tabs.count() == 4
        for i in range(tabs.count()):
            tabs.setCurrentIndex(i)
            app.processEvents()
            assert not dialog.grab().isNull()
        assert any("Gap measures" in w.text() for w in dialog.findChildren(QLabel))
        dialog.accept()

    monkeypatch.setattr(BenchmarkDialog, "exec", options)
    monkeypatch.setattr(BenchmarkResults, "exec", results)
    window.benchmark()
    wait()
    assert out[0]["scenario"]["trials"] == 1 and window.fit is None


@pytest.mark.parametrize("package", ["FLATPAK_ID", "APPIMAGE", None])
def test_capture_uses_pictures_only_for_packaged_launches(desktop, monkeypatch, tmp_path, package):
    from focalbench.ui import capture

    app, window, _ = desktop
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FLATPAK_ID", raising=False)
    monkeypatch.delenv("APPIMAGE", raising=False)
    pictures = tmp_path / "Pictures"
    if package == "FLATPAK_ID":
        (pictures / "FocalBench").mkdir(parents=True)
    monkeypatch.setattr(capture.QStandardPaths, "writableLocation", lambda _: str(pictures))
    if package:
        monkeypatch.setenv(package, "FocalBench")
    dialog = capture.CaptureDialog(window)
    expected = pictures / "FocalBench" if package else tmp_path / "captures"
    assert dialog.destination.parent == expected
    assert not dialog.destination.exists()
    assert app.desktopFileName() == "io.github.dd2912.FocalBench"


def test_flatpak_keeps_captures_in_app_data_without_pictures(tmp_path, monkeypatch):
    from focalbench.ui import capture

    paths = capture.QStandardPaths
    locations = {paths.PicturesLocation: tmp_path / "Pictures", paths.AppDataLocation: tmp_path}
    monkeypatch.setattr(paths, "writableLocation", lambda location: str(locations[location]))
    monkeypatch.setenv("FLATPAK_ID", "io.github.dd2912.FocalBench")
    assert capture._capture_folder() == tmp_path / "captures"


def test_replay_capture_and_replanning(desktop, samples, tmp_path):
    from focalbench.ui.capture import CaptureDialog

    app, window, _ = desktop
    dialog = CaptureDialog(window)
    dialog.destination = tmp_path / "snapshots"
    dialog.show()
    try:
        dialog.open_source(samples)
        assert not dialog.auto.isEnabled()
        for i in range(4):
            _until(app, lambda: dialog.next.isEnabled() and dialog.planner is None)
            assert dialog.snap.isEnabled()
            assert dialog.coverage.grid.sum() == sum(len(v.ids) for v in dialog.new_views)
            assert dialog.coverage.highlight is dialog.reading.view
            dialog.snap.click()
            assert len(dialog.saved) == i + 1 and not dialog.snap.isEnabled()
            assert dialog.coverage.grid.sum() == sum(len(v.ids) for v in dialog.new_views)
            if i < 3:
                dialog.next.click()
        _until(app, lambda: dialog.planner is None)
        assert dialog.shots and dialog.plan_fit and dialog.preview.overlay is not None
        goal = dialog.goal
        assert dialog.image_size == dialog.plan_fit.size and dialog.size().isValid()
        dialog.outline.setChecked(False)
        assert dialog.preview.overlay is None
        np.testing.assert_array_equal(dialog.goal.pixels, goal.pixels)
        dialog.outline.setChecked(True)
        assert dialog.preview.overlay is not None
        assert not dialog.grab().isNull()
        assert len(list(dialog.destination.glob("*.png"))) == 4
    finally:
        dialog.accept()
        _until(app, lambda: dialog.source is None and dialog.planner is None)
    assert dialog.result() == 1 and not dialog.isVisible()


@pytest.fixture
def planned_corner():
    from pathlib import Path
    from runpy import run_path

    from focalbench.guidance import plan_views

    simulation = run_path(str(Path(__file__).parents[1] / "scripts" / "check_guidance.py"))
    fit, k, d = simulation["setup"]((640, 480), 1, (0, 0, 0, 0, 0))
    shots = sorted(plan_views(fit, attempts=64)["suggestions"], key=lambda s: s["zone"])
    _, frame = next(simulation["render_poses"](fit, k, d, shots))
    return fit, shots, frame


def test_replay_updates_outline_when_retargeted_without_corner_prompts(
    desktop, tmp_path, planned_corner
):
    import cv2 as cv

    from focalbench.ui.capture import CaptureDialog

    app, window, _ = desktop
    fit, shots, frame = planned_corner
    shifted = cv.warpAffine(frame.image, np.float32([[1, 0, 9], [0, 1, 10]]), fit.size)
    paths = [tmp_path / "empty.png", tmp_path / "filled.png"]
    for path, image in zip(paths, (shifted, frame.image)):
        assert cv.imwrite(str(path), image)
    dialog = CaptureDialog(window)
    dialog.plan_fit, dialog.shots = fit, shots
    dialog.populate()
    dialog.show()
    try:
        dialog.open_source(paths)
        _until(app, lambda: dialog.next.isEnabled())
        assert not dialog.preview.mirrored and not dialog.mirror.isVisible()
        assert "Top left" in dialog.target.text()
        assert "box" not in dialog.message.text().lower()
        assert "box" not in dialog.pose.text().lower()
        assert "box" not in dialog.badge.text().lower()
        assert dialog.snap.isEnabled() and not dialog.auto.isEnabled()
        dialog.next.click()
        _until(app, lambda: dialog.next.isEnabled())
        assert "box" not in dialog.badge.text().lower()
        first = dialog.preview.overlay.copy()
        assert not dialog.grab().isNull()
        dialog.zones[1].click()
        assert "Top right" in dialog.target.text() and not np.allclose(
            dialog.preview.overlay, first
        )
        dialog.zones[0].click()
        np.testing.assert_allclose(dialog.preview.overlay, first)
        assert not dialog.saved
        dialog.start.click()
        _until(app, lambda: dialog.source is None)
        assert dialog.preview.mirrored and dialog.mirror.isVisible()
        assert "Top right" in dialog.target.text()
    finally:
        dialog.reject()
        _until(app, lambda: dialog.source is None)


def test_mirrored_live_view_flips_guide_and_directions_but_preserves_save(
    desktop, tmp_path, monkeypatch, planned_corner
):
    import cv2 as cv
    from PySide6.QtGui import QImage

    from focalbench.ui.capture import CaptureDialog

    app, window, _ = desktop
    fit, shots, frame = planned_corner
    # Translate far enough to trigger the preview direction hint.
    shifted = cv.warpAffine(frame.image, np.float32([[1, 0, 42], [0, 1, 10]]), fit.size)
    image = cv.cvtColor(shifted, cv.COLOR_GRAY2BGR)
    image[-65:-10, 18:70] = (0, 0, 255)  # Red patch on the camera's left.
    original = image.copy()
    device = Mock()
    device.read.return_value = (True, image)
    device.isOpened.return_value = True
    monkeypatch.setattr("focalbench.ui.capture.cv.VideoCapture", Mock(return_value=device))
    dialog = CaptureDialog(window)
    dialog.destination = tmp_path
    dialog.plan_fit, dialog.shots = fit, shots
    dialog.populate()
    dialog.show()

    def rendered():
        app.processEvents()
        photo = dialog.preview.grab().toImage().convertToFormat(QImage.Format_RGBA8888)
        pixels = np.frombuffer(photo.constBits(), np.uint8).reshape(photo.height(), -1, 4)
        return pixels[:, :, :3].copy()

    try:
        dialog.start.click()
        _until(app, lambda: dialog.snap.isEnabled())
        assert dialog.mirror.isChecked() and dialog.preview.mirrored
        assert "Top right" in dialog.target.text() and "Roll -" in dialog.pose.text()
        assert "Top right in the preview is top left" in dialog.orientation.text()
        assert "right" in dialog.message.text() and "px right" in dialog.adjustment.text()
        goal = dialog.goal
        mirrored = rendered()
        dialog.mirror.click()
        assert not dialog.preview.mirrored and dialog.goal is goal
        assert "matches saved photos" in dialog.orientation.text()
        assert "Top left" in dialog.target.text() and "Roll -" not in dialog.pose.text()
        assert "left" in dialog.message.text() and "px left" in dialog.adjustment.text()
        direct = rendered()
        # Compare the composited preview, including printed markers, dots and outline.
        # Antialiasing and fractional device scaling can round edge pixels differently.
        assert np.mean(np.abs(mirrored[:, ::-1].astype(float) - direct)) < 2.0
        red = (mirrored[:, :, 0] > 240) & (mirrored[:, :, 1] < 5)
        assert red.any() and np.nonzero(red)[1].min() > mirrored.shape[1] / 2
        dialog.mirror.click()
        dialog.snap.click()
        assert len(dialog.saved) == 1
        np.testing.assert_array_equal(cv.imread(str(dialog.saved[0])), original)
        np.testing.assert_array_equal(image, original)
        dialog.mirror.click()
    finally:
        dialog.reject()
        _until(app, lambda: dialog.source is None)
    reopened = CaptureDialog(window)
    assert not reopened.mirror.isChecked() and not reopened.preview.mirrored
    reopened.reject()


def test_replay_edge_view_is_manual_and_does_not_fill_the_box(desktop, tmp_path, planned_corner):
    import cv2 as cv

    from focalbench.ui.capture import CaptureDialog

    app, window, _ = desktop
    fit, shots, frame = planned_corner
    shifted = cv.warpAffine(frame.image, np.float32([[1, 0, 9], [0, 1, 10]]), fit.size)
    path = tmp_path / "shifted.png"
    assert cv.imwrite(str(path), shifted)
    dialog = CaptureDialog(window)
    dialog.destination = tmp_path / "saved"
    dialog.plan_fit = fit
    dialog.shots = [dict(shots[0], added=[0] * 4)]
    dialog.populate()
    dialog.show()
    try:
        dialog.open_source([path])
        _until(app, lambda: dialog.next.isEnabled())
        assert dialog.snap.text() == "Save frame"
        assert "box" not in dialog.badge.text().lower()
        assert not dialog.coverage.mirrored
        _, reason = dialog.feedback(dialog.reading, dialog.reading.view)
        assert reason and not dialog.saved
        dialog.snap.click()
        assert len(dialog.saved) == 1 and dialog.coverage.boxes[0] == 0
        assert dialog.coverage.grid.sum() > 0
    finally:
        dialog.reject()
        _until(app, lambda: dialog.source is None)


@pytest.mark.parametrize("predicted", [True, False])
def test_auto_save_accepts_aligned_views_without_a_measured_corner(
    desktop, tmp_path, planned_corner, predicted
):
    import cv2 as cv

    from focalbench.capture import inspect_frame
    from focalbench.ui.capture import CaptureDialog

    _, window, _ = desktop
    fit, shots, frame = planned_corner
    # Shift inside the pose tolerance while taking the last crossing out of the 10% box.
    shifted = cv.warpAffine(frame.image, np.float32([[1, 0, 9], [0, 1, 10]]), fit.size)
    data = inspect_frame(cv.cvtColor(shifted, cv.COLOR_GRAY2BGR), fit.board, fit.settings)
    dialog = CaptureDialog(window)
    dialog.destination = tmp_path
    dialog.source = Mock(paths=None)
    dialog.source.isInterruptionRequested.return_value = False
    dialog.auto.setChecked(True)
    dialog.plan_fit = fit
    dialog.shots = [shots[0] if predicted else dict(shots[0], added=[0] * 4)]
    dialog.populate()
    try:
        for _ in range(3):
            dialog.receive(data, "Live")
        assert "box" not in dialog.message.text().lower()
        assert not dialog.saved and dialog.burst.count == 2
        dialog.receive(replace(data, sharpness=1), "Live")
        assert dialog.burst.count == 0 and not dialog.saved
        for _ in range(3):
            dialog.receive(data, "Live")
        assert len(dialog.saved) == 1 and dialog.coverage.boxes[0] == 0
    finally:
        dialog.source = None
        dialog.reject()


def test_capture_pause_uses_saved_coverage_and_never_validates_the_fit(desktop, sample_fit):
    from focalbench.capture import inspect_frame
    from focalbench.ui.capture import CaptureDialog

    _, window, _ = desktop
    dialog = CaptureDialog(window)
    # Broad, balanced coverage suffices even with zero hits in the extreme corners.
    frame = sample_fit.views[-1]
    cells = np.arange(96).reshape(8, 12)[1:-1].ravel()
    points = (np.column_stack((cells % 12, cells // 12)) + 0.5) * frame.size / [12, 8]
    dialog.new_views = [replace(frame, ids=cells, pixels=points, raw_pixels=None)] * 11
    dialog.update_coverage()
    assert not dialog.goal_met
    dialog.new_views.append(dialog.new_views[0])
    dialog.update_coverage()
    assert dialog.goal_met and not dialog.coverage.boxes.any()
    dialog.auto.setChecked(True)
    dialog.pause.setChecked(True)
    # The very next live frame must pause auto-save even without a target in view.
    source = Mock(paths=None)
    source.isInterruptionRequested.return_value = False
    dialog.source = source
    image = np.zeros((*frame.size[::-1], 3), dtype=np.uint8)
    dialog.receive(inspect_frame(image, window.board, window.settings), "Live")
    source.next_frame.set.assert_called_once()
    dialog.source = None
    assert not dialog.auto.isChecked() and "paused" in dialog.tally.text()
    assert window.fit is None
    dialog.reject()


def test_capture_uses_selected_pose_only_when_opened_from_quality(desktop, monkeypatch):
    from focalbench.ui.capture import CaptureDialog

    _, window, _ = desktop
    window.pages.setCurrentWidget(window.review)
    with gui.QSignalBlocker(window.review.choice):
        window.review.choice.clear()
        window.review.choice.addItems(["Top left", "Bottom right"])
        window.review.choice.setCurrentIndex(1)
    opened = []

    def inspect(dialog):
        opened.append(dialog.preferred)
        dialog.reject()
        return 0

    monkeypatch.setattr(CaptureDialog, "exec", inspect)
    window.capture()
    window.review.capture.click()
    window.capture()
    assert opened == [None, 1, None]


def test_live_guide_saves_off_outline_with_space_and_confirms_once(desktop, tmp_path, monkeypatch):
    import cv2 as cv

    from focalbench.ui import capture

    app, window, _ = desktop
    window.board = Board(columns=11, rows=9, square_mm=25, marker_mm=16)
    pattern = window.board.render(32)
    image = np.full((480, 640), 240, np.uint8)
    image[45:333, 45:397] = pattern
    image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
    device = Mock()
    device.read.return_value = (True, image)
    monkeypatch.setattr(capture.cv, "VideoCapture", Mock(return_value=device))
    monkeypatch.setattr(capture, "monotonic", lambda: 1.0)
    dialog = capture.CaptureDialog(window)
    dialog.destination = tmp_path
    dialog.show()
    try:
        dialog.start.click()
        _until(app, lambda: dialog.snap.isEnabled())
        assert dialog.preview.overlay is not None and dialog.coverage.isVisible()
        assert not dialog.auto.isChecked()
        assert len(dialog.reading.view.ids) == 80
        assert "Move" in dialog.message.text()
        dialog.start.setFocus()
        QTest.keyClick(dialog, Qt.Key_Space)
        _until(app, lambda: len(dialog.saved) == 1)
        assert dialog.badge.text() == "Saved"
        assert not dialog.snap.isEnabled()
        np.testing.assert_array_equal(cv.imread(str(dialog.saved[0])), image)
        monkeypatch.setattr(capture, "monotonic", lambda: 2.0)
        _until(app, lambda: "already saved" in dialog.message.text())
        QTest.keyClick(dialog, Qt.Key_Space)
        assert len(dialog.saved) == 1 and dialog.source
    finally:
        dialog.reject()
        _until(app, lambda: dialog.source is None)


def test_device_capture_is_opt_in_and_auto_save_is_duplicate_safe(desktop, tmp_path, monkeypatch):
    import cv2 as cv
    import numpy as np

    from focalbench.guidance import guide_target, starter
    from focalbench.ui.capture import CaptureDialog

    app, window, _ = desktop
    board, size = Board(), (640, 480)
    mesh, _ = guide_target(board, size, starter(board, size, 0), None)
    pattern = board.render(80)
    h, w = pattern.shape
    transform = cv.getPerspectiveTransform(
        np.float32([[0, 0], [w, 0], [w, h], [0, h]]),
        np.float32([mesh[0, 0], mesh[0, -1], mesh[-1, -1], mesh[-1, 0]]),
    )
    image = cv.cvtColor(
        cv.warpPerspective(pattern, transform, size, borderValue=255), cv.COLOR_GRAY2BGR
    )
    device = Mock()
    device.read.return_value = (True, image)
    device.isOpened.return_value = True
    open_camera = Mock(return_value=device)
    monkeypatch.setattr("focalbench.ui.capture.cv.VideoCapture", open_camera)
    dialog = CaptureDialog(window)
    dialog.destination = tmp_path
    dialog.show()
    open_camera.assert_not_called()
    try:
        dialog.auto.setChecked(True)
        dialog.start.click()
        _until(app, lambda: len(dialog.saved) == 1)
        _until(app, lambda: "already saved" in dialog.message.text())
        assert len(dialog.saved) == 1
        np.testing.assert_array_equal(cv.imread(str(dialog.saved[0])), image)
        dialog.start.click()
        _until(app, lambda: dialog.source is None)
        assert dialog.coverage.highlight is None
        assert dialog.coverage.occupied > 0
        device.release.assert_called_once()
        device.isOpened.return_value = False
        dialog.start.click()
        _until(app, lambda: dialog.source is None)
        assert "unavailable" in dialog.message.text().lower()
        assert device.release.call_count == 2
    finally:
        dialog.reject()
        _until(app, lambda: dialog.source is None)


def test_guide_matches_printed_charuco_dictionary_and_orientation(desktop):
    import cv2 as cv
    import numpy as np
    from PySide6.QtGui import QImage, QPainter

    from focalbench import detect
    from focalbench.guidance import board_mesh
    from focalbench.ui.review import draw_target

    board = Board(dictionary="4X4_100", first_id=18, legacy=True)
    # Render through the actual desktop painter and re-detect independently.
    pitch, margin = 64, 36
    w, h = board.columns * pitch + 2 * margin, board.rows * pitch + 2 * margin
    image = QImage(w, h, QImage.Format_RGBA8888)
    image.fill(QColor("white"))
    painter = QPainter(image)
    try:
        draw_target(painter, board_mesh(board)[:, :, :2] * pitch / board.square_mm + margin, board)
    finally:
        painter.end()
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(h, w, 4)
    view = detect(cv.cvtColor(pixels, cv.COLOR_RGBA2GRAY), board)
    assert view.usable and len(view.ids) == board.corner_count
    expected = board.points(view.ids)[:, :2] * pitch / board.square_mm + margin - 0.5
    # Rasterized line boundaries differ by at most a pixel from the geometric edge.
    np.testing.assert_allclose(view.pixels, expected, atol=1)


def test_comparison_shows_provisional_results_and_rejection_reasons(desktop, sample_fit):
    from focalbench import solve

    app, window, _ = desktop
    cfg = Settings(mode="automatic", tolerance_px=0.001)
    fit = solve(sample_fit.views, sample_fit.board, cfg)
    pane = window.review.comparison
    pane.display(fit)
    app.processEvents()
    assert "tolerance" in pane.report.text()
    assert pane.models.item(pane.models.currentRow(), 4).text() == "Provisional"
    assert "training points" in pane.folds.item(0, 2).toolTip()
    rejected = next(i for i, row in enumerate(pane.data["candidates"]) if not row["eligible"])
    pane.models.selectRow(rejected)
    assert pane.detail.text() == pane.models.item(rejected, 4).toolTip()
    assert not pane.use.isEnabled()


def test_image_layers_follow_photo_and_calibration_data(desktop, sample_fit):
    app, window, _ = desktop
    window.resize(980, 650)
    window.pages.setCurrentWidget(window.workspace)
    panel = window.workspace.image
    canvas = panel.canvas
    fit = sample_fit
    view = replace(fit.views[0], raw_pixels=None, information=None)

    def visible(controls):
        return {name for name, widget in controls.items() if widget.isVisible()}

    panel.display(view, fit.board, None, None)
    app.processEvents()
    assert not visible(panel.views)
    assert visible(panel.overlays) == {"Corners", "IDs"}
    panel.overlays["IDs"].click()
    panel.display(view, fit.board, fit, 0)
    app.processEvents()
    assert visible(panel.views) == {"Original", "Undistorted", "Split view"}
    assert visible(panel.overlays) == {"Corners", "IDs", "Residuals", "Error colors"}
    panel.overlays["Residuals"].click()
    panel.overlays["Error colors"].click()
    app.processEvents()
    layers = {"Corners", "IDs", "Residuals", "Error colors"}
    assert canvas.layers == layers and panel.scale.isVisible()
    assert panel.minimumSizeHint().width() <= panel.width()
    assert "RMS" in panel.caption.text()
    canvas.actual_size()
    for mode in ("Undistorted", "Split view"):
        panel.views[mode].click()
        app.processEvents()
        assert not visible(panel.overlays) and not panel.scale.isVisible()
        assert not canvas.layers and canvas.scale() == 1.0
        assert "100%" in panel.zoom_label.text()
    panel.views["Original"].click()
    app.processEvents()
    assert canvas.layers == layers and canvas.scale() == 1.0
    # Excluded photos can still be undistorted, but have no fitted residuals.
    panel.display(fit.views[1], fit.board, fit, None)
    assert visible(panel.views) == set(panel.views)
    assert canvas.layers == {"Corners", "IDs"}
    assert canvas.offsets is None and not panel.scale.isVisible()
    panel.display(view, fit.board, fit, 0)
    assert canvas.layers == layers
    panel.display(view, fit.board, None, None)
    assert canvas.corrected.isNull() and not visible(panel.views)
    assert not panel.scale.isVisible() and "RMS" not in panel.caption.text()


def test_residuals_scale_with_zoom_and_keep_true_sensor_errors(desktop, sample_fit, monkeypatch):
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QWheelEvent

    from focalbench.ui import image

    app, window, _ = desktop
    window.pages.setCurrentWidget(window.workspace)
    panel = window.workspace.image
    canvas = panel.canvas
    fit = sample_fit
    panel.display(fit.views[0], fit.board, fit, 0)
    panel.show_overlay("Residuals")
    app.processEvents()
    original = fit.residuals[0].copy()
    auto = canvas.magnification
    assert 1 < auto <= 500 and panel.scale.auto.isChecked()
    draw = Mock(wraps=image.draw_vectors)
    monkeypatch.setattr(image, "draw_vectors", draw)
    canvas.actual_size()
    for multiplier in (1, 10, 100, 500):
        panel.scale.slider.setValue(multiplier)
        canvas.grab()
        assert panel.scale.value.value() == multiplier
        assert not panel.scale.auto.isChecked()
        np.testing.assert_allclose(draw.call_args.args[2], original * multiplier)
    panel.scale.auto.click()
    assert canvas.magnification == auto

    pos = QPointF(155, 116)
    anchored = (pos - canvas.origin()) / canvas.scale()
    for steps in (-1, 1, 1):
        event = QWheelEvent(
            pos,
            canvas.mapToGlobal(pos),
            QPoint(),
            QPoint(0, 120 * steps),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.ScrollUpdate,
            False,
        )
        app.sendEvent(canvas, event)
        canvas.grab()
        # Compare pre-rasterization geometry in floating-point image coordinates.
        # Only rounding in the double-precision viewport transform is expected.
        np.testing.assert_allclose(
            draw.call_args.args[2] / canvas.scale(), original * auto, atol=1e-10, rtol=0
        )
        after = (pos - canvas.origin()) / canvas.scale()
        assert (anchored - after).manhattanLength() < 1e-10
        assert canvas.magnification == auto
    assert canvas.scale() == pytest.approx(1.2)
    np.testing.assert_array_equal(canvas.offsets, original)
    # At 500× this synthetic miss spans 125 image pixels, more than one square.
    # Opening the corner should leave room for the full line and both markers.
    canvas.offsets = original.copy()
    canvas.offsets[0] = [0.15, -0.20]
    panel.scale.value.setValue(500)
    canvas.inspect_corner(0)
    assert 125 * canvas.scale() <= min(canvas.width(), canvas.height()) / 3 + 1e-9
    assert not canvas.grab().isNull()


def test_corner_lens_and_fullscreen_preserve_inspection(desktop, sample_fit):
    app, window, _ = desktop
    window.pages.setCurrentWidget(window.workspace)
    panel = window.workspace.image
    canvas = panel.canvas
    fit = sample_fit
    view = fit.views[0]
    # Use known gradient strengths and nonzero refinement for the optional readouts.
    tensors = np.tile(np.diag([9.0, 25.0]), (len(view.ids), 1, 1))
    view = replace(view, information=tensors, raw_pixels=view.pixels - 0.1)
    panel.display(view, fit.board, fit, 0)
    panel.show_overlay("Residuals")
    panel.scale.value.setValue(100)
    app.processEvents()
    canvas.inspect_corner(0)
    QTest.mouseMove(canvas, canvas.rect().center())
    app.processEvents()
    assert canvas.lens.isVisible() and canvas.lens.index == 0
    text = " ".join(line for line, _ in canvas.lens.lines)
    dx, dy = fit.residuals[0][0]
    assert "Predicted" in text and "Detected" in text
    assert f"{np.hypot(dx, dy):.4f} px" in text
    assert f"{dx:+.3f}" in text and f"{dy:+.3f}" in text
    assert "3.00 / 5.00" in text and "Refined" in text
    # The crop must show the original sensor samples, independent of arrow scale.
    native = canvas.lens.grab().toImage()
    panel.scale.value.setValue(10)
    assert canvas.lens.grab().toImage() == native
    state = (canvas.pan, canvas.scale(), canvas.focus_point)
    panel.expand.click()
    app.processEvents()
    assert canvas.lens is None and panel.fullscreen.isFullScreen()
    assert canvas.window() == panel.fullscreen
    assert panel.scale.isVisible() and panel.views["Split view"].isVisible()
    panel.overlays["IDs"].click()
    QTest.keyClick(panel.fullscreen, Qt.Key_Escape)
    app.processEvents()
    assert panel.fullscreen is None and canvas.window() == window
    assert canvas.isVisible() and canvas.layers == {"Residuals", "IDs"}
    assert state == (canvas.pan, canvas.scale(), canvas.focus_point)
    assert canvas.magnification == 10
    QTest.keyClick(window, Qt.Key_F11)
    app.processEvents()
    assert panel.fullscreen.isFullScreen()
    QTest.keyClick(panel.fullscreen, Qt.Key_F11)
    app.processEvents()
    assert panel.fullscreen is None and canvas.window() == window


def test_split_view_matches_both_images_and_shares_one_viewport(desktop, samples):
    app, window, wait = desktop
    window.configure(Settings())
    window.import_paths(samples)
    wait()
    window.run_calibration()
    wait()
    panel = window.workspace.image
    canvas = panel.canvas
    # Keep splitter rounding and caption height out of this pixel comparison.
    panel.overlays["Corners"].click()
    canvas.setFixedSize(480, 300)
    canvas.actual_size()  # Compare native pixels without Qt's clip-dependent interpolation.

    def display(mode):
        panel.views[mode].click()
        app.processEvents()
        return canvas.grab().toImage()

    original, corrected = display("Original"), display("Undistorted")
    split = display("Split view")
    assert "divider" in panel.caption.text()
    # Avoid the labels at the top and the handle in the middle. Each side
    # must reproduce its own full-view rendering at exactly the same zoom.
    width, height = canvas.width(), canvas.height()
    for x, expected in ((width // 4, original), (3 * width // 4, corrected)):
        section = (x - 20, height // 2 - 20, 40, 40)
        assert original.copy(*section) != corrected.copy(*section)
        assert split.copy(*section) == expected.copy(*section)
    center = canvas.rect().center()
    end = center + QPointF(60, 0).toPoint()
    QTest.mousePress(canvas, Qt.LeftButton, pos=center)
    QTest.mouseMove(canvas, end)
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=end)
    assert canvas.split == pytest.approx(end.x() / width)
    assert canvas.pan.isNull()
    QTest.keyClick(canvas, Qt.Key_Left)
    assert canvas.split == pytest.approx(end.x() / width - 0.04)
    canvas.reset()
    assert canvas.split == 0.5
    window.invalidate()
    assert canvas.mode == "Original" and canvas.corrected.isNull()


def test_pinned_comparison_scores_and_inspects_the_same_corner(
    desktop, samples, tmp_path, monkeypatch
):
    import json

    app, window, wait = desktop
    window.configure(Settings(fixed=("k3",)))
    window.import_paths(samples[:9])
    wait()
    window.run_calibration()
    wait()
    baseline = window.fit
    window.open_quality(5)
    runs = window.review.runs
    runs.pin.click()
    assert runs.baseline is baseline and runs.body.isHidden()
    window.configure(Settings(refine=True))
    wait()
    assert runs.baseline is baseline and runs.fit is None
    window.sidebar.table.item(1, 0).setCheckState(Qt.Unchecked)
    window.run_calibration()
    wait()
    current = window.fit
    window.open_quality(5)
    assert runs.shift.shape == (30, 40) and runs.peak.isEnabled()
    assert runs.baseline is baseline and runs.fit is current
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([str(p) for p in samples], ""))
    runs.test.click()
    wait()
    result = runs.result
    assert window.fit is current and "validation" not in current.diagnostics
    assert runs.photos.rowCount() == 3
    assert result["input_photos"] == 12
    assert "Partial" in runs.hint.text()
    window.resize(980, 650)
    app.processEvents()
    assert not runs.grab().isNull()
    assert runs.metrics.height() >= runs.metrics.sizeHint().height()
    assert runs.photos.viewport().height() >= runs.photos.rowHeight(0)
    runs.method.setCurrentIndex(1)
    runs.photos.selectRow(1)
    photo = result["separate"]["photos"][1]
    opened = []

    def inspect(dialog):
        dialog.show()
        app.processEvents()
        opened.append(
            (dialog.canvas.view.path.name, dialog.canvas.focus_point, dialog.method.currentIndex())
        )
        dialog.close()

    monkeypatch.setattr("focalbench.ui.runs.ValidationPhoto.exec", inspect)
    runs.before.click()
    runs.after.click()
    assert opened == [(photo["image"], photo["point_index"], 1)] * 2
    file = tmp_path / "comparison.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(file), ""))
    runs.save.click()
    saved = json.loads(file.read_text())
    assert saved["format"] == "focalbench-comparison-v1"
    assert saved["separate"]["photos"][1] == photo
    np.testing.assert_allclose(np.array(saved["aligned_shift_px"], float), runs.shift)
    runs.test.click()
    window.cancel_job()
    wait()
    assert runs.result is result and runs.fit is current
    runs.peak.click()
    wait()
    assert window.review.tabs.currentIndex() == 0
    assert window.review.canvas.focused is not None
    window.import_paths(samples)
    wait()
    assert runs.baseline is runs.result is runs.shift is None


@pytest.mark.parametrize("prefer_sharpest, expected", [(False, 3), (True, 2)])
def test_steady_burst_saves_selected_exposure_after_interruption(
    desktop, tmp_path, prefer_sharpest, expected
):
    from focalbench.board import read_image
    from focalbench.capture import Frame
    from focalbench.guidance import guide_target, starter
    from focalbench.ui.capture import CaptureDialog

    _, window, _ = desktop
    dialog = CaptureDialog(window)
    dialog.destination = tmp_path
    dialog.auto.setChecked(True)
    dialog.sharpest.setChecked(prefer_sharpest)
    dialog.source = Mock(paths=None)
    dialog.source.isInterruptionRequested.return_value = False
    size = (640, 480)
    _, goal = guide_target(window.board, size, starter(window.board, size, 0), None)

    def receive(level, sharpness):
        image = np.full((*size[::-1], 3), level, np.uint8)
        view = replace(goal, pixels=goal.pixels + level / 100)
        dialog.receive(Frame(image, view, 100, sharpness, 28), "Steady frame")

    try:
        receive(0, 10)
        receive(8, 55)
        receive(9, 1)  # This soft frame cancels the earlier, very sharp exposure.
        receive(1, 10)
        receive(2, 22)
        assert not dialog.saved
        receive(3, 13)
        assert len(dialog.saved) == 1
        assert np.all(read_image(dialog.saved[0]) == expected)
        np.testing.assert_allclose(dialog.new_views[0].pixels, goal.pixels + expected / 100)
        assert dialog.burst.best is None
    finally:
        dialog.source = None
        dialog.reject()


def test_camera_picker_uses_names_and_real_indices_without_opening_devices(
    desktop, tmp_path, monkeypatch
):
    from focalbench.ui import capture
    from focalbench.ui.cameras import linux_cameras

    app, window, _ = desktop
    nodes = tmp_path / "video4linux"
    udev = tmp_path / "udev"
    udev.mkdir()
    for index, name, caps in (
        (0, "Laptop", ":capture:"),
        (1, "Laptop", ":"),
        (4, "USB HD", ":capture:"),
    ):
        node = nodes / f"video{index}"
        node.mkdir(parents=True)
        (node / "name").write_text(name)
        (node / "dev").write_text(f"81:{index}")
        (udev / f"c81:{index}").write_text("E:ID_V4L_CAPABILITIES=" + caps)
    monkeypatch.setattr(capture, "cameras", lambda: linux_cameras(nodes, udev))
    device = Mock()
    device.isOpened.return_value = False
    opened = Mock(return_value=device)
    monkeypatch.setattr(capture.cv, "VideoCapture", opened)
    dialog = capture.CaptureDialog(window)
    dialog.show()
    assert dialog.device.count() == 3
    dialog.device.setCurrentIndex(1)
    assert "USB HD" in dialog.device.currentText()
    dialog.refresh.click()
    assert dialog.device.currentData().index == 4
    opened.assert_not_called()
    dialog.start.click()
    _until(app, lambda: dialog.source is None)
    opened.assert_called_once_with(4)
    assert "USB HD unavailable" in dialog.message.text()
    dialog.reject()
    dialog = capture.CaptureDialog(window)
    assert dialog.device.currentData().index == 4
    monkeypatch.setattr(capture, "cameras", list)
    dialog.refresh.click()
    assert not dialog.number.isHidden()
    dialog.number.setValue(7)
    dialog.start.click()
    _until(app, lambda: dialog.source is None)
    opened.assert_called_with(7)
    dialog.reject()


def test_capture_balance_is_mirrored_and_prevents_early_pause(desktop, sample_fit):
    from focalbench.ui.capture import CaptureDialog

    _, window, _ = desktop
    dialog = CaptureDialog(window)
    # Uniform binary coverage, then eleven more photos on just the left.
    view = sample_fit.views[0]
    cells = np.arange(96)
    points = (np.column_stack((cells % 12, cells // 12)) + 0.5) * view.size / [12, 8]
    dense = replace(view, pixels=points, ids=cells)
    left = replace(view, pixels=view.pixels * [0.4, 1])
    dialog.new_views = [dense, *([left] * 11)]
    dialog.update_coverage()
    assert dialog.coverage.occupied == 96 and dialog.coverage.meets_coverage
    assert not dialog.goal_met and dialog.shares[1] < 0.15
    dialog.mirror.setChecked(False)
    unmirrored = dialog.zones[0].text().split()[-1]
    dialog.mirror.setChecked(True)
    assert dialog.zones[1].text().split()[-1] == unmirrored
    assert dialog.zones[0].text().split()[-1] != unmirrored
    dialog.reject()
