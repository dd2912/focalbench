"""Desktop orchestration. Detection and optimization run off the GUI thread."""

import os
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import PySide6
from PySide6.QtCore import QDir, QSignalBlocker, QSize, QThread, QTimer, Signal
from PySide6.QtGui import QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QWidget,
)

from .. import __version__
from ..benchmark import benchmark
from ..board import Board, detect_files, images_in, read_image
from ..calibration import MIN_VIEWS, Settings
from ..comparison import paired_validation
from ..demo import generate
from ..files import export, load_project, report, save_project
from ..validation import validate
from ..workflow import analyze, run_session
from .benchmark import BenchmarkDialog, BenchmarkResults
from .dialogs import MODELS, BoardDialog, ModelDialog, ReferenceDialog, ValidationDialog, mode_combo
from .review import Review
from .style import AQUA, STYLE, box, button, frame, icon, label
from .workspace import Welcome, Workspace

IMAGE_FILTER = "Photos (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.pgm *.ppm *.webp);;All files (*)"
PROJECT_FILTER = "FocalBench project (*.focal.json);;JSON (*.json)"
_SYSTEM_XKB_ROOTS = (
    Path("/usr/share/X11/xkb"),
    Path("/usr/share/xkeyboard-config-2"),
    Path("/usr/local/share/X11/xkb"),
)


class Job(QThread):
    progress = Signal(int, int, str)

    def __init__(self, task, parent):
        super().__init__(parent)
        self.task = task
        self.error = None
        self.result = None
        self.cancelled = False
        self.last = None

    def check(self, done, total, text):
        if self.cancelled:
            raise InterruptedError()
        if self.last != (done, total, text):
            self.last = (done, total, text)
            self.progress.emit(min(done, 2147483647), min(total, 2147483647), text)

    def run(self):
        try:
            self.result = self.task(self.check)
        except InterruptedError:
            self.cancelled = True
        except Exception as error:  # noqa: BLE001 - report worker failures to the UI thread
            self.error = str(error) or type(error).__name__


class Window(QMainWindow):
    def __init__(self, mode=None):
        super().__init__()
        self.setWindowTitle("FocalBench")
        self.setWindowIcon(icon("mark", "#00877d", 32))
        self.resize(1400, 910)
        self.setMinimumSize(980, 650)
        self.setAcceptDrops(True)
        self.board = Board()
        self.settings = Settings(mode=mode or "automatic")
        self.mirror_live_preview = True
        self.views = []
        self.fit = None
        self.validation_dir = None
        self.validation_paths = ()
        self.mapping = {}
        self.job = None
        self.demo_dir = None
        self.is_demo = False
        self.project = None
        self.closing = False
        body = QWidget()
        self.setCentralWidget(body)
        root = box(body)
        self.header = self._header()
        root.addWidget(self.header)
        self.pages = QStackedWidget()
        self.welcome = Welcome(self)
        self.workspace = Workspace(self)
        self.review = Review(self)
        self.sidebar = self.workspace.sidebar
        self.pages.addWidget(self.welcome)
        self.pages.addWidget(self.workspace)
        self.pages.addWidget(self.review)
        root.addWidget(self.pages, 1)
        footer = frame("footer")
        row = box(footer, row=True, gap=10, margin=(14, 5, 14, 5))
        self.badge = label("Ready", "badge")
        row.addWidget(self.badge)
        self.status = label("", "hint")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.status, 1)
        self.warning = button("", self.show_warnings, role="link")
        self.warning.hide()
        row.addWidget(self.warning)
        self.bar = QProgressBar()
        self.bar.setFixedSize(170, 6)
        self.bar.setTextVisible(False)
        self.bar.hide()
        row.addWidget(self.bar)
        self.cancel = button("Cancel", self.cancel_job, role="link")
        self.cancel.hide()
        row.addWidget(self.cancel)
        root.addWidget(footer)
        self.refresh_settings()
        self.invalidate()

    def _header(self):
        header = frame("bar")
        line = box(header, row=True, gap=6, margin=(12, 11, 12, 11))
        mark = label("")
        mark.setPixmap(icon("mark", AQUA, 30).pixmap(QSize(30, 30)))
        line.addWidget(mark)
        line.addWidget(label("FocalBench", "brand"))
        line.addSpacing(4)
        project = button("Project  ▾", role="top")
        menu = QMenu(project)
        project.setMenu(menu)

        def action(title, callback, keys=None):
            item = menu.addAction(title)
            item.triggered.connect(callback)
            if keys:
                item.setShortcut(QKeySequence(keys))
                self.addAction(item)
            return item

        action("New project", self.new, "Ctrl+N")
        action("Open project…", self.open_project, "Ctrl+O")
        self.save_action = action("Save project as…", self.save, "Ctrl+Shift+S")
        menu.addSeparator()
        action("Import folder…", self.import_folder, "Ctrl+I")
        action("Live capture…", self.capture, "Ctrl+L")
        self.validation_action = action("Validate on new images…", self.check_images)
        self.flat_action = action("Validate on a second flat print…", self.check_flat_print)
        self.distance_action = action("Check measured distance…", self.check_distance)
        self.benchmark_action = action("Synthetic benchmark…", self.benchmark)
        action("Run sample", self.sample)
        menu.addSeparator()
        action("About FocalBench", self.about)
        line.addWidget(project)
        line.addWidget(
            button(
                "Import",
                self.import_files,
                symbol="folder",
                role="top",
                tip="Start a new image set. Use + in Images to append photos.",
            )
        )
        line.addWidget(button("Capture", self.capture, symbol="camera", role="top"))
        line.addWidget(button("Target", self.edit_board, role="top"))
        line.addWidget(
            button(
                "Lens",
                self.edit_model,
                role="top",
                tip="Lens, solver, measurements and quality settings",
            )
        )
        self.mode = mode_combo()
        self.mode.setObjectName("mode")
        self.mode.currentIndexChanged.connect(self.change_mode)
        line.addWidget(self.mode)
        line.addStretch()
        self.solve = button("Calibrate", self.run_calibration, symbol="play", role="go")
        self.solve.setShortcut("Ctrl+Return")
        self.solve.setToolTip("Fit the checked views (Ctrl+Enter)")
        line.addWidget(self.solve)
        self.quality_button = button(
            "Quality", self.show_review, role="top", tip="Review coverage, stability and next views"
        )
        line.addWidget(self.quality_button)
        self.output = button("Export  ▾", symbol="export", role="top")
        menu = QMenu(self.output)
        self.output.setMenu(menu)
        for title, extension in [
            ("Calibration report · JSON", "json"),
            ("OpenCV camera · YAML", "yml"),
            ("Corner residuals · CSV", "csv"),
            ("Undistortion maps · NPZ", "npz"),
            ("Undistorted image · PNG", "png"),
        ]:
            item = menu.addAction(title)
            if extension == "yml":
                self.yaml_action = item
            item.triggered.connect(lambda _, ext=extension: self.export_file(ext))
        line.addWidget(self.output)
        self.header_icons = [
            (w, w.icon()) for w in header.findChildren(QPushButton) if not w.icon().isNull()
        ]
        return header

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < 1080
        if hasattr(self, "header_icons") and getattr(self, "compact", None) != compact:
            self.compact = compact
            for widget, graphic in self.header_icons:
                widget.setIcon(QIcon() if compact else graphic)

    def message(self, badge, text):
        style = "warning" if badge in ("Needs review", "Check input") else "badge"
        if self.badge.objectName() != style:
            self.badge.setObjectName(style)
            self.badge.style().unpolish(self.badge)
            self.badge.style().polish(self.badge)
        self.badge.setText(badge)
        self.status.setText(text)
        self.status.setToolTip(text)

    def refresh_settings(self):
        with QSignalBlocker(self.mode):
            self.mode.setCurrentIndex(self.mode.findData(self.settings.mode))
        self.mode.setToolTip(
            {
                "automatic": "Select a lens on held-out poses, then plan views and resample.",
                "precision": "Compare lenses, splines and one fixed board bend. Slower. Use the same print throughout.",
                "professional": "Choose the lens and solver. Run quality checks on demand.",
                "research": "Compare lenses and run synthetic benchmarks from the Quality page.",
            }[self.settings.mode]
        )
        self.welcome.target.setText(self.board.label + "   ·   Edit target")
        self.workspace.settings(self.board, self.settings)

    def new(self):
        if self.job:
            return
        self.review.runs.clear_baseline()
        self.views = []
        self.sidebar.table.setRowCount(0)
        self.workspace.image.clear()
        self.workspace.scene.display(None, None)
        self.project = self.demo_dir = None
        self.is_demo = False
        self.pages.setCurrentIndex(0)
        self.setWindowTitle("FocalBench")
        self.invalidate()

    def _busy(self, enabled):
        self.header.setDisabled(enabled)
        self.pages.setDisabled(enabled)
        self.bar.setVisible(enabled)
        self.cancel.setVisible(enabled)
        self.bar.setValue(0)

    def run(self, task, finished):
        if self.job:
            return
        self._busy(True)
        self.done = finished
        self.job = Job(task, self)
        self.job.progress.connect(self._progress)
        self.job.finished.connect(self._finished)
        self.job.start()

    def _progress(self, done, total, text):
        self.message("Working", text)
        self.bar.setRange(0, total)
        self.bar.setValue(done)

    def _finished(self):
        job, callback = self.job, self.done
        self.job = self.done = None
        self._busy(False)
        job.deleteLater()
        if self.closing:
            self.close()
        elif job.cancelled:
            self.message("Canceled", "Previous workspace retained.")
        elif job.error:
            self.error(job.error)
        else:
            callback(job.result)

    def cancel_job(self):
        if self.job:
            self.job.cancelled = True
            self.message("Stopping", "Waiting for the current image or iteration.")

    def closeEvent(self, event):
        if self.job:
            self.closing = True
            self.cancel_job()
            event.ignore()
        else:
            self.demo_dir = None
            event.accept()

    def error(self, text):
        self.message("Check input", text)
        QMessageBox.warning(self, "FocalBench", text)

    def import_files(self):
        names, _ = QFileDialog.getOpenFileNames(self, "Import a new image set", "", IMAGE_FILTER)
        if names:
            self.import_paths(names)

    def add_files(self):
        if self.is_demo:
            self.message("Sample", "Use Import to start a project with your own images.")
            return
        names, _ = QFileDialog.getOpenFileNames(self, "Add images", "", IMAGE_FILTER)
        if names:
            self.import_paths(names, append=True)

    def import_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Import an image folder")
        if folder:
            self.import_paths([folder])

    def dragEnterEvent(self, event):
        if (
            not self.job
            and event.mimeData().hasUrls()
            and all(u.isLocalFile() for u in event.mimeData().urls())
        ):
            event.acceptProposedAction()

    def dropEvent(self, event):
        if not self.job:
            self.import_paths([u.toLocalFile() for u in event.mimeData().urls()])
            event.acceptProposedAction()

    def import_paths(self, paths, append=False):
        try:
            files = images_in(paths)
        except (ValueError, OSError) as error:
            self.error(str(error))
            return
        exclusions = set()
        if append and not self.is_demo:
            files = list(dict.fromkeys([v.path for v in self.views] + files))
            exclusions = self.exclusions()
        self.detect_set(
            self.board, self.settings, files, exclusions, keep_baseline=append and not self.is_demo
        )

    def sample(self):
        self.detect_set(Board(), Settings(mode=self.settings.mode), [], set(), demo=True, auto=True)

    def detect_set(
        self,
        board,
        settings,
        paths,
        exclusions,
        demo=False,
        auto=False,
        project=None,
        current=0,
        *,
        keep_baseline=False,
    ):
        if not paths and not demo:
            self.error("No image paths to open.")
            return

        def work(progress):
            temp = TemporaryDirectory(prefix="focalbench-") if demo and not paths else None
            files = generate(temp.name, progress) if temp else paths
            views = detect_files(files, board, progress, **settings.detection)
            return views, temp

        def apply(result):
            if not keep_baseline:
                self.review.runs.clear_baseline()
            self.views, temp = result
            self.demo_dir = (temp or self.demo_dir) if demo else None
            self.board, self.settings = board, settings
            self.is_demo, self.project = demo, project
            self.sidebar.add.setEnabled(not demo)
            self.sidebar.remove.setEnabled(not demo)
            name = (
                project.name
                if project
                else ("Sample dataset" if demo else self.views[0].path.parent.name)
            )
            self.setWindowTitle(f"{name} — FocalBench")
            self.refresh_settings()
            self.pages.setCurrentIndex(1)
            self.sidebar.populate(self.views, exclusions, min(current, len(self.views) - 1))
            self.invalidate()
            if auto and self.solve.isEnabled():
                self.run_calibration()

        self.run(work, apply)

    def exclusions(self):
        using = set(self.sidebar.checked())
        return {i for i, view in enumerate(self.views) if view.usable and i not in using}

    def remove_image(self):
        i = self.sidebar.table.currentRow()
        if i < 0:
            return
        if self.is_demo:
            return
        exclusions = {j - (j > i) for j in self.exclusions() if j != i}
        self.views.pop(i)
        if not self.views:
            self.new()
            return
        self.sidebar.populate(self.views, exclusions, min(i, len(self.views) - 1))
        self.invalidate()

    def edit_board(self):
        dialog = BoardDialog(self, self.board)
        if dialog.exec() and dialog.value() != self.board:
            if self.views:
                self.detect_set(
                    dialog.value(),
                    self.settings,
                    [v.path for v in self.views],
                    self.exclusions(),
                    demo=self.is_demo,
                    project=self.project,
                    current=self.sidebar.table.currentRow(),
                )
            else:
                self.board = dialog.value()
                self.refresh_settings()

    def edit_model(self):
        dialog = ModelDialog(self, self.settings)
        if dialog.exec() and dialog.value() != self.settings:
            self.configure(dialog.value())

    def change_mode(self):
        if self.job:
            return
        mode = self.mode.currentData()
        source = (
            self.fit.settings
            if self.fit and self.settings.selects_model and mode in ("professional", "research")
            else self.settings
        )
        self.configure(source.with_mode(mode))

    def review_detections(self):
        """Retry small markers, or cycle through the recovered source photos."""
        if self.job:
            return
        if any(v.quality.get("retry_markers") for v in self.views):
            self.configure(replace(self.settings, recover_markers=True))
            return
        recovered = [i for i, v in enumerate(self.views) if v.usable and v.quality.get("recovered")]
        if recovered:
            current = self.sidebar.table.currentRow()
            row = next((i for i in recovered if i > current), recovered[0])
            self.sidebar.table.selectRow(row)
            self.workspace.image.show_overlay("Corners")
            self.workspace.image.canvas.inspect_grid()

    def configure(self, settings):
        if self.views and self.settings.detection != settings.detection:
            self.detect_set(
                self.board,
                settings,
                [v.path for v in self.views],
                self.exclusions(),
                demo=self.is_demo,
                project=self.project,
                current=self.sidebar.table.currentRow(),
                keep_baseline=True,
            )
            return
        self.settings = settings
        self.refresh_settings()
        self.invalidate()

    def invalidate(self):
        self.fit = None
        self.validation_dir = None
        self.validation_paths = ()
        self.review.display(None)
        self.quality_button.setEnabled(False)
        self.distance_action.setEnabled(False)
        self.pages.setCurrentWidget(self.workspace if self.views else self.welcome)
        self.workspace.settings(self.board, self.settings)
        self.mapping = {}
        self.warning.hide()
        self.output.setEnabled(False)
        self.validation_action.setEnabled(False)
        self.flat_action.setEnabled(False)
        self.save_action.setEnabled(bool(self.views))
        self.solve.setEnabled(False)
        self.workspace.show_fit(None)
        self.workspace.diagnostics.display(None, None)
        if not self.views:
            self.workspace.coverage.map.clear()
            self.message("Ready", "Single-camera calibration   ·   Local processing")
            return
        checked = self.sidebar.checked()
        indexed = [(i, self.views[i]) for i in checked]
        self.workspace.coverage.display(indexed, self.settings.region)
        ready = self.workspace.check.display(indexed, self.workspace.coverage.map)
        self.solve.setEnabled(ready)
        self.sidebar.using.setText(f"{len(checked)} selected")
        self.sidebar.set_fit(self.views, None, {})
        self.inspect(self.sidebar.table.currentRow())
        skipped = sum(not view.usable for view in self.views)
        retry = any(v.quality.get("retry_markers") for v in self.views)
        if not ready and (len(checked) >= MIN_VIEWS or self.workspace.check.keep_size):
            self.message("Check input", self.workspace.check.message.text())
        elif len(checked) < MIN_VIEWS and retry:
            self.message(
                "Too few corners",
                "Choose Retry small markers under Images, check the board layout or move closer.",
            )
        elif not checked:
            self.message(
                "No selection",
                "Check the target settings and dictionary, then select usable images.",
            )
        elif len(checked) < MIN_VIEWS:
            self.message(
                "More images", f"Select at least {MIN_VIEWS} usable images at different angles."
            )
        else:
            self.message(
                "Detected",
                f"{len(checked)} selected   ·   {skipped} unusable   ·   Run calibration to fit the camera.",
            )

    def run_calibration(self):
        indices = self.sidebar.checked()
        views = [self.views[i] for i in indices]
        if len(views) < MIN_VIEWS:
            return

        def apply(fit):
            self.fit = fit
            self.validation_dir = None
            self.validation_paths = ()
            rows = {id(self.views[i]): i for i in indices}
            self.mapping = {rows[id(v)]: j for j, v in enumerate(fit.views)}
            self.sidebar.using.setText(f"{len(fit.views)} fitted")
            self.sidebar.set_fit(self.views, fit, self.mapping)
            self.sidebar.model.setText(
                MODELS[fit.settings.model]
                + (" · fixed " + ", ".join(fit.settings.fixed) if fit.settings.fixed else "")
                + (" · sensor prior" if fit.settings.sensor_prior else "")
                + {
                    "flat": "",
                    "shared": " · shared bow",
                    "quadratic": " · bend and twist",
                    "per_view": " · per-view bow",
                    "flexible": " · per-view flex",
                }[fit.settings.deformation]
            )
            self.output.setEnabled(True)
            self.yaml_action.setEnabled(fit.spline is None)
            self.validation_action.setEnabled(True)
            self.flat_action.setEnabled(bool(fit.settings.shared_terms))
            self.distance_action.setEnabled(True)
            self.quality_button.setEnabled(True)
            self.review.display(fit)
            self.workspace.show_fit(fit)
            self.warning.setVisible(bool(fit.warnings))
            self.warning.setText(
                f"{len(fit.warnings)} warnings…" if len(fit.warnings) != 1 else "1 warning…"
            )
            self.warning.setToolTip("\n".join(fit.warnings))
            if self.sidebar.table.currentRow() not in self.mapping:
                self.sidebar.table.selectRow(next(iter(self.mapping)))
            self.inspect(self.sidebar.table.currentRow())
            prefix = "Sample   ·   " if self.is_demo else ""
            self.message(
                "Needs review" if fit.warnings else "Fit only",
                f"{prefix}fx {fit.params[0]:.2f} px   ·   fy {fit.params[1]:.2f} px   ·   "
                "Open Quality to check accuracy on new photos.",
            )

        self.run(lambda progress: run_session(views, self.board, self.settings, progress), apply)

    def inspect_page(self):
        self.pages.setCurrentWidget(self.workspace if self.views else self.welcome)

    def show_review(self):
        if self.fit is None or self.job:
            return
        if self.pages.currentWidget() is self.review:
            self.inspect_page()
            return
        self.open_quality(self.review.tabs.currentIndex())

    def open_quality(self, tab, *, choice=None, checklist=False):
        if self.fit is None or self.job:
            return
        self.pages.setCurrentWidget(self.review)
        self.review.tabs.setCurrentIndex(tab)
        if choice is not None:
            self.review.choice.setCurrentIndex(choice)
        if checklist:
            self.review.checklist()
        if (
            self.review.tabs.currentIndex() == 0
            and "guide" not in self.fit.diagnostics
            and "guide_error" not in self.fit.diagnostics
        ):
            self.analyze("guide")

    def analyze(self, key, *, then=None):
        if self.fit is None or self.job:
            return

        def apply(fit):
            self.fit.diagnostics = fit.diagnostics
            self.review.display(self.fit)
            self.sidebar.quality.display(self.fit)
            self.message(
                "Checks passed" if self.review.outcome["meets_checks"] else "Needs review",
                "Quality checks updated. Export JSON to save the results.",
            )
            if then:
                then()

        self.run(lambda progress: analyze(self.fit, [key], progress), apply)

    def fit_choice(self, choice):
        self.configure(
            replace(
                self.settings,
                mode="professional",
                model=choice["model"],
                fixed=tuple(choice["fixed"]),
                sensor_prior=choice.get("sensor_prior", False),
                deformation=choice.get("deformation", self.settings.deformation),
                spline_cells=choice.get("spline_cells", self.settings.spline_cells),
            )
        )
        self.run_calibration()

    def benchmark(self):
        if self.job:
            return
        prompt = BenchmarkDialog(self, self.settings.seed)
        if prompt.exec():
            case = prompt.value()

            def apply(result):
                self.message(
                    "Benchmark", "Synthetic trials completed. Active calibration retained."
                )
                BenchmarkResults(self, result).exec()

            self.run(lambda progress: benchmark(case, progress), apply)

    def capture(self, *, preferred=None):
        if self.job:
            return
        from .capture import CaptureDialog

        dialog = CaptureDialog(self, preferred=preferred)
        if dialog.exec() and dialog.saved:
            paths = dialog.saved
            exclusions = set()
            if dialog.append.isChecked():
                paths = [v.path for v in self.views] + paths
                exclusions = self.exclusions()
            self.detect_set(
                self.board,
                self.settings,
                paths,
                exclusions,
                auto=True,
                project=self.project if dialog.append.isChecked() else None,
                current=len(paths) - 1,
                keep_baseline=dialog.append.isChecked(),
            )

    def inspect(self, row):
        if not 0 <= row < len(self.views):
            return
        index = self.mapping.get(row)
        if self.fit is None:
            self.workspace.coverage.map.focus(self.views[row])
        self.workspace.image.display(self.views[row], self.board, self.fit, index)
        self.workspace.scene.display(self.fit, index)
        self.workspace.diagnostics.display(self.fit, index)

    def photo_row(self, index):
        """Find the original sidebar row even when some photos were excluded."""
        return next(row for row, fitted in self.mapping.items() if fitted == index)

    def select_fit(self, index):
        if self.fit:
            self.sidebar.table.selectRow(self.photo_row(index))

    def explain_errors(self):
        if self.fit is not None and not self.job:
            self.review.tabs.setCurrentIndex(4)
            self.pages.setCurrentWidget(self.review)
            self.review.guide.verticalScrollBar().setValue(0)

    def inspect_largest(self):
        if self.fit is None or self.job:
            return
        worst = self.workspace.diagnostics.chart.details["largest"]
        self.inspect_residuals(worst["view_index"], worst["point_index"])

    def inspect_residuals(self, index, point=None):
        if self.fit is None or self.job:
            return
        self.inspect_page()
        self.select_fit(index)
        panel = self.workspace.image
        panel.show_overlay("Residuals")
        if point is None:
            panel.canvas.reset()
        else:
            panel.canvas.inspect_corner(point)

    def show_warnings(self):
        if self.fit:
            QMessageBox.information(self, "Fit warnings", "\n\n".join(self.fit.warnings))

    def check_images(self):
        self._validate()

    @property
    def sample_validation(self):
        return self.is_demo and self.board == Board()

    def validate_photos(self):
        self._validate(sample=self.sample_validation)

    def test_runs(self):
        runs = self.review.runs
        if self.job or not self.fit or not runs.baseline or runs.baseline is self.fit:
            return
        sample = self.sample_validation
        if not sample:
            paths, _ = QFileDialog.getOpenFileNames(
                self, "Compare both runs on new photos of the same print", "", IMAGE_FILTER
            )
            if not paths:
                return

        def work(progress):
            temp = TemporaryDirectory(prefix="focalbench-pair-") if sample else None
            sources = generate(temp.name, progress, validation=True) if temp else images_in(paths)
            result = paired_validation(runs.baseline, self.fit, sources, progress)
            result["synthetic_sample"] = sample
            return temp, sources, result

        def apply(checked):
            runs.show_results(*checked)
            self.message(
                "Comparison", "Both runs tested. The active fit and its validation are unchanged."
            )

        self.run(work, apply)

    def check_flat_print(self):
        self._validate(board=self.board)

    def show_validation(self):
        if self.fit is not None and not self.job and "validation" in self.fit.diagnostics:
            ValidationDialog(self, self.fit.diagnostics["validation"]).exec()

    def check_distance(self):
        if not self.fit or self.job:
            return
        dialog = ReferenceDialog(self, self.board)
        if dialog.exec():
            self._validate(dialog.value(), dialog.board)

    def _validate(self, reference=None, board=None, *, sample=False):
        if not self.fit or self.job:
            return
        if not sample:
            title = "Validate on separate photos of the same print"
            if board is not None:
                title = "Choose photos of a separate flat print · " + board.label
            paths, _ = QFileDialog.getOpenFileNames(self, title, "", IMAGE_FILTER)
            if not paths:
                return

        def work(progress):
            temp = TemporaryDirectory(prefix="focalbench-check-") if sample else None
            sources = generate(temp.name, progress, validation=True) if temp else images_in(paths)
            result = validate(report(self.fit), sources, progress, reference=reference, board=board)
            if sample:
                result["synthetic_sample"] = True
            return temp, sources, result

        def apply(checked):
            self.validation_dir, self.validation_paths, result = checked
            data = self.fit.diagnostics
            data["validation"] = result
            data["assessment"] = result["assessment"]
            self.review.display(self.fit)
            self.sidebar.quality.display(self.fit)
            self.message(
                "Checks passed" if result["assessment"]["meets_checks"] else "Needs review",
                ("Sample   ·   " if sample else "")
                + f"{len(result['views'])} images · {result['independent_pose_groups']} distinct held-out poses · {result['rms_px']:.4f} px RMS",
            )
            self.show_validation()

        self.run(work, apply)

    def save(self):
        if not self.views or self.job:
            return
        name, _ = QFileDialog.getSaveFileName(
            self, "Save editable project", str(self.project or "session.focal.json"), PROJECT_FILTER
        )
        if name:
            try:
                save_project(
                    name, self.board, self.settings, self.views, self.exclusions(), self.is_demo
                )
                self.project = Path(name)
                self.setWindowTitle(f"{self.project.name} — FocalBench")
                self.message("Saved", f"Project saved to {name}")
            except (ValueError, OSError) as error:
                self.error(str(error))

    def open_project(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open a project", "", PROJECT_FILTER)
        if name:
            self.open_path(Path(name))

    def open_path(self, path, mode=None):
        path = Path(path)
        try:
            board, settings, paths, excluded, demo = load_project(path)
            if mode:
                settings = settings.with_mode(mode)
            self.detect_set(board, settings, paths, excluded, demo, True, path)
        except (ValueError, OSError) as error:
            self.error(str(error))

    def export_file(self, ext):
        base = "undistorted" if ext == "png" else "calibration"
        name, _ = QFileDialog.getSaveFileName(
            self, "Export", f"{base}.{ext}", f"{ext.upper()} (*.{ext})"
        )
        if not name:
            return
        path = Path(name)
        if not path.suffix:
            path = path.with_suffix(f".{ext}")
        if path.resolve() in {v.path.resolve() for v in self.views} or (
            self.project and path.resolve() == self.project.resolve()
        ):
            self.error("Choose a filename different from your source images and project.")
            return
        try:
            if ext == "png":
                view = self.views[self.sidebar.table.currentRow()]
                corrected = self.fit.undistort(read_image(view.path))
                ok, data = cv.imencode(".png", corrected)
                if not ok:
                    raise ValueError("Could not encode the undistorted image.")
                data.tofile(path)
            else:
                export(path, self.fit)
            self.message("Exported", str(path))
        except (ValueError, OSError, cv.error) as error:
            self.error(str(error))

    def about(self):
        QMessageBox.about(
            self,
            "About FocalBench",
            f"FocalBench {__version__}\nOpen-source single-camera calibration.\n\n"
            "MIT licensed · Built with OpenCV, NumPy and Qt for Python.\n"
            "The sample uses generated images and runs the same solver as your photos.",
        )


def _configure_xkb():
    """Let Conda's libxkbcommon find the system keyboard data before Qt creates a seat."""
    if sys.platform != "linux" or "XKB_CONFIG_ROOT" in os.environ:
        return
    # A venv can inherit its base interpreter's libxkbcommon without its XKB data.
    if (Path(sys.base_prefix) / "share/X11/xkb/rules/evdev").is_file():
        return
    for root in _SYSTEM_XKB_ROOTS:
        if (root / "rules/evdev").is_file() and (root / "symbols").is_dir():
            os.environ["XKB_CONFIG_ROOT"] = str(root)
            return


def application():
    # Conda environments can put incompatible Qt 5 plugins ahead of PySide's Qt 6.
    plugins = Path(PySide6.__file__).parent / "Qt" / "plugins"
    if plugins.is_dir():
        os.environ.setdefault("QT_PLUGIN_PATH", str(plugins))
    app = QApplication.instance()
    if app is None:
        _configure_xkb()
        app = QApplication([sys.argv[0]])
    app.setApplicationName("FocalBench")
    app.setDesktopFileName("io.github.dd2912.FocalBench")
    QDir.setSearchPaths("focal", [str(Path(__file__).parent / "icons")])
    app.setStyle("Fusion")
    app.setPalette(app.style().standardPalette())
    app.setStyleSheet(STYLE)
    return app


def launch(demo=False, project=None, mode=None):
    app = application()
    window = Window(mode)
    size = app.primaryScreen().availableSize()
    window.resize(min(size.width() - 30, 1400), min(size.height() - 70, 910))
    window.show()
    if demo:
        QTimer.singleShot(0, window.sample)
    elif project:
        QTimer.singleShot(0, lambda: window.open_path(project, mode))
    return app.exec()
