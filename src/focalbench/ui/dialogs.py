"""Target and optimizer settings. Changes take effect only on Apply."""

from dataclasses import replace
from pathlib import Path

import cv2 as cv
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QWidget,
)

from ..board import DICTIONARIES, Board
from ..calibration import DISTORTION, MODES, SPLINE_MODELS, Settings
from ..files import write_json_report
from ..validation import Reference
from .errors import sample_description
from .image import ValidationPhoto
from .style import TEAL, box, button, frame, label

MODELS = {
    "pinhole": "Pinhole · Brown–Conrady",
    "rational": "Pinhole · Rational",
    "fisheye": "Fisheye · Equidistant",
    "spline": "Pinhole · Cubic spline correction",
    "stereographic": "Stereographic · Cubic spline correction",
}


def spin(value, low, high, digits=None):
    widget = QSpinBox() if digits is None else QDoubleSpinBox()
    if digits is not None:
        widget.setDecimals(digits)
        widget.setSingleStep(0.1)
    widget.setRange(low, high)
    widget.setValue(value)
    widget.setMinimumWidth(122)
    return widget


class BoardDialog(QDialog):
    def __init__(self, parent, board):
        super().__init__(parent)
        self.setWindowTitle("Calibration target")
        outer = box(self, margin=20, gap=14)
        outer.addWidget(label("Calibration target", "heading"))
        main = box(row=True, gap=18)
        outer.addLayout(main)
        form = QFormLayout()
        form.setSpacing(10)
        main.addLayout(form)
        self.form = form
        self.kind = QComboBox()
        self.kind.addItems(["ChArUco", "Checkerboard"])
        self.kind.setCurrentIndex(int(board.kind == "checkerboard"))
        self.cols = spin(board.columns, 3, 100)
        self.rows = spin(board.rows, 3, 100)
        self.square = spin(board.square_mm, 0.001, 10000, 3)
        self.marker = spin(board.marker_mm, 0.001, 10000, 3)
        self.dictionary = QComboBox()
        self.dictionary.addItems(DICTIONARIES.keys())
        self.dictionary.setCurrentText(board.dictionary)
        self.first_id = spin(board.first_id, 0, 4095)
        self.legacy = QCheckBox("Legacy even-row layout")
        self.legacy.setChecked(board.legacy)
        self.legacy.setToolTip("For older ChArUco boards with a white top-left square.")
        form.addRow("Pattern", self.kind)
        for name, widget in [
            ("Squares across", self.cols),
            ("Squares down", self.rows),
            ("Square side (mm)", self.square),
            ("Marker side (mm)", self.marker),
            ("Dictionary", self.dictionary),
            ("First marker ID", self.first_id),
        ]:
            form.addRow(name, widget)
        form.addRow(self.legacy)
        side = frame()
        area = box(side, gap=8, margin=12)
        area.addWidget(label("TARGET PREVIEW", "caps"))
        self.preview = QLabel()
        self.preview.setFixedSize(300, 226)
        self.preview.setAlignment(Qt.AlignCenter)
        self.caption = label("", "muted")
        self.caption.setFixedWidth(300)
        self.caption.setWordWrap(True)
        area.addWidget(self.preview)
        area.addWidget(self.caption)
        main.addWidget(side)
        outer.addWidget(
            label(
                "Count squares, including the outside edges. Measure the printed target in millimetres.",
                "muted",
            )
        )
        actions = box(row=True, gap=8)
        outer.addLayout(actions)
        self.save = button("Save printable SVG", self.save_board, symbol="export")
        self.measure = button("Check print size…", self.measure_print)
        self.apply = button("Apply target", self.accept, role="primary")
        actions.addWidget(self.save)
        actions.addWidget(self.measure)
        actions.addStretch()
        actions.addWidget(button("Cancel", self.reject))
        actions.addWidget(self.apply)
        for w in (self.cols, self.rows, self.square, self.marker, self.first_id):
            w.valueChanged.connect(self.update_preview)
        self.kind.currentIndexChanged.connect(self.update_preview)
        self.dictionary.currentIndexChanged.connect(self.update_preview)
        self.legacy.toggled.connect(self.update_preview)
        self.update_preview()

    def value(self):
        return Board(
            ("charuco", "checkerboard")[self.kind.currentIndex()],
            self.cols.value(),
            self.rows.value(),
            self.square.value(),
            self.marker.value(),
            self.dictionary.currentText(),
            self.first_id.value(),
            self.legacy.isChecked(),
        )

    def update_preview(self):
        charuco = self.kind.currentIndex() == 0
        for widget in (self.marker, self.dictionary, self.first_id, self.legacy):
            self.form.setRowVisible(widget, charuco)
        try:
            board = self.value()
            pixels = max(16, 1100 // max(board.columns, board.rows))
            image = board.render(pixels)
            h, w = image.shape
            q = QImage(image.data, w, h, image.strides[0], QImage.Format_Grayscale8)
            self.preview.setPixmap(
                QPixmap.fromImage(q).scaled(
                    self.preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            )
            w, h = board.size_mm
            self.caption.setText(
                f"{w:g} × {h:g} mm pattern  ·  {board.corner_count} corners"
                + (
                    "\nMarker side is the black marker’s outer width."
                    if charuco
                    else "\nOnly the square side is needed for a checkerboard."
                )
            )
            valid = True
        except (ValueError, cv.error) as error:
            self.preview.clear()
            self.caption.setText(str(error).split("\n")[0][:150])
            valid = False
        self.apply.setEnabled(valid)
        self.measure.setEnabled(valid)
        self.save.setEnabled(valid)

    def measure_print(self):
        dialog = PrintSizeDialog(self, self.value())
        if dialog.exec() and dialog.measured is not None:
            self.square.setValue(dialog.measured.square_mm)
            self.marker.setValue(dialog.measured.marker_mm)

    def save_board(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save target", "target.svg", "SVG target (*.svg)"
        )
        if path:
            try:
                Path(path).write_text(self.value().svg(), encoding="utf-8")
                self.caption.setText(
                    "Target saved. Print at 100% and verify the square size with a ruler."
                )
            except OSError as error:
                QMessageBox.warning(self, "Cannot save target", str(error))


def note(text, width=410):
    w = label(text, "muted")
    w.setWordWrap(True)
    w.setMaximumWidth(width)
    return w


def _dimensioned_grid(board):
    """Draw the two outer-edge spans independently of the SVG's paper margins."""
    picture = QPixmap(304, 216)
    picture.fill(QColor("white"))
    gray = board.render(max(12, 900 // max(board.columns, board.rows)))
    h, w = gray.shape
    image = QImage(gray.data, w, h, gray.strides[0], QImage.Format_Grayscale8)
    image = image.scaled(252, 168, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    painter = QPainter(picture)
    w, h = image.width(), image.height()
    x, y = (picture.width() - w) // 2 - 12, (picture.height() - h) // 2 + 13
    painter.drawImage(x, y, image)
    painter.setPen(QPen(QColor(TEAL), 1.5))
    painter.drawLine(x, y - 8, x + w, y - 8)
    painter.drawLine(x + w + 8, y, x + w + 8, y + h)
    for edge in (x, x + w):
        painter.drawLine(edge, y - 13, edge, y - 3)
    for edge in (y, y + h):
        painter.drawLine(x + w + 3, edge, x + w + 13, edge)
    painter.drawText(0, y - 32, picture.width() - 24, 20, Qt.AlignCenter, "Width")
    painter.translate(x + w + 13, picture.height())
    painter.rotate(-90)
    painter.drawText(0, 0, picture.height() - 26, 20, Qt.AlignCenter, "Height")
    painter.end()
    return picture


class PrintSizeDialog(QDialog):
    """A print scale check, separate from validation of a calibrated camera."""

    def __init__(self, parent, board):
        super().__init__(parent)
        self.board = board
        self.measured = None
        self.setWindowTitle("Check print size")
        root = box(self, margin=18, gap=12)
        root.addWidget(label("Measure the printed grid", "heading"))
        root.addWidget(
            note(
                "Measure all squares from outside edge to outside edge. Leave out the white margin. "
                "Use the solid lines in the diagram as a guide.",
                600,
            )
        )
        row = box(row=True, gap=16)
        root.addLayout(row)
        preview = QLabel()
        preview.setPixmap(_dimensioned_grid(board))
        preview.setAccessibleName(
            f"Width across {board.columns} squares, height across {board.rows} squares"
        )
        row.addWidget(preview)
        entries = box(gap=10)
        row.addLayout(entries)
        width, height = board.size_mm
        entries.addWidget(label(f"Setup   {width:g} × {height:g} mm", "value"))
        form = QFormLayout()
        form.setSpacing(8)
        self.width_mm = spin(0, 0, 1e6, 3)
        self.height_mm = spin(0, 0, 1e6, 3)
        self.uncertainty_mm = spin(0.5, 0, 1e4, 3)
        for widget in (self.width_mm, self.height_mm):
            widget.setSpecialValueText("Enter length")
        form.addRow(f"Width · {board.columns} squares (mm)", self.width_mm)
        form.addRow(f"Height · {board.rows} squares (mm)", self.height_mm)
        form.addRow("Uncertainty ± (mm)", self.uncertainty_mm)
        entries.addLayout(form)
        entries.addWidget(
            note(
                "Set the uncertainty for each full length. For example, use 0.5 if you can read the ends to within half a millimetre.",
                295,
            )
        )
        panel = frame("soft")
        details = box(panel, gap=6, margin=12)
        self.pitches = label("", "value")
        details.addWidget(self.pitches)
        self.message = note("", 594)
        self.message.setMinimumHeight(55)
        details.addWidget(self.message)
        root.addWidget(panel)
        actions = box(row=True, gap=8)
        actions.addStretch()
        actions.addWidget(button("Cancel", self.reject))
        self.use = button("Use measured size", self.accept, role="primary")
        actions.addWidget(self.use)
        root.addLayout(actions)
        for w in (self.width_mm, self.height_mm, self.uncertainty_mm):
            w.valueChanged.connect(self.update_check)
        self.update_check()

    def update_check(self):
        board = self.board
        w, h = self.width_mm.value(), self.height_mm.value()
        tolerance = self.uncertainty_mm.value()
        self.measured = None
        self.use.setEnabled(False)
        if not w or not h:
            self.pitches.setText(f"Current square side   {board.square_mm:g} mm")
            self.message.setText(
                "Enter both measurements to check the scale. A printer can shrink the grid "
                "and change the estimated distance even if the pixel errors stay small."
            )
            return
        self.pitches.setText(
            f"Per square   {w / board.columns:.3f} mm across   ·   {h / board.rows:.3f} mm down"
        )
        try:
            measured = board.measured(w, h, tolerance)
            # Check the precision supported by the target editor before offering to apply.
            candidate = replace(
                measured,
                square_mm=round(measured.square_mm, 3),
                marker_mm=round(measured.marker_mm, 3),
            )
            if max(abs(a - b) for a, b in zip(candidate.size_mm, (w, h))) > tolerance + 1e-9:
                raise ValueError(
                    "The target editor rounds to 0.001 mm. The rounded dimensions exceed the stated uncertainty."
                )
        except ValueError as exc:
            self.message.setText(str(exc))
            return
        self.measured = candidate
        bias = board.square_mm / measured.square_mm - 1
        if max(abs(a - b) for a, b in zip(board.size_mm, (w, h))) <= tolerance + 1e-9:
            text = "The current dimensions agree within your uncertainty."
        else:
            direction = "too long" if bias > 0 else "too short"
            text = (
                f"With the current square size, distances from this grid could read "
                f"about {abs(bias):.2%} {direction} even with small pixel errors."
            )
        text += f" Proposed square side {candidate.square_mm:g} mm."
        if board.kind == "charuco":
            text += f" The marker scales with it to {candidate.marker_mm:g} mm. Verify its width."
        self.message.setText(text)
        self.use.setEnabled(True)


def mode_combo():
    widget = QComboBox()
    for mode in MODES:
        widget.addItem(mode.title(), mode)
    widget.setAccessibleName("Calibration mode")
    return widget


class ModelDialog(QDialog):
    def __init__(self, parent, settings):
        super().__init__(parent)
        self.original = settings
        self.setWindowTitle("Calibration settings")
        self.setMinimumWidth(520)
        root = box(self, margin=18, gap=12)
        row = box(row=True, gap=12)
        row.addWidget(label("Calibration settings", "heading"))
        row.addStretch()
        self.mode = mode_combo()
        self.mode.setCurrentIndex(self.mode.findData(settings.mode))
        row.addWidget(self.mode)
        root.addLayout(row)
        tabs = QTabWidget()
        root.addWidget(tabs)
        lens = QWidget()
        tabs.addTab(lens, "Lens and solver")
        layout = box(lens, gap=8, margin=12)
        self.description = note("", 450)
        layout.addWidget(self.description)
        self.model = QComboBox()
        for key, title in MODELS.items():
            self.model.addItem(title, key)
        self.model.setCurrentIndex(self.model.findData(settings.model))
        layout.addWidget(self.model)
        self.manual = frame("soft")
        cb = box(self.manual, gap=6, margin=10)
        cb.addWidget(label("ESTIMATED PARAMETERS", "caps"))
        options = QGridLayout()
        options.setSpacing(6)
        cb.addLayout(options)
        self.coefficients = {}
        for i, key in enumerate(("fx", "fy", "cx", "cy") + DISTORTION["rational"]):
            toggle = QCheckBox(key)
            toggle.setMinimumHeight(toggle.sizeHint().height())
            toggle.setChecked(key not in settings.fixed)
            toggle.setEnabled(i > 1)
            self.coefficients[key] = toggle
            options.addWidget(toggle, i // 6, i % 6)
        cb.addWidget(
            label("Fixed cx and cy use the image center. Other fixed terms stay at zero.", "hint")
        )
        self.sensor_prior = QCheckBox("Prefer square pixels and a centered lens")
        self.sensor_prior.setChecked(settings.sensor_prior)
        self.sensor_prior.setToolTip(
            "A soft preference for similar focal lengths and a principal point near the image center. "
            "Leave off for cropped images, shifted lenses or non-square pixels."
        )
        cb.addWidget(self.sensor_prior)
        layout.addWidget(self.manual)
        form = QFormLayout()
        form.setSpacing(6)
        self.huber = spin(settings.huber_px, 0, 1000, 4)
        self.iterations = spin(settings.iterations, 1, 2147483647)
        self.cells = spin(settings.spline_cells, 2, 12)
        self.smoothing = spin(settings.smoothing, 0.0001, 10000, 4)
        form.addRow("Huber threshold (px)", self.huber)
        form.addRow("Maximum iterations", self.iterations)
        form.addRow("Spline intervals · long side", self.cells)
        form.addRow("Spline smoothing", self.smoothing)
        self.form = form
        layout.addLayout(form)
        layout.addWidget(
            note(
                "The solver stops when improvement stalls. Set Huber to zero for squared loss. Directional weighting uses relative pixel units.",
                440,
            )
        )
        layout.addStretch()
        controls = QWidget()
        tabs.addTab(controls, "Measurements")
        layout = box(controls, gap=8, margin=14)
        self.refine = QCheckBox("Adaptive subpixel refinement")
        self.refine.setChecked(settings.refine)
        self.weighted = QCheckBox("Weight corners by directional precision")
        self.weighted.setChecked(settings.weighted)
        self.recover = QCheckBox("Recover small markers")
        self.recover.setChecked(settings.recover_markers)
        layout.addWidget(self.recover)
        layout.addWidget(
            note(
                "Retry small ChArUco targets with fewer than six corners. Inspect recovered points before use."
            )
        )
        layout.addWidget(self.refine)
        layout.addWidget(
            note(
                "Fit corners using the local square spacing. Validation keeps the original measurements."
            )
        )
        layout.addWidget(self.weighted)
        layout.addWidget(note("Give weak or blurred edges less influence on the fit."))
        form = QFormLayout()
        form.setSpacing(9)
        self.bow = QComboBox()
        for key, text in (
            ("flat", "Flat target"),
            ("shared", "Shared bow"),
            ("quadratic", "Shared bend and twist"),
            ("per_view", "Bow per view"),
            ("flexible", "Bend, twist and curl per view"),
        ):
            self.bow.addItem(text, key)
        self.bow.setCurrentIndex(self.bow.findData(settings.deformation))
        self.sigma = spin(settings.bow_sigma_mm, 0.001, 1000, 3)
        form.addRow("Target shape", self.bow)
        self.shape_form = form
        self.automatic_shape = note("Precision tests a fixed bend on one rigid print.")
        self.automatic_shape.setToolTip("Square checkerboards support center bow only.")
        form.addRow(self.automatic_shape)
        form.addRow("Bow prior scale (mm)", self.sigma)
        layout.addLayout(form)
        layout.addWidget(
            note(
                "Per-view shapes can hide lens errors. Only a shared shape carries over to new views of the same print. Verify on a second flat print."
            )
        )
        layout.addStretch()
        checks = QWidget()
        tabs.addTab(checks, "Quality checks")
        layout = box(checks, gap=11, margin=16)
        self.filter = QCheckBox("Screen high-error training views during model selection")
        self.filter.setChecked(settings.auto_filter)
        layout.addWidget(self.filter)
        form = QFormLayout()
        form.setSpacing(8)
        self.folds = spin(settings.folds, 2, 20)
        self.group = QComboBox()
        self.group.addItem("Similar poses", "pose")
        self.group.addItem("Session folders and poses", "folder")
        self.group.setCurrentIndex(self.group.findData(settings.group_by))
        self.samples = spin(settings.samples, 10, 10000)
        self.seed = spin(settings.seed, 0, 2147483647)
        self.tolerance = spin(settings.tolerance_px, 0.0001, 10000, 4)
        for title, w in (
            ("Fold and resample groups", self.group),
            ("Requested folds", self.folds),
            ("Stability resamples", self.samples),
            ("Random seed", self.seed),
            ("Pixel tolerance", self.tolerance),
        ):
            form.addRow(title, w)
        layout.addLayout(form)
        layout.addWidget(label("WORKING AREA · % OF IMAGE", "caps"))
        limits = box(row=True, gap=8)
        self.region = []
        for name, value in zip(("Left", "Top", "Right", "Bottom"), settings.region):
            col = box(gap=5)
            col.addWidget(label(name, "muted"))
            w = spin(value * 100, 0.0, 100.0, 2)
            w.setMinimumWidth(75)
            w.setAccessibleName(name + " percent")
            w.setSingleStep(1.0)
            self.region.append(w)
            col.addWidget(w)
            limits.addLayout(col, 1)
        layout.addLayout(limits)
        layout.addWidget(
            note(
                "The area controls guidance, stability and validation checks. Calibration still uses all selected observations.",
                440,
            )
        )
        layout.addStretch()
        actions = box(row=True, gap=8)
        root.addLayout(actions)
        self.problem = label("", "muted")
        actions.addWidget(self.problem)
        actions.addStretch()
        actions.addWidget(button("Cancel", self.reject))
        self.apply = button("Apply settings", self.accept, role="primary")
        actions.addWidget(self.apply)
        for w in self.region:
            w.valueChanged.connect(self.refresh)
        self.bow.currentIndexChanged.connect(self.refresh)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.model.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        mode = self.mode.currentData()
        precision = mode == "precision"
        auto = mode in ("automatic", "precision")
        self.description.setText(
            {
                "automatic": "Compare OpenCV lenses on unseen photos. Choose Precision to also test local lens corrections and a curved print.",
                "precision": "Compare lenses, splines and a fixed board bend on unseen photos. Use one rigid print throughout. Slower. Export splines as JSON or NPZ.",
                "professional": "Choose the lens, estimated coefficients and solver limits. Additional checks are available in Quality.",
                "research": "Fit your chosen model, then compare lenses on held-out poses. Use the synthetic benchmark to test known geometry.",
            }[mode]
        )
        self.model.setVisible(not auto)
        self.manual.setVisible(not auto)
        # Reserve space for all coefficient rows even when switching from
        # Automatic to a manual spline after the dialog is already open.
        self.setMinimumHeight(530 if auto else 596)
        self.form.labelForField(self.cells).setText(
            "Max spline intervals · long side" if precision else "Spline intervals · long side"
        )
        for key, toggle in self.coefficients.items():
            toggle.setVisible(key in Settings(self.model.currentData()).names)
        for widget in (self.cells, self.smoothing):
            self.form.setRowVisible(
                widget, precision or (not auto and self.model.currentData() in SPLINE_MODELS)
            )
        self.shape_form.setRowVisible(self.bow, not precision)
        self.shape_form.setRowVisible(self.automatic_shape, precision)
        self.sigma.setEnabled(precision or self.bow.currentData() != "flat")
        left, top, right, bottom = [w.value() for w in self.region]
        valid = left < right and top < bottom
        self.problem.setText("" if valid else "Check the working area bounds.")
        self.apply.setEnabled(valid)

    def value(self):
        model = self.model.currentData()
        fixed = tuple(
            key for key in Settings(model).names if not self.coefficients[key].isChecked()
        )
        return replace(
            self.original,
            model=model,
            fixed=fixed,
            huber_px=self.huber.value(),
            iterations=self.iterations.value(),
            mode=self.mode.currentData(),
            refine=self.refine.isChecked(),
            weighted=self.weighted.isChecked(),
            recover_markers=self.recover.isChecked(),
            sensor_prior=self.sensor_prior.isChecked()
            and self.mode.currentData() in ("professional", "research"),
            deformation=self.bow.currentData(),
            bow_sigma_mm=self.sigma.value(),
            spline_cells=self.cells.value(),
            smoothing=self.smoothing.value(),
            auto_filter=self.filter.isChecked(),
            group_by=self.group.currentData(),
            folds=self.folds.value(),
            samples=self.samples.value(),
            seed=self.seed.value(),
            tolerance_px=self.tolerance.value(),
            region=tuple(w.value() / 100 for w in self.region),
        )


class ReferenceDialog(QDialog):
    def __init__(self, parent, board):
        super().__init__(parent)
        self.setWindowTitle("Check a measured span")
        self.board = board
        root = box(self, margin=18, gap=12)
        root.addWidget(label("Check a measured span", "heading"))
        root.addWidget(
            note(
                "Use a separate flat target. Measure the distance between two corner centers. We estimate pose from the other corners and check the two endpoints."
            )
        )
        self.target = button("", self.edit)
        root.addWidget(self.target)
        form = QFormLayout()
        form.setSpacing(8)
        self.first = spin(0, 0, board.corner_count - 1)
        self.second = spin(board.corner_count - 1, 0, board.corner_count - 1)
        self.distance = spin(0.0, 0.0, 1e7, 4)
        self.distance.setSpecialValueText("Enter length")
        self.uncertainty = spin(0.0, 0.0, 1e6, 4)
        self.tolerance = spin(0.0, 0.0, 1e6, 4)
        self.tolerance.setSpecialValueText("Report only")
        for title, widget in (
            ("First corner ID", self.first),
            ("Second corner ID", self.second),
            ("Measured distance (mm)", self.distance),
            ("Reference uncertainty (± mm)", self.uncertainty),
            ("Allowed error (mm)", self.tolerance),
        ):
            form.addRow(title, widget)
            widget.valueChanged.connect(self.refresh)
        root.addLayout(form)
        root.addWidget(
            note(
                "Use visible, repeatable IDs. A plain checkerboard can flip orientation. Prefer ChArUco for asymmetric measurements."
            )
        )
        row = box(row=True, gap=8)
        row.addStretch()
        row.addWidget(button("Cancel", self.reject))
        self.apply = button("Choose photos…", self.accept, role="primary")
        row.addWidget(self.apply)
        root.addLayout(row)
        self.refresh()

    def edit(self):
        dialog = BoardDialog(self, self.board)
        if dialog.exec():
            self.board = dialog.value()
            for w in (self.first, self.second):
                w.setMaximum(self.board.corner_count - 1)
            self.second.setValue(self.board.corner_count - 1)
            self.distance.setValue(0)
            self.refresh()

    def refresh(self):
        self.target.setText(self.board.label + "   ·   Edit check target")
        self.apply.setEnabled(
            self.first.value() != self.second.value() and self.distance.value() > 0
        )

    def value(self):
        return Reference(
            self.first.value(),
            self.second.value(),
            self.distance.value(),
            self.uncertainty.value(),
            self.tolerance.value() or None,
        )


class ValidationDialog(QDialog):
    """A separate image set never changes selection or parameters in the main window."""

    def __init__(self, parent, result):
        super().__init__(parent)
        self.result = result
        title = (
            "Validation on new synthetic photos"
            if result.get("synthetic_sample")
            else "Validation on new images"
        )
        self.setWindowTitle(title)
        self.resize(880, 660 if result.get("geometry") else 620)
        root = box(self, margin=18, gap=12)
        root.addWidget(label(title, "heading"))
        root.addWidget(
            label(
                f"Camera fixed · {result['independent_pose_groups']} new poses · "
                + (
                    "Using the fitted print shape"
                    if result.get("frozen_shape")
                    else "Assuming a flat print"
                )
                + f" · Working-area limit {result['assessment']['tolerance_px']:g} px",
                "muted",
            )
        )
        stats = frame()
        row = box(stats, row=True, margin=12, gap=24)
        for name, value in [
            ("VALIDATION RMS", f"{result['rms_px']:.4f} px"),
            ("FIT RMS", f"{result['training_rms_px']:.4f} px"),
            ("95% WITHIN", f"{result['p95_px']:.4f} px"),
            ("CHECKED", str(len(result["views"]))),
            ("SKIPPED", str(len(result["skipped"]))),
        ]:
            col = box(gap=5)
            col.addWidget(label(name, "caps"))
            col.addWidget(label(value, "metric"))
            row.addLayout(col, 1)
        root.addWidget(stats)
        split = result.get("crossfit")
        summary = sample_description(result["support"], result["assessment"]["tolerance_px"])
        text = "RMS gives more weight to large misses. P95 is the distance that covers about 95% of corners. "
        root.addWidget(note(text + summary, 840))
        if split:
            text = (
                f"Separate corners · {split['rms_px']:.4f} px RMS across {result['crossfit_views']} "
                f"of {len(result['views'])} photos. Each half locates the board for scoring the other half. "
                + sample_description(
                    result["crossfit_support"], result["assessment"]["tolerance_px"]
                )
            )
        else:
            text = "Too few visible corners for a separate prediction check. Include more of the board."
        if "refined" in result:
            text += f" Adaptive refinement gave {result['refined']['rms_px']:.4f} px RMS. The main scores use original detections."
        root.addWidget(note(text, 840))
        geometry = result.get("geometry")
        if geometry:
            passing = {True: "Within tolerance", False: "Outside tolerance", None: "Measured span"}[
                geometry["within_tolerance"]
            ]
            root.addWidget(
                label(
                    f"{passing}   ·   RMS {geometry['rms_mm']:.4f} mm   ·   "
                    f"Worst {geometry['max_abs_mm']:.4f} mm   ·   "
                    f"{len(geometry['checks'])} measured, {len(geometry['unavailable'])} unavailable",
                    "warning" if geometry["within_tolerance"] is False else "badge",
                )
            )
            root.addWidget(
                note(
                    "Positive length errors mean the measured span came out too long. The limit includes reference uncertainty.",
                    840,
                )
            )
        rows = result["views"] + result["skipped"]
        table = QTableWidget(len(rows), 7)
        self.photos = table
        table.setHorizontalHeaderLabels(
            [
                "Image",
                "Corners",
                "RMS · px",
                "Median · px",
                "P95 · px",
                "Max · px",
                "Separate RMS · px",
            ]
        )
        table.setColumnWidth(6, 148)
        table.horizontalHeaderItem(6).setToolTip(
            "Predict each corner using a board pose fitted only to other corners. A dash means insufficient points."
        )
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        table.verticalHeader().hide()
        table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        for i, view in enumerate(rows):
            table.setItem(i, 0, QTableWidgetItem(view["image"]))
            if view.get("possible_flex"):
                table.item(i, 0).setText("!  " + view["image"])
                table.item(i, 0).setToolTip("Possible print flex or motion. Inspect this photo.")
            if "reason" in view:
                table.setSpan(i, 1, 1, 6)
                item = QTableWidgetItem(view["reason"])
                item.setToolTip(view["reason"])
                table.setItem(i, 1, item)
            else:
                table.setItem(i, 1, QTableWidgetItem(str(view["corners"])))
                for j, key in enumerate(
                    ("rms_px", "median_px", "p95_px", "max_px", "crossfit_rms_px"), 2
                ):
                    table.setItem(
                        i, j, QTableWidgetItem(f"{view[key]:.4f}" if key in view else "—")
                    )
        root.addWidget(table, 1)
        if geometry:
            values = geometry["checks"] + geometry["unavailable"]
            spans = QTableWidget(len(values), 6)
            spans.setHorizontalHeaderLabels(
                ["Image", "Anchors", "Midpoint · px", "Depth · mm", "Length · mm", "Error · mm"]
            )
            spans.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            spans.verticalHeader().hide()
            spans.setEditTriggers(QAbstractItemView.NoEditTriggers)
            spans.setAlternatingRowColors(True)
            spans.setShowGrid(False)
            for i, check in enumerate(values):
                spans.setItem(i, 0, QTableWidgetItem(check["image"]))
                if "reason" in check:
                    spans.setSpan(i, 1, 1, 5)
                    spans.setItem(i, 1, QTableWidgetItem(check["reason"]))
                    continue
                spans.setItem(i, 1, QTableWidgetItem(str(check["anchors"])))
                x, y = check["midpoint_px"]
                spans.setItem(i, 2, QTableWidgetItem(f"{x:.1f}, {y:.1f}"))
                for j, key in enumerate(("depth_mm", "distance_mm", "error_mm"), 3):
                    spans.setItem(i, j, QTableWidgetItem(f"{check[key]:.4f}"))
            root.addWidget(spans, 1)
        actions = box(row=True, gap=10)
        issues = result["assessment"]["issues"]
        verdict = label(
            ("Review needed" if issues else "Pixel checks passed"),
            "warning" if issues else "badge",
        )
        verdict.setToolTip("\n".join(issues))
        actions.addWidget(verdict)
        actions.addWidget(button("Explain errors", self.explain, role="link"))
        self.inspect = button("Inspect photo", self.inspect_photo)
        actions.addWidget(self.inspect)
        table.currentCellChanged.connect(self.change_photo)
        table.cellDoubleClicked.connect(self.inspect_photo)
        if result["views"]:
            highest = max(range(len(result["views"])), key=lambda i: result["views"][i]["max_px"])
            table.selectRow(highest)
        self.change_photo(table.currentRow())
        actions.addStretch()
        actions.addWidget(button("Save JSON", self.save, symbol="export"))
        actions.addWidget(button("Close", self.accept, role="primary"))
        root.addLayout(actions)

    def change_photo(self, index, *_):
        paths = getattr(self.parent(), "validation_paths", ())
        self.inspect.setEnabled(
            0 <= index < len(self.result["views"])
            and 0 <= self.result["views"][index].get("source_index", -1) < len(paths)
        )

    def inspect_photo(self, *_):
        if self.inspect.isEnabled():
            row = self.result["views"][self.photos.currentRow()]
            path = self.parent().validation_paths[row["source_index"]]
            ValidationPhoto(self, path, self.result, row).exec()

    def explain(self):
        self.accept()
        self.parent().explain_errors()

    def save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save validation report", "validation.json", "JSON (*.json)"
        )
        if path:
            try:
                write_json_report(path, self.result, [getattr(self.parent(), "project", None)])
            except (ValueError, OSError) as error:
                QMessageBox.warning(self, "Cannot save report", str(error))
