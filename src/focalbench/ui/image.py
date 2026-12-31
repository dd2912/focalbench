"""Zoomable photo viewer with overlays in original sensor coordinates."""

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QWidget,
)

from ..board import Board, View, read_image
from ..measurements import spacing
from .overlays import (
    AMBER,
    VIOLET,
    CornerLens,
    draw_detections,
    draw_grid,
    draw_legend,
    draw_vectors,
    draw_weights,
)
from .style import AQUA, MUTED, box, button, frame, icon, label

CORRECTED_MODES = ("Undistorted", "Split view")


def _photo(image):
    h, w = image.shape[:2]
    return QImage(image.data, w, h, image.strides[0], QImage.Format_BGR888)


class ImageCanvas(QWidget):
    viewport_changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumSize(230, 130)
        self.mode = "Original"
        self.layers = {"Corners"}
        self.magnification = 1
        self.lens = None
        self.clear()

    def clear(self):
        self.view = self.fit = self.index = None
        self.offsets = self.source_bgr = None
        self.image = QImage()
        self.corrected = QImage()
        self.error = ""
        self.set_mode("Original")
        self.reset()

    def show_view(self, view, board, fit, index):
        changed = self.view is not view or self.fit is not fit
        self.view, self.board, self.fit, self.index = view, board, fit, index
        self.offsets = fit.residuals[index] if index is not None else None
        if self.offsets is not None:
            self.error_scale = float(np.percentile(fit.errors, 95))
        if changed:
            self.source_bgr = None
            self.image = QImage()
            self.corrected = QImage()
            self.error = ""
            try:
                image = read_image(view.path)
                if view.size != image.shape[:2][::-1]:
                    raise ValueError("Image dimensions changed. Detect the target again.")
                self.source_bgr = image
                self.image = _photo(image)
            except (ValueError, OSError, cv.error) as error:
                self.error = str(error)
            self.reset()

    def set_mode(self, mode):
        self.hide_lens()
        self.focus_point = self.drag = None
        self.sliding = False
        self.unsetCursor()
        self.setFocusPolicy(Qt.StrongFocus if mode == "Split view" else Qt.NoFocus)
        self.mode = mode
        if mode in CORRECTED_MODES and self.corrected.isNull() and not self.image.isNull():
            try:
                self.corrected = _photo(self.fit.undistort(self.source_bgr)).copy()
            except (ValueError, cv.error) as error:
                self.error = str(error)
        self.viewport_changed.emit()
        self.update()

    def reset(self):
        self.hide_lens()
        self.drag = None
        self.sliding = False
        self.split = 0.5
        self.focus_point = None
        self.fixed_scale = None
        self.pan = QPointF()
        self.viewport_changed.emit()
        self.update()

    def fit_scale(self):
        if self.image.isNull():
            return 1.0
        return min(self.width() / self.image.width(), self.height() / self.image.height())

    def scale(self):
        return self.fixed_scale or self.fit_scale()

    @property
    def zoom(self):
        return self.scale() / self.fit_scale()

    def origin(self):
        # Pan is in image pixels so the same point stays centered through resizes.
        center = QPointF(self.image.width(), self.image.height()) / 2
        return QPointF(self.width(), self.height()) / 2 + (self.pan - center) * self.scale()

    def resizeEvent(self, event):
        self.hide_lens()
        self.viewport_changed.emit()

    def actual_size(self):
        self.reset()
        self.fixed_scale = 1.0
        self.viewport_changed.emit()
        self.update()

    def inspect_grid(self):
        """Fit every detected crossing and about one surrounding square in the canvas."""
        self.reset()
        if self.image.isNull() or not self.view.usable:
            return
        pitch = spacing(self.view, self.board)
        finite = pitch[np.isfinite(pitch) & (pitch > 0)]
        margin = max(4.0, float(np.median(finite)) if len(finite) else 0.0)
        low, high = self.view.pixels.min(axis=0), self.view.pixels.max(axis=0)
        w, h = high - low + 2 * margin
        gain = float(min(self.width() / w, self.height() / h) / self.scale())
        self.fixed_scale = min(48.0, max(1.0, gain)) * self.fit_scale()
        if self.zoom > 1.0:
            center = (low + high + 1 - self.view.size) / 2
            self.pan = -QPointF(*center)
        self.viewport_changed.emit()
        self.update()

    def inspect_corner(self, index):
        """Center a measured sensor pixel on the canvas. Keep a few neighbours visible."""
        self.reset()
        if self.image.isNull():
            return
        self.focus_point = index
        offset = self.view.pixels[index] - self.view.pixels
        spacing = np.linalg.norm(offset, axis=1)
        pitch = float(np.min(spacing[spacing > 0], initial=200))
        # Keep both ends of the selected line visible even for a large outlier.
        gap = float(np.linalg.norm(self.offsets[index])) * self.magnification
        span = 3 * max(1.0, pitch, gap)
        self.fixed_scale = min(
            48.0 * self.fit_scale(),
            max(self.fit_scale(), min(self.width(), self.height()) / span),
        )
        target = self.view.pixels[index] + 0.5 - np.asarray(self.view.size) / 2
        self.pan = -QPointF(*target)
        self.viewport_changed.emit()
        self.update()

    def wheelEvent(self, event):
        self.hide_lens()
        before = self.scale()
        fit = self.fit_scale()
        scale = before * 1.2 ** (event.angleDelta().y() / 120)
        # Even very large photos should zoom beyond one sensor pixel per screen pixel.
        self.fixed_scale = min(max(8.0, 48 * fit), max(0.5 * fit, scale))
        distance = event.position() - QPointF(self.width(), self.height()) / 2
        self.pan += distance * (1 / self.scale() - 1 / before)
        self.viewport_changed.emit()
        self.update()

    def mousePressEvent(self, event):
        self.hide_lens()
        if self.on_divider(event):
            self.sliding = True
            self.setCursor(Qt.SplitHCursor)
            return
        self.drag = event.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.sliding = False
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event):
        self.reset()

    def mouseMoveEvent(self, event):
        if self.sliding:
            self.move_divider(event.position().x() / self.width())
        elif self.drag is not None:
            self.pan += (event.position() - self.drag) / self.scale()
            self.drag = event.position()
            self.update()
        elif self.mode == "Split view":
            self.setCursor(Qt.SplitHCursor if self.on_divider(event) else Qt.OpenHandCursor)
        elif (
            self.mode == "Original"
            and self.layers
            and self.view
            and len(self.view.ids)
            and not self.image.isNull()
        ):
            q = (event.position() - self.origin()) / self.scale()
            distances = np.linalg.norm(self.view.pixels - [q.x() - 0.5, q.y() - 0.5], axis=1)
            i = int(np.argmin(distances))
            if distances[i] * self.scale() < 9:
                if self.lens is None:
                    self.lens = CornerLens(self)
                self.lens.inspect(i, event.position().toPoint())
            else:
                self.hide_lens()

    def hide_lens(self):
        if self.lens is not None:
            self.lens.hide()
            self.lens.deleteLater()
            self.lens = None

    def leaveEvent(self, event):
        self.hide_lens()

    def hideEvent(self, event):
        self.hide_lens()

    def on_divider(self, event):
        return (
            self.mode == "Split view"
            and not self.corrected.isNull()
            and abs(event.position().x() - self.split * self.width()) <= 15
        )

    def move_divider(self, fraction):
        self.split = min(0.97, max(0.03, fraction))
        self.update()

    def keyPressEvent(self, event):
        if self.mode == "Split view" and event.key() in (Qt.Key_Left, Qt.Key_Right):
            self.move_divider(self.split + (0.04 if event.key() == Qt.Key_Right else -0.04))
        else:
            super().keyPressEvent(event)

    def draw_split(self, painter, rect):
        """Clip in viewport coordinates so both images share one zoom and pan."""
        x = round(self.width() * self.split)
        painter.save()
        painter.setClipRect(x, 0, self.width() - x, self.height())
        painter.drawImage(rect, self.corrected)
        painter.restore()
        dark = QColor(11, 31, 48, 226)
        painter.setPen(QPen(dark, 4))
        painter.drawLine(x, 0, x, self.height())
        painter.setPen(QPen(QColor(AQUA), 2))
        painter.drawLine(x, 0, x, self.height())
        painter.setBrush(dark)
        y = self.height() // 2
        painter.drawEllipse(QPointF(x, y), 14, 14)
        painter.setPen(QPen(QColor("white"), 1.8))
        for sign in (-1, 1):
            for dy in (-4, 4):
                painter.drawLine(x + 7 * sign, y, x + 3 * sign, y + dy)
        for text, left in (("Original", True), ("Undistorted", False)):
            width = painter.fontMetrics().horizontalAdvance(text) + 20
            if width + 16 > (x if left else self.width() - x):
                continue
            tag = QRectF(9 if left else self.width() - width - 9, 10, width, 25)
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(tag, 5, 5)
            painter.setPen(QColor("white"))
            painter.drawText(tag, Qt.AlignCenter, text)

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#132334"))
        if self.image.isNull() or (self.mode in CORRECTED_MODES and self.corrected.isNull()):
            p.setPen(QColor("white"))
            p.drawText(
                self.rect().adjusted(16, 12, -16, -12),
                Qt.AlignCenter | Qt.TextWordWrap,
                self.error or "Choose an image",
            )
            p.end()
            return
        scale, origin = self.scale(), self.origin()
        rect = QRectF(
            origin.x(), origin.y(), self.image.width() * scale, self.image.height() * scale
        )
        p.setRenderHint(QPainter.SmoothPixmapTransform, scale < 1.8)
        p.drawImage(rect, self.corrected if self.mode == "Undistorted" else self.image)
        p.setRenderHint(QPainter.Antialiasing)
        if self.mode == "Split view":
            self.draw_split(p, rect)
        elif self.mode == "Original" and self.layers and len(self.view.ids):
            points = (self.view.pixels + 0.5) * scale + [origin.x(), origin.y()]
            self.draw_overlays(p, points)
        p.end()

    def draw_overlays(self, p, points):
        layers = self.layers
        if "Corners" in layers:
            draw_grid(p, self.view.ids, points, self.board.columns - 1)
        if "Corner weights" in layers:
            draw_weights(p, points, self.view.information)
        if "Refinement" in layers:
            shifts = self.view.pixels - self.view.original
            draw_vectors(p, points, shifts * (self.scale() * self.refinement_gain), VIOLET)
        if "Residuals" in layers:
            # Residuals are measured minus projected, in original image pixels.
            draw_vectors(p, points, self.offsets * (self.scale() * self.magnification), AMBER)
        fractions = None
        if "Error colors" in layers:
            errors = np.linalg.norm(self.offsets, axis=1)
            fractions = np.minimum(errors / max(self.error_scale, 1e-6), 1)
        draw_detections(p, points, self.view.ids if "IDs" in layers else None, fractions)
        if self.focus_point is not None:
            i = self.focus_point
            point = QPointF(*points[i])
            p.setBrush(Qt.NoBrush)
            for color, width in (("#132c40", 5), ("#ffffff", 2)):
                p.setPen(QPen(QColor(color), width))
                p.drawEllipse(point, 13, 13)
            text = f"Corner {self.view.ids[i]}   ·   {np.linalg.norm(self.offsets[i]):.4f} px error"
            width = p.fontMetrics().horizontalAdvance(text) + 20
            rect = QRectF(8, 8, width, 24)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(12, 28, 44, 226))
            p.drawRoundedRect(rect, 5, 5)
            p.setPen(QColor("white"))
            p.drawText(rect, Qt.AlignCenter, text)
        if "Residuals" in layers or fractions is not None:
            draw_legend(
                p,
                self.height(),
                self.magnification if "Residuals" in layers else None,
                self.error_scale if fractions is not None else None,
            )


def auto_gain(size, p95_px):
    """Make a typical large gap span 4% of the short image side, at any zoom."""
    return max(1, min(500, round(0.04 * min(size) / max(p95_px, 1e-6))))


class ResidualScale(QWidget):
    """A constant image-space multiplier, also used for frozen validation results."""

    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        row = box(self, row=True, margin=(10, 0, 10, 5), gap=8)
        row.addWidget(label("Error scale", "muted"))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setObjectName("errorScale")
        self.value = QSpinBox()
        self.value.setSuffix("×")
        self.value.setObjectName("errorScale")
        for control in (self.slider, self.value):
            control.setRange(1, 500)
            control.setAccessibleName("Residual magnification")
            control.setToolTip("1× shows the true gap. 100× draws it 100 times larger at any zoom.")
        row.addWidget(self.slider, 1)
        row.addWidget(self.value)
        self.auto = QCheckBox("Auto")
        self.auto.setChecked(True)
        self.auto.setToolTip("Choose a scale from the 95th percentile error across all photos.")
        row.addWidget(self.auto)
        self.slider.valueChanged.connect(self.value.setValue)
        self.value.valueChanged.connect(self.apply)
        self.auto.toggled.connect(self.refresh)

    def refresh(self):
        if self.auto.isChecked() and self.canvas.offsets is not None:
            self.value.setValue(auto_gain(self.canvas.view.size, self.canvas.error_scale))

    def apply(self, gain):
        self.slider.setValue(gain)
        self.canvas.magnification = gain
        if gain != auto_gain(self.canvas.view.size, self.canvas.error_scale):
            self.auto.setChecked(False)
        self.canvas.update()


OVERLAYS = {
    "Corners": "Connect neighboring detections on the target.",
    "IDs": "Show the target ID at each detected corner.",
    "Residuals": "The orange ring shows the prediction at the chosen error scale. Hover over a dot for the true gap.",
    "Error colors": "Color detections from cyan at zero error to red at or above the run's 95th percentile.",
    "Refinement": "Purple squares show the original detector locations with magnified shifts.",
    "Corner weights": "Longer ellipse axes mean weaker gradients in that direction.",
}


class ImagePanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.viewer = frame()
        box(self).addWidget(self.viewer)
        self.fullscreen = None
        root = box(self.viewer)
        self.canvas = ImageCanvas()
        bar = frame("topline")
        tools = box(bar, row=True, margin=(8, 6, 8, 6), gap=3)
        self.title = label("Image", "heading")
        tools.addWidget(self.title)
        tools.addStretch()
        self.fit_hint = label("Calibrate for split view", "hint")
        tools.addWidget(self.fit_hint)
        self.views = {}
        group = QButtonGroup(self)
        for name in ("Original", *CORRECTED_MODES):
            choice = button(
                name, role="photoView", symbol="split" if name == "Split view" else None
            )
            choice.setCheckable(True)
            group.addButton(choice)
            tools.addWidget(choice)
            self.views[name] = choice
        group.buttonClicked.connect(lambda selected: self.select_view(selected.text()))
        self.views["Original"].setChecked(True)
        tools.addStretch()
        tools.addWidget(button("1∶1", self.canvas.actual_size, role="tool", tip="Actual pixels"))
        tools.addWidget(button("Fit", self.canvas.reset, role="tool", tip="Fit image and reset"))
        self.expand = button("", self.toggle_fullscreen, symbol="expand", role="tool")
        self.expand.setAccessibleName("Toggle full screen")
        self.expand.setToolTip("Full screen (F11)")
        tools.addWidget(self.expand)
        QShortcut(Qt.Key_F11, self.viewer, self.toggle_fullscreen)
        root.addWidget(bar)
        root.addWidget(self.canvas, 1)

        self.overlays = {}
        self.rows = {}
        for heading, names in (
            ("Overlays", ("Corners", "IDs", "Residuals", "Error colors")),
            ("Advanced", ("Refinement", "Corner weights")),
        ):
            row = QWidget()
            layout = box(row, row=True, margin=(10, 6, 10, 6), gap=12)
            title = label(heading.upper(), "caps")
            layout.addWidget(title)
            for name in names:
                check = QCheckBox(name)
                check.setObjectName("overlay")
                check.setToolTip(OVERLAYS[name])
                check.setChecked(name == "Corners")
                check.toggled.connect(self.update_layers)
                self.overlays[name] = check
                layout.addWidget(check)
            layout.addStretch()
            root.addWidget(row)
            self.rows[row] = names
            if heading == "Overlays":
                self.overlay_title = title
                self.lens_hint = label("Hover to inspect", "hint")
                layout.addWidget(self.lens_hint)
        self.scale = ResidualScale(self.canvas)
        root.addWidget(self.scale)

        status = frame("footer")
        footer = box(status, row=True, margin=(10, 5, 10, 5), gap=8)
        self.caption = label("", "hint")
        self.caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self.caption, 1)
        self.zoom_label = label("", "hint")
        footer.addWidget(self.zoom_label)
        root.addWidget(status)
        self.canvas.viewport_changed.connect(self.update_caption)
        self.clear()

    def clear(self):
        self.canvas.clear()
        self.available = set()
        self.fit_hint.hide()
        for choice in self.views.values():
            choice.hide()
        self.show_overlay("Corners")
        self.scale.auto.setChecked(True)

    def display(self, view, board, fit, index):
        self.canvas.show_view(view, board, fit, index)
        can_correct = fit is not None and view.size == fit.size and not self.canvas.image.isNull()
        self.fit_hint.setVisible(fit is None and not self.canvas.image.isNull())
        for choice in self.views.values():
            choice.setVisible(can_correct)
        self.available = set()
        if len(view.ids) and not self.canvas.image.isNull():
            self.available.update(("Corners", "IDs"))
            if index is not None:
                self.available.update(("Residuals", "Error colors"))
            if view.raw_pixels is not None:
                self.available.add("Refinement")
                shifts = np.linalg.norm(view.pixels - view.original, axis=1)
                self.canvas.refinement_gain = auto_gain(view.size, np.percentile(shifts, 95))
                self.overlays["Refinement"].setText(f"Refinement ×{self.canvas.refinement_gain}")
            if view.information is not None:
                self.available.add("Corner weights")
        self.scale.refresh()
        if (
            fit is None
            and self.overlays["Residuals"].isChecked()
            and not any(self.overlays[name].isChecked() for name in self.available)
        ):
            self.show_overlay("Corners")
            return
        self.select_view(self.canvas.mode if can_correct else "Original")

    def select_view(self, name):
        self.views[name].setChecked(True)
        self.canvas.set_mode(name)
        shown = self.available if name == "Original" else set()
        for key, check in self.overlays.items():
            check.setVisible(key in shown)
        for row, names in self.rows.items():
            row.setVisible(bool(shown.intersection(names)))
        self.update_layers()
        if name == "Split view":
            self.canvas.setFocus()

    def show_overlay(self, name):
        """Open a single diagnostic layer from the error or detection review."""
        for key, check in self.overlays.items():
            check.setChecked(name == key)
        self.select_view("Original")

    def update_layers(self):
        canvas = self.canvas
        canvas.hide_lens()
        canvas.layers = {
            name
            for name, check in self.overlays.items()
            if check.isChecked() and not check.isHidden()
        }
        self.scale.setVisible("Residuals" in canvas.layers)
        if "Residuals" not in canvas.layers:
            canvas.focus_point = None
        self.update_caption()
        canvas.update()

    def update_caption(self):
        canvas = self.canvas
        self.title.setVisible(canvas.width() >= 460 or self.views["Original"].isHidden())
        self.overlay_title.setVisible(canvas.width() >= 460)
        self.lens_hint.setVisible(canvas.width() >= 560 and bool(canvas.layers))
        view = canvas.view
        if view is None:
            self.caption.clear()
            self.zoom_label.clear()
            return
        index, board, fit = canvas.index, canvas.board, canvas.fit
        w, h = view.size
        info = view.problem or f"{w} × {h}   ·   {len(view.ids)}/{board.corner_count} corners"
        if view.usable and view.quality.get("recovered"):
            info = f"Recovered · {view.quality['recovered']} · {len(view.ids)} corners"
        if index is not None:
            info += f"   ·   {fit.per_view[index]:.3f} px RMS"
            if canvas.focus_point is not None:
                dx, dy = canvas.offsets[canvas.focus_point]
                info = f"Δx {dx:+.3f}   Δy {dy:+.3f} px   ·   Double-click to reset"
        if canvas.mode == "Split view":
            info = "Drag the divider or use ← →   ·   Double-click to reset"
        self.zoom_label.setText(f"Zoom {canvas.scale():.0%}" if not canvas.image.isNull() else "")
        space = canvas.width() - 30 - self.zoom_label.sizeHint().width()
        self.caption.setText(self.caption.fontMetrics().elidedText(info, Qt.ElideRight, space))
        self.caption.setToolTip(info)

    def toggle_fullscreen(self):
        if self.fullscreen is not None:
            self.fullscreen.close()
            return
        self.fullscreen = QDialog(self)
        self.fullscreen.setWindowTitle("Image · FocalBench")
        self.fullscreen.setModal(True)
        self.fullscreen.finished.connect(self.restore_panel)
        box(self.fullscreen).addWidget(self.viewer)
        self.expand.setIcon(icon("collapse", MUTED))
        self.expand.setToolTip("Exit full screen (Esc or F11)")
        self.fullscreen.showFullScreen()

    def restore_panel(self):
        self.layout().addWidget(self.viewer)
        self.viewer.show()
        self.expand.setIcon(icon("expand", MUTED))
        self.expand.setToolTip("Full screen (F11)")
        self.fullscreen.deleteLater()
        self.fullscreen = None
        self.window().activateWindow()
        (self.canvas if self.canvas.mode == "Split view" else self.expand).setFocus()


class ValidationPhoto(QDialog):
    """Inspect a frozen prediction on a validation photo without adding it to the fit."""

    def __init__(self, parent, path, result, row, *, point=None, separate=False):
        super().__init__(parent)
        self.setWindowTitle("Validation · " + row["image"])
        self.resize(800, 570)
        self.result, self.row = result, row
        self.point = point
        root = box(self, gap=10, margin=14)
        top = box(row=True, gap=10)
        name = label(row["image"], "heading")
        name.setMinimumWidth(0)
        name.setToolTip(row["image"])
        top.addWidget(name, 1)
        self.method = QComboBox()
        self.method.setAccessibleName("Corners used to locate the board")
        self.method.addItem("All corners")
        if "crossfit_rms_px" in row:
            self.method.addItem("Separate corners")
        top.addWidget(self.method)
        if point is not None:
            top.addWidget(button("Selected corner", self.locate))
        top.addWidget(button("Photo maximum", lambda: self.canvas.inspect_corner(self.worst)))
        self.canvas = ImageCanvas()
        top.addWidget(button("Fit image", self.canvas.reset))
        root.addLayout(top)
        root.addWidget(self.canvas, 1)
        view = View(
            path,
            tuple(result["image_size_px"]),
            np.asarray(row["corner_ids"]),
            np.asarray(row["measured_px"], dtype=float),
        )
        self.canvas.layers = {"Residuals"}
        self.canvas.show_view(view, Board(**result["board"]), None, None)
        self.scale = ResidualScale(self.canvas)
        root.addWidget(self.scale)
        self.detail = label("", "value")
        self.detail.setWordWrap(True)
        root.addWidget(self.detail)
        self.hint = label("", "muted")
        self.hint.setWordWrap(True)
        root.addWidget(self.hint)
        actions = box(row=True, gap=8)
        actions.addWidget(
            label("Scroll to zoom. Drag to pan. Hover over a corner for its error.", "hint")
        )
        actions.addStretch()
        actions.addWidget(button("Close", self.accept, role="primary"))
        root.addLayout(actions)
        self.method.setCurrentIndex(int(separate))
        self.method.currentIndexChanged.connect(self.change)
        self.change(self.method.currentIndex())

    def showEvent(self, event):
        super().showEvent(event)
        self.locate()

    def change(self, separate):
        prefix = "crossfit_" if separate else ""
        self.canvas.offsets = np.asarray(self.row[prefix + "residual_measured_minus_projected_px"])
        self.canvas.error_scale = (self.result["crossfit"] if separate else self.result)["p95_px"]
        self.scale.refresh()
        errors = np.linalg.norm(self.canvas.offsets, axis=1)
        self.worst = int(np.argmax(errors))
        self.detail.setText(
            f"Photo RMS {self.row[prefix + 'rms_px']:.4f} px   ·   "
            f"Largest miss {errors[self.worst]:.4f} px at corner {self.row['corner_ids'][self.worst]}"
        )
        explanation = (
            "Each prediction uses other corners to locate the board."
            if separate
            else "All visible corners help locate the board."
        )
        self.hint.setText(
            explanation
            + " The orange ring shows the prediction at the selected error scale. Teal marks the detection."
        )
        if evidence := self.row.get("possible_flex"):
            self.hint.setText(
                self.hint.text()
                + f" Possible flex or motion. Allowing this print to bend changed the separate-corner RMS from {evidence['rigid_rms_px']:.3f} to {evidence['flexible_rms_px']:.3f} px. Repeat with a rigid, still target."
            )
        self.locate()

    def locate(self):
        self.canvas.inspect_corner(self.worst if self.point is None else self.point)
