"""Zoomable photo viewer with overlays in original sensor coordinates."""

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QDialog, QFrame, QToolTip, QWidget

from ..board import Board, View, read_image
from ..measurements import spacing
from .style import AQUA, GOLD, box, button, frame, label


class ImageCanvas(QWidget):
    focus_changed = Signal()

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumSize(230, 150)
        self.view = self.fit = self.index = None
        self.offsets = None
        self.image = QImage()
        self.mode = "Corners"
        self.drag = None
        self.reset()

    def clear(self):
        self.view = self.fit = self.index = None
        self.offsets = None
        self.image = QImage()
        self.reset()

    def show_view(self, view, board, fit, index):
        changed = self.view is not view or self.fit is not fit
        self.view, self.board, self.fit, self.index = view, board, fit, index
        self.offsets = fit.residuals[index] if index is not None else None
        if self.offsets is not None:
            self.error_scale = float(np.percentile(fit.errors, 95))
        self.load_image()
        if changed:
            self.reset()

    def set_mode(self, mode):
        self.focus_point = None
        self.focus_changed.emit()
        reload = "Undistorted" in (mode, self.mode)
        self.mode = mode
        if reload and self.view:
            self.load_image()
        self.update()

    def load_image(self):
        self.image = QImage()
        self.error = ""
        try:
            image = read_image(self.view.path)
            if self.mode == "Undistorted" and self.fit:
                image = self.fit.undistort(image)
            h, w = image.shape[:2]
            if self.view.size != (w, h):
                raise ValueError("Image dimensions changed. Detect the target again.")
            self.image = QImage(image.data, w, h, image.strides[0], QImage.Format_BGR888).copy()
        except (ValueError, OSError, cv.error) as error:
            self.error = str(error)
        self.update()

    def reset(self):
        self.focus_point = None
        self.focus_changed.emit()
        self.zoom = 1.0
        self.pan = QPointF()
        self.update()

    def scale(self):
        if self.image.isNull():
            return 1.0
        return (
            min(self.width() / self.image.width(), self.height() / self.image.height()) * self.zoom
        )

    def origin(self):
        return (
            QPointF(self.width(), self.height()) / 2
            + self.pan
            - QPointF(self.image.width(), self.image.height()) * (self.scale() / 2)
        )

    def actual_size(self):
        self.reset()
        self.zoom = 1.0 / self.scale()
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
        self.zoom = min(48.0, max(1.0, gain))
        if self.zoom > 1.0:
            center = (low + high + 1 - self.view.size) / 2
            self.pan = -QPointF(*(center * self.scale()))
        self.update()

    def inspect_corner(self, index):
        """Center a measured sensor pixel on the canvas. Keep a few neighbours visible."""
        self.reset()
        if self.image.isNull():
            return
        self.focus_point = index
        self.focus_changed.emit()
        offset = self.view.pixels[index] - self.view.pixels
        spacing = np.linalg.norm(offset, axis=1)
        pitch = max(1.0, float(np.min(spacing[spacing > 0], initial=200)))
        self.zoom = min(
            48.0, max(1.0, min(self.width(), self.height()) / (3 * pitch * self.scale()))
        )
        target = self.view.pixels[index] + 0.5 - np.asarray(self.view.size) / 2
        self.pan = -QPointF(*(target * self.scale()))
        self.update()

    def wheelEvent(self, event):
        before = self.zoom
        self.zoom = min(48, max(0.5, before * 1.2 ** (event.angleDelta().y() / 120)))
        distance = event.position() - QPointF(self.width(), self.height()) / 2
        self.pan = distance - (distance - self.pan) * (self.zoom / before)
        self.update()

    def mousePressEvent(self, event):
        self.drag = event.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, event):
        self.reset()

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.pan += event.position() - self.drag
            self.drag = event.position()
            self.update()
        elif self.view and len(self.view.ids) and self.mode not in ("Original", "Undistorted"):
            q = (event.position() - self.origin()) / self.scale()
            distances = np.linalg.norm(self.view.pixels - [q.x() - 0.5, q.y() - 0.5], axis=1)
            i = int(np.argmin(distances))
            if distances[i] * self.scale() < 9:
                x, y = self.view.pixels[i]
                text = f"Corner {self.view.ids[i]}  ·  ({x:.2f}, {y:.2f}) px"
                if self.offsets is not None:
                    dx, dy = self.offsets[i]
                    text += f"\nMissed by {np.hypot(dx, dy):.3f} px · horizontal {dx:+.3f}, vertical {dy:+.3f} px"
                    text += "\nPositive offsets point right and down."
                if self.view.raw_pixels is not None:
                    dx, dy = self.view.pixels[i] - self.view.original[i]
                    text += f"\nRefinement  ({dx:+.3f}, {dy:+.3f}) px"
                if self.view.information is not None:
                    eig = np.linalg.eigvalsh(self.view.information[i])
                    text += f"\nWeak / strong gradient  {np.sqrt(max(0, eig[0])):.2f} / {np.sqrt(max(0, eig[1])):.2f}"
                QToolTip.showText(event.globalPosition().toPoint(), text, self)
            else:
                QToolTip.hideText()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#132334"))
        if self.image.isNull():
            p.setPen(QColor("white"))
            p.drawText(
                self.rect().adjusted(16, 12, -16, -12),
                Qt.AlignCenter | Qt.TextWordWrap,
                getattr(self, "error", "") or "Choose an image",
            )
            p.end()
            return
        scale, origin = self.scale(), self.origin()
        rect = QRectF(
            origin.x(), origin.y(), self.image.width() * scale, self.image.height() * scale
        )
        p.setRenderHint(QPainter.SmoothPixmapTransform, scale < 1.8)
        p.drawImage(rect, self.image)
        p.setRenderHint(QPainter.Antialiasing)
        legend = ""
        if self.mode not in ("Original", "Undistorted") and len(self.view.ids):
            points = (self.view.pixels + 0.5) * scale + [origin.x(), origin.y()]
            if self.mode in ("Residuals", "Error colors") and self.offsets is not None:
                legend = self._errors(p, points)
            elif self.mode in ("Corners", "Corner IDs"):
                self._corners(p, points)
            elif self.mode == "Refinement" and self.view.raw_pixels is not None:
                shifts = self.view.pixels - self.view.original
                scale = max(0.05, float(np.percentile(np.linalg.norm(shifts, axis=1), 95)))
                for xy, delta in zip(points, shifts):
                    start = QPointF(*xy)
                    end = QPointF(*(xy + 15 * delta / scale))
                    p.setPen(QPen(QColor("#103347"), 3.5))
                    p.drawLine(start, end)
                    p.setPen(QPen(QColor(AQUA), 1.6))
                    p.drawLine(start, end)
                    p.setBrush(QColor(AQUA))
                    p.drawEllipse(end, 2.0, 2.0)
                legend = f"Refinement   ·   15 display px = {scale:.3f} px"
            elif self.mode == "Corner weights" and self.view.information is not None:
                values, vectors = np.linalg.eigh(self.view.information)
                mean = max(1e-6, float(np.median(values.mean(axis=1))))
                lengths = 5 / np.sqrt(np.clip(values / mean, 0.0625, 4))
                for xy, length, axes in zip(points, lengths, vectors):
                    p.save()
                    p.translate(QPointF(*xy))
                    p.rotate(np.rad2deg(np.arctan2(axes[1, 0], axes[0, 0])))
                    p.setPen(QPen(QColor(AQUA), 1.4))
                    p.setBrush(QColor(11, 44, 56, 150))
                    p.drawEllipse(QPointF(), *length)
                    p.restore()
                legend = "Larger axes indicate weaker local gradients"
        if legend:
            p.setBrush(QColor(12, 28, 44, 225))
            p.setPen(Qt.NoPen)
            legend = p.fontMetrics().elidedText(legend, Qt.ElideRight, self.width() - 40)
            p.drawRoundedRect(
                QRectF(10, self.height() - 36, p.fontMetrics().horizontalAdvance(legend) + 20, 26),
                5,
                5,
            )
            p.setPen(QColor("white"))
            p.drawText(20, self.height() - 18, legend)
        p.end()

    def _corners(self, p, points):
        coords = {int(i): QPointF(*v) for i, v in zip(self.view.ids, points)}
        stride = self.board.columns - 1
        p.setPen(QPen(QColor(29, 232, 178, 168), 1.2))
        for i, xy in coords.items():
            for d in (1, stride):
                if i + d in coords and (d != 1 or (i + 1) % stride):
                    p.drawLine(xy, coords[i + d])
        for i, xy in coords.items():
            p.setPen(QPen(QColor("#113738"), 1.2))
            p.setBrush(QColor(AQUA))
            p.drawEllipse(xy, 3.5, 3.5)
            if self.mode == "Corner IDs":
                r = QRectF(xy.x() + 4, xy.y() - 20, 27, 17)
                p.fillRect(r, QColor(10, 34, 46, 205))
                p.setPen(QColor("white"))
                p.drawText(r, Qt.AlignCenter, str(i))

    def _errors(self, p, points):
        residuals = self.offsets
        ref = max(self.error_scale, 1e-6)
        gain = 25.0 / ref
        for xy, error in zip(points, residuals):
            point = QPointF(*xy)
            fraction = min(1.0, np.linalg.norm(error) / ref)
            color = QColor.fromHsvF((1 - fraction) * 0.52, 0.86, 0.98)
            if self.mode == "Residuals":
                start = QPointF(*(xy - error * gain))
                p.setPen(QPen(QColor("#162938"), 4))
                p.drawLine(start, point)
                p.setPen(QPen(QColor("#ffb457"), 2))
                p.drawLine(start, point)
                p.setBrush(QColor(GOLD))
                p.drawEllipse(start, 2, 2)
                color = QColor(AQUA)
            p.setBrush(color)
            p.setPen(QPen(QColor("#132c40"), 1))
            p.drawEllipse(point, 4, 4)
        if self.focus_point is not None:
            i = self.focus_point
            point = QPointF(*points[i])
            p.setBrush(Qt.NoBrush)
            for color, width in (("#132c40", 5), ("#ffffff", 2)):
                p.setPen(QPen(QColor(color), width))
                p.drawEllipse(point, 13, 13)
            text = f"Corner {self.view.ids[i]}   ·   {np.linalg.norm(residuals[i]):.4f} px error"
            width = p.fontMetrics().horizontalAdvance(text) + 24
            rect = QRectF((self.width() - width) / 2, 10, width, 27)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(12, 28, 44, 230))
            p.drawRoundedRect(rect, 5, 5)
            p.setPen(QColor("white"))
            p.drawText(rect, Qt.AlignCenter, text)
        if self.mode == "Residuals":
            return f"Orange to teal  ·  25 screen px = {ref:.3f} image px"
        return f"Cyan to red  ·  0 to {ref:.3f} px (95th percentile)"


class ImagePanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        root = box(self)
        self.canvas = ImageCanvas()
        bar = frame("topline")
        tools = box(bar, row=True, margin=(13, 7, 8, 7), gap=5)
        tools.addWidget(label("Image", "heading"))
        tools.addStretch()
        self.mode = QComboBox()
        self.mode.addItems(
            [
                "Original",
                "Corners",
                "Corner IDs",
                "Error colors",
                "Residuals",
                "Undistorted",
                "Refinement",
                "Corner weights",
            ]
        )
        self.mode.setCurrentIndex(1)
        self.mode.setAccessibleName("Photo overlay")
        self.mode.setItemData(
            4,
            "Orange starts the magnified error line. Teal marks the detected corner.",
            Qt.ToolTipRole,
        )
        self.mode.currentTextChanged.connect(self.canvas.set_mode)
        tools.addWidget(self.mode)
        tools.addWidget(button("1∶1", self.canvas.actual_size, role="tool", tip="Actual pixels"))
        tools.addWidget(button("", self.canvas.reset, symbol="fit", role="tool", tip="Fit image"))
        root.addWidget(bar)
        root.addWidget(self.canvas, 1)
        self.caption = label("", "hint")
        self.caption.setMargin(7)
        self.caption.setMinimumWidth(0)
        root.addWidget(self.caption)
        self.canvas.focus_changed.connect(self.update_caption)

    def display(self, view, board, fit, index):
        self.mode.model().item(6).setEnabled(view.raw_pixels is not None)
        self.mode.model().item(7).setEnabled(view.information is not None)
        for i in (3, 4, 5):
            self.mode.model().item(i).setEnabled(
                index is not None or (i == 5 and fit is not None and view.size == fit.size)
            )
        if not self.mode.model().item(self.mode.currentIndex()).isEnabled():
            self.mode.setCurrentIndex(1)
        self.canvas.show_view(view, board, fit, index)
        self.update_caption()

    def update_caption(self):
        view = self.canvas.view
        if view is None:
            self.caption.clear()
            return
        index, board, fit = self.canvas.index, self.canvas.board, self.canvas.fit
        w, h = view.size
        info = (
            view.problem or f"{w} × {h} px     ·     {len(view.ids)} / {board.corner_count} corners"
        )
        if view.usable and view.quality.get("recovered"):
            info = f"Recovered · {view.quality['recovered']} · {len(view.ids)} corners"
        if index is not None:
            info += f"     ·     {fit.per_view[index]:.3f} px RMS"
            if self.canvas.focus_point is not None:
                dx, dy = fit.residuals[index][self.canvas.focus_point]
                info = (
                    f"Offset  {abs(dx):.3f} px {'right' if dx >= 0 else 'left'}, "
                    f"{abs(dy):.3f} px {'down' if dy >= 0 else 'up'}  ·  Double-click to reset"
                )
        self.caption.setText(
            self.caption.fontMetrics().elidedText(info, Qt.ElideRight, max(260, self.width() - 16))
        )
        self.caption.setToolTip(info)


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
        self.canvas.set_mode("Residuals")
        self.canvas.show_view(view, Board(**result["board"]), None, None)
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
            explanation + " The orange lines magnify the gap to each detected point in teal."
        )
        if evidence := self.row.get("possible_flex"):
            self.hint.setText(
                self.hint.text()
                + f" Possible flex or motion. Allowing this print to bend changed the separate-corner RMS from {evidence['rigid_rms_px']:.3f} to {evidence['flexible_rms_px']:.3f} px. Repeat with a rigid, still target."
            )
        self.locate()

    def locate(self):
        self.canvas.inspect_corner(self.worst if self.point is None else self.point)
