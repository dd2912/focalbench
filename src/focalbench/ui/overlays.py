"""Photo overlays and true-scale corner inspection in original sensor coordinates."""

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .style import AQUA

AMBER = "#ffb457"
DARK = "#132c40"
VIOLET = "#dda2ff"


def _ring(painter, center, radius):
    painter.setBrush(Qt.NoBrush)
    for color, width in ((DARK, 4), (AMBER, 2)):
        painter.setPen(QPen(QColor(color), width))
        painter.drawEllipse(center, radius, radius)


class CornerLens(QWidget):
    """Show native samples around a detection without exaggerating the residual."""

    def __init__(self, canvas):
        # Allow the lens to extend past the edge of a narrow split pane.
        super().__init__(canvas.window())
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.ensurePolished()
        self.canvas = canvas
        self.index = None

    def inspect(self, index, cursor):
        if self.index != index:
            self.index = index
            view, offsets = self.canvas.view, self.canvas.offsets
            x, y = view.pixels[index]
            self.lines = [
                (f"Corner {view.ids[index]}", "white"),
                (f"Detected   {x:.3f}, {y:.3f} px", AQUA),
            ]
            self.delta = None
            if offsets is not None:
                dx, dy = self.delta = offsets[index]
                self.lines += [
                    (f"Predicted  {x - dx:.3f}, {y - dy:.3f} px", AMBER),
                    (f"Δx {dx:+.3f}   Δy {dy:+.3f} px", "white"),
                    (f"Error   {np.hypot(dx, dy):.4f} px", "white"),
                ]
            if view.raw_pixels is not None:
                du, dv = view.pixels[index] - view.original[index]
                self.lines.append((f"Refined   {du:+.3f}, {dv:+.3f} px", VIOLET))
            if view.information is not None:
                weak, strong = np.sqrt(np.maximum(0, np.linalg.eigvalsh(view.information[index])))
                self.lines.append((f"Edge strength   {weak:.2f} / {strong:.2f}", "#b4cfdf"))
            fm = self.fontMetrics()
            self.resize(
                142 + max(fm.horizontalAdvance(s) for s, _ in self.lines),
                max(126, 20 + (fm.height() + 3) * len(self.lines)),
            )
            self.update()
        root = self.parentWidget()
        point = self.canvas.mapTo(root, cursor)
        x = point.x() + 18
        if x + self.width() > root.width():
            x = point.x() - self.width() - 18
        y = point.y() - self.height() // 2
        self.move(QPoint(max(0, x), max(0, min(y, root.height() - self.height()))))
        self.show()
        self.raise_()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor("#102537"))
        p.setPen(QColor("#7594a5"))
        p.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 8, 8)
        y = 10 + p.fontMetrics().ascent()
        for line, color in self.lines:
            p.setPen(QColor(color))
            p.drawText(128, y, line)
            y += p.fontMetrics().height() + 3

        # Match Qt pixel edges to OpenCV pixel centers. Widen the crop for big misses.
        patch = QRectF(10, (self.height() - 106) / 2, 106, 106)
        center = patch.center()
        x, y = self.canvas.view.pixels[self.index] + 0.5
        radius = 4 if self.delta is None else max(4, np.max(np.abs(self.delta)) * 1.25)
        source = QRectF(x - radius, y - radius, 2 * radius, 2 * radius)
        p.drawImage(patch, self.canvas.image, source)
        if self.delta is not None:
            predicted = center - QPointF(*self.delta) * (patch.width() / source.width())
            _ring(p, predicted, 8)
        for color, width in ((DARK, 4), (AQUA, 2)):
            p.setPen(QPen(QColor(color), width))
            for arm in (QPointF(5, 0), QPointF(0, 5)):
                p.drawLine(center - arm, center + arm)
        p.end()


def draw_grid(p, ids, points, stride):
    coords = {int(i): QPointF(*v) for i, v in zip(ids, points)}
    p.setPen(QPen(QColor(29, 232, 178, 168), 1.2))
    for i, xy in coords.items():
        for d in (1, stride):
            if i + d in coords and (d != 1 or (i + 1) % stride):
                p.drawLine(xy, coords[i + d])


def draw_weights(p, points, information):
    values, vectors = np.linalg.eigh(information)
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


def draw_vectors(p, points, deltas, color):
    """The detected point stays fixed. Extend the line back to the scaled source."""
    for xy, delta in zip(points, deltas):
        start, end = QPointF(*(xy - delta)), QPointF(*xy)
        for ink, width in ((DARK, 4), (color, 2)):
            p.setPen(QPen(QColor(ink), width))
            p.drawLine(start, end)
        if color == AMBER:
            _ring(p, start, 3)
        else:
            p.setBrush(QColor(color))
            p.drawRect(QRectF(start.x() - 2, start.y() - 2, 4, 4))


def error_color(fraction):
    return QColor.fromHsvF((1 - float(fraction)) * 0.52, 0.86, 0.98)


def draw_legend(p, height, gain, p95_px):
    """Match the actual shape and color of each marker, in one compact strip."""
    p.save()
    font = p.font()
    font.setPixelSize(12)
    p.setFont(font)
    items = []
    if gain:
        items.extend(
            [
                ("○ Predicted", AMBER),
                ("→", "white"),
                ("● Detected", AQUA if p95_px is None else "white"),
            ]
        )
    if p95_px is not None:
        items.extend([("0", "white"), ("", None), (f"{p95_px:.3f} px", "white")])
    elif gain:
        items.append((f"Gap ×{gain}", "white"))
    widths = [p.fontMetrics().horizontalAdvance(text) if text else 54 for text, _ in items]
    p.translate(8, height - 31)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(12, 28, 44, 230))
    p.drawRoundedRect(QRectF(0, 0, sum(widths) + 8 * len(items) + 8, 23), 5, 5)
    x = 8
    for (text, color), width in zip(items, widths):
        if color:
            p.setPen(QColor(color))
            p.drawText(x, 16, text)
        else:
            gradient = QLinearGradient(x, 0, x + width, 0)
            for fraction in np.linspace(0, 1, 9):
                gradient.setColorAt(fraction, error_color(fraction))
            p.fillRect(QRectF(x, 9, width, 6), gradient)
        x += width + 8
    p.restore()


def draw_detections(p, points, ids, fractions):
    p.save()
    font = p.font()
    font.setPixelSize(11)
    p.setFont(font)
    for i, xy in enumerate(points):
        color = QColor(AQUA) if fractions is None else error_color(fractions[i])
        p.setBrush(color)
        p.setPen(QPen(QColor(DARK), 1.2))
        p.drawEllipse(QPointF(*xy), 3.5, 3.5)
        if ids is not None:
            text = str(ids[i])
            rect = QRectF(xy[0] + 3, xy[1] - 16, p.fontMetrics().horizontalAdvance(text) + 4, 14)
            p.fillRect(rect, QColor(10, 34, 46, 205))
            p.setPen(QColor("white"))
            p.drawText(rect, Qt.AlignCenter, text)
    p.restore()
