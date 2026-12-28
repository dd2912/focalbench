"""Linked, inspectable diagnostics. All quantities are computed from the current fit."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFrame,
    QHeaderView,
    QSizePolicy,
    QStackedWidget,
    QTabBar,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QWidget,
)

from ..calibration import shape_profile
from ..quality import error_details, projection_samples
from .style import BLUE, GOLD, INK, LINE, MUTED, TEAL, box, button, frame, label


def blend(first, last, fraction):
    start, end = QColor(first), QColor(last)
    a, b = np.array(start.getRgbF()[:3]), np.array(end.getRgbF()[:3])
    return QColor.fromRgbF(*(a + (b - a) * np.clip(fraction, 0, 1)))


def _text(p, x, y, text, color=MUTED, align=Qt.AlignLeft, width=190, bold=False, size=12):
    font = p.font()
    font.setPixelSize(size)
    font.setBold(bold)
    p.setFont(font)
    p.setPen(QColor(color))
    p.drawText(QRectF(x, y - 10, width, 20), align | Qt.AlignVCenter, text)


def _line(p, x, y, u, v, color=LINE, width=1, dashed=False):
    pen = QPen(QColor(color), width)
    if dashed:
        pen.setStyle(Qt.DashLine)
    p.setPen(pen)
    p.drawLine(QPointF(x, y), QPointF(u, v))


class Chart(QWidget):
    selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumHeight(134)
        self.fit = None
        self.index = None
        self.mode = 0
        self.by_area = False
        self.details = {}
        self.samples = None
        self.hits = []

    def mousePressEvent(self, event):
        for rect, _, index in self.hits:
            if index is not None and rect.contains(event.position()):
                self.selected.emit(index)
                break

    def mouseMoveEvent(self, event):
        for rect, msg, index in self.hits:
            if rect.contains(event.position()):
                self.setCursor(Qt.PointingHandCursor if index is not None else Qt.ArrowCursor)
                QToolTip.showText(event.globalPosition().toPoint(), msg, self)
                return
        self.unsetCursor()
        QToolTip.hideText()

    def paintEvent(self, _):
        self.hits.clear()
        if not self.fit:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        draw = (
            self._errors,
            self._field,
            self._coverage,
            self._correlation,
            self._projection,
            self._cost,
            None,
            self._bow,
            self._warp,
        )[self.mode]
        draw(p)
        p.end()

    def _errors(self, p):
        w, h = self.width(), self.height()
        split = round(w * 0.62)
        _text(p, 16, 19, "RMS by photo  ·  px", INK, bold=True)
        _line(p, split - 178, 19, split - 152, 19, "#203c54", 1.35, True)
        _text(p, split - 144, 19, f"All photos   {self.fit.rms:.3f} px", width=141)
        _line(p, split, 12, split, h - 12)
        values = self.fit.per_view
        ymax = max(float(values.max()) * 1.14, 1e-6)
        top, base, left, right = 39, h - 34, 60, split - 19
        for value in np.linspace(0, ymax, 4 if h < 151 else 5):
            y = base - value / ymax * (base - top)
            _line(p, left, y, right, y)
            _text(p, 1, y, f"{value:.3f}", align=Qt.AlignRight, width=51, size=11)
        step = (right - left) / len(values)
        stride = max(1, int(np.ceil(32 / step)))
        for i, value in enumerate(values):
            x = left + step * (i + 0.5)
            height = (base - top) * value / ymax
            bw = min(46, max(1, step * 0.66))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(GOLD if i == self.index else "#15968c"))
            p.drawRoundedRect(
                QRectF(x - bw / 2, base - height, bw, height), min(3, bw / 4), min(3, bw / 4)
            )
            if i % stride == 0:
                _text(p, x - 24, base + 14, f"{i + 1:02d}", align=Qt.AlignCenter, width=48, size=11)
            self.hits.append(
                (
                    QRectF(x - step / 2, top, step, base - top + 24),
                    f"{self.fit.views[i].path.name} · {value:.4f} px RMS",
                    i,
                )
            )
        y = base - self.fit.rms / ymax * (base - top)
        _line(p, left, y, right, y, "#203c54", 1.35, True)
        _text(p, split + 16, 19, "Corner offsets  ·  px", INK, bold=True)
        side = min(w - split - 91, h - 66)
        cx, cy = (w + split) / 2, h / 2
        bounds = max(float(self.fit.errors.max()), 1e-5)
        for step in (-0.5, -0.25, 0, 0.25, 0.5):
            v = step * side
            color = "#95a9b9" if step == 0 else "#e1e9ef"
            _line(p, cx + v, cy - side / 2, cx + v, cy + side / 2, color)
            _line(p, cx - side / 2, cy + v, cx + side / 2, cy + v, color)
        for i, r in enumerate(self.fit.residuals):
            if i != self.index:
                self._scatter(p, r, cx, cy, side, bounds, False)
        if self.index is not None:
            self._scatter(p, self.fit.residuals[self.index], cx, cy, side, bounds, True)
        for sign in (-1, 1):
            x = cx + sign * side / 2
            _text(
                p,
                x - 36,
                cy + side / 2 + 13,
                f"{sign * bounds:+.3f}",
                align=Qt.AlignCenter,
                width=72,
                size=11,
            )
        _text(p, cx - 10, cy + side / 2 + 13, "Δu", width=26, size=11)
        _text(p, cx + side / 2 + 7, cy + side / 2 - 7, "Δv ↓", width=32, size=11)

    @staticmethod
    def _scatter(p, residuals, x, y, side, bounds, selected):
        rgb = QColor(GOLD if selected else TEAL)
        rgb.setAlpha(220 if selected else 98)
        p.setPen(QPen(rgb, 4.5 if selected else 3.2, Qt.SolidLine, Qt.RoundCap))
        dots = residuals * (side * 0.5 / bounds) + [x, y]
        p.drawPoints(QPolygonF([QPointF(*point) for point in dots]))

    def _map_rect(self, aspect=None):
        w, h = self.width(), self.height()
        if aspect is None:
            aspect = self.fit.size[0] / self.fit.size[1]
        width = min(w * 0.62, (h - 26) * aspect)
        height = width / aspect
        start = (w - width - 235) / 2
        return QRectF(start, (h - height) / 2, width, height)

    def _map(self, p, title, notes, aspect=None):
        rect = self._map_rect(aspect)
        h = self.height()
        p.fillRect(rect, QColor("#f2f6f9"))
        tx = rect.right() + 27
        _text(p, tx, h / 2 - 46, title, INK, bold=True, width=245, size=13)
        spacing = 18 if h < 160 else 21
        for i, text in enumerate(notes):
            _text(p, tx, h / 2 - 18 + i * spacing, text, width=256)
        return rect

    def _field(self, p):
        if self.by_area:
            self._patterns(p)
            return
        ref = max(float(np.percentile(self.fit.errors, 95)), 1e-6)
        rect = self._map(
            p,
            "Residual field",
            [
                "Measured − projected",
                f"12 display px = {ref:.4f} px",
                "Orange shows the selected view.",
                "Teal shows the other views.",
            ],
        )
        scale = rect.width() / self.fit.size[0]
        p.setClipRect(rect)
        for i in sorted(range(len(self.fit.views)), key=lambda j: j == self.index):
            color = QColor(GOLD if self.index == i else TEAL)
            color.setAlpha(255 if i == self.index else 140)
            for uv, r in zip(self.fit.views[i].pixels, self.fit.residuals[i]):
                end = rect.topLeft() + QPointF(*((uv + 0.5) * scale))
                start = end - QPointF(*(12 * r / ref))
                p.setPen(QPen(color, 1.6 if i == self.index else 1))
                p.drawLine(start, end)
                p.drawEllipse(end, 1.2, 1.2)

    def _patterns(self, p):
        cells = self.details["pose_means_12x8"]
        peak = max((c["magnitude_px"] for c in cells), default=0.0)
        rect = self._map(
            p,
            "Average offset by area",
            [
                f"{len(cells)} of 96 cells span 3+ poses",
                f"Longest mean offset · {peak:.4f} px"
                if cells
                else "Move the board across the frame.",
                "Dot marks the measured end.",
                "Grey cells lack enough poses.",
            ],
        )
        dx, dy = rect.width() / 12, rect.height() / 8
        for c in cells:
            cell = QRectF(
                rect.left() + dx * (c["column"] - 1), rect.top() + dy * (c["row"] - 1), dx, dy
            )
            p.fillRect(cell.adjusted(0.7, 0.7, -0.7, -0.7), QColor("#d9eeec"))
            u, v = c["mean_delta_px"]
            scale = 0.43 * min(dx, dy) / max(peak, 1e-8)
            end = cell.center() + QPointF(u * scale, v * scale)
            p.setPen(QPen(QColor(TEAL), 1.7))
            p.drawLine(cell.center(), end)
            p.setBrush(QColor(TEAL))
            p.drawEllipse(end, 1.3, 1.3)
            self.hits.append((cell, f"{c['poses']} poses · mean ({u:+.4f}, {v:+.4f}) px", None))

    def _coverage(self, p):
        counts = self.fit.coverage()
        rect = self._map(
            p,
            "Image coverage",
            [
                f"{np.count_nonzero(counts)} of 96 cells observed",
                f"Peak cell · {int(counts.max())} corners",
                "Darker cells have more corners.",
                "Hover for the sample count.",
            ],
        )
        dx, dy = rect.width() / 12, rect.height() / 8
        for (i, j), count in np.ndenumerate(counts):
            cell = QRectF(rect.x() + dx * j, rect.y() + dy * i, dx, dy)
            color = (
                blend("#d1f0e9", "#00766f", count / max(1, counts.max()))
                if count
                else QColor("#edf1f5")
            )
            p.fillRect(cell.adjusted(1, 1, -1, -1), color)
            self.hits.append((cell, f"Row {i + 1}, column {j + 1} · {int(count)} corners", None))
        if self.index is not None:
            p.setPen(QPen(QColor(GOLD), 4, Qt.SolidLine, Qt.RoundCap))
            dots = (self.fit.views[self.index].pixels + 0.5) * (rect.width() / self.fit.size[0])
            p.drawPoints(QPolygonF([rect.topLeft() + QPointF(*v) for v in dots]))

    def _correlation(self, p):
        corr = self.fit.correlation
        if corr is None:
            _text(p, 20, 32, "Parameter covariance unavailable for this fit.", width=400)
            return
        names = [self.fit.settings.names[i] for i in self.fit.settings.free]
        step = min((self.height() - 37) / len(names), (self.width() - 315) / len(names), 42)
        x, y = (
            (self.width() - step * len(names) - 225) / 2,
            (self.height() - step * len(names) + 18) / 2,
        )
        for i, name in enumerate(names):
            _text(p, x - 40, y + step * (i + 0.5), name, align=Qt.AlignRight, width=34, size=11)
            _text(p, x + step * i - 6, y - 12, name, align=Qt.AlignCenter, width=step + 12, size=11)
        for (i, j), value in np.ndenumerate(corr):
            cell = QRectF(x + j * step, y + i * step, step, step)
            color = blend("#f0f4f8", "#cd5a36" if value < 0 else BLUE, abs(value))
            p.fillRect(cell.adjusted(0.4, 0.4, -0.4, -0.4), color)
            self.hits.append((cell, f"{names[i]} × {names[j]}   {value:+.5f}", None))
        x += len(names) * step + 24
        y = self.height() / 2 - 47
        _text(p, x, y, "Parameter correlation", INK, bold=True)
        for i in range(180):
            p.fillRect(
                QRectF(x + i, y + 18, 1, 10),
                blend("#f0f4f8", "#cd5a36" if i < 90 else BLUE, abs(i - 90) / 90),
            )
        for i, name in enumerate(("−1", "0", "+1")):
            _text(p, x - 4 + 86 * i, y + 43, name)
        _text(p, x, y + 69, "Hover for the signed correlation.", width=230)
        _text(p, x, y + 89, "Fixed parameters are omitted.", width=230)

    def _projection(self, p):
        if self.fit.covariance is None:
            _text(p, 20, 32, "Projection uncertainty unavailable for this fit.", width=400)
            return
        if self.samples is None:
            self.samples = projection_samples(self.fit, cols=12, rows=8)
        locations, cov, indirect = self.samples
        valid = np.isfinite(cov).all(axis=(1, 2))
        if not valid.any():
            _text(p, 20, 32, "No valid rays on the sensor grid.", width=400)
            return
        eig, basis = np.linalg.eigh(cov[valid])
        axes = np.sqrt(np.maximum(0, eig))
        ref = max(float(np.percentile(axes[:, 1], 95)), 1e-9)
        area = self._map_rect()
        # Leave space between typical ellipses when the chart is short.
        pitch = min(area.width() / 12, area.height() / 8)
        radius = max(1, min(8, round(0.35 * pitch)))
        rect = self._map(
            p,
            "Projection uncertainty",
            [
                "Intrinsic uncertainty only · 1σ",
                f"{radius} display px = {ref:.4g} px",
                "Fixed rays across the sensor.",
                "Orange · unsupported spline terms"
                if indirect.any()
                else "Hover for major and minor axes.",
            ],
        )
        p.setClipRect(rect)
        for pos, lengths, vectors, weak in zip(locations[valid], axes, basis, indirect[valid]):
            color = QColor(GOLD if weak else TEAL)
            p.setPen(QPen(color, 1.2))
            color.setAlpha(38)
            p.setBrush(color)
            pt = rect.topLeft() + QPointF(*((pos + 0.5) * rect.width() / self.fit.size[0]))
            p.save()
            p.translate(pt)
            p.rotate(np.rad2deg(np.arctan2(*vectors[::-1, 1])))
            r = np.clip(lengths * radius / ref, 0.6, 80)
            p.drawEllipse(QPointF(), r[1], r[0])
            p.restore()
            self.hits.append(
                (
                    QRectF(pt.x() - 6, pt.y() - 6, 12, 12),
                    f"1σ axes · {lengths[1]:.5f}, {lengths[0]:.5f} px"
                    + ("\nSome spline controls have no direct observations." if weak else ""),
                    None,
                )
            )

    def _cost(self, p):
        data = np.log10(np.maximum(self.fit.costs, 1e-20))
        width, height = self.width(), self.height()
        _text(p, 17, 19, "Objective by accepted step  ·  log scale", INK, width=330, bold=True)
        _text(
            p,
            width - 240,
            19,
            f"Final cost  {self.fit.costs[-1]:.5g}",
            width=224,
            align=Qt.AlignRight,
        )
        left, right, top, base = 88, width - 34, 44, height - 32
        for step in np.linspace(0, 1, 5):
            y = top + (base - top) * step
            _line(p, left, y, right, y)
            _text(
                p,
                5,
                y,
                f"{10 ** (data.max() - step * np.ptp(data)):.4g}",
                width=73,
                align=Qt.AlignRight,
            )
        points = []
        for i, value in enumerate(data):
            x = left + (right - left) * i / max(1, len(data) - 1)
            y = base - (base - top) * (value - data.min()) / max(1e-15, np.ptp(data))
            points.append(QPointF(x, y))
            if i % max(1, int(np.ceil(len(data) / 18))) == 0:
                _text(p, x - 20, base + 15, str(i), align=Qt.AlignCenter, width=40)
            self.hits.append(
                (QRectF(x - 7, y - 7, 14, 14), f"Step {i} · {self.fit.costs[i]:.8g}", None)
            )
        p.setPen(QPen(QColor(TEAL), 2))
        p.drawPolyline(QPolygonF(points))
        p.setBrush(QColor("white"))
        for pt in points:
            p.drawEllipse(pt, 3, 3)

    def _bow(self, p):
        values = self.fit.bows_mm
        if values is None:
            return
        if self.fit.settings.deformation in ("quadratic", "flexible"):
            self._bend(p)
            return
        w, h = self.width(), self.height()
        left, right = 80, w - 26
        center = (h + 4) / 2
        bound = max(float(np.max(abs(values))) * 1.1, 0.001)
        height = (h - 84) / 2
        mode = "Shared" if self.fit.settings.deformation == "shared" else "Per-view"
        _text(p, 16, 19, mode + " center bow · mm", INK, bold=True, width=255)
        _text(
            p,
            w - 377,
            19,
            "Positive values point into the board · Estimate only",
            align=Qt.AlignRight,
            width=358,
        )
        for factor in (-1.0, 0.0, 1.0):
            y = center - height * factor
            _text(p, 7, y, f"{factor * bound:+.3f}", align=Qt.AlignRight, width=60)
            _line(p, left, y, right, y, LINE if factor else MUTED)
        step = (right - left) / len(values)
        for i, value in enumerate(values):
            x = left + step * (i + 0.5)
            y = center - height * value / bound
            color = GOLD if self.index == i else TEAL
            _line(p, x, center, x, y, color, min(32, step * 0.6))
            if i % max(1, int(np.ceil(32 / step))) == 0:
                _text(p, x - 22, h - 18, str(i + 1), align=Qt.AlignCenter, width=44)
            self.hits.append(
                (
                    QRectF(x - step / 2, 36, step, h - 38),
                    f"{self.fit.views[i].path.name} · {value:+.4f} mm",
                    i,
                )
            )

    def _bend(self, p):
        board = self.fit.board
        width, height = board.size_mm
        flexible = self.fit.settings.deformation == "flexible"
        index = self.index if self.index is not None else 0
        z = self.fit.bows_mm[index]
        rect = self._map(
            p,
            f"Print shape · photo {index + 1} · mm" if flexible else "Estimated print shape · mm",
            [
                f"Center   {z[0]:+.3f}",
                f"Axis difference   {z[1]:+.3f}",
                f"Twist   {z[2]:+.3f}",
                *([f"Cubic X / Y   {z[3]:+.2f} / {z[4]:+.2f}"] if flexible else []),
                "Blue recedes · orange rises",
            ],
            width / height,
        )
        rows, cols = 20, 30
        y, x = np.mgrid[0:rows, 0:cols]
        xy = (np.stack((x, y), axis=2).reshape(-1, 2) + 0.5) * (width / cols, height / rows)
        values = (shape_profile(xy, board, self.fit.settings.deformation) @ z).reshape(rows, cols)
        peak = max(float(np.max(abs(values))), 1e-6)
        dx, dy = rect.width() / cols, rect.height() / rows
        for (i, j), value in np.ndenumerate(values):
            cell = QRectF(rect.x() + dx * j, rect.y() + dy * i, dx, dy)
            p.fillRect(cell, blend("#f4f7fa", BLUE if value > 0 else GOLD, abs(value) / peak))
            self.hits.append((cell, f"Estimated offset along board Z · {value:+.4f} mm", None))

    def _warp(self, p):
        spline = self.fit.spline
        if spline is None:
            return
        w, h = self.fit.size
        xx, yy = np.meshgrid(np.linspace(0, w - 1, 18), np.linspace(0, h - 1, 13))
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        shift = spline.warp(xy) - xy
        peak = float(np.max(np.linalg.norm(shift, axis=1)))
        rows, cols = spline.controls.shape[:2]
        rect = self._map(
            p,
            "Spline correction",
            [
                f"{cols} × {rows} control points",
                f"Peak sampled shift · {peak:.4f} px",
                "12 display px = peak shift.",
                "Base projection to sensor.",
            ],
        )
        for pt, delta in zip(xy, shift):
            pos = rect.topLeft() + QPointF(*(pt * rect.width() / w))
            end = pos + QPointF(*(12 * delta / max(peak, 1e-8)))
            p.setPen(QPen(QColor(TEAL), 1.4))
            p.drawLine(pos, end)
            p.setBrush(QColor(TEAL))
            p.drawEllipse(end, 1.75, 1.75)
            self.hits.append(
                (
                    QRectF(pos.x() - 6, pos.y() - 6, 12, 12),
                    f"Δu {delta[0]:+.4f} px · Δv {delta[1]:+.4f} px",
                    None,
                )
            )


class Diagnostics(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        root = box(self)
        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        self.tabs.setUsesScrollButtons(True)
        for title in (
            "Errors",
            "Residual field",
            "Coverage",
            "Correlation",
            "Uncertainty",
            "Convergence",
            "Parameters",
            "Target bow",
            "Spline field",
        ):
            self.tabs.addTab(title)
        root.addWidget(self.tabs)
        self.context = frame("soft")
        row = box(self.context, row=True, margin=(14, 4, 10, 4), gap=9)
        self.hint = label("", "muted")
        self.hint.setWordWrap(True)
        self.hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.hint, 1)
        self.by_area = QCheckBox("Average by area")
        self.by_area.toggled.connect(self.show_patterns)
        row.addWidget(self.by_area)
        self.largest = button("Inspect largest miss", role="link")
        row.addWidget(self.largest)
        self.uncertainty = button("Open uncertainty map", role="link")
        row.addWidget(self.uncertainty)
        root.addWidget(self.context)
        self.content = QStackedWidget()
        self.chart = Chart()
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Parameter", "Estimate", "Std. error (1σ)", "Unit", "Fit"]
        )
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(25)
        self.table.setShowGrid(False)
        self.content.addWidget(self.chart)
        self.content.addWidget(self.table)
        root.addWidget(self.content, 1)
        self.tabs.currentChanged.connect(self.change_tab)
        self.display(None, None)

    def change_tab(self, index):
        if index != 6:
            self.chart.mode = index
            self.chart.update()
        self.content.setCurrentIndex(int(index == 6))
        self.update_hint()

    def show_patterns(self, checked):
        self.chart.by_area = checked
        self.chart.update()
        self.update_hint()

    def update_hint(self):
        fit = self.chart.fit
        if not fit:
            return
        tab = self.tabs.currentIndex()
        self.largest.setVisible(tab == 0)
        self.uncertainty.setVisible(tab == 4)
        self.by_area.setVisible(tab == 1)
        hints = (
            "RMS gives large misses more weight. Click a bar to inspect that photo.",
            "The lines show magnified offsets from prediction to detection. Look for nearby corners missing in the same direction.",
            "Empty cells have no measured corners. Move the board into these areas to check the lens near the edges.",
            "Values near +1 or −1 mean two estimates move together. More varied board tilts can help separate them.",
            "Larger ellipses mean a less certain projection. Use the map to plan a new view.",
            "A falling cost means the solver is improving the fit. A flat curve alone cannot confirm accuracy on new photos.",
            "Standard error estimates how much a fitted value might vary. A dash means fixed or unavailable. Compare in the same units.",
            "Positive offsets go into the print. The fitted shape can absorb lens errors. Check with a second flat target.",
            "These lines show the local correction added to the lens model. Large corrections near empty areas need new photos.",
        )
        text = hints[tab]
        if tab in (0, 1) and any(
            row["view_index"] == self.chart.index
            for row in self.chart.details.get("possible_flex", [])
        ):
            text = "Possible flex or motion in this photo. Repeat with a rigid, still print. See Explain errors for the check."
        if tab == 1 and self.chart.by_area:
            text = "Each pose gets one vote. A pattern can suggest a lens or target mismatch."
        self.hint.setText(text)
        self.hint.setToolTip(text)

    def display(self, fit, index):
        if fit is None or self.chart.fit is not fit:
            self.chart.samples = None
            if self.tabs.currentIndex() in (7, 8):
                self.tabs.setCurrentIndex(0)
            self.tabs.setTabVisible(7, fit is not None and fit.bows_mm is not None)
            self.tabs.setTabVisible(8, fit is not None and fit.spline is not None)
        self.setVisible(fit is not None)
        if self.chart.fit is not fit and fit:
            self.chart.details = fit.diagnostics.get("errors") or error_details(fit)
            self.table.setRowCount(len(fit.params))
            sigma = {}
            if fit.covariance is not None:
                sigma = dict(zip(fit.settings.free, np.sqrt(fit.covariance.diagonal())))
            for i, (name, value) in enumerate(zip(fit.settings.names, fit.params)):
                values = (
                    name,
                    f"{value:.9g}",
                    f"{sigma[i]:.6g}" if i in sigma else "—",
                    "px" if i < 4 else "unitless",
                    "Estimated" if i in fit.settings.free else "Fixed",
                )
                for j, text in enumerate(values):
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignCenter)
                    self.table.setItem(i, j, item)
        self.chart.fit, self.chart.index = fit, index
        self.update_hint()
        self.chart.update()


class Summary(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("footer")
        line = box(self, row=True, gap=9, margin=(14, 8, 14, 9))
        self.metrics = []
        for title, tip in (
            (
                "FIT RMS",
                "Root mean square of corner distances on fitted photos. Large misses count more.",
            ),
            ("MEDIAN", "Half of all fitted corners missed by this distance or less."),
            (
                "95% WITHIN",
                "The 95th percentile (P95) of corner distances. About 5% of corners missed by more.",
            ),
            (
                "LARGEST",
                "The largest distance between a predicted corner and its detection. Inspect the photo before excluding it.",
            ),
            (
                "COVERAGE",
                "Share of the full 12 × 8 image grid containing at least one detected corner.",
            ),
        ):
            if self.metrics:
                divider = frame("divider")
                divider.setFixedWidth(1)
                line.addWidget(divider)
            column = box(gap=2)
            name = label(title, "caps")
            name.setToolTip(tip)
            column.addWidget(name)
            value = label("—", "metric")
            value.setToolTip(tip)
            value.setAccessibleName(title)
            value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            column.addWidget(value)
            line.addLayout(column, 1)
            self.metrics.append(value)
        self.explain = button(
            "Explain errors", tip="Understand these numbers and check accuracy on new photos"
        )
        line.addWidget(self.explain)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.width() < 860
        for widget in self.metrics:
            widget.setStyleSheet("font-size: 15px;" if compact else "")

    def display(self, fit):
        self.setVisible(fit is not None)
        if fit is None:
            return
        errors = fit.errors
        for widget, text in zip(
            self.metrics,
            (
                f"{fit.rms:.3f} px",
                f"{np.median(errors):.3f} px",
                f"{np.percentile(errors, 95):.3f} px",
                f"{errors.max():.3f} px",
                f"{np.mean(fit.coverage() > 0):.1%}",
            ),
        ):
            widget.setText(text)
