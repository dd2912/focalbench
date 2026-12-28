"""Spatial quality review, next-shot overlay and model comparison."""

from functools import lru_cache

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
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

from ..grid import cell_indices
from ..guidance import project_board
from ..quality import (
    CORNERS,
    assessment,
    checklist_mask,
    corner_masks,
    highest_p95,
    projection_samples,
    training_support,
)
from ..selection import eligible_alternatives
from .dialogs import MODELS, note
from .errors import ErrorGuide
from .image import ValidationPhoto
from .style import box, button, frame, label

NAVY = "#102639"
AMBER = "#ffd372"
RAMP = np.array([[20, 43, 68], [20, 92, 112], [41, 189, 166], [255, 221, 128], [250, 114, 75]])


def _heatmap(values, high, missing=None):
    t = np.clip(values / high, 0, 1)
    points = (0, 0.25, 0.5, 0.75, 1)
    rgb = np.stack([np.interp(t, points, c) for c in RAMP.T], axis=2).astype(np.uint8)
    if missing is not None:
        rgb[missing] = (35, 53, 73)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()


def fit_rect(widget, size, inset=12):
    w, h = size
    scale = min((widget.width() - 2 * inset) / w, (widget.height() - 2 * inset) / h)
    return QRectF(
        (widget.width() - scale * w) * 0.5,
        (widget.height() - scale * h) * 0.5,
        scale * w,
        scale * h,
    )


def points_on_screen(uv, rect, size):
    return (uv + 0.5) * [rect.width() / size[0], rect.height() / size[1]] + [rect.x(), rect.y()]


@lru_cache(maxsize=2)
def _marker_images(board):
    """Cache the selected dictionary and ordering, including legacy layouts."""
    dictionary = board.marker_dictionary()
    target = board.charuco()
    side = dictionary.markerSize + 2
    result = []
    for code, points in zip(target.getIds(), target.getObjPoints()):
        i, j = (points[:, :2].mean(axis=0) / board.square_mm).astype(int)
        marker = cv.aruco.generateImageMarker(dictionary, int(code), side)
        image = QImage(marker.data, side, side, marker.strides[0], QImage.Format_Grayscale8)
        result.append((i, j, image.copy()))
    return result


def draw_target(p, xy, board, live=False):
    """The overlay uses actual projected square vertices, including distortion."""

    def polygon(points):
        return QPolygonF([QPointF(*pt) for pt in points])

    outline = polygon(np.vstack([xy[0], xy[1:, -1], xy[-1, -2::-1], xy[-2:0:-1, 0]]))
    p.save()
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(240, 255, 252, 45 if live else 234))
    p.drawPolygon(outline)
    p.setBrush(QColor(3, 34, 43, 65 if live else 240))
    flip = board.kind == "charuco" and board.legacy and board.rows % 2 == 0
    for j in range(board.rows):
        for i in range((j + int(flip)) % 2, board.columns, 2):
            p.drawPolygon(polygon([xy[j, i], xy[j, i + 1], xy[j + 1, i + 1], xy[j + 1, i]]))
    if board.kind == "charuco":
        src = polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        side = board.marker_mm / board.square_mm
        area = QRectF((1 - side) / 2, (1 - side) / 2, side, side)
        for i, j, image in _marker_images(board):
            dest = polygon([xy[j, i], xy[j, i + 1], xy[j + 1, i + 1], xy[j + 1, i]])
            transform = QTransform()
            if QTransform.quadToQuad(src, dest, transform):
                p.save()
                p.setOpacity(0.22 if live else 0.86)
                p.setTransform(transform, True)
                p.drawImage(area, image)
                p.restore()
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor(7, 30, 44, 185), 5))
    p.drawPolygon(outline)
    p.setPen(QPen(QColor(AMBER), 2.8))
    p.drawPolygon(outline)
    p.restore()


class SpatialMap(QWidget):
    inspect = Signal(int, int, bool)
    guide_here = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(300, 200)
        self.setMouseTracking(True)
        self.fit = None
        self.field = None
        self.targets = {}
        self.rect_px = QRectF()
        self.high = 1
        self.samples = None
        self.focused = None

    def display(self, fit, page, choice, show_board):
        self.fit = fit
        self.page = page
        self.indirect = None
        self.low = 0.0
        self.empty = "Run a stability check to see the resampled fits."
        self.field = self.overlay = self.heat = self.observations = None
        self.planned = None
        self.targets.clear()
        self.unsetCursor()
        self.separate = choice == 3
        self.zone = None
        self.legend = ""
        self.unit = "px"
        self.high = max(fit.settings.tolerance_px * 2, 1e-5)
        data = fit.diagnostics
        if page == 0:
            self.legend = f"Teal dots · {len(fit.errors):,} measured points"
            shots = data.get("guide", {}).get("suggestions", [])
            if shots:
                spec = shots[max(0, choice)]
                self.zone = spec["zone"]
                if show_board:
                    self.overlay = project_board(fit.board, fit.size, np.array(spec["pose"]), fit)
                    pts = self.overlay[1:-1, 1:-1].reshape(-1, 2)
                    self.planned = pts[corner_masks(pts, fit.size, fit.settings.region)[self.zone]]
                    if len(self.planned):
                        self.legend += "      Gold rings · predicted crossings in the selected box"
        elif page == 1:
            if choice == 1:
                self.empty = "Projection uncertainty is unavailable for this fit."
                if fit.covariance is not None:
                    if self.samples is None:
                        self.samples = projection_samples(fit, fit.settings.region)
                    _, cov, indirect = self.samples
                    self.indirect = indirect.reshape(30, 40)
                    valid = np.isfinite(cov).all(axis=(1, 2))
                    if valid.any():
                        axes = np.full(len(cov), np.nan)
                        axes[valid] = np.sqrt(np.maximum(0, np.linalg.eigvalsh(cov[valid])[:, -1]))
                        self.field = axes.reshape(30, 40)
                        self.low = float(np.nanmin(axes))
                        self.high = max(float(np.nanmax(axes)), self.low + 1e-8)
                        self.legend = "Fixed-ray uncertainty · 1σ"
                        if indirect.any():
                            self.legend += " · Gold stripes mark unsupported spline terms"
            elif choice == 2:
                self.empty = "Compare eligible models to see where their rays differ."
                if "disagreement" in data:
                    self.field = np.asarray(data["disagreement"]["max_shift_px"], dtype=float)
                    self.legend = "Maximum shift from the active model"
                elif ("comparison" in data or "selection" in data) and not eligible_alternatives(
                    fit
                ):
                    self.empty = "No other eligible model for this comparison."
            elif "stability" in data:
                self.field = np.asarray(data["stability"]["p95_px"], dtype=float)
                self.legend = "Projection shift · 95th percentile"
            if self.field is not None:
                missing = ~np.isfinite(self.field)
                self.heat = _heatmap(
                    np.nan_to_num(self.field) - self.low, self.high - self.low, missing
                )
                if missing.any():
                    self.legend += " · Gray stripes mean unavailable"
        else:
            if choice > 0 and "validation" in data:
                area = data["validation"]["crossfit_support" if choice == 3 else "support"]
            else:
                area = self.train
            count = np.array(area["grid"])
            if choice >= 2:
                key = (
                    "crossfit_" if self.separate else ""
                ) + "residual_measured_minus_projected_px"
                for index, view in enumerate(data["validation"]["views"]):
                    if key not in view:
                        continue
                    cells = cell_indices(view["measured_px"], fit.size, fit.settings.region)
                    errors = np.linalg.norm(view[key], axis=1)
                    for point, cell in enumerate(cells):
                        if cell < 0:
                            continue
                        position = divmod(int(cell), 12)
                        previous = self.targets.get(position)
                        if previous is None or errors[point] > previous[0]:
                            self.targets[position] = (errors[point], index, point)
                self.observations = count
                self.field = np.array(area["grid_p95_px"], dtype=float)
                self.legend = (
                    "Separate corners · 95th percentile"
                    if choice == 3
                    else "Held-out error · 95th percentile"
                )
            else:
                self.field = count
                self.high = max(1, count.max())
                self.unit = "points"
                self.legend = "Measured corners per cell"
            self.heat = _heatmap(np.nan_to_num(self.field), self.high, count == 0)
        self.update()

    def cell_at(self, event):
        if self.field is None or not self.rect_px.contains(event.position()):
            return None
        delta = event.position() - self.rect_px.topLeft()
        rows, cols = self.field.shape
        i = min(rows - 1, int(delta.y() / self.rect_px.height() * rows))
        j = min(cols - 1, int(delta.x() / self.rect_px.width() * cols))
        return i, j

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        pos = self.cell_at(event)
        target = self.targets.get(pos)
        if target:
            _, index, point = target
            self.inspect.emit(index, point, self.separate)
        elif pos is not None and self.observations is None:
            self.request_guide(pos)

    def request_guide(self, pos):
        """Convert a map cell center to stored sensor pixel coordinates."""
        i, j = pos
        rows, cols = self.field.shape
        lo, hi = np.array(self.fit.settings.region).reshape(2, 2)
        uv = (lo + (hi - lo) * [(j + 0.5) / cols, (i + 0.5) / rows]) * self.fit.size - 0.5
        self.guide_here.emit(*uv)

    def mouseMoveEvent(self, event):
        position = self.cell_at(event)
        can_plan = position is not None and self.observations is None
        self.setCursor(
            Qt.PointingHandCursor if position in self.targets or can_plan else Qt.ArrowCursor
        )
        if position is None:
            QToolTip.hideText()
            return
        i, j = position
        v = self.field[i, j]
        value = f"{v:.4f} px" if self.unit == "px" else f"{v:.0f} points"
        if not np.isfinite(v):
            value = "Ray unavailable" if self.page == 1 else "Unobserved"
        elif self.indirect is not None:
            value = "Major axis · 1σ " + value
            if self.indirect[position]:
                value += "\nSome spline controls have no direct measurements."
        elif self.observations is not None:
            n = self.observations[i, j]
            value = f"P95 {value} · {n} {'point' if n == 1 else 'points'}"
            if v > self.fit.settings.tolerance_px:
                value += " · Above limit"
            if position in self.targets:
                error, index, _ = self.targets[position]
                name = self.fit.diagnostics["validation"]["views"][index]["image"]
                value += f"\nClick to inspect the largest miss · {error:.4f} px in {name}"
        if can_plan:
            if self.page == 1:
                count = self.train["grid"][int((i + 0.5) * 8 / 30)][int((j + 0.5) * 12 / 40)]
                value += f"\n{count} training points in the surrounding coverage cell"
            value += "\nClick to find the nearest planned crossing."
        QToolTip.showText(
            event.globalPosition().toPoint(), f"Row {i + 1}, column {j + 1} · {value}", self
        )

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(NAVY))
        if not self.fit:
            p.end()
            return
        f = self.fit
        left, top, right, bottom = f.settings.region
        size = f.size
        scale = min((self.width() - 36) / size[0], (self.height() - 72) / size[1])
        w, h = scale * size[0], scale * size[1]
        sensor = QRectF((self.width() - w) / 2, (self.height() - h - 36) / 2, w, h)
        area = QRectF(
            sensor.x() + left * w, sensor.y() + top * h, (right - left) * w, (bottom - top) * h
        )
        self.rect_px = area
        p.fillRect(sensor, QColor("#132f45"))
        p.setPen(QPen(QColor("#30495f"), 1))
        for x in np.linspace(sensor.left(), sensor.right(), 13):
            p.drawLine(QPointF(x, sensor.top()), QPointF(x, sensor.bottom()))
        for y in np.linspace(sensor.top(), sensor.bottom(), 9):
            p.drawLine(QPointF(sensor.left(), y), QPointF(sensor.right(), y))
        if self.heat is not None:
            p.drawImage(area, self.heat)
            missing = self.field == 0 if self.unit == "points" else ~np.isfinite(self.field)
            rows, cols = self.field.shape
            dx, dy = area.width() / cols, area.height() / rows
            hatch = QBrush(QColor("#506479"), Qt.BDiagPattern)
            for i, j in np.argwhere(missing):
                p.fillRect(QRectF(area.x() + dx * j, area.y() + dy * i, dx, dy), hatch)
            if self.indirect is not None:
                hatch = QBrush(QColor(AMBER), Qt.BDiagPattern)
                for i, j in np.argwhere(self.indirect):
                    p.fillRect(QRectF(area.x() + dx * j, area.y() + dy * i, dx, dy), hatch)
            if self.observations is not None:
                # Keep small overruns visible even close to the midpoint of the color scale.
                p.save()
                font = p.font()
                font.setBold(True)
                font.setPixelSize(12)
                p.setFont(font)
                for i, j in np.argwhere(self.field > f.settings.tolerance_px):
                    cell = QRectF(area.x() + dx * j, area.y() + dy * i, dx, dy)
                    if min(dx, dy) < 14:
                        p.fillRect(cell, QColor(AMBER))
                        continue
                    p.setPen(QPen(QColor(NAVY), 3))
                    p.drawRect(cell.adjusted(2, 2, -2, -2))
                    p.setPen(QPen(QColor(AMBER), 1))
                    p.drawRect(cell.adjusted(2, 2, -2, -2))
                    p.setPen(QColor(NAVY))
                    p.drawText(cell, Qt.AlignCenter, "!")
                p.restore()
        p.setRenderHint(QPainter.Antialiasing)
        if self.page == 0:
            p.setClipRect(sensor)
            pixel = points_on_screen(np.vstack([v.pixels for v in f.views]), sensor, size)
            p.setPen(QPen(QColor(80, 235, 205, 178), 3.5, Qt.SolidLine, Qt.RoundCap))
            p.drawPoints(QPolygonF([QPointF(*pt) for pt in pixel]))
            if self.overlay is not None:
                draw_target(p, points_on_screen(self.overlay, sensor, size), f.board)
                for xy in points_on_screen(self.planned, sensor, size):
                    for color, width in ((NAVY, 5), (AMBER, 2.5)):
                        p.setPen(QPen(QColor(color), width))
                        p.drawEllipse(QPointF(*xy), 6, 6)
                if self.focused is not None:
                    p.setClipping(False)
                    p.setBrush(Qt.NoBrush)
                    point, nearest = points_on_screen(np.array(self.focused), sensor, size)
                    p.setPen(QPen(QColor(NAVY), 4))
                    p.drawLine(QPointF(*point), QPointF(*nearest))
                    p.setPen(QPen(QColor("white"), 2))
                    p.drawLine(QPointF(*point), QPointF(*nearest))
                    p.drawEllipse(QPointF(*point), 8, 8)
                    p.setPen(QPen(QColor(AMBER), 3))
                    p.drawEllipse(QPointF(*nearest), 5, 5)
            p.setClipping(False)
        elif self.heat is None:
            p.setPen(QColor("white"))
            p.drawText(sensor, Qt.AlignCenter | Qt.TextWordWrap, self.empty)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#91abbf"), 1))
        p.drawRect(area)
        for i in range(4):
            x = area.x() + 0.9 * (i % 2) * area.width()
            y = area.y() + 0.9 * (i // 2) * area.height()
            r = QRectF(x, y, 0.1 * area.width(), 0.1 * area.height())
            p.setPen(
                QPen(
                    QColor(AMBER if self.zone == i else "#e5f2f8"),
                    2.5 if self.zone == i else 1.2,
                    Qt.SolidLine if self.zone == i else Qt.DashLine,
                )
            )
            p.drawRect(r)
        if self.page == 1:
            p.drawRect(
                QRectF(
                    area.x() + 0.4 * area.width(),
                    area.y() + 0.4 * area.height(),
                    0.2 * area.width(),
                    0.2 * area.height(),
                )
            )
        p.setPen(QColor("#d9eaf3"))
        if self.heat is not None:
            width = min(205, self.width() * 0.34)
            x = self.width() - width - 22
            ramp = _heatmap(np.linspace(0, 1, 190)[None, :], 1)
            p.drawImage(QRectF(x, self.height() - 39, width, 7), ramp)
            p.drawText(QRectF(x, self.height() - 30, width, 21), Qt.AlignLeft, f"{self.low:.4g}")
            hi = (
                f"{self.high:.4g}"
                + ("+" if self.unit == "px" and self.indirect is None else "")
                + " "
                + self.unit
            )
            p.drawText(QRectF(x, self.height() - 30, width, 21), Qt.AlignRight, hi)
            if self.unit == "px" and self.indirect is None:
                mid = x + width / 2
                limit = f"Limit {f.settings.tolerance_px:g}"
                p.drawText(QRectF(x, self.height() - 30, width, 21), Qt.AlignHCenter, limit)
                p.setPen(QPen(QColor("#ffffff"), 2))
                p.drawLine(QPointF(mid, self.height() - 42), QPointF(mid, self.height() - 29))
            p.drawText(
                QRectF(18, self.height() - 50, x - 34, 45),
                Qt.AlignVCenter | Qt.TextWordWrap,
                self.legend,
            )
        else:
            p.drawText(
                QRectF(18, self.height() - 50, self.width() - 36, 45),
                Qt.AlignVCenter | Qt.TextWordWrap,
                self.legend,
            )
        p.end()


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.verticalHeader().hide()
    widget.setEditTriggers(QAbstractItemView.NoEditTriggers)
    widget.setSelectionBehavior(QAbstractItemView.SelectRows)
    widget.setSelectionMode(QAbstractItemView.SingleSelection)
    widget.setShowGrid(False)
    widget.setAlternatingRowColors(True)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    widget.verticalHeader().setDefaultSectionSize(36)
    return widget


def fill(widget, rows):
    widget.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            item = QTableWidgetItem(str(text))
            item.setToolTip(str(text))
            if j or isinstance(text, int):
                item.setTextAlignment(Qt.AlignCenter)
            widget.setItem(i, j, item)


def decimal(v):
    return "—" if v is None else f"{v:.4f}"


class Comparisons(QFrame):
    def __init__(self, window):
        super().__init__()
        self.setObjectName("panel")
        self.window = window
        layout = box(self, gap=12, margin=18)
        actions = box(row=True, gap=10)
        self.title = label("Lens comparison", "heading")
        actions.addWidget(self.title)
        actions.addStretch()
        self.bench = button("Synthetic benchmark", window.benchmark)
        actions.addWidget(self.bench)
        self.run = button("Compare lenses", lambda: window.analyze("comparison"), role="primary")
        actions.addWidget(self.run)
        layout.addLayout(actions)
        self.report = label("", "muted")
        self.report.setWordWrap(True)
        layout.addWidget(self.report)
        self.models = table(["Model", "RMS · px", "P95 · px", "Corner shift · px", "Outcome"])
        self.models.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.models.currentCellChanged.connect(self.select)
        layout.addWidget(self.models, 3)
        self.detail = label("", "muted")
        self.detail.setWordWrap(True)
        layout.addWidget(self.detail)
        self.folds = table(["Fold", "Training", "Corner boxes", "Held out", "Filtered", "RMS · px"])
        layout.addWidget(self.folds, 2)
        row = box(row=True, gap=12)
        row.addWidget(
            note(
                "RMS weights large misses more. P95 covers about 95% of corners. Corner shift shows how far predictions move when different photos are fitted.",
                640,
            ),
            1,
        )
        self.use = button("Fit selected model", self.apply)
        row.addWidget(self.use)
        layout.addLayout(row)

    def display(self, fit):
        if fit is None:
            self.data = {}
            with QSignalBlocker(self.models):
                self.models.setRowCount(0)
            self.select(-1)
            self.report.clear()
            return
        self.bench.setVisible(fit.settings.mode == "research")
        self.run.setVisible("selection" not in fit.diagnostics)
        self.data = fit.diagnostics.get("comparison", fit.diagnostics.get("selection", {}))
        rows = self.data.get("candidates", [])
        choice = self.data.get("selected")
        outcome = "Provisional" if self.data.get("review_required") else "Suggested"
        self.title.setText(
            "Lens comparison"
            + (f"   ·   {self.data['folds']} folds" if self.data.get("folds") else "")
        )
        if rows:
            summary = (
                f"{self.data['views']} photos grouped by {self.data['group_by']} · Original corners"
            )
            if self.data.get("limited_coverage"):
                summary += f" · Only {self.data['occupied_sensor_cells']}/96 sensor cells, skipped local splines"
            elif self.data.get("sparse"):
                summary += f" · Limited data, tested {self.data['spline_cells']} spline intervals"
            decision = self.data.get("review_reason") or f"Suggested model · {choice}"
            self.report.setText(f"{summary}\n{decision}")
        else:
            self.report.setText(
                fit.diagnostics.get(
                    "comparison_error",
                    self.data.get(
                        "fallback",
                        "Compare candidate lenses using the same held-out photos. The current fit stays unchanged.",
                    ),
                )
            )
        with QSignalBlocker(self.models):
            fill(
                self.models,
                [
                    [
                        c["label"],
                        decimal(c.get("rms_px")),
                        decimal(c.get("p95_px")),
                        decimal(c.get("corner_shift_px")),
                        (outcome if c["label"] == choice else "Eligible")
                        if c["eligible"]
                        else "Rejected",
                    ]
                    for c in rows
                ],
            )
            for i, row in enumerate(rows):
                if "reason" in row:
                    self.models.item(i, 4).setToolTip(row["reason"])
        index = next((i for i, r in enumerate(rows) if r["label"] == choice), 0)
        if rows:
            self.models.selectRow(index)
        self.select(index)

    def select(self, index, *_):
        rows = self.data.get("candidates", [])
        self.chosen = rows[index] if 0 <= index < len(rows) else None
        self.use.setEnabled(bool(self.chosen and self.chosen["eligible"]))
        folds = self.chosen["folds"] if self.chosen else []
        text = ""
        if self.chosen:
            text = self.chosen.get("reason", "")
            if not text:
                parts = ["Each fold tests new poses with the lens held fixed."]
                match = self.chosen.get("flat_comparison")
                if match:
                    parts.append(
                        f"Bend lowered RMS by {match['gain_px']:.4f} px vs flat and helped in {match['improved_folds']}/{len(folds)} folds."
                    )
                if self.chosen.get("disjoint_rms_px") is not None:
                    parts.append(
                        f"Separate corners scored {self.chosen['disjoint_rms_px']:.4f} px RMS."
                    )
                text = " ".join(parts)
        self.detail.setText(text)
        fill(
            self.folds,
            [
                [
                    i + 1,
                    r["training_views"],
                    f"{sum(n > 0 for n in r['corner_counts'])} / 4",
                    len(r["held_out"]),
                    len(r["excluded"]),
                    decimal(r["rms_px"]),
                ]
                for i, r in enumerate(folds)
            ],
        )
        for i, r in enumerate(folds):
            counts = zip(CORNERS, r["corner_counts"])
            self.folds.item(i, 2).setToolTip(
                "\n".join(f"{k} · {n} training points" for k, n in counts)
            )
            self.folds.item(i, 3).setToolTip(", ".join(r["held_out"]))
            self.folds.item(i, 4).setToolTip(", ".join(x["image"] for x in r["excluded"]) or "None")

    def apply(self):
        if self.chosen:
            self.window.fit_choice(self.chosen)


class Review(QWidget):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.fit = None
        root = box(self, gap=9, margin=13)
        header = box(row=True, gap=10)
        header.addWidget(button("‹  Inspect images", window.inspect_page))
        header.addWidget(label("Quality review", "heading"))
        self.status = button("Checks", self.checklist, role="link")
        header.addWidget(self.status)
        header.addStretch()
        self.report = button("Last validation", window.show_validation, role="link")
        self.report.hide()
        header.addWidget(self.report)
        header.addWidget(button("Check distance…", window.check_distance))
        self.validate = button("Validate photos…", window.validate_photos, role="primary")
        header.addWidget(self.validate)
        root.addLayout(header)
        body = frame()
        layout = box(body)
        root.addWidget(body, 1)
        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        for name in (
            "Capture guide",
            "Stability map",
            "Coverage",
            "Lens comparison",
            "Explain errors",
        ):
            self.tabs.addTab(name)
        layout.addWidget(self.tabs)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        main = QWidget()
        self.stack.addWidget(main)
        self.comparison = Comparisons(window)
        self.stack.addWidget(self.comparison)
        self.guide = ErrorGuide(self)
        self.stack.addWidget(self.guide)
        row = box(main, row=True, gap=16, margin=13)
        self.canvas = SpatialMap()
        self.canvas.inspect.connect(self.inspect_cell)
        self.canvas.guide_here.connect(self.guide_here)
        row.addWidget(self.canvas, 1)
        panel = QWidget()
        panel.setFixedWidth(300)
        controls = box(panel, gap=5, margin=(0, 3, 3, 2))
        self.title = label("", "heading")
        self.subtitle = label("", "hint")
        self.subtitle.setWordWrap(True)
        controls.addWidget(self.title)
        controls.addWidget(self.subtitle)
        self.choice = QComboBox()
        self.choice.setAccessibleName("Map or proposed board pose")
        controls.addWidget(self.choice)
        self.overlay = QCheckBox("Show proposed board")
        self.overlay.setChecked(True)
        controls.addWidget(self.overlay)
        self.values = []
        for _ in range(5):
            line = box(row=True, gap=6)
            name = label("", "muted")
            number = label("", "value")
            line.addWidget(name)
            line.addStretch()
            line.addWidget(number)
            controls.addLayout(line)
            self.values.append((name, number))
        self.detail = note("", 296)
        controls.addWidget(self.detail)
        controls.addStretch()
        self.action = button("", self.perform, role="primary")
        self.capture = button("Open live capture", window.capture)
        self.weakest = button("Guide me to the peak", self.guide_peak)
        controls.addWidget(self.weakest)
        controls.addWidget(self.capture)
        controls.addWidget(self.action)
        row.addWidget(panel)
        bottom = frame("soft")
        line = box(bottom, row=True, margin=(12, 8, 12, 8), gap=10)
        self.summary = label("", "muted")
        self.summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        line.addWidget(self.summary, 1)
        line.addWidget(button("Explain errors", window.explain_errors, role="link"))
        line.addWidget(button("Settings", window.edit_model, role="link"))
        root.addWidget(bottom)
        self.tabs.currentChanged.connect(self.change)
        self.overlay.toggled.connect(self.update_map)
        self.choice.currentIndexChanged.connect(self.update_map)

    def display(self, fit):
        if self.fit is not fit:
            self.canvas.samples = None
            self.canvas.focused = None
            self.map_index = 0
        self.fit = fit
        self.canvas.fit = fit
        self.validate.setText(
            "Test sample photos" if self.window.sample_validation else "Validate photos…"
        )
        self.report.setVisible(fit is not None and "validation" in fit.diagnostics)
        if fit is None:
            self.canvas.overlay = self.canvas.field = self.canvas.heat = self.canvas.train = None
            self.canvas.observations = None
            self.canvas.targets.clear()
            self.outcome = None
            self.comparison.display(None)
            self.guide.display(None)
            self.choice.clear()
            self.summary.clear()
            self.canvas.update()
            return
        self.canvas.train = training_support(fit)
        data = fit.diagnostics
        self.outcome = assessment(fit, data.get("validation"), data.get("stability"))
        issues = self.outcome["issues"]
        self.status.setText(
            ("1 open check" if len(issues) == 1 else f"{len(issues)} open checks")
            if issues
            else "Pixel checks passed"
        )
        self.status.setToolTip("\n".join(issues))
        self.guide.display(fit, self.outcome)
        self.comparison.display(fit)
        self.change(self.tabs.currentIndex())

    def change(self, index):
        if not self.fit:
            return
        self.canvas.focused = None
        self.stack.setCurrentIndex(max(0, index - 2))
        data = self.fit.diagnostics
        w, h = self.fit.size
        status = f"{w} × {h} px    ·    {len(self.fit.views)} views    ·    {MODELS[self.fit.settings.model]}"
        if "validation" in data:
            status += f"    ·    Validation RMS {data['validation']['rms_px']:.4f} px"
        else:
            status += "    ·    No independent validation yet"
        self.summary.setToolTip(status)
        self.summary.setText(status)
        if index >= 3:
            return
        with QSignalBlocker(self.choice):
            self.choice.clear()
            if index == 0:
                for i, s in enumerate(data.get("guide", {}).get("suggestions", [])):
                    self.choice.addItem(f"{i + 1}    {s['target']}")
            if index == 1:
                self.choice.addItems(
                    ["Stability · P95 shift", "Projection uncertainty · 1σ", "Model disagreement"]
                )
                self.choice.setCurrentIndex(self.map_index)
            if index == 2:
                self.choice.addItem("Training points")
                if "validation" in data:
                    self.choice.addItems(["Validation points", "Validation error · P95"])
                    if data["validation"].get("crossfit_support"):
                        self.choice.addItem("Separate corners · P95")
        self.choice.setVisible(self.choice.count() > 0)
        self.overlay.setVisible(index == 0 and self.choice.count() > 0)
        self.capture.setVisible(index == 0)
        self.action.setText(("Plan next views", "Run stability check", self.validate.text())[index])
        self.update_map()

    def guide_peak(self):
        field = self.canvas.field
        if field is not None and np.isfinite(field).any():
            self.canvas.request_guide(np.unravel_index(np.nanargmax(field), field.shape))

    def guide_here(self, x, y):
        """Select a real suggestion, reporting the actual distance to the request."""
        if self.fit is None or self.window.job:
            return
        if "guide" not in self.fit.diagnostics:
            self.window.analyze("guide", then=lambda: self.guide_here(x, y))
            return
        point = np.array([x, y])
        choices = []
        for i, spec in enumerate(self.fit.diagnostics["guide"]["suggestions"]):
            mesh = project_board(self.fit.board, self.fit.size, np.array(spec["pose"]), self.fit)
            xy = mesh[1:-1, 1:-1].reshape(-1, 2)
            distance = np.linalg.norm(xy - point, axis=1)
            j = int(np.argmin(distance))
            choices.append((distance[j], i, xy[j]))
        if not choices:
            return
        _, index, nearest = min(choices, key=lambda row: row[0])
        self.tabs.setCurrentIndex(0)
        self.choice.setCurrentIndex(index)
        self.overlay.setChecked(True)
        self.canvas.focused = point, nearest
        self.update_map()

    def update_map(self, *_):
        page = self.tabs.currentIndex()
        if not self.fit or page >= 3:
            return
        f = self.fit
        d = f.diagnostics
        i = max(0, self.choice.currentIndex())
        if page == 1:
            self.map_index = i
        if self.sender() is self.choice and page == 0:
            self.canvas.focused = None
        self.canvas.display(f, page, i, self.overlay.isChecked())
        self.weakest.setVisible(page == 1 and self.canvas.field is not None)
        self.action.setEnabled(True)
        self.title.setText(("Suggested views", "Projection stability", "Observed support")[page])
        cfg = f.settings
        self.subtitle.setText(
            "Working area    "
            + "  ×  ".join(
                f"{a * 100:g}–{b * 100:g}%" for a, b in zip(cfg.region[:2], cfg.region[2:])
            )
        )
        rows = []
        if page == 0:
            desc = d.get(
                "guide_error", "Plan a full-board pose to improve coverage in the working area."
            )
            if "guide" in d:
                guide = d["guide"]
                spec = guide["suggestions"][i]
                zone = spec["zone"]
                rows = [
                    ("Board tilt", f"{spec['tilt_deg']:.1f}°"),
                    ("Roll", f"{spec['roll_deg']:.1f}°"),
                    ("Center depth", f"{spec['center_z_mm']:.0f} mm"),
                    ("Points if captured", f"{spec['before'][zone]} → {spec['after'][zone]}"),
                    ("Smallest square", f"{spec['min_pitch_px']:.1f} px"),
                ]
                ratio = spec["predicted_spread_ratio"]
                noun = "view" if i == 0 else "views"
                desc = (
                    f"Get a detected point inside the gold box. Estimated corner uncertainty "
                    f"drops by {1 - ratio:.0%} after {i + 1} {noun}. Replan after capture."
                )
                if not spec["added"][zone]:
                    desc = "No crossing is predicted in this box. A sharp edge view may still help. Save it manually or try higher resolution."
                if self.canvas.focused is not None and self.overlay.isChecked():
                    point, nearest = self.canvas.focused
                    distance = np.linalg.norm(point - nearest)
                    desc = (
                        f"White ring · requested location. The nearest planned crossing is "
                        f"{distance:.1f} px away. Check the measured position after capture."
                    )
                self.action.setText("Replan views")
        elif page == 1 and i:
            field = self.canvas.field
            uncertainty = i == 1
            self.title.setText("Projection uncertainty" if uncertainty else "Model disagreement")
            if field is not None:
                rows = [
                    ("Median", f"{np.nanmedian(field):.4f} px"),
                    ("Peak", f"{np.nanmax(field):.4f} px"),
                    ("Unavailable", str(np.count_nonzero(~np.isfinite(field)))),
                ]
            if uncertainty:
                self.action.setText("See training coverage")
                desc = "The fit could not estimate uncertainty. Check coverage and board tilt."
                if field is not None:
                    desc = (
                        "Each cell shows the longer 1σ axis for a fixed ray. This estimate "
                        "depends on the fitted model and can miss shared bias. Click a cell to plan a view."
                    )
                    if f.spline is not None:
                        count = np.count_nonzero(self.canvas.indirect)
                        rows.append(("Extrapolated cells", str(count)))
                        if count:
                            desc = (
                                "Gold stripes mark predictions that depend on spline controls with "
                                "no direct measurements. A small 1σ value there can be misleading."
                            )
            else:
                comparison = d.get("comparison", d.get("selection"))
                self.action.setText("Compare lenses" if comparison is None else "Compare rays")
                desc = (
                    "Refit other eligible models on these same photos. Compare their rays "
                    "with the active lens after allowing one rotation per model."
                )
                if comparison is not None and not eligible_alternatives(f):
                    desc = "The active fit has no eligible alternative. Review the lens comparison to see why."
                    self.action.setText("See lens comparison")
                elif field is not None:
                    result = d["disagreement"]
                    rows.extend(
                        [
                            ("Other fits", str(len(result["models"]))),
                            ("Failed fits", str(len(result["failures"]))),
                        ]
                    )
                    desc = (
                        "Largest shift from the active lens after alignment. "
                        "Agreement alone cannot establish accuracy. Compared with "
                        + ", ".join(result["models"][:2])
                        + (
                            f" and {len(result['models']) - 2} more."
                            if len(result["models"]) > 2
                            else "."
                        )
                    )
        elif page == 1:
            desc = d.get(
                "stability_error",
                "Resample groups of photos to test how the fitted lens changes. Similar poses stay together.",
            )
            if "stability" in d:
                s = d["stability"]
                rows = [
                    ("Successful refits", f"{s['usable']} / {s['requested']}"),
                    ("Center median", f"{decimal(s['center_median_px'])} px"),
                    ("Corner median", f"{decimal(s['corners_median_px'])} px"),
                    ("Peak shift", f"{s['peak_px']:.3f} px"),
                    ("Pixel tolerance", f"{cfg.tolerance_px:g} px"),
                ]
                groups = s.get("groups", len(self.fit.views))
                desc = (
                    f"Resampled {groups} groups of photos. Each cell shows how far its prediction "
                    "moved in 95% of refits. Peak is the largest available value."
                )
                if s.get("missing_cells"):
                    desc += f" {s['missing_cells']:,} striped cells lack a reliable shift."
            self.action.setText(f"Resample {cfg.samples} times")
        else:
            key = "crossfit_support" if i == 3 else "support"
            area = d["validation"][key] if i else self.canvas.train
            self.action.setText(self.validate.text())
            counts = area["corner_counts"]
            rows = [("Observed grid cells", f"{area['occupied']} / 96")]
            if i >= 2:
                self.title.setText("Separate corner error" if i == 3 else "Held-out error")
                local = d["validation"]["crossfit_local_errors" if i == 3 else "local_errors"]
                high = local["highest"]
                rows.append(
                    (f"Cells over {local['tolerance_px']:g} px", str(local["above_tolerance"]))
                )
                if high:
                    self.action.setText("Inspect highest P95 cell")
                    rows.extend(
                        [
                            ("Highest cell P95", f"{high['p95_px']:.4f} px"),
                            ("Row, column", f"{high['row']}, {high['column']}"),
                            ("Points in that cell", str(high["points"])),
                        ]
                    )
                desc = (
                    ("Only other corners located the board for each prediction. " if i == 3 else "")
                    + "P95 covers about 95% of misses in a cell. Gold marks cells over the limit. Stripes mean no data. Click a cell to inspect its largest miss."
                )
            else:
                rows.extend(
                    (name, f"{v} {'point' if v == 1 else 'points'}")
                    for name, v in zip(CORNERS, counts)
                )
                desc = "Each corner box spans 10% of the working width and height. Stripes mean no observations. Click a cell to find the nearest planned crossing."
        for j, (name, value) in enumerate(self.values):
            name.setText(rows[j][0] if j < len(rows) else "")
            value.setText(rows[j][1] if j < len(rows) else "")
            name.setVisible(j < len(rows))
            value.setVisible(j < len(rows))
        self.detail.setText(desc)
        self.detail.setToolTip(desc)

    def perform(self):
        index = self.tabs.currentIndex()
        if index == 1 and self.choice.currentIndex() == 1:
            self.tabs.setCurrentIndex(2)
            return
        if index == 1 and self.choice.currentIndex() == 2:
            data = self.fit.diagnostics
            if "comparison" not in data and "selection" not in data:
                self.window.analyze("comparison")
            elif eligible_alternatives(self.fit):
                self.window.analyze("disagreement")
            else:
                self.tabs.setCurrentIndex(3)
            return
        if index == 2:
            if self.canvas.targets:
                cell = max(self.canvas.targets, key=lambda ij: self.canvas.field[ij])
                _, view, point = self.canvas.targets[cell]
                self.inspect_cell(view, point, self.canvas.separate)
                return
            self.window.validate_photos()
        else:
            self.window.analyze(("guide", "stability")[index])

    def checklist(self):
        if self.fit:
            self.tabs.setCurrentIndex(4)
            self.guide.verticalScrollBar().setValue(self.guide.verticalScrollBar().maximum())

    def show_error_map(self, *, separate=True):
        """Prefer points kept separate from pose fitting if the check was possible."""
        self.tabs.setCurrentIndex(2)
        self.choice.setCurrentIndex(3 if separate and self.choice.count() > 3 else 2)

    def inspect_region(self, separate):
        """Find the largest miss in the exact box used by the checklist, independent of map cells."""
        fit = self.fit
        result = fit.diagnostics["validation"]
        where, _ = highest_p95(result["crossfit_support" if separate else "support"])
        key = ("crossfit_" if separate else "") + "residual_measured_minus_projected_px"
        best = None
        for index, view in enumerate(result["views"]):
            if key not in view:
                continue
            xy = view["measured_px"]
            mask = checklist_mask(xy, fit.size, fit.settings.region, where)
            if mask.any():
                errors = np.linalg.norm(view[key], axis=1)
                point = int(np.argmax(np.where(mask, errors, -1)))
                if best is None or errors[point] > best[0]:
                    best = errors[point], index, point
        if best is not None:
            self.inspect_cell(best[1], best[2], separate)

    def inspect_cell(self, index, point, separate):
        if not self.fit or self.window.job or not self.window.validation_paths:
            return
        result = self.fit.diagnostics["validation"]
        row = result["views"][index]
        path = self.window.validation_paths[row["source_index"]]
        ValidationPhoto(self, path, result, row, point=point, separate=separate).exec()
