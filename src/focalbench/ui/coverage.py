"""Measured coverage shared by the photo selector and capture preview."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QToolTip, QWidget

from ..grid import cell_indices, counts
from ..quality import MIN_COVERED_CELLS, corner_masks
from .style import AQUA, box, label


class CoverageGrid(QWidget):
    selected = Signal(int)

    def __init__(self, *, compact=False):
        super().__init__()
        self.compact = compact
        self.setMinimumSize(156, 70 if compact else 145)
        self.setMouseTracking(True)
        self.mirrored = False
        self.area = QRectF()
        self.highlight = None
        self.clear()

    def clear(self):
        self.size_px = None
        self.grid = np.zeros((8, 12), dtype=int)
        self.boxes = np.zeros(4, dtype=int)
        self.owners = {}
        self.highlight = None
        self.update()

    @property
    def occupied(self):
        return np.count_nonzero(self.grid)

    @property
    def meets_coverage(self):
        return self.occupied >= MIN_COVERED_CELLS and self.boxes.all()

    def display(self, indexed, region, size=None):
        """Use only selected or saved images. A live frame never changes the counts."""
        self.clear()
        self.region = region
        sizes = {v.size for _, v in indexed}
        if len(sizes) > 1:
            return
        self.size_px = next(iter(sizes), size)
        if not indexed:
            self.points = np.empty((0, 2))
            return
        # Match the live preview to detector coordinates before optional refinement.
        self.points = np.vstack([v.original if self.compact else v.pixels for _, v in indexed])
        self.boxes = corner_masks(self.points, self.size_px, region).sum(axis=1)
        cells = cell_indices(self.points, self.size_px, region)
        self.grid = counts(cells)
        if not self.compact:
            start = 0
            for row, view in indexed:
                end = start + len(view.ids)
                for cell in np.unique(cells[start:end]):
                    if cell >= 0:
                        self.owners.setdefault(cell, []).append(row)
                start = end

    def focus(self, view):
        self.highlight = None
        if view is not None and view.usable and view.size == self.size_px:
            self.highlight = view
        self.update()

    def _cell(self, event):
        if self.compact or not self.size_px or not self.area.contains(event.position()):
            return None
        pos = event.position() - self.area.topLeft()
        col = min(11, int(pos.x() * 12 / self.area.width()))
        row = min(7, int(pos.y() * 8 / self.area.height()))
        return row * 12 + col

    def mouseMoveEvent(self, event):
        cell = self._cell(event)
        self.setCursor(Qt.PointingHandCursor if cell in self.owners else Qt.ArrowCursor)
        if cell is None:
            QToolTip.hideText()
            return
        n = len(self.owners.get(cell, []))
        msg = "No selected photo covers this cell."
        if n:
            msg = f"{self.grid.flat[cell]} points in {n} selected photos. Click to inspect."
        QToolTip.showText(event.globalPosition().toPoint(), msg, self)

    def mousePressEvent(self, event):
        rows = self.owners.get(self._cell(event))
        if rows and event.button() == Qt.LeftButton:
            self.selected.emit(rows[0])
            rows.append(rows.pop(0))

    def paintEvent(self, _):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#102639"))
            if not self.size_px:
                p.setPen(QColor("#c4dae8"))
                p.drawText(self.rect(), Qt.AlignCenter, "Waiting for matching images")
                return
            w, h = self.size_px
            inset = 6 if self.compact else 16
            scale = min((self.width() - 2 * inset) / w, (self.height() - 2 * inset) / h)
            origin = np.array([self.width() - scale * w, self.height() - scale * h]) / 2
            if self.mirrored:
                p.translate(self.width(), 0)
                p.scale(-1, 1)
            rect = QRectF(*origin, scale * w, scale * h)
            p.setPen(QPen(QColor("#668397"), 1))
            p.drawRect(rect)
            lo, hi = np.array(self.region).reshape(2, 2) * [w, h] * scale + origin
            self.area = QRectF(QPointF(*lo), QPointF(*hi))
            dx, dy = (hi - lo) / [12, 8]
            peak = max(1, self.grid.max())
            for i, j in np.ndindex(self.grid.shape):
                n = self.grid[i, j]
                color = QColor("#19364a" if not n else "#18505b")
                if self.compact and n:
                    strength = np.sqrt(n / peak)
                    color = QColor(19, round(76 + 145 * strength), round(86 + 103 * strength))
                p.fillRect(QRectF(lo[0] + j * dx, lo[1] + i * dy, dx - 1, dy - 1), color)
            p.setRenderHint(QPainter.Antialiasing)
            p.setClipRect(rect)
            current = ()
            if self.highlight:
                current = self.highlight.original if self.compact else self.highlight.pixels
            for points, color, width in (
                (self.points if not self.compact else (), AQUA, 3),
                (current, "#ffce70", 2 if self.compact else 5),
            ):
                if len(points):
                    p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap))
                    p.drawPoints(
                        QPolygonF([QPointF(*xy) for xy in (points + 0.5) * scale + origin])
                    )
            if self.compact:
                return
            p.setClipping(False)
            for zone, n in enumerate(self.boxes):
                color = QColor(AQUA if n else "#ffce70")
                p.setPen(QPen(color, 1.5, Qt.SolidLine if n else Qt.DashLine))
                start = lo + (hi - lo) * 0.9 * [zone % 2, zone // 2]
                p.drawRect(QRectF(*start, *((hi - lo) * 0.1)))


class PhotoCoverage(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        root = box(self)
        title = box(row=True, margin=(13, 10, 12, 10))
        title.addWidget(label("Photo coverage", "heading"))
        title.addStretch()
        self.count = label("", "badge")
        title.addWidget(self.count)
        root.addLayout(title)
        self.map = CoverageGrid()
        root.addWidget(self.map, 1)
        tip = label("Gold · current photo     Teal · selected photos", "hint")
        tip.setMargin(7)
        tip.setToolTip("Click a measured cell to cycle through its photos. Dashed boxes are empty.")
        root.addWidget(tip)

    def display(self, indexed, region):
        self.map.display(indexed, region)
        self.count.setText(f"{self.map.occupied} / 96 cells" if self.map.size_px else "—")
