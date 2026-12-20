"""A software-rendered orthographic view of the solved camera and target poses."""

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QComboBox, QFrame, QWidget

from .style import BLUE, GOLD, MUTED, TEAL, box, button, frame, label


class Scene(QWidget):
    selected = Signal(int)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(200, 150)
        self.fit = None
        self.index = None
        self.board_fixed = False
        self.targets = []
        self.drag = None
        self.reset()

    def reset(self):
        self.yaw = 0.86
        self.pitch = 0.52
        self.zoom = 1.0
        self.update()

    def wheelEvent(self, event):
        self.zoom = np.clip(self.zoom * 1.15 ** (event.angleDelta().y() / 120), 0.25, 8)
        self.update()

    def mouseDoubleClickEvent(self, event):
        self.reset()

    def mousePressEvent(self, event):
        self.drag = self.start = event.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            delta = event.position() - self.drag
            self.yaw += delta.x() * 0.011
            self.pitch = np.clip(self.pitch - delta.y() * 0.011, -1.55, 1.55)
            self.drag = event.position()
            self.update()

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.unsetCursor()
        if (event.position() - self.start).manhattanLength() < 4 and self.targets:
            distance, i = min(
                ((pt - event.position()).manhattanLength(), i) for pt, i in self.targets
            )
            if distance < 24:
                self.selected.emit(i)

    def _geometry(self):
        w, h = self.fit.board.size_mm
        board = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], dtype=float)
        # A pinhole frustum is a glyph. Poses are metric, lens distortion is not rendered here.
        iw, ih = self.fit.size
        d = 0.2 * max(w, h)
        camera = np.array(
            [[0, 0, 0], [-iw, -ih, 1], [iw, -ih, 1], [iw, ih, 1], [-iw, ih, 1]], float
        )
        camera *= [d / (2 * self.fit.params[0]), d / (2 * self.fit.params[1]), d]
        boards, cameras = ([board], []) if self.board_fixed else ([], [camera])
        for pose in self.fit.poses:
            rotation = cv.Rodrigues(pose[:3])[0]
            if self.board_fixed:
                cameras.append((camera - pose[3:]) @ rotation)
            else:
                boards.append(board @ rotation.T + pose[3:])
        return np.asarray(boards), np.asarray(cameras)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#f6f9fb"))
        self.targets = []
        if not self.fit:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "Calibrate to see target poses")
            p.end()
            return

        boards, cameras = self._geometry()
        turning = cv.Rodrigues(np.array([0, self.yaw, 0]))[0]
        rotation = cv.Rodrigues(np.array([self.pitch, 0, 0]))[0] @ turning
        all_xyz = np.concatenate([boards.reshape(-1, 3), cameras.reshape(-1, 3)])
        projected = all_xyz @ rotation.T
        low, high = projected.min(axis=0), projected.max(axis=0)
        scale = (
            min(
                (self.width() - 62) / max(high[0] - low[0], 1),
                (self.height() - 56) / max(high[1] - low[1], 1),
            )
            * self.zoom
        )
        center = np.array([self.width() / 2, self.height() / 2, 0.0])
        offset = center - scale * (low + high) / 2

        def transform(xyz):
            return (xyz @ rotation.T) * scale + offset

        def point(xyz):
            return QPointF(*xyz[:2])

        def polygon(arr):
            return QPolygonF([point(xyz) for xyz in arr])

        extent = np.ptp(all_xyz, axis=0).max()
        spacing = 10 ** np.floor(np.log10(max(extent, 1) / 4))
        if extent / spacing > 12:
            spacing *= 5
        floor = np.max(all_xyz[:, 1])
        mid = all_xyz.mean(axis=0)
        p.setPen(QPen(QColor("#e0e9ee"), 1))
        for i in range(-9, 10):
            for along in (0, 2):
                a = mid.copy()
                b = mid.copy()
                a[1] = b[1] = floor
                a[along] = b[along] = mid[along] + i * spacing
                a[2 - along] -= 9 * spacing
                b[2 - along] += 9 * spacing
                p.drawLine(point(transform(a)), point(transform(b)))

        if self.index is not None:
            eye = cameras[self.index if self.board_fixed else 0, 0]
            target = boards[0 if self.board_fixed else self.index]
            p.setPen(QPen(QColor(217, 124, 44, 152), 1.15, Qt.DashLine))
            for corner in target:
                p.drawLine(point(transform(eye)), point(transform(corner)))

        items = []
        for is_board, meshes in ((True, boards), (False, cameras)):
            for i, geometry in enumerate(transform(meshes)):
                active = self.board_fixed != is_board
                highlight = active and i == self.index
                items.append((highlight, -geometry[:, 2].mean(), is_board, i, geometry))
        for highlight, _, is_board, i, mesh in sorted(items, key=lambda item: item[:2]):
            active = self.board_fixed != is_board
            color = QColor(GOLD if highlight else (BLUE if active else TEAL))
            p.setPen(QPen(color, 2.2 if highlight else 1.25))
            fill = QColor(color)
            fill.setAlpha(54 if highlight or not active else 18)
            p.setBrush(fill)
            if is_board:
                p.drawPolygon(polygon(mesh))
                if highlight or not active:
                    self._checker(p, mesh)
                anchor = point(mesh[0])
            else:
                p.drawPolygon(polygon(mesh[1:]))
                anchor = point(mesh[0])
                for corner in mesh[1:]:
                    p.drawLine(anchor, point(corner))
                p.setBrush(color)
                p.drawEllipse(anchor, 3, 3)
            if active:
                self.targets.append((anchor, i))
                p.setBrush(color)
                p.drawEllipse(anchor, 3, 3)
            if highlight or not active:
                name = str(i + 1).zfill(2) if highlight else ("Target" if is_board else "Camera")
                label_w = 28 if highlight else 56
                dx = max(5, min(self.width() - label_w - 5, anchor.x() - 12))
                dy = anchor.y() - (25 if highlight or is_board else 40)
                bounds = QRectF(dx, max(3, dy), label_w, 19)
                p.setPen(Qt.NoPen)
                p.setBrush(color)
                p.drawRoundedRect(bounds, 4, 4)
                p.setPen(QColor("white"))
                p.drawText(bounds, Qt.AlignCenter, name)
        origin = QPointF(37, self.height() - 32)
        for i, (name, color) in enumerate(zip("XYZ", ("#ce5761", "#00947f", BLUE))):
            direction = QPointF(*rotation[:2, i])
            p.setPen(QPen(QColor(color), 2))
            p.drawLine(origin, origin + direction * 20)
            p.drawText(origin + direction * 29 + QPointF(-4, 4), name)
        p.setPen(QColor(MUTED))
        p.drawText(
            self.rect().adjusted(0, 0, -10, -8),
            Qt.AlignRight | Qt.AlignBottom,
            f"Grid {spacing:g} mm",
        )
        p.end()

    def _checker(self, p, mesh):
        cols = self.fit.board.columns
        rows = self.fit.board.rows
        if rows * cols > 400:
            return
        u = (mesh[1] - mesh[0]) / cols
        v = (mesh[3] - mesh[0]) / rows
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(23, 50, 73, 140))
        flip = self.fit.board.kind == "charuco" and self.fit.board.legacy and rows % 2 == 0
        for y in range(rows):
            for x in range((y + flip) % 2, cols, 2):
                a = mesh[0] + x * u + y * v
                p.drawPolygon(QPolygonF([QPointF(*q[:2]) for q in (a, a + u, a + u + v, a + v)]))


class ScenePanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.scene = Scene()
        root = box(self)
        bar = frame("topline")
        line = box(bar, row=True, gap=5, margin=(13, 7, 8, 7))
        line.addWidget(label("3D poses", "heading"))
        line.addStretch()
        self.mode = QComboBox()
        self.mode.addItems(["Camera fixed", "Target fixed"])
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.mode.setCurrentIndex(1)
        line.addWidget(self.mode)
        line.addWidget(button("", self.scene.reset, symbol="reset", role="tool", tip="Reset view"))
        root.addWidget(bar)
        root.addWidget(self.scene, 1)
        self.info = label("Drag to orbit   ·   Scroll to zoom", "hint")
        self.info.setMargin(7)
        root.addWidget(self.info)

    def change_mode(self, index):
        self.scene.board_fixed = bool(index)
        self.scene.reset()

    def display(self, fit, index):
        self.scene.fit, self.scene.index = fit, index
        self.scene.update()
        text = "Drag to orbit   ·   Scroll to zoom"
        if index is not None:
            x, y, z = fit.poses[index, 3:]
            text = f"Board origin in camera   ·   {x:.1f}, {y:.1f}, {z:.1f} mm"
        self.info.setText(text)
        self.info.setToolTip("Drag to orbit, scroll to zoom or click a pose origin to select it.")
