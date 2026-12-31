"""Local camera acquisition and image-folder replay with a shared full-resolution detector."""

import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Event
from time import monotonic

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, QSignalBlocker, QStandardPaths, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QMessageBox,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

from ..board import images_in, read_image
from ..capture import (
    SteadyBurst,
    alignment,
    check_frame,
    inspect_frame,
    off_target,
    preview_corner,
    replan,
    store_frame,
)
from ..grid import cell_indices
from ..guidance import guide_target, starter
from ..quality import MIN_COVERED_CELLS
from .cameras import Camera, cameras
from .coverage import CoverageGrid
from .dialogs import note
from .review import AMBER, NAVY, draw_target, fit_rect, points_on_screen
from .style import AQUA, box, button, frame, label
from .window import Job


def _capture_folder():
    """Desktop launchers can start in a read-only or temporary directory."""
    flatpak = os.environ.get("FLATPAK_ID")
    if not flatpak and not os.environ.get("APPIMAGE"):
        return Path.cwd() / "captures"
    pictures = Path(QStandardPaths.writableLocation(QStandardPaths.PicturesLocation))
    folder = pictures / "FocalBench"
    # Flatpak only mounts this subfolder if the user has a Pictures directory.
    if flatpak and not os.access(folder, os.W_OK):
        return Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)) / "captures"
    return folder


class Source(QThread):
    """Own the device entirely on the worker thread. Bound the queue to one preview."""

    frame_ready = Signal(object, str)
    notice = Signal(str)

    def __init__(self, parent, board, settings, device, resolution, paths=None):
        super().__init__(parent)
        self.board = board
        self.settings = settings
        self.device = device
        self.resolution = resolution
        self.paths = paths
        self.error = None
        self.next_frame = Event()
        self.next_frame.set()

    def run(self):
        device = None
        try:
            if not self.paths:
                if self.device.backend == cv.CAP_ANY:
                    device = cv.VideoCapture(self.device.index)
                else:
                    device = cv.VideoCapture(self.device.index, self.device.backend)
                if not device.isOpened():
                    raise ValueError(
                        f"{self.device.name} unavailable. Refresh the list and check camera permissions."
                    )
                if self.resolution:
                    w, h = self.resolution
                    device.set(cv.CAP_PROP_FRAME_WIDTH, w)
                    device.set(cv.CAP_PROP_FRAME_HEIGHT, h)
                self.notice.emit("Check focus, zoom and exposure are locked on the device.")
            i = 0
            while not self.isInterruptionRequested():
                if not self.next_frame.wait(0.05):
                    continue
                self.next_frame.clear()
                if self.paths:
                    path = self.paths[i]
                    image = read_image(path)
                    title = f"Replay   ·   {i + 1} of {len(self.paths)}   ·   {path.name}"
                    i = (i + 1) % len(self.paths)
                else:
                    ok, image = device.read()
                    if not ok or image is None:
                        raise ValueError(
                            "Camera stopped delivering frames. Check the device and reconnect."
                        )
                    title = self.device.name
                if self.isInterruptionRequested():
                    break
                data = inspect_frame(image, self.board, self.settings)
                self.frame_ready.emit(data, title)
        except (cv.error, ValueError, OSError, RuntimeError) as error:
            self.error = str(error)
        finally:
            if device is not None:
                device.release()


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(340, 240)
        self.photo = QImage()
        self.frame = None
        self.mirrored = False
        self.overlay = None
        self.arrow = None

    def display(self, data):
        self.frame = data
        if data is None:
            self.photo = QImage()
        else:
            image = data.image
            h, w = image.shape[:2]
            self.photo = QImage(image.data, w, h, image.strides[0], QImage.Format_BGR888).copy()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(NAVY))
        if self.photo.isNull():
            p.setPen(QColor("#c8dceb"))
            p.drawText(self.rect(), Qt.AlignCenter, "Start a camera or replay an image folder.")
        else:
            view = self.frame.view
            rect = fit_rect(self, view.size, 0)
            if self.mirrored:
                # Reflect the entire drawing about the center of the preview.
                # Image, printed markers, detections and guide share camera axes.
                p.translate(2 * rect.center().x(), 0)
                p.scale(-1, 1)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawImage(rect, self.photo)
            p.setRenderHint(QPainter.Antialiasing)
            p.setClipRect(rect)
            if self.overlay is not None:
                draw_target(p, points_on_screen(self.overlay, rect, view.size), self.board, True)
            if view.usable:
                points = points_on_screen(view.original, rect, view.size)
                dots = QPolygonF([QPointF(*xy) for xy in points])
                for color, width in (("#0b3640", 6), (AQUA, 3.5)):
                    p.setPen(QPen(QColor(color), width, Qt.SolidLine, Qt.RoundCap))
                    p.drawPoints(dots)
            if self.overlay is not None and self.arrow is not None:
                start, end = points_on_screen(np.array(self.arrow), rect, view.size)
                length = np.linalg.norm(end - start)
                if length >= 18:
                    direction = (end - start) / length
                    normal = np.array([-direction[1], direction[0]])
                    tip = end - direction * min(15, length / 2)
                    p.setBrush(Qt.NoBrush)
                    for ink, width in ((NAVY, 8), (AMBER, 4)):
                        p.setPen(QPen(QColor(ink), width, Qt.SolidLine, Qt.RoundCap))
                        p.drawLine(QPointF(*start), QPointF(*end))
                        for sign in (-1, 1):
                            p.drawLine(QPointF(*end), QPointF(*(tip + sign * normal * 8)))
        p.end()


class CaptureDialog(QDialog):
    """Capture is opt-in. No device is opened and no file is written on construction."""

    def __init__(self, parent, *, preferred=None):
        super().__init__(parent)
        self.setWindowTitle("Guided capture")
        screen = self.screen().availableGeometry()
        self.resize(min(screen.width() - 30, 1160), min(screen.height() - 65, 805))
        self.board = parent.board
        self.settings = parent.settings
        self.original_fit = parent.fit if not parent.is_demo else None
        self.previous_views = (
            [] if parent.is_demo else [parent.views[i] for i in parent.sidebar.checked()]
        )
        self.saved = []
        self.new_views = []
        self.source = None
        self.planner = None
        self.closing = None
        self.burst = SteadyBurst()
        self.saved_until = 0.0
        self.reading = None
        self.previous = None
        self.mesh = self.goal = None
        self.image_size = None
        self.destination = _capture_folder() / datetime.now().strftime("session-%Y%m%d-%H%M%S")
        self.preferred = preferred if preferred is not None and preferred >= 0 else None
        root = box(self, margin=12, gap=9)
        top = box(row=True, gap=8)
        top.addWidget(label("Guided capture", "heading"))
        top.addStretch()
        self.device = QComboBox()
        self.device.setAccessibleName("Camera name")
        self.device.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.device.setMinimumWidth(214)
        self.device.setMaximumWidth(330)
        top.addWidget(self.device, 1)
        self.number = QSpinBox()
        self.number.setRange(0, 99)
        self.number.setAccessibleName("Manual camera index")
        top.addWidget(self.number)
        self.refresh = button(
            "", self.refresh_cameras, role="tool", symbol="reset", tip="Refresh camera list"
        )
        self.refresh.setAccessibleName("Refresh camera list")
        top.addWidget(self.refresh)
        self.device.currentIndexChanged.connect(self.camera_changed)
        self.refresh_cameras()
        self.resolution = QComboBox()
        self.resolution.setAccessibleName("Requested resolution")
        self.resolution.addItem("Device default", None)
        sizes = [(640, 480), (1280, 720), (1920, 1080), (3840, 2160)]
        if self.previous_views:
            size = self.previous_views[0].size
            sizes = [size] + [s for s in sizes if s != size]
        for w, h in sizes:
            self.resolution.addItem(f"{w} × {h}", (w, h))
        if self.previous_views:
            self.resolution.setCurrentIndex(1)
        top.addWidget(self.resolution)
        self.start = button("Start camera", self.toggle, symbol="camera")
        self.replay = button("Replay folder…", self.replay_folder, symbol="folder")
        top.addWidget(self.start)
        top.addWidget(self.replay)
        root.addLayout(top)
        main = frame()
        area = box(main, row=True, gap=16, margin=13)
        root.addWidget(main, 1)
        left = box(gap=9)
        instructions = frame("soft")
        banner = box(instructions, row=True, margin=(10, 6, 10, 6), gap=10)
        self.badge = label("No frame", "badge")
        banner.addWidget(self.badge)
        self.message = label("Choose a camera, then click Start camera.", "value")
        self.message.setWordWrap(True)
        self.message.setMinimumHeight(38)
        banner.addWidget(self.message, 1)
        self.tally = label("0 saved", "badge")
        banner.addWidget(self.tally)
        left.addWidget(instructions)
        self.preview = Preview()
        self.preview.board = self.board
        left.addWidget(self.preview, 1)
        self.adjustment = label("", "value")
        self.adjustment.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.addWidget(self.adjustment)
        orientation = box(row=True, gap=12)
        self.mirror = QCheckBox("Mirror live preview")
        self.mirror.setChecked(parent.mirror_live_preview)
        self.mirror.setToolTip(
            "Flip left and right on screen when facing the camera. "
            "Turn off to see the view as it will be saved."
        )
        orientation.addWidget(self.mirror)
        self.orientation = label("", "hint")
        self.orientation.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        orientation.addWidget(self.orientation, 1)
        left.addLayout(orientation)
        self.caption = label(self.board.label, "muted")
        self.caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.addWidget(self.caption)
        area.addLayout(left, 1)
        controls = QWidget()
        controls.setFixedWidth(286)
        area.addWidget(controls)
        side = box(controls, gap=5)
        side.addWidget(label("NEXT SHOT", "caps"))
        self.target = label("", "heading")
        side.addWidget(self.target)
        self.pose = note("", 280)
        side.addWidget(self.pose)
        self.outline = QCheckBox("Show gold guide")
        self.outline.setChecked(True)
        side.addWidget(self.outline)
        self.append = QCheckBox("Add to current images")
        self.append.setChecked(bool(self.previous_views))
        self.append.setEnabled(bool(self.previous_views))
        side.addWidget(self.append)
        side.addSpacing(4)
        side.addWidget(label("SAVED POINTS BY AREA", "caps"))
        self.zones = []
        for row in range(2):
            controls = box(row=True, gap=6)
            for col in range(2):
                area_button = button("", role="captureZone")
                area_button.setCheckable(True)
                area_button.clicked.connect(lambda _, i=row * 2 + col: self.change_goal(i))
                controls.addWidget(area_button, 1)
                self.zones.append(area_button)
            side.addLayout(controls)
        self.stats = label("", "hint")
        self.stats.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.addWidget(self.stats)
        self.coverage = CoverageGrid(compact=True)
        self.coverage.setMaximumHeight(140)
        self.coverage.setToolTip(
            "Brighter cells have more saved points. Gold dots are the current frame."
        )
        self.progress = label("", "value")
        self.gain = label("", "hint")
        self.gain.setToolTip(self.coverage.toolTip())
        side.addWidget(self.progress)
        side.addWidget(self.coverage, 1)
        side.addWidget(self.gain)
        self.auto = QCheckBox("Auto-save when aligned and steady")
        self.auto.setToolTip(
            "Save after three steady frames that pass the guide and quality checks."
        )
        side.addWidget(self.auto)
        self.sharpest = QCheckBox("Prefer sharpest of 3 steady frames")
        self.sharpest.setToolTip(
            "Keep the frame with the strongest corner edges. All three must pass the "
            "alignment, motion and image quality checks. Save frame always uses the live image."
        )
        self.sharpest.hide()
        self.auto.toggled.connect(self.sharpest.setVisible)
        self.sharpest.toggled.connect(self.reset_motion)
        side.addWidget(self.sharpest)
        self.pause = QCheckBox("Pause at coverage goal")
        self.pause.setToolTip(
            f"Pause auto-save after at least 12 views cover {MIN_COVERED_CELLS} of 96 cells "
            "with at least 15% of points in each quarter. Validate to check accuracy."
        )
        self.pause.setVisible(False)
        self.auto.toggled.connect(self.pause.setVisible)
        side.addWidget(self.pause)
        self.next = button("Next replay frame", self.advance)
        self.next.hide()
        side.addWidget(self.next)
        self.snap = button(
            "Save frame",
            self.save_frame,
            role="primary",
            tip="Save the original camera image without overlays or preview mirroring",
        )
        self.snap.setEnabled(False)
        side.addWidget(self.snap)
        self.save_key = QShortcut(QKeySequence(Qt.Key_Space), self)
        self.save_key.setAutoRepeat(False)
        self.save_key.setEnabled(False)
        self.save_key.activated.connect(self.save_frame)
        dest = box(row=True, gap=10)
        dest.addWidget(button("Save folder…", self.choose))
        self.folder = label(str(self.destination), "muted")
        self.folder.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.folder.setToolTip(str(self.destination))
        dest.addWidget(self.folder, 1)
        root.addLayout(dest)
        bottom = box(row=True, gap=10)
        self.status = label("Files are saved locally. Closing keeps any saved PNGs.", "hint")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        bottom.addWidget(self.status, 1)
        bottom.addWidget(button("Close", self.reject))
        self.finish = button("Import saved frames", self.accept, role="primary")
        self.finish.setEnabled(False)
        bottom.addWidget(self.finish)
        root.addLayout(bottom)
        self.mirror.toggled.connect(self.orient_preview)
        self.outline.toggled.connect(self.refresh_goal)
        self.append.toggled.connect(self.reset_plan)
        self.auto.toggled.connect(self.reset_motion)
        self.reset_plan()
        self.orient_preview()

    @property
    def views(self):
        return (self.previous_views if self.append.isChecked() else []) + self.new_views

    def refresh_cameras(self):
        previous = self.device.currentData() or getattr(self.parent(), "last_camera", None)
        with QSignalBlocker(self.device):
            self.device.clear()
            for camera in cameras():
                self.device.addItem(f"{camera.name}  ·  {camera.index}", camera)
            self.device.addItem("Camera number…", None)
            if previous:
                for i in range(self.device.count()):
                    if self.device.itemData(i) == previous:
                        self.device.setCurrentIndex(i)
                        break
        self.camera_changed()

    def camera_changed(self):
        self.number.setVisible(self.device.currentData() is None)
        self.device.setToolTip(self.device.currentText())

    def source_controls(self, enabled):
        for widget in (self.device, self.number, self.refresh, self.resolution, self.replay):
            widget.setEnabled(enabled)

    def reset_motion(self):
        self.burst = SteadyBurst()

    def update_coverage(self):
        views = self.views
        grid = self.coverage
        grid.display(list(enumerate(views)), self.settings.region, self.image_size)
        self.totals = grid.grid.reshape(2, 4, 2, 6).sum(axis=(1, 3)).ravel()
        self.shares = self.totals / max(1, self.totals.sum())
        cells = grid.occupied
        self.progress.setText(f"{len(views)} views   ·   {cells}/96 cells")
        self.goal_met = (
            len(views) >= 12 and cells >= MIN_COVERED_CELLS and self.shares.min() >= 0.15
        )
        suffix = "  ·  Coverage goal met" if self.goal_met else ""
        self.tally.setText(f"{len(self.saved)} saved{suffix}")
        self.tally.setToolTip(self.pause.toolTip())
        self.progress.setToolTip(self.pause.toolTip())
        self.preview_gain()

    def preview_gain(self):
        view = self.reading.view if self.reading else None
        grid = self.coverage
        grid.focus(view)
        text = "Teal · saved cells     Gold · current points"
        if grid.highlight is not None:
            cells = np.unique(cell_indices(view.original, view.size, self.settings.region))
            new = int(np.count_nonzero(grid.grid.ravel()[cells[cells >= 0]] == 0))
            text = f"Gold · current frame adds {new} new {'cell' if new == 1 else 'cells'}"
            if not new and self.shots:
                zone = self.shots[self.selected]["zone"]
                areas = cell_indices(view.original, view.size, self.settings.region, 2, 2)
                after = self.totals + np.bincount(areas[areas >= 0], minlength=4)
                name = preview_corner(zone, self.preview.mirrored)
                share = after[zone] / max(1, after.sum())
                text = f"{name} if saved   {self.shares[zone]:.1%} → {share:.1%}"
        self.gain.setText(text)

    def orient_preview(self):
        """Change only the live display. Keep replay and saved files in camera order."""
        replay = bool(self.source and self.source.paths)
        self.parent().mirror_live_preview = self.mirror.isChecked()
        self.mirror.setVisible(not replay)
        self.preview.mirrored = self.mirror.isChecked() and not replay
        self.coverage.mirrored = self.preview.mirrored
        self.coverage.update()
        self.label_guide()
        self.preview.update()
        self.preview_gain()
        if self.source and self.reading:
            self.feedback(self.reading, self.previous)

    def reset_plan(self):
        self.update_coverage()
        self.plan_fit = self.original_fit if self.append.isChecked() else None
        # Respect an explicit pose from Quality. Opening Capture directly
        # should always balance the included images, even with a saved fit.
        self.shots = []
        if self.plan_fit is not None and self.preferred is not None and not self.saved:
            self.shots = self.plan_fit.diagnostics.get("guide", {}).get("suggestions", [])
        self.populate(self.preferred or 0)
        self.snap.setEnabled(False)
        if not self.shots and len(self.views) >= 3 and self.planner is None:
            self.plan()

    def populate(self, index=0):
        self.selected = min(max(index, 0), len(self.shots) - 1)
        self.refresh_goal()

    def change_goal(self, preview_zone):
        zone = preview_zone ^ int(self.preview.mirrored)
        self.selected = next(i for i, shot in enumerate(self.shots) if shot["zone"] == zone)
        self.refresh_goal()
        if self.source and self.reading:
            self.feedback(self.reading, None)

    def label_guide(self):
        """Mirror the labels, point distribution and buttons together, never the data."""
        mirrored = self.preview.mirrored
        if self.source and self.source.paths:
            text = "Replay shows photos as saved."
        elif mirrored:
            text = "Saved photos keep the camera’s original orientation."
        else:
            text = "The preview matches saved photos."
        spec = self.shots[self.selected] if self.shots else None
        zones = {s["zone"] for s in self.shots}
        for i, widget in enumerate(self.zones):
            zone = i ^ int(mirrored)
            name = preview_corner(zone, mirrored)
            share = self.shares[zone]
            fraction = f"{share:.1%}" if self.shares.sum() else "—"
            widget.setText(f"{name}   {fraction}")
            widget.setChecked(spec is not None and spec["zone"] == zone)
            widget.setEnabled(zone in zones and not self.planner)
            widget.setToolTip(
                f"Whole quarter · {int(self.totals[zone])} measured points. "
                + (
                    "Choose this area for the next shot."
                    if zone in zones
                    else "No distinct pose available yet."
                )
            )
        if spec:
            zone = spec["zone"]
            corner = preview_corner(zone, mirrored)
            if mirrored:
                text = f"{corner} in the preview is {spec['target'].lower()} in saved photos."
            roll = round(spec["roll_deg"]) * (-1 if mirrored else 1)
            if "visible_ids" in spec:
                reason = "Partial board"
            elif spec.get("area"):
                reason = "Build coverage" if self.shares[zone] < 0.25 else "Vary the angle"
            else:
                reason = "Edge view"
            self.target.setText(f"{corner}   ·   {reason}")
            pose = f"Tilt {spec['tilt_deg']:.0f}°   ·   Roll {roll}°   ·   Depth {spec['center_z_mm']:.0f} mm"
            if "visible_ids" in spec:
                pose += "\nMatch the visible outline. Part of the board can be outside the frame."
            else:
                pose += "\nMatch the outline and hold still."
            self.pose.setText(pose)
        else:
            self.target.setText(f"Starting pose   {len(self.views) % 6 + 1} / 6")
            self.pose.setText("Match the outline. Vary the tilt to estimate the lens.")
        self.orientation.setText(text)

    def refresh_goal(self):
        self.reset_motion()
        self.mesh = self.goal = None
        self.preview.overlay = None
        self.preview.arrow = None
        self.adjustment.clear()
        self.label_guide()
        spec = self.shots[self.selected] if self.shots else None
        if self.image_size and (self.plan_fit is None or self.image_size == self.plan_fit.size):
            hint = spec or starter(self.board, self.image_size, len(self.views))
            self.mesh, self.goal = guide_target(
                self.board, self.image_size, hint, self.plan_fit if spec else None
            )
            if self.outline.isChecked():
                self.preview.overlay = self.mesh
        self.preview_gain()
        self.preview.update()

    def movement(self, view):
        """Quantify translation, size and roll against the matching visible detections."""
        self.preview.arrow = None
        self.adjustment.clear()
        if self.goal is None or not view.usable or self.planner:
            return
        if not off_target(view, self.goal, self.board):
            self.adjustment.setText("Outline matched")
            return
        match = alignment(view, self.goal, self.board)
        if match is None:
            return
        start, end, scale, turn = match
        dx, dy = end - start
        if self.preview.mirrored:
            dx, turn = -dx, -turn
        moves = []
        if abs(dx) >= 4:
            moves.append(f"{abs(dx):.0f} px {'left' if dx < 0 else 'right'}")
        if abs(dy) >= 4:
            moves.append(f"{abs(dy):.0f} px {'up' if dy < 0 else 'down'}")
        hints = []
        if moves:
            self.preview.arrow = start, end
            hints.append("Move " + " and ".join(moves))
        if abs(scale - 1) > 0.08:
            hints.append(f"Board {abs(scale - 1):.0%} too {'large' if scale > 1 else 'small'}")
        if abs(turn) >= 5:
            hints.append(f"Turn {abs(turn):.0f}° {'clockwise' if turn > 0 else 'counterclockwise'}")
        self.adjustment.setText(
            "   ·   ".join(hints) or "Position, size and rotation close to guide"
        )
        self.adjustment.setToolTip(self.adjustment.text())

    def choose(self):
        name = QFileDialog.getExistingDirectory(
            self, "Save original frames", str(self.destination.parent)
        )
        if name:
            self.destination = Path(name)
            self.folder.setText(name)
            self.folder.setToolTip(name)

    def replay_folder(self):
        name = QFileDialog.getExistingDirectory(self, "Replay calibration images")
        if name:
            try:
                self.open_source(images_in([name]))
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Cannot replay", str(error))

    def toggle(self):
        if self.source:
            self.source.requestInterruption()
            self.start.setEnabled(False)
            self.status.setText("Stopping source…")
        else:
            self.open_source()

    def open_source(self, paths=None):
        if self.source or self.closing is not None:
            return
        self.reading = None
        self.previous = None
        self.saved_until = 0.0
        self.reset_motion()
        camera = self.device.currentData()
        if not paths:
            self.parent().last_camera = camera
        self.image_size = None
        self.source = Source(
            self,
            self.board,
            self.settings,
            camera or Camera(self.number.value(), f"Camera {self.number.value()}"),
            self.resolution.currentData(),
            paths,
        )
        self.save_key.setEnabled(not paths)
        self.orient_preview()
        self.source.frame_ready.connect(self.receive)
        self.source.notice.connect(self.status.setText)
        self.source.finished.connect(self.stopped)
        self.source_controls(False)
        self.append.setEnabled(False)
        self.auto.setEnabled(not paths)
        if paths:
            self.auto.setChecked(False)
        self.next.setVisible(bool(paths))
        self.next.setEnabled(False)
        self.start.setText("Stop source")
        self.status.setText("Reading frames…")
        self.source.start()

    def show_badge(self, text, *, warning=False):
        style = "warning" if warning else "badge"
        if self.badge.objectName() != style:
            self.badge.setObjectName(style)
            self.badge.style().unpolish(self.badge)
            self.badge.style().polish(self.badge)
        self.badge.setText(text)

    def feedback(self, data, previous):
        """Explain the measured frame, including when the user retargets a paused replay."""
        if not self.source.paths and monotonic() < self.saved_until:
            self.show_badge("Saved")
            self.message.setText(f"Captured view {len(self.views)}.")
            return False, self.message.text()
        self.snap.setText("Save frame" if self.source.paths else "Save frame   ·   Space")
        self.movement(data.view)
        manual, reason = check_frame(
            data,
            self.board,
            self.views,
            previous,
            self.goal,
            camera=self.plan_fit,
            mirrored=self.preview.mirrored,
        )
        ready = "Aligned and steady. Ready to capture."
        badge = "Ready" if not reason else "Detected" if manual else "Check frame"
        self.show_badge(badge, warning=not manual)
        if self.source.paths and reason in ("", "Hold the target still."):
            reason = "Replay frame. Save it or advance to the next image."
        elif not self.auto.isChecked():
            ready = "Aligned and steady. Press Space to save."
        self.message.setText(reason or ready)
        self.message.setToolTip(reason)
        return manual, reason

    def receive(self, data, title):
        if self.closing is not None or not self.source or self.source.isInterruptionRequested():
            return
        v = data.view
        if self.image_size != v.size:
            self.image_size = v.size
            self.update_coverage()
            self.refresh_goal()
        self.previous = self.reading.view if self.reading else None
        self.reading = data
        self.preview_gain()
        manual, reason = self.feedback(data, self.previous)
        self.preview.display(data)
        self.caption.setText(f"{title}   ·   {v.size[0]} × {v.size[1]} px   ·   {self.board.label}")
        self.stats.setText(
            f"{len(v.ids)} points   ·   Contrast {data.contrast:.0f} / 255   ·   "
            f"Edge strength {data.sharpness:.1f}   ·   Pitch {data.pitch_px:.1f} px"
            if v.usable
            else ""
        )
        if self.planner and monotonic() >= self.saved_until:
            self.message.setText("Finding a new angle from saved measurements…")
            self.show_badge("Planning")
        self.snap.setEnabled(manual and not self.planner)
        if reason or self.planner:
            self.reset_motion()
        if self.source.paths:
            self.next.setEnabled(True)
            if not self.planner:
                self.status.setText(
                    "Replay uses the same detector as live capture. Automatic saving is off."
                )
        else:
            if self.auto.isChecked():
                if self.pause.isChecked() and self.goal_met:
                    self.pause_auto()
                elif not reason and not self.planner:
                    best = self.burst.offer(data)
                    if best is None and not self.sharpest.isChecked():
                        self.message.setText(f"Hold still   ·   {self.burst.count} / 3")
                    elif best is None:
                        self.message.setText(
                            f"Hold steady   ·   {self.burst.count} / 3 frames\n"
                            f"Best edge strength so far   {self.burst.best.sharpness:.1f}"
                        )
                    elif best is not None:
                        self.save_frame(automatic=best if self.sharpest.isChecked() else None)
            self.source.next_frame.set()

    def advance(self):
        if self.source:
            self.next.setEnabled(False)
            self.snap.setEnabled(False)
            self.source.next_frame.set()

    def save_frame(self, *, automatic=None):
        if not self.snap.isEnabled() or self.reading is None or self.planner or not self.source:
            return
        try:
            view = store_frame(automatic or self.reading, self.destination)
        except (cv.error, OSError, ValueError) as error:
            self.auto.setChecked(False)
            self.status.setText(str(error))
            self.status.setToolTip(str(error))
            return
        self.snap.setEnabled(False)
        if not self.source.paths:
            self.saved_until = monotonic() + 0.8
            self.preview.arrow = None
            self.adjustment.clear()
        self.append.setEnabled(False)
        self.finish.setEnabled(True)
        self.saved.append(view.path)
        self.new_views.append(view)
        self.update_coverage()
        self.status.setText(f"Saved {view.path.name}")
        self.show_badge("Saved best of 3" if automatic else "Saved")
        self.message.setText(
            "Advance to the next image."
            if self.source.paths
            else f"Captured view {len(self.views)}."
        )
        self.message.setToolTip(str(view.path))
        self.reset_motion()
        self.plan()
        if self.auto.isChecked() and self.pause.isChecked() and self.goal_met:
            self.pause_auto()

    def pause_auto(self):
        self.auto.setChecked(False)
        self.gain.setText("Coverage goal met · check the fit")
        self.tally.setText(f"{len(self.saved)} saved · Auto-save paused")
        self.pause.setChecked(False)

    def plan(self):
        views = self.views
        if len(views) < 3:
            self.populate()
            return
        self.status.setText("Updating the pose guide…")
        self.append.setEnabled(False)
        cfg = (
            replace(self.plan_fit.settings, mode="professional") if self.plan_fit else self.settings
        )
        self.planner = Job(lambda progress: replan(views, self.board, cfg, progress), self)
        self.planner.finished.connect(self.planned)
        self.label_guide()
        self.planner.start()

    def planned(self):
        job = self.planner
        self.planner = None
        job.deleteLater()
        if self.closing is not None:
            self.complete()
            return
        if job.error:
            self.plan_fit, self.shots = None, []
            self.status.setText(f"{job.error} Showing a starting pose.")
            self.status.setToolTip(job.error)
        else:
            self.plan_fit, self.shots = job.result
            self.status.setText("Guide updated. The complete calibration runs after import.")
        self.populate()
        self.append.setEnabled(bool(self.previous_views) and not self.source and not self.saved)
        if self.source and self.reading is not None:
            manual, _ = self.feedback(self.reading, None)
            self.snap.setEnabled(manual)

    def stopped(self):
        worker = self.source
        self.source = None
        self.reading = self.previous = None
        self.save_key.setEnabled(False)
        self.snap.setText("Save frame")
        self.reset_motion()
        worker.deleteLater()
        if self.closing is not None:
            self.complete()
            return
        self.status.setText(
            worker.error or "Source stopped. Saved frames remain in the destination folder."
        )
        self.status.setToolTip(self.status.text())
        self.start.setText("Start camera")
        self.source_controls(True)
        self.start.setEnabled(True)
        self.auto.setEnabled(True)
        self.append.setEnabled(bool(self.previous_views) and not self.saved and not self.planner)
        self.next.hide()
        self.snap.setEnabled(False)
        self.show_badge(
            "Source unavailable" if worker.error else "Stopped", warning=bool(worker.error)
        )
        self.message.setText(worker.error or "Choose a source to continue.")
        self.preview.display(None)
        self.preview.arrow = None
        self.preview_gain()
        self.stats.clear()
        self.adjustment.clear()
        self.orient_preview()

    def done(self, result):
        if self.closing is not None:
            return
        self.closing = result
        self.setEnabled(False)
        if self.source:
            self.source.requestInterruption()
        if self.planner:
            self.planner.cancelled = True
        self.complete()

    def complete(self):
        if self.source is None and self.planner is None:
            super().done(self.closing)

    def closeEvent(self, event):
        if self.source or self.planner:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
