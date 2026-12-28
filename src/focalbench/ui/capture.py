"""Local camera acquisition and image-folder replay with a shared full-resolution detector."""

import os
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from threading import Event

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, QStandardPaths, Qt, QThread, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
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
from ..capture import check_frame, inspect_frame, preview_corner, replan, store_frame
from ..grid import cell_indices, corner_box
from ..guidance import guide_target, starter
from ..quality import MIN_COVERED_CELLS, corner_masks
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
                device = cv.VideoCapture(self.device)
                if not device.isOpened():
                    raise ValueError(
                        "Camera unavailable. Check the device number, permissions and other camera apps."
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
                    title = f"Camera {self.device}"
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
        self.corner = None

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
            if self.corner is not None:
                region, zone = self.corner
                limits = corner_box(view.size, region, zone)
                lo, hi = points_on_screen(limits, rect, view.size)
                target = QRectF(QPointF(*lo), QPointF(*hi))
                hits = corner_masks(view.original, view.size, region)[zone]
                reached = view.usable and hits.any()
                for color, width in ((NAVY, 5), (AQUA if reached else AMBER, 2.5)):
                    p.setPen(QPen(QColor(color), width))
                    p.drawRect(target)
                    if reached:
                        for xy in points[hits]:
                            p.drawEllipse(QPointF(*xy), 6, 6)
        p.end()


class CaptureDialog(QDialog):
    """Capture is opt-in. No device is opened and no file is written on construction."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Guided capture")
        self.resize(1050, 685)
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
        self.stable = 0
        self.reading = None
        self.previous = None
        self.mesh = self.goal = None
        self.image_size = None
        self.destination = _capture_folder() / datetime.now().strftime("session-%Y%m%d-%H%M%S")
        self.preferred = (
            parent.review.choice.currentIndex() if parent.review.tabs.currentIndex() == 0 else 0
        )
        root = box(self, margin=16, gap=12)
        top = box(row=True, gap=8)
        top.addWidget(label("Guided capture", "heading"))
        top.addStretch()
        top.addWidget(label("Device", "muted"))
        self.device = QSpinBox()
        self.device.setRange(0, 99)
        self.device.setAccessibleName("Camera index")
        self.device.setMinimumWidth(68)
        top.addWidget(self.device)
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
        self.preview = Preview()
        self.preview.board = self.board
        left.addWidget(self.preview, 1)
        orientation = box(row=True, gap=12)
        self.mirror = QCheckBox("Mirror live preview")
        self.mirror.setChecked(parent.mirror_live_preview)
        self.mirror.setToolTip(
            "Flip left and right on screen when facing the camera. "
            "Turn off to see the view as it will be saved."
        )
        orientation.addWidget(self.mirror)
        self.orientation = label("", "hint")
        orientation.addWidget(self.orientation, 1)
        left.addLayout(orientation)
        self.caption = label(self.board.label, "muted")
        self.caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        left.addWidget(self.caption)
        area.addLayout(left, 1)
        controls = QWidget()
        controls.setFixedWidth(286)
        area.addWidget(controls)
        side = box(controls, gap=6)
        side.addWidget(label("Capture plan", "heading"))
        self.append = QCheckBox("Add to current images")
        self.append.setChecked(bool(self.previous_views))
        self.append.setEnabled(bool(self.previous_views))
        side.addWidget(self.append)
        self.target = QComboBox()
        self.target.setAccessibleName("Suggested view")
        side.addWidget(self.target)
        self.pose = note("", 280)
        side.addWidget(self.pose)
        self.outline = QCheckBox("Show gold guide")
        self.outline.setChecked(True)
        side.addWidget(self.outline)
        self.badge = label("No frame", "badge")
        side.addWidget(self.badge, 0, Qt.AlignLeft)
        self.message = note("Use a rigid target, even lighting and fixed camera settings.", 280)
        self.message.setMinimumHeight(51)
        side.addWidget(self.message)
        self.stats = label("", "hint")
        self.stats.setWordWrap(True)
        side.addWidget(self.stats)
        self.coverage = CoverageGrid(compact=True)
        self.coverage.setMaximumHeight(140)
        self.coverage.setToolTip(
            "Teal cells have saved measurements. Gold dots are the current frame."
        )
        self.progress = label("", "value")
        self.gain = label("", "hint")
        self.gain.setToolTip(self.coverage.toolTip())
        side.addWidget(self.progress)
        side.addWidget(self.coverage, 1)
        side.addWidget(self.gain)
        self.auto = QCheckBox("Auto-save when aligned and steady")
        side.addWidget(self.auto)
        self.pause = QCheckBox("Pause at coverage goal")
        self.pause.setToolTip(
            f"Pause auto-save after 12 views cover at least {MIN_COVERED_CELLS} of 96 cells and all four "
            "corner boxes. Calibrate and validate to check accuracy."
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
        dest = box(row=True, gap=10)
        dest.addWidget(button("Save folder…", self.choose))
        self.folder = label(str(self.destination), "muted")
        self.folder.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.folder.setToolTip(str(self.destination))
        dest.addWidget(self.folder, 1)
        self.tally = label("0 saved", "badge")
        dest.addWidget(self.tally)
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
        self.target.currentIndexChanged.connect(self.change_goal)
        self.mirror.toggled.connect(self.orient_preview)
        self.outline.toggled.connect(self.refresh_goal)
        self.append.toggled.connect(self.reset_plan)
        self.auto.toggled.connect(self.reset_motion)
        self.reset_plan()
        self.orient_preview()

    @property
    def views(self):
        return (self.previous_views if self.append.isChecked() else []) + self.new_views

    def reset_motion(self):
        self.stable = 0

    def update_coverage(self):
        views = self.views
        grid = self.coverage
        grid.display(list(enumerate(views)), self.settings.region, self.image_size)
        cells = grid.occupied
        corners = np.count_nonzero(grid.boxes)
        self.progress.setText(f"{len(views)} views   ·   {cells}/96 cells   ·   {corners}/4 boxes")
        self.goal_met = len(views) >= 12 and grid.meets_coverage
        self.progress.setToolTip(self.pause.toolTip())
        self.preview_gain()

    def preview_gain(self):
        view = self.reading.view if self.reading else None
        grid = self.coverage
        grid.focus(view)
        text = "Teal · saved cells     Gold · current points"
        if grid.highlight is not None:
            cells = np.unique(cell_indices(view.pixels, view.size, self.settings.region))
            new = int(np.count_nonzero(grid.grid.ravel()[cells[cells >= 0]] == 0))
            text = f"Gold · current frame adds {new} new {'cell' if new == 1 else 'cells'}"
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
        if self.source and self.reading:
            self.feedback(self.reading, self.previous)

    def reset_plan(self):
        self.update_coverage()
        self.plan_fit = self.original_fit if self.append.isChecked() else None
        self.shots = (
            []
            if self.plan_fit is None
            else self.plan_fit.diagnostics.get("guide", {}).get("suggestions", [])
        )
        self.populate(self.preferred)
        self.snap.setEnabled(False)
        if not self.shots and len(self.views) >= 3 and self.planner is None:
            self.plan()

    def populate(self, index=0):
        with QSignalBlocker(self.target):
            self.target.clear()
            for _ in self.shots:
                self.target.addItem("")
            if not self.shots:
                self.target.addItem(f"Starting pose    {len(self.views) % 6 + 1} / 6")
            self.target.setCurrentIndex(min(max(index, 0), self.target.count() - 1))
        self.refresh_goal()

    def change_goal(self):
        self.refresh_goal()
        if self.source and self.source.paths and self.reading:
            self.feedback(self.reading, None)

    def label_guide(self):
        """Name the on-screen corner while keeping the chosen camera pose and index."""
        mirrored = self.preview.mirrored
        if self.source and self.source.paths:
            text = "Replay shows photos as saved."
        elif mirrored:
            text = "Saved photos keep the camera’s original orientation."
        else:
            text = "The preview matches saved photos."
        for i, shot in enumerate(self.shots):
            corner = preview_corner(shot["zone"], mirrored)
            self.target.setItemText(i, f"{i + 1}    {corner}")
            self.target.setItemData(i, f"Saved photo · {shot['target']}", Qt.ToolTipRole)
            if mirrored and i == self.target.currentIndex():
                text = f"{corner} in the preview is {shot['target'].lower()} in saved photos."
        self.orientation.setText(text)
        if self.shots:
            spec = self.shots[self.target.currentIndex()]
            roll = round(spec["roll_deg"]) * (-1 if mirrored else 1)
            self.pose.setText(
                f"Tilt {spec['tilt_deg']:.0f}°   ·   Roll {roll}°   ·   Depth {spec['center_z_mm']:.0f} mm"
            )
            if not spec["added"][spec["zone"]]:
                self.pose.setText(
                    "Edge view · no crossing predicted in the box. Save manually if useful."
                )
        else:
            self.pose.setText("Approximate pose until enough tilted views are available.")

    def refresh_goal(self):
        self.stable = 0
        self.mesh = self.goal = None
        self.corner = None
        self.edge_view = False
        self.preview.overlay = None
        self.preview.corner = None
        self.label_guide()
        spec = self.shots[self.target.currentIndex()] if self.shots else None
        if self.image_size and (self.plan_fit is None or self.image_size == self.plan_fit.size):
            hint = spec or starter(self.board, self.image_size, len(self.views))
            self.mesh, self.goal = guide_target(
                self.board, self.image_size, hint, self.plan_fit if spec else None
            )
            if spec:
                self.corner = self.plan_fit.settings.region, spec["zone"]
                self.edge_view = not spec["added"][spec["zone"]]
            if self.outline.isChecked():
                self.preview.overlay = self.mesh
                self.preview.corner = self.corner
        self.preview.update()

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
        self.stable = 0
        self.source = Source(
            self,
            self.board,
            self.settings,
            self.device.value(),
            self.resolution.currentData(),
            paths,
        )
        self.orient_preview()
        self.source.frame_ready.connect(self.receive)
        self.source.notice.connect(self.status.setText)
        self.source.finished.connect(self.stopped)
        for w in (self.device, self.resolution, self.replay):
            w.setEnabled(False)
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
        self.snap.setText("Save frame")
        manual, reason = check_frame(
            data,
            self.board,
            self.views,
            previous,
            self.goal,
            corner=None if self.edge_view else self.corner,
            camera=self.plan_fit,
            mirrored=self.preview.mirrored,
        )
        if manual and self.corner is not None:
            region, zone = self.corner
            n = int(corner_masks(data.view.original, data.view.size, region)[zone].sum())
            if (
                self.edge_view
                and not n
                and (not reason or (self.source.paths and reason == "Hold the target still."))
            ):
                self.snap.setText("Save edge view")
                reason = "This view can improve the fit. Saving it leaves the corner box open."
            badge = f"{n} {'point' if n == 1 else 'points'} in box" if n else "Box empty"
            self.show_badge(badge if reason else f"Ready · {badge}", warning=not n)
        else:
            badge = "Ready" if not reason else "Detected" if manual else "Check frame"
            self.show_badge(badge, warning=not manual)
        if self.source.paths and reason == "Hold the target still.":
            reason = "Replay frame. Save it or advance to the next image."
        self.message.setText(reason or "Aligned and steady. Ready to capture.")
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
            f"{len(v.ids)} points   ·   Contrast {data.contrast:.0f} / 255\n"
            f"Edge strength {data.sharpness:.1f}   ·   Pitch {data.pitch_px:.1f} px"
            if v.usable
            else ""
        )
        self.snap.setEnabled(manual and not self.planner)
        self.stable = 0 if reason or self.planner else self.stable + 1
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
                elif self.stable >= 3:
                    self.save_frame()
            self.source.next_frame.set()

    def advance(self):
        if self.source:
            self.next.setEnabled(False)
            self.snap.setEnabled(False)
            self.source.next_frame.set()

    def save_frame(self):
        if not self.snap.isEnabled() or self.reading is None or self.planner or not self.source:
            return
        try:
            view = store_frame(self.reading, self.destination)
        except (cv.error, OSError, ValueError) as error:
            self.auto.setChecked(False)
            self.status.setText(str(error))
            self.status.setToolTip(str(error))
            return
        self.snap.setEnabled(False)
        self.append.setEnabled(False)
        self.finish.setEnabled(True)
        self.saved.append(view.path)
        self.new_views.append(view)
        self.update_coverage()
        self.tally.setText(f"{len(self.saved)} saved")
        self.status.setText(f"Saved {view.path.name}")
        self.show_badge("Saved")
        self.message.setText(
            "Advance to the next image." if self.source.paths else "Move to a new pose."
        )
        self.message.setToolTip(str(view.path))
        self.stable = 0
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
            self.status.setText("Need additional tilts. Showing a starting pose.")
            self.status.setToolTip(job.error)
        else:
            self.plan_fit, self.shots = job.result
            self.status.setText("Guide updated. The complete calibration runs after import.")
        self.populate()
        self.append.setEnabled(bool(self.previous_views) and not self.source and not self.saved)
        if self.source and self.reading is not None:
            self.snap.setEnabled(check_frame(self.reading, self.board, self.views)[0])

    def stopped(self):
        worker = self.source
        self.source = None
        self.reading = self.previous = None
        worker.deleteLater()
        if self.closing is not None:
            self.complete()
            return
        self.status.setText(
            worker.error or "Source stopped. Saved frames remain in the destination folder."
        )
        self.status.setToolTip(self.status.text())
        self.start.setText("Start camera")
        for widget in (self.start, self.replay, self.device, self.resolution, self.auto):
            widget.setEnabled(True)
        self.append.setEnabled(bool(self.previous_views) and not self.saved and not self.planner)
        self.next.hide()
        self.snap.setEnabled(False)
        self.show_badge(
            "Source unavailable" if worker.error else "Stopped", warning=bool(worker.error)
        )
        self.message.setText(worker.error or "Choose a source to continue.")
        self.preview.display(None)
        self.preview_gain()
        self.stats.clear()
        self.snap.setText("Save frame")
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
