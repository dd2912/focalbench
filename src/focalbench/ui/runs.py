"""Inspect changes between a pinned calibration and the active run."""

import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QHeaderView,
    QSizePolicy,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from ..comparison import projection_difference
from ..files import write_json_report
from .image import ValidationPhoto
from .style import TEAL, box, button, frame, label


def _description(fit):
    cfg = fit.settings
    parts = [cfg.mode.title(), cfg.model.title(), cfg.deformation.replace("_", " ")]
    if cfg.fixed:
        parts.append("fixed " + ", ".join(cfg.fixed))
    if cfg.refine:
        parts.append("refined")
    if cfg.weighted:
        parts.append("weighted")
    return " · ".join(parts)


def _change(delta):
    return "0.0000" if abs(delta) < 0.00005 else f"{delta:+.4f}"


class DeltaBar(QStyledItemDelegate):
    """A signed bar with the same scale on every photo row."""

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        fraction = index.data(Qt.UserRole)
        rect = option.rect.adjusted(4, 0, -4, 0)
        x, y = rect.center().x(), rect.center().y()
        painter.fillRect(x, rect.top(), 1, rect.height(), QColor("#b9cdd6"))
        length = round(fraction * rect.width() / 2)
        if length:
            color = QColor(TEAL if length < 0 else "#d77729")
            painter.fillRect(x + min(0, length), y - 4, abs(length), 8, color)


class RunComparison(QFrame):
    def __init__(self, window, canvas):
        super().__init__()
        self.setObjectName("panel")
        self.window = window
        self.fit = self.baseline = None
        self.map = canvas
        root = box(self, margin=12, gap=10)
        header = box(row=True, gap=10)
        self.cards = []
        for name in ("A   /   BASELINE", "B   /   CURRENT"):
            card = frame("soft")
            info = box(card, gap=3, margin=(12, 8, 12, 8))
            top = box(row=True)
            top.addWidget(label(name, "caps"))
            top.addStretch()
            summary = label("", "value")
            top.addWidget(summary)
            info.addLayout(top)
            detail = label("", "muted")
            detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            info.addWidget(detail)
            self.cards.append((summary, detail))
            header.addWidget(card, 1)
        self.clear = button("Clear baseline", self.clear_baseline)
        header.addWidget(self.clear)
        root.addLayout(header)

        self.start = QWidget()
        intro = box(self.start, gap=14)
        intro.addStretch()
        self.title = label("", "hero")
        intro.addWidget(self.title, 0, Qt.AlignCenter)
        self.help = label("", "muted")
        self.help.setAlignment(Qt.AlignCenter)
        self.help.setWordWrap(True)
        self.help.setFixedWidth(550)
        self.help.setMinimumHeight(60)
        intro.addWidget(self.help, 0, Qt.AlignCenter)
        actions = box(row=True, gap=12)
        self.pin = button("Pin current as baseline", self.pin_current, role="primary")
        self.edit = button("Edit lens settings", window.edit_model)
        self.choose = button("Choose another lens", lambda: window.open_quality(3), role="primary")
        self.images = button("Inspect images", window.inspect_page)
        actions.addStretch()
        for action in (self.pin, self.images, self.edit, self.choose):
            actions.addWidget(action)
        actions.addStretch()
        intro.addLayout(actions)
        intro.addStretch()
        root.addWidget(self.start, 1)

        self.body = QWidget()
        panels = box(self.body, row=True, gap=16)
        root.addWidget(self.body, 1)
        spatial = box(gap=8)
        line = box(row=True, gap=6)
        line.addWidget(label("Ray shift", "heading"))
        line.addStretch()
        self.peak = button("Guide to peak", self.guide, role="link")
        line.addWidget(self.peak)
        spatial.addLayout(line)
        spatial.addWidget(self.map, 1)
        self.stats = label("", "value")
        self.stats.setWordWrap(True)
        spatial.addWidget(self.stats)
        self.tip = label("", "hint")
        self.tip.setWordWrap(True)
        spatial.addWidget(self.tip)
        panels.addLayout(spatial, 6)

        checks = box(gap=7)
        panels.addLayout(checks, 5)
        line = box(row=True, gap=8)
        line.addWidget(label("Matched photos", "heading"))
        line.addStretch()
        self.test = button("Test both…", window.test_runs, role="primary")
        line.addWidget(self.test)
        checks.addLayout(line)
        self.method = QComboBox()
        self.method.setAccessibleName("Prediction method")
        self.method.addItems(["All corners", "Separate corners"])
        self.method.currentIndexChanged.connect(self.update_scores)
        self.count = label("", "hint")
        self.count.setWordWrap(True)
        line = box(row=True, gap=10)
        line.addWidget(self.method)
        line.addWidget(self.count, 1)
        checks.addLayout(line)
        self.metrics = frame("soft")
        grid = box(self.metrics, gap=4, margin=8)
        self.values = []
        for title in ("Metric · px", "RMS", "P95"):
            line = box(row=True, gap=4)
            line.addWidget(label(title, "muted"), 1)
            row = []
            for name in ("A", "B", "B − A"):
                value = label(name, "caps" if not self.values else "value")
                value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                line.addWidget(value, 1)
                row.append(value)
            self.values.append(row)
            grid.addLayout(line)
        self.metrics.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        checks.addWidget(self.metrics)
        self.hint = label("", "muted")
        self.hint.setWordWrap(True)
        checks.addWidget(self.hint)
        self.photos = QTableWidget(0, 5)
        self.photos.setMinimumHeight(92)
        self.photos.setHorizontalHeaderLabels(["Photo", "A · RMS", "B · RMS", "Δ px", "Change"])
        self.photos.setItemDelegateForColumn(4, DeltaBar(self.photos))
        self.photos.setTextElideMode(Qt.ElideMiddle)
        self.photos.verticalHeader().hide()
        self.photos.setShowGrid(False)
        self.photos.setAlternatingRowColors(True)
        self.photos.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.photos.setSelectionMode(QAbstractItemView.SingleSelection)
        self.photos.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.photos.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for j in range(1, 5):
            self.photos.setColumnWidth(j, 72)
        self.photos.cellDoubleClicked.connect(lambda *_: self.inspect("current"))
        checks.addWidget(self.photos, 1)
        actions = box(row=True, gap=8)
        self.before = button("Inspect A", lambda: self.inspect("baseline"))
        self.after = button("Inspect B", lambda: self.inspect("current"))
        for action in (self.before, self.after):
            action.setToolTip("Open the corner with the biggest change in error on this photo.")
            actions.addWidget(action)
        actions.addStretch()
        self.save = button("Save JSON", self.save_report, symbol="export")
        actions.addWidget(self.save)
        checks.addLayout(actions)
        self.space = QWidget()
        checks.addWidget(self.space, 1)
        self.display(None)

    def clear_baseline(self):
        self.baseline = None
        self.display(self.fit)

    def pin_current(self):
        self.baseline = self.fit
        self.display(self.fit)

    def display(self, fit):
        self.fit = fit
        self.result = self.temp = self.shift = None
        self.paths = ()
        self.map.fit = self.map.field = self.map.heat = self.map.train = None
        self.photos.setRowCount(0)
        self.map.update()
        if not fit:
            return
        pinned = self.baseline is not None
        ready = pinned and fit is not self.baseline and fit.size == self.baseline.size
        self.clear.setVisible(pinned)
        self.start.setVisible(not ready)
        self.body.setVisible(ready)
        for (summary, detail), camera in zip(self.cards, (self.baseline, fit)):
            summary.setText(
                f"{len(camera.views)} views · {camera.rms:.4f} px fit" if camera else "—"
            )
            description = _description(camera) if camera else "Pin a fit to start"
            detail.setText(description)
            detail.setToolTip(description)
        self.pin.setVisible(not pinned)
        self.edit.setVisible(pinned)
        self.choose.setVisible(pinned)
        self.images.setVisible(pinned)
        self.title.setText("Try a change" if pinned else "Did the calibration improve?")
        self.help.setText(
            "Your baseline stays in memory for this project. Change a lens, add photos or adjust the selection. Calibrate again, then return here to compare."
            if pinned
            else "Keep a baseline while you refine the camera. Compare where rays move and measure both fits on the same new photos."
        )
        if pinned and fit.size != self.baseline.size:
            self.title.setText("Different resolutions")
            self.help.setText(
                "Return to the baseline resolution or clear the baseline to start again."
            )
        self.test.setText("Test both on sample" if self.window.sample_validation else "Test both…")
        self.update_scores()

    def show_map(self):
        if self.body.isHidden() or not self.fit or self.shift is not None:
            return
        try:
            self.shift = projection_difference(self.baseline, self.fit)
        except (ValueError, cv.error, np.linalg.LinAlgError) as error:
            self.stats.setText(f"Ray comparison unavailable. {error}")
            self.peak.setEnabled(False)
            return
        self.map.train = self.window.review.canvas.train
        self.map.display(self.fit, 1, 0, False, run_shift=self.shift)
        self.peak.setEnabled(True)
        n = np.isfinite(self.shift).sum()
        self.stats.setText(
            f"P95 {np.nanpercentile(self.shift, 95):.4f} px   ·   Peak {np.nanmax(self.shift):.4f} px   ·   "
            f"{n} / {self.shift.size} rays"
        )

    def guide(self):
        self.map.request_guide(np.unravel_index(np.nanargmax(self.shift), self.shift.shape))

    def show_results(self, temp, sources, result):
        self.temp, self.paths, self.result = temp, sources, result
        self.method.model().item(1).setEnabled(result["separate"] is not None)
        self.method.setCurrentIndex(0)
        self.update_scores()

    def update_scores(self):
        separate = self.method.currentIndex() == 1
        scores = self.result and self.result["separate" if separate else "paired"]
        for action in (self.method, self.count, self.photos, self.before, self.after, self.save):
            action.setVisible(bool(scores))
        self.space.setVisible(not scores)
        self.tip.setText(
            "After tuning, use fresh photos for final validation."
            if scores
            else "Ray shift measures disagreement. Test both runs to see which predicts better."
        )
        for key, values in zip(("rms_px", "p95_px"), self.values[1:]):
            texts = ("—", "—", "—")
            if scores:
                a, b = scores["baseline"][key], scores["current"][key]
                texts = (f"{a:.4f}", f"{b:.4f}", _change(b - a))
            for widget, text in zip(values, texts):
                widget.setText(text)
        if not scores:
            self.hint.setText(
                "Use fresh views of the same print. Both lenses stay fixed while the app checks identical corners in the current working area."
            )
            return
        rows = scores["photos"]
        self.count.setText(
            f"{len(rows)} / {self.result['input_photos']} photos · {scores['current']['corners']:,} points"
        )
        self.hint.setText(
            "Negative means lower error in B. Inspect the largest corner change in either run."
            if len(rows) == self.result["input_photos"]
            else "Partial results. Only photos scored by both in the working area count. Negative changes favor B."
        )
        if any(self.result[k]["training_pose_matches"] for k in ("baseline", "current")):
            self.tip.setText(
                "Some poses resemble training views. Repeat with new positions and tilts."
            )
        skipped = [
            f"{name} · {item['image']} · {item['reason']}"
            for name, key in (("A", "baseline"), ("B", "current"))
            for item in self.result[key]["skipped"]
        ]
        self.count.setToolTip(
            "\n".join(skipped) or "Only corners in the current working area count."
        )
        self.photos.setRowCount(len(rows))
        scale = max(abs(rows[0]["delta_px"]), 0.00005)
        for i, photo in enumerate(rows):
            for j, text in enumerate(
                (
                    photo["image"],
                    f"{photo['baseline_px']:.4f}",
                    f"{photo['current_px']:.4f}",
                    _change(photo["delta_px"]),
                )
            ):
                item = QTableWidgetItem(text)
                item.setToolTip(f"{photo['image']} · {photo['corners']} matched corners")
                if j:
                    item.setTextAlignment(Qt.AlignCenter)
                if j == 3 and text.startswith(("-", "+")):
                    item.setForeground(QColor(TEAL if text.startswith("-") else "#a34e0a"))
                self.photos.setItem(i, j, item)
            bar = QTableWidgetItem()
            bar.setData(Qt.UserRole, photo["delta_px"] / scale)
            bar.setToolTip(
                f"RMS change {_change(photo['delta_px'])} px · full scale ±{scale:.4g} px"
            )
            self.photos.setItem(i, 4, bar)
        self.photos.selectRow(0)

    def inspect(self, which):
        separate = self.method.currentIndex() == 1
        paired = self.result["separate" if separate else "paired"]
        photo = paired["photos"][self.photos.currentRow()]
        source = photo["source_index"]
        data = self.result[which]
        row = next(v for v in data["views"] if v["source_index"] == source)
        dialog = ValidationPhoto(
            self, self.paths[source], data, row, point=photo["point_index"], separate=separate
        )
        dialog.setWindowTitle(f"{which.title()} · {row['image']}")
        dialog.exec()

    def save_report(self):
        name, _ = QFileDialog.getSaveFileName(
            self, "Save comparison", "comparison.json", "JSON (*.json)"
        )
        if not name:
            return
        data = dict(self.result)
        if self.shift is not None:
            data["aligned_shift_px"] = np.where(np.isfinite(self.shift), self.shift, None).tolist()
        try:
            write_json_report(name, data, [self.window.project])
        except (OSError, ValueError) as error:
            self.window.error(str(error))
