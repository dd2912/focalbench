"""Image list, welcome screen and linked panes."""

from collections import Counter

from PySide6.QtCore import QPointF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from ..calibration import MIN_VIEWS, distinct_detections
from ..quality import CORNERS, checklist_sections
from .charts import Diagnostics, Summary
from .coverage import PhotoCoverage
from .dialogs import MODELS
from .image import ImagePanel
from .scene import ScenePanel
from .style import INK, box, button, frame, label


class Artwork(QWidget):
    """Draw a schematic target and its detected lattice on the start screen."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(360, 195)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#c2d3da"))
        for x in range(10, 360, 17):
            for y in range(16, 191, 17):
                p.drawEllipse(QPointF(x, y), 1.1, 1.1)

        def uv(i, j):
            return QPointF(78 + 24 * i + 4 * j, 48 - 4 * i + 21 * j)

        def quad(col, row, width, height):
            return QPolygonF(
                [
                    uv(col, row),
                    uv(col + width, row),
                    uv(col + width, row + height),
                    uv(col, row + height),
                ]
            )

        p.setBrush(QColor("#dbe5ec"))
        p.drawPolygon(quad(-0.30, -0.1, 8.86, 6.9))
        p.setBrush(QColor("white"))
        p.setPen(QPen(QColor("#cad9e4"), 1))
        p.drawPolygon(quad(-0.45, -0.45, 8.9, 6.9))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(INK))
        for j in range(6):
            for i in range(j % 2, 8, 2):
                p.drawPolygon(quad(i, j, 1, 1))
        p.setPen(QPen(QColor("#0bb698"), 1.4))
        for i in range(1, 8):
            p.drawLine(uv(i, 1), uv(i, 5))
        for j in range(1, 6):
            p.drawLine(uv(1, j), uv(7, j))
        p.setBrush(QColor("#53e5bf"))
        p.setPen(QPen(QColor("#136963"), 1))
        for i in range(1, 8):
            for j in range(1, 6):
                p.drawEllipse(uv(i, j), 3, 3)
        p.end()


class Welcome(QWidget):
    def __init__(self, window):
        super().__init__()
        root = box(self, margin=24, gap=13)
        root.addStretch(2)
        root.addWidget(Artwork(), 0, Qt.AlignCenter)
        root.addWidget(label("Calibrate a camera", "hero"), 0, Qt.AlignCenter)
        root.addWidget(
            label("Drop a folder of target images here or try the built-in sample.", "muted"),
            0,
            Qt.AlignCenter,
        )
        actions = box(row=True, gap=10, margin=(0, 12, 0, 4))
        actions.addStretch()
        actions.addWidget(
            button("Import images", window.import_files, role="primary", symbol="folder")
        )
        actions.addWidget(button("Live capture", window.capture, symbol="camera"))
        actions.addWidget(button("Run sample", window.sample, symbol="demo"))
        actions.addStretch()
        root.addLayout(actions)
        root.addWidget(button("Open project…", window.open_project, role="link"), 0, Qt.AlignCenter)
        root.addStretch(2)
        self.target = button("", window.edit_board, symbol="board", role="link")
        root.addWidget(self.target, 0, Qt.AlignCenter)
        root.addWidget(
            label(
                "Set the target to match your print before importing. Images stay on this computer.",
                "hint",
            ),
            0,
            Qt.AlignCenter,
        )


class FitReview(QFrame):
    """Always show what's left to check, even after a successful fit."""

    def __init__(self, window):
        super().__init__()
        self.setObjectName("footer")
        self.window = window
        layout = box(self, margin=(10, 8, 10, 8), gap=3)
        line = box(row=True)
        line.addWidget(label("QUALITY", "caps"))
        line.addStretch()
        self.checks = button("", lambda: window.open_quality(4, checklist=True), role="link")
        line.addWidget(self.checks)
        layout.addLayout(line)
        self.guide = button("", lambda: window.open_quality(0), role="checkRow")
        self.shift = button("", lambda: window.open_quality(1, choice=0), role="checkRow")
        self.validation = button("", self.check_photos, role="checkRow")
        for action in (self.guide, self.shift, self.validation):
            layout.addWidget(action)
        self.hide()

    def check_photos(self):
        if self.window.fit and "validation" in self.window.fit.diagnostics:
            self.window.open_quality(2)
            self.window.review.show_error_map()
        else:
            self.window.validate_photos()

    def display(self, fit):
        self.setVisible(fit is not None)
        if fit is None:
            return
        review = self.window.review
        self.checks.setText(review.status.text())
        self.checks.setToolTip(review.status.toolTip())
        train = review.canvas.train
        stability = fit.diagnostics.get("stability")
        result = fit.diagnostics.get("validation")
        issues = checklist_sections(fit.settings, train, result, stability)
        corners = sum(n > 0 for n in train["corner_counts"])
        self.guide.setText(f"Capture guide    {corners} / 4 corners")
        self.guide.setToolTip("Review suggested poses for the working area.")
        if stability:
            self.shift.setText(f"Peak shift    {stability['peak_px']:.3f} px")
            self.shift.setToolTip(
                f"Limit {fit.settings.tolerance_px:g} px. Inspect the stability map."
            )
        else:
            self.shift.setText("Check stability")
            self.shift.setToolTip("Resample your photos to see how much the estimated rays move.")
        if result:
            self.validation.setText(f"New photos    {result['rms_px']:.3f} px RMS")
            self.validation.setToolTip("Inspect prediction errors on the validation photos.")
        else:
            self.validation.setText(review.validate.text())
            self.validation.setToolTip("Check the frozen camera on photos kept out of calibration.")
        for row, alerts in (
            (self.guide, issues["training_coverage"]),
            (self.shift, issues["stability"] if stability else []),
            (
                self.validation,
                issues["validation_coverage"] + issues["validation_error"] if result else [],
            ),
        ):
            if alerts:
                row.setToolTip("\n".join([*alerts, row.toolTip()]))
            row.setProperty("attention", bool(alerts))
            row.style().unpolish(row)
            row.style().polish(row)


class ImageList(QFrame):
    changed = Signal()
    selected = Signal(int)

    def __init__(self, window):
        super().__init__()
        self.setObjectName("side")
        self.setMinimumWidth(245)
        self.setMaximumWidth(490)
        root = box(self)
        header = box(row=True, gap=5, margin=(13, 10, 8, 8))
        header.addWidget(label("Images", "heading"))
        self.count = label("0", "badge")
        header.addWidget(self.count)
        header.addStretch()
        self.add = button("", window.add_files, symbol="plus", role="tool", tip="Add images")
        self.remove = button(
            "",
            window.remove_image,
            symbol="remove",
            role="tool",
            tip="Remove selected image from this project",
        )
        header.addWidget(self.add)
        header.addWidget(self.remove)
        root.addLayout(header)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["File", "Pts", "RMS · px"])
        self.table.horizontalHeaderItem(1).setToolTip("Number of detected target corners")
        self.table.horizontalHeaderItem(2).setToolTip(
            "Root mean square distance between predicted and detected corners on this photo, in pixels."
        )
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(31)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setColumnWidth(1, 43)
        self.table.setColumnWidth(2, 75)
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setTextElideMode(Qt.ElideMiddle)
        self.table.currentCellChanged.connect(self._select)
        self.table.itemChanged.connect(self._checked)
        root.addWidget(self.table, 1)
        self.recovery = button("", window.review_detections, role="link")
        self.recovery.hide()
        root.addWidget(self.recovery)
        row = box(row=True, gap=2, margin=(9, 5, 8, 6))
        self.using = label("", "muted")
        row.addWidget(self.using)
        row.addStretch()
        row.addWidget(button("All", lambda: self.check_all(True), role="link"))
        row.addWidget(button("None", lambda: self.check_all(False), role="link"))
        root.addLayout(row)
        self.quality = FitReview(window)
        root.addWidget(self.quality)
        panel = frame("footer")
        settings = box(panel, margin=14, gap=5)
        for title, callback, key in [
            ("TARGET", window.edit_board, "board"),
            ("CAMERA MODEL", window.edit_model, "model"),
        ]:
            row = box(row=True)
            row.addWidget(label(title, "caps"))
            row.addStretch()
            row.addWidget(button("Edit", callback, role="link"))
            settings.addLayout(row)
            value = label("", "muted")
            value.setWordWrap(True)
            settings.addWidget(value)
            setattr(self, key, value)
        root.addWidget(panel)

    def _select(self, row):
        if row >= 0:
            self.selected.emit(row)

    def _checked(self, item):
        if item.column() == 0:
            self.changed.emit()

    def check_all(self, checked):
        with QSignalBlocker(self.table):
            for i in range(self.table.rowCount()):
                item = self.table.item(i, 0)
                if item.flags() & Qt.ItemIsUserCheckable:
                    item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self.changed.emit()

    def checked(self):
        return [
            i
            for i in range(self.table.rowCount())
            if self.table.item(i, 0).checkState() == Qt.Checked
        ]

    def populate(self, views, excluded, current):
        self.count.setText(str(len(views)))
        retries = sum(bool(v.quality.get("retry_markers")) for v in views)
        recovered = sum(bool(v.quality.get("recovered")) for v in views)
        self.recovery.setVisible(bool(retries or recovered))
        if retries:
            self.recovery.setText(f"Retry small markers ({retries})")
            self.recovery.setToolTip(
                "Enable marker recovery and repeat detection. The current fit will be cleared."
            )
        elif recovered:
            self.recovery.setText(f"Review recovered photos ({recovered})")
            self.recovery.setToolTip(
                "Zoom to the next recovered grid. Check that each dot sits on a real crossing. Double-click to reset."
            )
        with QSignalBlocker(self.table):
            self.table.clearContents()
            self.table.setRowCount(len(views))
            for i, view in enumerate(views):
                name = QTableWidgetItem(view.path.name)
                detail = view.problem
                if reason := view.quality.get("recovered"):
                    detail = f"Recovered after a second detection attempt ({reason.lower()}). Inspect the corner overlay."
                name.setToolTip(f"{view.path}\n{detail}".rstrip())
                if view.usable:
                    name.setCheckState(Qt.Unchecked if i in excluded else Qt.Checked)
                else:
                    name.setFlags(name.flags() & ~Qt.ItemIsUserCheckable)
                    name.setForeground(QColor("#a85c18"))
                self.table.setItem(i, 0, name)
                points = QTableWidgetItem(str(len(view.ids)))
                points.setToolTip(detail)
                if view.quality.get("recovered"):
                    points.setForeground(QColor("#924908"))
                    points.setBackground(QColor("#fff2db"))
                self.table.setItem(i, 1, points)
            self.table.selectRow(current)

    def set_fit(self, views, fit, mapping):
        with QSignalBlocker(self.table):
            values = fit.per_view if fit else []
            threshold = max(1, 2 * fit.rms) if fit else 0
            alerts = {
                row["view_index"]
                for row in (
                    fit.diagnostics.get("errors", {}).get("possible_flex", []) if fit else []
                )
            }
            for i, view in enumerate(views):
                value = (
                    f"{values[mapping[i]]:.3f}"
                    if i in mapping
                    else ("—" if view.usable else "Skip")
                )
                item = QTableWidgetItem(value)
                item.setToolTip(view.problem)
                if i in mapping:
                    message = f"Fit RMS for this photo is {value} px. All fitted corners together give {fit.rms:.3f} px."
                    if mapping[i] in alerts:
                        item.setText("!  " + value)
                        item.setForeground(QColor("#924908"))
                        item.setBackground(QColor("#fff2db"))
                        message += " Possible print flex or motion. Open Explain errors for the corner check."
                    elif values[mapping[i]] > threshold:
                        message += (
                            " Unusually high. Check for blur, motion or incorrect corner IDs."
                        )
                    item.setToolTip(message)
                if (
                    fit
                    and view.usable
                    and i not in mapping
                    and self.table.item(i, 0).checkState() == Qt.Checked
                ):
                    item.setText("Filtered")
                    item.setForeground(QColor("#98540f"))
                    item.setToolTip(
                        "Excluded by automatic error screening. Disable screening in Lens to keep it."
                    )
                if i in mapping and values[mapping[i]] > threshold:
                    item.setForeground(QColor("#aa5914"))
                self.table.setItem(i, 2, item)


class PhotoCheck(QFrame):
    """Show what the checked detections can support before running the solver."""

    def __init__(self, window):
        super().__init__()
        self.setObjectName("panel")
        self.window = window
        layout = box(self, margin=(20, 14, 20, 14), gap=10)
        top = box(row=True, gap=12)
        top.addWidget(label("Photo check", "heading"))
        self.state = label("", "badge")
        top.addWidget(self.state)
        top.addStretch()
        self.action = button("", self.act, role="primary")
        top.addWidget(self.action)
        layout.addLayout(top)
        stats = frame("soft")
        row = box(stats, row=True, margin=12, gap=14)
        self.values = []
        for name in ("SELECTED", "DISTINCT GRIDS", "GRID POINTS", "CORNER BOXES"):
            col = box(gap=3)
            col.addWidget(label(name, "caps"))
            value = label("", "metric")
            value.setAccessibleName(name)
            self.values.append(value)
            col.addWidget(value)
            row.addLayout(col, 1)
        self.values[1].setToolTip(
            "Exact copies of the same detected grid count once. Similar poses can still repeat."
        )
        layout.addWidget(stats)
        self.message = label("", "muted")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        layout.addStretch()
        self.hint = label("", "hint")
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)

    def act(self):
        if self.keep_size:
            table = self.window.sidebar.table
            with QSignalBlocker(table):
                for i in self.window.sidebar.checked():
                    if self.window.views[i].size != self.keep_size:
                        table.item(i, 0).setCheckState(Qt.Unchecked)
            self.window.invalidate()
        else:
            self.callback()

    def display(self, indexed, grid):
        w = self.window
        views = [v for _, v in indexed]
        sizes = Counter(v.size for v in views)
        unique = distinct_detections(views)
        missing = [name.lower() for name, n in zip(CORNERS, grid.boxes) if not n]
        n = len(views)
        for widget, value in zip(
            self.values,
            (
                n,
                unique,
                f"{sum(len(v.ids) for v in views):,}",
                f"{4 - len(missing)} / 4" if grid.size_px else "—",
            ),
        ):
            widget.setText(str(value))
        self.keep_size = None
        ready = unique >= MIN_VIEWS and len(sizes) == 1
        gaps = not grid.meets_coverage
        state = "Coverage gaps" if gaps else "Ready to fit"
        if not ready:
            state = "Check selection"
        action, self.callback = "Calibrate", w.run_calibration
        hint = "Keep fresh poses aside for validation. Lock focus, zoom and resolution."
        if len(sizes) > 1:
            self.keep_size = sizes.most_common(1)[0][0]
            action = f"Keep {self.keep_size[0]} × {self.keep_size[1]} only"
            message = "Mixed resolutions. Select one image size before fitting. This only unchecks photos."
            hint = "    ·    ".join(f"{a} × {b} px ({count})" for (a, b), count in sizes.items())
        elif not ready:
            action, self.callback = "Add photos", w.add_files
            message = f"Calibration needs at least {MIN_VIEWS} distinct views. Change the tilt and position of the board."
            if n >= MIN_VIEWS:
                message = "Repeated detections leave fewer than three distinct views. Add different board poses."
            if any(v.quality.get("retry_markers") for v in w.views):
                action, self.callback = "Retry small markers", w.review_detections
            elif sum(v.usable for v in w.views) >= MIN_VIEWS and n < MIN_VIEWS:
                action, self.callback = "Select usable photos", lambda: w.sidebar.check_all(True)
            elif not n:
                action, self.callback = "Check target", w.edit_board
                message = "No selected detections. Check the board dimensions, pattern and marker dictionary."
        elif any(v.quality.get("recovered") for v in views):
            message = "Review recovered photos before calibrating. Check that the dots sit on real crossings."
        elif w.settings.selects_model and n < (5 if w.settings.mode == "precision" else 6):
            minimum = 5 if w.settings.mode == "precision" else 6
            message = f"A basic fit is possible. Use at least {minimum} photos in four distinct pose groups for lens comparison."
        elif unique < n:
            message = "Some detections repeat exactly. Replace repeats with new angles to improve the fit."
        elif missing:
            zones = (
                "all four corner boxes"
                if len(missing) == 4
                else "the dashed boxes (" + ", ".join(missing) + ")"
            )
            message = f"Add tilted views with grid crossings in {zones}."
            hint = "You can fit now and use the capture guide to reach these corners. Reserve fresh poses for validation."
        elif gaps:
            message = "The corners have points. Move the board into empty cells to cover at least half the map."
        else:
            message = "All four corner boxes have points. Include different distances and tilts about both axes."
        self.state.setText(state)
        self.state.setObjectName("badge" if ready and not gaps else "warning")
        self.state.style().unpolish(self.state)
        self.state.style().polish(self.state)
        self.action.setText(action)
        self.action.setVisible(not w.is_demo or ready or self.keep_size is not None)
        self.message.setText(message)
        self.hint.setText(hint)
        return ready


class Workspace(QWidget):
    def __init__(self, window):
        super().__init__()
        root = box(self)
        main = QSplitter(Qt.Horizontal)
        main.setChildrenCollapsible(False)
        main.setHandleWidth(3)
        self.sidebar = ImageList(window)
        main.addWidget(self.sidebar)
        center = QSplitter(Qt.Vertical)
        center.setChildrenCollapsible(False)
        center.setHandleWidth(4)
        top = QSplitter(Qt.Horizontal)
        top.setChildrenCollapsible(False)
        top.setHandleWidth(4)
        self.image = ImagePanel()
        self.scene = ScenePanel()
        self.coverage = PhotoCoverage()
        self.coverage.map.selected.connect(self.sidebar.table.selectRow)
        self.preview = QStackedWidget()
        self.preview.addWidget(self.coverage)
        self.preview.addWidget(self.scene)
        top.addWidget(self.image)
        top.addWidget(self.preview)
        top.setSizes([605, 440])
        center.addWidget(top)
        analysis = frame()
        bottom = box(analysis)
        self.summary = Summary()
        self.diagnostics = Diagnostics()
        self.check = PhotoCheck(window)
        bottom.addWidget(self.check, 1)
        bottom.addWidget(self.summary)
        bottom.addWidget(self.diagnostics, 1)
        center.addWidget(analysis)
        center.setSizes([468, 332])
        main.addWidget(center)
        main.setStretchFactor(1, 1)
        main.setSizes([273, 1050])
        root.addWidget(main)
        self.sidebar.selected.connect(window.inspect)
        self.sidebar.changed.connect(window.invalidate)
        self.diagnostics.chart.selected.connect(window.select_fit)
        self.diagnostics.largest.clicked.connect(window.inspect_largest)
        self.diagnostics.uncertainty.clicked.connect(lambda: window.open_quality(1, choice=1))
        self.summary.explain.clicked.connect(window.explain_errors)
        self.scene.scene.selected.connect(window.select_fit)

    def show_fit(self, fit):
        self.preview.setCurrentWidget(self.scene if fit else self.coverage)
        self.check.setVisible(fit is None)
        self.summary.display(fit)
        self.sidebar.quality.display(fit)

    def settings(self, board, config):
        self.sidebar.board.setText(board.label)
        self.sidebar.model.setText(
            f"{config.mode.title()} selection" if config.selects_model else MODELS[config.model]
        )
