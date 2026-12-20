"""Image list, welcome screen and linked panes."""

from PySide6.QtCore import QPointF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHeaderView,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from .charts import Diagnostics, Summary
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
        top.addWidget(self.image)
        top.addWidget(self.scene)
        top.setSizes([605, 440])
        center.addWidget(top)
        analysis = frame()
        bottom = box(analysis)
        self.summary = Summary()
        self.diagnostics = Diagnostics()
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
        self.summary.explain.clicked.connect(window.explain_errors)
        self.scene.scene.selected.connect(window.select_fit)

    def settings(self, board, config):
        self.sidebar.board.setText(board.label)
        self.sidebar.model.setText(
            f"{config.mode.title()} selection" if config.selects_model else MODELS[config.model]
        )
