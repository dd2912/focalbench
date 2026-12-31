"""Shared colors, small vector icons and layout helpers for the desktop app."""

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

INK = "#192d40"
MUTED = "#536b80"
TEAL = "#007d78"
AQUA = "#37e6c1"
GOLD = "#e6842c"
BLUE = "#377ac3"
LINE = "#dae3e9"
PALE = "#f2f6f8"

PATHS = {
    "camera": "M2 7h5l2-3h6l2 3h5v13H2Z M12 10a3.5 3.5 0 1 1 0 7a3.5 3.5 0 1 1 0-7",
    "mark": "M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6 M6 12h12 M12 6v12",
    "folder": "M3 19V5h7l2 3h9v11Z M3 10h18",
    "plus": "M12 5v14M5 12h14",
    "save": "M4 3h13l4 4v14H4Z M8 3v6h8V3 M8 21v-8h9v8",
    "board": "M3 3h18v18H3Z M3 9h18M3 15h18M9 3v18M15 3v18",
    "model": "M3 7h5l2-3h4l2 3h5v13H3Z M16 13a4 4 0 1 1-8 0a4 4 0 1 1 8 0",
    "play": "M6 4l13 8-13 8Z",
    "export": "M12 15V3M7 10l5 5 5-5 M4 15v5h16v-5",
    "fit": "M4 10V4h6M14 4h6v6M20 14v6h-6M10 20H4v-6",
    "expand": "M4 10V4h6M14 4h6v6M20 14v6h-6M10 20H4v-6 M4 4l5 5M20 20l-5-5",
    "split": "M3 5h18v14H3Z M12 2v20 M6 8v8 M9 8v8",
    "collapse": "M3 9h6V3 M15 3v6h6 M21 15h-6v6 M9 21v-6H3 M3 3l6 6M21 21l-6-6",
    "cube": "M12 2l9 5v10l-9 5-9-5V7Z M3 7l9 5 9-5 M12 12v10",
    "photo": "M3 4h18v16H3Z M3 17l5-5 3 3 4-5 6 6 M10 8a1 1 0 1 1-2 0a1 1 0 1 1 2 0",
    "reset": "M3 10a9 9 0 1 1 2 8 M3 4v6h6",
    "remove": "M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7M14 10v7",
    "demo": "M12 2l9 5-9 5-9-5Z M3 12l9 5 9-5M3 17l9 5 9-5",
    "chevron": "M9 6l6 6-6 6",
    "check": "M4 12l5 5L20 6",
}


def icon(name, color=INK, size=18):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<path d="{PATHS[name]}" fill="none" stroke="{color}" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    renderer = QSvgRenderer(svg.encode())
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    renderer.render(painter)
    painter.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def box(parent=None, *, row=False, gap=0, margin=0):
    layout = (QHBoxLayout if row else QVBoxLayout)(parent)
    layout.setContentsMargins(*((margin,) * 4 if isinstance(margin, int) else margin))
    layout.setSpacing(gap)
    return layout


def frame(name="panel"):
    widget = QFrame()
    widget.setObjectName(name)
    return widget


def label(text, name=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(name)
    return widget


def button(text, action=None, *, symbol=None, role="normal", tip=""):
    widget = QPushButton(text)
    widget.setObjectName(role)
    widget.setCursor(Qt.PointingHandCursor)
    if symbol:
        color = {"top": "#eff6ff", "primary": "#ffffff", "go": "#0d3737", "link": TEAL}.get(
            role, MUTED
        )
        widget.setIcon(icon(symbol, color))
        widget.setIconSize(QSize(17, 17))
    if action:
        widget.clicked.connect(action)
    if tip:
        widget.setToolTip(tip)
    return widget


STYLE = """
QWidget { color: #192d40; font-size: 13px; }
QMainWindow, QDialog { background: #f1f5f8; }
QFrame#panel, QFrame#topline, QFrame#footer {background: white;}
QFrame#topline { border-bottom: 1px solid #dfe7ed; }
QFrame#bar {background: #11263a;}
QFrame#side {background: #ffffff; border-right: 1px solid #d6e1e8;}
QFrame#footer { border-top: 1px solid #d9e3e9; }
QFrame#soft {background: #f3f7f9; border-radius: 7px;}
QFrame#divider {background: #dfe7ed;}
QLabel {background: transparent;}
QLabel#brand {font-size: 20px; font-weight: 700; color: #ffffff;}
QLabel#heading {font-size: 15px; font-weight: 650;}
QLabel#hero {font-size: 30px; font-weight: 700; color: #142c42;}
QLabel#hint {color: #5e7487; font-size: 12px;}
QLabel#muted {color: #536b80;}
QLabel#caps {color: #5a7083; font-size: 11px; font-weight: 650; letter-spacing: 1px;}
QLabel#metric {font-size: 19px; font-weight: 650; color: #173349;}
QLabel#value {font-size: 14px; font-weight: 650; color: #173349;}
QLabel#badge {color: #006a63; background: #e3f6f0; border-radius: 5px; padding: 3px 8px; font-weight: 600;}
QLabel#warning {color: #924908; background: #fff2db; border-radius: 5px; padding: 4px 9px;}
QPushButton {border: 1px solid #ccd9e2; border-radius: 6px; padding: 7px 12px;
 background: #ffffff; font-weight: 550; min-height: 17px;}
QPushButton:hover {background: #eef5f7; border-color: #98b5c5;}
QPushButton:pressed {background: #dde9ee;}
QPushButton#top { color: #f1f6ff; background: #11263a; border: 1px solid #354b5f; padding: 7px 10px; }
QPushButton#top:hover {background: #223d54;}
QPushButton#go {color: #0d3737; background: #52e0bf; border: 1px solid #52e0bf; font-weight: 650;}
QPushButton#go:hover {background: #86f1d6;}
QPushButton#primary {background: #007d78; color: #ffffff; border-color: #007d78; font-weight: 600;}
QPushButton#primary:hover {background: #006c68;}
QPushButton#link, QPushButton#tool {border: none; padding: 4px 6px; background: transparent; color: #007d78;}
QPushButton#link:hover, QPushButton#tool:hover {background: #e3f3f1;}
QPushButton#photoView {border-color: transparent; padding: 4px 7px; color: #425e73;}
QPushButton#photoView:hover {background: #eef5f7;}
QPushButton#photoView:checked {background: #dff5ef; border-color: #88cec1; color: #006760;}
QPushButton#photoView:focus {border-color: #008980;}
QPushButton#captureZone {font-size: 12px; padding: 5px 3px; color: #365268;}
QPushButton#captureZone:checked {background: #def6ef; border-color: #008980; color: #006760; font-weight: 650;}
QPushButton#captureZone:disabled {background: #f3f7f9; border-color: #e6edf2; color: #566d7e;}
QCheckBox#overlay {spacing: 5px;}
QSpinBox#errorScale {padding: 3px 5px; font-weight: 600; color: #006760;}
QSlider#errorScale::groove:horizontal {height: 4px; background: #dfe8ed; border-radius: 2px;}
QSlider#errorScale::sub-page:horizontal {background: #007d78; border-radius: 2px;}
QSlider#errorScale::handle:horizontal {
 background: #007d78; width: 14px; margin: -5px 0; border-radius: 7px;}
QSlider#errorScale::handle:horizontal:hover {background: #00978c;}
QPushButton#checkRow {text-align: left; padding: 5px 9px; background: #eef6f6; color: #006860; border: 1px solid transparent;}
QPushButton#checkRow[attention="true"] {background: #fff4e4; color: #894506;}
QPushButton#checkRow:hover {border-color: #73aba9;}
QPushButton#go:disabled, QPushButton#top:disabled {color: #7d96a8; background: #1c3349; border-color: #2b4359;}
QPushButton#primary:disabled {color: #607789; background: #e3ebf0; border-color: #d3dfe6;}
QPushButton:disabled, QPushButton#link:disabled, QPushButton#tool:disabled {color: #8ca1ac;}
QPushButton:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {border-color: #1bad9e;}
QPushButton::menu-indicator {image: none;}
QMenu {border: 1px solid #c4d3de; background: white; padding: 4px;}
QMenu::item {padding: 7px 19px 7px 12px;}
QMenu::item:selected {background: #e4f5f3; color: #005954;}
QMenu::item:disabled {color: #8496a5;}
QMenu::separator {height: 1px; background: #e1e9ed; margin: 4px;}
QComboBox, QSpinBox, QDoubleSpinBox {background: white; border: 1px solid #ccd9e2;
 border-radius: 5px; padding: 5px 8px; min-height: 17px;}
QComboBox {padding-right: 20px;}
QComboBox#mode {background:#e3f6f0; color:#005d58; border:1px solid #68bcb1; font-weight:600;}
QTabWidget::pane {background: white; border:1px solid #dbe5eb; border-radius:5px;}
QComboBox::drop-down {width: 24px; border: none;}
QComboBox::down-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
  image: url(focal:down.svg); width: 11px; height: 11px;}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
  image: url(focal:up.svg); width: 11px; height: 11px;}
QSpinBox::up-button,QDoubleSpinBox::up-button,QSpinBox::down-button,QDoubleSpinBox::down-button {
  width: 22px; border: none; background: #eff5f7;}
QSpinBox::up-button,QDoubleSpinBox::up-button {border-top-right-radius: 4px; margin: 1px 1px 0 0;}
QSpinBox::down-button,QDoubleSpinBox::down-button {border-bottom-right-radius: 4px; margin: 0 1px 1px 0;}
QSpinBox::up-button:hover,QDoubleSpinBox::up-button:hover,QSpinBox::down-button:hover,QDoubleSpinBox::down-button:hover {
  background: #d8e9ee;}
/* Filename completion uses a top-level QListView outside the file dialog. */
QListView, QFileDialog QTreeView, QFileDialog QLineEdit {
 color: #192d40; background: white; alternate-background-color: #f3f7f9;
 selection-color: white; selection-background-color: #006a63;}
QFileDialog QListView, QFileDialog QTreeView, QFileDialog QLineEdit {
 font-size: 14px; border: 1px solid #c4d3de; border-radius: 4px;}
QFileDialog QListView:focus, QFileDialog QTreeView:focus, QFileDialog QLineEdit:focus {
 border-color: #007d78;}
QFileDialog QListView#sidebar {min-width: 132px;}
QFileDialog QLineEdit#fileNameEdit {padding: 4px 6px;}
QFileDialog QListView::item, QFileDialog QTreeView::item {padding: 3px 2px;}
QFileDialog QListView::item:hover:!selected, QFileDialog QTreeView::item:hover:!selected {
 background: #e1f3f0; color: #123933;}
QFileDialog QHeaderView {background: #f1f5f8; border: none;}
QFileDialog QHeaderView::section {color: #324a5f;}
QFileDialog QToolButton {background: white; border: 1px solid #ccd9e2; border-radius: 4px; padding: 4px;}
QFileDialog QToolButton:hover, QFileDialog QToolButton:checked {
 background: #d9f3ef; border-color: #007d78;}
QFileDialog QScrollBar, QListView QScrollBar {background: #f1f5f8; border: none;}
QFileDialog QScrollBar::handle, QListView QScrollBar::handle {
 background: #73899c; border: 2px solid #f1f5f8; border-radius: 5px; min-height: 20px; min-width: 20px;}
QFileDialog QScrollBar::handle:hover, QListView QScrollBar::handle:hover {background: #506a7d;}
QFileDialog QScrollBar::add-line, QFileDialog QScrollBar::sub-line,
QListView QScrollBar::add-line, QListView QScrollBar::sub-line {width: 0; height: 0;}
QFileDialog QScrollBar::add-page, QFileDialog QScrollBar::sub-page,
QListView QScrollBar::add-page, QListView QScrollBar::sub-page {background: none;}
QComboBox QAbstractItemView {background: white; selection-background-color: #e3f4f3; selection-color: #145855;}
QTableWidget {background: white; border: none; outline: 0; gridline-color: #eaf0f3;
 selection-background-color: #d9f3ef; selection-color: #004e49; alternate-background-color: #f6f9fb;}
QTableWidget::item {padding: 2px 4px; border: none;}
QHeaderView::section {border: none; background: #f1f5f8; color: #536b80; font-size: 12px;
 font-weight: 600; padding: 6px 5px; border-bottom: 1px solid #e3ebef;}
QCheckBox {spacing: 7px;}
QCheckBox::indicator, QTableWidget::indicator {width: 15px; height: 15px;}
QCheckBox::indicator:unchecked, QTableWidget::indicator:unchecked {
  width: 13px; height: 13px; background: white; border: 1px solid #a8bac6; border-radius: 4px;}
QCheckBox::indicator:checked, QTableWidget::indicator:checked {image: url(focal:checked.svg);}
QCheckBox:disabled {color: #718898;}
QTabBar {background: white;}
QTabBar::tab {padding: 10px 12px; background: white; color: #5a7083; border-bottom: 2px solid #e3ebef;}
QTabBar::tab:selected {color: #00756f; border-bottom: 2px solid #008d84; font-weight: 600;}
QTabBar::tab:hover {background: #edf5f6;}
QSplitter::handle {background: #dbe5eb;}
QSplitter::handle:hover {background: #51a9a4;}
QToolTip {color: #f3f7fa; background: #142c42; padding: 6px; border: none;}
QProgressBar {border: none; background: #e2edf0; border-radius: 3px;}
QProgressBar::chunk {background: #009a8e; border-radius: 3px;}
QProgressBar#withinLimit {background: #ef9b53;}
"""
