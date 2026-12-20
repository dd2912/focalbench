"""FocalBench camera calibration. The numerical API has no Qt dependency."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("focalbench")
except PackageNotFoundError:
    __version__ = "source"

from .board import Board, View, detect, detect_files
from .calibration import Calibration, Settings, calibrate
from .guidance import plan_views
from .quality import bootstrap
from .selection import compare_models, solve
from .validation import Reference, validate
from .workflow import run_session

__all__ = [
    "Board",
    "Calibration",
    "Reference",
    "Settings",
    "View",
    "bootstrap",
    "calibrate",
    "compare_models",
    "detect",
    "detect_files",
    "plan_views",
    "run_session",
    "solve",
    "validate",
]
