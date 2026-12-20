"""Planar targets, indexed corners and full-resolution image detection."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2 as cv
import numpy as np

from .detection import recover_charuco, regular_grid, retry_checkerboard
from .measurements import measure

DICTIONARIES = {
    name[5:]: getattr(cv.aruco, name)
    for name in dir(cv.aruco)
    if name.startswith("DICT_") and name.isupper()
}
EXTENSIONS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".pgm", ".webp", ".ppm"}
MIN_CORNERS = 6


@dataclass(frozen=True)
class Board:
    """Dimensions count squares, including the outer row and column."""

    kind: str = "charuco"
    columns: int = 9
    rows: int = 6
    square_mm: float = 25.0
    marker_mm: float = 17.5
    dictionary: str = "5X5_100"
    first_id: int = 0
    legacy: bool = False

    def __post_init__(self):
        if self.kind not in ("charuco", "checkerboard"):
            raise ValueError("Choose charuco or checkerboard.")
        if not all(isinstance(n, int) and 3 <= n <= 100 for n in (self.columns, self.rows)):
            raise ValueError("Use 3 to 100 squares per side.")
        if self.corner_count < MIN_CORNERS:
            raise ValueError(f"Use a board with at least {MIN_CORNERS} inner corners.")
        if not 0.001 <= self.square_mm <= 10000:
            raise ValueError("Square size must be positive and at most 10,000 mm.")
        if not isinstance(self.first_id, int) or not isinstance(self.legacy, bool):
            raise TypeError("Use an integer first marker ID and a boolean legacy setting.")
        if self.kind == "checkerboard":
            if min(self.columns, self.rows) < 4:
                raise ValueError("A checkerboard needs at least four squares per side.")
            return
        if not 0.001 <= self.marker_mm < self.square_mm:
            raise ValueError("Marker length must be positive and smaller than the square.")
        if self.dictionary not in DICTIONARIES:
            raise ValueError(f"Unknown marker dictionary {self.dictionary}.")
        limit = len(self.marker_dictionary().bytesList)
        if self.first_id < 0 or self.first_id + self.marker_count > limit:
            raise ValueError(
                f"Choose a larger dictionary or a lower start ID ({limit} IDs available)."
            )

    @property
    def marker_count(self):
        return self.columns * self.rows // 2

    @property
    def corner_count(self):
        return (self.columns - 1) * (self.rows - 1)

    @property
    def size_mm(self):
        return self.columns * self.square_mm, self.rows * self.square_mm

    def measured(self, width_mm, height_mm, uncertainty_mm):
        """Estimate a uniform print scale from the outer grid edges, excluding margins.

        Equal absolute length uncertainties imply a minimax pitch where the
        remaining width and height errors are equal and opposite. Reject
        measurements incompatible with square cells at the stated precision.
        """
        if (
            not np.isfinite([width_mm, height_mm, uncertainty_mm]).all()
            or min(width_mm, height_mm) <= 0
            or uncertainty_mm < 0
        ):
            raise ValueError("Enter positive grid dimensions and a nonnegative uncertainty.")
        pitch = (width_mm + height_mm) / (self.columns + self.rows)
        mismatch = max(abs(width_mm - pitch * self.columns), abs(height_mm - pitch * self.rows))
        if mismatch > uncertainty_mm + 1e-9:
            raise ValueError(
                "Width and height suggest different square sizes. Check the outer edges, "
                "then reprint without stretching if the difference persists."
            )
        marker = self.marker_mm
        if self.kind == "charuco":
            marker *= pitch / self.square_mm
        return replace(self, square_mm=pitch, marker_mm=marker)

    @property
    def label(self):
        kind = "ChArUco" if self.kind == "charuco" else "Checkerboard"
        return f"{kind} · {self.columns} × {self.rows} · {self.square_mm:g} mm"

    def marker_dictionary(self):
        return cv.aruco.getPredefinedDictionary(DICTIONARIES[self.dictionary])

    def charuco(self):
        ids = np.arange(self.first_id, self.first_id + self.marker_count, dtype=np.int32)
        board = cv.aruco.CharucoBoard(
            (self.columns, self.rows), self.square_mm, self.marker_mm, self.marker_dictionary(), ids
        )
        board.setLegacyPattern(self.legacy)
        return board

    def points(self, ids):
        """Board frame in mm. Origin at top left, X right, Y down, Z into the paper."""
        row, col = np.divmod(np.asarray(ids).ravel(), self.columns - 1)
        return np.column_stack((col + 1, row + 1, np.zeros_like(row, dtype=float))) * self.square_mm

    def render(self, pixels_per_square=120):
        size = (self.columns * pixels_per_square, self.rows * pixels_per_square)
        if self.kind == "charuco":
            return self.charuco().generateImage(size)
        mask = np.indices((self.rows, self.columns)).sum(axis=0) % 2
        return cv.resize((mask * 255).astype(np.uint8), size, interpolation=cv.INTER_NEAREST)

    def svg(self):
        """Vector target with a white margin of half a square on all four sides."""
        step = self.square_mm
        w, h = self.size_mm
        width, height = w + step, h + step
        out = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.12g}mm" height="{height:.12g}mm" '
                f'viewBox="0 0 {width:.12g} {height:.12g}">'
            ),
            f'<rect width="{width:.12g}" height="{height:.12g}" fill="white"/>',
            f'<g transform="translate({step / 2:.12g} {step / 2:.12g})">',
        ]
        flip = self.kind == "charuco" and self.legacy and self.rows % 2 == 0
        for y in range(self.rows):
            for x in range(self.columns):
                if (x + y) % 2 == int(flip):
                    out.append(
                        f'<rect x="{x * step:.12g}" y="{y * step:.12g}" width="{step:.12g}" height="{step:.12g}"/>'
                    )
        if self.kind == "charuco":
            board = self.charuco()
            dictionary = self.marker_dictionary()
            n = dictionary.markerSize + 2
            for number, corners in zip(board.getIds(), board.getObjPoints()):
                x, y = corners[0, :2]
                marker = cv.aruco.generateImageMarker(dictionary, int(number), n)
                path = "".join(f"M{j} {i}h1v1h-1z" for i, j in np.argwhere(marker == 0))
                out.append(
                    f'<path transform="translate({x:.10g} {y:.10g}) scale({self.marker_mm / n:.10g})" d="{path}"/>'
                )
        return "\n".join(out + ["</g>", "</svg>", ""])


@dataclass
class View:
    path: Path
    size: tuple[int, int] = (0, 0)
    ids: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    pixels: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=float))
    problem: str = ""
    raw_pixels: np.ndarray | None = None
    information: np.ndarray | None = None
    quality: dict = field(default_factory=dict)

    @property
    def original(self):
        """Detector coordinates before optional refinement, for comparable scoring."""
        return self.pixels if self.raw_pixels is None else self.raw_pixels

    @property
    def usable(self):
        return not self.problem and len(self.ids) >= MIN_CORNERS


def images_in(paths: Iterable[Path]) -> list[Path]:
    """Expand folders non-recursively and avoid counting the same file twice."""
    found = {}
    for path in paths:
        path = Path(path).expanduser()
        for item in sorted(path.iterdir()) if path.is_dir() else [path]:
            if item.suffix.lower() in EXTENSIONS and not item.is_dir():
                found[item.resolve()] = None
    if not found:
        raise ValueError(
            "No supported images found. Select PNG, JPEG, TIFF, BMP, PGM, PPM or WebP."
        )
    return list(found)


def read_image(path):
    # Decode bytes to support Unicode filenames on Windows and keep raw sensor orientation.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv.imdecode(data, cv.IMREAD_COLOR | cv.IMREAD_IGNORE_ORIENTATION) if data.size else None
    if image is None:
        raise ValueError(f"Cannot decode {Path(path).name}.")
    return image


def detect(
    image: np.ndarray,
    board: Board,
    path=Path("image"),
    *,
    refine=False,
    weighted=False,
    recover_markers=False,
) -> View:
    gray = image if image.ndim == 2 else cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    view = View(Path(path), gray.shape[::-1])
    if board.kind == "charuco":
        detector = cv.aruco.CharucoDetector(board.charuco())
        corners, ids, markers, marker_ids = detector.detectBoard(gray)
        if ids is None or len(ids) < MIN_CORNERS:
            if recover_markers:
                retried = recover_charuco(gray, board, markers, marker_ids)
                if retried is not None:
                    corners, ids, count = retried
                    view.quality.update(recovered="Small markers", decoded_markers=count)
            elif marker_ids is not None and np.any(
                (marker_ids >= board.first_id) & (marker_ids < board.first_id + board.marker_count)
            ):
                view.quality["retry_markers"] = True
        if ids is None:
            view.problem = (
                f"No ChArUco corners ({len(markers)} markers). Check layout and dictionary."
            )
            return view
    else:
        pattern = board.columns - 1, board.rows - 1
        found, corners = cv.findChessboardCornersSB(gray, pattern)
        if not found:
            view.problem = "Full checkerboard missing. Enter the number of squares on each side."
            return view
        if not regular_grid(corners, pattern):
            corners = retry_checkerboard(gray, pattern)
            if corners is None:
                view.problem = "Uneven or crossed checkerboard rows. Check the square count and repeat with a larger, sharper target."
                return view
            view.quality["recovered"] = "Uneven grid"
        ids = np.arange(len(corners), dtype=np.int32)
    view.ids = ids.ravel()
    view.pixels = corners.reshape(-1, 2).astype(float)
    if len(ids) < MIN_CORNERS:
        view.problem = f"Only {len(ids)} corners found. Need at least {MIN_CORNERS}."
        if view.quality.get("retry_markers"):
            view.problem += " Move closer or retry small markers."
    elif np.linalg.matrix_rank(np.diff(board.points(view.ids), axis=0)) < 2:
        view.problem = "All visible corners lie on one line."
    elif refine or weighted:
        measure(gray, view, board, refine=refine, weighted=weighted)
    return view


def detect_files(
    paths,
    board: Board,
    progress: Callable | None = None,
    *,
    refine=False,
    weighted=False,
    recover_markers=False,
) -> list[View]:
    views = []
    for i, path in enumerate(paths):
        if progress:
            progress(i, len(paths), f"Detecting {Path(path).name}")
        try:
            view = detect(
                read_image(path),
                board,
                path,
                refine=refine,
                weighted=weighted,
                recover_markers=recover_markers,
            )
        except (cv.error, OSError, ValueError) as error:
            view = View(Path(path), problem=str(error))
        views.append(view)
    return views
