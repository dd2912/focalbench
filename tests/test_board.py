from xml.etree import ElementTree

import cv2 as cv
import numpy as np
import pytest

from focalbench import Board, detect, detect_files
from focalbench.board import images_in


def test_print_pitch_uses_full_width_and_height_and_preserves_marker_fraction():
    nominal = Board()
    measured = nominal.measured(216.0, 144.0, 0.5)
    assert nominal.size_mm == (225, 150)
    assert measured.square_mm == 24.0
    assert measured.marker_mm == pytest.approx(16.8)
    assert measured.marker_mm / measured.square_mm == pytest.approx(
        nominal.marker_mm / nominal.square_mm
    )
    # The best uniform pitch leaves +/-0.2 mm full-span discrepancies.
    assert nominal.measured(216.2, 143.8, 0.2).square_mm == pytest.approx(24)
    with pytest.raises(ValueError, match="different square sizes"):
        nominal.measured(216.2, 143.8, 0.19)
    checker = Board("checkerboard", 5, 4, 50)
    assert checker.measured(240, 192, 0).square_mm == 48
    for bad in [(0, 150, 0.5), (225, np.inf, 0.5), (225, 150, -1)]:
        with pytest.raises(ValueError, match="positive grid"):
            nominal.measured(*bad)


def test_small_pixel_error_can_hide_numeric_print_scale_bias():
    nominal = Board()
    measured = nominal.measured(216.0, 144.0, 0.5)
    ids = np.arange(nominal.corner_count)
    k = np.array([[800.0, 0, 480], [0, 800.0, 360], [0, 0, 1]])
    rv = np.array([0.3, -0.15, 0.1])
    actual_mm = np.array([-80.0, -50, 480])
    assumed_mm = actual_mm * nominal.square_mm / measured.square_mm
    observed = cv.projectPoints(measured.points(ids), rv, actual_mm, k, None)[0]
    predicted = cv.projectPoints(nominal.points(ids), rv, assumed_mm, k, None)[0]
    # Uniformly scaling every camera-frame coordinate cancels in projection.
    # Only double precision roundoff remains, despite the 20 mm depth error.
    np.testing.assert_allclose(predicted, observed, rtol=0, atol=1e-10)
    assert assumed_mm[2] - actual_mm[2] == pytest.approx(20)


@pytest.mark.parametrize(
    "config",
    [
        {"rows": 1},
        {"columns": 3, "rows": 3},
        {"kind": "other"},
        {"square_mm": 0},
        {"marker_mm": 25},
        {"marker_mm": float("nan")},
        {"first_id": -1},
        {"dictionary": "4X4_50", "first_id": 30},
        {"dictionary": "none"},
        {"kind": "checkerboard", "columns": 3},
    ],
)
def test_invalid_target_is_rejected(config):
    with pytest.raises(ValueError):
        Board(**config)


@pytest.mark.parametrize(
    "board",
    [
        Board(),
        Board(legacy=True, first_id=15),
        Board("charuco", 5, 7, 40, 20, "6X6_250"),
        Board("checkerboard"),
    ],
)
def test_detect_rendered_board(board):
    image = np.pad(board.render(90), 45, constant_values=255)
    view = detect(image, board)
    assert view.usable
    assert sorted(view.ids) == list(range(board.corner_count))
    if board.kind == "charuco":
        np.testing.assert_allclose(
            board.points(view.ids), board.charuco().getChessboardCorners()[view.ids]
        )
        np.testing.assert_allclose(
            view.pixels, board.points(view.ids)[:, :2] * 90 / board.square_mm + 45, atol=1
        )


def test_partial_board_retains_original_corner_indices():
    board = Board()
    image = np.pad(board.render(100), 50, constant_values=255)
    image[:, :370] = 127
    view = detect(image, board)
    assert view.usable and 6 <= len(view.ids) < board.corner_count
    assert view.ids.min() > 0
    np.testing.assert_allclose(view.pixels, board.points(view.ids)[:, :2] * 4 + 50, atol=1)


def test_bad_files_do_not_abort_other_detections(tmp_path):
    (tmp_path / "broken.jpg").write_bytes(b"bad jpeg")
    assert cv.imwrite(str(tmp_path / "blank.png"), np.zeros((360, 640), dtype=np.uint8))
    (tmp_path / "notes.txt").write_text("skip")
    paths = images_in([tmp_path, tmp_path / "blank.png"])
    assert len(paths) == 2
    blank, broken = detect_files(paths, Board())
    assert blank.size == (640, 360) and not blank.usable
    assert not broken.usable and "decode" in broken.problem


@pytest.mark.parametrize("board", [Board(), Board(legacy=True, first_id=5), Board("checkerboard")])
def test_printed_svg_has_correct_size_and_is_detectable(board):
    svg = board.svg()
    parsed = ElementTree.fromstring(svg)
    assert parsed.attrib["width"] == "250mm"
    assert parsed.attrib["height"] == "175mm"
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    renderer = QSvgRenderer(svg.encode())
    image = QImage(1000, 700, QImage.Format_Grayscale8)
    painter = QPainter(image)
    renderer.render(painter)
    painter.end()
    pixels = np.frombuffer(image.bits(), dtype=np.uint8).reshape(700, 1000)
    assert len(detect(pixels, board).ids) == board.corner_count
