"""Extract 2D measurements and encoder poses from METRIC D455 cameras 1 and 2."""

import argparse
import io
import json
import struct
import zipfile
import zlib
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

from focalbench import Board, detect

# Byte ranges of the public METRIC v2 archive. See docs/precision.md.
PARTS = {
    "index.zip": (25938292457, "864e1fb0cef4442a157b589c46f5170946bd136e6f2e794765043df563134b9f"),
    "checkerboard.bin": (
        22925812296,
        "bae743e3af08f1648fa8f2fcba2442d11e5d293ecb80920873176e70db4b3779",
    ),
    "charuco.bin": (
        25310750463,
        "4739faf585550135f354c1d35b11e0608e529fe4448227d70fb98fee5291f2c9",
    ),
    "checkerboard-2.bin": (
        22625104722,
        "deb5796c98eec50227984e11ba26dafd6eafc626718bd60b7178d3a6319c7434",
    ),
    "charuco-2.bin": (
        24988787360,
        "e330249215e7907925d0fffb1809af46009f4fd604b22f601b2121f3cc804bc3",
    ),
    "checkerboard-gt.bin": (
        23219265278,
        "2ee4cc5b32b023f36e6fa216fb40118459625cf3917d2cb2d306641724c7846f",
    ),
    "charuco-gt.bin": (
        25607771052,
        "85c3f6811f825b57f924474fe265ad2d660c0d58629ed6d499ab34532e615df2",
    ),
}


def verify(path):
    start, expected = PARTS[path.name]
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected METRIC data in {path}. Check the download ranges.")
    return start


def members(root, kind, camera=1):
    """Stream the specified camera's ZIP members without extracting paths or loading the 26 GB archive."""
    index = root / "index.zip"
    part = root / (f"{kind}.bin" if camera == 1 else f"{kind}-{camera}.bin")
    offset = verify(index) - verify(part)
    folder = "GT" if camera == "gt" else f"camera{camera}"
    prefix = f"METRIC dataset/real_data/DepthD455/{kind}/small_workcell/{folder}/"
    with zipfile.ZipFile(index) as directory, part.open("rb") as stream:
        for entry in directory.infolist():
            if entry.is_dir() or not entry.filename.startswith(prefix):
                continue
            # zipfile reports offsets relative to the start of the index.
            stream.seek(entry.header_offset + offset)
            header = stream.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("Invalid local file header.")
            name_len, extra_len = struct.unpack_from("<HH", header, 26)
            if stream.read(name_len).decode() != entry.filename:
                raise ValueError("Archive filename mismatch.")
            stream.seek(extra_len, 1)
            data = stream.read(entry.compress_size)
            if entry.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(data, -15)
            if len(data) != entry.file_size or zlib.crc32(data) != entry.CRC:
                raise ValueError(f"Archive checksum failed for {entry.filename}.")
            yield entry.filename.removeprefix(prefix), data


def reference_pose(root, kind, camera):
    """Separate AprilTag camera-to-base transformation, used only after fitting."""
    for name, data in members(root, kind, "gt"):
        if name == f"gt_cam{camera}.csv":
            matrix = np.loadtxt(io.BytesIO(data))
            matrix[:3, 3] *= 1000
            return matrix
    raise ValueError("Camera reference missing from the METRIC archive.")


def extract(root, kind, recover=False, camera=1):
    # Figure 2 of the METRIC paper specifies the pitch and dictionary size.
    # The 40 mm marker width is estimated from the printed layout.
    board = Board(kind, 5, 4, 50, 40, "6X6_250", legacy=kind == "charuco")
    observations, poses, skipped = {}, {}, {}
    options = {"recover_markers": True} if recover else {}
    reference = None
    for name, data in members(root, kind, camera):
        if name == "intrinsic_pars_file.yaml":
            values = dict(line.split(":") for line in data.decode().splitlines() if line.strip())
            reference = [
                float(values[k])
                for k in (
                    "fx",
                    "fy",
                    "cx",
                    "cy",
                    "dist_k0",
                    "dist_k1",
                    "dist_px",
                    "dist_py",
                    "dist_k2",
                )
            ]
        elif name.endswith(".csv"):
            transform = np.loadtxt(io.BytesIO(data))
            transform[:3, 3] *= 1000  # Tool frame to robot base, metres to millimetres.
            poses[Path(name).stem] = transform.tolist()
        elif name.endswith(".png"):
            gray = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
            if gray is None or gray.shape != (720, 1280):
                raise ValueError(f"Unexpected image dimensions in {name}.")
            view = detect(gray, board, name, **options)
            key = view.path.stem
            if not view.usable:
                skipped[key] = view.problem
                continue
            observations[key] = {
                "ids": view.ids.tolist(),
                "xy_px": view.original.tolist(),
                "quality": view.quality,
            }
    if (
        len(poses) != 251
        or reference is None
        or poses.keys() != (observations.keys() | skipped.keys())
    ):
        raise ValueError(f"Unexpected D455 camera {camera} acquisition.")
    return {
        "camera": camera,
        "board": asdict(board),
        "image_size_px": [1280, 720],
        "recorded_intrinsics": reference,
        "opencv": cv.__version__,
        "recover_markers": recover,
        "skipped": skipped,
        "frames": {k: dict(v, tool_to_base_mm=poses[k]) for k, v in sorted(observations.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("checkerboard", "charuco"))
    parser.add_argument("--camera", type=int, choices=(1, 2), default=1)
    parser.add_argument("--root", type=Path, default=Path("captures/comparison/metric"))
    parser.add_argument("--recover-markers", action="store_true")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new measurements file.")
    cv.setNumThreads(1)
    data = extract(args.root, args.kind, args.recover_markers, args.camera)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(data, output, allow_nan=False, indent=2)
    frames = data["frames"]
    recovered = [k for k, v in frames.items() if v["quality"].get("recovered")]
    print(
        f"{len(frames)} usable views of 251 · {len(recovered)} recovered · {sum(len(v['ids']) for v in frames.values())} corners"
    )


if __name__ == "__main__":
    main()
