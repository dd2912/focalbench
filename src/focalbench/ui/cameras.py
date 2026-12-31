"""List camera names without starting a video stream or probing numeric indices."""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv


@dataclass(frozen=True)
class Camera:
    index: int
    name: str
    backend: int = cv.CAP_ANY


def _read(path):
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def linux_cameras(nodes=Path("/sys/class/video4linux"), udev=Path("/run/udev/data")):
    """Match V4L names to videoN indices. A webcam may also expose metadata nodes."""
    cameras = []
    for node in nodes.glob("video[0-9]*"):
        index = node.name.removeprefix("video")
        if not index.isdigit():
            continue
        props = _read(udev / ("c" + _read(node / "dev")))
        prefix = "E:ID_V4L_CAPABILITIES="
        caps = next((line for line in props.splitlines() if line.startswith(prefix)), None)
        if caps is not None:
            if ":capture:" not in caps:
                continue
        elif _read(node / "index") == "1" and _read(node / "device/../product"):
            # UVC metadata normally follows the capture node. In a sandbox
            # the udev database may be unavailable. Manual selection remains.
            continue
        name = _read(node / "device/../product") or _read(node / "name")
        if name:
            cameras.append(Camera(int(index), name.replace("_", " ")))
    return sorted(cameras, key=lambda camera: camera.index)


def cameras():
    if sys.platform.startswith("linux"):
        return linux_cameras()
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        backends = (
            (cv.CAP_MSMF, cv.CAP_DSHOW) if sys.platform == "win32" else (cv.CAP_AVFOUNDATION,)
        )
        for backend in backends:
            devices = [Camera(c.index, c.name, backend) for c in enumerate_cameras(backend)]
            if devices:
                return devices
    except (ImportError, OSError, RuntimeError, cv.error):
        pass
    return []
