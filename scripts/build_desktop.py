"""Build and smoke-test a native Windows or macOS ZIP from the project root."""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path


def write_icon(path):
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    # PyInstaller converts the PNG into the platform's icon format with Pillow.
    app = QGuiApplication(["FocalBench", "-platform", "offscreen"])
    source = QSvgRenderer("packaging/linux/io.github.dd2912.FocalBench.svg")
    if not source.isValid():
        raise RuntimeError("Cannot read the FocalBench icon")
    image = QImage(1024, 1024, QImage.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    source.render(painter)
    painter.end()
    if not image.save(str(path)):
        raise RuntimeError("Cannot write the application icon")
    app.quit()


def build(work):
    output = work / "out"
    write_icon(work / "FocalBench.png")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--workpath",
            work / "pyinstaller",
            "--distpath",
            output,
            "packaging/desktop/FocalBench.spec",
        ],
        check=True,
    )
    if sys.platform == "darwin":
        label = f"macos-{platform.machine()}"
        bundle = output / "FocalBench.app"
        subprocess.run(["codesign", "--verify", "--deep", "--strict", bundle], check=True)
        exe = bundle / "Contents/MacOS/FocalBench"
    else:
        label = "windows-x64"
        exe = output / "FocalBench/FocalBench.exe"
    subprocess.run(
        [exe, "--check-ui"],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        cwd=work,
        check=True,
        timeout=90,
    )

    name = f"FocalBench-{version('focalbench')}-{label}"
    archive = work / f"{name}.zip"
    if sys.platform == "darwin":
        # Preserve executable permissions and the symlinks inside the .app.
        subprocess.run(["ditto", "-c", "-k", "--keepParent", bundle, archive], check=True)
    else:
        shutil.make_archive(str(work / name), "zip", output, "FocalBench")
    Path("dist").mkdir(exist_ok=True)
    destination = archive.replace(Path("dist") / archive.name)
    print(f"Created {destination}")


if __name__ == "__main__":
    if sys.platform == "win32":
        import sysconfig

        if sysconfig.get_platform() != "win-amd64":
            raise SystemExit("Use Windows x64 Python.")
    elif sys.platform != "darwin":
        raise SystemExit("Run on Windows or macOS. For Linux, use ./scripts/build_linux.sh.")
    Path("build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="build") as folder:
        build(Path(folder).resolve())
