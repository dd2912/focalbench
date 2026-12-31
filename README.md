# FocalBench

[![Download FocalBench for Windows x64 (ZIP)](docs/download-windows.svg)](https://github.com/dd2912/focalbench/releases/download/v1.0.0/FocalBench-1.0.0-windows-x64.zip)
[![Download FocalBench for macOS on Apple silicon (ZIP)](docs/download-macos-arm64.svg)](https://github.com/dd2912/focalbench/releases/download/v1.0.0/FocalBench-1.0.0-macos-arm64.zip)
[![Download FocalBench for macOS on Intel (ZIP)](docs/download-macos-intel.svg)](https://github.com/dd2912/focalbench/releases/download/v1.0.0/FocalBench-1.0.0-macos-x86_64.zip)
[![Download AppImage for Linux x86-64](docs/download-appimage.svg)](https://github.com/dd2912/focalbench/releases/download/v1.0.0/FocalBench-1.0.0-x86_64.AppImage)
[![Download Flatpak for Linux x86-64](docs/download-flatpak.svg)](https://github.com/dd2912/focalbench/releases/download/v1.0.0/FocalBench-1.0.0-x86_64.flatpak)

[News](#news) · [Release v1.0.0](https://github.com/dd2912/focalbench/releases/tag/v1.0.0) · [Installation instructions](#install-focalbench) · [Run from source](#run-the-sample)

Calibrate a camera from ChArUco or checkerboard photos. Follow a live capture guide, inspect poses in 3D, compare lens models and check the result on separate images. Processing stays on your machine.

![FocalBench showing a detected target, target-fixed camera poses and per-image errors](docs/workspace.png)

## News

**December 31, 2026 — FocalBench v1.0.0**

- **[Guided capture](docs/quality.md#balance-a-capture-session)** can follow a partly visible ChArUco board. Match the gold outline and hold still. Auto-save accepts a steady, aligned view even when no crossing lands in the extreme corner. Press **Space** to save a frame manually.
- **[Compare runs](docs/quality.md#compare-two-runs)** lets you pin a calibration, change the fit and test both versions on the same new photos. Inspect the same crossing in each run to see where the error changed.
- **[Corner inspection](docs/quality.md#inspect-a-corner)** lets you combine overlays, adjust the error scale and hover over a detection to see the measured and predicted positions. Press **F11** for full screen.
- **[Split view](docs/quality.md#inspect-the-correction)** lets you drag a divider across a photo to compare the original with the undistorted image.
- **Prefer sharpest of 3 steady frames** optionally saves the frame with the strongest measured edges. Check accuracy on fresh photos after calibration.

The [desktop roadmap](docs/desktop-roadmap.md) compares design ideas from other tools and reports the results of testing the new controls.

![Comparing a baseline with a refit on identical check photos](docs/compare-runs.png)

**December 28, 2026 — FocalBench v0.3.0 brings guided calibration to the desktop app**

- **Before calibration**, [Photo check](docs/quality.md#start-with-better-observations) flags repeated detections, mixed image sizes and gaps in coverage. Click a populated cell to see which photos cover it.
- **During capture**, preview how many empty cells the current frame would fill. You can set auto-save to pause when you reach the coverage goal.
- **After calibration**, the [interactive maps](docs/quality.md#interpret-the-maps) show where projections are uncertain and where lens models disagree. Click a spot to see the closest suggested board position. The Quality panel links to open checks and validation on fresh photos.

[Install FocalBench](#install-focalbench) and choose **Project → Run sample** to [try the new controls](#try-the-new-controls-with-the-sample) without a camera.

## Run the sample

Use Python 3.10 or newer. From the repository root on Linux or macOS, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[gui]"
focalbench gui --mode precision --demo
```

On Windows, create the environment with `py -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell. Use the same installation and launch commands.

On Linux, a virtual environment created from Conda can inherit a keyboard library that looks for missing XKB data. FocalBench checks for system keyboard files before starting Qt and respects an explicit [`XKB_CONFIG_ROOT`](https://xkbcommon.org/doc/current/group__include-path.html). If you see `failed to create xkb context`, check that your chosen directory contains `rules/evdev` and `symbols/`. To use Fedora's system data for one run, try `XKB_CONFIG_ROOT=/usr/share/X11/xkb focalbench gui --demo`.

The sample renders twelve JPEGs from a known camera. It runs the actual detector and optimizer, including on partially visible targets. Expect about **0.04–0.05 px RMS** and focal lengths near **905 px** and **890 px**. Detector and JPEG versions affect the last digits. This is a software check. Real calibration quality depends on your own images and target.

### Try the new controls with the sample

1. The sample starts with a fitted camera. Uncheck one image to open **Photo check**, then recheck it and select **Calibrate**.
2. Open **Uncertainty → Open uncertainty map** and select **Guide me to the peak**. The guide shows how far the nearest planned grid crossing is from the requested spot.
3. Return to **Stability map** and choose **Model disagreement → Compare rays**. Hover over the center and corners to compare the shifts in pixels. **Lens comparison** shows which models qualified.

### Understand the result in two minutes

1. Select **Explain errors**. The orange ring shows where the model predicted a corner. The teal dot shows where the detector found it. Their distance is the error in pixels. Switch **Largest miss** to **Near median** for a typical miss or **Near P95** for a distance that includes about 95% of corners. Inspect the point on its photo. **RMS** gives larger misses more weight.
2. Select **Test sample photos** to check eight fresh views with the lens frozen. Expect about **0.11 px RMS**. Return to **Explain errors**. The bars count how many points fall within the limit in your working area. The separate-corner test uses different points to locate and check the board, so it can uncover mistakes that fitting the pose absorbs.
3. Try **Inspect flagged area** if a region exceeds the limit. On OpenCV 4.14 the lower left has only six check points and a separate-corner P95 of **0.52 px**, just over the **0.5 px** limit. Click an occupied cell in **Coverage** to see its largest miss. Empty cells need more observations.

![The error guide compares fitted and new photos, explains each number and links to the flagged region](docs/errors.png)

## Calibrate your camera

1. Open **Target** and count **squares** across and down. ChArUco also needs the black marker side and dictionary. [Print the default SVG](docs/target.svg) or use **Save printable SVG**. Print at actual size and mount flat. **Check print size** shows where to measure, checks both dimensions and explains what a scaling error does to distances.
2. Lock focus, zoom and resolution. Plan for 12–25 sharp views at different distances and tilts about both axes. Check coverage as you go. Even a full grid can have sparse corners. Reserve fresh poses that also reach the corners for validation. Each selected image needs at least six non-collinear detected corners.
3. Open **Capture**, choose your camera by name and click **Start camera**. Follow the arrow and match the gold outline. **Partial board** lets part of a ChArUco print leave the frame. Match the visible outline and hold still. The [coverage map](docs/quality.md#balance-a-capture-session) tracks the points you capture. Keep plain checkerboards fully visible. Press **Space** to save or enable **Auto-save when aligned and steady**. **Mirror live preview** starts on for a camera facing you. To practice offline, use **Replay folder**. To continue an existing session, **Import** the training folder first and keep **Add to current images** checked in Capture.
4. Choose **Automatic** for a quick fit or **Precision** for a wider comparison. Click **Calibrate → Explain errors**. Click a bar or 3D origin to inspect that image. If the guide flags print flex or motion, use **Inspect photo** and repeat the view with a rigid target. Exclude a photo only after identifying a problem.
5. Open **Quality** to plan missing poses and inspect the **Stability map**. Use **Validate photos** on your reserved images. **Check distance** tests a separately measured span on a flat target.
6. **Export** writes results. **Project → Save project as** stores settings, image paths and exclusions. Reopening a project reruns detection and fitting. Keep its source images available and save a JSON report to preserve validation results.

Scroll over an image to zoom and drag to pan. On **Original**, turn on **Residuals** and hover over a dot for the actual error in pixels. Set **Error scale** to **1×** for the true gap or **100×** to make a small miss easier to see. The lines zoom with the photo. Double-click to reset.

Drag the 3D view to orbit or double-click to reset. Switch between **Target fixed** and **Camera fixed** to inspect the same geometry in different frames.

## Choose a workflow

| Mode | What happens when you calibrate |
| --- | --- |
| Automatic | Compares four lens configurations on grouped training splits, fits the selected model, plans views and resamples groups of photos to estimate stability. |
| Precision | Also tests splines, a shared print bend and simpler lenses when observations are sparse. Checks separate corners and inverse projection. Allow more time and export to JSON or NPZ. |
| Professional | Fits your specified lens, measurements and target shape. Run optional checks from **Quality**. |
| Research | Fits your specified model, plans views and compares candidates including pinhole and stereographic splines. The synthetic benchmark reports pixel and angular errors against known rays. |

New desktop sessions start in Automatic. Existing projects retain their settings. Older projects and plain `focalbench calibrate` use Professional by default. See [Quality checks and reproducible experiments](docs/quality.md) for capture tips, accuracy limits and the Bouguet example.

**Provisional** means the comparison lacks enough evidence or an accuracy check remains open. **Quality → Lens comparison** explains why each model was chosen or rejected. Check new photos before relying on the result.

In the [18-camera comparison](docs/precision.md), Precision reduced held-out RMS against the previous Automatic on 16 sets, tied on one and slightly worsened one. All 45 selections still needed review at the default tolerance. On [five additional cameras](docs/precision.md#fresh-video-check) it improved three. The two modes were effectively tied on a [second printed target](docs/precision.md#a-second-printed-target). The study includes matched OpenCV and mrcal fits, the regressions and a stricter test for repeated poses.

## Command line

For a headless installation use `python -m pip install -e .`. The sample commands write to the current directory. Choose a new or empty directory for the generated images.

```sh
focalbench board printable-board.svg
focalbench demo demo-images --with-validation
focalbench calibrate demo-images --mode precision -o camera.json -o residuals.csv -o maps.npz
focalbench validate camera.json demo-images/validation -o validation.json
focalbench calibrate demo-images --mode automatic --bootstrap 60 -o automatic.yml
focalbench calibrate demo-images/frame_0*.jpg --mode research --model stereographic \
  --spline-cells 4 -o stereographic.json -o stereographic-maps.npz
focalbench benchmark --trials 3 -o simulation.json
```

Folder import is non-recursive, so the eight check photos in `demo-images/validation` stay out of the fit. On OpenCV 4.14 the sample has 473 training corners and 314 check corners. The validation JSON includes both ordinary and separate-corner errors. To repeat a desktop session, run `focalbench solve session.focal.json -o rerun.json`. For a different target, specify the physical dimensions used to make it.

```sh
focalbench calibrate captures --columns 5 --rows 7 --square-mm 40 --marker-mm 20 \
  --dictionary 6X6_250 --model pinhole -o camera.yml
focalbench calibrate captures --kind checkerboard --columns 10 --rows 7 \
  --square-mm 20 --model fisheye --fix k4 -o wide.json
focalbench validate wide.json separate-photos -o validation.json
```

Use `focalbench calibrate --help` for all options. The detector reads full-resolution images in stored pixel orientation, ignoring EXIF rotation.

## Python API

The numerical API runs without Qt. Pass the measurement settings to detection before fitting. `run_session` uses the same workflow as the app. For a single specified lens without the optional analyses, use `calibrate`.

```python
from pathlib import Path
from focalbench import Board, Settings, detect_files, run_session
from focalbench.files import export

board = Board()
settings = Settings(mode="precision", samples=60)
paths = sorted(Path("demo-images").glob("*.jpg"))
views = detect_files(paths, board, **settings.detection)
fit = run_session([v for v in views if v.usable], board, settings)
print(fit.settings.model, fit.rms, fit.diagnostics["assessment"])
export("session-camera.json", fit)
```

## Use a result

| File | Contents |
| --- | --- |
| JSON | Camera model, ordered coefficients, optional spline, board geometry, poses, residuals, diagnostics and warnings |
| OpenCV YAML | Conventional lenses only. Camera matrix, distortion vector, model name, resolution and RMS |
| CSV | Observed pixel coordinates and signed residuals for every detected corner used |
| NPZ | Float32 output-to-source maps for `cv2.remap`, retaining the fitted camera matrix and resolution |

```python
import cv2 as cv
import numpy as np

image = cv.imread("demo-images/frame_01.jpg")
with np.load("maps.npz") as maps:
    corrected = cv.remap(image, maps["map_x"], maps["map_y"], cv.INTER_LINEAR)
cv.imwrite("corrected.png", corrected)
```

Use the maps only at the calibration resolution and camera settings. See [Models and diagnostics](docs/calibration.md) for coefficient order, uncertainty assumptions, numerical checks and failure modes.

## Install FocalBench

### Windows and macOS

- **Windows x64** — Extract the entire ZIP and open `FocalBench\FocalBench.exe`. Keep the `_internal` folder next to the executable.
- **macOS** — Choose **Apple silicon** for an M-series Mac or **Intel** for an Intel Mac. Extract the ZIP in Finder and open `FocalBench.app`.

The Windows executable is unsigned. The macOS apps are signed ad hoc and lack Apple notarization. Your operating system may block the download or prevent the app from opening.

To try FocalBench without a camera, choose **Project → Run sample**.

### AppImage and Flatpak

Choose one package for **x86-64 Linux** and open a terminal in the folder where you saved it. Both packages are unsigned.

**AppImage** includes Python, Qt, NumPy and OpenCV. Use a graphical Linux system with glibc 2.34 or newer. If FUSE is unavailable, insert `--appimage-extract-and-run` before `gui`.

```sh
chmod +x FocalBench-1.0.0-x86_64.AppImage
./FocalBench-1.0.0-x86_64.AppImage gui --mode precision --demo
```

**Flatpak** uses the Freedesktop 25.08 runtime. Install the bundle once per user and launch it from the desktop menu or terminal.

```sh
flatpak install --user ./FocalBench-1.0.0-x86_64.flatpak
flatpak run io.github.dd2912.FocalBench gui --mode precision --demo
```

Both demos should fit 12 images at about **0.046 px RMS**. Omit `gui --mode precision --demo` to start an empty workspace. Both packages also accept the [command-line](#command-line) subcommands. Desktop captures default to the FocalBench folder in Pictures. If that folder is unavailable, the Flatpak saves in its private app data. Choose **Save folder** to change the destination.

The Flatpak uses the system file chooser for other paths. For command-line access to a project folder, use `flatpak run --filesystem="$PWD" io.github.dd2912.FocalBench demo "$PWD/demo-images"` from that folder. OpenCV accesses camera devices directly. To use **Start camera**, launch with `flatpak run --device=all io.github.dd2912.FocalBench`. This grants access to all devices for that run. Imported photos, folder replay and the demo work without it.

### Build the Linux packages from source

The desktop build scripts for Linux, Windows and macOS require the `packaging/` directory in the development checkout. With the public source snapshot, [run the app directly with Python](#run-the-sample).

Build on **x86-64 Linux** with Python 3.12 or newer and pip. On Fedora, set up the build tools once. The Flatpak commands are only needed for the Flatpak build.

```sh
sudo dnf install python3-pip curl tar gzip appstream desktop-file-utils flatpak
flatpak remote-add --user --if-not-exists flathub https://dl.flathub.org/repo/flathub.flatpakrepo
flatpak install --user flathub org.freedesktop.Platform//25.08 org.freedesktop.Sdk//25.08
```

From the repository root, run `./scripts/build_linux.sh` to build both packages. Use `./scripts/build_linux.sh appimage` or `./scripts/build_linux.sh flatpak` to build just one. The script downloads dependencies, builds a fresh wheel, checks the version and renders the GUI offscreen. It writes unsigned packages to `dist/` without installing or publishing them. Open a terminal in `dist/` to use the launch commands above.

## Build locally on Windows or macOS

Use a fresh Python 3.12 environment on the target system. From the project root on Windows x64, run in PowerShell

```powershell
py -3.12 -m venv build\venv
.\build\venv\Scripts\python.exe -m pip install ".[gui]" "pyinstaller>=6.12,<7" pillow
.\build\venv\Scripts\python.exe scripts\build_desktop.py
```

On macOS, use a native Python for the desired architecture and run

```sh
python3.12 -m venv build/venv
build/venv/bin/python -m pip install ".[gui]" "pyinstaller>=6.12,<7" pillow
build/venv/bin/python scripts/build_desktop.py
```

The script creates a versioned ZIP in `dist/` after checking the packaged interface and icons. To try the calibration sample, extract the ZIP, launch the app and select **Project → Run sample**.

## Scope and development

FocalBench targets one fixed-intrinsics camera and one nominally planar board. It can estimate a fixed bend and check for changing print shape. Stereo rigs, simultaneous targets and full 3D target calibration are outside its scope. It uses NumPy, OpenCV and optional Qt for Python. The source is available under the [MIT License](LICENSE). Third-party libraries retain their own licenses.

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check src tests scripts
ruff format --check src tests scripts
```

The numerical API is in `src/focalbench/`. Desktop widgets live in `src/focalbench/ui/`. Tests generate their own inputs and exercise Qt offscreen. Keep raw captures and fitted camera files out of source control.
