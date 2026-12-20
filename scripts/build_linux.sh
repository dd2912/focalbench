#!/usr/bin/env bash
# Build local, unsigned desktop packages from the current checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
target=${1:-all}
if [[ $# -gt 1 || ! $target =~ ^(appimage|flatpak|all)$ ]]; then
    echo "Usage: $0 [appimage|flatpak|all]" >&2
    exit 2
fi
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "These Python and Qt binaries require x86-64 Linux." >&2
    exit 1
fi

id=io.github.dd2912.FocalBench
assets=$PWD/packaging/linux
cache=$PWD/build/linux
mkdir -p "$cache" dist
work=$(mktemp -d "$cache/work.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
wheels=$work/wheels
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Build once, then install offline with each package's own Python 3.13.
version=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')
name=FocalBench-$version-x86_64
python3 -m pip wheel --no-deps --wheel-dir "$wheels" .
python3 -m pip download --dest "$wheels" --require-hashes -r "$assets/requirements.txt" \
    --only-binary=:all: --python-version 3.13 --abi cp313 \
    --platform manylinux_2_34_x86_64 --platform manylinux_2_28_x86_64

# --version alone does not import Qt, load plugins or render the workspace.
check_gui='
from focalbench.ui.window import Window, application
app = application()
window = Window()
window.show()
app.processEvents()
assert not window.grab().isNull()
window.close()
'

install_desktop_files() {
    install -Dm644 "$assets/$id.desktop" "$1/share/applications/$id.desktop"
    install -Dm644 "$assets/$id.svg" "$1/share/icons/hicolor/scalable/apps/$id.svg"
    install -Dm644 "$assets/$id.metainfo.xml" "$1/share/metainfo/$id.metainfo.xml"
}

fetch_verified() {
    local file=$1 url=$2 digest=$3
    if [[ ! -f "$file" ]]; then
        curl --fail --location --retry 3 --output "$work/download" "$url"
        mv "$work/download" "$file"
    fi
    echo "$digest  $file" | sha256sum --check
}

build_appimage() {
    local app=$work/AppDir tool=$cache/appimagetool-1.9.1-x86_64.AppImage
    local runtime=$cache/runtime-20251108-x86_64
    local python=cpython-3.13.18+20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz
    fetch_verified "$tool" \
        https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage \
        ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0
    fetch_verified "$runtime" \
        https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64 \
        2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d
    fetch_verified "$cache/$python" \
        "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/$python" \
        ff74eb4cbfedf13968cb04545b4626bbcd1c05bf976f7dbaa625cb5143ef44b7
    mkdir -p "$app/usr"
    tar -xzf "$cache/$python" --strip-components=1 -C "$app/usr"
    "$app/usr/bin/python3" -I -B -m pip install --no-index --no-compile --find-links "$wheels" \
        "focalbench[gui]==$version"
    # pip's generated executables contain absolute paths into the temporary build.
    mv "$app/usr/bin" "$work/tools"
    mkdir "$app/usr/bin"
    mv "$work/tools/python3" "$work/tools/python3.13" "$app/usr/bin/"
    install -m755 "$assets/AppRun" "$app/usr/bin/focalbench"
    ln -s usr/bin/focalbench "$app/AppRun"
    install_desktop_files "$app/usr"
    ln -s "usr/share/applications/$id.desktop" "$app/$id.desktop"
    ln -s "usr/share/icons/hicolor/scalable/apps/$id.svg" "$app/$id.svg"
    QT_QPA_PLATFORM=offscreen "$app/usr/bin/python3" -I -B -c "$check_gui"
    chmod +x "$tool"
    # Validate locally so building a private checkout does not probe its GitHub URL.
    appstreamcli validate --no-net "$app/usr/share/metainfo/$id.metainfo.xml"
    ARCH=x86_64 VERSION="$version" "$tool" --appimage-extract-and-run --no-appstream \
        --runtime-file "$runtime" "$app" "$work/$name.AppImage"
    "$work/$name.AppImage" --appimage-extract-and-run --version
    mv "$work/$name.AppImage" dist/
}

build_flatpak() {
    local app=$work/flatpak
    flatpak build-init "$app" "$id" org.freedesktop.Sdk org.freedesktop.Platform 25.08
    flatpak build --bind-mount="/run/wheels=$wheels" "$app" \
        python3 -m pip install --no-index --no-compile --find-links /run/wheels \
        --prefix=/app "focalbench[gui]==$version"
    install_desktop_files "$app/files"
    flatpak build "$app" appstreamcli compose --no-net --prefix=/app --origin="$id" \
        --data-dir=/app/share/app-info/xmls --icons-dir=/app/share/app-info/icons/flatpak /
    # Check before granting desktop permissions so a build never creates a capture folder.
    flatpak build --runtime "$app" focalbench --version
    flatpak build --runtime --env=QT_QPA_PLATFORM=offscreen "$app" python3 -B -c "$check_gui"
    flatpak build-finish --command=focalbench --socket=wayland --socket=fallback-x11 \
        --share=ipc --device=dri --env=QT_QPA_PLATFORMTHEME=xdgdesktopportal \
        --filesystem=xdg-pictures/FocalBench:create "$app"
    flatpak build-export "$work/repo" "$app" stable
    flatpak build-bundle --runtime-repo=https://dl.flathub.org/repo/flathub.flatpakrepo \
        "$work/repo" "$work/$name.flatpak" "$id" stable
    mv "$work/$name.flatpak" dist/
}

if [[ $target != flatpak ]]; then
    build_appimage
    echo "Created dist/$name.AppImage"
fi
if [[ $target != appimage ]]; then
    build_flatpak
    echo "Created dist/$name.flatpak"
fi
