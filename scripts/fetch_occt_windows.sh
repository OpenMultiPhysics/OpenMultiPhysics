#!/usr/bin/env bash
# Downloads the prebuilt OpenCASCADE (OCCT) Windows release (MSVC vc14, x64) and its third-party
# runtime DLLs instead of compiling OCCT from source (vcpkg needs ~1 h for that).
#
# Usage: scripts/fetch_occt_windows.sh [dest-dir]      (default: build/occt)
#
# Result under <dest>:
#   opencascade-<ver>-vc14-64/cmake   -> point OMP_OCC_DIR here (OpenCASCADEConfig.cmake)
#   runtime/                          -> only the DLLs the bridge needs at run time (for packaging)
# If GITHUB_ENV is set, OMP_OCC_DIR and OMP_EXTRA_LIB_DIRS are appended to it.
set -euo pipefail

OCCT_TAG="${OCCT_TAG:-V8.0.1}"
OCCT_VER="${OCCT_TAG#V}"
BASE="https://github.com/Open-Cascade-SAS/OCCT/releases/download/${OCCT_TAG}"
DEST="${1:-build/occt}"
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"
TMP="$DEST/_dl"
rm -rf "$TMP"; mkdir -p "$TMP"

extract() { # zip dir
  if command -v 7z >/dev/null 2>&1; then 7z x -y "$1" -o"$2" >/dev/null
  elif [ -x "/c/Program Files/7-Zip/7z.exe" ]; then "/c/Program Files/7-Zip/7z.exe" x -y "$1" -o"$2" >/dev/null
  else unzip -oq "$1" -d "$2"; fi
}
get() { # asset
  echo "== downloading $1"
  curl -fsSL --retry 5 --retry-delay 5 -o "$TMP/$1" "$BASE/$1"
}

# the release assets are zips that contain one more zip
get opencascade-release-no-pch.zip
extract "$TMP/opencascade-release-no-pch.zip" "$TMP/occt-outer"
extract "$(ls "$TMP"/occt-outer/opencascade-*-vc14-64.zip | head -1)" "$DEST"
get 3rdparty-vc14-64.zip
extract "$TMP/3rdparty-vc14-64.zip" "$TMP/3p-outer"
extract "$(ls "$TMP"/3p-outer/3rdparty-vc14-64.zip)" "$TMP/3p"

OCCT_ROOT="$(ls -d "$DEST"/opencascade-*-vc14-64 | head -1)"
[ -f "$OCCT_ROOT/cmake/OpenCASCADEConfig.cmake" ] || { echo "OpenCASCADEConfig.cmake not found" >&2; exit 1; }

# runtime DLLs: the modeling / data-exchange toolkits plus the third-party DLLs they import
RT="$DEST/runtime"
rm -rf "$RT"; mkdir -p "$RT"
for f in "$OCCT_ROOT"/win64/vc14/bin/TK*.dll; do
  case "$(basename "$f")" in
    *Draw*|*Test*|*IVtk*|*OpenGl*|*Gles*|*D3D*|*XSDRAW*|*QADraw*|*Viewer*|TKDCAF*|TKXDEDRAW*) ;;
    *) cp "$f" "$RT/" ;;
  esac
done
P3="$TMP/3p/3rdparty-vc14-64"
for f in \
  "$P3"/tbb-*/bin/tbb12.dll "$P3"/jemalloc-vc14-64/bin/jemalloc.dll "$P3"/freetype-*/bin/freetype.dll \
  "$P3"/freeimage-*/bin/FreeImage.dll "$P3"/ffmpeg-*/bin/*.dll "$P3"/openvr-*/bin/win64/openvr_api.dll; do
  [ -f "$f" ] && cp "$f" "$RT/" || echo "warning: missing third-party DLL $f" >&2
done
# license files of OCCT and of the third-party libraries copied above (scripts/collect_licenses.py)
LIC="$DEST/licenses"
rm -rf "$LIC"; mkdir -p "$LIC"
cp "$OCCT_ROOT"/LICENSE_LGPL_21.txt "$OCCT_ROOT"/OCCT_LGPL_EXCEPTION.txt "$LIC/"
for d in "$P3"/tbb-* "$P3"/jemalloc-vc14-64 "$P3"/freetype-* "$P3"/freeimage-* "$P3"/ffmpeg-* "$P3"/openvr-*; do
  [ -d "$d" ] || continue
  for f in "$d"/LICENSE* "$d"/license* "$d"/COPYING* "$d"/share/*/copyright; do
    [ -f "$f" ] && cp "$f" "$LIC/$(basename "$d")-$(basename "$f")"
  done
done
rm -rf "$TMP"

CMAKE_DIR="$OCCT_ROOT/cmake"
RT_DIR="$RT"
if command -v cygpath >/dev/null 2>&1; then CMAKE_DIR="$(cygpath -m "$CMAKE_DIR")"; fi
echo "== OCCT $OCCT_VER ready: $CMAKE_DIR ($(ls "$RT" | wc -l) runtime DLLs)"
if [ -n "${GITHUB_ENV:-}" ]; then
  echo "OMP_OCC_DIR=$CMAKE_DIR" >> "$GITHUB_ENV"
  echo "OMP_EXTRA_LIB_DIRS=${OMP_EXTRA_LIB_DIRS:+$OMP_EXTRA_LIB_DIRS:}$RT_DIR" >> "$GITHUB_ENV"
fi
