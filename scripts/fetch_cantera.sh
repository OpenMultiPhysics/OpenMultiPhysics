#!/usr/bin/env bash
# Downloads a PREBUILT Cantera (C++ library, headers, mechanism data) instead of compiling it from source.
# CI uses this; scripts/build_cantera.sh is the from-source alternative for local builds.
#
# Cantera's GitHub releases only contain source tarballs. The official prebuilt C++ library is the
# conda-forge package `libcantera-devel` (headers, lib/libcantera.a [Windows: cantera.lib and cantera_shared.lib /
# cantera_shared.dll], share/cantera/data/*.yaml) plus its dependencies (fmt, yaml-cpp, SUNDIALS, BLAS / LAPACK,
# HDF5, the C++ runtime). They are resolved and installed into one prefix with micromamba (conda / mamba work too);
# if none of them is on PATH, micromamba is downloaded (a single static binary) into build/deps.
#
# Usage: scripts/fetch_cantera.sh [dest-dir]        (default: build/cantera)
#   OMP_CANTERA_VERSION   Cantera version to install (default 3.2.0; the source submodule cantera/ is that version)
#
# Result: <dest> is a conda environment and is the value for OMP_CANTERA_DIR. The Cantera install prefix
# (include/cantera, lib/, share/cantera/data) is <dest> itself (Linux, macOS) or <dest>/Library plus <dest>/share
# (Windows); omp/build.rs and bridge/CMakeLists.txt handle both layouts. If GITHUB_ENV is set, OMP_CANTERA_DIR is
# appended to it.
# Exit status is non-zero if the download or the layout check fails (CI treats that as an error: release packages
# must contain Cantera; a local build without it still works with the built-in gas model).
#
# Linking: omp_cantera links libcantera.a with hidden symbols (Cantera's bundled Eigen would otherwise collide with
# Chrono's, see bridge/CMakeLists.txt) and the shared fmt / yaml-cpp / SUNDIALS / HDF5 / BLAS libraries of this
# prefix, which scripts/package.sh bundles into the package.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CT_VER="${OMP_CANTERA_VERSION:-3.2.0}"
DEST="${1:-$ROOT/build/cantera}"
DEPS="$ROOT/build/deps"
mkdir -p "$(dirname "$DEST")" "$DEPS"
DEST="$(cd "$(dirname "$DEST")" && pwd)/$(basename "$DEST")"

case "$(uname -s)" in
  Linux*)  OS=linux;   PREFIX="$DEST" ;;
  Darwin*) OS=macos;   PREFIX="$DEST" ;;
  MINGW*|MSYS*|CYGWIN*) OS=windows; PREFIX="$DEST/Library" ;;
  *) echo "unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64|AMD64) ARCH=64 ;;
  arm64|aarch64) ARCH=arm64 ;;
  *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

# native (C:/...) path for the conda tools when running under Git Bash / MSYS on Windows
native() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s' "$1"; fi; }

# mechanism data: conda puts it in <prefix>/share (Linux, macOS) or <env>/Library/share and/or <env>/share (Windows)
data_dir() {
  local d
  for d in "$PREFIX/share/cantera/data" "$DEST/share/cantera/data" "$DEST/Library/share/cantera/data"; do
    [ -d "$d" ] && { printf '%s' "$d"; return 0; }
  done
  return 1
}
have_layout() {
  local f
  [ -f "$PREFIX/include/cantera/base/ct_defs.h" ] && data_dir >/dev/null || return 1
  for f in libcantera.a cantera.lib cantera_shared.lib; do [ -f "$PREFIX/lib/$f" ] && return 0; done
  return 1
}
layout_report() {
  echo "-- layout check under $PREFIX:" >&2
  [ -f "$PREFIX/include/cantera/base/ct_defs.h" ] && echo "   headers: ok" >&2 || echo "   headers: MISSING ($PREFIX/include/cantera/base/ct_defs.h)" >&2
  data_dir >/dev/null && echo "   data: $(data_dir)" >&2 || echo "   data: MISSING (looked in share/cantera/data under $PREFIX, $DEST, $DEST/Library)" >&2
  echo "   lib/: $(ls "$PREFIX/lib" 2>/dev/null | grep -i cantera | tr '\n' ' ')" >&2
  echo "   cantera files in the environment:" >&2
  find "$DEST" -maxdepth 4 \( -iname '*cantera*' \) -not -path '*/conda-meta/*' -not -path '*/pkgs/*' 2>/dev/null | head -30 | sed 's/^/     /' >&2
}
publish() {
  echo "== Cantera $CT_VER prefix: $PREFIX"
  echo "   libs: $(ls "$PREFIX"/lib 2>/dev/null | grep -E 'cantera' | tr '\n' ' ')"
  if [ -n "${GITHUB_ENV:-}" ]; then echo "OMP_CANTERA_DIR=$(native "$DEST")" >> "$GITHUB_ENV"; fi
}

if [ -d "$DEST/conda-meta" ] && ls "$DEST"/conda-meta/libcantera-devel-"$CT_VER"-*.json >/dev/null 2>&1 && have_layout; then
  echo "== Cantera $CT_VER already installed in $DEST"
  publish
  exit 0
fi

# ---- conda front end: micromamba, mamba or conda on PATH, otherwise download micromamba ------------------------
INST=""
for c in micromamba mamba conda; do
  if command -v "$c" >/dev/null 2>&1; then INST="$c"; break; fi
done
if [ -z "$INST" ]; then
  case "$OS-$ARCH" in
    linux-64)    MM=micromamba-linux-64 ;;
    linux-arm64) MM=micromamba-linux-aarch64 ;;
    macos-64)    MM=micromamba-osx-64 ;;
    macos-arm64) MM=micromamba-osx-arm64 ;;
    windows-64)  MM=micromamba-win-64 ;;
    *) echo "no micromamba build for $OS-$ARCH" >&2; exit 1 ;;
  esac
  # (not `$([ ... ] && echo .exe)`: the failing test is the substitution's exit status, which `set -e` treats as fatal)
  if [ "$OS" = windows ]; then MMBIN="$DEPS/micromamba.exe"; else MMBIN="$DEPS/micromamba"; fi
  if [ ! -x "$MMBIN" ]; then
    echo "== downloading micromamba ($MM)"
    curl -fsSL --retry 5 --retry-delay 5 -o "$MMBIN" \
      "https://github.com/mamba-org/micromamba-releases/releases/latest/download/$MM"
    chmod +x "$MMBIN"
  fi
  INST="$MMBIN"
fi
echo "== installing libcantera-devel=$CT_VER from conda-forge with $INST into $DEST"

# a half-created environment from an earlier failed attempt would make `create` refuse
[ -d "$DEST" ] && [ ! -d "$DEST/conda-meta" ] && rm -rf "$DEST"
# BLAS / LAPACK variant (libcantera's static archive and SUNDIALS call it):
#  * macOS: Accelerate (the system framework). The OpenBLAS variant depends on conda's libomp, a second OpenMP
#    runtime next to the one of Chrono::Multicore (Homebrew libomp) -> "OMP: Error #15" at the first parallel region
#  * Linux: OpenBLAS built with pthreads (the OpenMP build would bring conda's libgomp)
#  * Windows: OpenBLAS (the default may be MKL, which is huge and a second copy next to Chrono's)
case "$OS" in
  macos)   BLAS=("libblas=*=*accelerate" "liblapack=*=*accelerate") ;;
  linux)   BLAS=("libblas=*=*openblas" "liblapack=*=*openblas" "libopenblas=*=*pthreads*") ;;
  windows) BLAS=("libblas=*=*openblas" "liblapack=*=*openblas") ;;
esac
"$INST" create -y -p "$(native "$DEST")" --override-channels -c conda-forge \
  "libcantera-devel=$CT_VER" "${BLAS[@]}"

# Copy each installed package's info/licenses into $DEST/conda-licenses/<stem> so a cached
# build/cantera environment (without the external micromamba pkgs/ cache) retains its license texts.
mkdir -p "$DEST/conda-licenses"
LIC_COUNT=0
for meta in "$DEST"/conda-meta/*.json; do
  [ -f "$meta" ] || continue
  stem="$(basename "$meta" .json)"
  pkg_dir="$(sed -n 's/.*"extracted_package_dir"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$meta" | head -1 | sed 's|\\\\|/|g')"
  lic_src=""
  for cand in \
    "$pkg_dir" \
    "${CONDA_PKGS_DIRS:+$CONDA_PKGS_DIRS/$stem}" \
    "${MAMBA_ROOT_PREFIX:+$MAMBA_ROOT_PREFIX/pkgs/$stem}" \
    "$HOME/micromamba/pkgs/$stem" \
    "$HOME/.local/share/mamba/pkgs/$stem" \
    "$HOME/AppData/Roaming/mamba/pkgs/$stem" \
    "$HOME/AppData/Local/mamba/pkgs/$stem"; do
    if [ -n "$cand" ] && [ -d "$cand/info/licenses" ]; then
      lic_src="$cand/info/licenses"
      break
    fi
  done
  if [ -n "$lic_src" ]; then
    mkdir -p "$DEST/conda-licenses/$stem"
    cp -R "$lic_src/." "$DEST/conda-licenses/$stem/"
    LIC_COUNT=$((LIC_COUNT + 1))
  fi
done
echo "== saved conda-forge license texts for $LIC_COUNT packages in $DEST/conda-licenses"

have_layout || { echo "Cantera layout check failed under $PREFIX (include/cantera, lib/libcantera.a, share/cantera/data)" >&2; layout_report; exit 1; }
publish
