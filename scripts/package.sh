#!/usr/bin/env bash
# Assembles a portable OpenMultiPhysics package from a finished release build:
#
#   OpenMultiPhysics-<version>-<os>-<arch>/
#     omp, omp-cli, omp-mcp   executables (.exe on Windows). macOS: OpenMultiPhysics.app (the GUI, so Finder does not
#                             open a Terminal; Contents/MacOS/omp) next to omp-cli and omp-mcp. Linux: also
#                             OpenMultiPhysics.desktop (launcher; data/linux/install-desktop.sh adds it to the menu)
#     omp-worker, omp-server, omp-stream
#                             the batch worker, the REST / WebSocket server and the streaming helper, next to omp-cli
#                             (packaged when cargo built them: cargo build --profile dist -p omp --bins)
#     lib/                    every bundled shared library, one folder per library / function:
#       omp/                    the C bridges (libomp_chrono, libomp_cantera)
#       chrono/                 Project Chrono
#       cantera/                Cantera and its dependencies (fmt, yaml-cpp, SUNDIALS, HDF5, BLAS / LAPACK)
#       mkl/                    Intel oneMKL (Linux / Windows) with its Intel runtime libraries
#       occt/                   OpenCASCADE (CAD import) and its third-party libraries
#       runtime/                C++ / OpenMP runtimes and everything else
#       lbm/                    the omp-lbm helper executable (CFD, lbm/PROTOCOL.md; cargo build --profile dist -p lbm)
#       fmu/                    the omp-fmu library (libomp_fmu, FMI 2 / 3 runtime inside exported FMUs;
#                               cargo build --profile dist -p omp-fmu). `omp-cli export-fmu` finds it here and packs the
#                               libraries of every other group next to it, so an FMU runs without this package.
#     data/                   Chrono data needed at run time (vehicle/, colormaps/), cantera/ (mechanisms),
#                             icon.png
#     models/, README.md, README-*.md, RUN.txt
#     LICENSE-MIT, LICENSE-APACHE (OpenMultiPhysics, MIT OR Apache-2.0), THIRD_PARTY_NOTICES.md, LICENSE-chrono
#     licenses/               license texts of every bundled component, library and Rust crate, INVENTORY.txt
#                             (scripts/collect_licenses.py; needs python and cargo)
#
# and archives it (zip on Windows, tar.gz elsewhere) into dist/.
#
# How the libraries are found (nothing needs to be installed, nothing is searched outside the package):
#   Linux    patchelf: executables get RUNPATH $ORIGIN/lib/<each folder>, libraries $ORIGIN:$ORIGIN/../<each other folder>
#   macOS    install_name_tool (then ad-hoc re-signed): executables @executable_path/lib/<each folder> (the app:
#            @executable_path/../../../lib/<each folder>, the package folder is the one that holds the .app),
#            libraries @loader_path:@loader_path/../<each other folder>
#   Windows  there is no rpath: the executables delay-load every non-system DLL they import (omp_chrono, omp_cantera,
#            the MKL runtime; omp/build.rs) and omp::platform::init(), the first call of main(), puts lib\<each folder>
#            on PATH, which is also where the dependencies of those DLLs are searched. The executables use the static
#            C runtime (.cargo/config.toml), so the package root holds no DLL at all (the MSVC runtime DLLs the bridge
#            libraries need are in lib/runtime). The folder list is the same in omp/build.rs and omp/src/platform.rs.
#   omp-lbm helper (lib/lbm): Linux RUNPATH $ORIGIN/../<each folder>, macOS @executable_path/../<each folder>,
#            Windows dynamic C runtime (/MD, required by cubecl-cuda -> cubecl-llvm prebuilt LLVM libs; resolves
#            vcruntime/msvcp DLLs from lib/runtime via omp::platform::init() PATH) and Windows system DLLs.
#            GPU drivers (Vulkan, Metal, DirectX 12, CUDA) are never bundled.
#
# Run after `scripts/fetch_chrono.sh` (or build_chrono.sh), `cargo build --profile dist -p omp --bins` and
# `cargo build --profile dist -p lbm --bin omp-lbm` (same environment variables as the build, because the build output
# of the right omp build is looked up with scripts/bridge_dir.sh).
# Optional environment:
#   OMP_PROFILE          cargo profile of the build: dist (default) or release (see Cargo.toml)
#   OMP_VERSION          version string (default: as the app shows it, see omp/build.rs; rolling builds add the short commit)
#   OMP_EXTRA_LIB_DIRS   ':'-separated extra directories searched for DLLs / shared libraries
#                        (Windows: oneMKL and OpenCASCADE bin dirs; Linux: oneMKL lib dir)
#   OMP_CANTERA_DIR      Cantera prefix (default build/cantera). The prebuilt conda-forge flavour
#                        (scripts/fetch_cantera.sh) links shared fmt / yaml-cpp / SUNDIALS / HDF5 / BLAS libraries,
#                        which are bundled from there (Linux: ldd, macOS: otool, Windows: dumpbin).
#   OMP_REQUIRE_CANTERA  1 (release builds): the package must contain a working Cantera; without it (stub bridge library,
#                        missing dependency, `omp-cli info --require-cantera` failing) the script stops with an error
#   OMP_LBM_BIN          path to the omp-lbm helper binary (default target/<profile>/omp-lbm)
#   OMP_PACKAGE_OIDN     1: also bundle Intel Open Image Denoise (CPU device, ~50 MB; needs network): lib/oidn/lib/ and
#                        licenses/oidn/, found by `omp-cli render --oidn`. Off by default (opt-in download, `omp-cli oidn-install`)
#   OMP_REQUIRE_FMU      1 (release builds): the package must contain the omp-fmu library (lib/fmu); without it a
#                        missing library only gives a warning (`omp-cli export-fmu` then writes FMUs that cannot run)
#   OMP_REQUIRE_LBM      1 (release builds): the package must contain omp-lbm; without it a missing helper only gives
#                        a warning (the package then has no CFD)
#   OMP_REQUIRE_TDPF     1 (release builds): the Chrono package must contain Chrono::FSI-TDPF (wave hydrodynamics, hydro_body)
#                        with its HDF5 runtime libraries and the data/fsi-tdpf/sphere_5.0 example data; the smoke test then
#                        runs the example hydro_sphere_regular_waves from the package. Without it a missing module is a warning.
#   OMP_REQUIRE_LICENSES 1 (release builds): every bundled library must come with a license text; without it a missing
#                        text only gives a warning. GPL libraries are always an error.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# cargo profile of the build to package: dist (default; opt-level 3, thin LTO) or release (the incremental local
# iteration profile, for a quick test package). bridge_dir.sh reads the same variable.
PROFILE="${OMP_PROFILE:-dist}"
export OMP_PROFILE="$PROFILE"
TARGET="${CARGO_TARGET_DIR:-$ROOT/target}/$PROFILE"
CHRONO="${OMP_CHRONO_DIR:-$ROOT/build/chrono}"
CT_DIR="${OMP_CANTERA_DIR:-$ROOT/build/cantera}"
REQUIRE_CT=0
case "${OMP_REQUIRE_CANTERA:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) REQUIRE_CT=1 ;; esac
REQUIRE_FMU=0
case "${OMP_REQUIRE_FMU:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) REQUIRE_FMU=1 ;; esac
REQUIRE_LBM=0
case "${OMP_REQUIRE_LBM:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) REQUIRE_LBM=1 ;; esac
REQUIRE_TDPF=0
case "${OMP_REQUIRE_TDPF:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) REQUIRE_TDPF=1 ;; esac

case "$(uname -s)" in
  Linux*)  OS=linux;   EXE="";     LIBEXT=so ;;
  Darwin*) OS=macos;   EXE="";     LIBEXT=dylib ;;
  MINGW*|MSYS*|CYGWIN*) OS=windows; EXE=".exe"; LIBEXT=dll ;;
  *) echo "unsupported OS" >&2; exit 1 ;;
esac
ARCH="$(uname -m)"
case "$ARCH" in x86_64|AMD64) ARCH=x86_64 ;; arm64|aarch64) ARCH=$([ "$OS" = macos ] && echo arm64 || echo aarch64) ;; esac

CRATE_VER="$(sed -n 's/^version *= *"\(.*\)"/\1/p' omp/Cargo.toml | head -1)"
# the version the app shows (omp/build.rs): the newest vX.Y.Z tag, plain on that tag, otherwise X.Y.Z-rolling
if [ -z "${OMP_VERSION:-}" ]; then
  LATEST="$(git tag --list 'v[0-9]*' --sort=-v:refname 2>/dev/null | head -1)"
  AT_HEAD="$(git tag --points-at HEAD --list 'v[0-9]*' --sort=-v:refname 2>/dev/null | head -1)"
  if [ -n "$AT_HEAD" ] && [ -z "$(git tag --points-at HEAD --list rolling)" ]; then OMP_VERSION="${AT_HEAD#v}"
  elif [ -n "$LATEST" ]; then OMP_VERSION="${LATEST#v}-rolling"
  else OMP_VERSION="$CRATE_VER"; fi
fi
OMP_VERSION="${OMP_VERSION#v}"
# numeric part for the bundle and the archive names of the rolling builds, which also carry the commit
BASE_VER="${OMP_VERSION%-rolling}"
VERSION="$OMP_VERSION"
case "$VERSION" in *-rolling) VERSION="$VERSION-$(git rev-parse --short HEAD 2>/dev/null || echo local)" ;; esac
NAME="OpenMultiPhysics-$VERSION-$OS-$ARCH"
PKG="$ROOT/dist/$NAME"
LIBDIR="$PKG/lib"
rm -rf "$PKG"
mkdir -p "$PKG" "$LIBDIR" "$ROOT/dist"

die() { echo "error: $*" >&2; exit 1; }
# where every copied library came from ("<copy><TAB><source>"), for scripts/collect_licenses.py
MANIFEST="$ROOT/dist/$NAME.manifest.tsv"
: > "$MANIFEST"

IFS=':' read -r -a EXTRA <<< "${OMP_EXTRA_LIB_DIRS:-}"
# prebuilt Cantera = a conda environment: its shared libraries are searched last (macOS) / by the library's own
# RUNPATH (Linux, set by CMake for the build tree) / by dumpbin (Windows)
CT_CONDA_LIB=""
if [ -d "$CT_DIR/conda-meta" ]; then
  if [ "$OS" = windows ]; then CT_CONDA_LIB="$CT_DIR/Library/bin"; else CT_CONDA_LIB="$CT_DIR/lib"; fi
fi

# ---- executables ---------------------------------------------------------------------------
# Multi-call packaging: all CLI / service entry points share the `omp` binary instead of duplicating
# the ~350 MB solver/CAD payload 6 times.
#   * Linux / macOS: one binary (`omp`, on macOS inside OpenMultiPhysics.app/Contents/MacOS/omp) with
#     symlinks for omp-cli, omp-mcp, omp-server, omp-stream, and omp-worker.
#   * Windows: two binaries (`omp.exe` GUI subsystem + `omp-cli.exe` console multi-call subsystem) plus
#     tiny zero-dependency `omp-shim.exe` launchers for omp-mcp, omp-server, omp-stream, and omp-worker.
APP="$PKG/OpenMultiPhysics.app"
if [ "$OS" = macos ]; then GUI="$APP/Contents/MacOS/omp"; else GUI="$PKG/omp$EXE"; fi
mkdir -p "$(dirname "$GUI")"
[ -f "$TARGET/omp$EXE" ] || die "missing $TARGET/omp$EXE (cargo build --profile $PROFILE -p omp --bin omp)"
cp "$TARGET/omp$EXE" "$GUI"
chmod u+w,a+x "$GUI"

CLI_EXES=()
if [ "$OS" = windows ]; then
  [ -f "$TARGET/omp-cli.exe" ] || die "missing $TARGET/omp-cli.exe (cargo build --profile $PROFILE -p omp --bin omp-cli)"
  cp "$TARGET/omp-cli.exe" "$PKG/omp-cli.exe"
  CLI_EXES+=("$PKG/omp-cli.exe")
  for b in omp-mcp omp-server omp-stream omp-worker; do
    if [ -f "$TARGET/omp-shim.exe" ]; then
      cp "$TARGET/omp-shim.exe" "$PKG/$b.exe"
      echo "== $b (shim -> omp-cli.exe)"
    elif [ -f "$TARGET/$b.exe" ]; then
      cp "$TARGET/$b.exe" "$PKG/$b.exe"
      CLI_EXES+=("$PKG/$b.exe")
      echo "== $b"
    fi
  done
else
  if [ "$OS" = macos ]; then LINK_TARGET="OpenMultiPhysics.app/Contents/MacOS/omp"; else LINK_TARGET="omp"; fi
  for b in omp-cli omp-mcp omp-server omp-stream omp-worker; do
    ln -sf "$LINK_TARGET" "$PKG/$b"
    echo "== $b -> $LINK_TARGET"
  done
fi
ALL_EXES=("$GUI" ${CLI_EXES[@]+"${CLI_EXES[@]}"})

# ---- omp-lbm helper (CFD) ------------------------------------------------------------------
LBM_BIN="${OMP_LBM_BIN:-$TARGET/omp-lbm$EXE}"
LBM_EXES=()
if [ -f "$LBM_BIN" ]; then
  mkdir -p "$LIBDIR/lbm"
  cp "$LBM_BIN" "$LIBDIR/lbm/omp-lbm$EXE"
  chmod u+w,a+x "$LIBDIR/lbm/omp-lbm$EXE"
  LBM_EXES+=("$LIBDIR/lbm/omp-lbm$EXE")
  echo "== omp-lbm helper: $LBM_BIN"
elif [ "$REQUIRE_LBM" = 1 ]; then
  die "omp-lbm helper missing at $LBM_BIN (cargo build --profile $PROFILE -p lbm --bin omp-lbm), but OMP_REQUIRE_LBM is set"
else
  echo "warning: omp-lbm helper missing at $LBM_BIN (cargo build --profile $PROFILE -p lbm --bin omp-lbm): the package has no CFD" >&2
fi

# ---- which library goes where ----------------------------------------------------------------
# sub_for <file name> <origin: chrono | cantera | other>  ->  folder below lib/
sub_for() {
  local n
  n="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$n" in
    libomp_chrono*|libomp_cantera*|omp_chrono.*|omp_cantera.*) echo omp; return ;;
    libomp_fmu*|omp_fmu.*) echo fmu; return ;;
    vcruntime*|msvcp*|concrt*|vcomp*|libstdc++*|libgcc_s*|libgomp*|libatomic*|libc++*|libomp.*|libomp-*|libwinpthread*) echo runtime; return ;;
  esac
  case "$2" in chrono) echo chrono; return ;; cantera) echo cantera; return ;; esac
  case "$n" in
    libmkl_*|mkl_*|libiomp5*|svml_*|libsvml*|libimf*|libirc*|libirng*|libintlc*|libmmd*) echo mkl ;;
    libtk*|tk*.dll|freeimage*|libfreeimage*|freetype*|jemalloc*|openvr_api*|avcodec-*|avformat-*|avutil-*|avdevice-*|avfilter-*|swscale-*|swresample-*|postproc-*) echo occt ;;
    libcantera*|cantera*) echo cantera ;;
    *) echo runtime ;;
  esac
}
# origin_of <source path>
origin_of() {
  case "$1" in "$CHRONO"/*) echo chrono; return ;; esac
  if [ -n "$CT_CONDA_LIB" ]; then case "$1" in "$CT_CONDA_LIB"/*) echo cantera; return ;; esac; fi
  echo other
}
# real_file <path>: the file a chain of symbolic links ends at (readlink without -f, which macOS lacks)
real_file() {
  local p="$1" l
  while [ -L "$p" ]; do
    l="$(readlink "$p")"
    case "$l" in /*) p="$l" ;; *) p="$(dirname "$p")/$l" ;; esac
  done
  printf '%s' "$p"
}
# place_lib <source file> [origin]: copy a library into the right folder; prints the destination.
# A library known by several names (libyaml-cpp.dylib -> libyaml-cpp.0.8.dylib -> libyaml-cpp.0.8.0.dylib) is copied once,
# as the file the links end at; the names that were asked for are recreated as symbolic links next to it. What is printed
# (and recorded in $MANIFEST) is that real file, so the rpath / install-name steps handle each library once.
place_lib() {
  local base real rbase sub
  base="$(basename "$1")"
  real="$(real_file "$1")"
  rbase="$(basename "$real")"
  sub="$(sub_for "$base" "${2:-$(origin_of "$1")}")"
  mkdir -p "$LIBDIR/$sub"
  if [ ! -f "$LIBDIR/$sub/$rbase" ] || [ -L "$LIBDIR/$sub/$rbase" ]; then
    rm -f "$LIBDIR/$sub/$rbase"
    cp -L "$real" "$LIBDIR/$sub/$rbase"
    chmod u+w "$LIBDIR/$sub/$rbase"
    printf '%s\t%s\n' "$LIBDIR/$sub/$rbase" "$real" >> "$MANIFEST"
  fi
  if [ "$base" != "$rbase" ]; then ln -sfn "$rbase" "$LIBDIR/$sub/$base"; fi
  printf '%s' "$LIBDIR/$sub/$rbase"
}
# have_lib <file name>: a library of that name is already somewhere below lib/
have_lib() {
  local d
  for d in "$LIBDIR"/*/; do [ -e "${d}$1" ] && return 0; done
  return 1
}
# list_libs: every real (non-symlink) library file below lib/, except lib/oidn (Intel Open Image Denoise, optional, see
# OMP_PACKAGE_OIDN): the application opens it by path, nothing links against it, and the Intel files must stay unmodified
# (no new install names, rpaths or signature), which they would not after the steps that go through this list
list_libs() {
  find "$LIBDIR" -path "$LIBDIR/oidn" -prune -o -type f \( -name '*.so' -o -name '*.so.*' -o -name '*.dylib' -o -name '*.dll' \) -print | sort
}
# lib_folders: the folders below lib/ that exist and hold libraries (not lib/lbm or lib/ffmpeg, which hold executables,
# not lib/fmu, the FMU runtime that nothing links against: it is a library with the rpaths of one, but no group, and
# not lib/oidn, a runtime-loaded library of its own: it is no group of LIB_SUBDIRS and must not get into any rpath)
lib_folders() {
  local d
  for d in "$LIBDIR"/*/; do
    if [ -d "$d" ] && [ "$(basename "$d")" != lbm ] && [ "$(basename "$d")" != ffmpeg ] && [ "$(basename "$d")" != fmu ] && [ "$(basename "$d")" != oidn ]; then basename "$d"; fi
  done
}
is_elf() { [ "$(head -c4 "$1" | od -An -tx1 | tr -d ' \n')" = "7f454c46" ]; }

# ---- the C bridges (from the omp build that produced the executables) ---------------------------------------
BRIDGE_DIR="$("$ROOT/scripts/bridge_dir.sh")" || die "cannot locate the bridge build directory"
echo "== bridge build: $BRIDGE_DIR"
find_bridge() { find "$BRIDGE_DIR" \( -name "lib$1.$LIBEXT" -o -name "$1.dll" \) -print 2>/dev/null | head -1; }
BRIDGE_LIB="$(find_bridge omp_chrono)"
[ -n "$BRIDGE_LIB" ] || die "omp_chrono shared library not found in $BRIDGE_DIR"
CT_LIB="$(find_bridge omp_cantera)"
[ -n "$CT_LIB" ] || die "omp_cantera shared library not found in $BRIDGE_DIR"
echo "== bridge: $BRIDGE_LIB"
echo "== cantera bridge: $CT_LIB"
CT_CACHED="$(sed -n 's/^OMP_CANTERA_LIB:[A-Z]*=//p' "$BRIDGE_DIR/CMakeCache.txt" 2>/dev/null | head -1)"
case "$CT_CACHED" in
  ""|*NOTFOUND)
    if [ "$REQUIRE_CT" = 1 ]; then die "the bridge in $BRIDGE_DIR was built WITHOUT Cantera (stub omp_cantera), but OMP_REQUIRE_CANTERA is set"; fi
    echo "warning: the bridge was built WITHOUT Cantera (stub omp_cantera)" >&2 ;;
  *) echo "== Cantera linked into the bridge: $CT_CACHED" ;;
esac
place_lib "$BRIDGE_LIB" omp >/dev/null
place_lib "$CT_LIB" omp >/dev/null

# ---- the FMU runtime (crate omp-fmu): lib/fmu/libomp_fmu ------------------------------------------------------------
# A cdylib of the workspace (cargo build --profile dist -p omp-fmu), linked against the bridges above; it is bundled like any
# other library (dependencies followed, rpaths rewritten). Exported FMUs carry it together with the libraries of the
# other groups (omp/src/fmu_export.rs, bundle_libraries).
FMU_LIB="${OMP_FMU_LIB:-}"
[ -n "$FMU_LIB" ] || FMU_LIB="$(find "$TARGET" -maxdepth 1 \( -name "libomp_fmu.$LIBEXT" -o -name "omp_fmu.dll" \) -print 2>/dev/null | head -1)"
if [ -n "$FMU_LIB" ] && [ -f "$FMU_LIB" ]; then
  place_lib "$FMU_LIB" omp >/dev/null
  echo "== FMU runtime: $FMU_LIB"
elif [ "$REQUIRE_FMU" = 1 ]; then
  die "omp-fmu library missing in $TARGET (cargo build --profile $PROFILE -p omp-fmu), but OMP_REQUIRE_FMU is set"
else
  echo "warning: omp-fmu library missing in $TARGET (cargo build --profile $PROFILE -p omp-fmu): exported FMUs cannot be simulated" >&2
fi

# ---- Chrono shared libraries -----------------------------------------------------------------------
# Every library goes through place_lib, so that it is in $MANIFEST for scripts/collect_licenses.py (which has one audited
# entry per Chrono module and fails on an unknown libChrono*). A library known by several names is copied once, the other
# names become symbolic links to it (place_lib). The GoogleTest libraries of the Chrono tests are left out.
mkdir -p "$LIBDIR/chrono"
if [ "$OS" = windows ]; then
  CHRONO_LIBS=("$CHRONO"/bin/*.dll)
  [ -f "${CHRONO_LIBS[0]}" ] || CHRONO_LIBS=("$CHRONO"/bin/Release/*.dll)
  [ -f "${CHRONO_LIBS[0]}" ] || die "no Chrono DLLs in $CHRONO/bin"
else
  CHRONO_LIBS=("$CHRONO"/lib/*."$LIBEXT"*)
fi
N_CHRONO=0
for f in "${CHRONO_LIBS[@]}"; do
  [ -f "$f" ] || continue
  case "$(basename "$f" | tr '[:upper:]' '[:lower:]')" in *gtest*|*gmock*) continue ;; esac
  place_lib "$f" chrono >/dev/null
  N_CHRONO=$((N_CHRONO+1))
done
[ "$N_CHRONO" -gt 0 ] || die "no Chrono libraries in $CHRONO/lib"

# ---- GPL gates ---------------------------------------------------------------------------------------------
# scripts/collect_licenses.py refuses GPL libraries (FORBIDDEN), GPL / nonfree FFmpeg builds and Rust crates whose SPDX
# expression is not on its allowlist. The one documented exception is the GCC runtime of Linux packages (libstdc++, libgcc_s,
# libgomp, libgfortran, libatomic: GPL-3.0 with the GCC Runtime Library Exception 3.1; libquadmath: LGPL-2.1+): it is
# accepted by name there, only with the three texts of licenses/gcc-runtime, and noted in THIRD_PARTY_NOTICES.md.
# ---- GPL gate: MoorDyn ---------------------------------------------------------------------------------------
# SEA-Stack's mooring module links MoorDyn, which is GPLv3. Chrono::FSI-TDPF builds only SEA-Stack's core, infrastructure,
# hydro and hydro_io libraries, and the Chrono build scripts pass -DSEASTACK_ENABLE_MOORING=OFF as well. Refuse a package in
# which MoorDyn could have got in anyway: a CMake cache that enables it, a MoorDyn library, or its C API in a library.
if [ -f "$CHRONO/CMakeCache.txt" ] && grep -Eqi '^SEASTACK_ENABLE_MOORING(:[A-Z]+)?=(ON|TRUE|YES|Y|1)$' "$CHRONO/CMakeCache.txt"; then
  die "SEASTACK_ENABLE_MOORING is ON in $CHRONO/CMakeCache.txt: MoorDyn is GPLv3 and must not be shipped"
elif [ ! -f "$CHRONO/CMakeCache.txt" ]; then
  echo "== MoorDyn gate: $CHRONO has no CMakeCache.txt (fetched / installed Chrono): checking file names and symbols only"
fi
for f in "$LIBDIR"/*/*; do
  [ -f "$f" ] || continue
  case "$(basename "$f" | tr '[:upper:]' '[:lower:]')" in
    *moordyn*) die "$f: MoorDyn is GPLv3 and must not be shipped" ;;
  esac
done
for f in "$LIBDIR"/chrono/*; do
  [ -f "$f" ] || continue
  if grep -aqE 'MoorDyn_(Create|Init)' "$f"; then die "$f contains MoorDyn (GPLv3): build Chrono with SEASTACK_ENABLE_MOORING=OFF"; fi
done

# ---- non-system dependencies ------------------------------------------------------------------------

# system libraries that are not bundled (the C library, graphics / windowing stack, fontconfig / freetype)
SKIP_NAMES='ld-linux[^/]*|libc|libm|libdl|libpthread|librt|libutil|libresolv|libnsl|libGL|libGLX|libGLdispatch|libEGL|libOpenGL|libvulkan|libX[^/]*|libxcb[^/]*|libwayland[^/]*|libxkbcommon[^/]*|libdrm|libgbm|libudev|libasound|libdbus-1|libfontconfig|libfreetype'

# ldd of the executables and libraries with every package folder on the search path
linux_ldpath() {
  local p="" d
  for d in "$LIBDIR"/*/; do [ -d "$d" ] && p="$p:${d%/}"; done
  for d in ${EXTRA[@]+"${EXTRA[@]}"}; do [ -n "$d" ] && p="$p:$d"; done
  printf '%s' "${p#:}"
}

bundle_linux() {
  command -v patchelf >/dev/null || die "patchelf is required"
  local skip="/($SKIP_NAMES)\\.so"
  local changed=1 f dep base miss ldpath
  while [ "$changed" = 1 ]; do
    changed=0
    ldpath="$(linux_ldpath)"
    for f in "${ALL_EXES[@]}" ${LBM_EXES[@]+"${LBM_EXES[@]}"} $(list_libs); do
      [ -f "$f" ] && [ ! -L "$f" ] || continue
      is_elf "$f" || continue
      while read -r dep; do
        [ -n "$dep" ] || continue
        case "$dep" in "$LIBDIR"/*) continue ;; esac
        echo "$dep" | grep -Eq "$skip" && continue
        base="$(basename "$dep")"
        if ! have_lib "$base"; then place_lib "$dep" >/dev/null; changed=1; echo "   + $base"; fi
      done < <(LD_LIBRARY_PATH="$ldpath" ldd "$f" 2>/dev/null | awk '/=> \// {print $3}')
      # Libraries copied out of the Cantera conda environment (libsundials_sunlinsollapack*, ...) lose the $ORIGIN
      # RUNPATH that pointed at it, so their own dependencies (liblapack.so.3, libblas.so.3, libgfortran ...) show up
      # as "not found". Resolve those from the conda lib directory.
      if [ -n "$CT_CONDA_LIB" ] && [ -d "$CT_CONDA_LIB" ]; then
        while read -r miss; do
          [ -n "$miss" ] || continue
          echo "$miss" | grep -Eq "$skip" && continue
          if [ -e "$CT_CONDA_LIB/$miss" ] && ! have_lib "$miss"; then
            place_lib "$CT_CONDA_LIB/$miss" cantera >/dev/null; changed=1; echo "   + $miss (Cantera)"
          fi
        done < <(LD_LIBRARY_PATH="$ldpath" ldd "$f" 2>/dev/null | awk '/=> not found/ {print $1}')
      fi
    done
  done
  # oneMKL loads its kernels (libmkl_avx2.so, libmkl_def.so ...) with dlopen
  # (skip only the big pieces Chrono never loads - GPU/SYCL, ILP64, cluster (scalapack/blacs/cdft), static - which add
  #  several GB that blow the runner's disk and the archive size; the threading layers stay, they are small)
  local d n
  for d in ${EXTRA[@]+"${EXTRA[@]}"}; do
    [ -n "$d" ] || continue
    n=0
    for f in "$d"/libmkl_*.so*; do
      [ -e "$f" ] || continue
      case "$(basename "$f")" in
        *sycl*|*ilp64*|*scalapack*|*blacs*|*cdft*|*.a) continue ;;
      esac
      mkdir -p "$LIBDIR/mkl"; cp -L "$f" "$LIBDIR/mkl/" && n=$((n+1))
      printf '%s\t%s\n' "$LIBDIR/mkl/$(basename "$f")" "$f" >> "$MANIFEST"
    done
    [ "$n" -gt 0 ] && echo "   + oneMKL kernels from $d ($n files)"
  done
  # relative RUNPATHs: executables $ORIGIN/lib/<folder>..., libraries $ORIGIN (own folder) then the other folders
  local folders sub rp
  folders="$(lib_folders)"
  rp=""
  for sub in $folders; do rp="$rp:\$ORIGIN/lib/$sub"; done
  for f in "${ALL_EXES[@]}"; do patchelf --set-rpath "${rp#:}" "$f"; done
  for f in $(list_libs); do
    # skip anything that is not an ELF binary (linker scripts, text files) - patchelf rejects them
    is_elf "$f" || { echo "   (skip non-ELF: $(basename "$f"))"; continue; }
    sub="$(basename "$(dirname "$f")")"
    rp="\$ORIGIN"
    for d in $folders; do [ "$d" = "$sub" ] || rp="$rp:\$ORIGIN/../$d"; done
    patchelf --set-rpath "$rp" "$f"
  done
  # the omp-lbm helper in lib/lbm: the library folders next to its own
  rp=""
  for sub in $folders; do rp="$rp:\$ORIGIN/../$sub"; done
  for f in ${LBM_EXES[@]+"${LBM_EXES[@]}"}; do patchelf --set-rpath "${rp#:}" "$f"; done
}

# macOS: every file's rpaths are removed and replaced by the relative ones, ids and dependencies become @rpath/<name>
macos_set_rpaths() { # <file> <executable|library>
  local f="$1" rp sub own
  while read -r rp; do install_name_tool -delete_rpath "$rp" "$f"; done < <(otool -l "$f" | awk '/LC_RPATH/{r=1} r&&/path /{print $2; r=0}')
  if [ "$2" = library ]; then
    own="$(basename "$(dirname "$f")")"
    # a third-party library built without header padding may have no room for six rpaths: that is not fatal, dyld also
    # searches the rpaths of the executable that loaded it (macos_check_deps verifies exactly that)
    install_name_tool -add_rpath "@loader_path" "$f" 2>/dev/null || echo "   (no room for rpaths in $(basename "$f"): the executables' rpaths serve it)"
    for sub in $(lib_folders); do
      [ "$sub" = "$own" ] || install_name_tool -add_rpath "@loader_path/../$sub" "$f" 2>/dev/null || true
    done
  elif [ "$2" = helper ]; then
    # helper binary in lib/<tool>: only add @rpath search entries when it actually links @rpath/ libraries
    # (omp-lbm on macOS links only system frameworks / /usr/lib and has no -headerpad_max_install_names)
    if otool -L "$f" | tail -n +2 | awk '{print $1}' | grep -q '^@rpath/'; then
      for sub in $(lib_folders); do install_name_tool -add_rpath "@executable_path/../$sub" "$f"; done
    fi
  else
    # the app's executable sits in <package>/OpenMultiPhysics.app/Contents/MacOS
    local base="@executable_path/lib"
    [ "$f" = "$GUI" ] && base="@executable_path/../../../lib"
    for sub in $(lib_folders); do install_name_tool -add_rpath "$base/$sub" "$f"; done
  fi
}
# macos_check_deps <file>: every dependency must be a system library or resolve through the file's own rpaths (for a
# library also through those of the executable that loads it, which is how dyld searches)
macos_check_deps() {
  local f="$1" fdir rp dep base found bad=0 e edir rps="" out
  fdir="$(dirname "$f")"
  echo "   checking $(basename "$f")" >&2
  out="$(otool -l "$f" | awk '/LC_RPATH/{r=1} r&&/path /{print $2; r=0}')" || true
  for rp in $out; do
    rp="${rp//@executable_path/$fdir}"; rp="${rp//@loader_path/$fdir}"
    rps="$rps $rp"
  done
  case "$f" in "$LIBDIR"/*)
    for e in ${CLI_EXES[@]+"${CLI_EXES[0]}"} "$GUI"; do
      edir="$(dirname "$e")"
      out="$(otool -l "$e" | awk '/LC_RPATH/{r=1} r&&/path /{print $2; r=0}')" || true
      for rp in $out; do rps="$rps ${rp//@executable_path/$edir}"; done
    done ;;
  esac
  out="$(otool -L "$f" | tail -n +2 | awk '{print $1}')" || true
  for dep in $out; do
    case "$dep" in
      /usr/lib/*|/System/*) ;;
      @rpath/*)
        base="${dep#@rpath/}"; found=0
        for rp in $rps; do if [ -e "$rp/$base" ]; then found=1; break; fi; done
        if [ "$found" != 1 ]; then echo "   unresolved: $(basename "$f") -> $dep" >&2; bad=1; fi ;;
      *) echo "   not relocatable: $(basename "$f") -> $dep" >&2; bad=1 ;;
    esac
  done
  return $bad
}

bundle_macos() {
  local queue=() seen=" " f dep base src d dest
  while read -r f; do queue+=("$f"); done < <(list_libs)
  queue+=("${ALL_EXES[@]}" ${LBM_EXES[@]+"${LBM_EXES[@]}"})
  while [ ${#queue[@]} -gt 0 ]; do
    f="${queue[0]}"; queue=("${queue[@]:1}")
    case "$seen" in *" $f "*) continue ;; esac; seen="$seen$f "
    while read -r dep; do
      case "$dep" in /usr/lib/*|/System/*) continue ;; esac
      base="$(basename "$dep")"
      have_lib "$base" && continue
      # conda libraries are built against their own libc++; the system one is ABI compatible, do not ship a second
      case "$base" in libc++.1.dylib|libc++abi.1.dylib) continue ;; esac
      src="$dep"
      case "$dep" in @*)  # @rpath / @loader_path sibling of a copied library: find the original
        src=""
        for d in ${EXTRA[@]+"${EXTRA[@]}"} $(brew --prefix 2>/dev/null)/lib $(brew --prefix 2>/dev/null)/opt/*/lib ${CT_CONDA_LIB:+"$CT_CONDA_LIB"} "$CHRONO/lib"; do
          [ -n "$d" ] && [ -e "$d/$base" ] && { src="$d/$base"; break; }
        done
        [ -n "$src" ] || continue ;;
      esac
      dest="$(place_lib "$src")"; queue+=("$dest"); echo "   + $base"
    done < <(otool -L "$f" | tail -n +2 | awk '{print $1}')
  done
  # ids -> @rpath/<name>, absolute dependencies -> @rpath/<name>, rpaths -> relative ones
  while read -r f; do install_name_tool -id "@rpath/$(basename "$f")" "$f"; done < <(list_libs)
  for f in "${ALL_EXES[@]}" ${LBM_EXES[@]+"${LBM_EXES[@]}"} $(list_libs); do
    while read -r dep; do
      case "$dep" in
        /usr/lib/*|/System/*) continue ;;
        */libc++.1.dylib|*/libc++abi.1.dylib) install_name_tool -change "$dep" "/usr/lib/$(basename "$dep")" "$f"; continue ;;
        @rpath/*) continue ;;
      esac
      install_name_tool -change "$dep" "@rpath/$(basename "$dep")" "$f"
    done < <(otool -L "$f" | tail -n +2 | awk '{print $1}')
  done
  for f in "${ALL_EXES[@]}"; do macos_set_rpaths "$f" executable; done
  for f in ${LBM_EXES[@]+"${LBM_EXES[@]}"}; do macos_set_rpaths "$f" helper; done
  while read -r f; do macos_set_rpaths "$f" library; done < <(list_libs)
  # the .app: Info.plist and the icon (.icns from the 1024 px PNG)
  mkdir -p "$APP/Contents/Resources"
  cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>OpenMultiPhysics</string>
  <key>CFBundleDisplayName</key><string>OpenMultiPhysics</string>
  <key>CFBundleIdentifier</key><string>org.openmultiphysics.OpenMultiPhysics</string>
  <key>CFBundleExecutable</key><string>omp</string>
  <key>CFBundleIconFile</key><string>OpenMultiPhysics</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleShortVersionString</key><string>$BASE_VER</string>
  <key>CFBundleVersion</key><string>$BASE_VER</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
</dict>
</plist>
PLIST
  local iconset="$ROOT/dist/OpenMultiPhysics.iconset" s
  rm -rf "$iconset"; mkdir -p "$iconset"
  for s in 16 32 128 256 512; do
    sips -z $s $s "$ROOT/assets/icon-1024.png" --out "$iconset/icon_${s}x${s}.png" >/dev/null
    sips -z $((s*2)) $((s*2)) "$ROOT/assets/icon-1024.png" --out "$iconset/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns -o "$APP/Contents/Resources/OpenMultiPhysics.icns" "$iconset" || die "iconutil failed"
  rm -rf "$iconset"
  # install_name_tool invalidated the signatures; Apple Silicon refuses unsigned code, so sign again (ad hoc)
  for f in $(list_libs) ${CLI_EXES[@]+"${CLI_EXES[@]}"} ${LBM_EXES[@]+"${LBM_EXES[@]}"} "$GUI"; do
    codesign --force --sign - "$f" >/dev/null 2>&1 || die "codesign failed for $f"
  done
  codesign --force --sign - "$APP" >/dev/null 2>&1 || die "codesign failed for $APP"
  echo "== checking that every dependency resolves inside the package"
  local bad=0
  for f in "${ALL_EXES[@]}" ${LBM_EXES[@]+"${LBM_EXES[@]}"} $(list_libs); do macos_check_deps "$f" || bad=1; done
  [ "$bad" = 0 ] || die "the package has unresolved or non-relocatable dependencies (see above)"
}

# ---- Windows -------------------------------------------------------------------------------------------
SYS32=""
if [ "$OS" = windows ]; then
  SYS32="${SYSTEMROOT:-C:/Windows}"
  if command -v cygpath >/dev/null 2>&1; then SYS32="$(cygpath -u "$SYS32")"; fi
  SYS32="$SYS32/System32"
fi
# the MSVC / OpenMP runtimes are redistributables, not part of Windows: they have to be bundled
is_redist_dll() {
  case "$1" in vcruntime*|msvcp*|concrt*|vcomp*|vccorlib*|mfc*|atl1*) return 0 ;; esac
  return 1
}
# true for the DLLs every Windows 10+ has (the UCRT forwarders included), false for the redistributables
is_system_dll() {
  case "$1" in api-ms-win-*|ext-ms-win-*) return 0 ;; esac
  is_redist_dll "$1" && return 1
  [ -e "$SYS32/$1" ]
}
# dll_imports <file> regular|delay: lower-case names of the DLLs the file imports at load time / delay-loaded
dll_imports() {
  local w="$1"
  if command -v cygpath >/dev/null 2>&1; then w="$(cygpath -w "$1")"; fi
  dumpbin -nologo -dependents "$w" | tr -d '\r' | awk -v want="$2" '
    /Image has the following dependencies/ { m = "regular"; next }
    /Image has the following delay load dependencies/ { m = "delay"; next }
    /^[ \t]*Summary/ { m = ""; next }
    m == want && /^[ \t]+[^ \t]+\.[dD][lL][lL][ \t]*$/ { gsub(/[ \t]/, ""); print tolower($0) }'
}

bundle_windows() {
  command -v dumpbin >/dev/null 2>&1 || die "dumpbin not found (MSVC environment: ilammy/msvc-dev-cmd); it is needed to find and verify the DLL dependencies"
  # oneMKL / OpenCASCADE / vcpkg DLLs (oneMKL loads its layer DLLs by name at run time, so all of them are copied)
  local d f dep src n=0
  for d in ${EXTRA[@]+"${EXTRA[@]}"}; do
    [ -n "$d" ] && [ -d "$d" ] || continue
    for f in "$d"/*.dll; do
      [ -e "$f" ] || continue
      # not needed at run time and they import DLLs that are not shipped: oneMKL cluster / MPI layers, OpenCASCADE Draw test harness
      case "$(basename "$f" | tr 'A-Z' 'a-z')" in mkl_blacs*|mkl_scalapack*|mkl_cdft*|*draw*|tkdcaf*|tkqadraw*) continue ;; esac
      have_lib "$(basename "$f")" || place_lib "$f" other >/dev/null
    done
  done
  # MSVC and OpenMP runtimes (the DLLs are built with /MD)
  for dep in vcruntime140.dll vcruntime140_1.dll msvcp140.dll msvcp140_1.dll msvcp140_2.dll msvcp140_atomic_wait.dll msvcp140_codecvt_ids.dll concrt140.dll vcomp140.dll; do
    [ -f "$SYS32/$dep" ] && ! have_lib "$dep" && place_lib "$SYS32/$dep" other >/dev/null
  done
  # Follow the import tables (dumpbin) of every DLL: what is not bundled yet is taken from the Cantera conda environment
  # (cantera_shared.dll, fmt, yaml-cpp, SUNDIALS, HDF5, OpenBLAS ...), the extra folders or the Chrono bin folder.
  local queue=() seen=" "
  while read -r f; do queue+=("$f"); done < <(list_libs)
  while [ ${#queue[@]} -gt 0 ]; do
    f="${queue[0]}"; queue=("${queue[@]:1}")
    case "$seen" in *" $f "*) continue ;; esac; seen="$seen$f "
    while read -r dep; do
      [ -n "$dep" ] || continue
      is_system_dll "$dep" && continue
      have_lib "$dep" && continue
      src=""
      for d in ${CT_CONDA_LIB:+"$CT_CONDA_LIB"} ${EXTRA[@]+"${EXTRA[@]}"} "$CHRONO/bin" "$CHRONO/bin/Release"; do
        [ -n "$d" ] && [ -f "$d/$dep" ] && { src="$d/$dep"; break; }
      done
      [ -n "$src" ] || continue   # reported by the verification below
      queue+=("$(place_lib "$src")"); n=$((n+1)); echo "   + $dep ($(basename "$f"))"
    done < <(dll_imports "$f" regular)
  done
  echo "== $n dependent DLLs added by following the import tables"
  verify_windows
}

# Fails the build when the package could not start on a clean machine
verify_windows() {
  local bad=0 f dep names
  echo "== verifying DLL dependencies (dumpbin)"
  # 1. the executables: only Windows system DLLs may be imported at load time; every other DLL has to be delay-loaded,
  #    because nothing but the executable's own folder, the system folders and PATH is searched before main() runs
  for f in "${ALL_EXES[@]}"; do
    while read -r dep; do
      [ -n "$dep" ] || continue
      if is_redist_dll "$dep"; then
        echo "   $(basename "$f") imports $dep: the C runtime must be linked statically (.cargo/config.toml, no RUSTFLAGS override)" >&2; bad=1
      elif ! is_system_dll "$dep"; then
        echo "   $(basename "$f") imports $dep at load time: not a Windows system DLL, add it to the delay-load list (omp/build.rs)" >&2; bad=1
      fi
    done < <(dll_imports "$f" regular)
    while read -r dep; do
      [ -n "$dep" ] || continue
      have_lib "$dep" || { echo "   $(basename "$f") delay-loads $dep, which is not in lib/" >&2; bad=1; }
    done < <(dll_imports "$f" delay)
  done
  # 1b. oneMKL (wbm's Pardiso through mkl_rt): the single dynamic library loads its threading layer and kernels by name
  #     at run time, so no import table lists them; they must be bundled next to mkl_rt in lib/mkl
  if ls "$LIBDIR"/mkl/mkl_rt*.dll >/dev/null 2>&1; then
    for dep in libiomp5md.dll "mkl_core*.dll" "mkl_intel_thread*.dll" "mkl_def*.dll" "mkl_avx2*.dll"; do
      # shellcheck disable=SC2086
      ls "$LIBDIR"/mkl/$dep >/dev/null 2>&1 || { echo "   lib/mkl has mkl_rt but no $dep (loaded by mkl_rt at run time)" >&2; bad=1; }
    done
    for f in "${ALL_EXES[@]}"; do
      # omp-stream does not call wbm/MKL, so MSVC /OPT:REF strips the unused mkl_rt delay-load import
      case "$(basename "$f")" in omp-stream.exe) continue ;; esac
      # an executable that does not link the bridge (no delay-loaded DLL at all) has nothing to check
      dll_imports "$f" delay | grep -q . || continue
      dll_imports "$f" delay | grep -q '^mkl_rt' || { echo "   $(basename "$f") does not delay-load mkl_rt*.dll (omp/build.rs /DELAYLOAD)" >&2; bad=1; }
    done
  fi
  # 1c. the omp-lbm helper: dynamic C runtime (/MD, required by cubecl-llvm) + Windows system DLLs only
  #     (CUDA / Vulkan drivers are loaded dynamically; MSVC runtime DLLs come from lib/runtime via PATH)
  for f in ${LBM_EXES[@]+"${LBM_EXES[@]}"}; do
    while read -r dep; do
      [ -n "$dep" ] || continue
      if ! is_system_dll "$dep" && ! { is_redist_dll "$dep" && have_lib "$dep"; }; then
        echo "   $(basename "$f") imports $dep: omp-lbm may only import Windows system DLLs or bundled MSVC runtime DLLs" >&2; bad=1
      fi
    done < <(dll_imports "$f" regular)
    while read -r dep; do
      [ -n "$dep" ] || continue
      echo "   $(basename "$f") delay-loads $dep (none expected)" >&2; bad=1
    done < <(dll_imports "$f" delay)
  done
  # 1d. the FMU runtime: an importing tool loads it with the default DLL search order, so the bridge DLLs must be
  #     delay-loaded (omp-fmu/build.rs, omp-fmu/src/winload.rs puts the folder of the library on PATH first)
  if [ -f "$LIBDIR/fmu/omp_fmu.dll" ]; then
    dll_imports "$LIBDIR/fmu/omp_fmu.dll" delay | grep -q '^omp_chrono' \
      || { echo "   omp_fmu.dll does not delay-load omp_chrono.dll (omp-fmu/build.rs /DELAYLOAD): an FMU could not find it next to the library" >&2; bad=1; }
    dll_imports "$LIBDIR/fmu/omp_fmu.dll" regular | grep -q '^omp_chrono' \
      && { echo "   omp_fmu.dll imports omp_chrono.dll at load time (must be delay-loaded)" >&2; bad=1; }
  fi
  # 2. every bundled DLL: each import is a system DLL or in lib/ (which the PATH of omp::platform::init() covers)
  while read -r f; do
    while read -r dep; do
      [ -n "$dep" ] || continue
      is_system_dll "$dep" && continue
      have_lib "$dep" || { echo "   $(basename "$f") needs $dep, which is neither a system DLL nor bundled" >&2; bad=1; }
    done < <(dll_imports "$f" regular)
  done < <(list_libs)
  [ "$bad" = 0 ] || die "the Windows package is incomplete or its executables import DLLs they must not (see above)"
  echo "   ok"
}

case "$OS" in
  linux) bundle_linux ;;
  macos) bundle_macos ;;
  windows) bundle_windows ;;
esac

# ---- data, models, docs ---------------------------------------------------------------------------------
# Chrono::Vehicle needs data/vehicle (JSON specifications, meshes, terrains); the rest of the 1.1 GB
# data tree (sensor, robot, fsi, ...) is not used by OpenMultiPhysics. data/fonts (bitmaps of system fonts, used by
# Chrono's visualization modules) is not used either and not redistributed.
mkdir -p "$PKG/data"
DATA_SRC=""
if [ -d "$CHRONO/data/vehicle" ]; then
  DATA_SRC="$CHRONO/data"
elif [ -d "$CHRONO/share/chrono/data/vehicle" ]; then
  DATA_SRC="$CHRONO/share/chrono/data"
elif [ -d "$ROOT/chrono/data/vehicle" ]; then
  DATA_SRC="$ROOT/chrono/data"
fi

if [ -n "$DATA_SRC" ]; then
  cp -R "$DATA_SRC/vehicle" "$PKG/data/vehicle"
  rm -rf "$PKG/data/vehicle/cosim" "$PKG/data/vehicle/fmi" "$PKG/data/vehicle/joystick"
  [ -d "$DATA_SRC/colormaps" ] && cp -R "$DATA_SRC/colormaps" "$PKG/data/colormaps"
fi
# Chrono::FSI-TDPF: the hydrodynamic data file of the example hydro_sphere_regular_waves (a hydro_body resolves relative
# .h5 paths in the Chrono data folder); the other data sets of data/fsi-tdpf (100 MB) are not shipped
TDPF_DATA=""
for d in "$CHRONO/data" "$CHRONO/share/chrono/data" "$ROOT/chrono/data"; do
  if [ -f "$d/fsi-tdpf/sphere_5.0/sphere.h5" ]; then TDPF_DATA="$d/fsi-tdpf/sphere_5.0"; break; fi
done
if [ -n "$TDPF_DATA" ]; then
  mkdir -p "$PKG/data/fsi-tdpf"
  rm -rf "$PKG/data/fsi-tdpf/sphere_5.0"
  cp -R "$TDPF_DATA" "$PKG/data/fsi-tdpf/sphere_5.0"
  echo "== data/fsi-tdpf/sphere_5.0 from $TDPF_DATA"
elif [ "$REQUIRE_TDPF" = 1 ]; then
  die "no fsi-tdpf/sphere_5.0/sphere.h5 in the Chrono data folders, but OMP_REQUIRE_TDPF is set"
fi
# ffmpeg for the MP4 export of the animations: an LGPL build of the stand-alone program (see
# scripts/fetch_ffmpeg.sh), run as a separate process and found by the app in lib/ffmpeg. It has no shared libraries.
# Without it the GUI asks the user to install ffmpeg.
FF_DIR="${OMP_FFMPEG_DIR:-$ROOT/build/ffmpeg}"
if [ -f "$FF_DIR/ffmpeg$EXE" ]; then
  mkdir -p "$LIBDIR/ffmpeg"
  cp "$FF_DIR/ffmpeg$EXE" "$LIBDIR/ffmpeg/"
  chmod u+w,a+x "$LIBDIR/ffmpeg/ffmpeg$EXE"
  printf '%s\t%s\n' "$LIBDIR/ffmpeg/ffmpeg$EXE" "$FF_DIR/ffmpeg$EXE" >> "$MANIFEST"
  for n in SOURCE.txt LICENSE-BtbN.txt; do [ -f "$FF_DIR/$n" ] && cp "$FF_DIR/$n" "$LIBDIR/ffmpeg/$n"; done
  echo "== ffmpeg: $FF_DIR/ffmpeg$EXE"
elif [ -n "${OMP_REQUIRE_FFMPEG:-}" ] && [ "${OMP_REQUIRE_FFMPEG}" != 0 ]; then
  die "no ffmpeg in $FF_DIR (scripts/fetch_ffmpeg.sh), but OMP_REQUIRE_FFMPEG is set"
else
  echo "warning: no ffmpeg in $FF_DIR: MP4 export needs ffmpeg installed on the user's machine" >&2
fi
# Intel Open Image Denoise (optional offline denoiser of `omp-cli render --oidn`). Not part of the default package: users
# download it with `omp-cli oidn-install` (an opt-in download of the user). OMP_PACKAGE_OIDN=1 makes an "extras"
# package that carries it: the built omp-cli installs the pinned, SHA-256 checked release into a temporary settings folder
# (OMP_CONFIG_DIR) and the kept files are copied as lib/oidn/lib/ (the libraries find each other through ../lib) with the
# Apache-2.0 text and the notices of oneDNN / oneTBB as licenses/oidn/. lib/oidn is left alone by list_libs / lib_folders.
case "${OMP_PACKAGE_OIDN:-}" in
  ""|0|false|FALSE|off|OFF|no|NO) ;;
  *)
    OIDN_CFG="$(mktemp -d)"
    echo "== Intel Open Image Denoise (OMP_PACKAGE_OIDN)"
    OMP_CONFIG_DIR="$OIDN_CFG" "$TARGET/omp-cli$EXE" oidn-install || die "omp-cli oidn-install failed (OMP_PACKAGE_OIDN is set)"
    OIDN_SRC="$(find "$OIDN_CFG/oidn" -mindepth 1 -maxdepth 1 -type d | head -1)"
    [ -n "$OIDN_SRC" ] && [ -d "$OIDN_SRC/lib" ] && [ -d "$OIDN_SRC/licenses" ] || die "oidn-install left no lib/ and licenses/ folder in $OIDN_CFG"
    mkdir -p "$LIBDIR/oidn" "$PKG/licenses/oidn"
    cp -R "$OIDN_SRC/lib" "$LIBDIR/oidn/lib"
    cp -R "$OIDN_SRC/licenses/." "$PKG/licenses/oidn/"
    [ -n "$(ls "$PKG/licenses/oidn" 2>/dev/null)" ] || die "no OIDN license text was installed"
    rm -rf "$OIDN_CFG"
    ;;
esac
# Optional FabKit SimReady OpenUSD (.zip) asset packs (CC BY 4.0, scripts/fetch_fabkit.sh).
# Release builds ship these once as a separate platform-independent archive via
# `scripts/package_openusd_assets.sh` (OpenMultiPhysics-<version>-openusd-assets.zip) so they are
# not duplicated inside every platform package. Set OMP_BUNDLE_FABKIT=1 to embed them directly.
case "${OMP_BUNDLE_FABKIT:-}" in
  ""|0|false|FALSE|off|OFF|no|NO)
    echo "== assets/fabkit: shipped separately via scripts/package_openusd_assets.sh (set OMP_BUNDLE_FABKIT=1 to embed)"
    ;;
  *)
    FABKIT_DIR="${OMP_FABKIT_DIR:-$ROOT/assets/fabkit}"
    if [ -f "$FABKIT_DIR/manifest.json" ] && ls "$FABKIT_DIR"/*.zip >/dev/null 2>&1; then
      mkdir -p "$PKG/assets/fabkit"
      cp "$FABKIT_DIR/manifest.json" "$PKG/assets/fabkit/"
      cp "$FABKIT_DIR"/*.zip "$PKG/assets/fabkit/"
      FK_COUNT="$(ls "$PKG/assets/fabkit"/*.zip 2>/dev/null | wc -l | tr -d ' ')"
      echo "== assets/fabkit: $FK_COUNT OpenUSD archives from $FABKIT_DIR"
    else
      die "no FabKit OpenUSD assets in $FABKIT_DIR (run scripts/fetch_fabkit.sh), but OMP_BUNDLE_FABKIT is set"
    fi
    ;;
esac
# Cantera mechanism files (top-level *.yaml only), found by the app as <exe dir>/data/cantera
CT_DATA=""
for d in "$CT_DIR/share/cantera/data" "$CT_DIR/../share/cantera/data" "$ROOT/cantera/data"; do
  [ -d "$d" ] && { CT_DATA="$d"; break; }
done
if [ -n "$CT_DATA" ]; then
  mkdir -p "$PKG/data/cantera"
  cp "$CT_DATA"/*.yaml "$PKG/data/cantera/"
  echo "== data/cantera: $(ls "$PKG/data/cantera" | wc -l | tr -d ' ') mechanism files from $CT_DATA"
elif [ "$REQUIRE_CT" = 1 ]; then
  die "no Cantera mechanism files found (looked in $CT_DIR/share/cantera/data and $ROOT/cantera/data)"
fi
cp "$ROOT/assets/icon.png" "$PKG/data/icon.png"
cp "$ROOT/assets/logo-icon.svg" "$PKG/data/icon.svg"
mkdir -p "$PKG/models"
cp "$ROOT"/wbm/models/* "$PKG/models/" 2>/dev/null || true
# documentation: the READMEs, with their links rewritten to the flat names of the package
copy_doc() { # <source> <name in the package>
  [ -f "$1" ] || die "missing document $1"
  sed -e 's#](\(\.\./\)*omp/README\.md#](README-omp.md#g' -e 's#](\(\.\./\)*wbm/README\.md#](README-wbm.md#g' \
      -e 's#](\(\.\./\)*lbm/PROTOCOL\.md#](README-cfd-protocol.md#g' \
      -e 's#](\.\./README\.md#](README.md#g' -e 's#](omp/)#](README-omp.md)#g' -e 's#](wbm/)#](README-wbm.md)#g' \
      -e 's#](\.\./LICENSE-MIT)#](LICENSE-MIT)#g' \
      -e 's#](\.\./LICENSE-APACHE)#](LICENSE-APACHE)#g' -e 's#](\.\./THIRD_PARTY_NOTICES\.md#](THIRD_PARTY_NOTICES.md#g' \
      -e 's#](\.\./licenses#](licenses#g' "$1" > "$PKG/$2"
}
copy_doc README.md README.md
copy_doc omp/README.md README-omp.md
copy_doc wbm/README.md README-wbm.md
copy_doc lbm/PROTOCOL.md README-cfd-protocol.md
cp LICENSE-MIT LICENSE-APACHE NOTICE THIRD_PARTY_NOTICES.md "$PKG/"
if [ -f "$CHRONO/LICENSE-chrono" ]; then
  cp "$CHRONO/LICENSE-chrono" "$PKG/LICENSE-chrono"
elif [ -f "$CHRONO/LICENSE" ]; then
  cp "$CHRONO/LICENSE" "$PKG/LICENSE-chrono"
elif [ -f "$ROOT/chrono/LICENSE" ]; then
  cp "$ROOT/chrono/LICENSE" "$PKG/LICENSE-chrono"
fi

# ---- licenses of everything in the package ------------------------------------------------------------------
PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -n "$PY" ] || die "python >= 3.8 is required to collect the license files"
LIC_ARGS=(--pkg "$PKG" --manifest "$MANIFEST" --os "$OS")
case "${OMP_REQUIRE_LICENSES:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) LIC_ARGS+=(--strict) ;; esac
"$PY" -I "$ROOT/scripts/collect_licenses.py" "${LIC_ARGS[@]}"
rm -f "$MANIFEST"
if [ "$OS" = macos ]; then
  # the app bundle carries the notices too (it is signed again because its contents changed)
  cp -R "$PKG/LICENSE-MIT" "$PKG/LICENSE-APACHE" "$PKG/NOTICE" "$PKG/THIRD_PARTY_NOTICES.md" "$PKG/licenses" "$APP/Contents/Resources/"
  codesign --force --sign - "$APP" >/dev/null 2>&1 || die "codesign failed for $APP"
fi

# ---- launchers --------------------------------------------------------------------------------------------
if [ "$OS" = linux ]; then
  # In place the launcher finds omp next to itself (%k = location of this file); install-desktop.sh writes a copy with
  # absolute paths into ~/.local/share/applications for the application menu. GNOME asks to "Allow Launching" once.
  cat > "$PKG/OpenMultiPhysics.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=OpenMultiPhysics
GenericName=Multiphysics system builder
Comment=Multibody, multiphysics and acoustics models (Project Chrono, WBM, Cantera)
Exec=sh -c 'exec "$(dirname "$(readlink -f "$1")")/omp"' sh %k
Icon=OpenMultiPhysics
Terminal=false
Categories=Science;Engineering;Physics;
StartupWMClass=OpenMultiPhysics
DESKTOP
  chmod +x "$PKG/OpenMultiPhysics.desktop"
  mkdir -p "$PKG/data/linux"
  cat > "$PKG/data/linux/install-desktop.sh" <<'INSTALL'
#!/bin/sh
# Adds OpenMultiPhysics to the application menu of the current user (no root needed): installs the icon and a launcher
# that points at this package. Run it again after moving the package folder. Remove: delete the two files below.
set -e
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
mkdir -p "$DATA/applications" "$DATA/icons/hicolor/scalable/apps" "$DATA/icons/hicolor/512x512/apps"
cp "$HERE/data/icon.svg" "$DATA/icons/hicolor/scalable/apps/OpenMultiPhysics.svg"
cp "$HERE/data/icon.png" "$DATA/icons/hicolor/512x512/apps/OpenMultiPhysics.png"
sed -e "s|^Exec=.*|Exec=\"$HERE/omp\"|" "$HERE/OpenMultiPhysics.desktop" > "$DATA/applications/OpenMultiPhysics.desktop"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$DATA/applications" || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t "$DATA/icons/hicolor" || true
echo "installed $DATA/applications/OpenMultiPhysics.desktop"
INSTALL
  chmod +x "$PKG/data/linux/install-desktop.sh"
fi

case "$OS" in
  macos) START="Open OpenMultiPhysics.app for the GUI (double-click; the first time use right-click > Open, or run
  xattr -dr com.apple.quarantine <this folder>
once, because the app is not notarized). Do not move the app out of this folder: it finds lib/ and data/ next to
itself. ./omp-cli (try: omp-cli list) is the command line tool." ;;
  windows) START="Run omp.exe for the GUI or omp-cli.exe (try: omp-cli list)." ;;
  *) START="Run ./omp for the GUI or ./omp-cli (try: omp-cli list). data/linux/install-desktop.sh adds OpenMultiPhysics to the
application menu (OpenMultiPhysics.desktop also starts it from the file manager)." ;;
esac
cat > "$PKG/RUN.txt" <<EOF
OpenMultiPhysics $VERSION ($OS $ARCH), portable build.

$START
./omp-mcp$EXE is the MCP server for Claude Desktop / Claude Code / Cursor (see README-omp.md, "AI assistant and MCP").
Nothing needs to be installed. Keep the folders next to the programs:
  lib/     shared libraries, one folder per library (omp, chrono, cantera, mkl, occt, runtime), and lbm/: the
           omp-lbm helper program of the fluid dynamics (CFD) components (CubeCL GPU compute via Vulkan, Metal,
           DirectX 12, or CUDA when an NVIDIA driver is present)
  data/    Chrono vehicle data, Cantera mechanisms (data/cantera), icon
  models/  example models

Optional OpenUSD SimReady assets: download OpenMultiPhysics-$VERSION-openusd-assets.zip from the
release page and extract it directly into this folder (creates assets/fabkit/) or point OMP_FABKIT_DIR at it.

Documentation: README.md, README-omp.md (user manual), README-wbm.md; in the application: ? > Documentation.

Licenses: OpenMultiPhysics is under the MIT License (LICENSE-MIT) or the Apache License 2.0 (LICENSE-APACHE),
at your option. The bundled libraries keep their own licenses
(THIRD_PARTY_NOTICES.md, licenses/). Keep these files with any copy you pass on.
EOF

# ---- smoke test: the packaged CLI has to start with only the bundled libraries -------------------------------------
echo "== smoke test"
# a minimal environment: no library search path variables, on Windows only the system folders on PATH, so that
# everything has to come from the package
if [ "$OS" = windows ]; then
  WINDIR_U="$SYS32/.."
  SMOKE_ENV=(env -i "SYSTEMROOT=${SYSTEMROOT:-C:\\Windows}" "PATH=$SYS32:$WINDIR_U" "TEMP=${TEMP:-C:\\Windows\\Temp}" "TMP=${TEMP:-C:\\Windows\\Temp}")
else
  SMOKE_ENV=(env -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH -u DYLD_FALLBACK_LIBRARY_PATH -u OMP_CHRONO_DATA -u OMP_CANTERA_DATA)
fi
smoke() { ( cd "$PKG" && "${SMOKE_ENV[@]}" "./omp-cli$EXE" "$@" 2>&1 ); }
# capture the full output first: piping straight into `head` closes the pipe early and the CLI panics on EPIPE
SMOKE_RC=0
SMOKE_OUT=$(smoke list) || SMOKE_RC=$?
printf '%s\n' "$SMOKE_OUT" | head -5 || true
smoke_fail() {
  echo "smoke test FAILED: omp-cli $1 exited with $2 (128+n = killed by signal n; 132 = SIGILL, 139 = SIGSEGV)" >&2
  echo "-- cpu: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null || uname -m)" >&2
  if [ "$OS" = linux ]; then
    echo "-- cpu flags: $(grep -m1 '^flags' /proc/cpuinfo | grep -o -w -E 'avx|avx2|avx512f|fma|bmi2' | tr '\n' ' ')" >&2
    echo "-- unresolved libraries:" >&2
    ( cd "$PKG" && env -u LD_LIBRARY_PATH ldd ./omp-cli lib/omp/libomp_chrono.so lib/omp/libomp_cantera.so 2>&1 | grep -i "not found" ) >&2 || echo "   (none)" >&2
    echo "-- kernel log:" >&2
    { dmesg 2>/dev/null || sudo -n dmesg 2>/dev/null; } | tail -5 >&2 || true
  fi
  exit "$2"
}
[ "$SMOKE_RC" -eq 0 ] || smoke_fail list "$SMOKE_RC"
# versions and data folders of the loaded libraries; with OMP_REQUIRE_CANTERA / OMP_REQUIRE_LBM they must be present
INFO_ARGS=(info); [ "$REQUIRE_CT" = 1 ] && INFO_ARGS+=(--require-cantera); [ "$REQUIRE_LBM" = 1 ] && INFO_ARGS+=(--require-lbm)
SMOKE_RC=0
SMOKE_OUT=$(smoke "${INFO_ARGS[@]}") || SMOKE_RC=$?
printf '%s\n' "$SMOKE_OUT"
[ "$SMOKE_RC" -eq 0 ] || smoke_fail "${INFO_ARGS[*]}" "$SMOKE_RC"
if [ "$REQUIRE_CT" = 1 ]; then
  printf '%s\n' "$SMOKE_OUT" | grep -q '^Cantera [0-9]' || die "omp-cli info does not report a Cantera version"
fi
# Chrono::FSI-TDPF with its HDF5 libraries: the hydro_body example runs from the package alone (the Chrono data folder and
# the HDF5 runtime come from the package; a bridge without the module reports that a Chrono build with FSI-TDPF is needed)
if ls "$LIBDIR"/chrono/*fsitdpf* >/dev/null 2>&1; then
  SMOKE_RC=0
  SMOKE_OUT=$(smoke run hydro_sphere_regular_waves) || SMOKE_RC=$?
  printf '%s\n' "$SMOKE_OUT" | tail -8
  [ "$SMOKE_RC" -eq 0 ] || smoke_fail "run hydro_sphere_regular_waves" "$SMOKE_RC"
  printf '%s\n' "$SMOKE_OUT" | grep -q 'ERROR:' && die "the example hydro_sphere_regular_waves failed in the package (Chrono::FSI-TDPF / HDF5)"
elif [ "$REQUIRE_TDPF" = 1 ]; then
  die "the package has no Chrono_fsitdpf library (lib/chrono), but OMP_REQUIRE_TDPF is set: the prebuilt Chrono package was built without Chrono::FSI-TDPF"
else
  echo "warning: the package has no Chrono::FSI-TDPF: hydro_body components cannot run" >&2
fi
# the omp-lbm helper starts with only the bundled libraries and answers HELLO proto=3 / DEVICES (DEVICES 0 without
# a GPU / software adapter is valid here; CI runs --selftest separately)
if [ "$OS" = windows ]; then
  LBM_SMOKE_ENV=(env -i "SYSTEMROOT=${SYSTEMROOT:-C:\\Windows}" "PATH=$LIBDIR/runtime:$SYS32:$WINDIR_U" "TEMP=${TEMP:-C:\\Windows\\Temp}" "TMP=${TEMP:-C:\\Windows\\Temp}")
else
  LBM_SMOKE_ENV=("${SMOKE_ENV[@]}")
fi
for f in ${LBM_EXES[@]+"${LBM_EXES[@]}"}; do
  SMOKE_RC=0
  SMOKE_OUT=$(printf 'HELLO\nDEVICES\nQUIT\n' | ( cd "$PKG" && "${LBM_SMOKE_ENV[@]}" "$f" 2>&1 )) || SMOKE_RC=$?
  printf '%s\n' "$SMOKE_OUT" | grep -E '^@@OMP (HELLO|DEVICE)' || true
  [ "$SMOKE_RC" -eq 0 ] || { printf '%s\n' "$SMOKE_OUT" | tail -20 >&2; die "$(basename "$f") exited with $SMOKE_RC"; }
  printf '%s\n' "$SMOKE_OUT" | grep -qE '^@@OMP HELLO proto=3( |$)' || die "$(basename "$f") does not answer HELLO proto=3"
  printf '%s\n' "$SMOKE_OUT" | grep -q '^@@OMP DEVICES [0-9]' || die "$(basename "$f") does not answer DEVICES"
done
if [ "$OS" = linux ]; then
  echo "== checking that every library resolves inside the package"
  BAD=0
  for f in "${ALL_EXES[@]}" ${LBM_EXES[@]+"${LBM_EXES[@]}"} $(list_libs); do
    is_elf "$f" || continue
    miss="$(cd "$PKG" && env -u LD_LIBRARY_PATH ldd "$f" 2>/dev/null | awk '/=> not found/ {print $1}' | grep -Ev "^($SKIP_NAMES)\\.so" || true)"
    [ -z "$miss" ] || { echo "   $(basename "$f"): $(echo "$miss" | tr '\n' ' ')not found" >&2; BAD=1; }
  done
  [ "$BAD" = 0 ] || die "unresolved libraries in the package (see above)"
fi

# ---- archive ----------------------------------------------------------------------------------------------
echo "== package size: $(du -sh "$PKG" | cut -f1)"
echo "== archive"
cd "$ROOT/dist"
if [ "$OS" = windows ]; then
  if command -v 7z >/dev/null 2>&1; then
    7z a -tzip -mx=6 "$NAME.zip" "$NAME" >/dev/null
  elif [ -x "/c/Program Files/7-Zip/7z.exe" ]; then
    "/c/Program Files/7-Zip/7z.exe" a -tzip -mx=6 "$NAME.zip" "$NAME" >/dev/null
  else
    powershell -NoProfile -Command "Compress-Archive -Path '$NAME' -DestinationPath '$NAME.zip' -Force"
  fi
  ARCHIVE="$NAME.zip"
else
  if command -v pigz >/dev/null 2>&1; then
    tar -cf - "$NAME" | pigz -6 > "$NAME.tar.gz"
  else
    tar -czf "$NAME.tar.gz" "$NAME"
  fi
  ARCHIVE="$NAME.tar.gz"
fi
echo "== done: $ROOT/dist/$ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
