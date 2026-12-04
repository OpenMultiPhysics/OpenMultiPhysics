#!/usr/bin/env bash
# Assembles a portable OpenMultiPhysics package from a finished release build:
#
#   OpenMultiPhysics-<version>-<os>-<arch>/
#     omp, omp-cli, omp-mcp   executables (.exe on Windows). macOS: OpenMultiPhysics.app (the GUI, so Finder does not
#                             open a Terminal; Contents/MacOS/omp) next to omp-cli and omp-mcp. Linux: also
#                             OpenMultiPhysics.desktop (launcher; data/linux/install-desktop.sh adds it to the menu)
#     lib/                    every bundled shared library, one folder per library / function:
#       omp/                    the C bridges (libomp_chrono, libomp_cantera)
#       chrono/                 Project Chrono
#       cantera/                Cantera and its dependencies (fmt, yaml-cpp, SUNDIALS, HDF5, BLAS / LAPACK)
#       mkl/                    Intel oneMKL (Linux / Windows) with its Intel runtime libraries
#       occt/                   OpenCASCADE (CAD import) and its third-party libraries
#       runtime/                C++ / OpenMP runtimes (Linux: also the OpenCL ICD loader) and everything else
#       fluidx3d/               the FluidX3D helper executables omp-fluidx3d-{2d,2d-thermal,3d,3d-thermal} (CFD,
#                               omp/cfd/PROTOCOL.md; scripts/build_fluidx3d.sh); no libraries
#     data/                   Chrono data needed at run time (vehicle/, colormaps/), cantera/ (mechanisms),
#                             icon.png
#     models/, README.md, README-*.md, RUN.txt
#     LICENSE (OpenMultiPhysics, MIT), THIRD_PARTY_NOTICES.md, LICENSE-chrono, LICENSE-fluidx3d.md
#     licenses/               license texts of every bundled component, library and Rust crate, INVENTORY.txt
#                             (scripts/collect_licenses.py; needs python and cargo)
#     source/fluidx3d/        OpenMultiPhysics' alterations of FluidX3D (the license requires them with the binaries)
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
#   FluidX3D helpers (lib/fluidx3d): Linux RUNPATH $ORIGIN/../<each folder>, macOS @executable_path/../<each folder>,
#            Windows static C runtime and only system DLLs, OpenCL.dll (installed with the GPU / OpenCL driver)
#            delay-loaded. OpenCL drivers / ICDs are never bundled.
#
# Run after `scripts/fetch_chrono.sh` (or build_chrono.sh) and `cargo build --release -p omp --bins` (same environment
# variables as the build, because the build output of the right omp build is looked up with scripts/bridge_dir.sh).
# Optional environment:
#   OMP_VERSION          version string (default: as the app shows it, see omp/build.rs; rolling builds add the short commit)
#   OMP_EXTRA_LIB_DIRS   ':'-separated extra directories searched for DLLs / shared libraries
#                        (Windows: oneMKL and OpenCASCADE bin dirs; Linux: oneMKL lib dir)
#   OMP_CANTERA_DIR      Cantera prefix (default build/cantera). The prebuilt conda-forge flavour
#                        (scripts/fetch_cantera.sh) links shared fmt / yaml-cpp / SUNDIALS / HDF5 / BLAS libraries,
#                        which are bundled from there (Linux: ldd, macOS: otool, Windows: dumpbin).
#   OMP_REQUIRE_CANTERA  1 (release builds): the package must contain a working Cantera; without it (stub bridge library,
#                        missing dependency, `omp-cli info --require-cantera` failing) the script stops with an error
#   OMP_FLUIDX3D_BIN     directory of the FluidX3D helpers (default build/fluidx3d/bin, scripts/build_fluidx3d.sh)
#   OMP_REQUIRE_FLUIDX3D 1 (release builds): the package must contain the FluidX3D helpers; without it a missing
#                        helper only gives a warning (the package then has no CFD)
#   OMP_REQUIRE_LICENSES 1 (release builds): every bundled library must come with a license text; without it a missing
#                        text only gives a warning. GPL libraries are always an error.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TARGET="${CARGO_TARGET_DIR:-$ROOT/target}/release"
CHRONO="${OMP_CHRONO_DIR:-$ROOT/build/chrono}"
CT_DIR="${OMP_CANTERA_DIR:-$ROOT/build/cantera}"
REQUIRE_CT=0
case "${OMP_REQUIRE_CANTERA:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) REQUIRE_CT=1 ;; esac
FX_BIN="${OMP_FLUIDX3D_BIN:-$ROOT/build/fluidx3d/bin}"
REQUIRE_FX=0
case "${OMP_REQUIRE_FLUIDX3D:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) REQUIRE_FX=1 ;; esac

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
# the GUI: macOS inside the app bundle, elsewhere next to the console tools
APP="$PKG/OpenMultiPhysics.app"
if [ "$OS" = macos ]; then GUI="$APP/Contents/MacOS/omp"; else GUI="$PKG/omp$EXE"; fi
mkdir -p "$(dirname "$GUI")"
for b in omp omp-cli omp-mcp; do
  [ -f "$TARGET/$b$EXE" ] || die "missing $TARGET/$b$EXE (cargo build --release -p omp --bins)"
done
cp "$TARGET/omp$EXE" "$GUI"
cp "$TARGET/omp-cli$EXE" "$TARGET/omp-mcp$EXE" "$PKG/"
CLI_EXES=("$PKG/omp-cli$EXE" "$PKG/omp-mcp$EXE")
ALL_EXES=("$GUI" "${CLI_EXES[@]}")

# ---- FluidX3D helpers (CFD) ----------------------------------------------------------------
FX_VARIANTS=(2d 2d-thermal 3d 3d-thermal)
FX_EXES=()
FX_HAVE=0
FX_MISSING=""
for v in "${FX_VARIANTS[@]}"; do [ -f "$FX_BIN/omp-fluidx3d-$v$EXE" ] || FX_MISSING="$FX_MISSING omp-fluidx3d-$v$EXE"; done
if [ -z "$FX_MISSING" ]; then
  mkdir -p "$LIBDIR/fluidx3d"
  for v in "${FX_VARIANTS[@]}"; do
    cp "$FX_BIN/omp-fluidx3d-$v$EXE" "$LIBDIR/fluidx3d/"
    chmod u+w,a+x "$LIBDIR/fluidx3d/omp-fluidx3d-$v$EXE"
    FX_EXES+=("$LIBDIR/fluidx3d/omp-fluidx3d-$v$EXE")
  done
  FX_HAVE=1
  echo "== FluidX3D helpers: ${FX_VARIANTS[*]} from $FX_BIN"
elif [ "$REQUIRE_FX" = 1 ]; then
  die "FluidX3D helpers missing in $FX_BIN:$FX_MISSING (scripts/build_fluidx3d.sh), but OMP_REQUIRE_FLUIDX3D is set"
else
  echo "warning: FluidX3D helpers missing in $FX_BIN:$FX_MISSING (scripts/build_fluidx3d.sh): the package has no CFD" >&2
fi

# ---- which library goes where ----------------------------------------------------------------
# sub_for <file name> <origin: chrono | cantera | other>  ->  folder below lib/
sub_for() {
  local n
  n="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  case "$n" in
    libomp_chrono*|libomp_cantera*|omp_chrono.*|omp_cantera.*) echo omp; return ;;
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
# place_lib <source file> [origin]: copy a library into the right folder; prints the destination
place_lib() {
  local base sub
  base="$(basename "$1")"
  sub="$(sub_for "$base" "${2:-$(origin_of "$1")}")"
  mkdir -p "$LIBDIR/$sub"
  cp -L "$1" "$LIBDIR/$sub/$base"
  chmod u+w "$LIBDIR/$sub/$base"
  printf '%s\t%s\n' "$LIBDIR/$sub/$base" "$1" >> "$MANIFEST"
  printf '%s' "$LIBDIR/$sub/$base"
}
# have_lib <file name>: a library of that name is already somewhere below lib/
have_lib() {
  local d
  for d in "$LIBDIR"/*/; do [ -e "${d}$1" ] && return 0; done
  return 1
}
# list_libs: every real (non-symlink) library file below lib/
list_libs() {
  find "$LIBDIR" -type f \( -name '*.so' -o -name '*.so.*' -o -name '*.dylib' -o -name '*.dll' \) | sort
}
# lib_folders: the folders below lib/ that exist and hold libraries (not lib/fluidx3d, which holds executables)
lib_folders() {
  local d
  for d in "$LIBDIR"/*/; do if [ -d "$d" ] && [ "$(basename "$d")" != fluidx3d ] && [ "$(basename "$d")" != ffmpeg ]; then basename "$d"; fi; done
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

# ---- Chrono shared libraries -----------------------------------------------------------------------
mkdir -p "$LIBDIR/chrono"
if [ "$OS" = windows ]; then
  cp "$CHRONO"/bin/*.dll "$LIBDIR/chrono/" 2>/dev/null || cp "$CHRONO"/bin/Release/*.dll "$LIBDIR/chrono/" || die "no Chrono DLLs in $CHRONO/bin"
else
  cp -a "$CHRONO"/lib/*."$LIBEXT"* "$LIBDIR/chrono/" 2>/dev/null || true
  cp -a "$CHRONO"/lib/*.$LIBEXT.* "$LIBDIR/chrono/" 2>/dev/null || true
fi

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
  # The OpenCL ICD loader of the FluidX3D helpers is the distribution's (its license comes with that package). Take it
  # before the extra folders are on the search path: oneAPI's compiler lib folder holds a loader of its own.
  for f in ${FX_EXES[@]+"${FX_EXES[@]}"}; do
    dep="$(env -u LD_LIBRARY_PATH ldd "$f" 2>/dev/null | awk '$1 ~ /^libOpenCL\.so/ && $3 ~ /^\// {p = $3} END {print p}')"
    [ -n "$dep" ] || continue
    base="$(basename "$dep")"
    if ! have_lib "$base"; then place_lib "$dep" >/dev/null; echo "   + $base ($dep)"; fi
  done
  while [ "$changed" = 1 ]; do
    changed=0
    ldpath="$(linux_ldpath)"
    for f in "${ALL_EXES[@]}" ${FX_EXES[@]+"${FX_EXES[@]}"} $(list_libs); do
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
  # the FluidX3D helpers in lib/fluidx3d: the library folders next to their own
  rp=""
  for sub in $folders; do rp="$rp:\$ORIGIN/../$sub"; done
  for f in ${FX_EXES[@]+"${FX_EXES[@]}"}; do patchelf --set-rpath "${rp#:}" "$f"; done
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
    # a FluidX3D helper in lib/fluidx3d
    for sub in $(lib_folders); do install_name_tool -add_rpath "@executable_path/../$sub" "$f"; done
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
    for e in "${CLI_EXES[0]}" "$GUI"; do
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
  queue+=("${ALL_EXES[@]}" ${FX_EXES[@]+"${FX_EXES[@]}"})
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
  for f in "${ALL_EXES[@]}" ${FX_EXES[@]+"${FX_EXES[@]}"} $(list_libs); do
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
  for f in ${FX_EXES[@]+"${FX_EXES[@]}"}; do macos_set_rpaths "$f" helper; done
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
    sips -z $s $s "$ROOT/omp/assets/icon-1024.png" --out "$iconset/icon_${s}x${s}.png" >/dev/null
    sips -z $((s*2)) $((s*2)) "$ROOT/omp/assets/icon-1024.png" --out "$iconset/icon_${s}x${s}@2x.png" >/dev/null
  done
  iconutil -c icns -o "$APP/Contents/Resources/OpenMultiPhysics.icns" "$iconset" || die "iconutil failed"
  rm -rf "$iconset"
  # install_name_tool invalidated the signatures; Apple Silicon refuses unsigned code, so sign again (ad hoc)
  for f in $(list_libs) "${CLI_EXES[@]}" ${FX_EXES[@]+"${FX_EXES[@]}"} "$GUI"; do
    codesign --force --sign - "$f" >/dev/null 2>&1 || die "codesign failed for $f"
  done
  codesign --force --sign - "$APP" >/dev/null 2>&1 || die "codesign failed for $APP"
  echo "== checking that every dependency resolves inside the package"
  local bad=0
  for f in "${ALL_EXES[@]}" ${FX_EXES[@]+"${FX_EXES[@]}"} $(list_libs); do macos_check_deps "$f" || bad=1; done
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
      dll_imports "$f" delay | grep -q '^mkl_rt' || { echo "   $(basename "$f") does not delay-load mkl_rt*.dll (omp/build.rs /DELAYLOAD)" >&2; bad=1; }
    done
  fi
  # 1c. the FluidX3D helpers: static C runtime, only system DLLs at load time, OpenCL.dll (part of the GPU / OpenCL
  #     driver, not bundled) delay-loaded so that a machine without OpenCL still gets HELLO / DEVICES = 0
  for f in ${FX_EXES[@]+"${FX_EXES[@]}"}; do
    while read -r dep; do
      [ -n "$dep" ] || continue
      if [ "$dep" = opencl.dll ]; then
        echo "   $(basename "$f") imports OpenCL.dll at load time: it must be delay-loaded (omp/cfd/CMakeLists.txt)" >&2; bad=1
      elif is_redist_dll "$dep" || ! is_system_dll "$dep"; then
        echo "   $(basename "$f") imports $dep: a FluidX3D helper may only import Windows system DLLs" >&2; bad=1
      fi
    done < <(dll_imports "$f" regular)
    while read -r dep; do
      [ -n "$dep" ] || continue
      [ "$dep" = opencl.dll ] || { echo "   $(basename "$f") delay-loads $dep (only OpenCL.dll expected)" >&2; bad=1; }
    done < <(dll_imports "$f" delay)
  done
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
cp "$ROOT/omp/assets/icon.png" "$PKG/data/icon.png"
mkdir -p "$PKG/models"
cp "$ROOT"/wbm/models/* "$PKG/models/" 2>/dev/null || true
# documentation: the READMEs, with their links rewritten to the flat names of the package
copy_doc() { # <source> <name in the package>
  [ -f "$1" ] || die "missing document $1"
  sed -e 's#](\(\.\./\)*omp/README\.md#](README-omp.md#g' -e 's#](\(\.\./\)*wbm/README\.md#](README-wbm.md#g' \
      -e 's#](\(\.\./\)*omp/cfd/PROTOCOL\.md#](README-cfd-protocol.md#g' -e 's#](cfd/PROTOCOL\.md#](README-cfd-protocol.md#g' \
      -e 's#](\.\./README\.md#](README.md#g' -e 's#](omp/)#](README-omp.md)#g' -e 's#](wbm/)#](README-wbm.md)#g' \
      -e 's#](\.\./LICENSE)#](LICENSE)#g' -e 's#](\.\./THIRD_PARTY_NOTICES\.md#](THIRD_PARTY_NOTICES.md#g' \
      -e 's#](\.\./licenses#](licenses#g' "$1" > "$PKG/$2"
}
copy_doc README.md README.md
copy_doc omp/README.md README-omp.md
copy_doc wbm/README.md README-wbm.md
copy_doc omp/cfd/PROTOCOL.md README-cfd-protocol.md
cp LICENSE THIRD_PARTY_NOTICES.md "$PKG/"
if [ -f "$CHRONO/LICENSE-chrono" ]; then
  cp "$CHRONO/LICENSE-chrono" "$PKG/LICENSE-chrono"
elif [ -f "$CHRONO/LICENSE" ]; then
  cp "$CHRONO/LICENSE" "$PKG/LICENSE-chrono"
elif [ -f "$ROOT/chrono/LICENSE" ]; then
  cp "$ROOT/chrono/LICENSE" "$PKG/LICENSE-chrono"
fi
# FluidX3D: its license text unchanged (clause 7), after a note that marks the helpers as an altered version (clause 1)
# and says where their source is (clause 5)
if [ "$FX_HAVE" = 1 ]; then
  [ -f "$ROOT/fluidx3d/LICENSE.md" ] || die "fluidx3d/LICENSE.md not found (git submodule update --init fluidx3d)"
  FX_VER="$(sed -n 's/.*FluidX3D Version \([0-9.]*\).*/\1/p' "$ROOT/fluidx3d/src/info.cpp" | head -1)"
  FX_COMMIT="$(git -C "$ROOT/fluidx3d" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  {
    cat <<EOF
# FluidX3D

The programs \`lib/fluidx3d/omp-fluidx3d-*\` of this package are an **altered version** of
[FluidX3D](https://github.com/ProjectPhysX/FluidX3D) v${FX_VER:-?} (commit $FX_COMMIT), Copyright (c) Dr. Moritz Lehmann.
They are not the original FluidX3D software. Alterations: FluidX3D's \`main.cpp\` and \`setup.cpp\` are replaced by the
OpenMultiPhysics helper \`omp/cfd/omp_fluidx3d.cpp\` (it drives FluidX3D over pipes, protocol \`omp/cfd/PROTOCOL.md\`),
and \`src/defines.hpp\` is generated per variant (build configuration, \`omp/cfd/CMakeLists.txt\`). The complete source
of these programs is in the OpenMultiPhysics source repository: \`omp/cfd/\` and the git submodule \`fluidx3d/\`.

FluidX3D may only be used under the terms of its license below; among them: no commercial use and no military use.
If you publish scientific work that uses FluidX3D, cite the articles listed at
https://github.com/ProjectPhysX/FluidX3D#references.

## FluidX3D license

EOF
    cat "$ROOT/fluidx3d/LICENSE.md"
  } > "$PKG/LICENSE-fluidx3d.md"
  # the source of the alterations travels with the altered binaries (clause 5): our files and the files generated from
  # FluidX3D's (the rest of the source is the unmodified fluidx3d/ submodule at the commit named above)
  mkdir -p "$PKG/source/fluidx3d"
  cp "$ROOT/omp/cfd/CMakeLists.txt" "$ROOT/omp/cfd/omp_fluidx3d.cpp" "$ROOT/omp/cfd/omp_ibm.cl" "$ROOT/omp/cfd/PROTOCOL.md" \
     "$ROOT/fluidx3d/LICENSE.md" "$PKG/source/fluidx3d/"
  FX_BUILD="$(dirname "$FX_BIN")"
  if [ -d "$FX_BUILD/altered" ]; then
    cp -R "$FX_BUILD/altered" "$PKG/source/fluidx3d/altered"
    for v in "${FX_VARIANTS[@]}"; do
      d="$FX_BUILD/variants/omp-fluidx3d-$v/src/defines.hpp"
      [ -f "$d" ] && cp "$d" "$PKG/source/fluidx3d/altered/defines-$v.hpp"
    done
  elif [ "$REQUIRE_FX" = 1 ]; then
    die "altered FluidX3D sources not found in $FX_BUILD/altered (scripts/build_fluidx3d.sh)"
  fi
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
  cp -R "$PKG/LICENSE" "$PKG/THIRD_PARTY_NOTICES.md" "$PKG/licenses" "$APP/Contents/Resources/"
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
mkdir -p "$DATA/applications" "$DATA/icons/hicolor/512x512/apps"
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
  lib/     shared libraries, one folder per library (omp, chrono, cantera, mkl, occt, runtime), and fluidx3d/: the
           FluidX3D helper programs of the fluid dynamics (CFD) components (they need an OpenCL driver for the GPU, or
           an OpenCL CPU runtime; license: LICENSE-fluidx3d.md)
  data/    Chrono vehicle data, Cantera mechanisms (data/cantera), icon
  models/  example models

Documentation: README.md, README-omp.md (user manual), README-wbm.md; in the application: ? > Documentation.

Licenses: OpenMultiPhysics is under the MIT License (LICENSE). The bundled libraries keep their own licenses
(THIRD_PARTY_NOTICES.md, licenses/). Keep these files with any copy you pass on. The CFD helpers in lib/fluidx3d
may NOT be used commercially or for military purposes (LICENSE-fluidx3d.md); delete that folder to use the rest
of the package without these restrictions.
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
# versions and data folders of the loaded libraries; with OMP_REQUIRE_CANTERA the real Cantera must be inside
INFO_ARGS=(info); [ "$REQUIRE_CT" = 1 ] && INFO_ARGS+=(--require-cantera)
SMOKE_RC=0
SMOKE_OUT=$(smoke "${INFO_ARGS[@]}") || SMOKE_RC=$?
printf '%s\n' "$SMOKE_OUT"
[ "$SMOKE_RC" -eq 0 ] || smoke_fail "${INFO_ARGS[*]}" "$SMOKE_RC"
if [ "$REQUIRE_CT" = 1 ]; then
  printf '%s\n' "$SMOKE_OUT" | grep -q '^Cantera [0-9]' || die "omp-cli info does not report a Cantera version"
fi
# the FluidX3D helpers start with only the bundled libraries and answer HELLO / DEVICES (DEVICES 0 without an OpenCL
# driver is fine here; the CI runs a simulation with pocl separately, scripts/smoke_fluidx3d.py)
for f in ${FX_EXES[@]+"${FX_EXES[@]}"}; do
  SMOKE_RC=0
  SMOKE_OUT=$(printf 'HELLO\nDEVICES\nQUIT\n' | ( cd "$PKG" && "${SMOKE_ENV[@]}" "$f" 2>&1 )) || SMOKE_RC=$?
  printf '%s\n' "$SMOKE_OUT" | grep -E '^@@OMP (HELLO|DEVICE)' || true
  [ "$SMOKE_RC" -eq 0 ] || { printf '%s\n' "$SMOKE_OUT" | tail -20 >&2; die "$(basename "$f") exited with $SMOKE_RC"; }
  printf '%s\n' "$SMOKE_OUT" | grep -q '^@@OMP HELLO proto=2 ' || die "$(basename "$f") does not answer HELLO"
  printf '%s\n' "$SMOKE_OUT" | grep -q '^@@OMP DEVICES [0-9]' || die "$(basename "$f") does not answer DEVICES"
done
if [ "$OS" = linux ]; then
  echo "== checking that every library resolves inside the package"
  BAD=0
  for f in "${ALL_EXES[@]}" ${FX_EXES[@]+"${FX_EXES[@]}"} $(list_libs); do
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
  tar -czf "$NAME.tar.gz" "$NAME"
  ARCHIVE="$NAME.tar.gz"
fi
echo "== done: $ROOT/dist/$ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
