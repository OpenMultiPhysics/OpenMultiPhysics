#!/usr/bin/env bash
# Assembles a portable OpenMultiPhysics package from a finished release build:
#
#   OpenMultiPhysics-<version>-<os>-<arch>/
#     omp, omp-cli, omp-mcp   executables (.exe on Windows)
#     lib/                    Project Chrono, the C bridge and every non-system dependency
#                             (Windows: the DLLs sit next to the executables)
#     data/                   Chrono data needed at run time (vehicle models and terrains, colormaps)
#     models/, README.md, LICENSE-chrono
#
# and archives it (zip on Windows, tar.gz elsewhere) into dist/.
#
# Run after `scripts/build_chrono.sh` and `cargo build --release -p omp --bins`.
# Optional environment:
#   OMP_VERSION          version string (default: version of the omp crate + short commit)
#   OMP_EXTRA_LIB_DIRS   ':'-separated extra directories searched for DLLs / shared libraries
#                        (Windows: vcpkg bin dir; Linux: oneMKL lib dir)
#   OMP_CANTERA_DIR      Cantera prefix (default build/cantera). The prebuilt conda-forge flavour
#                        (scripts/fetch_cantera.sh) links shared fmt / yaml-cpp / SUNDIALS / HDF5 / BLAS libraries,
#                        which are bundled from there (Linux: ldd, macOS: otool, Windows: dumpbin).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TARGET="${CARGO_TARGET_DIR:-$ROOT/target}/release"
CHRONO="${OMP_CHRONO_DIR:-$ROOT/build/chrono}"
CT_DIR="${OMP_CANTERA_DIR:-$ROOT/build/cantera}"

case "$(uname -s)" in
  Linux*)  OS=linux;   EXE="";     LIBEXT=so ;;
  Darwin*) OS=macos;   EXE="";     LIBEXT=dylib ;;
  MINGW*|MSYS*|CYGWIN*) OS=windows; EXE=".exe"; LIBEXT=dll ;;
  *) echo "unsupported OS" >&2; exit 1 ;;
esac
ARCH="$(uname -m)"
case "$ARCH" in x86_64|AMD64) ARCH=x86_64 ;; arm64|aarch64) ARCH=$([ "$OS" = macos ] && echo arm64 || echo aarch64) ;; esac

CRATE_VER="$(sed -n 's/^version *= *"\(.*\)"/\1/p' omp/Cargo.toml | head -1)"
VERSION="${OMP_VERSION:-$CRATE_VER-$(git rev-parse --short HEAD 2>/dev/null || echo local)}"
NAME="OpenMultiPhysics-$VERSION-$OS-$ARCH"
PKG="$ROOT/dist/$NAME"
rm -rf "$PKG"
mkdir -p "$PKG" "$ROOT/dist"

# ---- executables ---------------------------------------------------------------------------
for b in omp omp-cli omp-mcp; do
  [ -f "$TARGET/$b$EXE" ] || { echo "missing $TARGET/$b$EXE (cargo build --release -p omp --bins)" >&2; exit 1; }
  cp "$TARGET/$b$EXE" "$PKG/"
done

# ---- the C bridge (newest build output of the omp crate) -----------------------------------------
BRIDGE_LIB="$(find "$TARGET/build" \( -name "libomp_chrono.$LIBEXT" -o -name "omp_chrono.dll" \) -print0 2>/dev/null \
  | xargs -0 ls -t 2>/dev/null | head -1)"
[ -n "$BRIDGE_LIB" ] || { echo "omp_chrono shared library not found under $TARGET/build" >&2; exit 1; }
echo "== bridge: $BRIDGE_LIB"

if [ "$OS" = windows ]; then LIBDIR="$PKG"; else LIBDIR="$PKG/lib"; mkdir -p "$LIBDIR"; fi
cp "$BRIDGE_LIB" "$LIBDIR/"
# Cantera bridge (separate library: Cantera's static archive is linked into it; stub without Cantera). Its shared
# dependencies (prebuilt flavour) are bundled below with the other non-system libraries.
CT_LIB="$(find "$TARGET/build" \( -name "libomp_cantera.$LIBEXT" -o -name "omp_cantera.dll" \) -print0 2>/dev/null \
  | xargs -0 ls -t 2>/dev/null | head -1)"
if [ -n "$CT_LIB" ]; then echo "== cantera bridge: $CT_LIB"; cp "$CT_LIB" "$LIBDIR/"; fi

# ---- Chrono shared libraries -----------------------------------------------------------------------
if [ "$OS" = windows ]; then
  cp "$CHRONO"/bin/*.dll "$LIBDIR/" 2>/dev/null || cp "$CHRONO"/bin/Release/*.dll "$LIBDIR/"
else
  cp -a "$CHRONO"/lib/*."$LIBEXT"* "$LIBDIR/" 2>/dev/null || true
  cp -a "$CHRONO"/lib/*.$LIBEXT.* "$LIBDIR/" 2>/dev/null || true
fi

# ---- non-system dependencies ------------------------------------------------------------------------
IFS=':' read -r -a EXTRA <<< "${OMP_EXTRA_LIB_DIRS:-}"
# prebuilt Cantera = a conda environment: its shared libraries are searched last (macOS) / by the library's own
# RUNPATH (Linux, set by CMake for the build tree) / by dumpbin (Windows)
CT_CONDA_LIB=""
if [ -d "$CT_DIR/conda-meta" ]; then
  if [ "$OS" = windows ]; then CT_CONDA_LIB="$CT_DIR/Library/bin"; else CT_CONDA_LIB="$CT_DIR/lib"; fi
fi

bundle_linux() {
  command -v patchelf >/dev/null || { echo "patchelf is required" >&2; exit 1; }
  local skip='/(ld-linux[^/]*|libc|libm|libdl|libpthread|librt|libutil|libresolv|libnsl|libGL|libGLX|libGLdispatch|libEGL|libOpenGL|libvulkan|libX[^/]*|libxcb[^/]*|libwayland[^/]*|libxkbcommon[^/]*|libdrm|libgbm|libudev|libasound|libdbus-1|libfontconfig|libfreetype)\.so'
  local ldpath="$LIBDIR"; for d in ${EXTRA[@]+"${EXTRA[@]}"}; do [ -n "$d" ] && ldpath="$ldpath:$d"; done
  local changed=1
  while [ "$changed" = 1 ]; do
    changed=0
    for f in "$PKG/omp" "$PKG/omp-cli" "$PKG/omp-mcp" "$LIBDIR"/*.so*; do
      [ -f "$f" ] && [ ! -L "$f" ] || continue
      while read -r dep; do
        [ -n "$dep" ] || continue
        echo "$dep" | grep -Eq "$skip" && continue
        base="$(basename "$dep")"
        if [ ! -e "$LIBDIR/$base" ]; then cp -L "$dep" "$LIBDIR/$base"; changed=1; echo "   + $base"; fi
      done < <(LD_LIBRARY_PATH="$ldpath" ldd "$f" 2>/dev/null | awk '/=> \// {print $3}')
      # Libraries copied out of the Cantera conda environment (libsundials_sunlinsollapack*, ...) lose the $ORIGIN
      # RUNPATH that pointed at it, so their own dependencies (liblapack.so.3, libblas.so.3, libgfortran ...) show up
      # as "not found". Resolve those from the conda lib directory.
      if [ -n "$CT_CONDA_LIB" ] && [ -d "$CT_CONDA_LIB" ]; then
        while read -r miss; do
          [ -n "$miss" ] || continue
          echo "$miss" | grep -Eq "$skip" && continue
          if [ -e "$CT_CONDA_LIB/$miss" ] && [ ! -e "$LIBDIR/$miss" ]; then
            cp -L "$CT_CONDA_LIB/$miss" "$LIBDIR/$miss"; changed=1; echo "   + $miss (Cantera)"
          fi
        done < <(LD_LIBRARY_PATH="$ldpath" ldd "$f" 2>/dev/null | awk '/=> not found/ {print $1}')
      fi
    done
  done
  # oneMKL loads its kernels (libmkl_avx2.so, libmkl_def.so ...) with dlopen
  # (skip only the big pieces Chrono never loads - GPU/SYCL, ILP64, cluster (scalapack/blacs/cdft), static - which add
  #  several GB that blow the runner's disk and the archive size; the threading layers stay, they are small)
  for d in ${EXTRA[@]+"${EXTRA[@]}"}; do
    [ -n "$d" ] || continue
    n=0
    for f in "$d"/libmkl_*.so*; do
      [ -e "$f" ] || continue
      case "$(basename "$f")" in
        *sycl*|*ilp64*|*scalapack*|*blacs*|*cdft*|*.a) continue ;;
      esac
      cp -L "$f" "$LIBDIR/" && n=$((n+1))
    done
    [ "$n" -gt 0 ] && echo "   + oneMKL kernels from $d ($n files)"
  done
  for f in "$LIBDIR"/*.so*; do
    [ -L "$f" ] && continue
    # skip anything that is not an ELF binary (linker scripts, text files) - patchelf rejects them
    if [ "$(head -c4 "$f" | od -An -tx1 | tr -d ' \n')" != "7f454c46" ]; then echo "   (skip non-ELF: $(basename "$f"))"; continue; fi
    patchelf --set-rpath '$ORIGIN' "$f"
  done
  # relative rpath for the executables (build.rs also adds it; this covers older builds)
  for b in omp omp-cli omp-mcp; do patchelf --set-rpath '$ORIGIN/lib' "$PKG/$b"; done
}

bundle_macos() {
  local queue=("$PKG/omp" "$PKG/omp-cli" "$PKG/omp-mcp" "$LIBDIR"/*."$LIBEXT")
  local seen=" " f dep base src d
  while [ ${#queue[@]} -gt 0 ]; do
    f="${queue[0]}"; queue=("${queue[@]:1}")
    case "$seen" in *" $f "*) continue ;; esac; seen="$seen$f "
    while read -r dep; do
      case "$dep" in /usr/lib/*|/System/*) continue ;; esac
      base="$(basename "$dep")"
      [ -e "$LIBDIR/$base" ] && continue
      # conda libraries are built against their own libc++; the system one is ABI compatible, do not ship a second
      case "$base" in libc++.1.dylib|libc++abi.1.dylib) continue ;; esac
      src="$dep"
      case "$dep" in @*)  # @rpath / @loader_path sibling of a copied library: find the original
        src=""
        for d in ${EXTRA[@]+"${EXTRA[@]}"} $(brew --prefix 2>/dev/null)/lib $(brew --prefix 2>/dev/null)/opt/*/lib ${CT_CONDA_LIB:+"$CT_CONDA_LIB"}; do
          [ -n "$d" ] && [ -e "$d/$base" ] && { src="$d/$base"; break; }
        done
        [ -n "$src" ] || continue ;;
      esac
      cp -L "$src" "$LIBDIR/$base"; chmod u+w "$LIBDIR/$base"; queue+=("$LIBDIR/$base"); echo "   + $base"
    done < <(otool -L "$f" | tail -n +2 | awk '{print $1}')
  done
  # libraries referencing others by absolute path -> @rpath, ids -> @rpath/<name>, rpath -> @loader_path
  for f in "$LIBDIR"/*."$LIBEXT"; do
    [ -L "$f" ] && continue
    install_name_tool -id "@rpath/$(basename "$f")" "$f"
  done
  for f in "$PKG/omp" "$PKG/omp-cli" "$PKG/omp-mcp" "$LIBDIR"/*."$LIBEXT"; do
    [ -L "$f" ] && continue
    while read -r dep; do
      case "$dep" in
        /usr/lib/*|/System/*) continue ;;
        */libc++.1.dylib|*/libc++abi.1.dylib) install_name_tool -change "$dep" "/usr/lib/$(basename "$dep")" "$f"; continue ;;
        @rpath/*) continue ;;
      esac
      install_name_tool -change "$dep" "@rpath/$(basename "$dep")" "$f"
    done < <(otool -L "$f" | tail -n +2 | awk '{print $1}')
    # drop absolute build-tree rpaths
    while read -r rp; do
      case "$rp" in /*) install_name_tool -delete_rpath "$rp" "$f" 2>/dev/null || true ;; esac
    done < <(otool -l "$f" | awk '/LC_RPATH/{r=1} r&&/path /{print $2; r=0}')
    case "$f" in
      "$PKG"/omp|"$PKG"/omp-cli|"$PKG"/omp-mcp) install_name_tool -add_rpath "@executable_path/lib" "$f" 2>/dev/null || true ;;
      *) install_name_tool -add_rpath "@loader_path" "$f" 2>/dev/null || true ;;
    esac
    codesign --force --sign - "$f" >/dev/null 2>&1 || true
  done
}

bundle_windows() {
  # vcpkg / OpenCASCADE / MKL DLLs
  for d in ${EXTRA[@]+"${EXTRA[@]}"}; do
    [ -n "$d" ] && [ -d "$d" ] && cp -u "$d"/*.dll "$LIBDIR/" 2>/dev/null || true
  done
  # prebuilt Cantera (conda-forge): cantera_shared.dll and the DLLs it needs (fmt, yaml-cpp, SUNDIALS, HDF5, OpenBLAS, ...),
  # found by following the import tables with dumpbin (MSVC environment) through the conda environment's Library/bin
  if [ -n "$CT_CONDA_LIB" ] && [ -d "$CT_CONDA_LIB" ]; then
    if command -v dumpbin >/dev/null 2>&1; then
      local queue=("$LIBDIR/omp_cantera.dll") f dep n=0
      while [ ${#queue[@]} -gt 0 ]; do
        f="${queue[0]}"; queue=("${queue[@]:1}")
        [ -f "$f" ] || continue
        while read -r dep; do
          [ -n "$dep" ] || continue
          if [ -f "$CT_CONDA_LIB/$dep" ] && [ ! -e "$LIBDIR/$dep" ]; then
            cp "$CT_CONDA_LIB/$dep" "$LIBDIR/$dep"; queue+=("$LIBDIR/$dep"); n=$((n+1)); echo "   + $dep (Cantera)"
          fi
        done < <(dumpbin -nologo -dependents "$(cygpath -w "$f" 2>/dev/null || echo "$f")" 2>/dev/null | tr -d '\r' | awk '/\.[dD][lL][lL]$/ {print $1}')
      done
      [ "$n" -gt 0 ] || echo "   (no Cantera DLLs found to bundle)"
    else
      echo "   dumpbin not found: copying every DLL of $CT_CONDA_LIB"
      cp -u "$CT_CONDA_LIB"/*.dll "$LIBDIR/" 2>/dev/null || true
    fi
  fi
  # MSVC and OpenMP runtimes (the DLLs are built with /MD)
  local sys="${SYSTEMROOT:-C:/Windows}/System32"
  if command -v cygpath >/dev/null 2>&1; then sys="$(cygpath -u "$sys")"; fi
  for r in vcruntime140.dll vcruntime140_1.dll msvcp140.dll msvcp140_1.dll msvcp140_2.dll concrt140.dll vcomp140.dll; do
    [ -f "$sys/$r" ] && cp -u "$sys/$r" "$LIBDIR/" || true
  done
}

case "$OS" in
  linux) bundle_linux ;;
  macos) bundle_macos ;;
  windows) bundle_windows ;;
esac

# ---- data, models, docs ---------------------------------------------------------------------------------
# Chrono::Vehicle needs data/vehicle (JSON specifications, meshes, terrains); the rest of the 1.1 GB
# data tree (sensor, robot, fsi, ...) is not used by OpenMultiPhysics.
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
  [ -d "$DATA_SRC/fonts" ] && cp -R "$DATA_SRC/fonts" "$PKG/data/fonts"
fi
# Cantera mechanism files (top-level *.yaml only), found by the app as <exe dir>/cantera-data
CT_DATA=""
for d in "$CT_DIR/share/cantera/data" "$CT_DIR/../share/cantera/data" "$ROOT/cantera/data"; do
  [ -d "$d" ] && { CT_DATA="$d"; break; }
done
if [ -n "$CT_DATA" ]; then
  mkdir -p "$PKG/cantera-data"
  cp "$CT_DATA"/*.yaml "$PKG/cantera-data/"
  echo "== cantera-data: $(ls "$PKG/cantera-data" | wc -l | tr -d ' ') mechanism files from $CT_DATA"
fi
mkdir -p "$PKG/models"
cp "$ROOT"/wbm/models/* "$PKG/models/" 2>/dev/null || true
cp README.md "$PKG/README.md"
cp omp/README.md "$PKG/README-omp.md"
cp wbm/README.md "$PKG/README-wbm.md"
if [ -f "$CHRONO/LICENSE-chrono" ]; then
  cp "$CHRONO/LICENSE-chrono" "$PKG/LICENSE-chrono"
elif [ -f "$CHRONO/LICENSE" ]; then
  cp "$CHRONO/LICENSE" "$PKG/LICENSE-chrono"
elif [ -f "$ROOT/chrono/LICENSE" ]; then
  cp "$ROOT/chrono/LICENSE" "$PKG/LICENSE-chrono"
fi
cat > "$PKG/RUN.txt" <<EOF
OpenMultiPhysics $VERSION ($OS $ARCH), portable build.

Run ./omp$EXE for the GUI or ./omp-cli$EXE (try: omp-cli list). ./omp-mcp$EXE is the MCP server for
Claude Desktop / Claude Code / Cursor (see README-omp.md, "AI assistant and MCP"). Nothing needs to be installed;
keep the lib/ and data/ folders next to the executables.
EOF

# ---- smoke test: the packaged CLI has to start with only the bundled libraries -------------------------------------
echo "== smoke test"
# capture the full output first: piping straight into `head` closes the pipe early and the CLI panics on EPIPE
SMOKE_RC=0
SMOKE_OUT=$( cd "$PKG" && env -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH -u OMP_CHRONO_DATA ./omp-cli$EXE list 2>&1 ) || SMOKE_RC=$?
printf '%s\n' "$SMOKE_OUT" | head -5 || true
if [ "$SMOKE_RC" -ne 0 ]; then
  echo "smoke test FAILED: omp-cli exited with $SMOKE_RC (128+n = killed by signal n; 132 = SIGILL, 139 = SIGSEGV)" >&2
  echo "-- cpu: $(grep -m1 'model name' /proc/cpuinfo 2>/dev/null || uname -m)" >&2
  if [ "$OS" = linux ]; then
    echo "-- cpu flags: $(grep -m1 '^flags' /proc/cpuinfo | grep -o -w -E 'avx|avx2|avx512f|fma|bmi2' | tr '\n' ' ')" >&2
    echo "-- unresolved libraries:" >&2
    ( cd "$PKG" && env -u LD_LIBRARY_PATH ldd ./omp-cli lib/libomp_chrono.so 2>&1 | grep -i "not found" ) >&2 || echo "   (none)" >&2
    echo "-- kernel log:" >&2
    { dmesg 2>/dev/null || sudo -n dmesg 2>/dev/null; } | tail -5 >&2 || true
  fi
  exit "$SMOKE_RC"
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
