#!/usr/bin/env bash
# FROM-SOURCE alternative for local builds. CI does not compile Cantera: it downloads the prebuilt conda-forge
# package with scripts/fetch_cantera.sh (same prefix layout, default build/cantera).
#
# Builds the bundled Cantera sources (git submodule `cantera/`, chemical kinetics, thermodynamics,
# transport and equilibrium) into build/cantera, which the `omp` crate links against for its gas
# dynamics / combustion engine (cylinders, combustors, reactive ducts). Without it, OpenMultiPhysics
# still builds and uses its built-in ideal-gas thermodynamics (NASA-7 data of the common combustion
# species) and global one-step chemistry.
#
# Cantera is built with SCons (installed here into a private Python virtual environment), as a
# static library without the Python and Fortran interfaces (the legacy C interface is selected because
# the generated one needs doxygen; OpenMultiPhysics calls the C++ API from bridge/omp_cantera.cpp), with its bundled fmt, yaml-cpp,
# Eigen and SUNDIALS (git submodules of cantera/). It needs the Boost headers (header-only):
#   macOS:  brew install boost      Debian: sudo apt install libboost-dev
# or BOOST_ROOT=<dir containing boost/>; otherwise the headers are downloaded into build/deps.
#
# Requirements: python3 or python (>= 3.9), git, a C++17 compiler, curl + tar (Boost download only).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
SRC="$ROOT/cantera"
PREFIX="$BUILD/cantera"
DEPS="$BUILD/deps"
BOOST_VER="${OMP_BOOST_VERSION:-1.86.0}"
JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
mkdir -p "$DEPS"

# native (C:/...) paths for SCons when running under Git Bash / MSYS on Windows
native() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else printf '%s' "$1"; fi; }

[ -f "$SRC/SConstruct" ] || { echo "cantera/ is empty: git submodule update --init cantera" >&2; exit 1; }

echo "== Cantera submodules (fmt, yaml-cpp, Eigen, SUNDIALS)"
git -C "$SRC" submodule update --init --depth 1 ext/fmt ext/yaml-cpp ext/eigen ext/sundials

# ---- Boost headers ------------------------------------------------------------------------------
BOOST_INC="${BOOST_ROOT:-}"
if [ -z "$BOOST_INC" ]; then
  for d in "$(brew --prefix boost 2>/dev/null || true)/include" /usr/include /usr/local/include /opt/homebrew/include "$DEPS/boost_${BOOST_VER//./_}"; do
    [ -f "$d/boost/version.hpp" ] && { BOOST_INC="$d"; break; }
  done
fi
if [ -z "$BOOST_INC" ]; then
  echo "== fetching the Boost $BOOST_VER headers"
  B="boost_${BOOST_VER//./_}"
  ( cd "$DEPS" && curl -fsSL -o "$B.tar.bz2" "https://archives.boost.io/release/$BOOST_VER/source/$B.tar.bz2" \
      && tar -xjf "$B.tar.bz2" "$B/boost" && rm -f "$B.tar.bz2" )
  BOOST_INC="$DEPS/$B"
fi
echo "== Boost headers: $BOOST_INC"

# ---- SCons in a private virtual environment ----------------------------------------------------
# python3 on Linux / macOS, python on Windows runners (python3 there may be a Microsoft Store stub)
PYBIN=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then PYBIN="$c"; break; fi
done
[ -n "$PYBIN" ] || { echo "python >= 3.9 (python3 or python) is required to run SCons" >&2; exit 1; }
VENV="$DEPS/cantera-venv"
if [ ! -d "$VENV" ]; then
  echo "== creating a Python environment for SCons ($VENV)"
  "$PYBIN" -m venv "$VENV"
fi
if [ -x "$VENV/Scripts/python.exe" ]; then PY="$VENV/Scripts/python.exe"; else PY="$VENV/bin/python"; fi
"$PY" -m pip install -q --upgrade pip >/dev/null
"$PY" -m pip install -q "scons>=4.4" "ruamel.yaml>=0.17.21,<1" packaging >/dev/null

# ---- build and install --------------------------------------------------------------------------
OPTS=(
  prefix="$(native "$PREFIX")"
  boost_inc_dir="$(native "$BOOST_INC")"
  python_package=n f90_interface=n clib_legacy=y googletest=none doxygen_docs=n sphinx_docs=n
  system_fmt=n system_yamlcpp=n system_eigen=n system_sundials=n hdf_support=n system_blas_lapack=n
  optimize=y debug=n use_pch=n versioned_shared_library=n renamed_shared_libraries=n
  example_data=n layout=standard
)
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) OPTS+=(toolchain=msvc) ;;
  Linux) OPTS+=(cc_flags="-fPIC") ;;
esac
cd "$SRC"
echo "== building Cantera $(git -C "$SRC" describe --tags 2>/dev/null || echo) (scons -j$JOBS)"
"$PY" -m SCons build -j"$JOBS" "${OPTS[@]}"
"$PY" -m SCons install "${OPTS[@]}"
echo "== done: Cantera is in $PREFIX"
