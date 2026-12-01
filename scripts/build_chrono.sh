#!/usr/bin/env bash
# Builds the bundled Project Chrono sources (Chrono::Core, Chrono::Modal, Chrono::Vehicle with the
# Chrono vehicle models, Chrono::Peridynamics, Chrono::Multicore, and Chrono::PardisoMKL /
# Chrono::MUMPS when Intel oneMKL (MKLROOT) / MUMPS (MUMPS_DIR) are available) into build/chrono,
# which the `omp` crate links against.
#
# Requirements: cmake, a C++17 compiler with OpenMP, Eigen3, git (for Spectra), curl (for the
# Thrust headers), optionally ninja.
#   macOS:  brew install cmake ninja eigen libomp
#   Debian: sudo apt install cmake ninja-build libeigen3-dev
#
# Chrono::Multicore needs OpenMP and the (header-only) Thrust library. Thrust 1.17.2 is fetched
# here (as in chrono/contrib/build-scripts/macos/buildThrust.sh) and used with its OpenMP back
# end, so no CUDA is needed. Set OMP_NO_MULTICORE=1 to build without Chrono::Multicore.
#
# The Chrono unit tests (GoogleTest, chrono/src/tests/unit_tests) are built too, so that they can be run during
# development: `ctest --test-dir build/chrono -R <name>` or the executables in build/chrono/bin. Set
# OMP_CHRONO_TESTS=OFF to leave them out (faster incremental builds; prebuilt packages are built without them).
#
# Bullet collision is built in double precision (CH_USE_BULLET_DOUBLE=ON); prebuilt packages must match
# (chrono/.github/workflows/build-releases.yml).
#
# Chrono::Modal needs the Krylov-Schur solver that only exists in the *develop* branch of
# Spectra (see chrono/contrib/build-scripts/linux/buildSpectra.sh), so it is fetched here.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"
GEN=()
command -v ninja >/dev/null && GEN=(-G Ninja)
# native (C:/...) paths for cmake when running under Git Bash / MSYS on Windows
NROOT="$ROOT"; NBUILD="$BUILD"
if command -v cygpath >/dev/null; then NROOT="$(cygpath -m "$ROOT")"; NBUILD="$(cygpath -m "$BUILD")"; fi

if [ ! -f "$BUILD/deps/spectra/share/spectra/cmake/spectra-config.cmake" ]; then
  echo "== fetching Spectra (develop branch)"
  rm -rf "$BUILD/deps/spectra-src" "$BUILD/deps/spectra-build"
  git clone -q -c advice.detachedHead=false --depth 1 --branch develop https://github.com/yixuan/spectra.git "$BUILD/deps/spectra-src"
  cmake -S "$NBUILD/deps/spectra-src" -B "$NBUILD/deps/spectra-build" "${GEN[@]}" >/dev/null
  cmake --install "$NBUILD/deps/spectra-build" --prefix "$NBUILD/deps/spectra" >/dev/null
fi

# Chrono::Multicore: OpenMP + Thrust (header-only; host OpenMP back end)
MC=()
if [ -z "${OMP_NO_MULTICORE:-}" ]; then
  "$ROOT/scripts/fetch_thrust.sh" "$BUILD/deps"
  NTHRUST="$NBUILD/deps/thrust-1.17.2"
  MC+=(-DCH_ENABLE_MODULE_MULTICORE=ON -DCH_ENABLE_OPENMP=ON -DThrust_ROOT="$NTHRUST" -DTHRUST_INCLUDE_DIR="$NTHRUST")
  if [ "$(uname -s)" = "Darwin" ]; then
    # Apple clang has no bundled OpenMP runtime: use Homebrew's libomp
    LIBOMP="$(brew --prefix libomp 2>/dev/null || true)"
    [ -d "$LIBOMP" ] || { echo "Chrono::Multicore needs OpenMP: brew install libomp (or set OMP_NO_MULTICORE=1)" >&2; exit 1; }
    MC+=(-DOpenMP_ROOT="$LIBOMP"
         -DOpenMP_CXX_FLAGS="-Xclang -fopenmp -I$LIBOMP/include" -DOpenMP_C_FLAGS="-Xclang -fopenmp -I$LIBOMP/include"
         -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_C_LIB_NAMES=omp -DOpenMP_omp_LIBRARY="$LIBOMP/lib/libomp.dylib")
  fi
  echo "== building Chrono::Multicore (OpenMP + Thrust $NTHRUST)"
fi

# optional sparse direct solvers: Intel oneMKL Pardiso (x86_64 only; not available on Apple
# Silicon) and MUMPS
OPT=()
if [ -n "${MKLROOT:-}" ]; then
  OPT+=(-DCH_ENABLE_MODULE_PARDISO_MKL=ON)
  # Chrono finds MKL through its CMake package config (MKLConfig.cmake)
  for d in "$MKLROOT/lib/cmake/mkl" "$MKLROOT/lib/intel64/cmake/mkl"; do
    [ -f "$d/MKLConfig.cmake" ] && { OPT+=(-DMKL_DIR="$d"); break; }
  done
  echo "== MKLROOT=$MKLROOT: building Chrono::PardisoMKL"
fi
if [ -n "${MUMPS_DIR:-}" ]; then
  OPT+=(-DCH_ENABLE_MODULE_MUMPS=ON -DMUMPS_DIR="$MUMPS_DIR")
  echo "== MUMPS_DIR=$MUMPS_DIR: building Chrono::MUMPS"
fi

echo "== configuring Chrono"
# double-precision Bullet: the single-precision GJK narrowphase loses accuracy on elongated or metre-sized curved shapes
cmake -S "$NROOT/chrono" -B "$NBUILD/chrono" "${GEN[@]}" ${OPT[@]+"${OPT[@]}"} ${MC[@]+"${MC[@]}"} \
  -DCMAKE_BUILD_TYPE=Release \
  -DCH_USE_BULLET_DOUBLE=ON \
  -DBUILD_DEMOS=OFF -DBUILD_TESTING="${OMP_CHRONO_TESTS:-ON}" -DBUILD_BENCHMARKING=OFF \
  -DCH_ENABLE_MODULE_MODAL=ON \
  -DCH_ENABLE_MODULE_VEHICLE=ON -DCH_ENABLE_MODULE_VEHICLE_MODELS=ON \
  -DCH_ENABLE_MODULE_PERIDYNAMICS=ON \
  -Dspectra_DIR="$NBUILD/deps/spectra/share/spectra/cmake"

echo "== building Chrono"
cmake --build "$NBUILD/chrono" -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
echo "== done: Chrono is in $BUILD/chrono"
