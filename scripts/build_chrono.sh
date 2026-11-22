#!/usr/bin/env bash
# Builds the bundled Project Chrono sources (Chrono::Core, Chrono::Modal, Chrono::Vehicle with the
# Chrono vehicle models, Chrono::Peridynamics, and Chrono::PardisoMKL / Chrono::MUMPS when Intel
# oneMKL (MKLROOT) / MUMPS (MUMPS_DIR) are available) into build/chrono,
# which the `omp` crate links against.
#
# Requirements: cmake, a C++17 compiler, Eigen3, git (for Spectra), optionally ninja.
#   macOS:  brew install cmake ninja eigen
#   Debian: sudo apt install cmake ninja-build libeigen3-dev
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
cmake -S "$NROOT/chrono" -B "$NBUILD/chrono" "${GEN[@]}" ${OPT[@]+"${OPT[@]}"} \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_DEMOS=OFF -DBUILD_TESTING=OFF -DBUILD_BENCHMARKING=OFF \
  -DCH_ENABLE_MODULE_MODAL=ON \
  -DCH_ENABLE_MODULE_VEHICLE=ON -DCH_ENABLE_MODULE_VEHICLE_MODELS=ON \
  -DCH_ENABLE_MODULE_PERIDYNAMICS=ON \
  -Dspectra_DIR="$NBUILD/deps/spectra/share/spectra/cmake"

echo "== building Chrono"
cmake --build "$NBUILD/chrono" -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
echo "== done: Chrono is in $BUILD/chrono"
