#!/usr/bin/env bash
# Builds the bundled Project Chrono sources (Chrono::Core, Chrono::Modal, Chrono::Vehicle with the
# Chrono vehicle models, Chrono::Peridynamics, Chrono::Multicore, and Chrono::PardisoMKL /
# Chrono::MUMPS when Intel oneMKL (MKLROOT) / MUMPS (MUMPS_DIR) are available) into build/chrono,
# which the `omp` crate links against.
#
# Requirements: cmake, a C++17 compiler with OpenMP, Eigen3, git (for Spectra), curl (for the
# Thrust headers), optionally ninja.
#   macOS:  brew install cmake ninja eigen libomp hdf5
#   Debian: sudo apt install cmake ninja-build libeigen3-dev libhdf5-dev
#
# Chrono::FSI-TDPF (wave hydrodynamics, the hydro_body component) is built when HDF5 with its C++ library and the SEA-Stack
# submodule (chrono/src/chrono_thirdparty/SEA-Stack, initialised with `git submodule update --init`) are present; set
# OMP_HDF5_DIR to the HDF5 install prefix when CMake does not find it (Homebrew is found automatically), OMP_NO_FSI_TDPF=1
# to leave the module out. The prebuilt packages (chrono/.github/workflows/build-releases.yml) use the conda-forge HDF5 on
# Linux / Windows, the build that Cantera brings along, because two HDF5 libraries in one Linux process share their symbols.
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
# Spectra (see upstream contrib/build-scripts/linux/buildSpectra.sh), so it is fetched here.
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

# C1 optional modules: FSI-TDPF (requires HDF5 + SEA-Stack submodule), Sensor (Metal on macOS / Vulkan elsewhere), FMI (import)
C1_MODS=()
if [ -z "${OMP_NO_FSI_TDPF:-}" ] && [ -f "$ROOT/chrono/src/chrono_thirdparty/SEA-Stack/libs/hydro/CMakeLists.txt" ]; then
  C1_MODS+=(-DCH_ENABLE_HDF5=ON -DCH_ENABLE_MODULE_FSI=ON -DCH_ENABLE_MODULE_FSI_TDPF=ON -DCH_ENABLE_MODULE_FSI_SPH=OFF)
  # where the HDF5 CMake package is: an explicit prefix, else Homebrew's
  HDF5_PREFIX="${OMP_HDF5_DIR:-}"
  if [ -z "$HDF5_PREFIX" ] && [ "$(uname -s)" = "Darwin" ]; then HDF5_PREFIX="$(brew --prefix hdf5 2>/dev/null || true)"; fi
  if [ -n "$HDF5_PREFIX" ] && [ -d "$HDF5_PREFIX" ]; then
    HDF5_CFG="$(find -L "$HDF5_PREFIX" -maxdepth 5 -iname 'hdf5-config.cmake' 2>/dev/null | head -1 || true)"
    if [ -n "$HDF5_CFG" ]; then
      HDF5_CFG="$(dirname "$HDF5_CFG")"
      if command -v cygpath >/dev/null; then HDF5_CFG="$(cygpath -m "$HDF5_CFG")"; fi
      C1_MODS+=(-DHDF5_DIR="$HDF5_CFG")
    fi
  fi
  echo "== enabling Chrono::FSI-TDPF (if HDF5 is found)"
elif [ -z "${OMP_NO_FSI_TDPF:-}" ]; then
  echo "== Chrono::FSI-TDPF skipped: the SEA-Stack submodule is not checked out (chrono/src/chrono_thirdparty/SEA-Stack)"
fi
if [ -z "${OMP_NO_SENSOR:-}" ]; then
  C1_MODS+=(-DCH_ENABLE_MODULE_SENSOR=ON)
  echo "== enabling Chrono::Sensor"
fi
if [ -z "${OMP_NO_FMI:-}" ]; then
  C1_MODS+=(-DCH_ENABLE_MODULE_FMI=ON -DCH_ENABLE_FMU_EXPORT=OFF)
  echo "== enabling Chrono::FMI (import)"
fi

# Eigen: EIGEN_MPL2_ONLY keeps the few non-MPL2 parts of older Eigen releases (3.4 and before) out of every translation unit,
# so that the Chrono libraries stay MPL-2.0 clean. Chrono uses SparseLU / SparseQR with COLAMDOrdering only. It is set as a
# compile definition by a CMake file that every project() call includes (CMAKE_PROJECT_INCLUDE), so that CMAKE_CXX_FLAGS and
# the generator's own flags stay untouched. The file is rewritten only when its content changes (incremental builds).
EIGEN_INC="$BUILD/deps/eigen_mpl2_only.cmake"
EIGEN_INC_TEXT='add_compile_definitions(EIGEN_MPL2_ONLY)'
if [ "$(cat "$EIGEN_INC" 2>/dev/null)" != "$EIGEN_INC_TEXT" ]; then
  mkdir -p "$BUILD/deps"
  printf '%s\n' "$EIGEN_INC_TEXT" > "$EIGEN_INC"
fi
NEIGEN_INC="$EIGEN_INC"
if command -v cygpath >/dev/null; then NEIGEN_INC="$(cygpath -m "$EIGEN_INC")"; fi

echo "== configuring Chrono"
# double-precision Bullet: the single-precision GJK narrowphase loses accuracy on elongated or metre-sized curved shapes
cmake -S "$NROOT/chrono" -B "$NBUILD/chrono" "${GEN[@]}" ${OPT[@]+"${OPT[@]}"} ${MC[@]+"${MC[@]}"} ${C1_MODS[@]+"${C1_MODS[@]}"} \
  -DCMAKE_BUILD_TYPE=Release \
  -DCH_USE_BULLET_DOUBLE=ON \
  -DCMAKE_PROJECT_INCLUDE="$NEIGEN_INC" \
  -DSEASTACK_ENABLE_MOORING=OFF \
  -DBUILD_DEMOS=OFF -DBUILD_TESTING="${OMP_CHRONO_TESTS:-ON}" -DBUILD_BENCHMARKING=OFF \
  -DCH_ENABLE_MODULE_MODAL=ON \
  -DCH_ENABLE_MODULE_VEHICLE=ON -DCH_ENABLE_MODULE_VEHICLE_MODELS=ON \
  -DCH_ENABLE_MODULE_PERIDYNAMICS=ON \
  -Dspectra_DIR="$NBUILD/deps/spectra/share/spectra/cmake"

echo "== building Chrono"
cmake --build "$NBUILD/chrono" -j "$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
echo "== done: Chrono is in $BUILD/chrono"
