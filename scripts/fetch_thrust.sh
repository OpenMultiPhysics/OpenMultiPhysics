#!/usr/bin/env bash
# Fetches the header-only Thrust 1.17.2 library into <dest>/thrust-1.17.2 (default build/deps).
# Chrono::Multicore uses it with its OpenMP back end (no CUDA needed). Newer libc++ versions
# removed the `_VSTD` macro used by this Thrust release, so it is replaced by `std` (as
# chrono/contrib/build-scripts/macos/buildThrust.sh does by deleting those lines).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/build/deps}"
VER=1.17.2
DIR="$DEST/thrust-$VER"
if [ -f "$DIR/thrust/version.h" ]; then
  exit 0
fi
mkdir -p "$DEST"
echo "== fetching Thrust $VER"
# shallow clone of the release tag (the cub / libcu++ submodules are not needed for the OpenMP back end)
git clone -q -c advice.detachedHead=false --depth 1 --branch "$VER" https://github.com/NVIDIA/thrust.git "$DIR"
perl -pi -e 's/_VSTD::__wrap_iter/std::__wrap_iter/g' "$DIR/thrust/type_traits/is_contiguous_iterator.h"
echo "== Thrust $VER in $DIR"
