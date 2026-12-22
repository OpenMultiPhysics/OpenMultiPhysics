#!/usr/bin/env bash
# Prints the CMake build directory of the C bridge (libomp_chrono, libomp_cantera) that belongs to the CURRENT omp build.
#
# Resolution order (no cargo invocation):
#   1. $OMP_BRIDGE_DIR, if set and containing CMakeCache.txt
#   2. <target>/<profile>/bridge (the shared bridge tree used by omp-core/build.rs)
#   3. Legacy fallback: the most recently written <target>/<profile>/build/*/out/bridge/CMakeCache.txt (with a warning)
#
# Usage: scripts/bridge_dir.sh
#   OMP_PROFILE    cargo profile: release (default, local builds) or dist (packages, CI)
#   OMP_BRIDGE_DIR optional explicit bridge build directory override
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -n "${OMP_BRIDGE_DIR:-}" ] && [ -f "$OMP_BRIDGE_DIR/CMakeCache.txt" ]; then
  printf '%s\n' "$OMP_BRIDGE_DIR"
  exit 0
fi

TARGET="${CARGO_TARGET_DIR:-$ROOT/target}"
PROFILE="${OMP_PROFILE:-release}"
SHARED="$TARGET/$PROFILE/bridge"

if [ -f "$SHARED/CMakeCache.txt" ]; then
  printf '%s\n' "$SHARED"
  exit 0
fi

CACHE="$(find "$TARGET/$PROFILE/build" -path '*/out/bridge/CMakeCache.txt' -print0 2>/dev/null | xargs -0 ls -t 2>/dev/null | head -1)"
if [ -z "$CACHE" ]; then echo "bridge_dir.sh: no bridge build directory at $SHARED or under $TARGET/$PROFILE/build" >&2; exit 1; fi
echo "bridge_dir.sh: warning: shared bridge $SHARED not found, using newest legacy CMakeCache.txt" >&2
dirname "$CACHE"
