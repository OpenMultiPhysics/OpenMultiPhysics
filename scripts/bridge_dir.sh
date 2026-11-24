#!/usr/bin/env bash
# Prints the CMake build directory (<target>/release/build/omp-<hash>/out/bridge) of the C bridge (libomp_chrono,
# libomp_cantera) that belongs to the CURRENT omp build.
#
# A restored build cache (rust-cache) can hold several omp-<hash> build directories from older runs, each with its own
# bridge libraries and CMakeCache.txt; "the newest file" is not a safe way to pick the right one. Cargo itself knows:
# `cargo build --message-format=json` replays the `build-script-executed` message of the omp build script (also when
# nothing has to be rebuilt) with its out_dir. The omp build script is the one that exports OMP_CHRONO_DATA.
# Without cargo (or without a match) it falls back to the most recently written bridge CMakeCache.txt, with a warning.
#
# Usage: scripts/bridge_dir.sh            (run after `cargo build --release -p omp --bins`, same environment)
#   OMP_BRIDGE_CARGO_ARGS   cargo arguments (default: build --release -p omp --bins --locked)
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TARGET="${CARGO_TARGET_DIR:-$ROOT/target}"

OUT=""
if command -v cargo >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  OUT="$(cargo ${OMP_BRIDGE_CARGO_ARGS:-build --release -p omp --bins --locked} --message-format=json 2>/dev/null \
    | grep '"reason":"build-script-executed"' | grep 'OMP_CHRONO_DATA' | tail -1 \
    | sed -n 's/.*"out_dir":"\([^"]*\)".*/\1/p' | sed 's/\\\\/\//g')"
fi
if [ -n "$OUT" ]; then
  if command -v cygpath >/dev/null 2>&1; then OUT="$(cygpath -u "$OUT")"; fi
  if [ -f "$OUT/bridge/CMakeCache.txt" ]; then printf '%s\n' "$OUT/bridge"; exit 0; fi
fi

CACHE="$(find "$TARGET/release/build" -path '*/out/bridge/CMakeCache.txt' -print0 2>/dev/null | xargs -0 ls -t 2>/dev/null | head -1)"
if [ -z "$CACHE" ]; then echo "bridge_dir.sh: no bridge build directory under $TARGET/release/build" >&2; exit 1; fi
echo "bridge_dir.sh: warning: cargo did not report the bridge directory, using the newest CMakeCache.txt" >&2
dirname "$CACHE"
