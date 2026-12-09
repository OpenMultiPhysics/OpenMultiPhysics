#!/usr/bin/env bash
# Puts the license files the omp-web bundle needs next to it: scripts/web_licenses.sh <bundle dir>
#   LICENSE-MIT, LICENSE-APACHE, NOTICE    OpenMultiPhysics (MIT OR Apache-2.0)
#   THIRD_PARTY_NOTICES.md, licenses/fonts the egui fonts compiled into the .wasm (SIL OFL 1.1, Ubuntu Font Licence)
#   RUST_CRATES.txt                        every Rust crate of the wasm build with its license texts
# Used by web/build.sh and by the "omp-web" job of .github/workflows/build.yml. Fails when one of them is missing.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:?usage: web_licenses.sh <bundle dir>}"
mkdir -p "$OUT/licenses"
cp LICENSE-MIT LICENSE-APACHE NOTICE THIRD_PARTY_NOTICES.md "$OUT/"
mkdir -p "$OUT/licenses/fonts"
cp licenses/fonts/* "$OUT/licenses/fonts/"
PY=python3; command -v python3 >/dev/null 2>&1 || PY=python
RUST_DIR="$(mktemp -d)"
trap 'rm -rf "$RUST_DIR"' EXIT
"$PY" -I scripts/collect_licenses.py --rust-only --roots omp-web --target wasm32-unknown-unknown --out "$RUST_DIR"
cp "$RUST_DIR/RUST_CRATES.txt" "$OUT/RUST_CRATES.txt"
for f in LICENSE-MIT LICENSE-APACHE NOTICE THIRD_PARTY_NOTICES.md RUST_CRATES.txt licenses/fonts/OFL.txt licenses/fonts/UFL.txt; do
  [ -s "$OUT/$f" ] || { echo "error: $OUT/$f is missing or empty" >&2; exit 1; }
done
echo "web licenses: $OUT"
