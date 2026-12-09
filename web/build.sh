#!/usr/bin/env bash
# Builds the browser bundle into web/dist without trunk: cargo (wasm32) + wasm-bindgen-cli.
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --version <the wasm-bindgen version in Cargo.lock>
# Usage: web/build.sh [--debug]
set -euo pipefail
cd "$(dirname "$0")/.."
profile=release; flag=--release
if [[ "${1:-}" == "--debug" ]]; then profile=debug; flag=; fi
cargo build $flag -p omp-web --target wasm32-unknown-unknown
out=web/dist
rm -rf "$out" && mkdir -p "$out"
wasm-bindgen --target web --no-typescript --out-dir "$out" --out-name omp_web \
  "target/wasm32-unknown-unknown/$profile/omp-web.wasm"
cp web/index.bindgen.html "$out/index.html"
scripts/web_licenses.sh "$out"
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -Oz -o "$out/omp_web_bg.wasm" "$out/omp_web_bg.wasm"
fi
echo "web bundle: $out ($(du -sh "$out" | cut -f1)); serve with: omp-server --static-dir $out"
