#!/usr/bin/env bash
# Smoke render of the 3D renderer (omp::render) with a built or packaged omp-cli, for CI (.github/workflows/build.yml).
#
#   scripts/ci_render_smoke.sh <omp-cli> <out dir>
#
# 1. `render-caps` (adapter report, JSON), kept in <out dir>.
# 2. `render csg_bracket --preset raster`: must exit 0 and write a non-blank PNG (the raster falls back to the CPU
#    rasterizer, so this needs no GPU on any runner). Always required.
# 3. With a graphics adapter (Linux: Mesa lavapipe, Windows: WARP through DirectX 12, macOS: Metal): a short
#    `--preset pt --spp 4` still and `render-check --quick` for furnace, colormap, materials and export. Every command exits
#    non-zero on failure. When no adapter can run the renderer the GPU part is skipped with a notice, unless
#    OMP_REQUIRE_RENDER_GPU=1 (set for Linux and Windows, where a software adapter must exist), which makes it an error.
# Every command is bounded (default 300 s, OMP_RENDER_SMOKE_TIMEOUT). The environment selects the adapter
# (OMP_RENDERER, OMP_RENDER_ALLOW_CPU_ADAPTER, VK_DRIVER_FILES); see the workflow step.
set -euo pipefail

CLI="${1:?usage: ci_render_smoke.sh <omp-cli> <out dir>}"
OUT="${2:?usage: ci_render_smoke.sh <omp-cli> <out dir>}"
LIMIT="${OMP_RENDER_SMOKE_TIMEOUT:-300}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "::error::python >= 3.8 is required by the render smoke test"; exit 1; }

# run_bounded <seconds> <command...>: portable timeout (no GNU timeout on macOS)
run_bounded() {
  local secs="$1" pid watcher rc=0
  shift
  "$@" &
  pid=$!
  ( sleep "$secs"; echo "::error::timed out after ${secs} s: $*" >&2; kill "$pid" 2>/dev/null ) &
  watcher=$!
  wait "$pid" || rc=$?
  kill "$watcher" 2>/dev/null || true
  wait "$watcher" 2>/dev/null || true
  return "$rc"
}

echo "== environment: OMP_RENDERER=${OMP_RENDERER:-} OMP_RENDER_ALLOW_CPU_ADAPTER=${OMP_RENDER_ALLOW_CPU_ADAPTER:-} VK_DRIVER_FILES=${VK_DRIVER_FILES:-}"

echo "== render-caps"
run_bounded 120 "$CLI" render-caps > "$OUT/render-caps.json" || { cat "$OUT/render-caps.json" || true; echo "::error::omp-cli render-caps failed"; exit 1; }
cat "$OUT/render-caps.json"

echo "== raster still (no GPU needed)"
run_bounded "$LIMIT" "$CLI" render csg_bracket --preset raster --size 640x360 --out "$OUT/raster.png" \
  || { echo "::error::omp-cli render --preset raster failed"; exit 1; }
[ -s "$OUT/raster.png.json" ] || { echo "::error::no sidecar raster.png.json"; exit 1; }
"$PY" -I "$HERE/ci_check_png.py" "$OUT/raster.png" || { echo "::error::raster.png is blank or unreadable"; exit 1; }

if [ "${OMP_RENDER_SKIP_GPU:-}" = "1" ]; then
  echo "::notice::OMP_RENDER_SKIP_GPU=1 set; skipping GPU path tracer checks (render-caps and CPU raster passed)"
  exit 0
fi

# the adapter the renderer would use: `selected.error` is set when there is none (or it cannot run the renderer)
GPU_ERR="$("$PY" -I -c 'import json,sys; s=json.load(open(sys.argv[1])).get("selected",{}); print(s.get("error","")); print(s.get("summary",""), file=sys.stderr)' "$OUT/render-caps.json")" || GPU_ERR="cannot read render-caps.json"
if [ -n "$GPU_ERR" ]; then
  case "${OMP_REQUIRE_RENDER_GPU:-}" in
    ""|0|false|no)
      echo "::notice::no graphics adapter can run the renderer on this runner ($GPU_ERR); the GPU path tracer checks are skipped, the raster still passed"
      exit 0 ;;
    *) echo "::error::OMP_REQUIRE_RENDER_GPU is set but there is no usable adapter: $GPU_ERR"; exit 1 ;;
  esac
fi

echo "== path tracer still (--preset pt --spp 4)"
run_bounded "$LIMIT" "$CLI" render csg_bracket --preset pt --size 320x180 --spp 4 --out "$OUT/pt.png" \
  || { echo "::error::omp-cli render --preset pt failed"; exit 1; }
"$PY" -I "$HERE/ci_check_png.py" "$OUT/pt.png" || { echo "::error::pt.png is blank or unreadable"; exit 1; }

for name in furnace colormap materials export; do
  echo "== render-check --only $name --quick"
  run_bounded "$LIMIT" "$CLI" render-check --only "$name" --quick --out "$OUT/render-check-$name" \
    || { echo "::error::omp-cli render-check --only $name failed"; exit 1; }
done
echo "== render smoke test passed"
