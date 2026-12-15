#!/usr/bin/env bash
# Download FabKit SimReady OpenUSD (.zip) asset packs (CC BY 4.0) from Hugging Face
# into the local gitignored cache (default: <repo>/assets/fabkit or $OMP_FABKIT_DIR).
#
# Assets are created by FabKit (https://fabkit.dev, https://huggingface.co/datasets/alaaeldakrory/fabkit)
# and licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).
#
# Usage:
#   scripts/fetch_fabkit.sh                     # download all demo assets (SHA-256 verified)
#   scripts/fetch_fabkit.sh welding_table ...   # download specific asset IDs
#   OMP_FABKIT_DIR=/path/to/cache scripts/fetch_fabkit.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${OMP_FABKIT_DIR:-$ROOT/assets/fabkit}"
BASE_URL="https://huggingface.co/datasets/alaaeldakrory/fabkit/resolve/main"
MANIFEST_URL="$BASE_URL/manifest.json"
JOBS="${FABKIT_JOBS:-6}"

DEFAULT_ASSETS=(
  andon_stack_light
  battery_pack_multi_spindle_fastening_gantry
  cnc_slant_bed_turning_centre
  cnc_vertical_machining_centre
  cobot_6axis
  coordinate_measuring_machine
  fibre_laser_cutting_machine
  kit_hmi_panel
  kit_pipe_with_flanges
  kit_sheet_metal_enclosure
  kit_thermal_camera
  lifting_amr
  mdr_accumulation_conveyor
  module_compression_end_plate_station
  pellet_extrusion_printer
  powered_belt_conveyor_module
  robotic_arc_welding_cell_two_station
  six_axis_articulated_robot
  toggle_clamp
  vision_inspection_tunnel
  waam_robot_cell
  weld_positioner
  welding_table
)

if [ "$#" -gt 0 ]; then
  ASSETS=("$@")
else
  ASSETS=("${DEFAULT_ASSETS[@]}")
fi

mkdir -p "$DEST"

echo "Fetching FabKit manifest from $MANIFEST_URL ..."
MANIFEST_PATH="$DEST/manifest.json"
curl -fsSL --retry 3 "$MANIFEST_URL" -o "$MANIFEST_PATH.tmp"
mv "$MANIFEST_PATH.tmp" "$MANIFEST_PATH"

PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -n "$PY" ] || { echo "error: python >= 3.8 is required by fetch_fabkit.sh" >&2; exit 1; }

"$PY" - "$MANIFEST_PATH" "$DEST" "$BASE_URL" "$JOBS" "${ASSETS[@]}" <<'PY'
import concurrent.futures
import hashlib
import json
import os
import pathlib
import sys
import urllib.request

manifest_path = pathlib.Path(sys.argv[1])
dest = pathlib.Path(sys.argv[2])
base_url = sys.argv[3].rstrip("/")
jobs = max(1, int(sys.argv[4]))
asset_ids = sys.argv[5:]

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
assets_map = manifest.get("assets", {})

def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

tasks = []
missing = []
for aid in asset_ids:
    entry = assets_map.get(aid)
    if not entry:
        missing.append(aid)
        continue
    files = entry.get("files", {})
    rel_key = f"assets/{aid}/{aid}_default_simready.zip"
    if rel_key not in files:
        # Fallback to _default_usd.zip if a simready zip is absent
        alt_key = f"assets/{aid}/{aid}_default_usd.zip"
        if alt_key in files:
            rel_key = alt_key
        else:
            missing.append(aid)
            continue
    meta = files[rel_key]
    tasks.append((aid, rel_key, meta["sha256"], meta["bytes"]))

if missing:
    print(f"ERROR: assets not found in manifest: {', '.join(missing)}", file=sys.stderr)
    sys.exit(1)

def fetch_one(task):
    aid, rel_key, expected_sha, expected_bytes = task
    out_file = dest / f"{aid}_default_simready.zip"
    if rel_key.endswith("_default_usd.zip"):
        out_file = dest / f"{aid}_default_usd.zip"
    if out_file.exists() and out_file.stat().st_size == expected_bytes:
        if sha256_file(out_file) == expected_sha:
            return (aid, "cached", expected_bytes)
    url = f"{base_url}/{rel_key}"
    tmp_file = out_file.with_suffix(".zip.part")
    req = urllib.request.Request(url, headers={"User-Agent": "OpenMultiPhysics-fetch-fabkit/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp_file.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    actual_sha = sha256_file(tmp_file)
    if actual_sha != expected_sha:
        tmp_file.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {aid}: expected {expected_sha}, got {actual_sha}")
    os.replace(tmp_file, out_file)
    return (aid, "downloaded", expected_bytes)

total_bytes = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
    for aid, status, nbytes in pool.map(fetch_one, tasks):
        total_bytes += nbytes
        print(f"  [{status:10s}] {aid:46s} ({nbytes / (1024*1024):5.1f} MB)")

print(f"Done: {len(tasks)} FabKit OpenUSD archives ready in {dest} ({total_bytes / (1024*1024):.1f} MB total).")
PY
