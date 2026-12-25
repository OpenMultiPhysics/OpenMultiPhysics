#!/usr/bin/env bash
# Makes the STEP files of the example parts (omp-demos/parts/<name>.step) from their SolidCraft command scripts
# (<name>.json): scripts/make_parts.sh [name ...]  (default: all parts)
# A part must be one closed body in one piece, and its file at most MAX_KB large.
set -euo pipefail
cd "$(dirname "$0")/../omp-demos/parts"
MAX_KB=200
command -v solidcraft-cli >/dev/null || { echo "solidcraft-cli is not on the PATH" >&2; exit 1; }
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
[ $# -gt 0 ] || set -- $(ls -- *.json | sed 's/\.json$//')
fail=0
for name in "$@"; do
  if ! report="$(solidcraft-cli run "$name.json" --out "$tmp/$name.step" 2>"$tmp/err")"; then
    echo "$name: $(tail -n 3 "$tmp/err")" >&2; fail=1; continue
  fi
  if ! python3 -c '
import json, sys
name, kb, limit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bodies = json.load(sys.stdin)["bodies"]
if len(bodies) != 1: sys.exit(f"{name}: {len(bodies)} bodies instead of one")
b = bodies[0]; shells = b["kernel"]["shells"]
if shells != 1: sys.exit(f"{name}: {shells} separate pieces or an internal void")
if kb > limit: sys.exit(f"{name}: the STEP file has {kb} kB, more than {limit}")
box = b.get("bbox") or {}
print(name, "volume %.1f cm3" % (b["volume_mm3"] / 1e3), "faces", b["faces"], f"{kb} kB", json.dumps(box))
' "$name" "$(($(wc -c <"$tmp/$name.step") / 1024))" "$MAX_KB" <<<"$report"; then
    fail=1; continue
  fi
  mv "$tmp/$name.step" "$name.step"
done
exit $fail
