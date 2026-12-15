#!/usr/bin/env bash
# Packages the platform-independent FabKit SimReady OpenUSD asset packs (CC BY 4.0) into a
# standalone zip archive:
#
#   dist/OpenMultiPhysics-<version>-openusd-assets.zip
#     assets/fabkit/manifest.json
#     assets/fabkit/*_default_simready.zip
#     licenses/fabkit/LICENSE
#     README-openusd-assets.txt
#
# Users extract this archive directly into an unpacked OpenMultiPhysics-<version>-<os>-<arch>/
# folder so assets/fabkit/ sits alongside omp / OpenMultiPhysics.app, or anywhere else with
# OMP_FABKIT_DIR pointing at assets/fabkit.
#
# Optional environment:
#   OMP_VERSION     version string (same derivation as scripts/package.sh)
#   OMP_FABKIT_DIR  asset cache directory (default: <repo>/assets/fabkit)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

die() { echo "error: $*" >&2; exit 1; }

FABKIT_DIR="${OMP_FABKIT_DIR:-$ROOT/assets/fabkit}"
if [ ! -f "$FABKIT_DIR/manifest.json" ] || ! ls "$FABKIT_DIR"/*.zip >/dev/null 2>&1; then
  bash "$ROOT/scripts/fetch_fabkit.sh"
fi
rm -rf "$FABKIT_DIR/.cache"

[ -f "$FABKIT_DIR/manifest.json" ] || die "missing $FABKIT_DIR/manifest.json"
[ -s "$ROOT/licenses/fabkit/LICENSE" ] || die "missing $ROOT/licenses/fabkit/LICENSE"

CRATE_VER="$(sed -n 's/^version *= *"\(.*\)"/\1/p' omp/Cargo.toml | head -1)"
if [ -z "${OMP_VERSION:-}" ]; then
  LATEST="$(git tag --list 'v[0-9]*' --sort=-v:refname 2>/dev/null | head -1)"
  AT_HEAD="$(git tag --points-at HEAD --list 'v[0-9]*' --sort=-v:refname 2>/dev/null | head -1)"
  if [ -n "$AT_HEAD" ] && [ -z "$(git tag --points-at HEAD --list rolling)" ]; then OMP_VERSION="${AT_HEAD#v}"
  elif [ -n "$LATEST" ]; then OMP_VERSION="${LATEST#v}-rolling"
  else OMP_VERSION="$CRATE_VER"; fi
fi
OMP_VERSION="${OMP_VERSION#v}"
VERSION="$OMP_VERSION"
case "$VERSION" in *-rolling) VERSION="$VERSION-$(git rev-parse --short HEAD 2>/dev/null || echo local)" ;; esac

mkdir -p "$ROOT/dist"
OUT="$ROOT/dist/OpenMultiPhysics-$VERSION-openusd-assets.zip"
rm -f "$OUT"

PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then
    PY="$c"
    break
  fi
done
[ -n "$PY" ] || die "python >= 3.8 is required by package_openusd_assets.sh"

"$PY" - "$ROOT" "$FABKIT_DIR" "$OUT" "$VERSION" <<'PY'
import glob
import os
import sys
import zipfile

root, fabkit_dir, out_zip, version = sys.argv[1:5]
zips = sorted(glob.glob(os.path.join(fabkit_dir, "*.zip")))
if not zips:
    sys.exit(f"error: no .zip archives found in {fabkit_dir}")

readme = f"""OpenMultiPhysics {version} — Optional OpenUSD SimReady Assets (FabKit)

This archive contains {len(zips)} platform-independent FabKit SimReady OpenUSD asset packs
(CC BY 4.0; see licenses/fabkit/LICENSE) used by the OpenMultiPhysics manufacturing and
robotics OpenUSD examples.

How to install:
  Option 1 (recommended): Extract this archive directly into your unpacked
  OpenMultiPhysics-{version}-<os>-<arch>/ folder so that `assets/fabkit/` sits next to
  `omp` / `omp-cli` (or next to `OpenMultiPhysics.app` on macOS).

  Option 2: Extract anywhere and set the environment variable:
    OMP_FABKIT_DIR=/path/to/assets/fabkit

  Option 3: Extract into your user cache directory:
    Linux / Windows: ~/.cache/omp/fabkit/   (contents of assets/fabkit/)
    macOS:           ~/Library/Caches/omp/fabkit/

License & Attribution:
  FabKit OpenUSD SimReady assets are licensed under Creative Commons Attribution 4.0
  International (CC BY 4.0). Attribution: FabKit (https://fabkit.dev).
  Full license text: licenses/fabkit/LICENSE
"""

with zipfile.ZipFile(out_zip, "w") as zf:
    zf.writestr("README-openusd-assets.txt", readme, compress_type=zipfile.ZIP_DEFLATED)
    zf.write(
        os.path.join(fabkit_dir, "manifest.json"),
        "assets/fabkit/manifest.json",
        compress_type=zipfile.ZIP_DEFLATED,
    )
    zf.write(
        os.path.join(root, "licenses", "fabkit", "LICENSE"),
        "licenses/fabkit/LICENSE",
        compress_type=zipfile.ZIP_DEFLATED,
    )
    # Individual FabKit packs are already compressed .zip archives; store without re-deflating.
    for path in zips:
        zf.write(path, f"assets/fabkit/{os.path.basename(path)}", compress_type=zipfile.ZIP_STORED)

size_mb = os.path.getsize(out_zip) / (1024 * 1024)
print(f"== packaged {len(zips)} FabKit OpenUSD archives -> {out_zip} ({size_mb:.1f} MB)")
PY
