#!/usr/bin/env bash
# Downloads prebuilt Project Chrono release packages from https://github.com/OpenMultiPhysics/chrono
# for the current platform (Linux x86_64, Windows x86_64, macOS Apple Silicon arm64)
# and extracts them into build/chrono (or $OMP_CHRONO_DIR).
#
# Looks up releases in order:
#   1. Exact submodule commit tag: chrono-<sha>
#   2. Submodule branch rolling release: e.g. rolling-develop
#   3. Rolling release: latest
#
#   OMP_REQUIRE_EXACT_CHRONO=1: refuse fallback to rolling-develop/latest if chrono-<sha> is not
#   published yet, and verify CHRONO_COMMIT in build_options.txt matches HEAD:chrono.
#
# Exits with 0 on success, or non-zero if no prebuilt package is available.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${CHRONO_REPO:-OpenMultiPhysics/chrono}"
DEST="${OMP_CHRONO_DIR:-$ROOT/build/chrono}"

case "$(uname -s)" in
  Linux*)  OS="linux";   EXT="tar.gz" ;;
  Darwin*) OS="macos";   EXT="tar.gz" ;;
  MINGW*|MSYS*|CYGWIN*) OS="windows"; EXT="zip" ;;
  *) echo "unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|AMD64) ARCH="x86_64" ;;
  arm64|aarch64) ARCH=$([ "$OS" = "macos" ] && echo "arm64" || echo "aarch64") ;;
  *) echo "unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

PLATFORM="${OS}-${ARCH}"
PKG_NAME="chrono-${PLATFORM}.${EXT}"

# Retrieve submodule commit SHA and branch from git metadata
CHRONO_SHA="$(git -C "$ROOT" rev-parse HEAD:chrono 2>/dev/null || true)"

CHRONO_BRANCH=""
if [ -f "$ROOT/.gitmodules" ]; then
  CHRONO_BRANCH="$(git config -f "$ROOT/.gitmodules" submodule.chrono.branch 2>/dev/null || true)"
fi
[ -z "$CHRONO_BRANCH" ] && CHRONO_BRANCH="develop"

REQUIRE_EXACT=0
case "${OMP_REQUIRE_EXACT_CHRONO:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) REQUIRE_EXACT=1 ;; esac

# Candidate tags to search in order
CANDIDATE_TAGS=()
if [ -n "$CHRONO_SHA" ]; then
  CANDIDATE_TAGS+=("chrono-${CHRONO_SHA}")
fi
if [ "$REQUIRE_EXACT" -eq 0 ] || [ -z "$CHRONO_SHA" ]; then
  if [ -n "$CHRONO_BRANCH" ]; then
    CANDIDATE_TAGS+=("rolling-${CHRONO_BRANCH}")
  fi
  CANDIDATE_TAGS+=("latest")
fi

echo "== Fetching prebuilt Chrono ($PLATFORM) from $REPO..."
TMP_DIR="$(mktemp -d 2>/dev/null || mktemp -d -t 'chrono_pkg')"
trap 'rm -rf "$TMP_DIR"' EXIT

SUCCESS=0
FOUND_TAG=""

for tag in "${CANDIDATE_TAGS[@]}"; do
  echo "   checking tag: $tag"
  ARCHIVE="$TMP_DIR/$PKG_NAME"
  rm -f "$ARCHIVE"

  # 1. Try GitHub CLI (with current environment authentication)
  if command -v gh >/dev/null 2>&1; then
    if gh release download "$tag" --repo "$REPO" --pattern "$PKG_NAME" --dir "$TMP_DIR" >/dev/null 2>&1; then
      if [ -f "$ARCHIVE" ] && [ -s "$ARCHIVE" ]; then
        SUCCESS=1
        FOUND_TAG="$tag"
        break
      fi
    fi
    # If authenticated gh failed, retry unauthenticated gh (handles public cross-repo access)
    if [ -n "${GH_TOKEN:-}" ] || [ -n "${GITHUB_TOKEN:-}" ]; then
      if env -u GH_TOKEN -u GITHUB_TOKEN gh release download "$tag" --repo "$REPO" --pattern "$PKG_NAME" --dir "$TMP_DIR" >/dev/null 2>&1; then
        if [ -f "$ARCHIVE" ] && [ -s "$ARCHIVE" ]; then
          SUCCESS=1
          FOUND_TAG="$tag"
          break
        fi
      fi
    fi
  fi

  # 2. Try direct curl download (works for any public release without token auth issues)
  if command -v curl >/dev/null 2>&1; then
    URL="https://github.com/${REPO}/releases/download/${tag}/${PKG_NAME}"
    if curl -fsSL "$URL" -o "$ARCHIVE" 2>/dev/null; then
      if [ -f "$ARCHIVE" ] && [ -s "$ARCHIVE" ]; then
        SUCCESS=1
        FOUND_TAG="$tag"
        break
      fi
    fi
  fi
done

if [ "$SUCCESS" -ne 1 ]; then
  if [ "$REQUIRE_EXACT" -eq 1 ] && [ -n "$CHRONO_SHA" ]; then
    echo "::error::prebuilt Chrono release chrono-${CHRONO_SHA} not found on ${REPO}; wait for OpenMultiPhysics/chrono build-releases.yml to finish for ${CHRONO_SHA}" >&2
  else
    echo "::warning::No prebuilt Chrono package found for $PLATFORM in $REPO (${CANDIDATE_TAGS[*]})"
  fi
  exit 1
fi

echo "== Found package at tag: $FOUND_TAG ($(du -h "$TMP_DIR/$PKG_NAME" 2>/dev/null | cut -f1 || ls -lh "$TMP_DIR/$PKG_NAME" | awk '{print $5}'))"
echo "== Extracting into $DEST..."
rm -rf "$DEST"
mkdir -p "$DEST"

if [ "$EXT" = "zip" ]; then
  SRC_ZIP="$TMP_DIR/$PKG_NAME"
  DEST_DIR="$DEST"
  if command -v 7z >/dev/null 2>&1; then
    7z x -y "$SRC_ZIP" -o"$DEST_DIR" >/dev/null
  elif [ -x "/c/Program Files/7-Zip/7z.exe" ]; then
    "/c/Program Files/7-Zip/7z.exe" x -y "$SRC_ZIP" -o"$DEST_DIR" >/dev/null
  elif command -v unzip >/dev/null 2>&1; then
    unzip -q -o "$SRC_ZIP" -d "$DEST_DIR"
  else
    WIN_SRC="$SRC_ZIP"
    WIN_DEST="$DEST_DIR"
    if command -v cygpath >/dev/null 2>&1; then
      WIN_SRC="$(cygpath -w "$SRC_ZIP")"
      WIN_DEST="$(cygpath -w "$DEST_DIR")"
    fi
    powershell -NoProfile -Command "Expand-Archive -Path '$WIN_SRC' -DestinationPath '$WIN_DEST' -Force"
  fi
else
  tar -xzf "$TMP_DIR/$PKG_NAME" -C "$DEST"
fi

# Ensure critical include directories exist so CMake imported target validation succeeds
for d in chrono chrono_modal chrono_vehicle chrono_models/vehicle chrono_peridynamics chrono_pardisomkl chrono_multicore chrono_fsi; do
  mkdir -p "$DEST/include/$d"
done

# Ensure both data and share/chrono/data paths exist for CMake and runtime compatibility
if [ "$OS" = "windows" ]; then
  if [ -d "$DEST/share/chrono/data" ] && [ ! -d "$DEST/data" ]; then
    cp -R "$DEST/share/chrono/data" "$DEST/data"
  elif [ -d "$DEST/data" ] && [ ! -d "$DEST/share/chrono/data" ]; then
    mkdir -p "$DEST/share/chrono"
    cp -R "$DEST/data" "$DEST/share/chrono/data"
  fi
else
  if [ -d "$DEST/share/chrono/data" ] && [ ! -d "$DEST/data" ]; then
    ln -s share/chrono/data "$DEST/data" 2>/dev/null || cp -R "$DEST/share/chrono/data" "$DEST/data"
  elif [ -d "$DEST/data" ] && [ ! -d "$DEST/share/chrono/data" ]; then
    mkdir -p "$DEST/share/chrono"
    ln -s ../../data "$DEST/share/chrono/data" 2>/dev/null || cp -R "$DEST/data" "$DEST/share/chrono/data"
  fi
fi

# Verification: ChronoConfig.cmake must exist in one of the expected CMake paths
FOUND_CONFIG=0
for rel in "cmake" "lib/cmake/Chrono" "lib/cmake/chrono" "share/chrono/cmake"; do
  if [ -f "$DEST/$rel/ChronoConfig.cmake" ]; then
    FOUND_CONFIG=1
    break
  fi
done

if [ "$FOUND_CONFIG" -ne 1 ]; then
  echo "::error::Extracted Chrono package in $DEST does not contain ChronoConfig.cmake"
  exit 1
fi

if [ "$REQUIRE_EXACT" -eq 1 ] && [ -n "$CHRONO_SHA" ] && [ -f "$DEST/share/chrono/build_options.txt" ]; then
  PKG_SHA="$(sed -n 's/^CHRONO_COMMIT=//p' "$DEST/share/chrono/build_options.txt" | head -1)"
  if [ -n "$PKG_SHA" ] && [ "$PKG_SHA" != "$CHRONO_SHA" ]; then
    echo "::error::prebuilt Chrono package commit mismatch: expected $CHRONO_SHA, got $PKG_SHA" >&2
    exit 1
  fi
fi

echo "== Successfully installed prebuilt Chrono to $DEST"
exit 0
