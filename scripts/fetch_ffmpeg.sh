#!/usr/bin/env bash
# Provides an LGPL build of the stand-alone `ffmpeg` program for the MP4 export of the animations (the GUI runs it as a
# separate process; scripts/package.sh bundles it into lib/ffmpeg). Never a GPL or nonfree build.
#
#   Windows x86_64                built from the pinned ffmpeg.org source tarball with a minimal LGPL configuration
#                                 (PNG, MP4 muxer, h264_mf + mpeg4) when MSYS2/gcc/clang + make are on PATH; otherwise
#                                 falls back to the pinned static LGPL build of BtbN/FFmpeg-Builds (also selectable via
#                                 OMP_FFMPEG_BTBN=1)
#   Linux, macOS                  built from the pinned ffmpeg.org source tarball with a minimal LGPL configuration (no
#                                 external libraries beyond zlib): PNG decoder/encoder, MP4 muxer, MPEG-4 encoder (plus
#                                 VideoToolbox H.264 hardware encoder on macOS)
#
# The LGPL builds have no libx264: H.264 comes from the platform encoders (VideoToolbox, Media Foundation, VAAPI /
# NVENC, which the app tries in turn); without one the app falls back to MPEG-4 part 2 in the .mp4 container. This is
# the expected result of the Linux packages on machines without VAAPI / NVENC, and accepted: libx264 would make the
# bundled build GPL. For H.264 there, replace lib/ffmpeg/ffmpeg with an ffmpeg that has libx264 (the app prefers the
# bundled copy and uses the PATH only when the package has none).
#
# The BtbN archive is pinned: a dated release tag (BTBN_TAG below, never the mutable `latest`) and the SHA-256 of each
# asset (the table in pinned_sha). The script exits non-zero when the hash is missing or does not match, and when the
# archive carries no LICENSE file. To pin or update (maintainers):
#     scripts/fetch_ffmpeg.sh --pin autobuild-YYYY-MM-DD-HH-MM     prints the two table lines from the release's
#                                                                  checksums.sha256 (asset names and hashes): review
#                                                                  them, then set PINNED_TAG, PINNED_*_ASSET, pinned_sha
# or, for one run, OMP_FFMPEG_TAG=<tag> OMP_FFMPEG_ASSET=<asset of this OS> OMP_FFMPEG_SHA256=<its hash>.
# OMP_FFMPEG_UNPINNED=1 is an escape hatch for local experiments only (the mutable `latest` release, hash compared with the
# release's checksums.sha256 and only warned about); it is refused in CI.
#
# Usage: scripts/fetch_ffmpeg.sh [dest-dir]        (default: build/ffmpeg)
#   OMP_FFMPEG_VERSION   source version for the Linux / macOS builds (default 7.1.1, SHA-256 pinned; others need OMP_FFMPEG_SRC_SHA256)
#   OMP_FFMPEG_TAG, OMP_FFMPEG_ASSET, OMP_FFMPEG_SHA256, OMP_FFMPEG_UNPINNED   see above (a tag other than the pinned one needs its asset name and hash)
# Result: <dest>/ffmpeg[.exe], <dest>/SOURCE.txt (where the source of the build is), and the license text copied by
# scripts/package.sh from licenses/ffmpeg. If GITHUB_ENV is set, OMP_FFMPEG_DIR is appended to it. Idempotent: an
# existing, working <dest>/ffmpeg is kept.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/build/ffmpeg}"
DEPS="$ROOT/build/deps"
FF_VER="${OMP_FFMPEG_VERSION:-7.1.1}"
# SHA-256 of the source tarball ffmpeg-$FF_VER.tar.xz of the macOS build (hashed once from ffmpeg.org; the download fails
# closed on a mismatch). Another OMP_FFMPEG_VERSION needs OMP_FFMPEG_SRC_SHA256.
FF_SHA256_PINNED="733984395e0dbbe5c046abda2dc49a5544e7e0e1e2366bba849222ae9e3a03b1"
FF_SHA256="${OMP_FFMPEG_SRC_SHA256:-}"
[ -n "$FF_SHA256" ] || { [ "$FF_VER" = 7.1.1 ] && FF_SHA256="$FF_SHA256_PINNED"; }
# BtbN publishes a rolling `latest` release and dated `autobuild-YYYY-MM-DD-HH-MM` releases. Only a dated one is pinned.
# Empty until a maintainer has reviewed a release and filled the table below (`--pin`): the script then stops with
# instructions instead of downloading something nobody has checked.
BTBN_TAG="${OMP_FFMPEG_TAG:-}"
PINNED_TAG="autobuild-2026-12-20-12-53"
# Dated releases name their assets after the exact build (the `latest` release uses `-latest-` names instead).
PINNED_LINUX_ASSET="ffmpeg-n8.1.4-43-gfc652537fd-linux64-lgpl-8.1.tar.xz"
PINNED_WIN_ASSET="ffmpeg-n8.1.4-43-gfc652537fd-win64-lgpl-8.1.zip"
[ -n "$BTBN_TAG" ] || BTBN_TAG="$PINNED_TAG"
UNPINNED=0
case "${OMP_FFMPEG_UNPINNED:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) UNPINNED=1 ;; esac
# pinned_sha <release tag> <asset file name>: the reviewed SHA-256 of an asset of the pinned release (empty: not pinned)
pinned_sha() {
  case "$1/$2" in
    "$PINNED_TAG/$PINNED_LINUX_ASSET") echo "31ff52ffe3b086eba05587bb1ba1348d0ae919a04c7da2443a45b542d9c88b82" ;;
    "$PINNED_TAG/$PINNED_WIN_ASSET")   echo "b36524599b90f799793500b1264efa43be13ce43ce3862b8d424fabfd0cace40" ;;
    *) echo "" ;;
  esac
}
if [ "${1:-}" = "--pin" ]; then
  [ -n "${2:-}" ] && [ "$2" != latest ] || { echo "usage: $0 --pin autobuild-YYYY-MM-DD-HH-MM   (a dated BtbN release, not latest)" >&2; exit 1; }
  SUMS="$(curl -fsL --retry 3 "https://github.com/BtbN/FFmpeg-Builds/releases/download/$2/checksums.sha256")" || { echo "error: no checksums.sha256 in release $2" >&2; exit 1; }
  echo "# after reviewing release $2, set in scripts/fetch_ffmpeg.sh:"
  echo "PINNED_TAG=\"$2\""
  for os in linux64 win64; do
    line="$(printf '%s\n' "$SUMS" | sed 's/ \*/  /' | grep -E "  ffmpeg-n8\.1[^ ]*-$os-lgpl-8\.1\.(tar\.xz|zip)\$" | head -1)"
    [ -n "$line" ] || { echo "error: no n8.1 $os LGPL static asset in checksums.sha256 of $2" >&2; exit 1; }
    set -- $line "$@"
    printf '%s  (asset; SHA-256 %s)\n' "$2" "$1"
    shift 2
  done
  echo "# put the asset names into PINNED_LINUX_ASSET / PINNED_WIN_ASSET and the hashes into pinned_sha"
  exit 0
fi
BTBN="https://github.com/BtbN/FFmpeg-Builds/releases/download/$BTBN_TAG"
# warning on stderr, also as a GitHub Actions annotation when run in CI
warn() { if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "::warning title=ffmpeg download::$1"; fi; echo "warning: $1" >&2; }
mkdir -p "$DEST" "$DEPS"
DEST="$(cd "$DEST" && pwd)"

case "$(uname -s)" in
  Linux*)  OS=linux;   EXE="" ;;
  Darwin*) OS=macos;   EXE="" ;;
  MINGW*|MSYS*|CYGWIN*) OS=windows; EXE=".exe" ;;
  *) echo "unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  x86_64|AMD64) ARCH=x64 ;;
  arm64|aarch64) ARCH=arm64 ;;
  *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

# check <ffmpeg>: runs, is not a GPL / nonfree build, can read PNG frames and write an MP4
check() {
  local ff="$1" v t
  v="$("$ff" -hide_banner -version 2>&1)" || { echo "error: $ff does not run" >&2; return 1; }
  case "$v" in *--enable-gpl*|*--enable-nonfree*) echo "error: $ff is a GPL / nonfree build" >&2; return 1 ;; esac
  "$ff" -hide_banner -decoders 2>&1 | grep -qE '^ V[^ ]* +png ' || { echo "error: $ff has no png decoder" >&2; return 1; }
  t="$(mktemp -d)"
  # the app's path: a PNG frame sequence (frame_%05d.png) -> MP4 (frames made by ffmpeg itself, then read back)
  "$ff" -hide_banner -loglevel error -f lavfi -i color=c=red:s=64x64:d=0.5:r=10 "$t/frame_%05d.png" \
    && "$ff" -hide_banner -loglevel error -framerate 10 -i "$t/frame_%05d.png" -pix_fmt yuv420p "$t/t.mp4" \
    && [ -s "$t/t.mp4" ] || { rm -rf "$t"; echo "error: $ff cannot encode a PNG sequence to MP4" >&2; return 1; }
  rm -rf "$t"
}

if [ -x "$DEST/ffmpeg$EXE" ] && check "$DEST/ffmpeg$EXE" 2>/dev/null; then
  echo "== ffmpeg already in $DEST"
else
  USE_BTBN=0
  case "${OMP_FFMPEG_BTBN:-}" in ""|0|false|FALSE|off|OFF|no|NO) ;; *) USE_BTBN=1 ;; esac
  if [ "$OS" = windows ] && [ "$USE_BTBN" = 0 ]; then
    # Require a MinGW/MSYS gcc/clang toolchain with static zlib + make; otherwise fall back to pinned BtbN LGPL.
    WIN_CC=""
    if command -v gcc >/dev/null 2>&1; then WIN_CC=gcc
    elif command -v clang >/dev/null 2>&1; then WIN_CC=clang
    fi
    WIN_PROBE_OK=0
    if command -v make >/dev/null 2>&1 && [ -n "$WIN_CC" ]; then
      WIN_PROBE_DIR="$(mktemp -d)"
      if printf '#include <zlib.h>\nint main(void){return zlibVersion()==0;}\n' \
           | "$WIN_CC" -x c - -lz -static -o "$WIN_PROBE_DIR/probe.exe" >/dev/null 2>&1; then
        WIN_PROBE_OK=1
      fi
      rm -rf "$WIN_PROBE_DIR"
    fi
    if [ "$WIN_PROBE_OK" = 0 ]; then
      echo "== Windows ffmpeg source build tools (make + MinGW gcc/clang + static zlib) not found; falling back to pinned BtbN LGPL archive"
      USE_BTBN=1
    fi
  fi
  build_from_source() {
    local W="$DEPS/ffmpeg-src" B="$DEPS/ffmpeg-build" GOT JOBS PLAT_DESC
    local -a PLAT_OPTS=()
    mkdir -p "$W"
    if [ ! -d "$W/ffmpeg-$FF_VER" ]; then
      echo "== downloading ffmpeg-$FF_VER source"
      [ -n "$FF_SHA256" ] || { echo "error: no SHA-256 pinned for ffmpeg-$FF_VER.tar.xz: set OMP_FFMPEG_SRC_SHA256" >&2; exit 1; }
      curl -fL --retry 3 -o "$W/src.tar.xz" "https://ffmpeg.org/releases/ffmpeg-$FF_VER.tar.xz"
      GOT="$(openssl dgst -sha256 "$W/src.tar.xz" 2>/dev/null | awk '{print $NF}')"
      [ -n "$GOT" ] || GOT="$(shasum -a 256 "$W/src.tar.xz" | awk '{print $1}')"
      [ "$GOT" = "$FF_SHA256" ] || { rm -f "$W/src.tar.xz"; echo "error: SHA-256 of ffmpeg-$FF_VER.tar.xz is $GOT, pinned $FF_SHA256: refusing the download" >&2; exit 1; }
      ( cd "$W" && tar xf src.tar.xz && rm src.tar.xz )
    fi
    rm -rf "$B"
    if [ "$OS" = windows ]; then
      # Build in-tree in a fresh copy so FFmpeg configure sets SRC_PATH=. and does not write
      # MSYS2 /c/... paths into Makefile (native Win32 make cannot open /c/... paths).
      cp -R "$W/ffmpeg-$FF_VER" "$B"
    else
      mkdir -p "$B"
    fi
    if [ "$OS" = macos ]; then
      JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
      PLAT_OPTS=(--enable-videotoolbox --enable-encoder=h264_videotoolbox,mpeg4)
      PLAT_DESC="LGPL, VideoToolbox, no external libraries"
    elif [ "$OS" = windows ]; then
      JOBS="$(nproc 2>/dev/null || echo "${NUMBER_OF_PROCESSORS:-4}")"
      PLAT_OPTS=(--enable-mediafoundation --enable-encoder=h264_mf,mpeg4 --target-os=mingw32 --disable-iconv --extra-ldflags=-static)
      if ! command -v gcc >/dev/null 2>&1 && command -v clang >/dev/null 2>&1; then
        PLAT_OPTS+=(--cc=clang)
      fi
      if ! command -v nasm >/dev/null 2>&1 && ! command -v yasm >/dev/null 2>&1; then
        PLAT_OPTS+=(--disable-x86asm)
      fi
      PLAT_DESC="LGPL, Media Foundation H.264 + MPEG-4, minimal PNG/MP4, static runtime, no external libraries beyond zlib"
    else
      JOBS="$(nproc 2>/dev/null || echo 4)"
      PLAT_OPTS=(--enable-encoder=mpeg4)
      if ! command -v nasm >/dev/null 2>&1 && ! command -v yasm >/dev/null 2>&1; then
        PLAT_OPTS+=(--disable-x86asm)
      fi
      PLAT_DESC="LGPL, minimal PNG/MP4/MPEG-4, no external libraries beyond zlib"
    fi
    echo "== building ffmpeg-$FF_VER ($PLAT_DESC)"
    local CFG="$W/ffmpeg-$FF_VER/configure" PREFIX="$B/inst"
    if [ "$OS" = windows ]; then
      CFG="./configure"
      PREFIX="./inst"
    fi
    ( cd "$B" && "$CFG" --prefix="$PREFIX" \
        --disable-gpl --disable-nonfree --disable-version3 --disable-autodetect --disable-doc --disable-debug --disable-network \
        --disable-everything --disable-ffplay --disable-ffprobe --enable-ffmpeg \
        --enable-protocol=file --enable-demuxer=image2,lavfi --enable-muxer=image2 --enable-zlib \
        --enable-encoder=png --enable-decoder=png --enable-parser=png \
        --enable-muxer=mp4 \
        --enable-filter=scale,format,null,fps,color,testsrc --enable-indev=lavfi --enable-decoder=wrapped_avframe \
        "${PLAT_OPTS[@]}" \
      && make -j"$JOBS" "ffmpeg$EXE" )
    cp "$B/ffmpeg$EXE" "$DEST/ffmpeg$EXE"
    strip "$DEST/ffmpeg$EXE" 2>/dev/null || true
    if [ "$OS" = windows ] && command -v objdump >/dev/null 2>&1; then
      BAD_DLLS="$(objdump -p "$DEST/ffmpeg$EXE" 2>/dev/null | grep -iE 'DLL Name:.*(libgcc|libwinpthread|libstdc\+\+|zlib|libz|iconv|msys-|cygwin)' || true)"
      if [ -n "$BAD_DLLS" ]; then
        echo "error: Windows ffmpeg.exe links non-system MinGW/MSYS DLLs:" >&2
        echo "$BAD_DLLS" >&2
        exit 1
      fi
    fi
    if [ "$OS" = macos ]; then
      codesign --force --sign - "$DEST/ffmpeg" >/dev/null 2>&1 || true   # strip invalidates the linker's ad-hoc signature (arm64 needs one)
    fi
    rm -f "$DEST/LICENSE-BtbN.txt"
    printf 'This ffmpeg is FFmpeg %s built from the unmodified source https://ffmpeg.org/releases/ffmpeg-%s.tar.xz with\n  configure --disable-gpl --disable-nonfree --disable-version3 --disable-autodetect --disable-everything (%s)\n  (see scripts/fetch_ffmpeg.sh for the full options). LGPL 2.1 or later; it is run as a separate program and can be replaced\n  by any other ffmpeg.\n' "$FF_VER" "$FF_VER" "$PLAT_DESC" > "$DEST/SOURCE.txt"
  }
  case "$OS-$ARCH" in
    windows-x64)
      if [ "$USE_BTBN" = 0 ]; then
        build_from_source
      else
        EXT="zip"; LATEST="ffmpeg-n8.1-latest-win64-lgpl-8.1"; PINNED_ASSET="$PINNED_WIN_ASSET"
        # the asset: OMP_FFMPEG_ASSET, else the pinned one for the pinned tag, else the `-latest-` name (unpinned runs)
        if [ -n "${OMP_FFMPEG_ASSET:-}" ]; then ASSET="$OMP_FFMPEG_ASSET"
        elif [ "$BTBN_TAG" = "$PINNED_TAG" ] && [ -n "$PINNED_TAG" ]; then ASSET="$PINNED_ASSET"
        else ASSET="$LATEST.$EXT"; fi
        NAME="${ASSET%.$EXT}"
        if [ "$UNPINNED" = 1 ]; then
          [ -z "${GITHUB_ACTIONS:-}" ] || { echo "error: OMP_FFMPEG_UNPINNED is for local experiments and is refused in CI" >&2; exit 1; }
          [ -n "$BTBN_TAG" ] || BTBN_TAG=latest
          BTBN="https://github.com/BtbN/FFmpeg-Builds/releases/download/$BTBN_TAG"
          WANT=""
        else
          case "$BTBN_TAG" in ""|latest) echo "error: no pinned BtbN release. Run '$0 --pin autobuild-YYYY-MM-DD-HH-MM', review the output, put the tag in PINNED_TAG and the lines in pinned_sha (or set OMP_FFMPEG_TAG and OMP_FFMPEG_SHA256 for one run; OMP_FFMPEG_UNPINNED=1 for a local experiment)" >&2; exit 1 ;; esac
          WANT="${OMP_FFMPEG_SHA256:-$(pinned_sha "$BTBN_TAG" "$ASSET")}"
          [ -n "$WANT" ] || { echo "error: no SHA-256 pinned for $ASSET of release $BTBN_TAG: run '$0 --pin $BTBN_TAG', review it and add the line to pinned_sha (or set OMP_FFMPEG_SHA256)" >&2; exit 1; }
        fi
        W="$DEPS/ffmpeg-dl"; rm -rf "$W"; mkdir -p "$W"
        echo "== downloading $ASSET ($BTBN_TAG)"
        curl -fL --retry 3 -o "$W/pkg.$EXT" "$BTBN/$ASSET"
        SHA="$(openssl dgst -sha256 "$W/pkg.$EXT" 2>/dev/null | awk '{print $NF}')"
        [ -n "$SHA" ] || SHA="$(shasum -a 256 "$W/pkg.$EXT" | awk '{print $1}')"
        if [ -n "$WANT" ]; then
          [ "$(printf '%s' "$SHA" | tr 'A-F' 'a-f')" = "$(printf '%s' "$WANT" | tr 'A-F' 'a-f')" ] || { rm -rf "$W"; echo "error: SHA-256 of $ASSET is $SHA, pinned $WANT: refusing the download" >&2; exit 1; }
          VERIFIED="matches the pinned SHA-256"
        else
          VERIFIED="NOT pinned (OMP_FFMPEG_UNPINNED, local experiment)"
          if curl -fsL --retry 3 -o "$W/checksums.sha256" "$BTBN/checksums.sha256" && grep -qi "$SHA  *$ASSET" "$W/checksums.sha256"; then
            VERIFIED="not pinned (OMP_FFMPEG_UNPINNED); matches checksums.sha256 of the release"
          else
            warn "SHA-256 $SHA of $ASSET is not confirmed by checksums.sha256 of release $BTBN_TAG; continuing (OMP_FFMPEG_UNPINNED)"
          fi
        fi
        ( cd "$W" && { unzip -q pkg.zip || 7z x -y pkg.zip >/dev/null; } )
        SRC="$(find "$W" -type f -name "ffmpeg$EXE" | head -1)"
        [ -n "$SRC" ] || { echo "error: no ffmpeg in the downloaded archive" >&2; exit 1; }
        cp "$SRC" "$DEST/ffmpeg$EXE"
        # BtbN's archive carries its LICENSE.txt (licenses of the build and of the libraries it contains): keep it
        LIC="$(find "$W" -type f -name 'LICENSE*' | head -1)"
        [ -n "$LIC" ] || { rm -rf "$W"; echo "error: the BtbN archive has no LICENSE file: the notices of the libraries in the static build cannot be shipped" >&2; exit 1; }
        cp "$LIC" "$DEST/LICENSE-BtbN.txt"
        printf 'This ffmpeg is the unmodified LGPL build %s (release %s, SHA-256 of the archive %s, %s) of\nhttps://github.com/BtbN/FFmpeg-Builds, built from FFmpeg release branch n8.1 (https://git.ffmpeg.org/ffmpeg.git).\nIt is a static build: it contains third-party libraries under their own licenses (%s).\nLicense of FFmpeg in this build: LGPL, version as printed by `ffmpeg -version` (2.1 or later, or 3 or later).\nIt is run as a separate program and can be replaced by any other ffmpeg.\n' "$NAME" "$BTBN_TAG" "$SHA" "$VERIFIED" "see LICENSE-BtbN.txt" > "$DEST/SOURCE.txt"
        rm -rf "$W"
      fi ;;
    linux-*|macos-*)
      build_from_source ;;
    *) echo "error: no LGPL ffmpeg available for $OS-$ARCH (install ffmpeg on the machine instead)" >&2; exit 1 ;;
  esac
  check "$DEST/ffmpeg$EXE"
fi
echo "== ffmpeg: $DEST/ffmpeg$EXE"
[ -n "${GITHUB_ENV:-}" ] && echo "OMP_FFMPEG_DIR=$DEST" >> "$GITHUB_ENV"
exit 0
