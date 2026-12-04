#!/usr/bin/env bash
# Provides an LGPL build of the stand-alone `ffmpeg` program for the MP4 export of the animations (the GUI runs it as a
# separate process; scripts/package.sh bundles it into lib/ffmpeg). Never a GPL or nonfree build.
#
#   Linux x86_64, Windows x86_64  the static LGPL build of BtbN/FFmpeg-Builds (n8.1 release branch, "lgpl" flavour)
#   macOS                         built from the ffmpeg.org source tarball with a minimal LGPL configuration (no
#                                 external libraries): PNG decoder, MP4 muxer, VideoToolbox H.264 encoder (the
#                                 hardware / OS encoder, no libx264) and the built-in MPEG-4 encoder
#
# The LGPL builds have no libx264: H.264 comes from the platform encoders (VideoToolbox, Media Foundation, VAAPI /
# NVENC, which the app tries in turn); without one the app falls back to MPEG-4 part 2 in the .mp4 container. This is
# the expected result of the Linux packages on machines without VAAPI / NVENC, and accepted: libx264 would make the
# bundled build GPL. For H.264 there, replace lib/ffmpeg/ffmpeg with an ffmpeg that has libx264 (the app prefers the
# bundled copy and uses the PATH only when the package has none).
#
# BtbN replaces the assets of its rolling releases: a SHA-256 that does not match the release's checksums.sha256
# (an asset changed between the two downloads, or checksums not updated yet) is reported as a warning (a GitHub
# Actions ::warning:: annotation in CI) and recorded in SOURCE.txt; it does not fail the build. The archive must still
# pass the license and MP4 encoding check below.
#
# Usage: scripts/fetch_ffmpeg.sh [dest-dir]        (default: build/ffmpeg)
#   OMP_FFMPEG_VERSION   source version for the macOS build (default 7.1.1)
# Result: <dest>/ffmpeg[.exe], <dest>/SOURCE.txt (where the source of the build is), and the license text copied by
# scripts/package.sh from licenses/ffmpeg. If GITHUB_ENV is set, OMP_FFMPEG_DIR is appended to it. Idempotent: an
# existing, working <dest>/ffmpeg is kept.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/build/ffmpeg}"
DEPS="$ROOT/build/deps"
FF_VER="${OMP_FFMPEG_VERSION:-7.1.1}"
# BtbN publishes a rolling `latest` release and dated `autobuild-YYYY-MM-DD-HH-MM` releases; for a reproducible package set
# OMP_FFMPEG_BTBN_TAG to a dated tag. The tag and the SHA-256 of the archive (checked against the checksums.sha256 of the
# same release) are recorded in SOURCE.txt.
BTBN_TAG="${OMP_FFMPEG_BTBN_TAG:-latest}"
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
  case "$OS-$ARCH" in
    linux-x64|windows-x64)
      if [ "$OS" = linux ]; then NAME="ffmpeg-n8.1-latest-linux64-lgpl-8.1"; EXT="tar.xz"; else NAME="ffmpeg-n8.1-latest-win64-lgpl-8.1"; EXT="zip"; fi
      W="$DEPS/ffmpeg-dl"; rm -rf "$W"; mkdir -p "$W"
      echo "== downloading $NAME.$EXT"
      curl -fL --retry 3 -o "$W/pkg.$EXT" "$BTBN/$NAME.$EXT"
      SHA="$(openssl dgst -sha256 "$W/pkg.$EXT" 2>/dev/null | awk '{print $NF}')"
      [ -n "$SHA" ] || SHA="$(shasum -a 256 "$W/pkg.$EXT" | awk '{print $1}')"
      VERIFIED="checked against checksums.sha256 of the release"
      if curl -fsL --retry 3 -o "$W/checksums.sha256" "$BTBN/checksums.sha256" && [ -s "$W/checksums.sha256" ]; then
        if ! grep -qi "$SHA  *$NAME.$EXT" "$W/checksums.sha256"; then
          VERIFIED="NOT verified: did not match checksums.sha256 of the release (asset changed)"
          warn "SHA-256 $SHA of $NAME.$EXT does not match checksums.sha256 of release $BTBN_TAG (BtbN replaced the asset?); continuing"
        fi
      else
        VERIFIED="NOT verified: no checksums.sha256 in the release"
        warn "no checksums.sha256 in release $BTBN_TAG, archive not verified"
      fi
      if [ "$EXT" = zip ]; then
        ( cd "$W" && { unzip -q pkg.zip || 7z x -y pkg.zip >/dev/null; } )
      else
        ( cd "$W" && tar xf pkg.tar.xz )
      fi
      SRC="$(find "$W" -type f -name "ffmpeg$EXE" | head -1)"
      [ -n "$SRC" ] || { echo "error: no ffmpeg in the downloaded archive" >&2; exit 1; }
      cp "$SRC" "$DEST/ffmpeg$EXE"
      # BtbN's archive carries its LICENSE.txt (licenses of the build and of the libraries it contains): keep it
      LIC="$(find "$W" -type f -name 'LICENSE*' | head -1)"; [ -n "$LIC" ] && cp "$LIC" "$DEST/LICENSE-BtbN.txt"
      printf 'This ffmpeg is the unmodified LGPL build %s (release %s, SHA-256 of the archive %s, %s) of\nhttps://github.com/BtbN/FFmpeg-Builds, built from FFmpeg release branch n8.1 (https://git.ffmpeg.org/ffmpeg.git).\nIt is a static build: it contains third-party libraries under their own licenses (%s).\nLicense of FFmpeg in this build: LGPL, version as printed by `ffmpeg -version` (2.1 or later, or 3 or later).\nIt is run as a separate program and can be replaced by any other ffmpeg.\n' "$NAME" "$BTBN_TAG" "$SHA" "$VERIFIED" "$([ -n "$LIC" ] && echo 'see LICENSE-BtbN.txt' || echo 'their notices are NOT included in the BtbN archive')" > "$DEST/SOURCE.txt"
      rm -rf "$W" ;;
    macos-*)
      W="$DEPS/ffmpeg-src"; mkdir -p "$W"
      if [ ! -d "$W/ffmpeg-$FF_VER" ]; then
        echo "== downloading ffmpeg-$FF_VER source"
        curl -fL --retry 3 -o "$W/src.tar.xz" "https://ffmpeg.org/releases/ffmpeg-$FF_VER.tar.xz"
        ( cd "$W" && tar xf src.tar.xz && rm src.tar.xz )
      fi
      B="$DEPS/ffmpeg-build"; mkdir -p "$B"
      JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
      echo "== building ffmpeg-$FF_VER (LGPL, VideoToolbox, no external libraries)"
      ( cd "$B" && "$W/ffmpeg-$FF_VER/configure" --prefix="$B/inst" \
          --disable-gpl --disable-nonfree --disable-version3 --disable-autodetect --disable-doc --disable-debug --disable-network \
          --disable-everything --disable-ffplay --disable-ffprobe --enable-ffmpeg --enable-videotoolbox \
          --enable-protocol=file --enable-demuxer=image2,lavfi --enable-muxer=image2 --enable-zlib --enable-encoder=png --enable-decoder=png --enable-parser=png \
          --enable-encoder=h264_videotoolbox,mpeg4 --enable-muxer=mp4 \
          --enable-filter=scale,format,null,fps,color,testsrc --enable-indev=lavfi --enable-decoder=wrapped_avframe \
        && make -j"$JOBS" ffmpeg )
      cp "$B/ffmpeg" "$DEST/ffmpeg"
      strip "$DEST/ffmpeg" 2>/dev/null || true
      codesign --force --sign - "$DEST/ffmpeg" >/dev/null 2>&1 || true   # strip invalidates the linker's ad-hoc signature (arm64 needs one)
      printf 'This ffmpeg is FFmpeg %s built from the unmodified source https://ffmpeg.org/releases/ffmpeg-%s.tar.xz with\n  configure --disable-gpl --disable-nonfree --disable-autodetect --disable-everything --enable-videotoolbox\n  (see scripts/fetch_ffmpeg.sh for the full options). LGPL 2.1 or later; it is run as a separate program and can be replaced\n  by any other ffmpeg.\n' "$FF_VER" "$FF_VER" > "$DEST/SOURCE.txt" ;;
    *) echo "error: no LGPL ffmpeg available for $OS-$ARCH (install ffmpeg on the machine instead)" >&2; exit 1 ;;
  esac
  check "$DEST/ffmpeg$EXE"
fi
echo "== ffmpeg: $DEST/ffmpeg$EXE"
[ -n "${GITHUB_ENV:-}" ] && echo "OMP_FFMPEG_DIR=$DEST" >> "$GITHUB_ENV"
exit 0
