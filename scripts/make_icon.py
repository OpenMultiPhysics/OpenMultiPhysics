#!/usr/bin/env python3
"""Generates the OpenMultiPhysics application icons from assets/logo-icon.svg.

The icon is a rounded square (deep navy to ocean teal) framing the circular four-element
multiphysics crest (Water, Earth, Fire, Air in clockwise order) on a transparent background.

Outputs (committed, so a build does not need Python or an SVG rasterizer):
  assets/icon.png        512 x 512, used at run time (eframe window icon) and as Linux PNG fallback
  assets/icon-1024.png   1024 x 1024, source of the macOS .icns that scripts/package.sh builds with iconutil
  assets/omp.ico         16 .. 256 px, embedded into omp.exe by omp/build.rs (Windows taskbar / Explorer)

Linux packages also install assets/logo-icon.svg directly into hicolor/scalable/apps/ so
freedesktop taskbars and launchers use the vector SVG natively.

Supported SVG rasterizers (checked in order, no Python packages required):
  rsvg-convert, resvg, inkscape, or macOS built-in qlmanage.

Usage: python3 scripts/make_icon.py
"""
import math
import os
import shutil
import struct
import subprocess
import tempfile
import zlib

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "assets")
SVG = os.path.join(OUT, "logo-icon.svg")

# Normalized geometry of the rounded-square tile in assets/logo-icon.svg (viewBox 24 24 464 464: full bleed, rx=108).
TILE_HALF = 232.0 / 464.0
TILE_RADIUS = 108.0 / 464.0


def find_rasterizer():
    for name in ("rsvg-convert", "resvg", "inkscape", "qlmanage"):
        path = shutil.which(name)
        if path:
            return name, path
    raise RuntimeError(
        "No SVG rasterizer found. Install rsvg-convert (librsvg), resvg, or inkscape "
        "(macOS uses built-in qlmanage automatically)."
    )


def render_svg_png(rasterizer, svg_path, size, tmpdir):
    """Render svg_path to an RGBA PNG of size x size and return its raw PNG bytes."""
    name, exe = rasterizer
    out_png = os.path.join(tmpdir, f"icon_{size}.png")
    if name == "rsvg-convert":
        subprocess.run([exe, "-w", str(size), "-h", str(size), "-o", out_png, svg_path], check=True)
    elif name == "resvg":
        subprocess.run([exe, "-w", str(size), "-h", str(size), svg_path, out_png], check=True)
    elif name == "inkscape":
        subprocess.run([exe, "--export-type=png", f"--export-width={size}", f"--export-height={size}",
                        f"--export-filename={out_png}", svg_path], check=True)
    elif name == "qlmanage":
        sub = os.path.join(tmpdir, f"ql_{size}")
        os.makedirs(sub, exist_ok=True)
        subprocess.run([exe, "-t", "-s", str(size), "-o", sub, svg_path],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out_png = os.path.join(sub, os.path.basename(svg_path) + ".png")
    else:
        raise RuntimeError(f"Unsupported rasterizer: {name}")
    with open(out_png, "rb") as f:
        return f.read()


def paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def decode_png_rgba(data):
    """Pure-stdlib decoder for non-interlaced 8-bit RGB/RGBA PNGs -> (width, height, list[bytes])."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a PNG file")
    pos = 8
    w = h = color_type = bit_depth = None
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        tag = data[pos + 4:pos + 8]
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8 or comp != 0 or filt != 0 or interlace != 0 or color_type not in (2, 6):
                raise ValueError(f"Unsupported PNG format: depth={bit_depth} type={color_type} interlace={interlace}")
        elif tag == b"IDAT":
            idat += chunk
        elif tag == b"IEND":
            break
    bpp = 4 if color_type == 6 else 3
    stride = w * bpp
    raw = zlib.decompress(bytes(idat))
    rows = []
    prev = bytes(stride)
    idx = 0
    for _ in range(h):
        ftype = raw[idx]
        idx += 1
        scan = bytearray(raw[idx:idx + stride])
        idx += stride
        if ftype == 1:  # Sub
            for i in range(bpp, stride):
                scan[i] = (scan[i] + scan[i - bpp]) & 0xFF
        elif ftype == 2:  # Up
            for i in range(stride):
                scan[i] = (scan[i] + prev[i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                a = scan[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                a = scan[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + paeth(a, b, c)) & 0xFF
        elif ftype != 0:
            raise ValueError(f"Unknown PNG filter type {ftype}")
        prev = bytes(scan)
        if bpp == 4:
            rows.append(prev)
        else:
            rgba = bytearray()
            for i in range(0, stride, 3):
                rgba += prev[i:i + 3] + b"\xff"
            rows.append(bytes(rgba))
    return w, h, rows


def encode_png_rgba(size, rows):
    """Pure-stdlib encoder for 8-bit RGBA PNGs."""
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + r for r in rows)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def rrect_dist(px, py, hx, hy, r):
    qx = abs(px - 0.5) - hx + r
    qy = abs(py - 0.5) - hy + r
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r


def smooth(d, w):
    t = 0.5 - d / w
    return 0.0 if t <= 0.0 else 1.0 if t >= 1.0 else t * t * (3.0 - 2.0 * t)


def strip_white_matte(size, rows):
    """If the rasterizer (e.g. macOS qlmanage) composited onto an opaque white background,
    apply the exact analytic rounded-square alpha mask and un-blend edge pixels against white
    so corners are pure transparent (0, 0, 0, 0) with zero white fringe."""
    if rows[0][3] == 0:
        return rows  # already transparent
    bg_r, bg_g, bg_b = rows[0][0], rows[0][1], rows[0][2]
    px_w = 1.0 / size
    out_rows = []
    for j in range(size):
        py = (j + 0.5) / size
        src = rows[j]
        dst = bytearray(size * 4)
        for i in range(size):
            px = (i + 0.5) / size
            d = rrect_dist(px, py, TILE_HALF, TILE_HALF, TILE_RADIUS)
            # Crisp 0.75 px anti-aliased edge: reaches 1.0 at d = -0.5 px (keeping full-bleed
            # straight edges 100% opaque) and 0.0 at d = +0.25 px (clipping outer white matte).
            cov = smooth(d + 0.125 * px_w, 0.75 * px_w)
            off = 4 * i
            if cov <= 0.0:
                continue  # (0, 0, 0, 0)
            r, g, b = src[off], src[off + 1], src[off + 2]
            if cov < 1.0:
                # Un-blend foreground from opaque background matte: C_out = cov*C_fg + (1-cov)*C_bg
                inv = 1.0 / max(cov, 0.25)
                r = min(255, max(0, int((r - (1.0 - cov) * bg_r) * inv + 0.5)))
                g = min(255, max(0, int((g - (1.0 - cov) * bg_g) * inv + 0.5)))
                b = min(255, max(0, int((b - (1.0 - cov) * bg_b) * inv + 0.5)))
            dst[off] = r
            dst[off + 1] = g
            dst[off + 2] = b
            dst[off + 3] = int(cov * 255.0 + 0.5)
        out_rows.append(bytes(dst))
    return out_rows


def dib_bytes(size, rows):
    """Classic ICO image: BITMAPINFOHEADER (height doubled), bottom-up BGRA pixels, 1-bit AND mask."""
    hdr = struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, 0, 0, 0, 0, 0)
    px = bytearray()
    for r in reversed(rows):
        for i in range(size):
            R, G, B, A = r[4 * i:4 * i + 4]
            px += bytes((B, G, R, A))
    mask_row = ((size + 31) // 32) * 4
    return hdr + bytes(px) + bytes(mask_row * size)


def main():
    if not os.path.isfile(SVG):
        raise FileNotFoundError(f"Source SVG not found: {SVG}")
    rasterizer = find_rasterizer()
    print(f"using {rasterizer[0]} to render {os.path.relpath(SVG, ROOT)}", flush=True)
    os.makedirs(OUT, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="omp_icon_") as tmpdir:
        cache = {}

        def rendered_for(s):
            """Returns (png_bytes, rgba_rows) guaranteed to have transparent corners."""
            if s not in cache:
                print(f"rendering {s}x{s}", flush=True)
                raw_png = render_svg_png(rasterizer, SVG, s, tmpdir)
                w, h, rows = decode_png_rgba(raw_png)
                if w != s or h != s:
                    raise ValueError(f"Expected {s}x{s} PNG, got {w}x{h}")
                clean_rows = strip_white_matte(s, rows)
                clean_png = raw_png if clean_rows is rows else encode_png_rgba(s, clean_rows)
                cache[s] = (clean_png, clean_rows)
            return cache[s]

        for name, s in (("icon.png", 512), ("icon-1024.png", 1024)):
            png, _ = rendered_for(s)
            with open(os.path.join(OUT, name), "wb") as f:
                f.write(png)

        sizes = [16, 24, 32, 48, 64, 128, 256]
        images = []
        for s in sizes:
            png, rows = rendered_for(s)
            images.append((s, png if s >= 128 else dib_bytes(s, rows)))

        ico = struct.pack("<HHH", 0, 1, len(images))
        off = 6 + 16 * len(images)
        body = b""
        for s, data in images:
            ico += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), off)
            off += len(data)
            body += data
        with open(os.path.join(OUT, "omp.ico"), "wb") as f:
            f.write(ico + body)

    print("wrote", ", ".join(os.path.join("assets", n) for n in ("icon.png", "icon-1024.png", "omp.ico")))


if __name__ == "__main__":
    main()
