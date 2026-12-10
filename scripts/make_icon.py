#!/usr/bin/env python3
"""Generates the OpenMultiPhysics application icons from omp/assets/logo-icon.svg.

The icon is a rounded square (deep navy to ocean teal) framing the circular four-element
multiphysics crest (Water, Earth, Fire, Air in clockwise order).

Outputs (committed, so a build does not need Python or an SVG rasterizer):
  omp/assets/icon.png        512 x 512, used at run time (eframe window icon) and for the Linux package
  omp/assets/icon-1024.png   1024 x 1024, source of the macOS .icns that scripts/package.sh builds with iconutil
  omp/assets/omp.ico         16 .. 256 px, embedded into omp.exe by omp/build.rs (Windows taskbar / Explorer)

Supported SVG rasterizers (checked in order, no Python packages required):
  rsvg-convert, resvg, inkscape, or macOS built-in qlmanage.

Usage: python3 scripts/make_icon.py
"""
import os
import shutil
import struct
import subprocess
import tempfile
import zlib

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "omp", "assets")
SVG = os.path.join(OUT, "logo-icon.svg")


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

        def png_for(s):
            if s not in cache:
                print(f"rendering {s}x{s}", flush=True)
                cache[s] = render_svg_png(rasterizer, SVG, s, tmpdir)
            return cache[s]

        for name, s in (("icon.png", 512), ("icon-1024.png", 1024)):
            with open(os.path.join(OUT, name), "wb") as f:
                f.write(png_for(s))

        sizes = [16, 24, 32, 48, 64, 128, 256]
        images = []
        for s in sizes:
            png = png_for(s)
            if s >= 128:
                images.append((s, png))
            else:
                w, h, rows = decode_png_rgba(png)
                if w != s or h != s:
                    raise ValueError(f"Expected {s}x{s} PNG, got {w}x{h}")
                images.append((s, dib_bytes(s, rows)))

        ico = struct.pack("<HHH", 0, 1, len(images))
        off = 6 + 16 * len(images)
        body = b""
        for s, data in images:
            ico += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), off)
            off += len(data)
            body += data
        with open(os.path.join(OUT, "omp.ico"), "wb") as f:
            f.write(ico + body)

    print("wrote", ", ".join(os.path.join("omp/assets", n) for n in ("icon.png", "icon-1024.png", "omp.ico")))


if __name__ == "__main__":
    main()
