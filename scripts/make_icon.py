#!/usr/bin/env python3
"""Generates the OpenMultiPhysics application icon (pure standard library, no PIL needed).

The icon is a rounded square (deep blue to teal) with a small model map: three wired nodes, one connection drawn
as a wave. Everything is rendered analytically (signed distance fields, one-pixel anti-aliasing) at each size, so
the small sizes are crisp.

Outputs (committed, so a build does not need Python):
  omp/assets/icon.png        512 x 512, used at run time (eframe window icon) and for the Linux package
  omp/assets/icon-1024.png   1024 x 1024, source of the macOS .icns that scripts/package.sh builds with iconutil
  omp/assets/omp.ico         16 .. 256 px, embedded into omp.exe by omp/build.rs (Windows taskbar / Explorer)

Usage: python3 scripts/make_icon.py
"""
import math
import os
import struct
import zlib

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "omp", "assets")


def smooth(d, w):
    """coverage of a shape whose signed distance at the pixel centre is d (negative inside), pixel width w"""
    t = 0.5 - d / w
    return 0.0 if t <= 0 else 1.0 if t >= 1 else t * t * (3 - 2 * t)


def seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def rrect_dist(px, py, cx, cy, hx, hy, r):
    qx, qy = abs(px - cx) - hx + r, abs(py - cy) - hy + r
    return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r


# node centres and colours of the model map
TOP = (0.50, 0.285)
LEFT = (0.275, 0.665)
RIGHT = (0.725, 0.665)
ORANGE = (255, 150, 40)
CYAN = (70, 215, 235)
LIME = (160, 235, 110)
WIRE = (240, 247, 252)
WAVE_AMP = 0.058
WAVE_CYCLES = 1.5


def wave_y(x):
    u = (x - LEFT[0]) / (RIGHT[0] - LEFT[0])
    return LEFT[1] + WAVE_AMP * math.sin(2 * math.pi * WAVE_CYCLES * u) * math.sin(math.pi * u) ** 0.5


def wave_dist(px, py):
    if px < LEFT[0] - 0.05 or px > RIGHT[0] + 0.05:
        return 1.0
    x = min(max(px, LEFT[0]), RIGHT[0])
    h = 1e-3
    slope = (wave_y(min(x + h, RIGHT[0])) - wave_y(max(x - h, LEFT[0]))) / (2 * h)
    return abs(py - wave_y(x)) / math.sqrt(1 + slope * slope) if LEFT[0] <= px <= RIGHT[0] else math.hypot(px - x, py - wave_y(x))


def over(dst, src, a):
    """dst = (r, g, b, alpha) straight alpha, src colour with coverage a"""
    if a <= 0:
        return dst
    ra = dst[3]
    oa = a + ra * (1 - a)
    return tuple((src[i] * a + dst[i] * ra * (1 - a)) / oa for i in range(3)) + (oa,)


def pixel(px, py, w):
    d = rrect_dist(px, py, 0.5, 0.5, 0.455, 0.455, 0.215)
    cov = smooth(d, w)
    if cov <= 0:
        return (0, 0, 0, 0.0)
    t = min(max((px * 0.45 + py * 0.9) / 1.35, 0.0), 1.0)
    bg = (int(16 + (14 - 16) * t), int(34 + (118 - 34) * t), int(76 + (150 - 76) * t))
    glow = max(0.0, 1.0 - math.hypot(px - 0.3, py - 0.12) / 0.55) * 0.16   # soft highlight at the top left
    bg = tuple(min(255, c + 255 * glow * 0.35) for c in bg)
    out = bg + (1.0,)
    wire_w = 0.026
    for a, b in ((TOP, LEFT), (TOP, RIGHT)):
        out = over(out, WIRE, smooth(seg_dist(px, py, a[0], a[1], b[0], b[1]) - wire_w / 2, w) * 0.92)
    out = over(out, WIRE, smooth(wave_dist(px, py) - wire_w / 2, w) * 0.92)
    for (cx, cy), col in ((TOP, ORANGE), (LEFT, CYAN), (RIGHT, LIME)):
        r = math.hypot(px - cx, py - cy)
        out = over(out, (12, 28, 62), smooth(r - 0.118, w) * 0.55)       # dark halo
        out = over(out, WIRE, smooth(r - 0.098, w))                      # white ring
        out = over(out, col, smooth(r - 0.072, w))                       # coloured core
        out = over(out, (255, 255, 255), smooth(math.hypot(px - cx + 0.02, py - cy + 0.022) - 0.02, w) * 0.45)
    return (out[0], out[1], out[2], out[3] * cov)


def render(size):
    w = 1.0 / size
    rows = []
    for j in range(size):
        py = (j + 0.5) / size
        row = bytearray()
        for i in range(size):
            r, g, b, a = pixel((i + 0.5) / size, py, w)
            row += bytes((int(r + 0.5), int(g + 0.5), int(b + 0.5), int(a * 255 + 0.5)))
        rows.append(bytes(row))
    return rows


def png_bytes(size, rows):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + r for r in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def dib_bytes(size, rows):
    """classic ICO image: BITMAPINFOHEADER (height doubled), bottom-up BGRA pixels, 1-bit AND mask"""
    hdr = struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0, 0, 0, 0, 0, 0)
    px = bytearray()
    for r in reversed(rows):
        for i in range(size):
            R, G, B, A = r[4 * i:4 * i + 4]
            px += bytes((B, G, R, A))
    mask_row = ((size + 31) // 32) * 4
    return hdr + bytes(px) + bytes(mask_row * size)


def main():
    os.makedirs(OUT, exist_ok=True)
    cache = {}

    def rows_for(s):
        if s not in cache:
            print(f"rendering {s}x{s}", flush=True)
            cache[s] = render(s)
        return cache[s]

    for name, s in (("icon.png", 512), ("icon-1024.png", 1024)):
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(png_bytes(s, rows_for(s)))
    sizes = [16, 24, 32, 48, 64, 128, 256]
    images = [(s, png_bytes(s, rows_for(s)) if s >= 128 else dib_bytes(s, rows_for(s))) for s in sizes]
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
