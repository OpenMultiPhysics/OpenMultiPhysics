#!/usr/bin/env python3
"""Checks that PNG files of `omp-cli render` are not blank (standard library only).

usage: ci_check_png.py <file.png> [...]

Decodes 8-bit grey / RGB / RGBA PNGs (what omp writes), and fails when a file cannot be decoded, has fewer than 8
distinct pixel values, or when one value covers more than 99.5 % of the pixels.
"""
import struct
import sys
import zlib

CHANNELS = {0: 1, 2: 3, 4: 2, 6: 4}


def decode(path):
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG file")
    pos, idat, ihdr = 8, b"", None
    while pos + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    if ihdr is None:
        raise ValueError("no IHDR chunk")
    w, h, depth, ctype, _, _, interlace = ihdr
    if depth != 8 or ctype not in CHANNELS or interlace:
        raise ValueError(f"unsupported PNG (depth {depth}, color type {ctype}, interlace {interlace})")
    bpp = CHANNELS[ctype]
    stride = w * bpp
    raw = zlib.decompress(idat)
    if len(raw) != h * (stride + 1):
        raise ValueError("size of the pixel data does not match the header")
    prev = bytearray(stride)
    pixels = []
    for y in range(h):
        off = y * (stride + 1)
        ft = raw[off]
        row = bytearray(raw[off + 1:off + 1 + stride])
        if ft == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 255
        elif ft == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif ft == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 255
        elif ft == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 255
        elif ft != 0:
            raise ValueError(f"bad filter type {ft}")
        pixels.append(bytes(row))
        prev = row
    return w, h, bpp, pixels


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    bad = 0
    for path in sys.argv[1:]:
        try:
            w, h, bpp, rows = decode(path)
            counts = {}
            for row in rows:
                for i in range(0, len(row), bpp):
                    k = row[i:i + bpp]
                    counts[k] = counts.get(k, 0) + 1
            total = w * h
            top = max(counts.values())
            ok = len(counts) >= 8 and top <= 0.995 * total
            print(f"{path}: {w}x{h}, {len(counts)} distinct pixel values, most common {100.0 * top / total:.1f} %: {'ok' if ok else 'BLANK'}")
            bad |= not ok
        except Exception as e:  # noqa: BLE001
            print(f"{path}: {e}")
            bad = 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
