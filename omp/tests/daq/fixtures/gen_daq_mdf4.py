#!/usr/bin/env python3
"""Writes the MDF 4.10 fixtures of the DAQ reader tests, straight from the public ASAM MDF 4 block layout
(as documented e.g. in the asammdf project documentation).  Only struct.pack and zlib are used.

  daq_mdf4_sorted.mf4    one sorted data group, 8 channels of different data types, linear / rational /
                         table conversions, a bit field, an invalidation bit, little and big endian
  daq_mdf4_unsorted.mf4  unsorted data group (1 byte record ids), two interleaved channel groups
  daq_mdf4_dz_hl.mf4     sorted data group stored as HL -> DL -> two DZ blocks (deflate + transposition)

Usage: gen_daq_mdf4.py <output directory>
"""
import struct, sys, zlib, os

def pad8(n):
    return (n + 7) & ~7

class File:
    def __init__(self, version=b"4.10    "):
        self.buf = bytearray()
        ident = b"MDF     " + version + b"pyfix   " + b"\0" * 4 + struct.pack("<H", 410) + b"\0" * 30 \
            + struct.pack("<HH", 0, 0)
        assert len(ident) == 64, len(ident)
        self.buf += ident

    def tell(self):
        return len(self.buf)

    def block(self, bid, links, data):
        """Appends a block (8 byte aligned) and returns its file offset."""
        while len(self.buf) % 8:
            self.buf.append(0)
        off = len(self.buf)
        length = 24 + 8 * len(links) + len(data)
        self.buf += bid + b"\0" * 4 + struct.pack("<QQ", length, len(links))
        for l in links:
            self.buf += struct.pack("<Q", l)
        self.buf += data
        return off

    def patch_link(self, block_off, k, value):
        struct.pack_into("<Q", self.buf, block_off + 24 + 8 * k, value)

    def tx(self, text):
        return self.block(b"##TX", [], text.encode() + b"\0") if text else 0

def cc(f, cc_type, vals, unit=""):
    data = struct.pack("<BBHHH", cc_type, 0, 0, 0, len(vals)) + struct.pack("<dd", 0.0, 0.0)
    data += b"".join(struct.pack("<d", v) for v in vals)
    return f.block(b"##CC", [0, f.tx(unit), 0, 0], data)

def cn(f, name, unit, cn_type, sync, dtype, bit_off, byte_off, bits, conv=0, flags=0, inval_pos=0):
    data = struct.pack("<BBBBIIII", cn_type, sync, dtype, bit_off, byte_off, bits, flags, inval_pos)
    data += struct.pack("<BBH", 0, 0, 0) + struct.pack("<6d", 0, 0, 0, 0, 0, 0)
    assert len(data) == 72
    return f.block(b"##CN", [0, 0, f.tx(name), 0, conv, 0, f.tx(unit), 0], data)

def chain(f, offs):
    for a, b in zip(offs, offs[1:]):
        f.patch_link(a, 0, b)
    return offs[0]

def cg(f, name, first_cn, record_id, cycles, data_bytes, inval_bytes=0):
    data = struct.pack("<QQHHIII", record_id, cycles, 0, 0, 0, data_bytes, inval_bytes)
    assert len(data) == 32
    return f.block(b"##CG", [0, first_cn, f.tx(name), 0, 0, 0], data)

def dg(f, first_cg, data_link, rec_id_size):
    return f.block(b"##DG", [0, first_cg, data_link, 0], struct.pack("<B", rec_id_size) + b"\0" * 7)

def new_file_with_hd(version=b"4.10    "):
    f = File(version)
    data = struct.pack("<QhhBBBB", 1_700_000_000_000_000_000, 0, 0, 0, 0, 0, 0) + struct.pack("<dd", 0.0, 0.0)
    h = f.block(b"##HD", [0, 0, 0, 0, 0, 0], data)
    assert h == 64
    fh = f.block(b"##FH", [0, 0], struct.pack("<QhhB", 1_700_000_000_000_000_000, 0, 0, 0) + b"\0" * 3)
    f.patch_link(h, 1, fh)
    return f

# ------------------------------------------------------------------------------------------ sorted fixture
def sorted_fixture():
    f = new_file_with_hd()
    # record: time f64 LE @0, speed u16 LE @8, torque i16 BE @10, temp f32 LE @12, press f64 BE @16,
    #         flags 4 bit field (bit offset 2) @24, rat u8 @25, tab u8 @26 | invalidation byte @27
    time = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    speed_raw = [0, 1000, 2000, 40000, 65535, 12345]
    torque_raw = [-200, -1, 0, 100, 32767, -32768]
    torque_invalid = [False, False, False, True, False, False]
    temp = [-1.5, 0.0, 21.75, 100.125, 1000.0, -273.15]
    press = [101.325, 0.0, -1.0e-3, 250000.5, 1.0e-9, 3.0]
    flags_v = [0, 3, 7, 15, 8, 1]
    rat_raw = [0, 1, 2, 3, 4, 5]
    tab_raw = [0, 5, 10, 15, 20, 25]
    recs = bytearray()
    for k in range(6):
        recs += struct.pack("<d", time[k]) + struct.pack("<H", speed_raw[k]) + struct.pack(">h", torque_raw[k])
        recs += struct.pack("<f", temp[k]) + struct.pack(">d", press[k])
        recs += struct.pack("B", 0xC1 | (flags_v[k] << 2)) + struct.pack("BB", rat_raw[k], tab_raw[k])
        recs += struct.pack("B", 0x01 if torque_invalid[k] else 0x00)
    assert len(recs) == 28 * 6
    conv_speed = cc(f, 1, [-40.0, 0.0625], "rpm")                       # phys = -40 + 0.0625 raw
    conv_torque = cc(f, 1, [12.5, -0.125], "")                          # phys = 12.5 - 0.125 raw
    conv_rat = cc(f, 2, [1, 0, 0, 0, 1, 1])                             # x^2 / (x + 1)
    conv_tab = cc(f, 4, [0, 0, 10, 100, 20, 150])                       # table with interpolation
    chans = [
        cn(f, "time", "s", 2, 1, 4, 0, 0, 64),
        cn(f, "speed", "", 0, 0, 0, 0, 8, 16, conv_speed),              # unit only from the CC block
        cn(f, "torque", "Nm", 0, 0, 3, 0, 10, 16, conv_torque, flags=0x2, inval_pos=0),
        cn(f, "temp", "degC", 0, 0, 4, 0, 12, 32),
        cn(f, "press", "kPa", 0, 0, 5, 0, 16, 64),
        cn(f, "flags", "", 0, 0, 0, 2, 24, 4),
        cn(f, "rat", "", 0, 0, 0, 0, 25, 8, conv_rat),
        cn(f, "tab", "", 0, 0, 0, 0, 26, 8, conv_tab),
    ]
    first = chain(f, chans)
    g = cg(f, "Engine", first, 0, 6, 27, 1)
    dt = f.block(b"##DT", [], bytes(recs))
    d = dg(f, g, dt, 0)
    f.patch_link(64, 0, d)
    expected = dict(
        time=time,
        speed=[-40.0 + 0.0625 * r for r in speed_raw],
        torque=[float("nan") if inv else 12.5 - 0.125 * r for r, inv in zip(torque_raw, torque_invalid)],
        temp=temp, press=press, flags=[float(v) for v in flags_v],
        rat=[r * r / (r + 1.0) for r in rat_raw],
        tab=[0.0, 50.0, 100.0, 125.0, 150.0, 150.0],
    )
    return bytes(f.buf), expected

# ---------------------------------------------------------------------------------------- unsorted fixture
def unsorted_fixture():
    f = new_file_with_hd()
    # group "Fast" (record id 1): time f64 LE @0, counter u32 LE @8        (12 bytes)
    # group "Slow" (record id 2): time f64 LE @0, vib f32 BE @8, code u16 BE @12 (14 bytes)
    fast_t = [0.0, 0.01, 0.02, 0.03, 0.04]
    fast_c = [4_000_000_000, 1, 0, 123456789, 4294967295]
    slow_t = [0.0, 0.025]
    slow_v = [-0.5, 9.8125]
    slow_c = [0x0102, 0xFFFE]
    order = [("F", 0), ("F", 1), ("S", 0), ("F", 2), ("F", 3), ("S", 1), ("F", 4)]
    recs = bytearray()
    for g, k in order:
        if g == "F":
            recs += b"\x01" + struct.pack("<dI", fast_t[k], fast_c[k])
        else:
            recs += b"\x02" + struct.pack("<d", slow_t[k]) + struct.pack(">f", slow_v[k]) + struct.pack(">H", slow_c[k])
    c1 = chain(f, [cn(f, "time", "s", 2, 1, 4, 0, 0, 64), cn(f, "counter", "", 0, 0, 0, 0, 8, 32)])
    g1 = cg(f, "Fast", c1, 1, 5, 12)
    c2 = chain(f, [cn(f, "time", "s", 2, 1, 4, 0, 0, 64), cn(f, "vib", "g", 0, 0, 5, 0, 8, 32),
                   cn(f, "code", "", 0, 0, 1, 0, 12, 16)])
    g2 = cg(f, "Slow", c2, 2, 2, 14)
    f.patch_link(g1, 0, g2)
    dt = f.block(b"##DT", [], bytes(recs))
    d = dg(f, g1, dt, 1)
    f.patch_link(64, 0, d)
    return bytes(f.buf), dict(fast_t=fast_t, fast_c=fast_c, slow_t=slow_t, slow_v=slow_v, slow_c=slow_c)

# ------------------------------------------------------------------------------- HL -> DL -> DZ fixture
def dz_block(f, payload, record_size):
    # transposition: the matrix [records x record_size] is stored column by column
    rows = len(payload) // record_size
    tr = bytearray(len(payload))
    for r in range(rows):
        for c in range(record_size):
            tr[c * rows + r] = payload[r * record_size + c]
    comp = zlib.compress(bytes(tr), 9)
    data = b"DT" + struct.pack("<BBIQQ", 1, 0, record_size, len(payload), len(comp)) + comp
    return f.block(b"##DZ", [], data)

def dz_fixture():
    f = new_file_with_hd()
    # record: time f64 LE @0, cnt i32 LE @8, x f32 LE @12 (16 bytes); 6 records, 3 per DZ block
    time = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    cnt = [-2_000_000_000, -1, 0, 1, 7, 2_000_000_000]
    x = [0.125, -8.5, 1024.0, 3.5, -0.0625, 6.0]
    recs = b"".join(struct.pack("<dif", time[k], cnt[k], x[k]) for k in range(6))
    z0 = dz_block(f, recs[:48], 16)
    z1 = dz_block(f, recs[48:], 16)
    dl = f.block(b"##DL", [0, z0, z1], struct.pack("<B3sIQ", 1, b"\0\0\0", 2, 48))
    hl = f.block(b"##HL", [dl], struct.pack("<HB5s", 0, 1, b"\0" * 5))
    conv = cc(f, 1, [1.0, 2.0], "")                                      # phys = 1 + 2 raw
    c = chain(f, [cn(f, "time", "s", 2, 1, 4, 0, 0, 64), cn(f, "cnt", "ticks", 0, 0, 2, 0, 8, 32, conv),
                  cn(f, "x", "m", 0, 0, 4, 0, 12, 32)])
    g = cg(f, "Cmp", c, 0, 6, 16)
    d = dg(f, g, hl, 0)
    f.patch_link(64, 0, d)
    return bytes(f.buf), dict(time=time, cnt=[1.0 + 2.0 * v for v in cnt], x=x)

def lit(v):
    return "[" + ", ".join("f64::NAN" if v != v else repr(float(a)) for a in v) + "]"

if __name__ == "__main__":
    out = sys.argv[1]
    for name, (b, exp) in {"daq_mdf4_sorted.mf4": sorted_fixture(), "daq_mdf4_unsorted.mf4": unsorted_fixture(),
                           "daq_mdf4_dz_hl.mf4": dz_fixture()}.items():
        open(os.path.join(out, name), "wb").write(b)
        print(name, len(b))
        for k, v in exp.items():
            print("  ", k, "=", lit(v) if isinstance(v, list) else v)
