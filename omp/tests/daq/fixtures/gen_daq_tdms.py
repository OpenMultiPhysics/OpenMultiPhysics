#!/usr/bin/env python3
"""Writes the TDMS fixtures of the DAQ reader tests from the public description of the NI TDMS file format
("TDMS File Format Internal Structure": lead-in, meta data, raw data index, properties, raw data).  Only struct is used.

  daq_tdms_segments.tdms     three segments: meta + data, data only (meta data reused), a new object list with an
                             unchanged raw data index; the last segment has next-segment offset 0xFF..FF
                             (file not closed); channels f64, i16, u32, f32, i64; waveform and string properties,
                             a time stamp, an escaped quote in a channel name
  daq_tdms_endian.tdms       segment 1: big-endian interleaved f32 channels; segment 2: little-endian interleaved
                             i16 channels; segment 3: big-endian contiguous f64 + i32 channels
  daq_tdms_daqmx.tdms        DAQmx raw data (format changing scalers) with linear scales, i16 and i32 raw types

Usage: gen_daq_tdms.py <output directory>
"""
import os, struct, sys

TOC_META, TOC_NEW, TOC_RAW, TOC_INTER, TOC_BE, TOC_DAQMX = 1 << 1, 1 << 2, 1 << 3, 1 << 5, 1 << 6, 1 << 7
T = dict(i8=1, i16=2, i32=3, i64=4, u8=5, u16=6, u32=7, u64=8, f32=9, f64=10, string=0x20, bool=0x21, ts=0x44)
FMT = {1: "b", 2: "h", 3: "i", 4: "q", 5: "B", 6: "H", 7: "I", 8: "Q", 9: "f", 10: "d"}

class Seg:
    def __init__(self, toc):
        self.toc, self.be = toc, bool(toc & TOC_BE)
        self.meta = bytearray()
        self.nobj = 0

    def e(self):
        return ">" if self.be else "<"

    def s(self, text):
        b = text.encode()
        return struct.pack(self.e() + "I", len(b)) + b

    def prop(self, name, kind, value):
        out = self.s(name) + struct.pack(self.e() + "I", T[kind])
        if kind == "string":
            out += self.s(value)
        elif kind == "ts":
            secs, frac = value
            out += struct.pack(self.e() + "Qq", frac, secs)       # fraction of 2^-64 s first, then seconds since 1904
        else:
            out += struct.pack(self.e() + FMT[T[kind]], value)
        return out

    def obj(self, path, index, props):
        """index: None (no raw data), 'same' (0), or (kind, count)."""
        e = self.e()
        m = self.s(path)
        if index is None:
            m += struct.pack(e + "I", 0xFFFFFFFF)
        elif index == "same":
            m += struct.pack(e + "I", 0)
        else:
            kind, count = index
            m += struct.pack(e + "IIIQ", 20, T[kind], 1, count)
        m += struct.pack(e + "I", len(props))
        for p in props:
            m += self.prop(*p)
        self.meta += m
        self.nobj += 1

    def raw_obj_daqmx(self, path, count, scaler, stride, props):
        """scaler: (daqmx type code, byte offset within the stride)."""
        e = self.e()
        m = self.s(path) + struct.pack(e + "I", 0x69120000)
        m += struct.pack(e + "IIQI", 0xFFFFFFFF, 1, count, 1)
        m += struct.pack(e + "IIIII", scaler[0], 0, scaler[1], 0, 0)
        m += struct.pack(e + "II", 1, stride)
        m += struct.pack(e + "I", len(props))
        for p in props:
            m += self.prop(*p)
        self.meta += m
        self.nobj += 1

    def build(self, raw, last=False):
        e = self.e()
        meta = struct.pack(e + "I", self.nobj) + bytes(self.meta) if self.toc & TOC_META else b""
        nxt = 0xFFFFFFFFFFFFFFFF if last else len(meta) + len(raw)
        return b"TDSm" + struct.pack("<I", self.toc) + struct.pack(e + "IQQ", 4713, nxt, len(meta)) + meta + raw

def pk(be, kind, vals):
    return b"".join(struct.pack((">" if be else "<") + FMT[T[kind]], v) for v in vals)

# ----------------------------------------------------------------------------------------- segments fixture
def segments_fixture():
    ch1 = [0.5, -1.25, 2.0, 4.5, 8.0, -16.0]          # f64, 3 segments x 2 values
    ch2 = [-3, 7, 300, -300]                          # i16
    ch3 = [4000000000, 1, 0, 65536]                   # u32
    ch4 = [0.25, -0.5, 1.5, 100.0]                    # f32
    ch5 = [-9000000000, 9000000000, 1, -1]            # i64
    s1 = Seg(TOC_META | TOC_NEW | TOC_RAW)
    s1.obj("/", None, [("name", "string", "spec fixture"), ("version", "i32", 2)])
    s1.obj("/'Wave'", None, [("description", "string", "three segments")])
    s1.obj("/'Wave'/'Ch1'", ("f64", 2), [("unit_string", "string", "V"), ("wf_start_offset", "f64", -0.001),
                                        ("wf_increment", "f64", 0.0005),
                                        ("wf_start_time", "ts", (3660681600, 1 << 63))])
    s1.obj("/'Wave'/'Ch2'", ("i16", 2), [("unit_string", "string", "counts"), ("wf_increment", "f64", 0.0005)])
    s1.obj("/'Wave'/'Ch3'", ("u32", 2), [])
    s1.obj("/'Wave'/'Ch4'", ("f32", 2), [("unit_string", "string", "m/s^2")])
    s1.obj("/'Wave'/'Ch''5'", ("i64", 2), [])
    raw1 = pk(0, "f64", ch1[0:2]) + pk(0, "i16", ch2[0:2]) + pk(0, "u32", ch3[0:2]) + pk(0, "f32", ch4[0:2]) \
        + pk(0, "i64", ch5[0:2])
    # segment 2: raw data only, the objects and indices of segment 1 stay valid
    s2 = Seg(TOC_RAW)
    raw2 = pk(0, "f64", ch1[2:4]) + pk(0, "i16", ch2[2:4]) + pk(0, "u32", ch3[2:4]) + pk(0, "f32", ch4[2:4]) \
        + pk(0, "i64", ch5[2:4])
    # segment 3: new object list with Ch1 only, raw data index unchanged, file not closed
    s3 = Seg(TOC_META | TOC_NEW | TOC_RAW)
    s3.obj("/'Wave'/'Ch1'", "same", [])
    raw3 = pk(0, "f64", ch1[4:6])
    data = s1.build(raw1) + s2.build(raw2) + s3.build(raw3, last=True)
    return data, dict(ch1=ch1, ch2=ch2, ch3=ch3, ch4=ch4, ch5=ch5)

# ------------------------------------------------------------------------------------------- endian fixture
def endian_fixture():
    be_a = [1.5, -2.5, 3.5]; be_b = [100.0, 200.0, -300.0]
    le_a = [-1, 2, -3, 4]; le_b = [1000, -2000, 3000, -4000]
    cb_a = [0.1, 0.2, 0.30000000000000004]; cb_b = [-7, 8, -9]
    s1 = Seg(TOC_META | TOC_NEW | TOC_RAW | TOC_INTER | TOC_BE)
    s1.obj("/'BE'/'a'", ("f32", 3), [("wf_increment", "f64", 0.25), ("unit_string", "string", "K")])
    s1.obj("/'BE'/'b'", ("f32", 3), [])
    raw1 = b"".join(pk(1, "f32", [be_a[k]]) + pk(1, "f32", [be_b[k]]) for k in range(3))
    s2 = Seg(TOC_META | TOC_NEW | TOC_RAW | TOC_INTER)
    s2.obj("/'LE'/'a'", ("i16", 4), [("wf_increment", "f64", 1e-3), ("wf_start_offset", "f64", 5.0)])
    s2.obj("/'LE'/'b'", ("i16", 4), [])
    raw2 = b"".join(pk(0, "i16", [le_a[k]]) + pk(0, "i16", [le_b[k]]) for k in range(4))
    s3 = Seg(TOC_META | TOC_NEW | TOC_RAW | TOC_BE)
    s3.obj("/'BC'/'time'", ("f64", 3), [("unit_string", "string", "s")])
    s3.obj("/'BC'/'a'", ("f64", 3), [("unit_string", "string", "bar")])
    s3.obj("/'BC'/'b'", ("i32", 3), [])
    raw3 = pk(1, "f64", [0.0, 0.5, 1.5]) + pk(1, "f64", cb_a) + pk(1, "i32", cb_b)
    data = s1.build(raw1) + s2.build(raw2) + s3.build(raw3)
    return data, dict(be_a=be_a, be_b=be_b, le_a=le_a, le_b=le_b, cb_a=cb_a, cb_b=cb_b)

# -------------------------------------------------------------------------------------------- DAQmx fixture
def daqmx_fixture():
    ai0 = [-32768, -1, 0, 32767]                       # i16 raw
    ai1 = [-100000, 0, 1, 100000]                      # i32 raw
    s = Seg(TOC_META | TOC_NEW | TOC_RAW | TOC_DAQMX)
    s.obj("/'Dev1'", None, [])
    s.raw_obj_daqmx("/'Dev1'/'ai0'", 4, (3, 0), 8,
                    [("unit_string", "string", "V"), ("NI_Scale[0]_Linear_Slope", "f64", 0.0003125),
                     ("NI_Scale[0]_Linear_Y_Intercept", "f64", -1.0), ("wf_increment", "f64", 0.001)])
    s.raw_obj_daqmx("/'Dev1'/'ai1'", 4, (5, 4), 8,
                    [("unit_string", "string", "N"), ("NI_Scale[0]_Linear_Slope", "f64", 2.0),
                     ("NI_Scale[0]_Linear_Y_Intercept", "f64", 0.5), ("wf_increment", "f64", 0.001)])
    raw = b"".join(struct.pack("<hxxi", ai0[k], ai1[k]) for k in range(4))
    assert len(raw) == 32
    return s.build(raw), dict(ai0=[-1.0 + 0.0003125 * v for v in ai0], ai1=[0.5 + 2.0 * v for v in ai1])

if __name__ == "__main__":
    out = sys.argv[1]
    for name, (b, exp) in {"daq_tdms_segments.tdms": segments_fixture(), "daq_tdms_endian.tdms": endian_fixture(),
                           "daq_tdms_daqmx.tdms": daqmx_fixture()}.items():
        open(os.path.join(out, name), "wb").write(b)
        print(name, len(b))
        for k, v in exp.items():
            print("  ", k, "=", v)
