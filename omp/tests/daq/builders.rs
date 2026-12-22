//! Byte-level writers of the DAQ file formats, built per the public specifications, so that the readers are checked
//! against independently constructed files (NI TDMS 2.0 and ASAM MDF 4).

use std::io::Write;

// ----------------------------------------------------------------------------------------------- TDMS

pub const TOC_META: u32 = 1 << 1;
pub const TOC_NEW_OBJ: u32 = 1 << 2;
pub const TOC_RAW: u32 = 1 << 3;
pub const TOC_INTERLEAVED: u32 = 1 << 5;
pub const TOC_BIG_ENDIAN: u32 = 1 << 6;
pub const TOC_DAQMX: u32 = 1 << 7;

pub enum Pv {
    Str(&'static str),
    F64(f64),
    I32(i32),
}

pub enum Idx {
    /// no raw data (file, group)
    None,
    /// same index as the previous segment
    Same,
    /// numeric data: TDMS data type code and values per chunk
    Num(u32, u64),
    /// DAQmx format-changing scaler: raw type code (3 = i16), values, byte offset, stride
    Daqmx(u32, u64, u32, u32),
}

pub struct Obj {
    pub path: &'static str,
    pub index: Idx,
    pub props: Vec<(&'static str, Pv)>,
}

struct W {
    b: Vec<u8>,
    be: bool,
}

impl W {
    fn u32(&mut self, v: u32) {
        self.b.extend_from_slice(&if self.be { v.to_be_bytes() } else { v.to_le_bytes() });
    }
    fn u64(&mut self, v: u64) {
        self.b.extend_from_slice(&if self.be { v.to_be_bytes() } else { v.to_le_bytes() });
    }
    fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }
    fn string(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.b.extend_from_slice(s.as_bytes());
    }
}

/// One TDMS segment: lead-in, meta data of `objs` (when `toc` has the meta data flag) and the raw data bytes.
pub fn tdms_segment(toc: u32, objs: &[Obj], raw: &[u8]) -> Vec<u8> {
    let be = toc & TOC_BIG_ENDIAN != 0;
    let mut m = W { b: Vec::new(), be };
    if toc & TOC_META != 0 {
        m.u32(objs.len() as u32);
        for o in objs {
            m.string(o.path);
            match &o.index {
                Idx::None => m.u32(0xFFFF_FFFF),
                Idx::Same => m.u32(0),
                Idx::Num(dtype, n) => {
                    m.u32(20);
                    m.u32(*dtype);
                    m.u32(1);
                    m.u64(*n);
                }
                Idx::Daqmx(raw_type, n, off, stride) => {
                    m.u32(0x6912_0000);
                    m.u32(0xFFFF_FFFF);
                    m.u32(1);
                    m.u64(*n);
                    m.u32(1); // scalers
                    m.u32(*raw_type);
                    m.u32(0); // raw buffer index
                    m.u32(*off);
                    m.u32(0); // sample bit offset
                    m.u32(0); // scale id
                    m.u32(1); // raw data widths
                    m.u32(*stride);
                }
            }
            m.u32(o.props.len() as u32);
            for (k, v) in &o.props {
                m.string(k);
                match v {
                    Pv::Str(s) => {
                        m.u32(0x20);
                        m.string(s);
                    }
                    Pv::F64(x) => {
                        m.u32(0x0A);
                        m.f64(*x);
                    }
                    Pv::I32(x) => {
                        m.u32(3);
                        m.u32(*x as u32);
                    }
                }
            }
        }
    }
    let meta_len = m.b.len() as u64;
    let mut out = W { b: Vec::new(), be };
    out.b.extend_from_slice(b"TDSm");
    out.b.extend_from_slice(&toc.to_le_bytes()); // the ToC mask is always little endian
    out.u32(4713);
    out.u64(meta_len + raw.len() as u64);
    out.u64(meta_len);
    out.b.extend_from_slice(&m.b);
    out.b.extend_from_slice(raw);
    out.b
}

pub fn f64s(v: &[f64], be: bool) -> Vec<u8> {
    v.iter().flat_map(|x| if be { x.to_be_bytes() } else { x.to_le_bytes() }).collect()
}
pub fn f32s(v: &[f32], be: bool) -> Vec<u8> {
    v.iter().flat_map(|x| if be { x.to_be_bytes() } else { x.to_le_bytes() }).collect()
}
pub fn i32s(v: &[i32], be: bool) -> Vec<u8> {
    v.iter().flat_map(|x| if be { x.to_be_bytes() } else { x.to_le_bytes() }).collect()
}
pub fn i16s(v: &[i16], be: bool) -> Vec<u8> {
    v.iter().flat_map(|x| if be { x.to_be_bytes() } else { x.to_le_bytes() }).collect()
}

// ----------------------------------------------------------------------------------------------- MDF4

/// Incremental MDF 4 file writer: blocks are appended and addressed by their file offset.
pub struct Mf4 {
    pub buf: Vec<u8>,
}

impl Mf4 {
    /// Identification block and an empty header block at offset 64 (patched by [`Mf4::finish`]).
    pub fn new() -> Mf4 {
        let mut buf = vec![0u8; 64];
        buf[..8].copy_from_slice(b"MDF     ");
        buf[8..16].copy_from_slice(b"4.10    ");
        buf[16..24].copy_from_slice(b"OMPTEST ");
        let mut m = Mf4 { buf };
        let off = m.block(b"##HD", &[0; 6], &[0u8; 32]);
        assert_eq!(off, 64);
        m
    }

    /// Appends a block (8-byte aligned) and returns its offset.
    pub fn block(&mut self, id: &[u8; 4], links: &[u64], data: &[u8]) -> u64 {
        while self.buf.len() % 8 != 0 {
            self.buf.push(0);
        }
        let off = self.buf.len() as u64;
        let len = 24 + 8 * links.len() + data.len();
        self.buf.extend_from_slice(id);
        self.buf.extend_from_slice(&[0; 4]);
        self.buf.extend_from_slice(&(len as u64).to_le_bytes());
        self.buf.extend_from_slice(&(links.len() as u64).to_le_bytes());
        for l in links {
            self.buf.extend_from_slice(&l.to_le_bytes());
        }
        self.buf.extend_from_slice(data);
        off
    }

    pub fn text(&mut self, s: &str) -> u64 {
        let mut d = s.as_bytes().to_vec();
        d.push(0);
        self.block(b"##TX", &[], &d)
    }

    /// Conversion block: type (1 linear, 2 rational, 4 / 5 table), values, unit text link.
    pub fn conversion(&mut self, cc_type: u8, vals: &[f64], unit: &str) -> u64 {
        let unit_tx = if unit.is_empty() { 0 } else { self.text(unit) };
        let mut d = vec![0u8; 24];
        d[0] = cc_type;
        d[6..8].copy_from_slice(&(vals.len() as u16).to_le_bytes());
        for v in vals {
            d.extend_from_slice(&v.to_le_bytes());
        }
        // links: name, unit, comment, inverse
        self.block(b"##CC", &[0, unit_tx, 0, 0], &d)
    }

    /// Channel block. `next` is the offset of the following channel (0 = last).
    #[allow(clippy::too_many_arguments)]
    pub fn channel(
        &mut self,
        next: u64,
        name: &str,
        unit: &str,
        cc: u64,
        cn_type: u8,
        data_type: u8,
        byte_offset: u32,
        bit_count: u32,
    ) -> u64 {
        let name_tx = self.text(name);
        let unit_tx = if unit.is_empty() { 0 } else { self.text(unit) };
        let mut d = vec![0u8; 72];
        d[0] = cn_type;
        d[1] = if cn_type == 2 { 1 } else { 0 };
        d[2] = data_type;
        d[4..8].copy_from_slice(&byte_offset.to_le_bytes());
        d[8..12].copy_from_slice(&bit_count.to_le_bytes());
        // links: next, composition, name, source, conversion, data, unit, comment
        self.block(b"##CN", &[next, 0, name_tx, 0, cc, 0, unit_tx, 0], &d)
    }

    /// Channel group block.
    pub fn group(&mut self, name: &str, first_cn: u64, record_id: u64, cycles: u64, data_bytes: u32) -> u64 {
        let name_tx = self.text(name);
        let mut d = vec![0u8; 32];
        d[0..8].copy_from_slice(&record_id.to_le_bytes());
        d[8..16].copy_from_slice(&cycles.to_le_bytes());
        d[24..28].copy_from_slice(&data_bytes.to_le_bytes());
        // links: next cg, first cn, acquisition name, acquisition source, sample reduction, comment
        self.block(b"##CG", &[0, first_cn, name_tx, 0, 0, 0], &d)
    }

    /// Data group block over channel groups (`cg_first` chain built by the caller through `next` patching: pass the first).
    pub fn data_group(&mut self, next_dg: u64, cg_first: u64, data: u64, rec_id_size: u8) -> u64 {
        let mut d = vec![0u8; 8];
        d[0] = rec_id_size;
        self.block(b"##DG", &[next_dg, cg_first, data, 0], &d)
    }

    /// Sets the `cg_cg_next` link of a channel group.
    pub fn link_groups(&mut self, cg: u64, next: u64) {
        let o = cg as usize + 24;
        self.buf[o..o + 8].copy_from_slice(&next.to_le_bytes());
    }

    pub fn dt(&mut self, payload: &[u8]) -> u64 {
        self.block(b"##DT", &[], payload)
    }

    /// Zlib-compressed data block of a DT payload; `transpose` = record size for the transposition variant.
    pub fn dz(&mut self, payload: &[u8], transpose: Option<usize>) -> u64 {
        let (zip_type, param, stored): (u8, u32, Vec<u8>) = match transpose {
            Some(w) => {
                let rows = payload.len() / w;
                let mut t = vec![0u8; payload.len()];
                for r in 0..rows {
                    for c in 0..w {
                        t[c * rows + r] = payload[r * w + c];
                    }
                }
                t[rows * w..].copy_from_slice(&payload[rows * w..]);
                (1, w as u32, t)
            }
            None => (0, 0, payload.to_vec()),
        };
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&stored).unwrap();
        let comp = enc.finish().unwrap();
        let mut d = Vec::new();
        d.extend_from_slice(b"DT");
        d.push(zip_type);
        d.push(0);
        d.extend_from_slice(&param.to_le_bytes());
        d.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        d.extend_from_slice(&(comp.len() as u64).to_le_bytes());
        d.extend_from_slice(&comp);
        self.block(b"##DZ", &[], &d)
    }

    /// Links the header to the first data group and returns the file bytes.
    pub fn finish(mut self, first_dg: u64) -> Vec<u8> {
        let o = 64 + 24;
        self.buf[o..o + 8].copy_from_slice(&first_dg.to_le_bytes());
        self.buf
    }
}
