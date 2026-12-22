//! NI TDMS 2.0 reader.
//!
//! A file is a sequence of segments. Each segment starts with a 28 byte lead-in
//!
//! ```text
//! "TDSm" | ToC mask u32 | version u32 (4712 / 4713) | next segment offset u64 | raw data offset u64
//! ```
//!
//! (offsets count from the end of the lead-in; `0xFFFF_FFFF_FFFF_FFFF` as next segment offset means
//! "until the end of the file"). The ToC mask holds `kTocMetaData` (bit 1), `kTocNewObjList` (bit 2),
//! `kTocRawData` (bit 3), `kTocInterleavedData` (bit 5), `kTocBigEndian` (bit 6) and
//! `kTocDaqmxRawData` (bit 7). The meta data lists objects (`/'group'/'channel'`) with their raw data
//! index (data type, number of values per chunk; `0` = same as the previous segment, `0xFFFFFFFF` =
//! no data, `0x69120000` / `0x69130000` = DAQmx format-changing / digital-line scalers) and properties.
//! The raw data holds one or more chunks; a chunk stores the values of the active channels either
//! contiguously (all values of channel 1, then channel 2, ...) or interleaved (sample by sample).
//!
//! Timing follows the waveform properties `wf_start_offset` and `wf_increment` of a channel; a channel
//! without them uses the group's channel named `Time` / `time` / `t` of equal length when there is one.
//! The channel unit is the property `unit_string`. DAQmx raw values are scaled with the first linear
//! scale (`NI_Scale[0]_Linear_Slope` / `NI_Scale[0]_Linear_Y_Intercept`) when the properties exist.

use super::{DaqChannel, DaqFile, DaqFormat, DaqGroup};
use std::collections::BTreeMap;

const TOC_META: u32 = 1 << 1;
const TOC_NEW_OBJ: u32 = 1 << 2;
const TOC_RAW: u32 = 1 << 3;
const TOC_INTERLEAVED: u32 = 1 << 5;
const TOC_BIG_ENDIAN: u32 = 1 << 6;
const TOC_DAQMX: u32 = 1 << 7;
const NO_RAW_DATA: u32 = 0xFFFF_FFFF;
const DAQMX_FORMAT_CHANGING: u32 = 0x6912_0000;
const DAQMX_DIGITAL_LINE: u32 = 0x6913_0000;

/// TDMS data type codes handled by the reader.
const TDS_STRING: u32 = 0x20;
const TDS_BOOL: u32 = 0x21;
const TDS_TIMESTAMP: u32 = 0x44;
const TDS_DAQMX: u32 = 0xFFFF_FFFF;

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
    be: bool,
}

impl<'a> Rd<'a> {
    fn new(b: &'a [u8], p: usize, be: bool) -> Rd<'a> {
        Rd { b, p, be }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p + n > self.b.len() {
            return Err(format!("TDMS meta data truncated at byte {} (need {n} more)", self.p));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        let a = [s[0], s[1], s[2], s[3]];
        Ok(if self.be { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) })
    }

    fn u64(&mut self) -> Result<u64, String> {
        let s = self.take(8)?;
        let a = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
        Ok(if self.be { u64::from_be_bytes(a) } else { u64::from_le_bytes(a) })
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        let s = self.take(n)?;
        Ok(String::from_utf8_lossy(s).to_string())
    }
}

/// Size in bytes of one value of TDMS data type `t` (0 for variable-size or unsupported types).
fn type_size(t: u32) -> usize {
    match t {
        1 | 5 | TDS_BOOL => 1,
        2 | 6 => 2,
        3 | 7 | 9 | 0x19 => 4,
        4 | 8 | 10 | 0x1A => 8,
        TDS_TIMESTAMP => 16,
        _ => 0,
    }
}

/// Decodes one numeric value (type `t`) from `b` (exactly `type_size(t)` bytes).
fn decode_value(t: u32, b: &[u8], be: bool) -> f64 {
    macro_rules! rd {
        ($ty:ty, $n:expr) => {{
            let mut a = [0u8; $n];
            a.copy_from_slice(&b[..$n]);
            if be { <$ty>::from_be_bytes(a) } else { <$ty>::from_le_bytes(a) }
        }};
    }
    match t {
        1 => b[0] as i8 as f64,
        2 => rd!(i16, 2) as f64,
        3 => rd!(i32, 4) as f64,
        4 => rd!(i64, 8) as f64,
        5 | TDS_BOOL => b[0] as f64,
        6 => rd!(u16, 2) as f64,
        7 => rd!(u32, 4) as f64,
        8 => rd!(u64, 8) as f64,
        9 | 0x19 => rd!(f32, 4) as f64,
        10 | 0x1A => rd!(f64, 8),
        TDS_TIMESTAMP => {
            // u64 fraction (2^-64 s) then i64 seconds since 1904-01-01
            let mut fa = [0u8; 8];
            let mut sa = [0u8; 8];
            fa.copy_from_slice(&b[..8]);
            sa.copy_from_slice(&b[8..16]);
            let (frac, secs) = if be {
                (u64::from_be_bytes(fa), i64::from_be_bytes(sa))
            } else {
                (u64::from_le_bytes(fa), i64::from_le_bytes(sa))
            };
            secs as f64 + frac as f64 / 18_446_744_073_709_551_616.0
        }
        _ => f64::NAN,
    }
}

/// DAQmx raw data types (scaler `data type` field) to `(size, TDMS type code)`.
fn daqmx_type(t: u32) -> Option<(usize, u32)> {
    Some(match t {
        0 => (1, 5),
        1 => (1, 1),
        2 => (2, 6),
        3 => (2, 2),
        4 => (4, 7),
        5 => (4, 3),
        6 => (8, 8),
        7 => (8, 4),
        8 => (4, 9),
        9 => (8, 10),
        _ => return None,
    })
}

#[derive(Clone, Debug, Default)]
struct Scaler {
    /// TDMS type code of the raw value, its size, byte offset inside the stride
    code: u32,
    size: usize,
    offset: usize,
    /// index of the raw buffer the value lives in (channels of one buffer share its stride-wide records)
    buffer: usize,
}

#[derive(Clone, Debug)]
struct RawIndex {
    dtype: u32,
    n_values: u64,
    /// total byte size of string data (data type string only)
    str_bytes: u64,
    /// DAQmx: scaler and raw data width (stride) of the raw buffer the scaler refers to
    scaler: Option<Scaler>,
    stride: usize,
}

#[derive(Clone, Debug, Default)]
struct Obj {
    path: String,
    props: BTreeMap<String, String>,
    index: Option<RawIndex>,
    values: Vec<f64>,
    is_string: bool,
}

/// Splits `/'group'/'channel'` into its names (`''` inside a name is an escaped quote).
fn split_path(path: &str) -> Vec<String> {
    let mut out = Vec::new();
    let ch: Vec<char> = path.chars().collect();
    let mut i = 0usize;
    while i < ch.len() {
        if ch[i] == '\'' {
            i += 1;
            let mut cur = String::new();
            while i < ch.len() {
                if ch[i] == '\'' {
                    if i + 1 < ch.len() && ch[i + 1] == '\'' {
                        cur.push('\'');
                        i += 2;
                        continue;
                    }
                    break;
                }
                cur.push(ch[i]);
                i += 1;
            }
            out.push(cur);
        }
        i += 1;
    }
    out
}

fn timestamp_text(frac: u64, secs: i64) -> String {
    // seconds since 1904-01-01 00:00:00 UTC (kept as text: "<seconds>.<fraction>")
    let f = frac as f64 / 18_446_744_073_709_551_616.0;
    format!("{}", secs as f64 + f)
}

fn read_property(r: &mut Rd) -> Result<(String, String), String> {
    let name = r.string()?;
    let t = r.u32()?;
    let val = match t {
        TDS_STRING => r.string()?,
        TDS_TIMESTAMP => {
            let frac = r.u64()?;
            let secs = r.u64()? as i64;
            timestamp_text(frac, secs)
        }
        0 => String::new(),
        _ => {
            let n = type_size(t);
            if n == 0 {
                return Err(format!("TDMS property '{name}' has unsupported data type {t:#x}"));
            }
            let raw = r.take(n)?;
            let v = decode_value(t, raw, r.be);
            if t == TDS_BOOL { (v != 0.0).to_string() } else { format!("{v}") }
        }
    };
    Ok((name, val))
}

fn read_index(r: &mut Rd, first: u32) -> Result<RawIndex, String> {
    if first == DAQMX_FORMAT_CHANGING || first == DAQMX_DIGITAL_LINE {
        let _dtype = r.u32()?; // 0xFFFFFFFF
        let _dim = r.u32()?;
        let n_values = r.u64()?;
        let n_scalers = r.u32()? as usize;
        let mut scalers = Vec::new();
        for _ in 0..n_scalers {
            let raw_type = r.u32()?;
            let buffer = r.u32()? as usize;
            let byte_off = r.u32()? as usize;
            let _bitmap = r.u32()?;
            let _scale_id = r.u32()?;
            let (size, code) =
                daqmx_type(raw_type).ok_or_else(|| format!("unsupported DAQmx raw data type {raw_type}"))?;
            scalers.push(Scaler { code, size, offset: byte_off, buffer });
        }
        // one raw data width (record size in bytes) per raw buffer
        let n_widths = r.u32()? as usize;
        let mut widths = Vec::new();
        for _ in 0..n_widths {
            widths.push(r.u32()? as usize);
        }
        let scaler = scalers.into_iter().next();
        let stride = scaler.as_ref().and_then(|s| widths.get(s.buffer)).or(widths.first()).copied().unwrap_or(0);
        Ok(RawIndex { dtype: TDS_DAQMX, n_values, str_bytes: 0, scaler, stride })
    } else {
        // `first` is the length of the index information; data type, dimension (1), number of values
        let dtype = r.u32()?;
        let _dim = r.u32()?;
        let n_values = r.u64()?;
        let str_bytes = if dtype == TDS_STRING { r.u64()? } else { 0 };
        Ok(RawIndex { dtype, n_values, str_bytes, scaler: None, stride: 0 })
    }
}

/// Bytes one chunk takes for an object (contiguous layout).
fn chunk_bytes(ix: &RawIndex) -> usize {
    if ix.dtype == TDS_STRING {
        ix.str_bytes as usize + 4 * ix.n_values as usize
    } else if ix.dtype == TDS_DAQMX {
        ix.stride * ix.n_values as usize
    } else {
        type_size(ix.dtype) * ix.n_values as usize
    }
}

/// Reads a TDMS file from `bytes`.
pub fn read_tdms(name: &str, bytes: &[u8]) -> Result<DaqFile, String> {
    if bytes.len() < 28 {
        return Err("TDMS file shorter than one lead-in".into());
    }
    let mut file = DaqFile::new(DaqFormat::Tdms, name);
    // object registry in order of first appearance, and the active list of the previous segment
    let mut objs: Vec<Obj> = Vec::new();
    let mut by_path: BTreeMap<String, usize> = BTreeMap::new();
    let mut active: Vec<usize> = Vec::new();
    let mut pos = 0usize;
    let mut seg_no = 0usize;

    while pos + 28 <= bytes.len() {
        if &bytes[pos..pos + 4] != b"TDSm" {
            if seg_no == 0 {
                return Err("not a TDMS file (missing 'TDSm' tag)".into());
            }
            file.warnings.push(format!("segment {seg_no}: trailing bytes without a 'TDSm' tag ignored"));
            break;
        }
        let toc = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]);
        let be = toc & TOC_BIG_ENDIAN != 0;
        let mut lead = Rd::new(bytes, pos + 8, be);
        let _version = lead.u32()?;
        let next_off = lead.u64()?;
        let raw_off = lead.u64()?;
        let meta_start = pos + 28;
        let seg_end = if next_off == u64::MAX {
            bytes.len()
        } else {
            let e = meta_start as u64 + next_off;
            if e as usize > bytes.len() {
                file.warnings.push(format!("segment {seg_no}: truncated file, data read up to the end"));
                bytes.len()
            } else {
                e as usize
            }
        };
        let raw_start = (meta_start as u64).saturating_add(raw_off).min(seg_end as u64) as usize;

        if toc & TOC_META != 0 {
            let mut r = Rd::new(bytes, meta_start, be);
            let n_obj = r.u32()? as usize;
            let mut listed: Vec<usize> = Vec::new();
            for _ in 0..n_obj {
                let path = r.string()?;
                let oi = *by_path.entry(path.clone()).or_insert_with(|| {
                    objs.push(Obj { path: path.clone(), ..Default::default() });
                    objs.len() - 1
                });
                let first = r.u32()?;
                if first == NO_RAW_DATA {
                    objs[oi].index = None;
                } else if first == 0 {
                    // same index as in the previous segment (must exist)
                    if objs[oi].index.is_none() {
                        return Err(format!("segment {seg_no}: object '{path}' reuses a raw data index it never had"));
                    }
                } else {
                    let ix = read_index(&mut r, first)?;
                    if ix.dtype == TDS_STRING {
                        objs[oi].is_string = true;
                    }
                    objs[oi].index = Some(ix);
                }
                let n_props = r.u32()? as usize;
                for _ in 0..n_props {
                    let (k, v) = read_property(&mut r)?;
                    objs[oi].props.insert(k, v);
                }
                listed.push(oi);
            }
            if toc & TOC_NEW_OBJ != 0 {
                active = listed.iter().copied().filter(|&i| objs[i].index.is_some()).collect();
            } else {
                for &i in &listed {
                    if objs[i].index.is_some() && !active.contains(&i) {
                        active.push(i);
                    }
                }
                active.retain(|&i| objs[i].index.is_some());
            }
        }

        if toc & TOC_RAW != 0 && raw_start < seg_end && !active.is_empty() {
            let data = &bytes[raw_start..seg_end];
            let interleaved = toc & TOC_INTERLEAVED != 0;
            let daqmx = toc & TOC_DAQMX != 0;
            read_raw_chunks(&mut objs, &active, data, interleaved, daqmx, be, &mut file.warnings, seg_no)?;
        }

        if next_off == u64::MAX {
            break;
        }
        pos = seg_end;
        seg_no += 1;
    }

    // assemble groups
    let mut groups: Vec<DaqGroup> = Vec::new();
    let mut group_idx: BTreeMap<String, usize> = BTreeMap::new();
    for o in &objs {
        let parts = split_path(&o.path);
        match parts.len() {
            0 => {
                for (k, v) in &o.props {
                    file.props.insert(k.clone(), v.clone());
                }
            }
            1 => {
                let gi = *group_idx.entry(parts[0].clone()).or_insert_with(|| {
                    groups.push(DaqGroup { name: parts[0].clone(), ..Default::default() });
                    groups.len() - 1
                });
                for (k, v) in &o.props {
                    groups[gi].props.insert(k.clone(), v.clone());
                }
            }
            _ => {
                let gi = *group_idx.entry(parts[0].clone()).or_insert_with(|| {
                    groups.push(DaqGroup { name: parts[0].clone(), ..Default::default() });
                    groups.len() - 1
                });
                if o.is_string {
                    file.warnings.push(format!("string channel '{}' skipped", o.path));
                    continue;
                }
                let mut ch = DaqChannel::new(
                    parts[1].clone(),
                    o.props.get("unit_string").cloned().unwrap_or_default(),
                    o.values.clone(),
                );
                ch.props = o.props.clone();
                let inc = o.props.get("wf_increment").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                let off = o.props.get("wf_start_offset").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
                if inc > 0.0 {
                    ch.t0 = off;
                    ch.dt = inc;
                }
                groups[gi].channels.push(ch);
            }
        }
    }
    // time channels of a group for channels without waveform timing
    for g in &mut groups {
        let time_vals: Option<Vec<f64>> = g
            .channels
            .iter()
            .find(|c| matches!(c.name.to_lowercase().as_str(), "time" | "t" | "time_s"))
            .map(|c| c.values.clone());
        if let Some(tv) = time_vals {
            for c in &mut g.channels {
                if c.dt <= 0.0
                    && c.values.len() == tv.len()
                    && !matches!(c.name.to_lowercase().as_str(), "time" | "t" | "time_s")
                {
                    c.time = tv.clone();
                }
            }
        }
    }
    file.groups = groups;
    Ok(file)
}

fn read_raw_chunks(
    objs: &mut [Obj],
    active: &[usize],
    data: &[u8],
    interleaved: bool,
    daqmx: bool,
    be: bool,
    warnings: &mut Vec<String>,
    seg_no: usize,
) -> Result<(), String> {
    let sizes: Vec<usize> = active.iter().map(|&i| objs[i].index.as_ref().map(chunk_bytes).unwrap_or(0)).collect();
    // DAQmx channels of one raw buffer share one record of the buffer's width, so a chunk holds
    // `width x values` bytes per raw buffer, not per channel: buffer index -> (width, values per chunk)
    let mut buffers: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    if daqmx {
        for &i in active {
            if let Some(ix) = objs[i].index.as_ref()
                && let Some(sc) = ix.scaler.as_ref()
            {
                let e = buffers.entry(sc.buffer).or_insert((0, 0));
                e.0 = e.0.max(ix.stride);
                e.1 = e.1.max(ix.n_values as usize);
            }
        }
    }
    let chunk_total: usize =
        if daqmx { buffers.values().map(|&(width, n)| width * n).sum() } else { sizes.iter().sum() };
    if chunk_total == 0 {
        return Ok(());
    }
    let n_chunks = data.len() / chunk_total;
    if data.len() % chunk_total != 0 {
        warnings.push(format!("segment {seg_no}: raw data size {} is not a multiple of the chunk size {chunk_total}; partial chunk ignored", data.len()));
    }
    if daqmx {
        // DAQmx: every channel carries a scaler (raw type, buffer, byte offset inside the record); channels of one
        // raw buffer read the same width-wide records, each chunk lists its raw buffers one after the other
        let mut buffer_base: BTreeMap<usize, usize> = BTreeMap::new();
        let mut acc = 0usize;
        for (&b, &(width, n)) in &buffers {
            buffer_base.insert(b, acc);
            acc += width * n;
        }
        for &i in active {
            let (scaler, nv, stride) = match objs[i].index.as_ref() {
                Some(ix) => match ix.scaler.clone() {
                    Some(sc) => (sc, ix.n_values as usize, ix.stride),
                    None => continue,
                },
                None => continue,
            };
            let (slope, icpt) = scale_of(&objs[i]);
            let buf0 = buffer_base.get(&scaler.buffer).copied().unwrap_or(0);
            for c in 0..n_chunks {
                for k in 0..nv {
                    let o = c * chunk_total + buf0 + k * stride + scaler.offset;
                    if o + scaler.size <= data.len() {
                        let raw = decode_value(scaler.code, &data[o..o + scaler.size], be);
                        objs[i].values.push(raw * slope + icpt);
                    }
                }
            }
        }
        return Ok(());
    }
    for c in 0..n_chunks {
        let base = c * chunk_total;
        if interleaved {
            // sample by sample across the active channels (all numeric, equal counts)
            let counts: Vec<usize> =
                active.iter().map(|&i| objs[i].index.as_ref().map(|x| x.n_values as usize).unwrap_or(0)).collect();
            let n = counts.iter().copied().max().unwrap_or(0);
            let types: Vec<(u32, usize)> = active
                .iter()
                .map(|&i| objs[i].index.as_ref().map(|x| (x.dtype, type_size(x.dtype))).unwrap_or((0, 0)))
                .collect();
            let rec: usize = types.iter().map(|t| t.1).sum();
            if rec == 0 {
                continue;
            }
            for k in 0..n {
                let mut off = base + k * rec;
                for (ai, &i) in active.iter().enumerate() {
                    let (t, sz) = types[ai];
                    if k < counts[ai] && off + sz <= data.len() {
                        objs[i].values.push(decode_value(t, &data[off..off + sz], be));
                    }
                    off += sz;
                }
            }
        } else {
            let mut off = base;
            for (ai, &i) in active.iter().enumerate() {
                let (t, nv) = match objs[i].index.as_ref() {
                    Some(ix) => (ix.dtype, ix.n_values as usize),
                    None => (0, 0),
                };
                let sz = type_size(t);
                if t != TDS_STRING && sz > 0 {
                    objs[i].values.reserve(nv);
                    for k in 0..nv {
                        let o = off + k * sz;
                        if o + sz <= data.len() {
                            objs[i].values.push(decode_value(t, &data[o..o + sz], be));
                        }
                    }
                } else if t != TDS_STRING {
                    warnings.push(format!("channel '{}': data type {t:#x} is not supported", objs[i].path));
                }
                off += sizes[ai];
            }
        }
    }
    Ok(())
}

/// Linear scale of a DAQmx channel from its `NI_Scale[0]_Linear_*` properties (slope 1, intercept 0 when absent).
fn scale_of(o: &Obj) -> (f64, f64) {
    let g = |k: &str| o.props.get(k).and_then(|s| s.parse::<f64>().ok());
    (g("NI_Scale[0]_Linear_Slope").unwrap_or(1.0), g("NI_Scale[0]_Linear_Y_Intercept").unwrap_or(0.0))
}
