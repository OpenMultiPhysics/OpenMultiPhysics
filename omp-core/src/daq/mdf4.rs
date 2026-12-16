//! ASAM MDF 4.x (`.mf4`) reader.
//!
//! Layout (all little-endian): a 64 byte identification block (`"MDF     "`, version text), then
//! blocks that start with a 24 byte header `id[4] reserved[4] length u64 link_count u64`, followed by
//! `link_count` 64-bit file offsets and the block data.
//!
//! ```text
//! HD -> DG -> CG -> CN -> CC            DG data link -> DT | DZ | DL | HL
//!       |      |     |
//!       |      |     +-- cn_cn_next, cn_tx_name, cn_cc_conversion, cn_md_unit (links 0, 2, 4, 6)
//!       |      +-- cg_cg_next, cg_cn_first, cg_tx_acq_name (links 0, 1, 2); record id, cycle count, data / invalidation bytes
//!       +-- dg_dg_next, dg_cg_first, dg_data (links 0, 1, 2); record id size
//! ```
//!
//! Supported: sorted data groups (one channel group, no record ids) and unsorted ones (record ids of 1, 2,
//! 4 or 8 bytes, groups interleaved); unsigned / signed integers and IEEE floats of any bit length up to 64,
//! little and big endian, with bit offsets; the master time channel (`cn_type` 2); invalidation bits;
//! conversions identity (0), linear (1: `P1 + P2·x`), rational (2: `(P1x²+P2x+P3)/(P4x²+P5x+P6)`),
//! table with interpolation (4) and table without interpolation (5); data blocks `DT`, zlib-compressed
//! `DZ` (plain deflate and byte transposition), `DL` lists and `HL` header lists. String, byte array,
//! variable length (VLSD) and structure channels are skipped with a warning.

use super::{DaqChannel, DaqFile, DaqFormat, DaqGroup};
use flate2::read::ZlibDecoder;
use std::collections::BTreeSet;
use std::io::Read;

fn u8_at(b: &[u8], o: usize) -> Result<u8, String> {
    b.get(o).copied().ok_or_else(|| format!("MDF4 block truncated at {o}"))
}
fn u16_at(b: &[u8], o: usize) -> Result<u16, String> {
    b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| format!("MDF4 block truncated at {o}"))
}
fn u32_at(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| format!("MDF4 block truncated at {o}"))
}
fn u64_at(b: &[u8], o: usize) -> Result<u64, String> {
    b.get(o..o + 8)
        .map(|s| u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
        .ok_or_else(|| format!("MDF4 block truncated at {o}"))
}
fn f64_at(b: &[u8], o: usize) -> Result<f64, String> {
    u64_at(b, o).map(f64::from_bits)
}

/// A block: id, links and data part.
struct Block<'a> {
    id: [u8; 4],
    links: Vec<u64>,
    data: &'a [u8],
}

fn block_at(file: &[u8], off: u64) -> Result<Block<'_>, String> {
    let o = off as usize;
    if off == 0 || o + 24 > file.len() {
        return Err(format!("MDF4 block offset {off} is outside the file"));
    }
    if &file[o..o + 2] != b"##" {
        return Err(format!("MDF4: no block header at offset {off}"));
    }
    let id = [file[o], file[o + 1], file[o + 2], file[o + 3]];
    let len = u64_at(file, o + 8)? as usize;
    let nl = u64_at(file, o + 16)? as usize;
    if len < 24 + 8 * nl || o + len > file.len() {
        return Err(format!("MDF4 block '{}' at {off} has an invalid length {len}", String::from_utf8_lossy(&id)));
    }
    let mut links = Vec::with_capacity(nl);
    for k in 0..nl {
        links.push(u64_at(file, o + 24 + 8 * k)?);
    }
    Ok(Block { id, links, data: &file[o + 24 + 8 * nl..o + len] })
}

/// Text of a `TX` block or the plain text inside an `MD` XML block (the first `<TX>` element when present).
fn text_at(file: &[u8], off: u64) -> String {
    if off == 0 {
        return String::new();
    }
    let Ok(b) = block_at(file, off) else { return String::new() };
    let end = b.data.iter().position(|&c| c == 0).unwrap_or(b.data.len());
    let s = String::from_utf8_lossy(&b.data[..end]).to_string();
    if &b.id == b"##MD" {
        if let (Some(a), Some(z)) = (s.find("<TX>"), s.find("</TX>"))
            && z > a + 4
        {
            return s[a + 4..z].trim().to_string();
        }
        // unit comments are often a bare element; strip tags
        let mut out = String::new();
        let mut in_tag = false;
        for c in s.chars() {
            match c {
                '<' => in_tag = true,
                '>' => in_tag = false,
                _ if !in_tag => out.push(c),
                _ => {}
            }
        }
        return out.trim().to_string();
    }
    s.trim().to_string()
}

#[derive(Clone, Debug)]
enum Conv {
    Identity,
    Linear(f64, f64),
    Rational([f64; 6]),
    Table {
        interp: bool,
        pairs: Vec<(f64, f64)>,
    },
    #[allow(dead_code)]
    Unsupported(u8),
}

impl Conv {
    fn apply(&self, x: f64) -> f64 {
        match self {
            Conv::Identity | Conv::Unsupported(_) => x,
            Conv::Linear(p1, p2) => p1 + p2 * x,
            Conv::Rational(p) => (p[0] * x * x + p[1] * x + p[2]) / (p[3] * x * x + p[4] * x + p[5]),
            Conv::Table { interp, pairs } => {
                if pairs.is_empty() {
                    return x;
                }
                if x <= pairs[0].0 {
                    return pairs[0].1;
                }
                let last = pairs[pairs.len() - 1];
                if x >= last.0 {
                    return last.1;
                }
                for w in pairs.windows(2) {
                    if x >= w[0].0 && x <= w[1].0 {
                        if *interp {
                            let d = w[1].0 - w[0].0;
                            return if d > 0.0 { w[0].1 + (w[1].1 - w[0].1) * (x - w[0].0) / d } else { w[0].1 };
                        }
                        // without interpolation: the nearest key
                        return if (x - w[0].0).abs() <= (w[1].0 - x).abs() { w[0].1 } else { w[1].1 };
                    }
                }
                x
            }
        }
    }
}

fn read_conversion(file: &[u8], off: u64) -> Result<(Conv, String), String> {
    if off == 0 {
        return Ok((Conv::Identity, String::new()));
    }
    let b = block_at(file, off)?;
    if &b.id != b"##CC" {
        return Err("cn_cc_conversion does not point to a CC block".into());
    }
    let unit = b.links.get(1).map(|&l| text_at(file, l)).unwrap_or_default();
    let cc_type = u8_at(b.data, 0)?;
    let n_val = u16_at(b.data, 6)? as usize;
    let mut vals = Vec::with_capacity(n_val);
    for k in 0..n_val {
        vals.push(f64_at(b.data, 24 + 8 * k)?);
    }
    let conv = match cc_type {
        0 => Conv::Identity,
        1 if vals.len() >= 2 => Conv::Linear(vals[0], vals[1]),
        2 if vals.len() >= 6 => Conv::Rational([vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]]),
        4 | 5 if vals.len() >= 2 => {
            // table keys ascending (the format requires it); sort defensively
            let mut pairs: Vec<(f64, f64)> = vals.chunks_exact(2).map(|c| (c[0], c[1])).collect();
            pairs.sort_by(|a, c| a.0.partial_cmp(&c.0).unwrap_or(std::cmp::Ordering::Equal));
            Conv::Table { interp: cc_type == 4, pairs }
        }
        t => Conv::Unsupported(t),
    };
    Ok((conv, unit))
}

#[derive(Clone, Debug)]
struct Cn {
    name: String,
    unit: String,
    cn_type: u8,
    sync_type: u8,
    data_type: u8,
    bit_offset: u32,
    byte_offset: usize,
    bit_count: usize,
    flags: u32,
    inval_bit_pos: usize,
    conv: Conv,
    unsupported_conv: bool,
}

#[derive(Clone, Debug)]
struct Cg {
    name: String,
    record_id: u64,
    cycles: usize,
    flags: u16,
    data_bytes: usize,
    inval_bytes: usize,
    channels: Vec<Cn>,
}

fn read_cn(file: &[u8], off: u64) -> Result<(Cn, u64), String> {
    let b = block_at(file, off)?;
    if &b.id != b"##CN" {
        return Err("expected a CN block".into());
    }
    let link = |k: usize| b.links.get(k).copied().unwrap_or(0);
    let name = text_at(file, link(2));
    let (conv, cc_unit) = read_conversion(file, link(4))?;
    let mut unit = text_at(file, link(6));
    if unit.is_empty() {
        unit = cc_unit;
    }
    let d = b.data;
    let unsupported_conv = matches!(conv, Conv::Unsupported(_));
    let cn = Cn {
        name,
        unit,
        cn_type: u8_at(d, 0)?,
        sync_type: u8_at(d, 1)?,
        data_type: u8_at(d, 2)?,
        bit_offset: u8_at(d, 3)? as u32,
        byte_offset: u32_at(d, 4)? as usize,
        bit_count: u32_at(d, 8)? as usize,
        flags: u32_at(d, 12)?,
        inval_bit_pos: u32_at(d, 16)? as usize,
        conv,
        unsupported_conv,
    };
    Ok((cn, link(0)))
}

fn read_cg(file: &[u8], off: u64) -> Result<(Cg, u64), String> {
    let b = block_at(file, off)?;
    if &b.id != b"##CG" {
        return Err("expected a CG block".into());
    }
    let link = |k: usize| b.links.get(k).copied().unwrap_or(0);
    let d = b.data;
    let mut channels = Vec::new();
    let mut next = link(1);
    let mut seen = BTreeSet::new();
    while next != 0 {
        if !seen.insert(next) {
            return Err("MDF4: cycle in the channel list".into());
        }
        let (cn, nx) = read_cn(file, next)?;
        channels.push(cn);
        next = nx;
    }
    Ok((
        Cg {
            name: text_at(file, link(2)),
            record_id: u64_at(d, 0)?,
            cycles: u64_at(d, 8)? as usize,
            flags: u16_at(d, 16)?,
            data_bytes: u32_at(d, 24)? as usize,
            inval_bytes: u32_at(d, 28)? as usize,
            channels,
        },
        link(0),
    ))
}

/// Concatenated payload of a data link (DT / DZ / DL / HL chain).
fn collect_data(file: &[u8], off: u64, out: &mut Vec<u8>, depth: usize) -> Result<(), String> {
    if off == 0 {
        return Ok(());
    }
    if depth > 8 {
        return Err("MDF4: data block nesting too deep".into());
    }
    let b = block_at(file, off)?;
    match &b.id {
        b"##DT" | b"##RD" => out.extend_from_slice(b.data),
        b"##DZ" => {
            let org_is_dt = u8_at(b.data, 0)? == b'D' && u8_at(b.data, 1)? == b'T';
            let zip_type = u8_at(b.data, 2)?;
            let zip_param = u32_at(b.data, 4)? as usize;
            let org_len = u64_at(b.data, 8)? as usize;
            let comp_len = u64_at(b.data, 16)? as usize;
            if !org_is_dt {
                return Err("MDF4: compressed signal or report data is not supported".into());
            }
            let payload = b.data.get(24..24 + comp_len).ok_or_else(|| "MDF4: DZ block truncated".to_string())?;
            let mut plain = Vec::with_capacity(org_len);
            ZlibDecoder::new(payload)
                .read_to_end(&mut plain)
                .map_err(|e| format!("MDF4: cannot inflate a DZ block: {e}"))?;
            if zip_type == 1 && zip_param > 0 {
                // transposition: the bytes of `zip_param` wide records are stored column by column
                let rows = plain.len() / zip_param;
                let mut un = vec![0u8; plain.len()];
                for r in 0..rows {
                    for c in 0..zip_param {
                        un[r * zip_param + c] = plain[c * rows + r];
                    }
                }
                let tail = rows * zip_param;
                un[tail..].copy_from_slice(&plain[tail..]);
                plain = un;
            }
            out.extend_from_slice(&plain);
        }
        b"##DL" => {
            let count = u32_at(b.data, 4)? as usize;
            for k in 0..count {
                if let Some(&l) = b.links.get(1 + k) {
                    collect_data(file, l, out, depth + 1)?;
                }
            }
            if let Some(&next) = b.links.first() {
                collect_data(file, next, out, depth + 1)?;
            }
        }
        b"##HL" => {
            if let Some(&l) = b.links.first() {
                collect_data(file, l, out, depth + 1)?;
            }
        }
        other => return Err(format!("MDF4: unsupported data block '{}'", String::from_utf8_lossy(other))),
    }
    Ok(())
}

/// Raw value of a channel from one record (None when the invalidation bit marks it invalid).
fn extract(cn: &Cn, rec: &[u8], base: usize, inval_off: usize) -> Option<f64> {
    let first = base + cn.byte_offset;
    let nbytes = (cn.bit_offset as usize + cn.bit_count).div_ceil(8);
    if nbytes == 0 || nbytes > 9 || first + nbytes > rec.len() {
        return Some(f64::NAN);
    }
    if cn.flags & 0x2 != 0 {
        let byte = inval_off + cn.inval_bit_pos / 8;
        if let Some(&v) = rec.get(byte)
            && (v >> (cn.inval_bit_pos % 8)) & 1 == 1
        {
            return None;
        }
    }
    let be = matches!(cn.data_type, 1 | 3 | 5);
    let mut raw: u128 = 0;
    if be {
        for k in 0..nbytes {
            raw = (raw << 8) | rec[first + k] as u128;
        }
    } else {
        for k in (0..nbytes).rev() {
            raw = (raw << 8) | rec[first + k] as u128;
        }
    }
    raw >>= cn.bit_offset;
    let bits = cn.bit_count.min(64);
    let mask: u128 = if bits >= 64 { u64::MAX as u128 } else { (1u128 << bits) - 1 };
    let raw = (raw & mask) as u64;
    Some(match cn.data_type {
        0 | 1 => raw as f64,
        2 | 3 => {
            if bits < 64 && (raw >> (bits - 1)) & 1 == 1 {
                (raw as i64 - (1i64 << bits)) as f64
            } else {
                raw as i64 as f64
            }
        }
        4 | 5 => match cn.bit_count {
            32 => f32::from_bits(raw as u32) as f64,
            64 => f64::from_bits(raw),
            _ => f64::NAN,
        },
        _ => f64::NAN,
    })
}

fn kind_supported(cn: &Cn) -> bool {
    matches!(cn.cn_type, 0 | 2) && cn.data_type <= 5 && cn.bit_count > 0
}

/// Reads an MDF4 file from `bytes`.
pub fn read_mdf4(name: &str, bytes: &[u8]) -> Result<DaqFile, String> {
    if bytes.len() < 64 + 24 || !bytes.starts_with(b"MDF     ") {
        return Err("not an MDF file (missing 'MDF     ' identification)".into());
    }
    let version = String::from_utf8_lossy(&bytes[8..16]).trim().to_string();
    if !version.starts_with('4') {
        return Err(format!("MDF version '{version}' is not supported (MDF 4.x only)"));
    }
    let mut file = DaqFile::new(DaqFormat::Mdf4, name);
    file.props.insert("mdf_version".into(), version);
    file.props.insert(
        "program".into(),
        String::from_utf8_lossy(&bytes[16..24]).trim_matches(|c: char| c == '\0' || c == ' ').to_string(),
    );
    let hd = block_at(bytes, 64)?;
    if &hd.id != b"##HD" {
        return Err("MDF4: the header block ##HD is missing at offset 64".into());
    }
    if let Ok(t) = u64_at(hd.data, 0) {
        file.props.insert("start_time_ns".into(), t.to_string());
    }
    let mut dg_off = hd.links.first().copied().unwrap_or(0);
    let mut seen_dg = BTreeSet::new();
    while dg_off != 0 {
        if !seen_dg.insert(dg_off) {
            return Err("MDF4: cycle in the data group list".into());
        }
        let dg = block_at(bytes, dg_off)?;
        if &dg.id != b"##DG" {
            return Err("MDF4: expected a DG block".into());
        }
        let next_dg = dg.links.first().copied().unwrap_or(0);
        let cg_first = dg.links.get(1).copied().unwrap_or(0);
        let data_link = dg.links.get(2).copied().unwrap_or(0);
        let rec_id_size = u8_at(dg.data, 0)? as usize;

        let mut cgs: Vec<Cg> = Vec::new();
        let mut cg_off = cg_first;
        let mut seen_cg = BTreeSet::new();
        while cg_off != 0 {
            if !seen_cg.insert(cg_off) {
                return Err("MDF4: cycle in the channel group list".into());
            }
            let (cg, nx) = read_cg(bytes, cg_off)?;
            cgs.push(cg);
            cg_off = nx;
        }
        let mut data: Vec<u8> = Vec::new();
        collect_data(bytes, data_link, &mut data, 0)?;

        // record start offsets per channel group (sorted data: one group without record ids; unsorted: ids)
        let mut per_group: Vec<Vec<usize>> = vec![Vec::new(); cgs.len()];
        if rec_id_size == 0 {
            if cgs.len() != 1 {
                if !cgs.is_empty() {
                    file.warnings.push("data group without record ids holds several channel groups; skipped".into());
                }
            } else {
                let rs = cgs[0].data_bytes + cgs[0].inval_bytes;
                if rs > 0 {
                    let cap = if cgs[0].cycles > 0 { cgs[0].cycles } else { usize::MAX };
                    let n = (data.len() / rs).min(cap);
                    per_group[0] = (0..n).map(|k| k * rs).collect();
                }
            }
        } else {
            let mut p = 0usize;
            while p + rec_id_size <= data.len() {
                let mut id = 0u64;
                for k in (0..rec_id_size).rev() {
                    id = (id << 8) | data[p + k] as u64;
                }
                let Some(gi) = cgs.iter().position(|g| g.record_id == id) else {
                    file.warnings.push(format!(
                        "unsorted data: unknown record id {id} at byte {p}; the rest of the data group is ignored"
                    ));
                    break;
                };
                if cgs[gi].flags & 0x1 != 0 {
                    file.warnings.push(format!(
                        "channel group '{}' stores variable length (VLSD) records; its data is skipped",
                        cgs[gi].name
                    ));
                    break;
                }
                let rs = cgs[gi].data_bytes + cgs[gi].inval_bytes;
                if p + rec_id_size + rs > data.len() {
                    break;
                }
                per_group[gi].push(p);
                p += rec_id_size + rs;
            }
        }

        for (gi, cg) in cgs.iter().enumerate() {
            let starts = &per_group[gi];
            let mut group = DaqGroup {
                name: if cg.name.is_empty() { format!("group{gi}") } else { cg.name.clone() },
                ..Default::default()
            };
            let read_values = |cn: &Cn| -> Vec<f64> {
                let mut v = Vec::with_capacity(starts.len());
                for &s in starts.iter() {
                    let end = (s + rec_id_size + cg.data_bytes + cg.inval_bytes).min(data.len());
                    let rec = &data[s..end];
                    match extract(cn, rec, rec_id_size, rec_id_size + cg.data_bytes) {
                        Some(raw) => v.push(cn.conv.apply(raw)),
                        None => v.push(f64::NAN),
                    }
                }
                v
            };
            // time axis: the master channel, else a time-synchronized channel
            let master: Option<&Cn> = cg
                .channels
                .iter()
                .find(|c| c.cn_type == 2 && kind_supported(c))
                .or_else(|| cg.channels.iter().find(|c| c.sync_type == 1 && c.cn_type == 0 && kind_supported(c)));
            let time: Option<Vec<f64>> = master.map(|m| read_values(m));
            for cn in &cg.channels {
                if !kind_supported(cn) {
                    file.warnings.push(format!(
                        "channel '{}/{}' skipped: data type {} / channel type {} is not supported",
                        group.name, cn.name, cn.data_type, cn.cn_type
                    ));
                    continue;
                }
                if cn.unsupported_conv {
                    file.warnings.push(format!(
                        "channel '{}/{}': conversion type is not supported, raw values returned",
                        group.name, cn.name
                    ));
                }
                let vals = read_values(cn);
                let mut ch = DaqChannel::new(cn.name.clone(), cn.unit.clone(), vals);
                if cn.cn_type == 2 {
                    ch.time = ch.values.clone();
                } else if let Some(t) = &time
                    && t.len() == ch.values.len()
                {
                    ch.time = t.clone();
                }
                group.channels.push(ch);
            }
            file.groups.push(group);
        }
        dg_off = next_dg;
    }
    Ok(file)
}
