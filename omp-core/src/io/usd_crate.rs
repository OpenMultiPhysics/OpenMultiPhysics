//! Clean-room pure-Rust OpenUSD binary Crate (`.usdc`) reader.
//!
//! Decodes documented OpenUSD Crate v0.4–v0.10 binary files (`"PXR-USDC"` header, TOC section
//! table, `TOKENS`, `STRINGS`, `FIELDS`, `FIELDSETS`, `PATHS`, `SPECS`, LZ4 block compression,
//! and delta/prefix integer coding) directly into the [`crate::usd_import::UsdStage`] AST so
//! `.usda`, `.usdc`, and `.usdz` layers flow through one unified importer with zero C++ SDK
//! dependency.
//!
//! # Binary Layout & Conventions
//!
//! * **Bootstrap header (88 bytes)**:
//!   - `[0..8]`: ASCII magic `"PXR-USDC"`
//!   - `[8..16]`: version bytes `[major, minor, patch, 0, 0, 0, 0, 0]` (`0.4.0`–`0.10.x`)
//!   - `[16..24]`: `u64` LE byte offset to the Table of Contents
//!   - `[24..88]`: reserved
//! * **Table of Contents**: `u64` section count followed by `(name: [u8; 16], start: i64, size: i64)`
//!   descriptors for `TOKENS`, `STRINGS`, `FIELDS`, `FIELDSETS`, `PATHS`, and `SPECS`.
//! * **Compression**:
//!   - LZ4 block framing (`n_chunks: u8`; `0` = single LZ4 block, `k > 0` = `k` `i32`-prefixed LZ4
//!     chunks).
//!   - Delta + 2-bit variable-width integer coding (`common_value`, packed 2-bit code stream,
//!     variable-width deltas, prefix-summed back to original values).
//! * **Quaternions**: OpenUSD binary `GfQuat{h,f,d}` stores `(imag.x, imag.y, imag.z, real)` in
//!   memory order; this decoder reorders them to `(real, imag.x, imag.y, imag.z)` to match `.usda`
//!   text tuples and [`crate::usd_import::UsdValue::as_quat`].
//! * **Matrices**: `Matrix4d` stores 16 `f64` values in row-major order, matching `.usda`
//!   `matrix4d` row-vector tuples.

use crate::usd_import::{UsdAttr, UsdPrim, UsdStage, UsdValue};
use std::collections::BTreeMap;

/// OpenUSD Crate binary magic header bytes.
pub const USDC_MAGIC: &[u8; 8] = b"PXR-USDC";

/// Minimum array element count at which Crate enables integer compression for numeric arrays.
const MIN_COMPRESSED_ARRAY_SIZE: usize = 16;

/// Maximum uncompressed buffer size allowed from a single Crate LZ4 decompression (512 MiB).
const MAX_UNCOMPRESSED_BYTES: usize = 512 * 1024 * 1024;
/// Maximum number of entries in a structural Crate table (`TOKENS`, `STRINGS`, `FIELDS`, `PATHS`, `SPECS`).
const MAX_TABLE_ENTRIES: usize = 16_000_000;
/// Maximum number of elements allowed in a single decoded Crate array or vector.
const MAX_ARRAY_ELEMS: usize = 64_000_000;
/// Maximum nesting depth when unpacking recursive `ValueRep` structures (`VtDictionary`, `TimeSamples`).
const MAX_VALUE_DEPTH: usize = 32;
/// Maximum prim tree recursion depth when assembling the `UsdStage`.
const MAX_PRIM_DEPTH: usize = 128;

// OpenUSD SdfSpecType enum values
const SPEC_VARIANT: u32 = 10;

/// Returns `true` when `bytes` begins with the OpenUSD Crate binary magic `"PXR-USDC"`.
pub fn is_usdc_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[..8] == USDC_MAGIC
}

// --------------------------------------------------------------------------- ValueRep constants

const REP_IS_ARRAY: u64 = 1 << 63;
const REP_IS_INLINED: u64 = 1 << 62;
const REP_IS_COMPRESSED: u64 = 1 << 61;
const REP_PAYLOAD_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;

// OpenUSD Crate TypeEnum identifiers
const TY_BOOL: u8 = 1;
const TY_UCHAR: u8 = 2;
const TY_INT: u8 = 3;
const TY_UINT: u8 = 4;
const TY_INT64: u8 = 5;
const TY_UINT64: u8 = 6;
const TY_HALF: u8 = 7;
const TY_FLOAT: u8 = 8;
const TY_DOUBLE: u8 = 9;
const TY_STRING: u8 = 10;
const TY_TOKEN: u8 = 11;
const TY_ASSET_PATH: u8 = 12;
const TY_QUATD: u8 = 13;
const TY_QUATF: u8 = 14;
const TY_QUATH: u8 = 15;
const TY_VEC2D: u8 = 16;
const TY_VEC2F: u8 = 17;
const TY_VEC2H: u8 = 18;
const TY_VEC2I: u8 = 19;
const TY_VEC3D: u8 = 20;
const TY_VEC3F: u8 = 21;
const TY_VEC3H: u8 = 22;
const TY_VEC3I: u8 = 23;
const TY_VEC4D: u8 = 24;
const TY_VEC4F: u8 = 25;
const TY_VEC4H: u8 = 26;
const TY_VEC4I: u8 = 27;
const TY_MATRIX2D: u8 = 28;
const TY_MATRIX3D: u8 = 29;
const TY_MATRIX4D: u8 = 30;
const TY_SPECIFIER: u8 = 31;
const TY_PERMISSION: u8 = 32;
const TY_VARIABILITY: u8 = 33;
const TY_DICTIONARY: u8 = 34;
const TY_TOKEN_LIST_OP: u8 = 35;
const TY_STRING_LIST_OP: u8 = 36;
const TY_PATH_LIST_OP: u8 = 37;
const TY_REFERENCE_LIST_OP: u8 = 38;
const TY_INT_LIST_OP: u8 = 39;
const TY_INT64_LIST_OP: u8 = 40;
const TY_UINT_LIST_OP: u8 = 41;
const TY_UINT64_LIST_OP: u8 = 42;
const TY_PATH_VECTOR: u8 = 43;
const TY_TOKEN_VECTOR: u8 = 44;
const TY_SPECIFIER_LIST_OP: u8 = 45;
const TY_PAYLOAD_LIST_OP: u8 = 46;
const TY_PATH: u8 = 47;
const TY_VARIANT_SELECTION_MAP: u8 = 48;
const TY_TIME_SAMPLES: u8 = 49;
const TY_PAYLOAD: u8 = 50;
const TY_DOUBLE_VECTOR: u8 = 51;
const TY_LAYER_OFFSET_VECTOR: u8 = 52;
const TY_STRING_VECTOR: u8 = 53;
const TY_VALUE_BLOCK: u8 = 54;
const TY_UNREGISTERED_VALUE: u8 = 56;
const TY_UNREGISTERED_VALUE_LIST_OP: u8 = 57;
const TY_TIME_CODE: u8 = 58;

// OpenUSD SdfSpecType enum values
const SPEC_ATTRIBUTE: u32 = 1;
const SPEC_PRIM: u32 = 6;
const SPEC_PSEUDO_ROOT: u32 = 7;
const SPEC_RELATIONSHIP: u32 = 8;

// --------------------------------------------------------------------------- Pure-Rust LZ4 block decompression

/// Decompresses a raw LZ4 block into `out` (appending up to `max_out` bytes).
pub fn lz4_decompress_block(src: &[u8], out: &mut Vec<u8>, max_out: usize) -> Result<(), String> {
    let mut ip = 0usize;
    let start_len = out.len();
    while ip < src.len() {
        let token = src[ip];
        ip += 1;

        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                let b = *src.get(ip).ok_or("LZ4: truncated literal length")?;
                ip += 1;
                lit_len = lit_len.checked_add(b as usize).ok_or("LZ4: literal length overflow")?;
                if b != 255 {
                    break;
                }
            }
        }
        let lit_end = ip.checked_add(lit_len).ok_or("LZ4: literal end overflow")?;
        if lit_end > src.len() {
            return Err("LZ4: literal slice exceeds compressed block".into());
        }
        let written = out.len().saturating_sub(start_len);
        if written.checked_add(lit_len).is_none_or(|t| t > max_out) {
            return Err("LZ4: decompressed literal exceeds output budget".into());
        }
        out.extend_from_slice(&src[ip..lit_end]);
        ip = lit_end;

        // Standard LZ4 block ends immediately after the final literal sequence.
        if ip >= src.len() {
            break;
        }

        if ip + 2 > src.len() {
            return Err("LZ4: truncated match offset".into());
        }
        let offset = u16::from_le_bytes([src[ip], src[ip + 1]]) as usize;
        ip += 2;
        let written_now = out.len().saturating_sub(start_len);
        if offset == 0 || offset > written_now {
            return Err(format!("LZ4: invalid match offset {offset} at chunk output len {written_now}"));
        }

        let mut match_len = ((token & 0x0F) as usize) + 4;
        if (token & 0x0F) == 15 {
            loop {
                let b = *src.get(ip).ok_or("LZ4: truncated match length")?;
                ip += 1;
                match_len = match_len.checked_add(b as usize).ok_or("LZ4: match length overflow")?;
                if b != 255 {
                    break;
                }
            }
        }
        if written_now.checked_add(match_len).is_none_or(|t| t > max_out) {
            return Err("LZ4: decompressed match exceeds output budget".into());
        }
        out.reserve(match_len);
        for _ in 0..match_len {
            let b = out[out.len() - offset];
            out.push(b);
        }
    }
    Ok(())
}

/// Decompresses an OpenUSD Crate `TfFastCompression` buffer into at most `expected_len` bytes.
fn crate_decompress(src: &[u8], expected_len: usize) -> Result<Vec<u8>, String> {
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    let (&n_chunks, rest) = src.split_first().ok_or("USDC: empty compressed buffer")?;
    // Cap output budget to guard against malformed headers
    if expected_len > MAX_UNCOMPRESSED_BYTES {
        return Err(format!("USDC: uncompressed buffer size {expected_len} exceeds 512 MiB limit"));
    }
    // Pre-allocate conservatively based on compressed input size so upper-bound budgets don't over-reserve.
    let init_cap = expected_len.min(src.len().saturating_mul(16).max(4096));
    let mut out = Vec::with_capacity(init_cap);
    if n_chunks == 0 {
        lz4_decompress_block(rest, &mut out, expected_len)?;
    } else {
        let mut cur = rest;
        for _ in 0..n_chunks {
            if cur.len() < 4 {
                return Err("USDC: truncated LZ4 chunk length".into());
            }
            let clen = i32::from_le_bytes([cur[0], cur[1], cur[2], cur[3]]);
            if clen < 0 || (clen as usize) > cur.len() - 4 {
                return Err(format!("USDC: invalid LZ4 chunk length {clen}"));
            }
            let chunk = &cur[4..4 + clen as usize];
            cur = &cur[4 + clen as usize..];
            let rem = expected_len.saturating_sub(out.len());
            lz4_decompress_block(chunk, &mut out, rem)?;
        }
    }
    Ok(out)
}

/// Compresses `raw` as a literal-only valid Crate `TfFastCompression` single-chunk LZ4 buffer.
/// Used by unit tests to synthesize real binary `.usdc` files without external compressors.
#[cfg(test)]
pub(crate) fn crate_compress_literals(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + 16);
    out.push(0u8); // n_chunks = 0 (single LZ4 block)
    if raw.is_empty() {
        return out;
    }
    let lit_len = raw.len();
    if lit_len < 15 {
        out.push((lit_len as u8) << 4);
    } else {
        out.push(15u8 << 4);
        let mut rem = lit_len - 15;
        while rem >= 255 {
            out.push(255);
            rem -= 255;
        }
        out.push(rem as u8);
    }
    out.extend_from_slice(raw);
    out
}

// --------------------------------------------------------------------------- Integer Coding

/// Upper bound of the encoded 32-bit integer buffer before LZ4 compression.
fn encoded_int32_buffer_max_size(n: usize) -> Result<usize, String> {
    if n > MAX_ARRAY_ELEMS {
        return Err(format!("USDC: integer array count {n} exceeds limit"));
    }
    let codes = n.checked_mul(2).ok_or("USDC: int32 codes size overflow")?.div_ceil(8);
    let vals = n.checked_mul(4).ok_or("USDC: int32 values size overflow")?;
    4usize.checked_add(codes).and_then(|v| v.checked_add(vals)).ok_or_else(|| "USDC: int32 buffer size overflow".into())
}

/// Upper bound of the encoded 64-bit integer buffer before LZ4 compression.
fn encoded_int64_buffer_max_size(n: usize) -> Result<usize, String> {
    if n > MAX_ARRAY_ELEMS {
        return Err(format!("USDC: int64 array count {n} exceeds limit"));
    }
    let codes = n.checked_mul(2).ok_or("USDC: int64 codes size overflow")?.div_ceil(8);
    let vals = n.checked_mul(8).ok_or("USDC: int64 values size overflow")?;
    8usize.checked_add(codes).and_then(|v| v.checked_add(vals)).ok_or_else(|| "USDC: int64 buffer size overflow".into())
}

/// Decodes `n` prefix-delta 2-bit-coded 32-bit signed integers from an uncompressed encoded buffer.
fn decode_encoded_i32(buf: &[u8], n: usize) -> Result<Vec<i32>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > MAX_ARRAY_ELEMS {
        return Err(format!("USDC: decoded i32 count {n} exceeds limit"));
    }
    let codes_len = n.checked_mul(2).ok_or("USDC: i32 codes overflow")?.div_ceil(8);
    if buf.len() < 4usize.saturating_add(codes_len) {
        return Err("USDC: truncated integer-coded 32-bit buffer".into());
    }
    let common = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let codes = &buf[4..4 + codes_len];
    let mut vp = 4 + codes_len;
    let mut out = Vec::with_capacity(n);
    let mut prev: i32 = 0;
    for i in 0..n {
        let code = (codes[i >> 2] >> ((i & 3) * 2)) & 0x03;
        let delta = match code {
            0 => common,
            1 => {
                let b = *buf.get(vp).ok_or("USDC: truncated i8 delta")?;
                vp += 1;
                (b as i8) as i32
            }
            2 => {
                if vp + 2 > buf.len() {
                    return Err("USDC: truncated i16 delta".into());
                }
                let v = i16::from_le_bytes([buf[vp], buf[vp + 1]]) as i32;
                vp += 2;
                v
            }
            _ => {
                if vp + 4 > buf.len() {
                    return Err("USDC: truncated i32 delta".into());
                }
                let v = i32::from_le_bytes([buf[vp], buf[vp + 1], buf[vp + 2], buf[vp + 3]]);
                vp += 4;
                v
            }
        };
        prev = prev.wrapping_add(delta);
        out.push(prev);
    }
    Ok(out)
}

/// Decodes `n` prefix-delta 2-bit-coded 64-bit signed integers from an uncompressed encoded buffer.
fn decode_encoded_i64(buf: &[u8], n: usize) -> Result<Vec<i64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > MAX_ARRAY_ELEMS {
        return Err(format!("USDC: decoded i64 count {n} exceeds limit"));
    }
    let codes_len = n.checked_mul(2).ok_or("USDC: i64 codes overflow")?.div_ceil(8);
    if buf.len() < 8usize.saturating_add(codes_len) {
        return Err("USDC: truncated integer-coded 64-bit buffer".into());
    }
    let common = i64::from_le_bytes(buf[0..8].try_into().unwrap());
    let codes = &buf[8..8 + codes_len];
    let mut vp = 8 + codes_len;
    let mut out = Vec::with_capacity(n);
    let mut prev: i64 = 0;
    for i in 0..n {
        let code = (codes[i >> 2] >> ((i & 3) * 2)) & 0x03;
        let delta = match code {
            0 => common,
            1 => {
                if vp + 2 > buf.len() {
                    return Err("USDC: truncated i16 delta (64-bit)".into());
                }
                let v = i16::from_le_bytes([buf[vp], buf[vp + 1]]) as i64;
                vp += 2;
                v
            }
            2 => {
                if vp + 4 > buf.len() {
                    return Err("USDC: truncated i32 delta (64-bit)".into());
                }
                let v = i32::from_le_bytes([buf[vp], buf[vp + 1], buf[vp + 2], buf[vp + 3]]) as i64;
                vp += 4;
                v
            }
            _ => {
                if vp + 8 > buf.len() {
                    return Err("USDC: truncated i64 delta".into());
                }
                let v = i64::from_le_bytes(buf[vp..vp + 8].try_into().unwrap());
                vp += 8;
                v
            }
        };
        prev = prev.wrapping_add(delta);
        out.push(prev);
    }
    Ok(out)
}

/// IEEE-754 binary16 (half-precision float) to `f64`.
fn f16_to_f64(bits: u16) -> f64 {
    let sign = if (bits & 0x8000) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 { sign * 0.0 } else { sign * (frac as f64) * 2.0_f64.powi(-24) }
    } else if exp == 31 {
        if frac == 0 { sign * f64::INFINITY } else { f64::NAN }
    } else {
        sign * (1.0 + (frac as f64) / 1024.0) * 2.0_f64.powi(exp - 15)
    }
}

// --------------------------------------------------------------------------- Binary Cursor

#[derive(Clone, Copy)]
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8], pos: usize) -> Result<Self, String> {
        if pos > data.len() {
            return Err(format!("USDC: seek offset {pos} out of bounds (len {})", data.len()));
        }
        Ok(Self { data, pos })
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    /// Validates an uncompressed element count against both `max_elems` and remaining cursor bytes.
    fn check_count(&self, n: usize, min_elem_bytes: usize, max_elems: usize, label: &str) -> Result<usize, String> {
        if n > max_elems {
            return Err(format!("USDC: {label} count {n} exceeds limit {max_elems}"));
        }
        if min_elem_bytes > 0 {
            let need = n.checked_mul(min_elem_bytes).ok_or_else(|| format!("USDC: {label} size overflow"))?;
            if need > self.remaining() {
                return Err(format!(
                    "USDC: {label} count {n} requires {need} bytes, only {} remaining",
                    self.remaining()
                ));
            }
        }
        Ok(n)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("USDC: cursor overflow")?;
        if end > self.data.len() {
            return Err(format!("USDC: unexpected EOF at {} needing {n} bytes (len {})", self.pos, self.data.len()));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn read_compressed_i32(&mut self, n: usize) -> Result<Vec<i32>, String> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let max_len = encoded_int32_buffer_max_size(n)?;
        let comp_len = usize::try_from(self.read_u64()?).map_err(|_| "USDC: compressed i32 length overflow")?;
        let comp = self.read_bytes(comp_len)?;
        let encoded = crate_decompress(comp, max_len)?;
        decode_encoded_i32(&encoded, n)
    }

    fn read_compressed_u32(&mut self, n: usize) -> Result<Vec<u32>, String> {
        Ok(self.read_compressed_i32(n)?.into_iter().map(|v| v as u32).collect())
    }

    fn read_compressed_i64(&mut self, n: usize) -> Result<Vec<i64>, String> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let max_len = encoded_int64_buffer_max_size(n)?;
        let comp_len = usize::try_from(self.read_u64()?).map_err(|_| "USDC: compressed i64 length overflow")?;
        let comp = self.read_bytes(comp_len)?;
        let encoded = crate_decompress(comp, max_len)?;
        decode_encoded_i64(&encoded, n)
    }
}

// --------------------------------------------------------------------------- Crate File State

struct CrateFile<'a> {
    bytes: &'a [u8],
    version: (u8, u8, u8),
    tokens: Vec<String>,
    strings: Vec<String>,
    paths: Vec<String>,
    fields: Vec<(u32, u64)>,
    fieldsets: Vec<u32>,
    specs: Vec<(u32, u32, u32)>,
}

impl<'a> CrateFile<'a> {
    fn version_ge(&self, major: u8, minor: u8) -> bool {
        (self.version.0, self.version.1) >= (major, minor)
    }

    fn token(&self, idx: u32) -> &str {
        self.tokens.get(idx as usize).map(String::as_str).unwrap_or("")
    }

    fn string(&self, idx: u32) -> &str {
        self.strings.get(idx as usize).map(String::as_str).unwrap_or("")
    }

    fn path(&self, idx: u32) -> &str {
        self.paths.get(idx as usize).map(String::as_str).unwrap_or("")
    }

    fn read_count(&self, cur: &mut Cursor<'a>) -> Result<usize, String> {
        if self.version_ge(0, 7) { Ok(cur.read_u64()? as usize) } else { Ok(cur.read_u32()? as usize) }
    }

    /// Parses all Crate structural sections from `bytes`.
    fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        if bytes.len() < 88 || &bytes[..8] != USDC_MAGIC {
            return Err("not a binary .usdc Crate file (missing 'PXR-USDC' header)".into());
        }
        let version = (bytes[8], bytes[9], bytes[10]);
        if version.0 != 0 || version.1 > 12 {
            return Err(format!("unsupported .usdc Crate version {}.{}.{}", version.0, version.1, version.2));
        }
        let toc_offset = usize::try_from(u64::from_le_bytes(bytes[16..24].try_into().unwrap()))
            .map_err(|_| "USDC: TOC offset overflow")?;
        let mut toc_cur = Cursor::new(bytes, toc_offset)?;
        let n_sections_raw = usize::try_from(toc_cur.read_u64()?).map_err(|_| "USDC: section count overflow")?;
        let n_sections = toc_cur.check_count(n_sections_raw, 32, 4096, "TOC sections")?;
        let mut sections: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for _ in 0..n_sections {
            let name_raw = toc_cur.read_bytes(16)?;
            let name_end = name_raw.iter().position(|&b| b == 0).unwrap_or(16);
            let name = String::from_utf8_lossy(&name_raw[..name_end]).to_string();
            let start = toc_cur.read_i64()?;
            let size = toc_cur.read_i64()?;
            if start < 0 || size < 0 {
                return Err(format!("USDC: section '{name}' has negative bounds ({start}, {size})"));
            }
            let start_u = usize::try_from(start).map_err(|_| format!("USDC: section '{name}' start overflow"))?;
            let size_u = usize::try_from(size).map_err(|_| format!("USDC: section '{name}' size overflow"))?;
            if start_u.checked_add(size_u).is_none_or(|end| end > bytes.len()) {
                return Err(format!("USDC: section '{name}' bounds ({start}..+{size}) out of range"));
            }
            sections.insert(name, (start_u, size_u));
        }

        // 1. TOKENS
        let tokens = if let Some(&(start, _)) = sections.get("TOKENS") {
            let mut cur = Cursor::new(bytes, start)?;
            let num_tokens = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: token count overflow")?;
            if num_tokens > MAX_TABLE_ENTRIES {
                return Err(format!("USDC: token count {num_tokens} exceeds limit"));
            }
            let uncomp_len = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: token uncomp_len overflow")?;
            let raw = if version >= (0, 4, 0) {
                let comp_len = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: token comp_len overflow")?;
                let comp = cur.read_bytes(comp_len)?;
                crate_decompress(comp, uncomp_len)?
            } else {
                if uncomp_len > MAX_UNCOMPRESSED_BYTES {
                    return Err(format!("USDC: uncompressed TOKENS size {uncomp_len} exceeds limit"));
                }
                cur.read_bytes(uncomp_len)?.to_vec()
            };
            let mut toks = Vec::with_capacity(num_tokens.min(raw.len()));
            let mut s = 0usize;
            for (i, &b) in raw.iter().enumerate() {
                if b == 0 {
                    toks.push(String::from_utf8_lossy(&raw[s..i]).into_owned());
                    s = i + 1;
                    if toks.len() == num_tokens {
                        break;
                    }
                }
            }
            toks
        } else {
            Vec::new()
        };

        // 2. STRINGS
        let strings = if let Some(&(start, _)) = sections.get("STRINGS") {
            let mut cur = Cursor::new(bytes, start)?;
            let num_strings_raw = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: string count overflow")?;
            let num_strings = cur.check_count(num_strings_raw, 4, MAX_TABLE_ENTRIES, "STRINGS")?;
            let mut out = Vec::with_capacity(num_strings);
            for _ in 0..num_strings {
                let tidx = cur.read_u32()? as usize;
                out.push(tokens.get(tidx).cloned().unwrap_or_default());
            }
            out
        } else {
            Vec::new()
        };

        // 3. FIELDS
        let fields = if let Some(&(start, _)) = sections.get("FIELDS") {
            let mut cur = Cursor::new(bytes, start)?;
            let num_fields = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: field count overflow")?;
            if num_fields > MAX_TABLE_ENTRIES {
                return Err(format!("USDC: field count {num_fields} exceeds limit"));
            }
            let tok_indices = if version >= (0, 4, 0) {
                cur.read_compressed_u32(num_fields)?
            } else {
                cur.check_count(num_fields, 4, MAX_TABLE_ENTRIES, "FIELDS tokens")?;
                let mut v = Vec::with_capacity(num_fields);
                for _ in 0..num_fields {
                    v.push(cur.read_u32()?);
                }
                v
            };
            let reps_bytes = num_fields.checked_mul(8).ok_or("USDC: FIELDS reps size overflow")?;
            let reps_raw = if version >= (0, 4, 0) {
                let comp_len = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: FIELDS comp_len overflow")?;
                let comp = cur.read_bytes(comp_len)?;
                crate_decompress(comp, reps_bytes)?
            } else {
                cur.read_bytes(reps_bytes)?.to_vec()
            };
            if reps_raw.len() < reps_bytes {
                return Err("USDC: truncated FIELDS ValueRep table".into());
            }
            let mut out = Vec::with_capacity(num_fields);
            for i in 0..num_fields {
                let rep = u64::from_le_bytes(reps_raw[i * 8..i * 8 + 8].try_into().unwrap());
                out.push((tok_indices[i], rep));
            }
            out
        } else {
            Vec::new()
        };

        // 4. FIELDSETS
        let fieldsets = if let Some(&(start, _)) = sections.get("FIELDSETS") {
            let mut cur = Cursor::new(bytes, start)?;
            let num_indices = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: fieldsets count overflow")?;
            if num_indices > MAX_ARRAY_ELEMS {
                return Err(format!("USDC: fieldsets count {num_indices} exceeds limit"));
            }
            if version >= (0, 4, 0) {
                cur.read_compressed_u32(num_indices)?
            } else {
                cur.check_count(num_indices, 4, MAX_ARRAY_ELEMS, "FIELDSETS")?;
                let mut v = Vec::with_capacity(num_indices);
                for _ in 0..num_indices {
                    v.push(cur.read_u32()?);
                }
                v
            }
        } else {
            Vec::new()
        };

        // 5. PATHS
        let paths = if let Some(&(start, _)) = sections.get("PATHS") {
            let mut cur = Cursor::new(bytes, start)?;
            let num_paths = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: path count overflow")?;
            if num_paths > MAX_TABLE_ENTRIES {
                return Err(format!("USDC: path count {num_paths} exceeds limit"));
            }
            let num_encoded = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: encoded path count overflow")?;
            if num_encoded > MAX_TABLE_ENTRIES {
                return Err(format!("USDC: encoded path count {num_encoded} exceeds limit"));
            }
            let path_indexes = cur.read_compressed_u32(num_encoded)?;
            let elem_tokens = cur.read_compressed_i32(num_encoded)?;
            let jumps = cur.read_compressed_i32(num_encoded)?;
            let mut resolved = vec![String::new(); num_paths];
            if num_encoded > 0 {
                let mut stack: Vec<(usize, String)> = vec![(0, String::new())];
                let mut visited = 0usize;
                let max_visits = num_encoded.saturating_mul(2).saturating_add(16);
                while let Some((idx, parent)) = stack.pop() {
                    if idx >= num_encoded || visited > max_visits {
                        continue;
                    }
                    visited += 1;
                    let pidx = path_indexes[idx] as usize;
                    let elem = elem_tokens[idx];
                    let jump = jumps[idx];
                    let is_prop = elem < 0;
                    let tidx = elem.unsigned_abs() as usize;
                    let tok = tokens.get(tidx).map(String::as_str).unwrap_or("");
                    let is_variant_sel = !is_prop && tok.starts_with('{');
                    let cur_path = if parent.is_empty() {
                        if tok.is_empty() {
                            "/".to_string()
                        } else if is_prop {
                            format!("/.{tok}")
                        } else if is_variant_sel {
                            format!("/{tok}")
                        } else {
                            format!("/{tok}")
                        }
                    } else if parent == "/" {
                        if is_prop { format!("/.{tok}") } else { format!("/{tok}") }
                    } else if is_prop {
                        format!("{parent}.{tok}")
                    } else if is_variant_sel {
                        format!("{parent}{tok}")
                    } else {
                        format!("{parent}/{tok}")
                    };
                    if pidx < resolved.len() {
                        resolved[pidx] = cur_path.clone();
                    }
                    let has_child = jump > 0 || jump == -1;
                    let has_sibling = jump > 0 || jump == -2;
                    if has_sibling {
                        let sib_opt = if jump == -2 { idx.checked_add(1) } else { idx.checked_add(jump as usize) };
                        if let Some(sib) = sib_opt
                            && sib < num_encoded
                        {
                            stack.push((sib, parent));
                        }
                    }
                    if has_child
                        && let Some(ch) = idx.checked_add(1)
                        && ch < num_encoded
                    {
                        stack.push((ch, cur_path));
                    }
                }
            }
            resolved
        } else {
            Vec::new()
        };

        // 6. SPECS
        let specs = if let Some(&(start, _)) = sections.get("SPECS") {
            let mut cur = Cursor::new(bytes, start)?;
            let num_specs = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: spec count overflow")?;
            if num_specs > MAX_TABLE_ENTRIES {
                return Err(format!("USDC: spec count {num_specs} exceeds limit"));
            }
            let p_idx = cur.read_compressed_u32(num_specs)?;
            let fs_idx = cur.read_compressed_u32(num_specs)?;
            let st_idx = cur.read_compressed_u32(num_specs)?;
            (0..num_specs).map(|i| (p_idx[i], fs_idx[i], st_idx[i])).collect()
        } else {
            Vec::new()
        };

        Ok(Self { bytes, version, tokens, strings, paths, fields, fieldsets, specs })
    }

    fn unpack_value(&self, rep: u64, depth: usize) -> Result<UsdValue, String> {
        if depth > MAX_VALUE_DEPTH {
            return Ok(UsdValue::NoneVal);
        }
        let is_array = (rep & REP_IS_ARRAY) != 0;
        let is_inlined = (rep & REP_IS_INLINED) != 0;
        let is_compressed = (rep & REP_IS_COMPRESSED) != 0;
        let ty = ((rep >> 48) & 0xFF) as u8;
        let payload = rep & REP_PAYLOAD_MASK;

        if ty == TY_VALUE_BLOCK || ty == 0 {
            return Ok(UsdValue::NoneVal);
        }

        if is_array {
            let off = usize::try_from(payload).map_err(|_| "USDC: array offset overflow")?;
            return self.unpack_array(ty, off, is_compressed);
        }
        if is_inlined {
            return Ok(self.unpack_inlined(ty, payload));
        }
        let off = usize::try_from(payload).map_err(|_| "USDC: value offset overflow")?;
        let mut cur = Cursor::new(self.bytes, off)?;
        self.unpack_out_of_line(ty, &mut cur, depth)
    }

    fn unpack_inlined(&self, ty: u8, payload: u64) -> UsdValue {
        let p32 = payload as u32;
        match ty {
            TY_BOOL => UsdValue::Bool((payload & 0xFF) != 0),
            TY_UCHAR => UsdValue::Num((payload & 0xFF) as f64),
            TY_INT | TY_INT64 => UsdValue::Num((p32 as i32) as f64),
            TY_UINT | TY_UINT64 => UsdValue::Num(p32 as f64),
            TY_HALF => UsdValue::Num(f16_to_f64((payload & 0xFFFF) as u16)),
            TY_FLOAT | TY_DOUBLE | TY_TIME_CODE => UsdValue::Num(f32::from_bits(p32) as f64),
            TY_STRING => UsdValue::Str(self.string(p32).to_string()),
            TY_TOKEN => UsdValue::Str(self.token(p32).to_string()),
            TY_ASSET_PATH => UsdValue::Asset(self.token(p32).to_string()),
            TY_PATH => UsdValue::Path(self.path(p32).to_string()),
            TY_SPECIFIER => UsdValue::Str(
                match p32 {
                    0 => "def",
                    1 => "over",
                    2 => "class",
                    _ => "def",
                }
                .to_string(),
            ),
            TY_PERMISSION | TY_VARIABILITY => UsdValue::Num(p32 as f64),
            TY_VEC2D | TY_VEC2F | TY_VEC2H | TY_VEC2I => {
                let a = (payload as i8) as f64;
                let b = ((payload >> 8) as i8) as f64;
                UsdValue::Tuple(vec![UsdValue::Num(a), UsdValue::Num(b)])
            }
            TY_VEC3D | TY_VEC3F | TY_VEC3H | TY_VEC3I => {
                let a = (payload as i8) as f64;
                let b = ((payload >> 8) as i8) as f64;
                let c = ((payload >> 16) as i8) as f64;
                UsdValue::Tuple(vec![UsdValue::Num(a), UsdValue::Num(b), UsdValue::Num(c)])
            }
            TY_VEC4D | TY_VEC4F | TY_VEC4H | TY_VEC4I => {
                let vals = (0..4).map(|k| UsdValue::Num(((payload >> (8 * k)) as i8) as f64)).collect();
                UsdValue::Tuple(vals)
            }
            TY_MATRIX2D => {
                let d: [f64; 2] = std::array::from_fn(|k| ((payload >> (8 * k)) as i8) as f64);
                let rows = (0..2)
                    .map(|r| UsdValue::Tuple((0..2).map(|c| UsdValue::Num(if r == c { d[r] } else { 0.0 })).collect()))
                    .collect();
                UsdValue::Tuple(rows)
            }
            TY_MATRIX3D => {
                let d: [f64; 3] = std::array::from_fn(|k| ((payload >> (8 * k)) as i8) as f64);
                let rows = (0..3)
                    .map(|r| UsdValue::Tuple((0..3).map(|c| UsdValue::Num(if r == c { d[r] } else { 0.0 })).collect()))
                    .collect();
                UsdValue::Tuple(rows)
            }
            TY_MATRIX4D => {
                let d: [f64; 4] = std::array::from_fn(|k| ((payload >> (8 * k)) as i8) as f64);
                let rows = (0..4)
                    .map(|r| UsdValue::Tuple((0..4).map(|c| UsdValue::Num(if r == c { d[r] } else { 0.0 })).collect()))
                    .collect();
                UsdValue::Tuple(rows)
            }
            TY_UNREGISTERED_VALUE => UsdValue::Str(self.string(p32).to_string()),
            _ => UsdValue::NoneVal,
        }
    }

    fn unpack_out_of_line(&self, ty: u8, cur: &mut Cursor<'a>, depth: usize) -> Result<UsdValue, String> {
        match ty {
            TY_BOOL => Ok(UsdValue::Bool(cur.read_u8()? != 0)),
            TY_UCHAR => Ok(UsdValue::Num(cur.read_u8()? as f64)),
            TY_INT => Ok(UsdValue::Num(cur.read_i32()? as f64)),
            TY_UINT => Ok(UsdValue::Num(cur.read_u32()? as f64)),
            TY_INT64 => Ok(UsdValue::Num(cur.read_i64()? as f64)),
            TY_UINT64 => Ok(UsdValue::Num(cur.read_u64()? as f64)),
            TY_HALF => Ok(UsdValue::Num(f16_to_f64(cur.read_u16()?))),
            TY_FLOAT => Ok(UsdValue::Num(cur.read_f32()? as f64)),
            TY_DOUBLE | TY_TIME_CODE => Ok(UsdValue::Num(cur.read_f64()?)),
            TY_STRING => Ok(UsdValue::Str(self.string(cur.read_u32()?).to_string())),
            TY_TOKEN => Ok(UsdValue::Str(self.token(cur.read_u32()?).to_string())),
            TY_ASSET_PATH => Ok(UsdValue::Asset(self.token(cur.read_u32()?).to_string())),
            TY_PATH => Ok(UsdValue::Path(self.path(cur.read_u32()?).to_string())),
            TY_SPECIFIER => {
                let s = match cur.read_u32()? {
                    0 => "def",
                    1 => "over",
                    2 => "class",
                    _ => "def",
                };
                Ok(UsdValue::Str(s.to_string()))
            }
            // OpenUSD GfQuat binary layout is (imag.x, imag.y, imag.z, real); reorder to (real, x, y, z)
            TY_QUATD => {
                let (ix, iy, iz, w) = (cur.read_f64()?, cur.read_f64()?, cur.read_f64()?, cur.read_f64()?);
                Ok(UsdValue::Tuple(vec![UsdValue::Num(w), UsdValue::Num(ix), UsdValue::Num(iy), UsdValue::Num(iz)]))
            }
            TY_QUATF => {
                let (ix, iy, iz, w) =
                    (cur.read_f32()? as f64, cur.read_f32()? as f64, cur.read_f32()? as f64, cur.read_f32()? as f64);
                Ok(UsdValue::Tuple(vec![UsdValue::Num(w), UsdValue::Num(ix), UsdValue::Num(iy), UsdValue::Num(iz)]))
            }
            TY_QUATH => {
                let (ix, iy, iz, w) = (
                    f16_to_f64(cur.read_u16()?),
                    f16_to_f64(cur.read_u16()?),
                    f16_to_f64(cur.read_u16()?),
                    f16_to_f64(cur.read_u16()?),
                );
                Ok(UsdValue::Tuple(vec![UsdValue::Num(w), UsdValue::Num(ix), UsdValue::Num(iy), UsdValue::Num(iz)]))
            }
            TY_VEC2D => Ok(UsdValue::Tuple(vec![UsdValue::Num(cur.read_f64()?), UsdValue::Num(cur.read_f64()?)])),
            TY_VEC2F => {
                Ok(UsdValue::Tuple(vec![UsdValue::Num(cur.read_f32()? as f64), UsdValue::Num(cur.read_f32()? as f64)]))
            }
            TY_VEC2H => Ok(UsdValue::Tuple(vec![
                UsdValue::Num(f16_to_f64(cur.read_u16()?)),
                UsdValue::Num(f16_to_f64(cur.read_u16()?)),
            ])),
            TY_VEC2I => {
                Ok(UsdValue::Tuple(vec![UsdValue::Num(cur.read_i32()? as f64), UsdValue::Num(cur.read_i32()? as f64)]))
            }
            TY_VEC3D => Ok(UsdValue::Tuple(vec![
                UsdValue::Num(cur.read_f64()?),
                UsdValue::Num(cur.read_f64()?),
                UsdValue::Num(cur.read_f64()?),
            ])),
            TY_VEC3F => Ok(UsdValue::Tuple(vec![
                UsdValue::Num(cur.read_f32()? as f64),
                UsdValue::Num(cur.read_f32()? as f64),
                UsdValue::Num(cur.read_f32()? as f64),
            ])),
            TY_VEC3H => Ok(UsdValue::Tuple(vec![
                UsdValue::Num(f16_to_f64(cur.read_u16()?)),
                UsdValue::Num(f16_to_f64(cur.read_u16()?)),
                UsdValue::Num(f16_to_f64(cur.read_u16()?)),
            ])),
            TY_VEC3I => Ok(UsdValue::Tuple(vec![
                UsdValue::Num(cur.read_i32()? as f64),
                UsdValue::Num(cur.read_i32()? as f64),
                UsdValue::Num(cur.read_i32()? as f64),
            ])),
            TY_VEC4D => {
                Ok(UsdValue::Tuple((0..4).map(|_| Ok(UsdValue::Num(cur.read_f64()?))).collect::<Result<_, String>>()?))
            }
            TY_VEC4F => Ok(UsdValue::Tuple(
                (0..4).map(|_| Ok(UsdValue::Num(cur.read_f32()? as f64))).collect::<Result<_, String>>()?,
            )),
            TY_VEC4H => Ok(UsdValue::Tuple(
                (0..4).map(|_| Ok(UsdValue::Num(f16_to_f64(cur.read_u16()?)))).collect::<Result<_, String>>()?,
            )),
            TY_VEC4I => Ok(UsdValue::Tuple(
                (0..4).map(|_| Ok(UsdValue::Num(cur.read_i32()? as f64))).collect::<Result<_, String>>()?,
            )),
            TY_MATRIX2D => {
                let mut rows = Vec::with_capacity(2);
                for _ in 0..2 {
                    rows.push(UsdValue::Tuple(vec![UsdValue::Num(cur.read_f64()?), UsdValue::Num(cur.read_f64()?)]));
                }
                Ok(UsdValue::Tuple(rows))
            }
            TY_MATRIX3D => {
                let mut rows = Vec::with_capacity(3);
                for _ in 0..3 {
                    rows.push(UsdValue::Tuple(vec![
                        UsdValue::Num(cur.read_f64()?),
                        UsdValue::Num(cur.read_f64()?),
                        UsdValue::Num(cur.read_f64()?),
                    ]));
                }
                Ok(UsdValue::Tuple(rows))
            }
            TY_MATRIX4D => {
                let mut rows = Vec::with_capacity(4);
                for _ in 0..4 {
                    rows.push(UsdValue::Tuple(vec![
                        UsdValue::Num(cur.read_f64()?),
                        UsdValue::Num(cur.read_f64()?),
                        UsdValue::Num(cur.read_f64()?),
                        UsdValue::Num(cur.read_f64()?),
                    ]));
                }
                Ok(UsdValue::Tuple(rows))
            }
            TY_DICTIONARY => self.read_dictionary(cur, depth),
            TY_TOKEN_LIST_OP => self.read_list_op(cur, |c| Ok(UsdValue::Str(self.token(c.read_u32()?).to_string()))),
            TY_STRING_LIST_OP => self.read_list_op(cur, |c| Ok(UsdValue::Str(self.string(c.read_u32()?).to_string()))),
            TY_PATH_LIST_OP => self.read_list_op(cur, |c| Ok(UsdValue::Path(self.path(c.read_u32()?).to_string()))),
            TY_INT_LIST_OP => self.read_list_op(cur, |c| Ok(UsdValue::Num(c.read_i32()? as f64))),
            TY_INT64_LIST_OP => self.read_list_op(cur, |c| Ok(UsdValue::Num(c.read_i64()? as f64))),
            TY_UINT_LIST_OP => self.read_list_op(cur, |c| Ok(UsdValue::Num(c.read_u32()? as f64))),
            TY_UINT64_LIST_OP => self.read_list_op(cur, |c| Ok(UsdValue::Num(c.read_u64()? as f64))),
            TY_SPECIFIER_LIST_OP => self.read_list_op(cur, |c| Ok(UsdValue::Num(c.read_u32()? as f64))),
            TY_REFERENCE_LIST_OP => self.read_list_op(cur, |c| {
                let asset = self.string(c.read_u32()?).to_string();
                let prim = self.path(c.read_u32()?).to_string();
                let _offset = c.read_f64()?;
                let _scale = c.read_f64()?;
                let _custom = self.read_dictionary(c, depth + 1)?;
                let prim_opt = (!prim.is_empty()).then_some(prim);
                if asset.is_empty() {
                    Ok(prim_opt.map(UsdValue::Path).unwrap_or(UsdValue::NoneVal))
                } else {
                    Ok(UsdValue::AssetRef { asset, prim_path: prim_opt })
                }
            }),
            TY_PAYLOAD_LIST_OP => self.read_list_op(cur, |c| {
                let asset = self.string(c.read_u32()?).to_string();
                let prim = self.path(c.read_u32()?).to_string();
                if self.version_ge(0, 8) {
                    let _offset = c.read_f64()?;
                    let _scale = c.read_f64()?;
                }
                let prim_opt = (!prim.is_empty()).then_some(prim);
                if asset.is_empty() {
                    Ok(prim_opt.map(UsdValue::Path).unwrap_or(UsdValue::NoneVal))
                } else {
                    Ok(UsdValue::AssetRef { asset, prim_path: prim_opt })
                }
            }),
            TY_PAYLOAD => {
                let asset = self.string(cur.read_u32()?).to_string();
                let prim = self.path(cur.read_u32()?).to_string();
                if self.version_ge(0, 8) {
                    let _offset = cur.read_f64()?;
                    let _scale = cur.read_f64()?;
                }
                let prim_opt = (!prim.is_empty()).then_some(prim);
                if asset.is_empty() {
                    Ok(prim_opt.map(UsdValue::Path).unwrap_or(UsdValue::NoneVal))
                } else {
                    Ok(UsdValue::AssetRef { asset, prim_path: prim_opt })
                }
            }
            TY_PATH_VECTOR => {
                let n_raw = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: path vector count overflow")?;
                let n = cur.check_count(n_raw, 4, MAX_ARRAY_ELEMS, "path vector")?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(UsdValue::Path(self.path(cur.read_u32()?).to_string()));
                }
                Ok(UsdValue::Array(v))
            }
            TY_TOKEN_VECTOR => {
                let n_raw = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: token vector count overflow")?;
                let n = cur.check_count(n_raw, 4, MAX_ARRAY_ELEMS, "token vector")?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(UsdValue::Str(self.token(cur.read_u32()?).to_string()));
                }
                Ok(UsdValue::Array(v))
            }
            TY_STRING_VECTOR => {
                let n_raw = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: string vector count overflow")?;
                let n = cur.check_count(n_raw, 4, MAX_ARRAY_ELEMS, "string vector")?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(UsdValue::Str(self.string(cur.read_u32()?).to_string()));
                }
                Ok(UsdValue::Array(v))
            }
            TY_DOUBLE_VECTOR => {
                let n_raw = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: double vector count overflow")?;
                let n = cur.check_count(n_raw, 8, MAX_ARRAY_ELEMS, "double vector")?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(UsdValue::Num(cur.read_f64()?));
                }
                Ok(UsdValue::Array(v))
            }
            TY_VARIANT_SELECTION_MAP => {
                let n_raw = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: variant map count overflow")?;
                let n = cur.check_count(n_raw, 8, MAX_TABLE_ENTRIES, "variant selection map")?;
                let mut map = BTreeMap::new();
                for _ in 0..n {
                    let k = self.string(cur.read_u32()?).to_string();
                    let v = self.string(cur.read_u32()?).to_string();
                    map.insert(k, UsdValue::Str(v));
                }
                Ok(UsdValue::Dict(map))
            }
            TY_TIME_SAMPLES => {
                // Relative offset to `times` ValueRep (when `times_rel >= 8`, inline times payload +
                // 8-byte ValueRep immediately precede `vals_rel`; when `times_rel < 0`, `times` was
                // deduplicated earlier and `vals_rel` immediately follows `times_rel`).
                let times_pos = cur.pos;
                let times_rel = cur.read_i64()?;
                if times_rel >= 8 {
                    let after_times = (times_pos as i64)
                        .checked_add(times_rel)
                        .and_then(|p| p.checked_add(8))
                        .ok_or("USDC: TimeSamples times offset overflow")?;
                    if after_times < 0 || (after_times as usize) > self.bytes.len() {
                        return Ok(UsdValue::NoneVal);
                    }
                    cur.pos = after_times as usize;
                } else if times_rel > 0 {
                    return Ok(UsdValue::NoneVal);
                }
                let vals_pos = cur.pos;
                let vals_rel = cur.read_i64()?;
                let target = (vals_pos as i64).checked_add(vals_rel).ok_or("USDC: TimeSamples offset overflow")?;
                if target < 0 || (target as usize) > self.bytes.len() {
                    return Ok(UsdValue::NoneVal);
                }
                let mut vcur = Cursor::new(self.bytes, target as usize)?;
                let n_vals = usize::try_from(vcur.read_u64()?).map_err(|_| "USDC: TimeSamples count overflow")?;
                if n_vals == 0 || vcur.remaining() < 8 {
                    return Ok(UsdValue::NoneVal);
                }
                let first_rep = vcur.read_u64()?;
                self.unpack_value(first_rep, depth + 1)
            }
            TY_LAYER_OFFSET_VECTOR | TY_UNREGISTERED_VALUE | TY_UNREGISTERED_VALUE_LIST_OP => Ok(UsdValue::NoneVal),
            _ => Ok(UsdValue::NoneVal),
        }
    }

    fn read_dictionary(&self, cur: &mut Cursor<'a>, depth: usize) -> Result<UsdValue, String> {
        if depth > MAX_VALUE_DEPTH {
            return Ok(UsdValue::Dict(BTreeMap::new()));
        }
        let n_raw = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: dictionary count overflow")?;
        // Each entry takes at least 4 (StringIndex) + 8 (int64 relative offset) = 12 bytes.
        let n = cur.check_count(n_raw, 12, MAX_TABLE_ENTRIES, "dictionary")?;
        let mut map = BTreeMap::new();
        for _ in 0..n {
            let key = self.string(cur.read_u32()?).to_string();
            // OpenUSD Crate `_Write(VtDictionary)` writes each value via recursive relative offset:
            //   pos0:      int64_t rel_offset (from pos0 to ValueRep)
            //   pos0 + 8:  [K bytes out-of-line value payload, if rel_offset > 8]
            //   rep_pos:   uint64_t ValueRep (at pos0 + rel_offset)
            //   next:      pos0 + rel_offset + 8 (for rel_offset >= 8) or pos0 + 8 (for rel_offset <= 0)
            let pos0 = cur.pos;
            let rel_offset = cur.read_i64()?;
            let rep_opt: Option<u64> = if rel_offset == 0 {
                None
            } else if rel_offset >= 8 {
                let rep_pos_i = (pos0 as i64).checked_add(rel_offset).ok_or("USDC: dictionary offset overflow")?;
                let rep_pos = usize::try_from(rep_pos_i).map_err(|_| "USDC: dictionary offset negative")?;
                let next_pos = rep_pos.checked_add(8).ok_or("USDC: dictionary next offset overflow")?;
                if next_pos > self.bytes.len() {
                    return Err(format!("USDC: dictionary entry offset {rep_pos}..{next_pos} out of bounds"));
                }
                let mut rcur = Cursor::new(self.bytes, rep_pos)?;
                let mut rep = rcur.read_u64()?;
                // Fallback sanity check: standard ValueRep reserves bits 56..60 as zero and ty <= 64.
                let is_plausible_rep = |r: u64| (r & 0x1F00_0000_0000_0000) == 0 && ((r >> 48) & 0xFF) <= 64;
                if rel_offset > 8 && !is_plausible_rep(rep) && pos0 + 16 <= self.bytes.len() {
                    let mut alt_cur = Cursor::new(self.bytes, pos0 + 8)?;
                    let alt_rep = alt_cur.read_u64()?;
                    if is_plausible_rep(alt_rep) {
                        rep = alt_rep;
                    }
                }
                cur.pos = next_pos;
                Some(rep)
            } else if rel_offset < 0 {
                let rep_pos_i = (pos0 as i64).checked_add(rel_offset).ok_or("USDC: dictionary neg offset overflow")?;
                if rep_pos_i < 0 {
                    return Err("USDC: dictionary negative offset before start of file".into());
                }
                let rep_pos = rep_pos_i as usize;
                let mut rcur = Cursor::new(self.bytes, rep_pos)?;
                Some(rcur.read_u64()?)
            } else {
                return Err(format!("USDC: invalid dictionary relative offset {rel_offset}"));
            };
            let val = match rep_opt {
                Some(rep) => self.unpack_value(rep, depth + 1).unwrap_or(UsdValue::NoneVal),
                None => UsdValue::NoneVal,
            };
            map.insert(key, val);
        }
        Ok(UsdValue::Dict(map))
    }

    fn read_list_op<F>(&self, cur: &mut Cursor<'a>, mut read_item: F) -> Result<UsdValue, String>
    where
        F: FnMut(&mut Cursor<'a>) -> Result<UsdValue, String>,
    {
        let h = cur.read_u8()?;
        let is_explicit = (h & 0x01) != 0;
        let read_vec = |c: &mut Cursor<'a>, f: &mut F| -> Result<Vec<UsdValue>, String> {
            let n_raw = usize::try_from(c.read_u64()?).map_err(|_| "USDC: ListOp count overflow")?;
            // Every ListOp item consumes at least 4 bytes (index or int32).
            let n = c.check_count(n_raw, 4, MAX_TABLE_ENTRIES, "ListOp items")?;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f(c)?);
            }
            Ok(v)
        };
        // OpenUSD Crate serializes SdfListOp vectors in the order:
        //   explicit (0x02), added (0x04), prepended (0x20), appended (0x40), deleted (0x08), ordered (0x10).
        let explicit = if (h & 0x02) != 0 { read_vec(cur, &mut read_item)? } else { Vec::new() };
        let added = if (h & 0x04) != 0 { read_vec(cur, &mut read_item)? } else { Vec::new() };
        let prepended = if (h & 0x20) != 0 { read_vec(cur, &mut read_item)? } else { Vec::new() };
        let appended = if (h & 0x40) != 0 { read_vec(cur, &mut read_item)? } else { Vec::new() };
        let _deleted = if (h & 0x08) != 0 { read_vec(cur, &mut read_item)? } else { Vec::new() };
        let ordered = if (h & 0x10) != 0 { read_vec(cur, &mut read_item)? } else { Vec::new() };

        let mut combined = if is_explicit {
            explicit
        } else {
            let mut v = Vec::with_capacity(prepended.len() + added.len() + appended.len() + ordered.len());
            v.extend(prepended);
            v.extend(added);
            v.extend(appended);
            if v.is_empty() {
                v.extend(ordered);
            }
            v
        };
        combined.retain(|v| !matches!(v, UsdValue::NoneVal));
        Ok(UsdValue::Array(combined))
    }

    fn unpack_array(&self, ty: u8, offset: usize, is_compressed: bool) -> Result<UsdValue, String> {
        let mut cur = Cursor::new(self.bytes, offset)?;
        let n = self.read_count(&mut cur)?;
        if n == 0 {
            return Ok(UsdValue::Array(Vec::new()));
        }
        if n > MAX_ARRAY_ELEMS {
            return Err(format!("USDC: array length {n} exceeds limit {MAX_ARRAY_ELEMS}"));
        }
        match ty {
            TY_INT => {
                let vals: Vec<i32> = if is_compressed && n >= MIN_COMPRESSED_ARRAY_SIZE {
                    cur.read_compressed_i32(n)?
                } else {
                    cur.check_count(n, 4, MAX_ARRAY_ELEMS, "int[]")?;
                    (0..n).map(|_| cur.read_i32()).collect::<Result<_, _>>()?
                };
                Ok(UsdValue::IntArray(vals))
            }
            TY_UINT => {
                let vals: Vec<u32> = if is_compressed && n >= MIN_COMPRESSED_ARRAY_SIZE {
                    cur.read_compressed_u32(n)?
                } else {
                    cur.check_count(n, 4, MAX_ARRAY_ELEMS, "uint[]")?;
                    (0..n).map(|_| cur.read_u32()).collect::<Result<_, _>>()?
                };
                Ok(UsdValue::Array(vals.into_iter().map(|v| UsdValue::Num(v as f64)).collect()))
            }
            TY_INT64 => {
                let vals: Vec<i64> = if is_compressed && n >= MIN_COMPRESSED_ARRAY_SIZE {
                    cur.read_compressed_i64(n)?
                } else {
                    cur.check_count(n, 8, MAX_ARRAY_ELEMS, "int64[]")?;
                    (0..n).map(|_| cur.read_i64()).collect::<Result<_, _>>()?
                };
                Ok(UsdValue::Array(vals.into_iter().map(|v| UsdValue::Num(v as f64)).collect()))
            }
            TY_UINT64 => {
                let vals: Vec<u64> = if is_compressed && n >= MIN_COMPRESSED_ARRAY_SIZE {
                    cur.read_compressed_i64(n)?.into_iter().map(|v| v as u64).collect()
                } else {
                    cur.check_count(n, 8, MAX_ARRAY_ELEMS, "uint64[]")?;
                    (0..n).map(|_| cur.read_u64()).collect::<Result<_, _>>()?
                };
                Ok(UsdValue::Array(vals.into_iter().map(|v| UsdValue::Num(v as f64)).collect()))
            }
            TY_FLOAT => {
                let vals = self.read_float_array(&mut cur, n, is_compressed, 4)?;
                Ok(UsdValue::Array(vals.into_iter().map(UsdValue::Num).collect()))
            }
            TY_DOUBLE => {
                let vals = self.read_float_array(&mut cur, n, is_compressed, 8)?;
                Ok(UsdValue::Array(vals.into_iter().map(UsdValue::Num).collect()))
            }
            TY_HALF => {
                let vals = self.read_float_array(&mut cur, n, is_compressed, 2)?;
                Ok(UsdValue::Array(vals.into_iter().map(UsdValue::Num).collect()))
            }
            TY_BOOL => {
                let raw = self.read_maybe_compressed_bytes(&mut cur, n, is_compressed)?;
                Ok(UsdValue::Array(raw.into_iter().map(|b| UsdValue::Bool(b != 0)).collect()))
            }
            TY_UCHAR => {
                let raw = self.read_maybe_compressed_bytes(&mut cur, n, is_compressed)?;
                Ok(UsdValue::Array(raw.into_iter().map(|b| UsdValue::Num(b as f64)).collect()))
            }
            TY_TOKEN => {
                cur.check_count(n, 4, MAX_ARRAY_ELEMS, "token[]")?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(UsdValue::Str(self.token(cur.read_u32()?).to_string()));
                }
                Ok(UsdValue::Array(out))
            }
            TY_STRING => {
                cur.check_count(n, 4, MAX_ARRAY_ELEMS, "string[]")?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(UsdValue::Str(self.string(cur.read_u32()?).to_string()));
                }
                Ok(UsdValue::Array(out))
            }
            TY_ASSET_PATH => {
                cur.check_count(n, 4, MAX_ARRAY_ELEMS, "asset[]")?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(UsdValue::Asset(self.token(cur.read_u32()?).to_string()));
                }
                Ok(UsdValue::Array(out))
            }
            TY_PATH => {
                cur.check_count(n, 4, MAX_ARRAY_ELEMS, "path[]")?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    out.push(UsdValue::Path(self.path(cur.read_u32()?).to_string()));
                }
                Ok(UsdValue::Array(out))
            }
            TY_VEC2F => self.read_vec_array_f32(&mut cur, n, 2, is_compressed),
            TY_VEC3F => self.read_vec3_array_f32_compact(&mut cur, n, is_compressed),
            TY_VEC4F => self.read_vec_array_f32(&mut cur, n, 4, is_compressed),
            TY_VEC2D => self.read_vec_array_f64(&mut cur, n, 2, is_compressed),
            TY_VEC3D => self.read_vec_array_f64(&mut cur, n, 3, is_compressed),
            TY_VEC4D => self.read_vec_array_f64(&mut cur, n, 4, is_compressed),
            TY_VEC2H => self.read_vec_array_f16(&mut cur, n, 2, is_compressed),
            TY_VEC3H => self.read_vec_array_f16(&mut cur, n, 3, is_compressed),
            TY_VEC4H => self.read_vec_array_f16(&mut cur, n, 4, is_compressed),
            TY_VEC2I => self.read_vec_array_i32(&mut cur, n, 2, is_compressed),
            TY_VEC3I => self.read_vec_array_i32(&mut cur, n, 3, is_compressed),
            TY_VEC4I => self.read_vec_array_i32(&mut cur, n, 4, is_compressed),
            TY_QUATF => {
                let bytes_len = n.checked_mul(16).ok_or("USDC: quatf[] size overflow")?;
                let raw = self.read_maybe_compressed_bytes(&mut cur, bytes_len, is_compressed)?;
                let mut out = Vec::with_capacity(raw.len() / 16);
                for chunk in raw.chunks_exact(16) {
                    let ix = f32::from_le_bytes(chunk[0..4].try_into().unwrap()) as f64;
                    let iy = f32::from_le_bytes(chunk[4..8].try_into().unwrap()) as f64;
                    let iz = f32::from_le_bytes(chunk[8..12].try_into().unwrap()) as f64;
                    let w = f32::from_le_bytes(chunk[12..16].try_into().unwrap()) as f64;
                    out.push(UsdValue::Tuple(vec![
                        UsdValue::Num(w),
                        UsdValue::Num(ix),
                        UsdValue::Num(iy),
                        UsdValue::Num(iz),
                    ]));
                }
                Ok(UsdValue::Array(out))
            }
            TY_QUATD => {
                let bytes_len = n.checked_mul(32).ok_or("USDC: quatd[] size overflow")?;
                let raw = self.read_maybe_compressed_bytes(&mut cur, bytes_len, is_compressed)?;
                let mut out = Vec::with_capacity(raw.len() / 32);
                for chunk in raw.chunks_exact(32) {
                    let ix = f64::from_le_bytes(chunk[0..8].try_into().unwrap());
                    let iy = f64::from_le_bytes(chunk[8..16].try_into().unwrap());
                    let iz = f64::from_le_bytes(chunk[16..24].try_into().unwrap());
                    let w = f64::from_le_bytes(chunk[24..32].try_into().unwrap());
                    out.push(UsdValue::Tuple(vec![
                        UsdValue::Num(w),
                        UsdValue::Num(ix),
                        UsdValue::Num(iy),
                        UsdValue::Num(iz),
                    ]));
                }
                Ok(UsdValue::Array(out))
            }
            _ => Ok(UsdValue::Array(Vec::new())),
        }
    }

    fn read_maybe_compressed_bytes(
        &self,
        cur: &mut Cursor<'a>,
        uncomp_len: usize,
        is_compressed: bool,
    ) -> Result<Vec<u8>, String> {
        if uncomp_len > MAX_UNCOMPRESSED_BYTES {
            return Err(format!("USDC: array byte length {uncomp_len} exceeds 512 MiB limit"));
        }
        if is_compressed {
            let comp_len = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: compressed length overflow")?;
            let comp = cur.read_bytes(comp_len)?;
            crate_decompress(comp, uncomp_len)
        } else {
            Ok(cur.read_bytes(uncomp_len)?.to_vec())
        }
    }

    fn read_float_array(
        &self,
        cur: &mut Cursor<'a>,
        n: usize,
        is_compressed: bool,
        elem_bytes: usize,
    ) -> Result<Vec<f64>, String> {
        let decode_raw = |raw: &[u8], count: usize| -> Result<Vec<f64>, String> {
            let mut out = Vec::with_capacity(count.min(raw.len() / elem_bytes.max(1)));
            match elem_bytes {
                2 => {
                    for c in raw.chunks_exact(2).take(count) {
                        out.push(f16_to_f64(u16::from_le_bytes([c[0], c[1]])));
                    }
                }
                4 => {
                    for c in raw.chunks_exact(4).take(count) {
                        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64);
                    }
                }
                _ => {
                    for c in raw.chunks_exact(8).take(count) {
                        out.push(f64::from_le_bytes(c.try_into().unwrap()));
                    }
                }
            }
            Ok(out)
        };

        let raw_bytes = n.checked_mul(elem_bytes).ok_or("USDC: float[] byte size overflow")?;
        if !is_compressed || n < MIN_COMPRESSED_ARRAY_SIZE {
            let raw = cur.read_bytes(raw_bytes)?;
            return decode_raw(raw, n);
        }

        // OpenUSD Crate float compression modes:
        //   't' (116) or 2: lookup table + compressed u32 indices
        //   'i' (105) or 3: integer-coded exact integer floats
        //   0: uncompressed
        //   1: raw LZ4 compressed
        let code = cur.read_i8()?;
        match code {
            0 => {
                let raw = cur.read_bytes(raw_bytes)?;
                decode_raw(raw, n)
            }
            1 => {
                let comp_len = usize::try_from(cur.read_u64()?).map_err(|_| "USDC: float[] comp_len overflow")?;
                let comp = cur.read_bytes(comp_len)?;
                let raw = crate_decompress(comp, raw_bytes)?;
                decode_raw(&raw, n)
            }
            2 | 116 => {
                // 't' (LookupTable)
                let lut_len = cur.read_u32()? as usize;
                let lut_bytes = lut_len.checked_mul(elem_bytes).ok_or("USDC: float LUT size overflow")?;
                let lut_raw = cur.read_bytes(lut_bytes)?;
                let lut = decode_raw(lut_raw, lut_len)?;
                let indices = cur.read_compressed_u32(n)?;
                let mut out = Vec::with_capacity(indices.len());
                for idx in indices {
                    out.push(lut.get(idx as usize).copied().unwrap_or(0.0));
                }
                Ok(out)
            }
            3 | 105 => {
                // 'i' (CompressedInts)
                let ints = cur.read_compressed_i32(n)?;
                Ok(ints.into_iter().map(|v| v as f64).collect())
            }
            other => Err(format!("USDC: unknown compressed float array mode {other}")),
        }
    }

    /// Decodes `point3f[]` / `vec3f[]` / `color3f[]` directly into compact [`UsdValue::Vec3Array`]
    /// (`12 B/elem`, single allocation) instead of boxed `UsdValue::Tuple` nodes (`~208 B/elem`).
    fn read_vec3_array_f32_compact(
        &self,
        cur: &mut Cursor<'a>,
        n: usize,
        is_compressed: bool,
    ) -> Result<UsdValue, String> {
        let bytes_len = n.checked_mul(12).ok_or("USDC: vec3f[] size overflow")?;
        if !is_compressed {
            let raw = cur.read_bytes(bytes_len)?;
            let mut out = Vec::with_capacity(n);
            for chunk in raw.chunks_exact(12) {
                let x = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
                let y = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
                let z = f32::from_le_bytes(chunk[8..12].try_into().unwrap());
                out.push([x, y, z]);
            }
            return Ok(UsdValue::Vec3Array(out));
        }
        let raw = self.read_maybe_compressed_bytes(cur, bytes_len, true)?;
        let mut out = Vec::with_capacity(raw.len() / 12);
        for chunk in raw.chunks_exact(12) {
            let x = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let y = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let z = f32::from_le_bytes(chunk[8..12].try_into().unwrap());
            out.push([x, y, z]);
        }
        Ok(UsdValue::Vec3Array(out))
    }

    fn read_vec_array_f32(
        &self,
        cur: &mut Cursor<'a>,
        n: usize,
        k: usize,
        is_compressed: bool,
    ) -> Result<UsdValue, String> {
        let bytes_len = n.checked_mul(k).and_then(|v| v.checked_mul(4)).ok_or("USDC: vecf[] size overflow")?;
        let raw = self.read_maybe_compressed_bytes(cur, bytes_len, is_compressed)?;
        let mut out = Vec::with_capacity(raw.len() / (k * 4));
        for chunk in raw.chunks_exact(k * 4) {
            let mut tup = Vec::with_capacity(k);
            for j in 0..k {
                let v = f32::from_le_bytes(chunk[j * 4..j * 4 + 4].try_into().unwrap()) as f64;
                tup.push(UsdValue::Num(v));
            }
            out.push(UsdValue::Tuple(tup));
        }
        Ok(UsdValue::Array(out))
    }

    fn read_vec_array_f64(
        &self,
        cur: &mut Cursor<'a>,
        n: usize,
        k: usize,
        is_compressed: bool,
    ) -> Result<UsdValue, String> {
        let bytes_len = n.checked_mul(k).and_then(|v| v.checked_mul(8)).ok_or("USDC: vecd[] size overflow")?;
        let raw = self.read_maybe_compressed_bytes(cur, bytes_len, is_compressed)?;
        let mut out = Vec::with_capacity(raw.len() / (k * 8));
        for chunk in raw.chunks_exact(k * 8) {
            let mut tup = Vec::with_capacity(k);
            for j in 0..k {
                let v = f64::from_le_bytes(chunk[j * 8..j * 8 + 8].try_into().unwrap());
                tup.push(UsdValue::Num(v));
            }
            out.push(UsdValue::Tuple(tup));
        }
        Ok(UsdValue::Array(out))
    }

    fn read_vec_array_f16(
        &self,
        cur: &mut Cursor<'a>,
        n: usize,
        k: usize,
        is_compressed: bool,
    ) -> Result<UsdValue, String> {
        let bytes_len = n.checked_mul(k).and_then(|v| v.checked_mul(2)).ok_or("USDC: vech[] size overflow")?;
        let raw = self.read_maybe_compressed_bytes(cur, bytes_len, is_compressed)?;
        let mut out = Vec::with_capacity(raw.len() / (k * 2));
        for chunk in raw.chunks_exact(k * 2) {
            let mut tup = Vec::with_capacity(k);
            for j in 0..k {
                let v = f16_to_f64(u16::from_le_bytes([chunk[j * 2], chunk[j * 2 + 1]]));
                tup.push(UsdValue::Num(v));
            }
            out.push(UsdValue::Tuple(tup));
        }
        Ok(UsdValue::Array(out))
    }

    fn read_vec_array_i32(
        &self,
        cur: &mut Cursor<'a>,
        n: usize,
        k: usize,
        is_compressed: bool,
    ) -> Result<UsdValue, String> {
        let bytes_len = n.checked_mul(k).and_then(|v| v.checked_mul(4)).ok_or("USDC: veci[] size overflow")?;
        let raw = self.read_maybe_compressed_bytes(cur, bytes_len, is_compressed)?;
        let mut out = Vec::with_capacity(raw.len() / (k * 4));
        for chunk in raw.chunks_exact(k * 4) {
            let mut tup = Vec::with_capacity(k);
            for j in 0..k {
                let v = i32::from_le_bytes(chunk[j * 4..j * 4 + 4].try_into().unwrap()) as f64;
                tup.push(UsdValue::Num(v));
            }
            out.push(UsdValue::Tuple(tup));
        }
        Ok(UsdValue::Array(out))
    }

    /// Reads all `(field_name, decoded_value)` pairs belonging to fieldset starting at `fs_idx`.
    /// Non-critical field decode failures degrade to [`UsdValue::NoneVal`] so newer Crate/Omniverse
    /// custom metadata fields never abort import of valid geometry and physics specs.
    fn fieldset_fields(&self, fs_idx: u32) -> BTreeMap<String, UsdValue> {
        let mut out = BTreeMap::new();
        let mut i = fs_idx as usize;
        let max_fields = self.fieldsets.len().saturating_sub(i);
        for _ in 0..max_fields {
            let Some(&fidx) = self.fieldsets.get(i) else { break };
            if fidx == u32::MAX {
                break;
            }
            if let Some(&(tidx, rep)) = self.fields.get(fidx as usize) {
                let name = self.token(tidx).to_string();
                let val = self.unpack_value(rep, 0).unwrap_or(UsdValue::NoneVal);
                out.insert(name, val);
            }
            i += 1;
        }
        out
    }
}

/// Returns `true` for large shading/skinning mesh attributes that OMP does not consume and can
/// skip unpacking entirely during binary Crate decoding (avoiding multi-hundred-MB allocations).
fn is_skippable_usdc_attr(prop_name: &str) -> bool {
    matches!(
        prop_name,
        "normals"
            | "primvars:normals"
            | "primvars:st"
            | "primvars:st:indices"
            | "primvars:st0"
            | "primvars:st0:indices"
            | "primvars:st1"
            | "primvars:st1:indices"
            | "primvars:uv"
            | "primvars:uv:indices"
            | "primvars:UVMap"
            | "primvars:UVMap:indices"
            | "primvars:tangents"
            | "primvars:bitangents"
            | "velocities"
            | "accelerations"
            | "primvars:ial_wear"
            | "skel:jointIndices"
            | "skel:jointWeights"
    )
}

/// Resolves variant selection brackets `{set=sel}` inside a Crate spec path against authored
/// `variantSelection` maps. Returns `Some(clean_path)` when all bracketed variant selections match
/// the active selection (or when no brackets are present), and `None` for unselected variant branches.
fn resolve_variant_path(path: &str, selections: &BTreeMap<String, BTreeMap<String, String>>) -> Option<String> {
    if !path.contains('{') {
        return Some(path.to_string());
    }
    let mut out = String::with_capacity(path.len());
    let mut rest = path;
    while let Some(open) = rest.find('{') {
        let prefix_part = &rest[..open];
        out.push_str(prefix_part);
        let after_open = &rest[open + 1..];
        let close = after_open.find('}')?;
        let inner = &after_open[..close];
        let (vset, vsel) = inner.split_once('=')?;
        if vsel.is_empty() {
            return None;
        }
        let host_path = out.trim_end_matches('/');
        let selected = selections.get(host_path).and_then(|m| m.get(vset)).map(String::as_str);
        if selected != Some(vsel) {
            return None;
        }
        rest = &after_open[close + 1..];
    }
    out.push_str(rest);
    Some(out)
}

/// Merges weaker metadata/apiSchemas from a selected `SPEC_VARIANT` underneath a prim spec.
fn merge_variant_fields_under(prim: &mut UsdPrim, mut fields: BTreeMap<String, UsdValue>) {
    if prim.type_name.is_empty()
        && let Some(tn) = fields.remove("typeName").and_then(|v| v.as_str().map(str::to_string))
    {
        prim.type_name = tn;
    } else {
        fields.remove("typeName");
    }
    fields.remove("specifier");
    fields.remove("primChildren");
    fields.remove("properties");
    if let Some(apis) = fields.get("apiSchemas").map(UsdValue::as_str_array) {
        for api in apis {
            if !prim.api_schemas.contains(&api) {
                prim.api_schemas.push(api);
            }
        }
    }
    for (k, v) in fields {
        if matches!(k.as_str(), "references" | "payload" | "apiSchemas")
            && let Some(existing) = prim.metadata.get_mut(&k)
        {
            let mut merged = match std::mem::replace(existing, UsdValue::NoneVal) {
                UsdValue::Array(arr) => arr,
                other => vec![other],
            };
            match v {
                UsdValue::Array(more) => merged.extend(more),
                other => merged.push(other),
            }
            *existing = UsdValue::Array(merged);
        } else {
            prim.metadata.entry(k).or_insert(v);
        }
    }
}

// --------------------------------------------------------------------------- Stage Builder

/// Parses a binary OpenUSD Crate (`.usdc`) buffer into the unified [`UsdStage`] AST.
pub fn parse_usdc(bytes: &[u8]) -> Result<UsdStage, String> {
    let cf = CrateFile::parse(bytes)?;

    let mut stage_meta: BTreeMap<String, UsdValue> = BTreeMap::new();
    let mut prim_map: BTreeMap<String, UsdPrim> = BTreeMap::new();
    let mut prop_entries: Vec<(String, String, bool, UsdAttr)> = Vec::new();
    let mut variant_prop_entries: Vec<(String, String, bool, UsdAttr)> = Vec::new();
    let mut child_order: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut variant_selections: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut pending_variant_specs: Vec<(String, u32, u32)> = Vec::new();

    // Pass 1: decode non-variant specs and collect prim `variantSelection` maps.
    for &(pidx, fs_idx, spec_ty) in &cf.specs {
        if !matches!(spec_ty, SPEC_PSEUDO_ROOT | SPEC_PRIM | SPEC_ATTRIBUTE | SPEC_RELATIONSHIP | SPEC_VARIANT) {
            continue;
        }
        let path = cf.path(pidx);
        if path.is_empty() {
            continue;
        }
        if path.contains('{') {
            pending_variant_specs.push((path.to_string(), fs_idx, spec_ty));
            continue;
        }
        if spec_ty == SPEC_ATTRIBUTE
            && let Some((_, prop_name)) = path.rsplit_once('.')
            && is_skippable_usdc_attr(prop_name)
        {
            continue;
        }
        let path = path.to_string();
        let mut fields = cf.fieldset_fields(fs_idx);
        match spec_ty {
            SPEC_PSEUDO_ROOT => {
                if let Some(UsdValue::Array(children)) = fields.remove("primChildren") {
                    let order = children.into_iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
                    child_order.insert("/".to_string(), order);
                }
                stage_meta.extend(fields);
            }
            SPEC_PRIM => {
                if let Some(UsdValue::Dict(vsel)) = fields.get("variantSelection") {
                    let entry = variant_selections.entry(path.clone()).or_default();
                    for (k, v) in vsel {
                        if let Some(s) = v.as_str() {
                            entry.insert(k.clone(), s.to_string());
                        }
                    }
                }
                let specifier = fields
                    .remove("specifier")
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_else(|| "def".to_string());
                let type_name =
                    fields.remove("typeName").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
                let api_schemas = fields.get("apiSchemas").map(UsdValue::as_str_array).unwrap_or_default();
                if let Some(UsdValue::Array(children)) = fields.remove("primChildren") {
                    let order = children.into_iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
                    child_order.insert(path.clone(), order);
                }
                fields.remove("properties");
                let name = path.rsplit('/').next().unwrap_or("").to_string();
                prim_map.insert(
                    path.clone(),
                    UsdPrim {
                        specifier,
                        type_name,
                        name,
                        path,
                        api_schemas,
                        metadata: fields,
                        attrs: BTreeMap::new(),
                        children: Vec::new(),
                    },
                );
            }
            SPEC_ATTRIBUTE | SPEC_RELATIONSHIP => {
                let Some((prim_path, prop_name)) = path.rsplit_once('.') else { continue };
                let is_rel = spec_ty == SPEC_RELATIONSHIP;
                let type_name = if is_rel {
                    "rel".to_string()
                } else {
                    fields.remove("typeName").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
                };
                let value = if is_rel {
                    fields.remove("targetPaths")
                } else {
                    fields
                        .remove("default")
                        .or_else(|| fields.remove("timeSamples"))
                        .or_else(|| fields.remove("connectionPaths"))
                };
                prop_entries.push((
                    prim_path.to_string(),
                    prop_name.to_string(),
                    is_rel,
                    UsdAttr { type_name, is_rel, value, metadata: fields },
                ));
            }
            _ => {}
        }
    }

    // Pass 2: merge active variant specs (`SPEC_VARIANT` and descendants inside selected variants),
    // discarding unselected variant branches so they never duplicate prims or break paths.
    if !pending_variant_specs.is_empty() && !variant_selections.is_empty() {
        for (raw_path, fs_idx, spec_ty) in pending_variant_specs {
            let Some(clean_path) = resolve_variant_path(&raw_path, &variant_selections) else {
                continue;
            };
            if clean_path.is_empty() || clean_path == "/" {
                continue;
            }
            if spec_ty == SPEC_ATTRIBUTE
                && let Some((_, prop_name)) = clean_path.rsplit_once('.')
                && is_skippable_usdc_attr(prop_name)
            {
                continue;
            }
            let mut fields = cf.fieldset_fields(fs_idx);
            match spec_ty {
                SPEC_VARIANT | SPEC_PRIM => {
                    if let Some(UsdValue::Array(children)) = fields.get("primChildren") {
                        let order: Vec<String> =
                            children.iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
                        child_order.entry(clean_path.clone()).or_insert(order);
                    }
                    if let Some(existing) = prim_map.get_mut(&clean_path) {
                        merge_variant_fields_under(existing, fields);
                    } else if spec_ty == SPEC_PRIM {
                        let specifier = fields
                            .remove("specifier")
                            .and_then(|v| v.as_str().map(str::to_string))
                            .unwrap_or_else(|| "def".to_string());
                        let type_name =
                            fields.remove("typeName").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
                        let api_schemas = fields.get("apiSchemas").map(UsdValue::as_str_array).unwrap_or_default();
                        fields.remove("primChildren");
                        fields.remove("properties");
                        let name = clean_path.rsplit('/').next().unwrap_or("").to_string();
                        prim_map.insert(
                            clean_path.clone(),
                            UsdPrim {
                                specifier,
                                type_name,
                                name,
                                path: clean_path,
                                api_schemas,
                                metadata: fields,
                                attrs: BTreeMap::new(),
                                children: Vec::new(),
                            },
                        );
                    }
                }
                SPEC_ATTRIBUTE | SPEC_RELATIONSHIP => {
                    let Some((prim_path, prop_name)) = clean_path.rsplit_once('.') else { continue };
                    let is_rel = spec_ty == SPEC_RELATIONSHIP;
                    let type_name = if is_rel {
                        "rel".to_string()
                    } else {
                        fields.remove("typeName").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
                    };
                    let value = if is_rel {
                        fields.remove("targetPaths")
                    } else {
                        fields
                            .remove("default")
                            .or_else(|| fields.remove("timeSamples"))
                            .or_else(|| fields.remove("connectionPaths"))
                    };
                    variant_prop_entries.push((
                        prim_path.to_string(),
                        prop_name.to_string(),
                        is_rel,
                        UsdAttr { type_name, is_rel, value, metadata: fields },
                    ));
                }
                _ => {}
            }
        }
    }

    // Ensure any implicit ancestor prims exist so tree assembly never orphans deep specs.
    let existing_paths: Vec<String> = prim_map.keys().cloned().collect();
    for p in &existing_paths {
        let mut cur = p.as_str();
        while let Some((parent, _)) = cur.rsplit_once('/') {
            if parent.is_empty() {
                break;
            }
            if !prim_map.contains_key(parent) {
                let name = parent.rsplit('/').next().unwrap_or("").to_string();
                prim_map.insert(
                    parent.to_string(),
                    UsdPrim {
                        specifier: "over".into(),
                        type_name: String::new(),
                        name,
                        path: parent.to_string(),
                        api_schemas: Vec::new(),
                        metadata: BTreeMap::new(),
                        attrs: BTreeMap::new(),
                        children: Vec::new(),
                    },
                );
            }
            cur = parent;
        }
    }

    // Local prim opinions are stronger than variant opinions (insert local first, variant with `or_insert`).
    for (prim_path, prop_name, _is_rel, attr) in prop_entries {
        if let Some(prim) = prim_map.get_mut(&prim_path) {
            prim.attrs.insert(prop_name, attr);
        }
    }
    for (prim_path, prop_name, _is_rel, attr) in variant_prop_entries {
        if let Some(prim) = prim_map.get_mut(&prim_path) {
            prim.attrs.entry(prop_name).or_insert(attr);
        }
    }

    // Group child paths by parent path and assemble nested `UsdPrim` tree bottom-up.
    let mut children_by_parent: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for p in prim_map.keys() {
        if p == "/" {
            continue;
        }
        let parent = match p.rsplit_once('/') {
            Some(("", _)) => "/".to_string(),
            Some((par, _)) => par.to_string(),
            None => "/".to_string(),
        };
        children_by_parent.entry(parent).or_default().push(p.clone());
    }
    for (par, list) in &mut children_by_parent {
        if let Some(order) = child_order.get(par) {
            list.sort_by_key(|cp| {
                let cname = cp.rsplit('/').next().unwrap_or("");
                order.iter().position(|o| o == cname).unwrap_or(usize::MAX)
            });
        }
    }

    fn build_prim(
        path: &str,
        prim_map: &mut BTreeMap<String, UsdPrim>,
        children_by_parent: &BTreeMap<String, Vec<String>>,
        depth: usize,
    ) -> Option<UsdPrim> {
        if depth >= MAX_PRIM_DEPTH {
            return None;
        }
        let mut prim = prim_map.remove(path)?;
        if let Some(kids) = children_by_parent.get(path) {
            for k in kids {
                if let Some(child) = build_prim(k, prim_map, children_by_parent, depth + 1) {
                    prim.children.push(child);
                }
            }
        }
        Some(prim)
    }

    let mut root_prims = Vec::new();
    if let Some(roots) = children_by_parent.get("/").cloned() {
        for r in roots {
            if let Some(p) = build_prim(&r, &mut prim_map, &children_by_parent, 0) {
                root_prims.push(p);
            }
        }
    }

    let up_axis = stage_meta.get("upAxis").and_then(UsdValue::as_str).unwrap_or("Y").to_string();
    let meters_per_unit =
        stage_meta.get("metersPerUnit").and_then(UsdValue::as_f64).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(1.0);
    let kilograms_per_unit = stage_meta
        .get("kilogramsPerUnit")
        .and_then(UsdValue::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    let default_prim = stage_meta.get("defaultPrim").and_then(UsdValue::as_str).map(str::to_string);
    let doc = stage_meta.get("doc").and_then(UsdValue::as_str).map(str::to_string);

    Ok(UsdStage {
        up_axis,
        meters_per_unit,
        kilograms_per_unit,
        default_prim,
        doc,
        metadata: stage_meta,
        prims: root_prims,
    })
}

// --------------------------------------------------------------------------- Unit Tests + Minimal Crate Writer

#[cfg(test)]
pub(crate) mod test_writer {
    use super::*;

    /// Minimal in-memory OpenUSD Crate v0.8 binary builder for clean-room unit testing.
    pub struct CrateBuilder {
        pub(crate) buf: Vec<u8>,
        tokens: Vec<String>,
        strings: Vec<u32>,
        fields: Vec<(u32, u64)>,
        fieldsets: Vec<u32>,
        path_nodes: Vec<(u32, i32, i32)>,
        num_paths: u32,
        specs: Vec<(u32, u32, u32)>,
    }

    impl CrateBuilder {
        pub fn new() -> Self {
            // Reserve 88-byte bootstrap header
            let mut buf = vec![0u8; 88];
            buf[..8].copy_from_slice(USDC_MAGIC);
            buf[8] = 0;
            buf[9] = 8;
            buf[10] = 0;
            Self {
                buf,
                tokens: vec![String::new()], // token 0 = ""
                strings: Vec::new(),
                fields: Vec::new(),
                fieldsets: Vec::new(),
                path_nodes: Vec::new(),
                num_paths: 0,
                specs: Vec::new(),
            }
        }

        pub fn tok(&mut self, s: &str) -> u32 {
            if let Some(i) = self.tokens.iter().position(|t| t == s) {
                return i as u32;
            }
            let id = self.tokens.len() as u32;
            self.tokens.push(s.to_string());
            id
        }

        pub fn str_idx(&mut self, s: &str) -> u32 {
            let tid = self.tok(s);
            if let Some(i) = self.strings.iter().position(|&x| x == tid) {
                return i as u32;
            }
            let id = self.strings.len() as u32;
            self.strings.push(tid);
            id
        }

        pub fn rep_inline(ty: u8, payload: u64) -> u64 {
            REP_IS_INLINED | ((ty as u64) << 48) | (payload & REP_PAYLOAD_MASK)
        }

        pub fn rep_out_of_line(&mut self, ty: u8, is_array: bool, is_compressed: bool, data: &[u8]) -> u64 {
            let offset = self.buf.len() as u64;
            self.buf.extend_from_slice(data);
            (if is_array { REP_IS_ARRAY } else { 0 })
                | (if is_compressed { REP_IS_COMPRESSED } else { 0 })
                | ((ty as u64) << 48)
                | (offset & REP_PAYLOAD_MASK)
        }

        pub fn rep_token(&mut self, s: &str) -> u64 {
            let tid = self.tok(s);
            Self::rep_inline(TY_TOKEN, tid as u64)
        }

        pub fn rep_string(&mut self, s: &str) -> u64 {
            let sid = self.str_idx(s);
            Self::rep_inline(TY_STRING, sid as u64)
        }

        pub fn rep_f64(&mut self, v: f64) -> u64 {
            self.rep_out_of_line(TY_DOUBLE, false, false, &v.to_le_bytes())
        }

        pub fn rep_f32(&mut self, v: f32) -> u64 {
            Self::rep_inline(TY_FLOAT, v.to_bits() as u64)
        }

        #[allow(dead_code)]
        pub fn rep_bool(&mut self, v: bool) -> u64 {
            Self::rep_inline(TY_BOOL, u64::from(v))
        }

        pub fn rep_vec3d(&mut self, v: [f64; 3]) -> u64 {
            let mut b = Vec::with_capacity(24);
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            self.rep_out_of_line(TY_VEC3D, false, false, &b)
        }

        pub fn rep_vec3f(&mut self, v: [f32; 3]) -> u64 {
            let mut b = Vec::with_capacity(12);
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            self.rep_out_of_line(TY_VEC3F, false, false, &b)
        }

        pub fn rep_quatf(&mut self, wxyz: [f32; 4]) -> u64 {
            // OpenUSD GfQuatf binary order: (ix, iy, iz, real)
            let mut b = Vec::with_capacity(16);
            for x in [wxyz[1], wxyz[2], wxyz[3], wxyz[0]] {
                b.extend_from_slice(&x.to_le_bytes());
            }
            self.rep_out_of_line(TY_QUATF, false, false, &b)
        }

        pub fn rep_vec3f_array(&mut self, pts: &[[f32; 3]]) -> u64 {
            let mut b = Vec::with_capacity(8 + pts.len() * 12);
            b.extend_from_slice(&(pts.len() as u64).to_le_bytes());
            for p in pts {
                for x in p {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            self.rep_out_of_line(TY_VEC3F, true, false, &b)
        }

        pub fn rep_i32_array(&mut self, vals: &[i32], compress: bool) -> u64 {
            let mut b = Vec::new();
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            if compress && vals.len() >= MIN_COMPRESSED_ARRAY_SIZE {
                let enc = encode_i32_compressed(vals);
                b.extend_from_slice(&(enc.len() as u64).to_le_bytes());
                b.extend_from_slice(&enc);
                self.rep_out_of_line(TY_INT, true, true, &b)
            } else {
                for v in vals {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                self.rep_out_of_line(TY_INT, true, false, &b)
            }
        }

        pub fn rep_token_array(&mut self, toks: &[&str]) -> u64 {
            let tids: Vec<u32> = toks.iter().map(|s| self.tok(s)).collect();
            let mut b = Vec::with_capacity(8 + tids.len() * 4);
            b.extend_from_slice(&(tids.len() as u64).to_le_bytes());
            for t in tids {
                b.extend_from_slice(&t.to_le_bytes());
            }
            self.rep_out_of_line(TY_TOKEN, true, false, &b)
        }

        pub fn rep_token_list_op(&mut self, prepended: &[&str]) -> u64 {
            let tids: Vec<u32> = prepended.iter().map(|s| self.tok(s)).collect();
            let mut b = Vec::new();
            b.push(0x20u8); // has_prepended_items
            b.extend_from_slice(&(tids.len() as u64).to_le_bytes());
            for t in tids {
                b.extend_from_slice(&t.to_le_bytes());
            }
            self.rep_out_of_line(TY_TOKEN_LIST_OP, false, false, &b)
        }

        pub fn rep_path_list_op(&mut self, explicit: &[u32]) -> u64 {
            let mut b = Vec::new();
            b.push(0x03u8); // is_explicit | has_explicit_items
            b.extend_from_slice(&(explicit.len() as u64).to_le_bytes());
            for &p in explicit {
                b.extend_from_slice(&p.to_le_bytes());
            }
            self.rep_out_of_line(TY_PATH_LIST_OP, false, false, &b)
        }

        pub fn add_fieldset(&mut self, pairs: &[(&str, u64)]) -> u32 {
            let start = self.fieldsets.len() as u32;
            for &(name, rep) in pairs {
                let tid = self.tok(name);
                let fid = self.fields.len() as u32;
                self.fields.push((tid, rep));
                self.fieldsets.push(fid);
            }
            self.fieldsets.push(u32::MAX);
            start
        }

        /// Registers a flat list of paths (e.g. `["/", "/World", "/World/Box", "/World/Box.size"]`)
        /// into a valid Crate path tree and returns their assigned `PathIndex`es.
        pub fn set_paths(&mut self, paths: &[&str]) -> BTreeMap<String, u32> {
            let mut id_map: BTreeMap<String, u32> = BTreeMap::new();
            let mut children: BTreeMap<String, Vec<(String, i32)>> = BTreeMap::new();
            for &p in paths {
                let id = id_map.len() as u32;
                id_map.insert(p.to_string(), id);
                if p == "/" {
                    continue;
                }
                let (parent, elem) = if let Some((par, prop)) = p.rsplit_once('.') {
                    let tid = self.tok(prop) as i32;
                    (if par.is_empty() { "/".to_string() } else { par.to_string() }, -tid)
                } else {
                    let (par, child) = p.rsplit_once('/').unwrap_or(("", p));
                    let tid = self.tok(child) as i32;
                    (if par.is_empty() { "/".to_string() } else { par.to_string() }, tid)
                };
                children.entry(parent).or_default().push((p.to_string(), elem));
            }
            self.num_paths = id_map.len() as u32;
            self.path_nodes.clear();

            fn emit_node(
                path: &str,
                elem: i32,
                has_sibling: bool,
                id_map: &BTreeMap<String, u32>,
                children: &BTreeMap<String, Vec<(String, i32)>>,
                out: &mut Vec<(u32, i32, i32)>,
            ) {
                let idx = out.len();
                let pid = id_map[path];
                out.push((pid, elem, 0));
                let kids = children.get(path).map(Vec::as_slice).unwrap_or(&[]);
                let has_child = !kids.is_empty();
                for (ki, (kp, kelem)) in kids.iter().enumerate() {
                    emit_node(kp, *kelem, ki + 1 < kids.len(), id_map, children, out);
                }
                let sib_idx = out.len();
                out[idx].2 = match (has_child, has_sibling) {
                    (false, false) => 0,
                    (true, false) => -1,
                    (false, true) => -2,
                    (true, true) => (sib_idx - idx) as i32,
                };
            }

            emit_node("/", 0, false, &id_map, &children, &mut self.path_nodes);
            id_map
        }

        pub fn add_spec(&mut self, pid: u32, fs: u32, spec_ty: u32) {
            self.specs.push((pid, fs, spec_ty));
        }

        pub fn finish(mut self) -> Vec<u8> {
            let mut toc: Vec<(&str, i64, i64)> = Vec::new();

            // TOKENS
            {
                let start = self.buf.len() as i64;
                let mut raw = Vec::new();
                for t in &self.tokens {
                    raw.extend_from_slice(t.as_bytes());
                    raw.push(0);
                }
                let comp = crate_compress_literals(&raw);
                self.buf.extend_from_slice(&(self.tokens.len() as u64).to_le_bytes());
                self.buf.extend_from_slice(&(raw.len() as u64).to_le_bytes());
                self.buf.extend_from_slice(&(comp.len() as u64).to_le_bytes());
                self.buf.extend_from_slice(&comp);
                toc.push(("TOKENS", start, self.buf.len() as i64 - start));
            }
            // STRINGS
            {
                let start = self.buf.len() as i64;
                self.buf.extend_from_slice(&(self.strings.len() as u64).to_le_bytes());
                for &s in &self.strings {
                    self.buf.extend_from_slice(&s.to_le_bytes());
                }
                toc.push(("STRINGS", start, self.buf.len() as i64 - start));
            }
            // FIELDS
            {
                let start = self.buf.len() as i64;
                self.buf.extend_from_slice(&(self.fields.len() as u64).to_le_bytes());
                let tids: Vec<i32> = self.fields.iter().map(|&(t, _)| t as i32).collect();
                let enc_t = encode_i32_compressed(&tids);
                self.buf.extend_from_slice(&(enc_t.len() as u64).to_le_bytes());
                self.buf.extend_from_slice(&enc_t);
                let mut raw_reps = Vec::with_capacity(self.fields.len() * 8);
                for &(_, r) in &self.fields {
                    raw_reps.extend_from_slice(&r.to_le_bytes());
                }
                let comp_r = crate_compress_literals(&raw_reps);
                self.buf.extend_from_slice(&(comp_r.len() as u64).to_le_bytes());
                self.buf.extend_from_slice(&comp_r);
                toc.push(("FIELDS", start, self.buf.len() as i64 - start));
            }
            // FIELDSETS
            {
                let start = self.buf.len() as i64;
                self.buf.extend_from_slice(&(self.fieldsets.len() as u64).to_le_bytes());
                let vals: Vec<i32> = self.fieldsets.iter().map(|&v| v as i32).collect();
                let enc = encode_i32_compressed(&vals);
                self.buf.extend_from_slice(&(enc.len() as u64).to_le_bytes());
                self.buf.extend_from_slice(&enc);
                toc.push(("FIELDSETS", start, self.buf.len() as i64 - start));
            }
            // PATHS
            {
                let start = self.buf.len() as i64;
                self.buf.extend_from_slice(&(self.num_paths as u64).to_le_bytes());
                self.buf.extend_from_slice(&(self.path_nodes.len() as u64).to_le_bytes());
                let pids: Vec<i32> = self.path_nodes.iter().map(|&(p, _, _)| p as i32).collect();
                let elems: Vec<i32> = self.path_nodes.iter().map(|&(_, e, _)| e).collect();
                let jumps: Vec<i32> = self.path_nodes.iter().map(|&(_, _, j)| j).collect();
                for arr in [&pids, &elems, &jumps] {
                    let enc = encode_i32_compressed(arr);
                    self.buf.extend_from_slice(&(enc.len() as u64).to_le_bytes());
                    self.buf.extend_from_slice(&enc);
                }
                toc.push(("PATHS", start, self.buf.len() as i64 - start));
            }
            // SPECS
            {
                let start = self.buf.len() as i64;
                self.buf.extend_from_slice(&(self.specs.len() as u64).to_le_bytes());
                let p: Vec<i32> = self.specs.iter().map(|&(x, _, _)| x as i32).collect();
                let f: Vec<i32> = self.specs.iter().map(|&(_, x, _)| x as i32).collect();
                let t: Vec<i32> = self.specs.iter().map(|&(_, _, x)| x as i32).collect();
                for arr in [&p, &f, &t] {
                    let enc = encode_i32_compressed(arr);
                    self.buf.extend_from_slice(&(enc.len() as u64).to_le_bytes());
                    self.buf.extend_from_slice(&enc);
                }
                toc.push(("SPECS", start, self.buf.len() as i64 - start));
            }

            let toc_offset = self.buf.len() as u64;
            self.buf[16..24].copy_from_slice(&toc_offset.to_le_bytes());
            self.buf.extend_from_slice(&(toc.len() as u64).to_le_bytes());
            for (name, start, size) in toc {
                let mut nb = [0u8; 16];
                nb[..name.len().min(16)].copy_from_slice(&name.as_bytes()[..name.len().min(16)]);
                self.buf.extend_from_slice(&nb);
                self.buf.extend_from_slice(&start.to_le_bytes());
                self.buf.extend_from_slice(&size.to_le_bytes());
            }
            self.buf
        }
    }

    /// Encodes `vals` with Crate prefix-delta 2-bit integer coding + LZ4 framing.
    pub fn encode_i32_compressed(vals: &[i32]) -> Vec<u8> {
        let mut raw = Vec::new();
        let common: i32 = 1;
        raw.extend_from_slice(&common.to_le_bytes());
        let codes_len = (vals.len() * 2).div_ceil(8);
        let mut codes = vec![0u8; codes_len];
        let mut vints = Vec::new();
        let mut prev: i32 = 0;
        for (i, &v) in vals.iter().enumerate() {
            let d = v.wrapping_sub(prev);
            prev = v;
            let code = if d == common {
                0u8
            } else if i8::try_from(d).is_ok() {
                vints.push(d as i8 as u8);
                1u8
            } else if i16::try_from(d).is_ok() {
                vints.extend_from_slice(&(d as i16).to_le_bytes());
                2u8
            } else {
                vints.extend_from_slice(&d.to_le_bytes());
                3u8
            };
            codes[i >> 2] |= code << ((i & 3) * 2);
        }
        raw.extend_from_slice(&codes);
        raw.extend_from_slice(&vints);
        crate_compress_literals(&raw)
    }
}

#[cfg(test)]
mod tests {
    use super::test_writer::CrateBuilder;
    use super::*;
    use crate::model::Value;
    use crate::usd_import::import_usd_physics_bytes;

    #[test]
    fn lz4_block_decompression_handles_literals_and_overlapping_matches() {
        // Encode "ABABABABAB" = literal "AB" (2), match offset 2 len 8 (token = (2<<4)|(8-4) = 0x24)
        let block = [0x24u8, b'A', b'B', 0x02, 0x00];
        let mut out = Vec::new();
        lz4_decompress_block(&block, &mut out, 32).expect("decompress");
        assert_eq!(out, b"ABABABABAB");
    }

    #[test]
    fn roundtrip_minimal_usdc_physics_mesh_joint_and_pbr_material() {
        let mut b = CrateBuilder::new();
        let paths = b.set_paths(&[
            "/",
            "/World",
            "/World/Mat",
            "/World/Mat.outputs:surface",
            "/World/Mat/Surface",
            "/World/Mat/Surface.info:id",
            "/World/Mat/Surface.inputs:diffuseColor",
            "/World/Mat/Surface.inputs:metallic",
            "/World/Mat/Surface.inputs:roughness",
            "/World/Link",
            "/World/Link.xformOp:translate",
            "/World/Link.xformOp:orient",
            "/World/Link.xformOpOrder",
            "/World/Link.physics:mass",
            "/World/Link.material:binding",
            "/World/Link/Geom",
            "/World/Link/Geom.points",
            "/World/Link/Geom.faceVertexCounts",
            "/World/Link/Geom.faceVertexIndices",
            "/World/Hinge",
            "/World/Hinge.physics:body1",
            "/World/Hinge.physics:axis",
            "/World/Hinge.physics:lowerLimit",
            "/World/Hinge.physics:upperLimit",
        ]);

        // Root stage metadata
        let r_up = b.rep_token("Z");
        let r_mpu = b.rep_f64(1.0);
        let r_dp = b.rep_token("World");
        let r_doc = b.rep_string("Binary Crate Test");
        let fs_root =
            b.add_fieldset(&[("upAxis", r_up), ("metersPerUnit", r_mpu), ("defaultPrim", r_dp), ("doc", r_doc)]);
        b.add_spec(paths["/"], fs_root, SPEC_PSEUDO_ROOT);

        // /World
        let r_def = CrateBuilder::rep_inline(TY_SPECIFIER, 0);
        let r_xform = b.rep_token("Xform");
        let fs_world = b.add_fieldset(&[("specifier", r_def), ("typeName", r_xform)]);
        b.add_spec(paths["/World"], fs_world, SPEC_PRIM);

        // /World/Mat + UsdPreviewSurface
        let r_mat = b.rep_token("Material");
        let fs_mat = b.add_fieldset(&[("specifier", r_def), ("typeName", r_mat)]);
        b.add_spec(paths["/World/Mat"], fs_mat, SPEC_PRIM);
        let r_shd = b.rep_token("Shader");
        let fs_surf = b.add_fieldset(&[("specifier", r_def), ("typeName", r_shd)]);
        b.add_spec(paths["/World/Mat/Surface"], fs_surf, SPEC_PRIM);
        let r_id = b.rep_token("UsdPreviewSurface");
        let fs_id = b.add_fieldset(&[("default", r_id)]);
        b.add_spec(paths["/World/Mat/Surface.info:id"], fs_id, SPEC_ATTRIBUTE);
        let r_col = b.rep_vec3f([0.8, 0.2, 0.1]);
        let fs_col = b.add_fieldset(&[("default", r_col)]);
        b.add_spec(paths["/World/Mat/Surface.inputs:diffuseColor"], fs_col, SPEC_ATTRIBUTE);
        let r_met = b.rep_f32(0.85);
        let fs_met = b.add_fieldset(&[("default", r_met)]);
        b.add_spec(paths["/World/Mat/Surface.inputs:metallic"], fs_met, SPEC_ATTRIBUTE);
        let r_rgh = b.rep_f32(0.25);
        let fs_rgh = b.add_fieldset(&[("default", r_rgh)]);
        b.add_spec(paths["/World/Mat/Surface.inputs:roughness"], fs_rgh, SPEC_ATTRIBUTE);

        // /World/Link (RigidBody + Mass + Mesh child)
        let r_apis = b.rep_token_list_op(&["PhysicsRigidBodyAPI", "PhysicsMassAPI"]);
        let fs_link = b.add_fieldset(&[("specifier", r_def), ("typeName", r_xform), ("apiSchemas", r_apis)]);
        b.add_spec(paths["/World/Link"], fs_link, SPEC_PRIM);
        let r_pos = b.rep_vec3d([0.2, -0.3, 0.5]);
        let fs_pos = b.add_fieldset(&[("default", r_pos)]);
        b.add_spec(paths["/World/Link.xformOp:translate"], fs_pos, SPEC_ATTRIBUTE);
        let r_ori = b.rep_quatf([1.0, 0.0, 0.0, 0.0]);
        let fs_ori = b.add_fieldset(&[("default", r_ori)]);
        b.add_spec(paths["/World/Link.xformOp:orient"], fs_ori, SPEC_ATTRIBUTE);
        let r_ord = b.rep_token_array(&["xformOp:translate", "xformOp:orient"]);
        let fs_ord = b.add_fieldset(&[("default", r_ord)]);
        b.add_spec(paths["/World/Link.xformOpOrder"], fs_ord, SPEC_ATTRIBUTE);
        let r_mass = b.rep_f32(4.25);
        let fs_mass = b.add_fieldset(&[("default", r_mass)]);
        b.add_spec(paths["/World/Link.physics:mass"], fs_mass, SPEC_ATTRIBUTE);
        let r_bind = b.rep_path_list_op(&[paths["/World/Mat"]]);
        let fs_bind = b.add_fieldset(&[("targetPaths", r_bind)]);
        b.add_spec(paths["/World/Link.material:binding"], fs_bind, SPEC_RELATIONSHIP);

        // /World/Link/Geom (Mesh tetrahedron with compressed int index array >= 16 entries using 6 quad/tri faces)
        let r_mesh = b.rep_token("Mesh");
        let r_col_api = b.rep_token_list_op(&["PhysicsCollisionAPI"]);
        let fs_geom = b.add_fieldset(&[("specifier", r_def), ("typeName", r_mesh), ("apiSchemas", r_col_api)]);
        b.add_spec(paths["/World/Link/Geom"], fs_geom, SPEC_PRIM);
        let cube_pts = [
            [-0.1, -0.1, -0.1],
            [0.1, -0.1, -0.1],
            [0.1, 0.1, -0.1],
            [-0.1, 0.1, -0.1],
            [-0.1, -0.1, 0.1],
            [0.1, -0.1, 0.1],
            [0.1, 0.1, 0.1],
            [-0.1, 0.1, 0.1],
        ];
        let r_pts = b.rep_vec3f_array(&cube_pts);
        let fs_pts = b.add_fieldset(&[("default", r_pts)]);
        b.add_spec(paths["/World/Link/Geom.points"], fs_pts, SPEC_ATTRIBUTE);
        let r_fvc = b.rep_i32_array(&[4, 4, 4, 4, 4, 4], false);
        let fs_fvc = b.add_fieldset(&[("default", r_fvc)]);
        b.add_spec(paths["/World/Link/Geom.faceVertexCounts"], fs_fvc, SPEC_ATTRIBUTE);
        let cube_idx = [0, 3, 2, 1, 4, 5, 6, 7, 0, 1, 5, 4, 2, 3, 7, 6, 0, 4, 7, 3, 1, 2, 6, 5];
        let r_fvi = b.rep_i32_array(&cube_idx, true); // 24 ints -> exercises integer compression!
        let fs_fvi = b.add_fieldset(&[("default", r_fvi)]);
        b.add_spec(paths["/World/Link/Geom.faceVertexIndices"], fs_fvi, SPEC_ATTRIBUTE);

        // /World/Hinge (PhysicsRevoluteJoint)
        let r_rev = b.rep_token("PhysicsRevoluteJoint");
        let fs_h = b.add_fieldset(&[("specifier", r_def), ("typeName", r_rev)]);
        b.add_spec(paths["/World/Hinge"], fs_h, SPEC_PRIM);
        let r_b1 = b.rep_path_list_op(&[paths["/World/Link"]]);
        let fs_b1 = b.add_fieldset(&[("targetPaths", r_b1)]);
        b.add_spec(paths["/World/Hinge.physics:body1"], fs_b1, SPEC_RELATIONSHIP);
        let r_ax = b.rep_token("Y");
        let fs_ax = b.add_fieldset(&[("default", r_ax)]);
        b.add_spec(paths["/World/Hinge.physics:axis"], fs_ax, SPEC_ATTRIBUTE);
        let r_lo = b.rep_f32(-45.0);
        let fs_lo = b.add_fieldset(&[("default", r_lo)]);
        b.add_spec(paths["/World/Hinge.physics:lowerLimit"], fs_lo, SPEC_ATTRIBUTE);
        let r_hi = b.rep_f32(90.0);
        let fs_hi = b.add_fieldset(&[("default", r_hi)]);
        b.add_spec(paths["/World/Hinge.physics:upperLimit"], fs_hi, SPEC_ATTRIBUTE);

        let bytes = b.finish();
        assert!(is_usdc_bytes(&bytes));

        let stage = parse_usdc(&bytes).expect("parse binary usdc");
        assert_eq!(stage.up_axis, "Z");
        assert_eq!(stage.default_prim.as_deref(), Some("World"));
        assert_eq!(stage.doc.as_deref(), Some("Binary Crate Test"));

        let proj = import_usd_physics_bytes(&bytes, None).expect("import usdc to Project");
        assert_eq!(proj.description, "Binary Crate Test");
        let link = proj.components.iter().find(|c| c.name == "Link").expect("Link body");
        assert_eq!(link.params.get("mass"), Some(&Value::Num(4.25)));
        assert_eq!(link.params.get("pos"), Some(&Value::Vec3([0.2, -0.3, 0.5])));
        assert!(link.material.is_some(), "expected UsdPreviewSurface material bound to Link");
        assert!(!proj.materials.is_empty(), "expected MaterialDef created from UsdPreviewSurface");
        let mat = &proj.materials[0];
        let app = mat.appearance.as_ref().expect("material appearance");
        assert!((app.metallic - 0.85).abs() < 1e-4);
        assert!((app.roughness - 0.25).abs() < 1e-4);

        // Verify real Mesh SurfaceImport geometry (6 quads -> 12 triangles)
        let aid = link.geom.as_ref().expect("Link geom").asset_id;
        let asset = proj.geometry(aid).expect("Link asset");
        let env = crate::geom::eval::case_env(&proj.cases, 0);
        let outcome = crate::geom::eval::eval_asset_cached(asset, &env, Some(&proj.geometries)).expect("eval mesh");
        assert_eq!(outcome.preview.tris.len(), 12, "6 quad faces should fan-triangulate to 12 tris");

        let hinge = proj.components.iter().find(|c| c.name == "Hinge").expect("Hinge joint");
        assert_eq!(hinge.kind, "revolute");
        assert_eq!(hinge.params.get("axis"), Some(&Value::Vec3([0.0, 1.0, 0.0])));
    }

    #[test]
    fn nested_dictionary_timesamples_listop_order_and_corrupt_counts_do_not_panic() {
        // 1. Nested VtDictionary (out-of-line entry rel_offset > 8 followed by inline entry rel_offset == 8)
        //    + SdfListOp with BOTH prepended (0x20) and deleted (0x08) items
        //    + TimeSamples with non-deduplicated inline times (times_rel >= 8)
        let mut b = CrateBuilder::new();
        let paths = b.set_paths(&["/", "/h1", "/h1.physics:mass"]);

        // Write an outer dictionary directly into the builder buffer using OpenUSD Crate's
        // recursive relative-offset layout:
        //   entry 0 ("cameraSettings"): nested VtDictionary with 1 inlined string entry
        //   entry 1 ("source"):         inlined string "unitree_h1"
        let k_cam = b.str_idx("cameraSettings");
        let k_mode = b.str_idx("mode");
        let v_persp = b.rep_string("Perspective");
        let k_src = b.str_idx("source");
        let v_h1 = b.rep_string("unitree_h1");

        // Build inner dict bytes at current buf offset
        let outer_dict_off = b.buf.len() as u64;
        b.buf.extend_from_slice(&2u64.to_le_bytes()); // 2 entries in outer dict
        // Entry 0: key = "cameraSettings", placeholder rel_offset
        b.buf.extend_from_slice(&k_cam.to_le_bytes());
        let rel0_pos = b.buf.len();
        b.buf.extend_from_slice(&0i64.to_le_bytes());
        // Out-of-line nested dictionary payload right after rel0_pos + 8
        let inner_dict_off = b.buf.len() as u64;
        b.buf.extend_from_slice(&1u64.to_le_bytes()); // 1 entry
        b.buf.extend_from_slice(&k_mode.to_le_bytes());
        b.buf.extend_from_slice(&8i64.to_le_bytes()); // inlined value
        b.buf.extend_from_slice(&v_persp.to_le_bytes());
        let inner_rep = ((TY_DICTIONARY as u64) << 48) | (inner_dict_off & REP_PAYLOAD_MASK);
        let rep0_pos = b.buf.len();
        b.buf.extend_from_slice(&inner_rep.to_le_bytes());
        let rel0 = (rep0_pos - rel0_pos) as i64;
        b.buf[rel0_pos..rel0_pos + 8].copy_from_slice(&rel0.to_le_bytes());
        // Entry 1: key = "source", inlined string (rel_offset = 8)
        b.buf.extend_from_slice(&k_src.to_le_bytes());
        b.buf.extend_from_slice(&8i64.to_le_bytes());
        b.buf.extend_from_slice(&v_h1.to_le_bytes());

        let r_custom_layer = ((TY_DICTIONARY as u64) << 48) | (outer_dict_off & REP_PAYLOAD_MASK);
        let r_up = b.rep_token("Z");
        let fs_root = b.add_fieldset(&[("upAxis", r_up), ("customLayerData", r_custom_layer)]);
        b.add_spec(paths["/"], fs_root, SPEC_PSEUDO_ROOT);

        // /h1 with apiSchemas ListOp having BOTH prepended (0x20) and deleted (0x08) items
        // OpenUSD order: prepended FIRST, then deleted.
        let t_rb = b.tok("PhysicsRigidBodyAPI");
        let t_old = b.tok("DeletedLegacyAPI");
        let mut lop = Vec::new();
        lop.push(0x20u8 | 0x08u8); // has_prepended | has_deleted
        lop.extend_from_slice(&1u64.to_le_bytes());
        lop.extend_from_slice(&t_rb.to_le_bytes());
        lop.extend_from_slice(&1u64.to_le_bytes());
        lop.extend_from_slice(&t_old.to_le_bytes());
        let r_apis = b.rep_out_of_line(TY_TOKEN_LIST_OP, false, false, &lop);
        let r_def = CrateBuilder::rep_inline(TY_SPECIFIER, 0);
        let r_xform = b.rep_token("Xform");
        let fs_h1 = b.add_fieldset(&[("specifier", r_def), ("typeName", r_xform), ("apiSchemas", r_apis)]);
        b.add_spec(paths["/h1"], fs_h1, SPEC_PRIM);

        // /h1.physics:mass as TimeSamples with inline non-deduplicated times array
        let ts_off = b.buf.len() as u64;
        let times_rel_pos = b.buf.len();
        b.buf.extend_from_slice(&0i64.to_le_bytes()); // placeholder times_rel
        let times_arr_off = b.buf.len() as u64;
        b.buf.extend_from_slice(&1u64.to_le_bytes()); // 1 time sample
        b.buf.extend_from_slice(&0.0f64.to_le_bytes());
        let times_rep = REP_IS_ARRAY | ((TY_DOUBLE as u64) << 48) | (times_arr_off & REP_PAYLOAD_MASK);
        let times_rep_pos = b.buf.len();
        b.buf.extend_from_slice(&times_rep.to_le_bytes());
        let times_rel = (times_rep_pos - times_rel_pos) as i64;
        b.buf[times_rel_pos..times_rel_pos + 8].copy_from_slice(&times_rel.to_le_bytes());
        // Now vals_rel pointing immediately to [n_vals=1, ValueRep(47.0f32)]
        b.buf.extend_from_slice(&8i64.to_le_bytes());
        b.buf.extend_from_slice(&1u64.to_le_bytes());
        let r_mass_val = b.rep_f32(47.0);
        b.buf.extend_from_slice(&r_mass_val.to_le_bytes());
        let r_ts = ((TY_TIME_SAMPLES as u64) << 48) | (ts_off & REP_PAYLOAD_MASK);
        let fs_mass = b.add_fieldset(&[("timeSamples", r_ts)]);
        b.add_spec(paths["/h1.physics:mass"], fs_mass, SPEC_ATTRIBUTE);

        let bytes = b.finish();
        let stage = parse_usdc(&bytes).expect("parse nested dict + listOp + timeSamples");
        let Some(UsdValue::Dict(cld)) = stage.metadata.get("customLayerData") else {
            panic!("expected customLayerData dict");
        };
        assert_eq!(cld.get("source").and_then(UsdValue::as_str), Some("unitree_h1"));
        let Some(UsdValue::Dict(cam)) = cld.get("cameraSettings") else {
            panic!("expected nested cameraSettings dict");
        };
        assert_eq!(cam.get("mode").and_then(UsdValue::as_str), Some("Perspective"));
        let h1 = stage.prims.iter().find(|p| p.name == "h1").expect("h1 prim");
        assert!(h1.has_api("PhysicsRigidBodyAPI"), "prepended API schema must be preserved");
        assert!(!h1.has_api("DeletedLegacyAPI"), "deleted API schema must not be active");
        assert_eq!(h1.attr_val("physics:mass").and_then(UsdValue::as_f64), Some(47.0));

        // 2. Malformed / hostile TOC section count must return Err instead of panicking with OOM.
        let mut bad = vec![0u8; 128];
        bad[..8].copy_from_slice(USDC_MAGIC);
        bad[8] = 0;
        bad[9] = 9;
        bad[16..24].copy_from_slice(&88u64.to_le_bytes());
        bad[88..96].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(parse_usdc(&bad).is_err());
    }
}
