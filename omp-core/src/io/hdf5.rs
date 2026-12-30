//! Pure-Rust, zero-C-dependency HDF5 (Superblock v0) & ParaView VTKHDF 2.1 reader and writer.
//!
//! # Architecture
//!
//! 1. **Spec-compliant HDF5 binary engine** ([`Hdf5Writer`], [`Hdf5Reader`]):
//!    * **Superblock Version 0** (`\x89HDF\r\n\x1a\n`, 8-byte offsets & lengths, `group_leaf_node_k = 4`,
//!      `group_internal_node_k = 16`, `base_addr = 0`), maximizing compatibility with ParaView, VTK,
//!      `h5py`, `libhdf5`, MATLAB, and Julia.
//!    * **Groups** via Symbol Table Entries (`0x0011`), Local Heaps (`HEAP`), Symbol Table Nodes (`SNOD`),
//!      and multi-level Version 1 Group B-trees (`TREE` node type 0) with sorted link names.
//!    * **Version 1 Object Headers** (`0x0001` Dataspace v1, `0x0003` Datatype v1 for `f64`/`f32`/
//!      `i64`/`i32`/`u8`/`u32`/`u64`/fixed-length ASCII or UTF-8 string, `0x0005` Fill Value v2,
//!      `0x0008` Data Layout v3 Contiguous & Chunked, `0x000B` Filter Pipeline v1, `0x000C` Attribute v1).
//!    * **Chunked Compression Pipeline** using `flate2` zlib Deflate (Filter ID `1`) preceded by
//!      HDF5 Byte Shuffle (Filter ID `2`, element byte width) on multi-byte numeric datasets, indexed
//!      by multi-level Raw Data Chunk B-trees (`TREE` node type 1, `(rank + 1)`-D element coordinates).
//!
//! 2. **ParaView-native VTKHDF 2.1 (`/VTKHDF`) + Lossless OMP Archive (`/omp`)**:
//!    * `/VTKHDF` (`Type = "UnstructuredGrid"`, `Version = [2i64, 1i64]`): stores the primary spatial
//!      field (FE, 3D/2D magnetics, CFD volume/slice, or WBM 3D harmonic field) with multi-frame
//!      `/VTKHDF/Steps` temporal offsets when multiple frames exist, plus `/VTKHDF/FieldData` time-series
//!      channels, metrics, curves, and spectra. Pure 0D/1D models write a valid 0-point/0-cell grid
//!      with populated `/VTKHDF/FieldData` so every `.ompr` and `.vtkhdf` opens cleanly in ParaView.
//!    * `/omp`: lossless archive for OpenMultiPhysics (`format_version`, `project_json`, per-case
//!      compressed `time`, `channels/*` `f64` arrays, `meta_json` without duplicated numeric arrays,
//!      and optional `opt_json` / `mc_json`).

use crate::export::{
    ExportFormat, ExportSummary, VtkDomainEntry, VtkExtendedOptions, VtkExtendedSource, VtkGrid, VtkOptions,
    build_vtk_grid_ext, build_vtk_grid_for_entry, collect_skipped_vtk_warnings, enumerate_vtk_domains,
    resolve_vtk_source_ext, sanitize_vtk_name, vtk_entry_has_deforming_points, vtk_frame_count_ext,
    vtk_source_has_deforming_points,
};
use crate::model::Project;
use crate::opt::schema::{MonteCarloResult, OptimizationResult};
use crate::run::{CaseResult, serialize_case_meta_json};
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
#[cfg(not(any(unix, windows)))]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

// ===========================================================================
// Constants & Primitive Types
// ===========================================================================

const HDF5_SIGNATURE: [u8; 8] = [0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a];
const UNDEF_ADDR: u64 = u64::MAX;
const SUPERBLOCK_V0_LEN: usize = 96;

const GROUP_LEAF_K: u16 = 4; // Max entries per SNOD = 2 * 4 = 8
const GROUP_INT_K: u16 = 16; // Max children per Group B-tree node = 2 * 16 = 32
const CHUNK_BTREE_K: usize = 32; // HDF5 Superblock v0 default chunk B-tree K => 2 * 32 = 64
const H5HL_FREE_NULL: u64 = 1; // Local heap "no free list" sentinel

const MSG_DATASPACE: u16 = 0x0001;
const MSG_DATATYPE: u16 = 0x0003;
const MSG_FILL_VALUE: u16 = 0x0005;
const MSG_DATA_LAYOUT: u16 = 0x0008;
const MSG_FILTER_PIPELINE: u16 = 0x000B;
const MSG_ATTRIBUTE: u16 = 0x000C;
const MSG_CONTINUE: u16 = 0x0010;
const MSG_SYMBOL_TABLE: u16 = 0x0011;

const FILTER_DEFLATE: u16 = 1;
const FILTER_SHUFFLE: u16 = 2;

const DEFAULT_DEFLATE_LEVEL: u32 = 6;
const CHUNK_TARGET_BYTES: usize = 512 * 1024;
const CONTIGUOUS_SMALL_THRESHOLD: usize = 512;
const OMPR_HDF5_FORMAT_VERSION: u32 = 1;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Returns true if `bytes` begins with the 8-byte HDF5 file signature.
pub fn is_hdf5_bytes(bytes: &[u8]) -> bool {
    bytes.starts_with(&HDF5_SIGNATURE)
}

/// Peeks the first 8 bytes of `path` to check for an HDF5 signature without reading the whole file.
pub fn is_hdf5_file(path: &Path) -> Result<bool, String> {
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    let mut sig = [0u8; 8];
    let mut n = 0usize;
    while n < sig.len() {
        let got = f.read(&mut sig[n..]).map_err(|e| e.to_string())?;
        if got == 0 {
            break;
        }
        n += got;
    }
    Ok(n == sig.len() && sig == HDF5_SIGNATURE)
}

#[inline]
fn round_up_8(n: usize) -> usize {
    (n + 7) & !7
}

#[inline]
fn pad_zeros(buf: &mut Vec<u8>, target_align: usize) {
    let rem = buf.len() % target_align;
    if rem != 0 {
        buf.resize(buf.len() + (target_align - rem), 0);
    }
}

/// Supported HDF5 element datatypes (little-endian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F64,
    F32,
    I64,
    I32,
    U8,
    U32,
    U64,
    FixedStr { len: usize, utf8: bool },
}

impl DType {
    pub fn byte_size(self) -> usize {
        match self {
            DType::F64 | DType::I64 | DType::U64 => 8,
            DType::F32 | DType::I32 | DType::U32 => 4,
            DType::U8 => 1,
            DType::FixedStr { len, .. } => len.max(1),
        }
    }

    fn is_numeric(self) -> bool {
        !matches!(self, DType::FixedStr { .. })
    }

    fn encode(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(20);
        match self {
            DType::F64 => {
                out.extend_from_slice(&[0x11, 0x20, 63, 0]);
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes()); // bit offset
                out.extend_from_slice(&64u16.to_le_bytes()); // bit precision
                out.push(52); // exponent location
                out.push(11); // exponent size
                out.push(0); // mantissa location
                out.push(52); // mantissa size
                out.extend_from_slice(&1023u32.to_le_bytes()); // exponent bias
            }
            DType::F32 => {
                out.extend_from_slice(&[0x11, 0x20, 31, 0]);
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&32u16.to_le_bytes());
                out.push(23);
                out.push(8);
                out.push(0);
                out.push(23);
                out.extend_from_slice(&127u32.to_le_bytes());
            }
            DType::I64 | DType::I32 | DType::U8 | DType::U32 | DType::U64 => {
                let signed = matches!(self, DType::I64 | DType::I32);
                let sz = self.byte_size() as u32;
                out.extend_from_slice(&[0x10, if signed { 0x08 } else { 0x00 }, 0, 0]);
                out.extend_from_slice(&sz.to_le_bytes());
                out.extend_from_slice(&0u16.to_le_bytes());
                out.extend_from_slice(&((sz * 8) as u16).to_le_bytes());
            }
            DType::FixedStr { len, utf8 } => {
                // Class 3 (String), version 1, padding 0 (NULLTERM), cset 0=ASCII or 1=UTF-8.
                let bf0 = if utf8 { 0x10 } else { 0x00 };
                out.extend_from_slice(&[0x13, bf0, 0, 0]);
                out.extend_from_slice(&(len.max(1) as u32).to_le_bytes());
            }
        }
        out
    }

    fn decode(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < 8 {
            return Err("truncated HDF5 datatype message".into());
        }
        let class = raw[0] & 0x0F;
        let bf0 = raw[1];
        let size = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
        match class {
            0 => {
                if (bf0 & 0x01) != 0 {
                    return Err("big-endian HDF5 integer datatype is unsupported".into());
                }
                let signed = (bf0 & 0x08) != 0;
                match (signed, size) {
                    (true, 4) => Ok(DType::I32),
                    (true, 8) => Ok(DType::I64),
                    (false, 1) => Ok(DType::U8),
                    (false, 4) => Ok(DType::U32),
                    (false, 8) => Ok(DType::U64),
                    _ => Err(format!("unsupported HDF5 integer datatype (signed={signed}, size={size})")),
                }
            }
            1 => {
                if (bf0 & 0x41) != 0 {
                    return Err("non-IEEE little-endian HDF5 float datatype is unsupported".into());
                }
                match size {
                    4 => Ok(DType::F32),
                    8 => Ok(DType::F64),
                    _ => Err(format!("unsupported HDF5 float size {size}")),
                }
            }
            3 => {
                let utf8 = (bf0 >> 4) == 1;
                Ok(DType::FixedStr { len: size.max(1), utf8 })
            }
            other => Err(format!("unsupported HDF5 datatype class {other}")),
        }
    }
}

/// Attribute value supported by [`Hdf5Writer`] and [`Hdf5Reader`].
#[derive(Clone, Debug, PartialEq)]
pub enum AttrValue {
    Str(String),
    I64(i64),
    I64Array(Vec<i64>),
    U64(u64),
    U32(u32),
    F64(f64),
}

impl AttrValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            AttrValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            AttrValue::I64(v) => Some(*v),
            AttrValue::U64(v) => i64::try_from(*v).ok(),
            AttrValue::U32(v) => Some(*v as i64),
            AttrValue::I64Array(v) if v.len() == 1 => Some(v[0]),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            AttrValue::U64(v) => Some(*v),
            AttrValue::U32(v) => Some(*v as u64),
            AttrValue::I64(v) if *v >= 0 => Some(*v as u64),
            AttrValue::I64Array(v) if v.len() == 1 && v[0] >= 0 => Some(v[0] as u64),
            _ => None,
        }
    }

    pub fn as_i64_slice(&self) -> Option<&[i64]> {
        match self {
            AttrValue::I64Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

// ===========================================================================
// Low-level Encoding Helpers & Compression Filters
// ===========================================================================

fn encode_dataspace_v1(dims: &[u64]) -> Vec<u8> {
    let rank = dims.len() as u8;
    let mut out = Vec::with_capacity(8 + dims.len() * 8);
    out.push(1); // version 1
    out.push(rank);
    out.push(0); // flags: no max_dims, no permutation
    out.push(0);
    out.extend_from_slice(&[0u8; 4]);
    for &d in dims {
        out.extend_from_slice(&d.to_le_bytes());
    }
    out
}

fn encode_fill_value_v2(chunked: bool) -> Vec<u8> {
    // Version 2, space alloc (3=incremental for chunked, 2=late for contiguous), write time 2 (if set), undefined (0).
    vec![2, if chunked { 3 } else { 2 }, 2, 0]
}

fn encode_layout_contiguous_v3(addr: u64, byte_size: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(18);
    out.push(3); // version 3
    out.push(1); // class 1 = contiguous
    out.extend_from_slice(&addr.to_le_bytes());
    out.extend_from_slice(&byte_size.to_le_bytes());
    out
}

fn encode_layout_chunked_v3(btree_addr: u64, chunk_dims: &[u64], elem_size: usize) -> Vec<u8> {
    let ndims = (chunk_dims.len() + 1) as u8;
    let mut out = Vec::with_capacity(11 + ndims as usize * 4);
    out.push(3); // version 3
    out.push(2); // class 2 = chunked
    out.push(ndims);
    out.extend_from_slice(&btree_addr.to_le_bytes());
    for &d in chunk_dims {
        out.extend_from_slice(&(d as u32).to_le_bytes());
    }
    out.extend_from_slice(&(elem_size as u32).to_le_bytes());
    out
}

fn encode_filter_pipeline_v1(shuffle_elem_bytes: Option<usize>, deflate_level: Option<u32>) -> Vec<u8> {
    let mut filters: Vec<(u16, &[u8; 8], u32)> = Vec::with_capacity(2);
    if let Some(esz) = shuffle_elem_bytes {
        filters.push((FILTER_SHUFFLE, b"shuffle\0", esz as u32));
    }
    if let Some(lvl) = deflate_level {
        filters.push((FILTER_DEFLATE, b"deflate\0", lvl));
    }
    let mut out = Vec::with_capacity(8 + filters.len() * 24);
    out.push(1); // version 1
    out.push(filters.len() as u8);
    out.extend_from_slice(&[0u8; 6]);
    for (id, name, param) in filters {
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes()); // name len including NUL
        out.extend_from_slice(&0x0001u16.to_le_bytes()); // flags: optional
        out.extend_from_slice(&1u16.to_le_bytes()); // cd_nelmts = 1
        out.extend_from_slice(name);
        out.extend_from_slice(&param.to_le_bytes());
        out.extend_from_slice(&[0u8; 4]); // v1 8-byte pad because cd_nelmts (1) is odd
    }
    out
}

fn encode_attribute_v1(name: &str, val: &AttrValue) -> Result<Vec<u8>, String> {
    let (dtype, dims, data): (DType, Vec<u64>, Vec<u8>) = match val {
        AttrValue::Str(s) => {
            let mut b = Vec::with_capacity(s.len() + 1);
            b.extend_from_slice(s.as_bytes());
            b.push(0);
            let dt = DType::FixedStr { len: b.len(), utf8: !s.is_ascii() };
            (dt, vec![], b)
        }
        AttrValue::I64(v) => (DType::I64, vec![], v.to_le_bytes().to_vec()),
        AttrValue::I64Array(vs) => {
            let mut b = Vec::with_capacity(vs.len() * 8);
            for v in vs {
                b.extend_from_slice(&v.to_le_bytes());
            }
            (DType::I64, vec![vs.len() as u64], b)
        }
        AttrValue::U64(v) => (DType::U64, vec![], v.to_le_bytes().to_vec()),
        AttrValue::U32(v) => (DType::U32, vec![], v.to_le_bytes().to_vec()),
        AttrValue::F64(v) => (DType::F64, vec![], v.to_le_bytes().to_vec()),
    };

    let name_len = name.len() + 1;
    let dtype_bytes = dtype.encode();
    let dspace_bytes = encode_dataspace_v1(&dims);
    if name_len > u16::MAX as usize || dtype_bytes.len() > u16::MAX as usize || dspace_bytes.len() > u16::MAX as usize {
        return Err(format!("HDF5 attribute '{name}' metadata exceeds u16 limit"));
    }
    let total = 8 + round_up_8(name_len) + round_up_8(dtype_bytes.len()) + round_up_8(dspace_bytes.len()) + data.len();
    if total > u16::MAX as usize {
        return Err(format!("HDF5 attribute '{name}' size ({total} B) exceeds v1 message limit"));
    }

    let mut out = Vec::with_capacity(total);
    out.push(1); // version 1
    out.push(0); // reserved
    out.extend_from_slice(&(name_len as u16).to_le_bytes());
    out.extend_from_slice(&(dtype_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(&(dspace_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    pad_zeros(&mut out, 8);
    out.extend_from_slice(&dtype_bytes);
    pad_zeros(&mut out, 8);
    out.extend_from_slice(&dspace_bytes);
    pad_zeros(&mut out, 8);
    out.extend_from_slice(&data);
    Ok(out)
}

fn encode_symbol_table_msg(btree_addr: u64, heap_addr: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(&btree_addr.to_le_bytes());
    out.extend_from_slice(&heap_addr.to_le_bytes());
    out
}

fn encode_object_header_v1(messages: &[(u16, u8, Vec<u8>)]) -> Result<Vec<u8>, String> {
    if messages.len() > u16::MAX as usize {
        return Err("too many object header messages".into());
    }
    let mut body = Vec::new();
    for (msg_type, flags, payload) in messages {
        // HDF5 Object Header v1 requires message sizes and payloads aligned to 8-byte boundaries.
        let aligned_len = round_up_8(payload.len());
        if aligned_len > u16::MAX as usize {
            return Err(format!("HDF5 header message 0x{msg_type:04x} exceeds u16 limit"));
        }
        body.extend_from_slice(&msg_type.to_le_bytes());
        body.extend_from_slice(&(aligned_len as u16).to_le_bytes());
        body.push(*flags);
        body.extend_from_slice(&[0u8; 3]);
        body.extend_from_slice(payload);
        pad_zeros(&mut body, 8);
    }
    let mut out = Vec::with_capacity(16 + body.len());
    out.push(1); // version 1
    out.push(0); // reserved
    out.extend_from_slice(&(messages.len() as u16).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // ref count = 1
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 4]); // v1 alignment padding before messages
    out.extend_from_slice(&body);
    Ok(out)
}

fn shuffle_bytes(src: &[u8], elem_size: usize) -> Vec<u8> {
    if elem_size <= 1 || src.is_empty() {
        return src.to_vec();
    }
    let n = src.len() / elem_size;
    let mut dst = vec![0u8; src.len()];
    for j in 0..elem_size {
        let row = j * n;
        for i in 0..n {
            dst[row + i] = src[i * elem_size + j];
        }
    }
    dst
}

fn unshuffle_bytes(src: &[u8], elem_size: usize) -> Vec<u8> {
    if elem_size <= 1 || src.is_empty() {
        return src.to_vec();
    }
    let n = src.len() / elem_size;
    let mut dst = vec![0u8; src.len()];
    for j in 0..elem_size {
        let row = j * n;
        for i in 0..n {
            dst[i * elem_size + j] = src[row + i];
        }
    }
    dst
}

fn compress_chunk(
    chunk_buf: &[u8],
    shuffle_elem_size: Option<usize>,
    deflate_level: u32,
) -> Result<(Vec<u8>, u32), String> {
    let shuffled;
    let stage = if let Some(esz) = shuffle_elem_size.filter(|&s| s > 1) {
        shuffled = shuffle_bytes(chunk_buf, esz);
        shuffled.as_slice()
    } else {
        chunk_buf
    };
    let mut enc = ZlibEncoder::new(Vec::with_capacity(stage.len() / 2 + 64), Compression::new(deflate_level));
    enc.write_all(stage).map_err(|e| format!("zlib encode failed: {e}"))?;
    let compressed = enc.finish().map_err(|e| format!("zlib finish failed: {e}"))?;
    if compressed.len() < chunk_buf.len() {
        Ok((compressed, 0))
    } else {
        // Incompressible chunk: skip all configured filters via filter_mask and store raw chunk.
        let n_filters = usize::from(shuffle_elem_size.is_some_and(|s| s > 1)) + 1;
        let mask = (1u32 << n_filters) - 1;
        Ok((chunk_buf.to_vec(), mask))
    }
}

// ===========================================================================
// Streaming Pure-Rust HDF5 Writer
// ===========================================================================

struct BinSink<W: Write + Seek> {
    inner: W,
    pos: u64,
}

impl<W: Write + Seek> BinSink<W> {
    fn new(inner: W) -> Self {
        Self { inner, pos: 0 }
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let start = self.pos;
        self.inner.write_all(bytes).map_err(|e| format!("HDF5 write error: {e}"))?;
        self.pos += bytes.len() as u64;
        Ok(start)
    }

    fn align8(&mut self) -> Result<u64, String> {
        let rem = (self.pos % 8) as usize;
        if rem != 0 {
            let pad = [0u8; 8];
            self.write_all(&pad[..8 - rem])?;
        }
        Ok(self.pos)
    }
}

#[derive(Default)]
struct GroupBuilder {
    #[allow(dead_code)]
    name: String,
    attrs: Vec<(String, AttrValue)>,
    subgroups: Vec<(String, usize)>,
    datasets: Vec<(String, u64)>,
}

#[derive(Clone)]
struct ChunkKey {
    nbytes: u32,
    filter_mask: u32,
    coords: Vec<u64>, // length = rank + 1 (last coordinate = 0)
}

impl ChunkKey {
    fn encode(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.nbytes.to_le_bytes());
        buf.extend_from_slice(&self.filter_mask.to_le_bytes());
        for &c in &self.coords {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }

    fn zero_copy_without_size(&self) -> Self {
        Self { nbytes: 0, filter_mask: 0, coords: self.coords.clone() }
    }
}

struct ChunkLeaf {
    key: ChunkKey,
    addr: u64,
}

/// Pure-Rust HDF5 Superblock v0 streaming writer.
pub struct Hdf5Writer<W: Write + Seek> {
    sink: BinSink<W>,
    groups: Vec<GroupBuilder>,
    last_dataset_addr: Option<u64>,
    ref_counts: HashMap<u64, u32>,
}

impl Hdf5Writer<Cursor<Vec<u8>>> {
    /// Creates an in-memory HDF5 writer.
    pub fn new_in_memory() -> Result<Self, String> {
        Self::new(Cursor::new(Vec::new()))
    }

    /// Finalizes the HDF5 stream and returns the raw file bytes.
    pub fn finish_bytes(self) -> Result<Vec<u8>, String> {
        let cursor = self.finish()?;
        Ok(cursor.into_inner())
    }
}

impl<W: Write + Seek> Hdf5Writer<W> {
    /// Creates a new HDF5 Superblock v0 writer over any `Write + Seek` sink.
    pub fn new(inner: W) -> Result<Self, String> {
        let mut sink = BinSink::new(inner);
        sink.write_all(&[0u8; SUPERBLOCK_V0_LEN])?;
        Ok(Self {
            sink,
            groups: vec![GroupBuilder { name: String::new(), ..Default::default() }],
            last_dataset_addr: None,
            ref_counts: HashMap::new(),
        })
    }

    fn split_path(path: &str) -> Result<Vec<&str>, String> {
        let trimmed = path.trim_matches('/');
        if trimmed.is_empty() {
            return Ok(vec![]);
        }
        let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
        Ok(parts)
    }

    /// Ensures a group at `path` exists (creating intermediate groups as needed) and returns its id.
    pub fn ensure_group(&mut self, path: &str) -> Result<usize, String> {
        let parts = Self::split_path(path)?;
        let mut cur = 0usize;
        for part in parts {
            if let Some(&(_, child_gid)) = self.groups[cur].subgroups.iter().find(|(n, _)| n == part) {
                cur = child_gid;
            } else {
                let new_gid = self.groups.len();
                self.groups.push(GroupBuilder { name: part.to_string(), ..Default::default() });
                self.groups[cur].subgroups.push((part.to_string(), new_gid));
                cur = new_gid;
            }
        }
        Ok(cur)
    }

    /// Attaches an attribute to group `path` (creating the group if needed).
    pub fn set_group_attr(&mut self, path: &str, name: &str, val: AttrValue) -> Result<(), String> {
        let gid = self.ensure_group(path)?;
        if let Some(existing) = self.groups[gid].attrs.iter_mut().find(|(n, _)| n == name) {
            existing.1 = val;
        } else {
            self.groups[gid].attrs.push((name.to_string(), val));
        }
        Ok(())
    }

    fn attach_dataset(&mut self, parent_path: &str, ds_name: &str, obj_hdr_addr: u64) -> Result<(), String> {
        let gid = self.ensure_group(parent_path)?;
        if self.groups[gid].datasets.iter().any(|(n, _)| n == ds_name)
            || self.groups[gid].subgroups.iter().any(|(n, _)| n == ds_name)
        {
            return Err(format!("duplicate HDF5 link '{ds_name}' in group '{parent_path}'"));
        }
        self.groups[gid].datasets.push((ds_name.to_string(), obj_hdr_addr));
        self.last_dataset_addr = Some(obj_hdr_addr);
        Ok(())
    }

    /// Returns the HDF5 object header address of the most recently written or linked dataset.
    pub fn last_dataset_addr(&self) -> Option<u64> {
        self.last_dataset_addr
    }

    /// Creates a standard HDF5 hard link at `path` pointing to an existing dataset object header `obj_hdr_addr`.
    pub fn link_dataset(&mut self, path: &str, obj_hdr_addr: u64) -> Result<(), String> {
        let (parent, name) = Self::split_parent_leaf(path)?;
        self.attach_dataset(&parent, &name, obj_hdr_addr)?;
        *self.ref_counts.entry(obj_hdr_addr).or_insert(1) += 1;
        Ok(())
    }

    fn split_parent_leaf(path: &str) -> Result<(String, String), String> {
        let parts = Self::split_path(path)?;
        let Some((&leaf, parents)) = parts.split_last() else {
            return Err("dataset path must not be root '/'".into());
        };
        let parent = if parents.is_empty() { "/".to_string() } else { format!("/{}", parents.join("/")) };
        Ok((parent, leaf.to_string()))
    }

    /// Writes a dataset choosing Contiguous for scalars/empty/tiny arrays and Chunked + (Shuffle +) Deflate otherwise.
    pub fn write_dataset_auto(
        &mut self,
        path: &str,
        dtype: DType,
        dims: &[u64],
        raw_bytes: &[u8],
        attrs: &[(&str, AttrValue)],
    ) -> Result<(), String> {
        let n_elems: usize = dims.iter().map(|&d| d as usize).product();
        let expected = n_elems.saturating_mul(dtype.byte_size());
        if raw_bytes.len() != expected {
            return Err(format!(
                "dataset '{path}': byte length {} does not match shape {:?} * {} B ({expected} B)",
                raw_bytes.len(),
                dims,
                dtype.byte_size()
            ));
        }
        if dims.is_empty() || n_elems == 0 || raw_bytes.len() <= CONTIGUOUS_SMALL_THRESHOLD {
            self.write_dataset_contiguous(path, dtype, dims, raw_bytes, attrs)
        } else {
            let chunk_dims = default_chunk_dims(dims, dtype.byte_size());
            let shuffle = dtype.is_numeric() && dtype.byte_size() > 1;
            self.write_dataset_chunked(path, dtype, dims, &chunk_dims, raw_bytes, shuffle, DEFAULT_DEFLATE_LEVEL, attrs)
        }
    }

    /// Writes a contiguous (uncompressed) HDF5 dataset.
    pub fn write_dataset_contiguous(
        &mut self,
        path: &str,
        dtype: DType,
        dims: &[u64],
        raw_bytes: &[u8],
        attrs: &[(&str, AttrValue)],
    ) -> Result<(), String> {
        let (parent, name) = Self::split_parent_leaf(path)?;
        let data_addr = if raw_bytes.is_empty() { UNDEF_ADDR } else { self.sink.write_all(raw_bytes)? };
        let mut msgs = vec![
            (MSG_DATASPACE, 0x01, encode_dataspace_v1(dims)),
            (MSG_DATATYPE, 0x01, dtype.encode()),
            (MSG_FILL_VALUE, 0x01, encode_fill_value_v2(false)),
            (MSG_DATA_LAYOUT, 0x00, encode_layout_contiguous_v3(data_addr, raw_bytes.len() as u64)),
        ];
        for (aname, aval) in attrs {
            msgs.push((MSG_ATTRIBUTE, 0x00, encode_attribute_v1(aname, aval)?));
        }
        let hdr_bytes = encode_object_header_v1(&msgs)?;
        let obj_addr = self.sink.align8()?;
        self.sink.write_all(&hdr_bytes)?;
        self.attach_dataset(&parent, &name, obj_addr)
    }

    /// Writes a chunked HDF5 dataset with optional Byte Shuffle + Zlib Deflate.
    pub fn write_dataset_chunked(
        &mut self,
        path: &str,
        dtype: DType,
        dims: &[u64],
        chunk_dims: &[u64],
        raw_bytes: &[u8],
        shuffle: bool,
        deflate_level: u32,
        attrs: &[(&str, AttrValue)],
    ) -> Result<(), String> {
        if dims.is_empty() || dims.len() != chunk_dims.len() || chunk_dims.contains(&0) {
            return Err(format!(
                "invalid chunked dataset dimensions for '{path}': dims={dims:?}, chunk={chunk_dims:?}"
            ));
        }
        let n_elems: usize = dims.iter().map(|&d| d as usize).product();
        let esz = dtype.byte_size();
        if n_elems == 0 {
            return self.write_dataset_contiguous(path, dtype, dims, raw_bytes, attrs);
        }
        if raw_bytes.len() != n_elems * esz {
            return Err(format!("dataset '{path}': raw byte size mismatch"));
        }

        let (parent, name) = Self::split_parent_leaf(path)?;
        let rank = dims.len();
        let n_chunks_per_axis: Vec<u64> = dims.iter().zip(chunk_dims).map(|(&d, &c)| d.div_ceil(c)).collect();
        let chunk_elems: usize = chunk_dims.iter().map(|&c| c as usize).product();
        let chunk_nbytes = chunk_elems * esz;
        let shuffle_opt = (shuffle && esz > 1).then_some(esz);

        let mut chunk_leaves = Vec::new();
        let mut c_idx = vec![0u64; rank];
        let mut chunk_buf = vec![0u8; chunk_nbytes];
        let total_chunks: usize = n_chunks_per_axis.iter().map(|&x| x as usize).product();
        chunk_leaves.reserve(total_chunks);

        for _ in 0..total_chunks {
            chunk_buf.fill(0);
            extract_chunk_bytes(raw_bytes, dims, chunk_dims, &c_idx, esz, &mut chunk_buf);
            let (payload, filter_mask) = compress_chunk(&chunk_buf, shuffle_opt, deflate_level)?;
            let chunk_addr = self.sink.write_all(&payload)?;
            let mut coords = Vec::with_capacity(rank + 1);
            for d in 0..rank {
                coords.push(c_idx[d] * chunk_dims[d]);
            }
            coords.push(0);
            chunk_leaves.push(ChunkLeaf {
                key: ChunkKey { nbytes: payload.len() as u32, filter_mask, coords },
                addr: chunk_addr,
            });
            // Increment lexicographical chunk counter (last axis fastest).
            for d in (0..rank).rev() {
                c_idx[d] += 1;
                if c_idx[d] < n_chunks_per_axis[d] {
                    break;
                }
                c_idx[d] = 0;
            }
        }

        self.finalize_chunked_dataset(
            &parent,
            &name,
            dtype,
            dims,
            chunk_dims,
            chunk_leaves,
            shuffle_opt,
            deflate_level,
            attrs,
        )
    }

    fn finalize_chunked_dataset(
        &mut self,
        parent: &str,
        name: &str,
        dtype: DType,
        dims: &[u64],
        chunk_dims: &[u64],
        leaves: Vec<ChunkLeaf>,
        shuffle_opt: Option<usize>,
        deflate_level: u32,
        attrs: &[(&str, AttrValue)],
    ) -> Result<(), String> {
        let esz = dtype.byte_size();
        let btree_addr = self.write_chunk_btree(dims.len(), chunk_dims, leaves)?;
        let mut msgs = vec![
            (MSG_DATASPACE, 0x01, encode_dataspace_v1(dims)),
            (MSG_DATATYPE, 0x01, dtype.encode()),
            (MSG_FILL_VALUE, 0x01, encode_fill_value_v2(true)),
            (MSG_DATA_LAYOUT, 0x00, encode_layout_chunked_v3(btree_addr, chunk_dims, esz)),
            (MSG_FILTER_PIPELINE, 0x01, encode_filter_pipeline_v1(shuffle_opt, Some(deflate_level))),
        ];
        for (aname, aval) in attrs {
            msgs.push((MSG_ATTRIBUTE, 0x00, encode_attribute_v1(aname, aval)?));
        }
        let hdr_bytes = encode_object_header_v1(&msgs)?;
        let obj_addr = self.sink.align8()?;
        self.sink.write_all(&hdr_bytes)?;
        self.attach_dataset(parent, name, obj_addr)
    }

    fn write_chunk_btree(&mut self, rank: usize, chunk_dims: &[u64], leaves: Vec<ChunkLeaf>) -> Result<u64, String> {
        let two_k = 2 * CHUNK_BTREE_K;
        let rkey_size = 8 + 8 * (rank + 1);
        let node_size = 24 + two_k * (rkey_size + 8) + rkey_size;
        debug_assert_eq!(node_size % 8, 0);

        if leaves.is_empty() {
            let addr = self.sink.align8()?;
            let mut buf = vec![0u8; node_size];
            buf[0..4].copy_from_slice(b"TREE");
            buf[4] = 1; // chunk B-tree
            buf[5] = 0; // level 0
            buf[6..8].copy_from_slice(&0u16.to_le_bytes());
            buf[8..16].copy_from_slice(&UNDEF_ADDR.to_le_bytes());
            buf[16..24].copy_from_slice(&UNDEF_ADDR.to_le_bytes());
            self.sink.write_all(&buf)?;
            return Ok(addr);
        }

        struct NodeMeta {
            addr: u64,
            lt_key: ChunkKey,
            rt_key: ChunkKey,
        }

        let last_leaf = leaves.last().unwrap();
        let mut final_sentinel_coords = Vec::with_capacity(rank + 1);
        for d in 0..rank {
            final_sentinel_coords.push(last_leaf.key.coords[d] + chunk_dims[d]);
        }
        final_sentinel_coords.push(0);
        let final_sentinel = ChunkKey { nbytes: 0, filter_mask: 0, coords: final_sentinel_coords };

        // Level 0 nodes (leaves point directly to raw chunks).
        let mut cur_level: Vec<NodeMeta> = Vec::new();
        let n_l0 = leaves.len().div_ceil(two_k);
        let mut prev_addr = UNDEF_ADDR;
        let mut l0_addrs = Vec::with_capacity(n_l0);
        for b in 0..n_l0 {
            let start = b * two_k;
            let end = ((b + 1) * two_k).min(leaves.len());
            let batch = &leaves[start..end];
            let rt_key =
                if end < leaves.len() { leaves[end].key.zero_copy_without_size() } else { final_sentinel.clone() };
            let addr = self.sink.align8()?;
            let left = prev_addr;
            let right = if b + 1 < n_l0 { addr + node_size as u64 } else { UNDEF_ADDR };

            let mut buf = Vec::with_capacity(node_size);
            buf.extend_from_slice(b"TREE");
            buf.push(1);
            buf.push(0);
            buf.extend_from_slice(&(batch.len() as u16).to_le_bytes());
            buf.extend_from_slice(&left.to_le_bytes());
            buf.extend_from_slice(&right.to_le_bytes());
            for item in batch {
                item.key.encode(&mut buf);
                buf.extend_from_slice(&item.addr.to_le_bytes());
            }
            rt_key.encode(&mut buf);
            buf.resize(node_size, 0);
            debug_assert_eq!(buf.len(), node_size);
            self.sink.write_all(&buf)?;
            l0_addrs.push(addr);
            prev_addr = addr;
            cur_level.push(NodeMeta { addr, lt_key: batch[0].key.zero_copy_without_size(), rt_key });
        }

        // Upper internal B-tree levels if needed (> 64 chunks).
        let mut level_idx: u8 = 1;
        while cur_level.len() > 1 {
            let n_nodes = cur_level.len().div_ceil(two_k);
            let mut next_level = Vec::with_capacity(n_nodes);
            let mut p_addr = UNDEF_ADDR;
            for b in 0..n_nodes {
                let start = b * two_k;
                let end = ((b + 1) * two_k).min(cur_level.len());
                let batch = &cur_level[start..end];
                let addr = self.sink.align8()?;
                let left = p_addr;
                let right = if b + 1 < n_nodes { addr + node_size as u64 } else { UNDEF_ADDR };

                let mut buf = Vec::with_capacity(node_size);
                buf.extend_from_slice(b"TREE");
                buf.push(1);
                buf.push(level_idx);
                buf.extend_from_slice(&(batch.len() as u16).to_le_bytes());
                buf.extend_from_slice(&left.to_le_bytes());
                buf.extend_from_slice(&right.to_le_bytes());
                for ch in batch {
                    ch.lt_key.encode(&mut buf);
                    buf.extend_from_slice(&ch.addr.to_le_bytes());
                }
                batch.last().unwrap().rt_key.encode(&mut buf);
                buf.resize(node_size, 0);
                self.sink.write_all(&buf)?;
                p_addr = addr;
                next_level.push(NodeMeta {
                    addr,
                    lt_key: batch[0].lt_key.clone(),
                    rt_key: batch.last().unwrap().rt_key.clone(),
                });
            }
            cur_level = next_level;
            level_idx = level_idx.saturating_add(1);
        }

        Ok(cur_level[0].addr)
    }

    fn finalize_group(&mut self, gid: usize) -> Result<(u64, u64, u64), String> {
        // 1. Finalize child subgroups first (post-order).
        let sub_list = self.groups[gid].subgroups.clone();
        struct ChildLink {
            name: String,
            obj_hdr_addr: u64,
            cache_group: Option<(u64, u64)>,
        }
        let mut children: Vec<ChildLink> = Vec::with_capacity(sub_list.len() + self.groups[gid].datasets.len());
        for (name, child_gid) in sub_list {
            let (obj_hdr_addr, btree_addr, heap_addr) = self.finalize_group(child_gid)?;
            children.push(ChildLink { name, obj_hdr_addr, cache_group: Some((btree_addr, heap_addr)) });
        }
        for (name, obj_hdr_addr) in &self.groups[gid].datasets {
            children.push(ChildLink { name: name.clone(), obj_hdr_addr: *obj_hdr_addr, cache_group: None });
        }
        children.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));

        // 2. Build & write Local Heap (HEAP). Offset 0 holds "" for root / sentinel key.
        let mut heap_buf = vec![0u8; 8];
        let mut name_offsets = Vec::with_capacity(children.len());
        for ch in &children {
            let off = heap_buf.len() as u64;
            name_offsets.push(off);
            heap_buf.extend_from_slice(ch.name.as_bytes());
            heap_buf.push(0);
            pad_zeros(&mut heap_buf, 8);
        }
        let heap_addr = self.sink.align8()?;
        let data_seg_addr = heap_addr + 32;
        let mut heap_hdr = Vec::with_capacity(32);
        heap_hdr.extend_from_slice(b"HEAP");
        heap_hdr.push(0); // version 0
        heap_hdr.extend_from_slice(&[0u8; 3]);
        heap_hdr.extend_from_slice(&(heap_buf.len() as u64).to_le_bytes());
        heap_hdr.extend_from_slice(&H5HL_FREE_NULL.to_le_bytes());
        heap_hdr.extend_from_slice(&data_seg_addr.to_le_bytes());
        self.sink.write_all(&heap_hdr)?;
        self.sink.write_all(&heap_buf)?;

        // 3. Build & write SNODs (up to 2 * GROUP_LEAF_K = 8 symbols per SNOD).
        let snod_cap = (2 * GROUP_LEAF_K) as usize;
        let snod_bytes_len = 8 + snod_cap * 40;
        struct SnodMeta {
            addr: u64,
            max_heap_off: u64,
        }
        let mut snods = Vec::new();
        for start in (0..children.len()).step_by(snod_cap) {
            let end = (start + snod_cap).min(children.len());
            let mut snod = Vec::with_capacity(snod_bytes_len);
            snod.extend_from_slice(b"SNOD");
            snod.push(1); // version 1
            snod.push(0); // reserved
            snod.extend_from_slice(&((end - start) as u16).to_le_bytes());
            for idx in start..end {
                let ch = &children[idx];
                snod.extend_from_slice(&name_offsets[idx].to_le_bytes());
                snod.extend_from_slice(&ch.obj_hdr_addr.to_le_bytes());
                if let Some((bt, hp)) = ch.cache_group {
                    snod.extend_from_slice(&1u32.to_le_bytes()); // cache_type = 1 (group)
                    snod.extend_from_slice(&0u32.to_le_bytes());
                    snod.extend_from_slice(&bt.to_le_bytes());
                    snod.extend_from_slice(&hp.to_le_bytes());
                } else {
                    snod.extend_from_slice(&0u32.to_le_bytes()); // cache_type = 0
                    snod.extend_from_slice(&[0u8; 20]);
                }
            }
            snod.resize(snod_bytes_len, 0);
            let snod_addr = self.sink.align8()?;
            self.sink.write_all(&snod)?;
            snods.push(SnodMeta { addr: snod_addr, max_heap_off: name_offsets[end - 1] });
        }

        // 4. Build & write Group B-tree (TREE type 0).
        let two_k = (2 * GROUP_INT_K) as usize;
        let tree_node_size = 24 + two_k * 16 + 8;
        debug_assert_eq!(tree_node_size % 8, 0);
        let btree_addr = if snods.is_empty() {
            let addr = self.sink.align8()?;
            let mut buf = vec![0u8; tree_node_size];
            buf[0..4].copy_from_slice(b"TREE");
            buf[4] = 0;
            buf[5] = 0;
            buf[6..8].copy_from_slice(&0u16.to_le_bytes());
            buf[8..16].copy_from_slice(&UNDEF_ADDR.to_le_bytes());
            buf[16..24].copy_from_slice(&UNDEF_ADDR.to_le_bytes());
            self.sink.write_all(&buf)?;
            addr
        } else {
            struct GTreeMeta {
                addr: u64,
                lt_off: u64,
                rt_off: u64,
            }
            let n_l0 = snods.len().div_ceil(two_k);
            let mut cur_level = Vec::with_capacity(n_l0);
            let mut prev = UNDEF_ADDR;
            for b in 0..n_l0 {
                let start = b * two_k;
                let end = ((b + 1) * two_k).min(snods.len());
                let lt_off = if start == 0 { 0 } else { snods[start - 1].max_heap_off };
                let rt_off = snods[end - 1].max_heap_off;
                let addr = self.sink.align8()?;
                let left = prev;
                let right = if b + 1 < n_l0 { addr + tree_node_size as u64 } else { UNDEF_ADDR };

                let mut buf = Vec::with_capacity(tree_node_size);
                buf.extend_from_slice(b"TREE");
                buf.push(0);
                buf.push(0);
                buf.extend_from_slice(&((end - start) as u16).to_le_bytes());
                buf.extend_from_slice(&left.to_le_bytes());
                buf.extend_from_slice(&right.to_le_bytes());
                for idx in start..end {
                    let k_off = if idx == 0 { 0 } else { snods[idx - 1].max_heap_off };
                    buf.extend_from_slice(&k_off.to_le_bytes());
                    buf.extend_from_slice(&snods[idx].addr.to_le_bytes());
                }
                buf.extend_from_slice(&rt_off.to_le_bytes());
                buf.resize(tree_node_size, 0);
                self.sink.write_all(&buf)?;
                prev = addr;
                cur_level.push(GTreeMeta { addr, lt_off, rt_off });
            }

            let mut lvl: u8 = 1;
            while cur_level.len() > 1 {
                let n_nodes = cur_level.len().div_ceil(two_k);
                let mut next_level = Vec::with_capacity(n_nodes);
                let mut p_addr = UNDEF_ADDR;
                for b in 0..n_nodes {
                    let start = b * two_k;
                    let end = ((b + 1) * two_k).min(cur_level.len());
                    let batch = &cur_level[start..end];
                    let addr = self.sink.align8()?;
                    let left = p_addr;
                    let right = if b + 1 < n_nodes { addr + tree_node_size as u64 } else { UNDEF_ADDR };

                    let mut buf = Vec::with_capacity(tree_node_size);
                    buf.extend_from_slice(b"TREE");
                    buf.push(0);
                    buf.push(lvl);
                    buf.extend_from_slice(&(batch.len() as u16).to_le_bytes());
                    buf.extend_from_slice(&left.to_le_bytes());
                    buf.extend_from_slice(&right.to_le_bytes());
                    for ch in batch {
                        buf.extend_from_slice(&ch.lt_off.to_le_bytes());
                        buf.extend_from_slice(&ch.addr.to_le_bytes());
                    }
                    buf.extend_from_slice(&batch.last().unwrap().rt_off.to_le_bytes());
                    buf.resize(tree_node_size, 0);
                    self.sink.write_all(&buf)?;
                    p_addr = addr;
                    next_level.push(GTreeMeta { addr, lt_off: batch[0].lt_off, rt_off: batch.last().unwrap().rt_off });
                }
                cur_level = next_level;
                lvl = lvl.saturating_add(1);
            }
            cur_level[0].addr
        };

        // 5. Write Group Object Header v1.
        let mut msgs = vec![(MSG_SYMBOL_TABLE, 0x00, encode_symbol_table_msg(btree_addr, heap_addr))];
        for (aname, aval) in &self.groups[gid].attrs {
            msgs.push((MSG_ATTRIBUTE, 0x00, encode_attribute_v1(aname, aval)?));
        }
        let hdr_bytes = encode_object_header_v1(&msgs)?;
        let obj_hdr_addr = self.sink.align8()?;
        self.sink.write_all(&hdr_bytes)?;
        Ok((obj_hdr_addr, btree_addr, heap_addr))
    }

    /// Finalizes all groups, writes the Superblock v0 header, flushes, and returns the sink.
    pub fn finish(mut self) -> Result<W, String> {
        let (root_obj_hdr_addr, root_btree_addr, root_heap_addr) = self.finalize_group(0)?;
        let eof_addr = self.sink.pos;

        let mut sb = [0u8; SUPERBLOCK_V0_LEN];
        sb[0..8].copy_from_slice(&HDF5_SIGNATURE);
        sb[8] = 0; // Superblock version 0
        sb[9] = 0; // Free-space info version 0
        sb[10] = 0; // Root group symtab version 0
        sb[11] = 0;
        sb[12] = 0; // Shared header msg format version 0
        sb[13] = 8; // Size of offsets
        sb[14] = 8; // Size of lengths
        sb[15] = 0;
        sb[16..18].copy_from_slice(&GROUP_LEAF_K.to_le_bytes());
        sb[18..20].copy_from_slice(&GROUP_INT_K.to_le_bytes());
        sb[20..24].copy_from_slice(&0u32.to_le_bytes());
        sb[24..32].copy_from_slice(&0u64.to_le_bytes()); // Base Address
        sb[32..40].copy_from_slice(&UNDEF_ADDR.to_le_bytes()); // Free-space info addr
        sb[40..48].copy_from_slice(&eof_addr.to_le_bytes()); // End of File addr
        sb[48..56].copy_from_slice(&UNDEF_ADDR.to_le_bytes()); // Driver info block addr
        // Root Group Symbol Table Entry (40 bytes)
        sb[56..64].copy_from_slice(&0u64.to_le_bytes());
        sb[64..72].copy_from_slice(&root_obj_hdr_addr.to_le_bytes());
        sb[72..76].copy_from_slice(&1u32.to_le_bytes());
        sb[76..80].copy_from_slice(&0u32.to_le_bytes());
        sb[80..88].copy_from_slice(&root_btree_addr.to_le_bytes());
        sb[88..96].copy_from_slice(&root_heap_addr.to_le_bytes());

        self.sink.inner.seek(SeekFrom::Start(0)).map_err(|e| format!("HDF5 seek error: {e}"))?;
        self.sink.inner.write_all(&sb).map_err(|e| format!("HDF5 superblock write error: {e}"))?;
        for (obj_addr, count) in &self.ref_counts {
            // HDF5 v1 Object Header: ref_count is a u32 at byte offset +4.
            self.sink
                .inner
                .seek(SeekFrom::Start(*obj_addr + 4))
                .map_err(|e| format!("HDF5 ref_count seek error: {e}"))?;
            self.sink.inner.write_all(&count.to_le_bytes()).map_err(|e| format!("HDF5 ref_count write error: {e}"))?;
        }
        self.sink.inner.flush().map_err(|e| format!("HDF5 flush error: {e}"))?;
        Ok(self.sink.inner)
    }
}

/// Streaming row-wise chunked dataset builder for writing large multi-frame grids with O(chunk) memory.
struct ChunkedRowStream {
    path: String,
    parent: String,
    name: String,
    dtype: DType,
    dims: Vec<u64>,
    chunk_dims: Vec<u64>,
    chunk_nbytes: usize,
    row_bytes: usize,
    chunk_rows: usize,
    use_contiguous: bool,
    shuffle_opt: Option<usize>,
    deflate_level: u32,
    attrs: Vec<(String, AttrValue)>,
    pending: Vec<u8>,
    rows_written: u64,
    leaves: Vec<ChunkLeaf>,
}

impl ChunkedRowStream {
    fn new(path: &str, dtype: DType, dims: Vec<u64>, attrs: Vec<(String, AttrValue)>) -> Result<Self, String> {
        let (parent, name) = Hdf5Writer::<Cursor<Vec<u8>>>::split_parent_leaf(path)?;
        let esz = dtype.byte_size();
        let cols: usize = dims.get(1).copied().unwrap_or(1) as usize;
        let row_bytes = cols * esz;
        let total_rows = dims[0] as usize;
        let total_bytes = total_rows * row_bytes;
        let use_contiguous = total_bytes <= CONTIGUOUS_SMALL_THRESHOLD;
        let max_rows = (CHUNK_TARGET_BYTES / row_bytes.max(1)).max(1);
        let chunk_rows = total_rows.clamp(1, max_rows);
        let mut chunk_dims = vec![chunk_rows as u64];
        if dims.len() == 2 {
            chunk_dims.push(cols as u64);
        }
        let chunk_nbytes = chunk_rows * row_bytes;
        let shuffle_opt = (dtype.is_numeric() && esz > 1).then_some(esz);
        Ok(Self {
            path: path.to_string(),
            parent,
            name,
            dtype,
            dims,
            chunk_dims,
            chunk_nbytes,
            row_bytes,
            chunk_rows,
            use_contiguous,
            shuffle_opt,
            deflate_level: DEFAULT_DEFLATE_LEVEL,
            attrs,
            pending: Vec::with_capacity(if use_contiguous { total_bytes } else { chunk_nbytes }),
            rows_written: 0,
            leaves: Vec::new(),
        })
    }

    fn push_bytes<W: Write + Seek>(&mut self, writer: &mut Hdf5Writer<W>, data: &[u8]) -> Result<(), String> {
        self.pending.extend_from_slice(data);
        if self.use_contiguous {
            return Ok(());
        }
        while self.pending.len() >= self.chunk_nbytes {
            let chunk_slice = &self.pending[..self.chunk_nbytes];
            let (payload, filter_mask) = compress_chunk(chunk_slice, self.shuffle_opt, self.deflate_level)?;
            let addr = writer.sink.write_all(&payload)?;
            let mut coords = vec![self.rows_written];
            if self.dims.len() == 2 {
                coords.push(0);
            }
            coords.push(0);
            self.leaves.push(ChunkLeaf { key: ChunkKey { nbytes: payload.len() as u32, filter_mask, coords }, addr });
            self.pending.drain(..self.chunk_nbytes);
            self.rows_written += self.chunk_rows as u64;
        }
        Ok(())
    }

    fn finish<W: Write + Seek>(mut self, writer: &mut Hdf5Writer<W>) -> Result<(), String> {
        let attr_refs: Vec<(&str, AttrValue)> = self.attrs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        if self.use_contiguous {
            let expected = self.dims.iter().map(|&d| d as usize).product::<usize>() * self.dtype.byte_size();
            self.pending.resize(expected, 0);
            return writer.write_dataset_contiguous(&self.path, self.dtype, &self.dims, &self.pending, &attr_refs);
        }
        if !self.pending.is_empty() {
            self.pending.resize(self.chunk_nbytes, 0);
            let (payload, filter_mask) = compress_chunk(&self.pending, self.shuffle_opt, self.deflate_level)?;
            let addr = writer.sink.write_all(&payload)?;
            let mut coords = vec![self.rows_written];
            if self.dims.len() == 2 {
                coords.push(0);
            }
            coords.push(0);
            self.leaves.push(ChunkLeaf { key: ChunkKey { nbytes: payload.len() as u32, filter_mask, coords }, addr });
        }
        writer.finalize_chunked_dataset(
            &self.parent,
            &self.name,
            self.dtype,
            &self.dims,
            &self.chunk_dims,
            self.leaves,
            self.shuffle_opt,
            self.deflate_level,
            &attr_refs,
        )
    }
}

/// Unknown-length streaming row-wise chunked HDF5 dataset writer.
///
/// Unlike [`ChunkedRowStream`], the leading dimension (`dims[0]`) does not need to be known up
/// front: chunks are compressed and appended to the underlying [`Hdf5Writer`] on the fly in
/// `O(chunk)` memory, and multiple `ResizableChunkStream` instances may interleave writes into
/// the same [`Hdf5Writer`] before each calls [`finish`](Self::finish).
pub struct ResizableChunkStream {
    path: String,
    parent: String,
    name: String,
    dtype: DType,
    trailing_dims: Vec<u64>,
    chunk_rows: usize,
    row_bytes: usize,
    chunk_nbytes: usize,
    shuffle_opt: Option<usize>,
    deflate_level: u32,
    attrs: Vec<(String, AttrValue)>,
    pending: Vec<u8>,
    flushed_rows: u64,
    total_rows: u64,
    leaves: Vec<ChunkLeaf>,
}

impl ResizableChunkStream {
    /// Starts a resizable chunked stream for dataset `path` with shape `[N, trailing_dims...]`.
    ///
    /// Pass `chunk_rows = None` to size chunks automatically around `CHUNK_TARGET_BYTES` (512 KiB).
    /// Pass `deflate_level = 1` for fast live streaming or `6` for compact archival storage.
    pub fn new(
        path: &str,
        dtype: DType,
        trailing_dims: &[u64],
        chunk_rows: Option<usize>,
        deflate_level: u32,
        attrs: Vec<(String, AttrValue)>,
    ) -> Result<Self, String> {
        if trailing_dims.contains(&0) {
            return Err(format!("resizable dataset '{path}': trailing_dims must be non-zero ({trailing_dims:?})"));
        }
        let (parent, name) = Hdf5Writer::<Cursor<Vec<u8>>>::split_parent_leaf(path)?;
        let esz = dtype.byte_size();
        let trailing_elems = trailing_dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| format!("resizable dataset '{path}': trailing_dims overflow"))?;
        let row_bytes =
            trailing_elems.checked_mul(esz).ok_or_else(|| format!("resizable dataset '{path}': row_bytes overflow"))?;
        let auto_rows = (CHUNK_TARGET_BYTES / row_bytes.max(1)).max(1);
        let chunk_rows = chunk_rows.unwrap_or(auto_rows).max(1);
        let chunk_nbytes = chunk_rows
            .checked_mul(row_bytes)
            .ok_or_else(|| format!("resizable dataset '{path}': chunk_nbytes overflow"))?;
        let shuffle_opt = (dtype.is_numeric() && esz > 1).then_some(esz);
        Ok(Self {
            path: path.to_string(),
            parent,
            name,
            dtype,
            trailing_dims: trailing_dims.to_vec(),
            chunk_rows,
            row_bytes,
            chunk_nbytes,
            shuffle_opt,
            deflate_level: deflate_level.clamp(0, 9),
            attrs,
            pending: Vec::with_capacity(chunk_nbytes.min(CHUNK_TARGET_BYTES)),
            flushed_rows: 0,
            total_rows: 0,
            leaves: Vec::new(),
        })
    }

    /// Number of complete rows pushed so far (flushed + pending).
    pub fn rows_written(&self) -> u64 {
        self.total_rows
    }

    /// Approximate bytes currently buffered in RAM before the next chunk flush.
    pub fn pending_bytes(&self) -> usize {
        self.pending.len()
    }

    /// Appends raw little-endian bytes representing an integer multiple of `row_bytes`.
    pub fn push_rows<W: Write + Seek>(&mut self, writer: &mut Hdf5Writer<W>, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        if !data.len().is_multiple_of(self.row_bytes) {
            return Err(format!(
                "resizable dataset '{}': pushed {} B is not a multiple of row_bytes ({})",
                self.path,
                data.len(),
                self.row_bytes
            ));
        }
        let added_rows = (data.len() / self.row_bytes) as u64;
        self.total_rows += added_rows;
        self.pending.extend_from_slice(data);

        while self.pending.len() >= self.chunk_nbytes {
            let chunk_slice = &self.pending[..self.chunk_nbytes];
            let (payload, filter_mask) = compress_chunk(chunk_slice, self.shuffle_opt, self.deflate_level)?;
            let addr = writer.sink.write_all(&payload)?;
            let mut coords = Vec::with_capacity(self.trailing_dims.len() + 2);
            coords.push(self.flushed_rows);
            coords.resize(self.trailing_dims.len() + 2, 0);
            self.leaves.push(ChunkLeaf { key: ChunkKey { nbytes: payload.len() as u32, filter_mask, coords }, addr });
            self.pending.drain(..self.chunk_nbytes);
            self.flushed_rows += self.chunk_rows as u64;
        }
        Ok(())
    }

    /// Flushes any trailing partial chunk and writes the dataset B-tree + object header.
    pub fn finish<W: Write + Seek>(mut self, writer: &mut Hdf5Writer<W>) -> Result<(), String> {
        let attr_refs: Vec<(&str, AttrValue)> = self.attrs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let mut dims = Vec::with_capacity(1 + self.trailing_dims.len());
        dims.push(self.total_rows);
        dims.extend_from_slice(&self.trailing_dims);

        if self.total_rows == 0 {
            return writer.write_dataset_contiguous(&self.path, self.dtype, &dims, &[], &attr_refs);
        }

        // If all rows fit in a single partial chunk (no prior chunks flushed), shrink chunk_dims[0]
        // to `total_rows` so strict HDF5 readers always see `chunk_dims[d] <= dims[d]`.
        let effective_chunk_rows = if self.leaves.is_empty() {
            let small_bytes = self.pending.len();
            if small_bytes <= CONTIGUOUS_SMALL_THRESHOLD {
                return writer.write_dataset_contiguous(&self.path, self.dtype, &dims, &self.pending, &attr_refs);
            }
            self.total_rows as usize
        } else {
            self.chunk_rows
        };

        let effective_chunk_nbytes = effective_chunk_rows * self.row_bytes;
        if !self.pending.is_empty() {
            self.pending.resize(effective_chunk_nbytes, 0);
            let (payload, filter_mask) = compress_chunk(&self.pending, self.shuffle_opt, self.deflate_level)?;
            let addr = writer.sink.write_all(&payload)?;
            let mut coords = Vec::with_capacity(self.trailing_dims.len() + 2);
            coords.push(self.flushed_rows);
            coords.resize(self.trailing_dims.len() + 2, 0);
            self.leaves.push(ChunkLeaf { key: ChunkKey { nbytes: payload.len() as u32, filter_mask, coords }, addr });
        }

        let mut chunk_dims = Vec::with_capacity(1 + self.trailing_dims.len());
        chunk_dims.push(effective_chunk_rows as u64);
        chunk_dims.extend_from_slice(&self.trailing_dims);

        writer.finalize_chunked_dataset(
            &self.parent,
            &self.name,
            self.dtype,
            &dims,
            &chunk_dims,
            self.leaves,
            self.shuffle_opt,
            self.deflate_level,
            &attr_refs,
        )
    }
}

fn default_chunk_dims(dims: &[u64], elem_size: usize) -> Vec<u64> {
    if dims.is_empty() {
        return vec![];
    }
    if dims.len() == 1 {
        let max_elems = (CHUNK_TARGET_BYTES / elem_size.max(1)).max(1) as u64;
        return vec![dims[0].clamp(1, max_elems)];
    }
    let trailing: usize = dims[1..].iter().map(|&d| d as usize).product::<usize>().max(1);
    let row_bytes = trailing * elem_size.max(1);
    let max_rows = (CHUNK_TARGET_BYTES / row_bytes.max(1)).max(1) as u64;
    let mut out = Vec::with_capacity(dims.len());
    out.push(dims[0].clamp(1, max_rows));
    out.extend_from_slice(&dims[1..]);
    out
}

fn extract_chunk_bytes(raw: &[u8], dims: &[u64], chunk_dims: &[u64], chunk_idx: &[u64], esz: usize, dst: &mut [u8]) {
    let rank = dims.len();
    if rank == 1 {
        let start = (chunk_idx[0] * chunk_dims[0]) as usize;
        let valid = (dims[0] as usize - start).min(chunk_dims[0] as usize);
        dst[..valid * esz].copy_from_slice(&raw[start * esz..(start + valid) * esz]);
        return;
    }
    if rank == 2 && chunk_dims[1] == dims[1] {
        let cols = dims[1] as usize;
        let start_r = (chunk_idx[0] * chunk_dims[0]) as usize;
        let valid_r = (dims[0] as usize - start_r).min(chunk_dims[0] as usize);
        let row_bytes = cols * esz;
        dst[..valid_r * row_bytes].copy_from_slice(&raw[start_r * row_bytes..(start_r + valid_r) * row_bytes]);
        return;
    }
    // General N-D fallback.
    let mut src_strides = vec![esz; rank];
    let mut dst_strides = vec![esz; rank];
    for d in (0..rank - 1).rev() {
        src_strides[d] = src_strides[d + 1] * dims[d + 1] as usize;
        dst_strides[d] = dst_strides[d + 1] * chunk_dims[d + 1] as usize;
    }
    let starts: Vec<usize> = (0..rank).map(|d| (chunk_idx[d] * chunk_dims[d]) as usize).collect();
    let valid: Vec<usize> = (0..rank).map(|d| (dims[d] as usize - starts[d]).min(chunk_dims[d] as usize)).collect();
    let inner_bytes = valid[rank - 1] * esz;
    let outer_count: usize = valid[..rank - 1].iter().product();
    let mut idx = vec![0usize; rank - 1];
    for _ in 0..outer_count {
        let mut s_off = starts[rank - 1] * esz;
        let mut d_off = 0usize;
        for d in 0..rank - 1 {
            s_off += (starts[d] + idx[d]) * src_strides[d];
            d_off += idx[d] * dst_strides[d];
        }
        dst[d_off..d_off + inner_bytes].copy_from_slice(&raw[s_off..s_off + inner_bytes]);
        for d in (0..rank - 1).rev() {
            idx[d] += 1;
            if idx[d] < valid[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

// ===========================================================================
// Pure-Rust HDF5 Reader (Superblock v0 / v1)
// ===========================================================================

#[derive(Clone, Debug)]
struct FilterSpec {
    id: u16,
    cd_values: Vec<u32>,
}

#[derive(Clone, Debug)]
enum LayoutInfo {
    Contiguous { addr: u64, size: u64 },
    Compact { data: Vec<u8> },
    Chunked { btree_addr: u64, chunk_dims: Vec<u32> },
}

#[derive(Clone, Debug)]
struct ParsedHeader {
    dataspace: Option<Vec<u64>>,
    datatype: Option<DType>,
    layout: Option<LayoutInfo>,
    filters: Vec<FilterSpec>,
    symbol_table: Option<(u64, u64)>,
    attrs: BTreeMap<String, AttrValue>,
    /// Attribute messages that could not be decoded (unsupported datatype, truncated, bad heap reference).
    /// They are skipped so that the dataset or group itself stays readable.
    skipped_attrs: Vec<String>,
}

/// Zero-copy HDF5 reader over an in-memory buffer.
pub struct Hdf5Reader<'a> {
    data: &'a [u8],
    sizeof_addr: usize,
    sizeof_size: usize,
    group_leaf_k: usize,
    group_int_k: usize,
    chunk_btree_k: usize,
    base_addr: u64,
    root_obj_hdr: u64,
    root_symtab: Option<(u64, u64)>,
}

impl<'a> Hdf5Reader<'a> {
    /// Opens an HDF5 buffer and parses its Superblock (v0 or v1).
    pub fn open(data: &'a [u8]) -> Result<Self, String> {
        if data.is_empty() {
            return Err("empty HDF5 file (0 bytes)".into());
        }
        if data.len() < HDF5_SIGNATURE.len() {
            if HDF5_SIGNATURE.starts_with(data) {
                return Err(format!("truncated HDF5 file ({} bytes; incomplete 8-byte signature)", data.len()));
            }
            return Err(format!("not a valid HDF5 file ({} bytes, missing signature)", data.len()));
        }
        if !data.starts_with(&HDF5_SIGNATURE) {
            return Err("not a valid HDF5 file (missing signature)".into());
        }
        if data.len() < 96 {
            return Err(format!("truncated HDF5 file ({} bytes; superblock requires at least 96 bytes)", data.len()));
        }
        let sb_ver = data[8];
        if sb_ver > 1 {
            return Err(format!("unsupported HDF5 superblock version {sb_ver} (expected 0 or 1)"));
        }
        let sizeof_addr = data[13] as usize;
        let sizeof_size = data[14] as usize;
        if sizeof_addr != 8 || sizeof_size != 8 {
            return Err(format!(
                "unsupported HDF5 offset/length sizes ({sizeof_addr}, {sizeof_size}); expected (8, 8)"
            ));
        }
        let group_leaf_k = u16::from_le_bytes([data[16], data[17]]) as usize;
        let group_int_k = u16::from_le_bytes([data[18], data[19]]) as usize;
        let mut cursor = 24usize;
        let mut chunk_btree_k = CHUNK_BTREE_K;
        if sb_ver == 1 {
            chunk_btree_k = u16::from_le_bytes([data[24], data[25]]) as usize;
            cursor = 28;
        }
        let base_addr = read_u64(data, cursor)?;
        let eof_addr = read_u64(data, cursor + 16)?;
        if eof_addr > data.len() as u64 {
            return Err(format!("truncated HDF5 file (EOF {eof_addr} > buffer {})", data.len()));
        }
        let sym_off = cursor + 32;
        if sym_off + 40 > data.len() {
            return Err("truncated HDF5 root symbol table entry".into());
        }
        let root_obj_hdr = read_u64(data, sym_off + 8)?;
        let cache_type = read_u32(data, sym_off + 16)?;
        let root_symtab =
            if cache_type == 1 { Some((read_u64(data, sym_off + 24)?, read_u64(data, sym_off + 32)?)) } else { None };
        Ok(Self {
            data,
            sizeof_addr,
            sizeof_size,
            group_leaf_k: group_leaf_k.max(1),
            group_int_k: group_int_k.max(1),
            chunk_btree_k: chunk_btree_k.max(1),
            base_addr,
            root_obj_hdr,
            root_symtab,
        })
    }

    fn slice(&self, addr: u64, len: usize) -> Result<&'a [u8], String> {
        let rel = addr.checked_sub(self.base_addr).ok_or("HDF5 address below base_addr")? as usize;
        let end = rel.checked_add(len).ok_or("HDF5 slice overflow")?;
        if end > self.data.len() {
            return Err(format!("HDF5 out-of-bounds read at 0x{addr:x} + {len} (len {})", self.data.len()));
        }
        Ok(&self.data[rel..end])
    }

    fn decode_object_header(&self, obj_addr: u64) -> Result<ParsedHeader, String> {
        let prefix = self.slice(obj_addr, 16)?;
        let ver = prefix[0];
        if ver != 1 {
            return Err(format!("unsupported HDF5 object header version {ver} at 0x{obj_addr:x}"));
        }
        let n_msgs = u16::from_le_bytes([prefix[2], prefix[3]]) as usize;
        let chunk0_size = read_u32(prefix, 8)? as usize;

        let mut parsed = ParsedHeader {
            dataspace: None,
            datatype: None,
            layout: None,
            filters: Vec::new(),
            symbol_table: None,
            attrs: BTreeMap::new(),
            skipped_attrs: Vec::new(),
        };

        let mut blocks: Vec<&'a [u8]> = vec![self.slice(obj_addr + 16, chunk0_size)?];
        let mut bi = 0usize;
        let mut seen = 0usize;
        while bi < blocks.len() && seen < n_msgs {
            let blk = blocks[bi];
            bi += 1;
            let mut pos = 0usize;
            while pos + 8 <= blk.len() && seen < n_msgs {
                let mtype = u16::from_le_bytes([blk[pos], blk[pos + 1]]);
                let msize = u16::from_le_bytes([blk[pos + 2], blk[pos + 3]]) as usize;
                pos += 8;
                if pos + msize > blk.len() {
                    return Err("truncated HDF5 object header message".into());
                }
                let payload = &blk[pos..pos + msize];
                pos += round_up_8(msize);
                seen += 1;
                match mtype {
                    0x0000 => {} // NIL
                    MSG_DATASPACE => parsed.dataspace = Some(decode_dataspace(payload)?),
                    MSG_DATATYPE => parsed.datatype = Some(DType::decode(payload)?),
                    MSG_DATA_LAYOUT => parsed.layout = Some(decode_layout(payload)?),
                    MSG_FILTER_PIPELINE => parsed.filters = decode_filter_pipeline(payload)?,
                    MSG_ATTRIBUTE => match decode_attribute(payload, &|a, n| self.slice(a, n).map(|s| s.to_vec())) {
                        Ok((k, v)) => {
                            parsed.attrs.insert(k, v);
                        }
                        Err(e) => parsed.skipped_attrs.push(e),
                    },
                    MSG_SYMBOL_TABLE => {
                        if payload.len() >= 16 {
                            parsed.symbol_table = Some((read_u64(payload, 0)?, read_u64(payload, 8)?));
                        }
                    }
                    MSG_CONTINUE => {
                        if payload.len() >= 16 {
                            let cont_addr = read_u64(payload, 0)?;
                            let cont_len = read_u64(payload, 8)? as usize;
                            blocks.push(self.slice(cont_addr, cont_len)?);
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(parsed)
    }

    fn resolve_path(&self, path: &str) -> Result<(u64, Option<(u64, u64)>), String> {
        let parts: Vec<&str> = path.trim_matches('/').split('/').filter(|s| !s.is_empty()).collect();
        let mut cur_addr = self.root_obj_hdr;
        let mut cur_sym = self.root_symtab;
        for part in parts {
            let (btree_addr, heap_addr) = match cur_sym {
                Some(s) => s,
                None => self
                    .decode_object_header(cur_addr)?
                    .symbol_table
                    .ok_or_else(|| format!("'{part}' parent is not a group"))?,
            };
            let children = self.read_group_entries(btree_addr, heap_addr)?;
            let found = children
                .into_iter()
                .find(|(n, _, _)| n == part)
                .ok_or_else(|| format!("HDF5 path '{path}' not found (missing '{part}')"))?;
            cur_addr = found.1;
            cur_sym = found.2;
        }
        Ok((cur_addr, cur_sym))
    }

    fn read_group_entries(
        &self,
        btree_addr: u64,
        heap_addr: u64,
    ) -> Result<Vec<(String, u64, Option<(u64, u64)>)>, String> {
        let heap_hdr = self.slice(heap_addr, 32)?;
        if &heap_hdr[0..4] != b"HEAP" {
            return Err("invalid HDF5 local heap signature".into());
        }
        let seg_size = read_u64(heap_hdr, 8)? as usize;
        let seg_addr = read_u64(heap_hdr, 24)?;
        let heap_seg = self.slice(seg_addr, seg_size)?;

        let mut out = Vec::new();
        self.walk_group_btree(btree_addr, heap_seg, &mut out)?;
        Ok(out)
    }

    fn walk_group_btree(
        &self,
        node_addr: u64,
        heap_seg: &[u8],
        out: &mut Vec<(String, u64, Option<(u64, u64)>)>,
    ) -> Result<(), String> {
        let two_k = 2 * self.group_int_k;
        let node_size = 24 + two_k * (self.sizeof_size + self.sizeof_addr) + self.sizeof_size;
        let node = self.slice(node_addr, node_size)?;
        if &node[0..4] != b"TREE" || node[4] != 0 {
            return Err("invalid HDF5 group B-tree node".into());
        }
        let level = node[5];
        let entries_used = u16::from_le_bytes([node[6], node[7]]) as usize;
        if entries_used > two_k {
            return Err("HDF5 group B-tree entries_used exceeds 2K".into());
        }
        for i in 0..entries_used {
            let child_off = 24 + i * (self.sizeof_size + self.sizeof_addr) + self.sizeof_size;
            let child_addr = read_u64(node, child_off)?;
            if level == 0 {
                self.read_snod(child_addr, heap_seg, out)?;
            } else {
                self.walk_group_btree(child_addr, heap_seg, out)?;
            }
        }
        Ok(())
    }

    fn read_snod(
        &self,
        snod_addr: u64,
        heap_seg: &[u8],
        out: &mut Vec<(String, u64, Option<(u64, u64)>)>,
    ) -> Result<(), String> {
        let cap = 2 * self.group_leaf_k;
        let snod = self.slice(snod_addr, 8 + cap * 40)?;
        if &snod[0..4] != b"SNOD" {
            return Err("invalid HDF5 SNOD signature".into());
        }
        let n_syms = u16::from_le_bytes([snod[6], snod[7]]) as usize;
        if n_syms > cap {
            return Err("HDF5 SNOD symbol count exceeds 2K".into());
        }
        for s in 0..n_syms {
            let e = &snod[8 + s * 40..8 + (s + 1) * 40];
            let name_off = read_u64(e, 0)? as usize;
            let obj_addr = read_u64(e, 8)?;
            let cache_type = read_u32(e, 16)?;
            let symtab = if cache_type == 1 { Some((read_u64(e, 24)?, read_u64(e, 32)?)) } else { None };
            if name_off >= heap_seg.len() {
                return Err("HDF5 local heap name offset out of bounds".into());
            }
            let tail = &heap_seg[name_off..];
            let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            let name = String::from_utf8(tail[..nul].to_vec())
                .map_err(|e| format!("invalid UTF-8 link name in HDF5 heap: {e}"))?;
            out.push((name, obj_addr, symtab));
        }
        Ok(())
    }

    /// Returns true if an object (group or dataset) exists at `path`.
    pub fn exists(&self, path: &str) -> bool {
        self.resolve_path(path).is_ok()
    }

    /// Lists child names inside group `path`.
    pub fn list_group(&self, path: &str) -> Result<Vec<String>, String> {
        let (addr, sym) = self.resolve_path(path)?;
        let (bt, hp) = match sym {
            Some(s) => s,
            None => self.decode_object_header(addr)?.symbol_table.ok_or_else(|| format!("'{path}' is not a group"))?,
        };
        let entries = self.read_group_entries(bt, hp)?;
        Ok(entries.into_iter().map(|(n, _, _)| n).collect())
    }

    /// Reads all attributes attached to group or dataset `path`.
    pub fn read_attrs(&self, path: &str) -> Result<BTreeMap<String, AttrValue>, String> {
        let (addr, _) = self.resolve_path(path)?;
        Ok(self.decode_object_header(addr)?.attrs)
    }

    /// Attribute messages of `path` that could not be decoded and were left out of [`Self::read_attrs`]
    /// (unsupported datatype, arrays of variable-length strings, bad global heap reference).
    pub fn skipped_attrs(&self, path: &str) -> Result<Vec<String>, String> {
        let (addr, _) = self.resolve_path(path)?;
        Ok(self.decode_object_header(addr)?.skipped_attrs)
    }

    /// Reads a dataset's datatype, dimensions, raw decoded bytes, and attributes.
    pub fn read_dataset_raw(
        &self,
        path: &str,
    ) -> Result<(DType, Vec<u64>, Vec<u8>, BTreeMap<String, AttrValue>), String> {
        let (addr, _) = self.resolve_path(path)?;
        let hdr = self.decode_object_header(addr)?;
        let dtype = hdr.datatype.ok_or_else(|| format!("dataset '{path}' missing datatype"))?;
        let dims = hdr.dataspace.ok_or_else(|| format!("dataset '{path}' missing dataspace"))?;
        let layout = hdr.layout.ok_or_else(|| format!("dataset '{path}' missing layout"))?;
        let n_elems: usize = if dims.is_empty() { 1 } else { dims.iter().map(|&d| d as usize).product() };
        let esz = dtype.byte_size();
        let total_bytes = n_elems * esz;
        if total_bytes == 0 {
            return Ok((dtype, dims, Vec::new(), hdr.attrs));
        }

        let raw = match layout {
            LayoutInfo::Compact { data } => {
                if data.len() < total_bytes {
                    return Err(format!("compact dataset '{path}' shorter than expected"));
                }
                data[..total_bytes].to_vec()
            }
            LayoutInfo::Contiguous { addr, size } => {
                if addr == UNDEF_ADDR || size == 0 {
                    vec![0u8; total_bytes]
                } else {
                    let take = (size as usize).min(total_bytes);
                    let s = self.slice(addr, take)?;
                    let mut v = vec![0u8; total_bytes];
                    v[..take].copy_from_slice(s);
                    v
                }
            }
            LayoutInfo::Chunked { btree_addr, chunk_dims } => {
                let rank = dims.len();
                if rank == 0 || chunk_dims.len() < rank {
                    return Err(format!("invalid chunk_dims on dataset '{path}'"));
                }
                let elem_chunk_dims: Vec<u64> = chunk_dims[..rank].iter().map(|&c| c as u64).collect();
                let mut out = vec![0u8; total_bytes];
                if btree_addr != UNDEF_ADDR {
                    self.read_chunk_btree(
                        btree_addr,
                        chunk_dims.len(),
                        &dims,
                        &elem_chunk_dims,
                        esz,
                        &hdr.filters,
                        &mut out,
                    )?;
                }
                out
            }
        };
        Ok((dtype, dims, raw, hdr.attrs))
    }

    fn read_chunk_btree(
        &self,
        node_addr: u64,
        layout_ndims: usize,
        dims: &[u64],
        chunk_dims: &[u64],
        esz: usize,
        filters: &[FilterSpec],
        out: &mut [u8],
    ) -> Result<(), String> {
        let two_k = 2 * self.chunk_btree_k;
        let rkey_size = 8 + self.sizeof_size * layout_ndims;
        let node_size = 24 + two_k * (rkey_size + self.sizeof_addr) + rkey_size;
        let node = self.slice(node_addr, node_size)?;
        if &node[0..4] != b"TREE" || node[4] != 1 {
            return Err("invalid HDF5 chunk B-tree node".into());
        }
        let level = node[5];
        let entries_used = u16::from_le_bytes([node[6], node[7]]) as usize;
        if entries_used > two_k {
            return Err("HDF5 chunk B-tree entries_used exceeds 2K".into());
        }

        let rank = dims.len();
        let chunk_elems: usize = chunk_dims.iter().map(|&c| c as usize).product();
        let chunk_nbytes = chunk_elems * esz;

        for i in 0..entries_used {
            let entry_off = 24 + i * (rkey_size + self.sizeof_addr);
            let child_addr = read_u64(node, entry_off + rkey_size)?;
            if level > 0 {
                self.read_chunk_btree(child_addr, layout_ndims, dims, chunk_dims, esz, filters, out)?;
            } else {
                let nbytes = read_u32(node, entry_off)? as usize;
                let filter_mask = read_u32(node, entry_off + 4)?;
                let mut coords = Vec::with_capacity(rank);
                for d in 0..rank {
                    coords.push(read_u64(node, entry_off + 8 + d * 8)?);
                }
                let mut buf = self.slice(child_addr, nbytes)?.to_vec();
                for (fi, flt) in filters.iter().enumerate().rev() {
                    if (filter_mask & (1u32 << fi)) != 0 {
                        continue;
                    }
                    match flt.id {
                        FILTER_DEFLATE => {
                            let mut dec = ZlibDecoder::new(buf.as_slice());
                            let mut plain = Vec::with_capacity(chunk_nbytes);
                            dec.read_to_end(&mut plain).map_err(|e| format!("HDF5 zlib decode failed: {e}"))?;
                            buf = plain;
                        }
                        FILTER_SHUFFLE => {
                            let width = flt.cd_values.first().copied().unwrap_or(esz as u32) as usize;
                            buf = unshuffle_bytes(&buf, width);
                        }
                        other => {
                            return Err(format!("unsupported HDF5 chunk filter ID {other}"));
                        }
                    }
                }
                if buf.len() < chunk_nbytes {
                    buf.resize(chunk_nbytes, 0);
                }
                scatter_chunk_bytes(&buf[..chunk_nbytes], dims, chunk_dims, &coords, esz, out);
            }
        }
        Ok(())
    }

    pub fn read_f64_vec(&self, path: &str) -> Result<Vec<f64>, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::F64 => Ok(raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()),
            _ => Err(format!("dataset '{path}' is not floating-point ({dt:?})")),
        }
    }

    pub fn read_f32_vec(&self, path: &str) -> Result<Vec<f32>, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::F64 => Ok(raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect()),
            _ => Err(format!("dataset '{path}' is not floating-point ({dt:?})")),
        }
    }

    pub fn read_i64_vec(&self, path: &str) -> Result<Vec<i64>, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::I64 => Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::I32 => Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            _ => Err(format!("dataset '{path}' is not signed integer ({dt:?})")),
        }
    }

    pub fn read_u8_vec(&self, path: &str) -> Result<Vec<u8>, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::U8 => Ok(raw),
            _ => Err(format!("dataset '{path}' is not u8 byte array ({dt:?})")),
        }
    }

    pub fn read_u32_scalar(&self, path: &str) -> Result<u32, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::U32 if raw.len() >= 4 => Ok(read_u32(&raw, 0)?),
            DType::U64 if raw.len() >= 8 => Ok(read_u64(&raw, 0)? as u32),
            DType::I64 if raw.len() >= 8 => Ok(i64::from_le_bytes(raw[..8].try_into().unwrap()) as u32),
            _ => Err(format!("dataset '{path}' is not a u32 scalar ({dt:?})")),
        }
    }
}

// ===========================================================================
// Random-Access HDF5 Source & Chunk-Indexed Reader (Zero Whole-File Load)
// ===========================================================================

/// Thread-safe random-access byte source for reading HDF5 archives without loading entire
/// multi-GB files into memory.
///
/// Implemented for in-memory slices (`[u8]`, `Vec<u8>`, `&S`, `Arc<S>`, `Box<S>`) as well as
/// [`FileHdf5Source`] and [`std::fs::File`] (using lock-free `pread` on Unix and `seek_read` on
/// Windows, with a safe `Mutex<File>` fallback on other platforms — zero `unsafe`).
pub trait Hdf5Source: Send + Sync {
    /// Total byte length of the underlying HDF5 container.
    fn len(&self) -> u64;

    /// Returns `true` when the byte source is empty.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reads exactly `buf.len()` bytes starting at byte offset `offset`.
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String>;
}

impl Hdf5Source for [u8] {
    fn len(&self) -> u64 {
        <[u8]>::len(self) as u64
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        let start = usize::try_from(offset).map_err(|_| format!("HDF5 offset overflow: 0x{offset:x}"))?;
        let end = start
            .checked_add(buf.len())
            .ok_or_else(|| format!("HDF5 slice overflow at 0x{offset:x} + {}", buf.len()))?;
        if end > <[u8]>::len(self) {
            return Err(format!("HDF5 out-of-bounds read at 0x{offset:x} + {} (len {})", buf.len(), <[u8]>::len(self)));
        }
        buf.copy_from_slice(&self[start..end]);
        Ok(())
    }
}

impl Hdf5Source for Vec<u8> {
    fn len(&self) -> u64 {
        self.as_slice().len() as u64
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        self.as_slice().read_exact_at(offset, buf)
    }
}

impl<S: Hdf5Source + ?Sized> Hdf5Source for &S {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        (**self).read_exact_at(offset, buf)
    }
}

impl<S: Hdf5Source + ?Sized> Hdf5Source for Arc<S> {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        (**self).read_exact_at(offset, buf)
    }
}

impl<S: Hdf5Source + ?Sized> Hdf5Source for Box<S> {
    fn len(&self) -> u64 {
        (**self).len()
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        (**self).read_exact_at(offset, buf)
    }
}

#[cfg(unix)]
fn file_read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    FileExt::read_exact_at(file, buf, offset)
        .map_err(|e| format!("HDF5 file read error at 0x{offset:x} (+{} B): {e}", buf.len()))
}

#[cfg(windows)]
fn file_read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    use std::os::windows::fs::FileExt;
    let mut done = 0usize;
    while done < buf.len() {
        let off = offset + done as u64;
        let n = file
            .seek_read(&mut buf[done..], off)
            .map_err(|e| format!("HDF5 file seek_read error at 0x{off:x}: {e}"))?;
        if n == 0 {
            return Err(format!("unexpected EOF in HDF5 file at 0x{off:x} (wanted {} B, read {done} B)", buf.len()));
        }
        done += n;
    }
    Ok(())
}

#[cfg(any(unix, windows))]
impl Hdf5Source for File {
    fn len(&self) -> u64 {
        self.metadata().map(|m| m.len()).unwrap_or(0)
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        if buf.is_empty() {
            return Ok(());
        }
        file_read_exact_at(self, offset, buf)
    }
}

/// File-backed [`Hdf5Source`] with cached file length and portable positional I/O.
///
/// Uses lock-free `pread` on Unix and `seek_read` on Windows for concurrent multi-threaded reads,
/// falling back to a `Mutex<File>` seek+read on other targets.
pub struct FileHdf5Source {
    #[cfg(any(unix, windows))]
    file: File,
    #[cfg(not(any(unix, windows)))]
    file: Mutex<File>,
    len: u64,
}

impl FileHdf5Source {
    /// Opens an existing file read-only as a random-access HDF5 source.
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open HDF5 file '{}': {e}", path.display()))?;
        Self::from_file(file)
    }

    /// Wraps an already-opened [`File`] and caches its byte length from filesystem metadata.
    pub fn from_file(file: File) -> Result<Self, String> {
        let len = file.metadata().map_err(|e| format!("stat HDF5 file: {e}"))?.len();
        #[cfg(any(unix, windows))]
        {
            Ok(Self { file, len })
        }
        #[cfg(not(any(unix, windows)))]
        {
            Ok(Self { file: Mutex::new(file), len })
        }
    }
}

impl Hdf5Source for FileHdf5Source {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
        if buf.is_empty() {
            return Ok(());
        }
        let end =
            offset.checked_add(buf.len() as u64).ok_or_else(|| format!("HDF5 offset overflow at 0x{offset:x}"))?;
        if end > self.len {
            return Err(format!("HDF5 out-of-bounds read at 0x{offset:x} + {} (len {})", buf.len(), self.len));
        }
        #[cfg(any(unix, windows))]
        {
            file_read_exact_at(&self.file, offset, buf)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let mut guard = self.file.lock().map_err(|_| "HDF5 file mutex poisoned".to_string())?;
            guard.seek(SeekFrom::Start(offset)).map_err(|e| format!("HDF5 file seek error at 0x{offset:x}: {e}"))?;
            guard.read_exact(buf).map_err(|e| format!("HDF5 file read error at 0x{offset:x}: {e}"))
        }
    }
}

/// Single leaf record from an HDF5 chunk B-tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkEntry {
    /// Element-coordinate origin of this chunk along each dataset axis (length = dataset rank).
    pub coords: Vec<u64>,
    /// File address of the stored (possibly compressed/shuffled) chunk payload.
    pub addr: u64,
    /// Stored byte length on disk.
    pub nbytes: u32,
    /// HDF5 filter mask (bit `i` set skips filter `i` in the dataset's filter pipeline).
    pub filter_mask: u32,
}

#[derive(Clone, Debug)]
enum IndexedLayout {
    Compact { data: Vec<u8> },
    Contiguous { addr: u64, size: u64 },
    Chunked { chunks: Vec<ChunkEntry> },
}

/// Parsed metadata and chunk-location index for a single HDF5 dataset.
///
/// Building this index walks only the dataset's object header and chunk B-tree nodes (~32 B per
/// chunk), never reading chunk payloads. Subsequent random-access slice reads perform `O(log C)`
/// lookup and decompress only the chunks overlapping the requested range.
#[derive(Clone, Debug)]
pub struct DatasetChunkIndex {
    path: String,
    dtype: DType,
    dims: Vec<u64>,
    chunk_dims: Vec<u64>,
    attrs: BTreeMap<String, AttrValue>,
    layout: IndexedLayout,
    filters: Vec<FilterSpec>,
}

/// Convenience alias for [`DatasetChunkIndex`].
pub type DatasetIndex = DatasetChunkIndex;

impl DatasetChunkIndex {
    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Chunk dimensions for chunked datasets, or empty for compact/contiguous layouts.
    pub fn chunk_dims(&self) -> &[u64] {
        &self.chunk_dims
    }

    pub fn attrs(&self) -> &BTreeMap<String, AttrValue> {
        &self.attrs
    }

    pub fn is_chunked(&self) -> bool {
        matches!(self.layout, IndexedLayout::Chunked { .. })
    }

    /// Number of allocated chunks in the B-tree (0 for contiguous/compact datasets).
    pub fn chunk_count(&self) -> usize {
        match &self.layout {
            IndexedLayout::Chunked { chunks } => chunks.len(),
            _ => 0,
        }
    }

    /// Sorted chunk table (`coords` ascending lexicographically).
    pub fn chunks(&self) -> &[ChunkEntry] {
        match &self.layout {
            IndexedLayout::Chunked { chunks } => chunks.as_slice(),
            _ => &[],
        }
    }

    /// Length along the leading axis (`dims[0]`), or 0 for scalar/empty datasets.
    pub fn row_count(&self) -> u64 {
        self.dims.first().copied().unwrap_or(0)
    }

    /// Number of elements in one leading-axis row (`product(dims[1..])`).
    pub fn row_elems(&self) -> usize {
        if self.dims.len() <= 1 { 1 } else { self.dims[1..].iter().map(|&d| d as usize).product() }
    }

    /// Byte size of one leading-axis row (`row_elems() * dtype.byte_size()`).
    pub fn row_bytes(&self) -> usize {
        self.row_elems() * self.dtype.byte_size()
    }

    /// Total uncompressed byte size of the entire dataset.
    pub fn total_bytes(&self) -> usize {
        let n_elems: usize = if self.dims.is_empty() { 1 } else { self.dims.iter().map(|&d| d as usize).product() };
        n_elems * self.dtype.byte_size()
    }

    fn chunk_nbytes(&self) -> usize {
        let elems: usize = self.chunk_dims.iter().map(|&c| c as usize).product();
        elems * self.dtype.byte_size()
    }
}

/// Seekable, chunk-indexed HDF5 reader over any [`Hdf5Source`].
///
/// Unlike [`Hdf5Reader`], this reader never loads the full file into memory: it parses metadata
/// on demand via positional reads and supports reading individual chunks or leading-axis slices
/// from multi-GB `.ompr` and `.vtkhdf` files.
pub struct Hdf5RandomAccessReader<S: Hdf5Source> {
    source: S,
    sizeof_addr: usize,
    sizeof_size: usize,
    group_leaf_k: usize,
    group_int_k: usize,
    chunk_btree_k: usize,
    base_addr: u64,
    root_obj_hdr: u64,
    root_symtab: Option<(u64, u64)>,
}

impl Hdf5RandomAccessReader<FileHdf5Source> {
    /// Opens an HDF5 file directly from disk without reading the whole file into RAM.
    pub fn open_file(path: &Path) -> Result<Self, String> {
        let src = FileHdf5Source::open(path)?;
        Self::open(src)
    }
}

impl<S: Hdf5Source> Hdf5RandomAccessReader<S> {
    /// Opens an HDF5 container from `source` and parses its Superblock (v0 or v1).
    pub fn open(source: S) -> Result<Self, String> {
        let total_len = source.len();
        if total_len == 0 {
            return Err("empty HDF5 file (0 bytes)".into());
        }
        let probe_len = (total_len.min(128)) as usize;
        let mut hdr = vec![0u8; probe_len];
        source.read_exact_at(0, &mut hdr)?;

        if probe_len < HDF5_SIGNATURE.len() {
            if HDF5_SIGNATURE.starts_with(&hdr) {
                return Err(format!("truncated HDF5 file ({total_len} bytes; incomplete 8-byte signature)"));
            }
            return Err(format!("not a valid HDF5 file ({total_len} bytes, missing signature)"));
        }
        if !hdr.starts_with(&HDF5_SIGNATURE) {
            return Err("not a valid HDF5 file (missing signature)".into());
        }
        if total_len < 96 {
            return Err(format!("truncated HDF5 file ({total_len} bytes; superblock requires at least 96 bytes)"));
        }
        let sb_ver = hdr[8];
        if sb_ver > 1 {
            return Err(format!("unsupported HDF5 superblock version {sb_ver} (expected 0 or 1)"));
        }
        let sizeof_addr = hdr[13] as usize;
        let sizeof_size = hdr[14] as usize;
        if sizeof_addr != 8 || sizeof_size != 8 {
            return Err(format!(
                "unsupported HDF5 offset/length sizes ({sizeof_addr}, {sizeof_size}); expected (8, 8)"
            ));
        }
        let group_leaf_k = u16::from_le_bytes([hdr[16], hdr[17]]) as usize;
        let group_int_k = u16::from_le_bytes([hdr[18], hdr[19]]) as usize;
        let mut cursor = 24usize;
        let mut chunk_btree_k = CHUNK_BTREE_K;
        if sb_ver == 1 {
            chunk_btree_k = u16::from_le_bytes([hdr[24], hdr[25]]) as usize;
            cursor = 28;
        }
        let base_addr = read_u64(&hdr, cursor)?;
        let eof_addr = read_u64(&hdr, cursor + 16)?;
        if eof_addr > total_len {
            return Err(format!("truncated HDF5 file (EOF {eof_addr} > source {total_len})"));
        }
        let sym_off = cursor + 32;
        if sym_off + 40 > hdr.len() {
            return Err("truncated HDF5 root symbol table entry".into());
        }
        let root_obj_hdr = read_u64(&hdr, sym_off + 8)?;
        let cache_type = read_u32(&hdr, sym_off + 16)?;
        let root_symtab =
            if cache_type == 1 { Some((read_u64(&hdr, sym_off + 24)?, read_u64(&hdr, sym_off + 32)?)) } else { None };
        Ok(Self {
            source,
            sizeof_addr,
            sizeof_size,
            group_leaf_k: group_leaf_k.max(1),
            group_int_k: group_int_k.max(1),
            chunk_btree_k: chunk_btree_k.max(1),
            base_addr,
            root_obj_hdr,
            root_symtab,
        })
    }

    /// Borrows the underlying [`Hdf5Source`].
    pub fn source(&self) -> &S {
        &self.source
    }

    fn read_bytes(&self, addr: u64, len: usize) -> Result<Vec<u8>, String> {
        let rel = addr.checked_sub(self.base_addr).ok_or("HDF5 address below base_addr")?;
        let end = rel.checked_add(len as u64).ok_or("HDF5 offset overflow")?;
        if end > self.source.len() {
            return Err(format!("HDF5 out-of-bounds read at 0x{addr:x} + {len} (len {})", self.source.len()));
        }
        let mut buf = vec![0u8; len];
        if len > 0 {
            self.source.read_exact_at(rel, &mut buf)?;
        }
        Ok(buf)
    }

    fn decode_object_header(&self, obj_addr: u64) -> Result<ParsedHeader, String> {
        let prefix = self.read_bytes(obj_addr, 16)?;
        let ver = prefix[0];
        if ver != 1 {
            return Err(format!("unsupported HDF5 object header version {ver} at 0x{obj_addr:x}"));
        }
        let n_msgs = u16::from_le_bytes([prefix[2], prefix[3]]) as usize;
        let chunk0_size = read_u32(&prefix, 8)? as usize;

        let mut parsed = ParsedHeader {
            dataspace: None,
            datatype: None,
            layout: None,
            filters: Vec::new(),
            symbol_table: None,
            attrs: BTreeMap::new(),
            skipped_attrs: Vec::new(),
        };

        let mut blocks: Vec<Vec<u8>> = vec![self.read_bytes(obj_addr + 16, chunk0_size)?];
        let mut bi = 0usize;
        let mut seen = 0usize;
        while bi < blocks.len() && seen < n_msgs {
            let blk = blocks[bi].clone();
            bi += 1;
            let mut pos = 0usize;
            while pos + 8 <= blk.len() && seen < n_msgs {
                let mtype = u16::from_le_bytes([blk[pos], blk[pos + 1]]);
                let msize = u16::from_le_bytes([blk[pos + 2], blk[pos + 3]]) as usize;
                pos += 8;
                if pos + msize > blk.len() {
                    return Err("truncated HDF5 object header message".into());
                }
                let payload = &blk[pos..pos + msize];
                pos += round_up_8(msize);
                seen += 1;
                match mtype {
                    0x0000 => {} // NIL
                    MSG_DATASPACE => parsed.dataspace = Some(decode_dataspace(payload)?),
                    MSG_DATATYPE => parsed.datatype = Some(DType::decode(payload)?),
                    MSG_DATA_LAYOUT => parsed.layout = Some(decode_layout(payload)?),
                    MSG_FILTER_PIPELINE => parsed.filters = decode_filter_pipeline(payload)?,
                    MSG_ATTRIBUTE => match decode_attribute(payload, &|a, n| self.read_bytes(a, n)) {
                        Ok((k, v)) => {
                            parsed.attrs.insert(k, v);
                        }
                        Err(e) => parsed.skipped_attrs.push(e),
                    },
                    MSG_SYMBOL_TABLE => {
                        if payload.len() >= 16 {
                            parsed.symbol_table = Some((read_u64(payload, 0)?, read_u64(payload, 8)?));
                        }
                    }
                    MSG_CONTINUE => {
                        if payload.len() >= 16 {
                            let cont_addr = read_u64(payload, 0)?;
                            let cont_len = read_u64(payload, 8)? as usize;
                            blocks.push(self.read_bytes(cont_addr, cont_len)?);
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(parsed)
    }

    fn resolve_path(&self, path: &str) -> Result<(u64, Option<(u64, u64)>), String> {
        let parts: Vec<&str> = path.trim_matches('/').split('/').filter(|s| !s.is_empty()).collect();
        let mut cur_addr = self.root_obj_hdr;
        let mut cur_sym = self.root_symtab;
        for part in parts {
            let (btree_addr, heap_addr) = match cur_sym {
                Some(s) => s,
                None => self
                    .decode_object_header(cur_addr)?
                    .symbol_table
                    .ok_or_else(|| format!("'{part}' parent is not a group"))?,
            };
            let children = self.read_group_entries(btree_addr, heap_addr)?;
            let found = children
                .into_iter()
                .find(|(n, _, _)| n == part)
                .ok_or_else(|| format!("HDF5 path '{path}' not found (missing '{part}')"))?;
            cur_addr = found.1;
            cur_sym = found.2;
        }
        Ok((cur_addr, cur_sym))
    }

    fn read_group_entries(
        &self,
        btree_addr: u64,
        heap_addr: u64,
    ) -> Result<Vec<(String, u64, Option<(u64, u64)>)>, String> {
        let heap_hdr = self.read_bytes(heap_addr, 32)?;
        if &heap_hdr[0..4] != b"HEAP" {
            return Err("invalid HDF5 local heap signature".into());
        }
        let seg_size = read_u64(&heap_hdr, 8)? as usize;
        let seg_addr = read_u64(&heap_hdr, 24)?;
        let heap_seg = self.read_bytes(seg_addr, seg_size)?;

        let mut out = Vec::new();
        self.walk_group_btree(btree_addr, &heap_seg, &mut out)?;
        Ok(out)
    }

    fn walk_group_btree(
        &self,
        node_addr: u64,
        heap_seg: &[u8],
        out: &mut Vec<(String, u64, Option<(u64, u64)>)>,
    ) -> Result<(), String> {
        let two_k = 2 * self.group_int_k;
        let node_size = 24 + two_k * (self.sizeof_size + self.sizeof_addr) + self.sizeof_size;
        let node = self.read_bytes(node_addr, node_size)?;
        if &node[0..4] != b"TREE" || node[4] != 0 {
            return Err("invalid HDF5 group B-tree node".into());
        }
        let level = node[5];
        let entries_used = u16::from_le_bytes([node[6], node[7]]) as usize;
        if entries_used > two_k {
            return Err("HDF5 group B-tree entries_used exceeds 2K".into());
        }
        for i in 0..entries_used {
            let child_off = 24 + i * (self.sizeof_size + self.sizeof_addr) + self.sizeof_size;
            let child_addr = read_u64(&node, child_off)?;
            if level == 0 {
                self.read_snod(child_addr, heap_seg, out)?;
            } else {
                self.walk_group_btree(child_addr, heap_seg, out)?;
            }
        }
        Ok(())
    }

    fn read_snod(
        &self,
        snod_addr: u64,
        heap_seg: &[u8],
        out: &mut Vec<(String, u64, Option<(u64, u64)>)>,
    ) -> Result<(), String> {
        let cap = 2 * self.group_leaf_k;
        let snod = self.read_bytes(snod_addr, 8 + cap * 40)?;
        if &snod[0..4] != b"SNOD" {
            return Err("invalid HDF5 SNOD signature".into());
        }
        let n_syms = u16::from_le_bytes([snod[6], snod[7]]) as usize;
        if n_syms > cap {
            return Err("HDF5 SNOD symbol count exceeds 2K".into());
        }
        for s in 0..n_syms {
            let e = &snod[8 + s * 40..8 + (s + 1) * 40];
            let name_off = read_u64(e, 0)? as usize;
            let obj_addr = read_u64(e, 8)?;
            let cache_type = read_u32(e, 16)?;
            let symtab = if cache_type == 1 { Some((read_u64(e, 24)?, read_u64(e, 32)?)) } else { None };
            if name_off >= heap_seg.len() {
                return Err("HDF5 local heap name offset out of bounds".into());
            }
            let tail = &heap_seg[name_off..];
            let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            let name = String::from_utf8(tail[..nul].to_vec())
                .map_err(|e| format!("invalid UTF-8 link name in HDF5 heap: {e}"))?;
            out.push((name, obj_addr, symtab));
        }
        Ok(())
    }

    fn collect_chunk_entries(
        &self,
        node_addr: u64,
        layout_ndims: usize,
        rank: usize,
        out: &mut Vec<ChunkEntry>,
    ) -> Result<(), String> {
        let two_k = 2 * self.chunk_btree_k;
        let rkey_size = 8 + self.sizeof_size * layout_ndims;
        let node_size = 24 + two_k * (rkey_size + self.sizeof_addr) + rkey_size;
        let node = self.read_bytes(node_addr, node_size)?;
        if &node[0..4] != b"TREE" || node[4] != 1 {
            return Err("invalid HDF5 chunk B-tree node".into());
        }
        let level = node[5];
        let entries_used = u16::from_le_bytes([node[6], node[7]]) as usize;
        if entries_used > two_k {
            return Err("HDF5 chunk B-tree entries_used exceeds 2K".into());
        }
        for i in 0..entries_used {
            let entry_off = 24 + i * (rkey_size + self.sizeof_addr);
            let child_addr = read_u64(&node, entry_off + rkey_size)?;
            if level > 0 {
                self.collect_chunk_entries(child_addr, layout_ndims, rank, out)?;
            } else {
                let nbytes = read_u32(&node, entry_off)?;
                let filter_mask = read_u32(&node, entry_off + 4)?;
                let mut coords = Vec::with_capacity(rank);
                for d in 0..rank {
                    coords.push(read_u64(&node, entry_off + 8 + d * 8)?);
                }
                out.push(ChunkEntry { coords, addr: child_addr, nbytes, filter_mask });
            }
        }
        Ok(())
    }

    /// Returns `true` if a group or dataset exists at `path`.
    pub fn exists(&self, path: &str) -> bool {
        self.resolve_path(path).is_ok()
    }

    /// Lists child link names inside group `path`.
    pub fn list_group(&self, path: &str) -> Result<Vec<String>, String> {
        let (addr, sym) = self.resolve_path(path)?;
        let (bt, hp) = match sym {
            Some(s) => s,
            None => self.decode_object_header(addr)?.symbol_table.ok_or_else(|| format!("'{path}' is not a group"))?,
        };
        let entries = self.read_group_entries(bt, hp)?;
        Ok(entries.into_iter().map(|(n, _, _)| n).collect())
    }

    /// Reads all attributes attached to group or dataset `path`.
    pub fn read_attrs(&self, path: &str) -> Result<BTreeMap<String, AttrValue>, String> {
        let (addr, _) = self.resolve_path(path)?;
        Ok(self.decode_object_header(addr)?.attrs)
    }

    /// Attribute messages of `path` that could not be decoded and were left out of [`Self::read_attrs`]
    /// (unsupported datatype, arrays of variable-length strings, bad global heap reference).
    pub fn skipped_attrs(&self, path: &str) -> Result<Vec<String>, String> {
        let (addr, _) = self.resolve_path(path)?;
        Ok(self.decode_object_header(addr)?.skipped_attrs)
    }

    /// Builds a lightweight [`DatasetChunkIndex`] for dataset `path` without reading payload data.
    pub fn index_dataset(&self, path: &str) -> Result<DatasetChunkIndex, String> {
        let (addr, _) = self.resolve_path(path)?;
        let hdr = self.decode_object_header(addr)?;
        let dtype = hdr.datatype.ok_or_else(|| format!("dataset '{path}' missing datatype"))?;
        let dims = hdr.dataspace.ok_or_else(|| format!("dataset '{path}' missing dataspace"))?;
        let layout = hdr.layout.ok_or_else(|| format!("dataset '{path}' missing layout"))?;

        let (chunk_dims, indexed_layout) = match layout {
            LayoutInfo::Compact { data } => (Vec::new(), IndexedLayout::Compact { data }),
            LayoutInfo::Contiguous { addr, size } => (Vec::new(), IndexedLayout::Contiguous { addr, size }),
            LayoutInfo::Chunked { btree_addr, chunk_dims } => {
                let rank = dims.len();
                if rank == 0 || chunk_dims.len() < rank {
                    return Err(format!("invalid chunk_dims on dataset '{path}'"));
                }
                let elem_chunk_dims: Vec<u64> = chunk_dims[..rank].iter().map(|&c| c as u64).collect();
                let mut chunks = Vec::new();
                if btree_addr != UNDEF_ADDR {
                    self.collect_chunk_entries(btree_addr, chunk_dims.len(), rank, &mut chunks)?;
                    chunks.sort_by(|a, b| a.coords.cmp(&b.coords));
                }
                (elem_chunk_dims, IndexedLayout::Chunked { chunks })
            }
        };

        Ok(DatasetChunkIndex {
            path: path.to_string(),
            dtype,
            dims,
            chunk_dims,
            attrs: hdr.attrs,
            layout: indexed_layout,
            filters: hdr.filters,
        })
    }

    /// Reads and decodes one chunk given its [`ChunkEntry`] from `index`.
    pub fn read_chunk_by_entry(&self, index: &DatasetChunkIndex, entry: &ChunkEntry) -> Result<Vec<u8>, String> {
        let chunk_nbytes = index.chunk_nbytes();
        let raw = self.read_bytes(entry.addr, entry.nbytes as usize)?;
        decode_chunk_filters(raw, &index.filters, entry.filter_mask, index.dtype.byte_size(), chunk_nbytes)
    }

    /// Reads and decodes the chunk rooted at element coordinates `coords`.
    ///
    /// If the chunk is not allocated in the B-tree (sparse HDF5 chunk), returns a zero-filled
    /// buffer of `chunk_nbytes`.
    pub fn read_chunk_at(&self, index: &DatasetChunkIndex, coords: &[u64]) -> Result<Vec<u8>, String> {
        let IndexedLayout::Chunked { chunks } = &index.layout else {
            return Err(format!("dataset '{}' is not chunked", index.path));
        };
        if coords.len() != index.dims.len() {
            return Err(format!(
                "dataset '{}': chunk coords rank {} != dataset rank {}",
                index.path,
                coords.len(),
                index.dims.len()
            ));
        }
        match chunks.binary_search_by(|e| e.coords.as_slice().cmp(coords)) {
            Ok(i) => self.read_chunk_by_entry(index, &chunks[i]),
            Err(_) => Ok(vec![0u8; index.chunk_nbytes()]),
        }
    }

    /// Reads raw little-endian bytes for leading-axis rows `row_range` (`0..dims[0]`).
    ///
    /// For chunked datasets, performs an `O(log C)` lookup into `index` and reads/decompresses
    /// **only** the chunks overlapping `row_range`. For contiguous datasets, issues a single
    /// positional read covering only `row_range`.
    pub fn read_rows_raw(&self, index: &DatasetChunkIndex, row_range: Range<usize>) -> Result<Vec<u8>, String> {
        if index.dims.is_empty() {
            return Err(format!("dataset '{}' is scalar; cannot slice rows", index.path));
        }
        let n_rows = index.dims[0] as usize;
        if row_range.start > row_range.end || row_range.end > n_rows {
            return Err(format!(
                "dataset '{}': row slice {}..{} out of bounds (len {n_rows})",
                index.path, row_range.start, row_range.end
            ));
        }
        let count = row_range.end - row_range.start;
        let row_bytes = index.row_bytes();
        let out_bytes = count * row_bytes;
        if out_bytes == 0 {
            return Ok(Vec::new());
        }

        match &index.layout {
            IndexedLayout::Compact { data } => {
                let start_b = row_range.start * row_bytes;
                let end_b = start_b + out_bytes;
                if end_b > data.len() {
                    return Err(format!("compact dataset '{}' shorter than expected", index.path));
                }
                Ok(data[start_b..end_b].to_vec())
            }
            IndexedLayout::Contiguous { addr, size } => {
                if *addr == UNDEF_ADDR || *size == 0 {
                    return Ok(vec![0u8; out_bytes]);
                }
                let start_b = (row_range.start as u64) * (row_bytes as u64);
                if start_b >= *size {
                    return Ok(vec![0u8; out_bytes]);
                }
                let avail = ((*size - start_b) as usize).min(out_bytes);
                let mut out = vec![0u8; out_bytes];
                let fetched = self.read_bytes(*addr + start_b, avail)?;
                out[..avail].copy_from_slice(&fetched);
                Ok(out)
            }
            IndexedLayout::Chunked { chunks } => {
                let mut out = vec![0u8; out_bytes];
                if chunks.is_empty() {
                    return Ok(out);
                }
                let c0 = index.chunk_dims[0];
                let c0_first = ((row_range.start as u64) / c0) * c0;
                let c0_last = (((row_range.end - 1) as u64) / c0) * c0;
                let start_idx = chunks.partition_point(|e| e.coords[0] < c0_first);
                let esz = index.dtype.byte_size();
                for entry in &chunks[start_idx..] {
                    if entry.coords[0] > c0_last {
                        break;
                    }
                    let chunk = self.read_chunk_by_entry(index, entry)?;
                    scatter_chunk_rows_window(
                        &chunk,
                        &index.dims,
                        &index.chunk_dims,
                        &entry.coords,
                        esz,
                        row_range.start..row_range.end,
                        &mut out,
                    );
                }
                Ok(out)
            }
        }
    }

    /// Reads leading-axis slice `row_range` from a floating-point dataset as `Vec<f64>`.
    pub fn read_f64_slice(&self, index: &DatasetChunkIndex, row_range: Range<usize>) -> Result<Vec<f64>, String> {
        let raw = self.read_rows_raw(index, row_range)?;
        match index.dtype {
            DType::F64 => Ok(raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()),
            dt => Err(format!("dataset '{}' is not floating-point ({dt:?})", index.path)),
        }
    }

    /// Reads leading-axis slice `row_range` from a floating-point dataset as `Vec<f32>`.
    pub fn read_f32_slice(&self, index: &DatasetChunkIndex, row_range: Range<usize>) -> Result<Vec<f32>, String> {
        let raw = self.read_rows_raw(index, row_range)?;
        match index.dtype {
            DType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::F64 => Ok(raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect()),
            dt => Err(format!("dataset '{}' is not floating-point ({dt:?})", index.path)),
        }
    }

    /// Reads leading-axis slice `row_range` from a `U8` byte dataset.
    pub fn read_u8_slice(&self, index: &DatasetChunkIndex, row_range: Range<usize>) -> Result<Vec<u8>, String> {
        if index.dtype != DType::U8 {
            return Err(format!("dataset '{}' is not u8 byte array ({:?})", index.path, index.dtype));
        }
        self.read_rows_raw(index, row_range)
    }

    /// Reads leading-axis slice `row_range` from a signed integer dataset as `Vec<i64>`.
    pub fn read_i64_slice(&self, index: &DatasetChunkIndex, row_range: Range<usize>) -> Result<Vec<i64>, String> {
        let raw = self.read_rows_raw(index, row_range)?;
        match index.dtype {
            DType::I64 => Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::I32 => Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            dt => Err(format!("dataset '{}' is not signed integer ({dt:?})", index.path)),
        }
    }

    /// Reads leading-axis slice `row_range` from an unsigned integer dataset as `Vec<u64>`.
    pub fn read_u64_slice(&self, index: &DatasetChunkIndex, row_range: Range<usize>) -> Result<Vec<u64>, String> {
        let raw = self.read_rows_raw(index, row_range)?;
        match index.dtype {
            DType::U64 => Ok(raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::U32 => Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64).collect()),
            dt => Err(format!("dataset '{}' is not unsigned integer ({dt:?})", index.path)),
        }
    }

    /// Reads a complete dataset (intended for small metadata or scalar datasets).
    pub fn read_dataset_raw(
        &self,
        path: &str,
    ) -> Result<(DType, Vec<u64>, Vec<u8>, BTreeMap<String, AttrValue>), String> {
        let index = self.index_dataset(path)?;
        let total_bytes = index.total_bytes();
        if total_bytes == 0 {
            return Ok((index.dtype, index.dims, Vec::new(), index.attrs));
        }
        let raw = if index.dims.is_empty() {
            match &index.layout {
                IndexedLayout::Compact { data } => {
                    if data.len() < total_bytes {
                        return Err(format!("compact dataset '{path}' shorter than expected"));
                    }
                    data[..total_bytes].to_vec()
                }
                IndexedLayout::Contiguous { addr, size } => {
                    if *addr == UNDEF_ADDR || *size == 0 {
                        vec![0u8; total_bytes]
                    } else {
                        let take = (*size as usize).min(total_bytes);
                        let mut v = vec![0u8; total_bytes];
                        let fetched = self.read_bytes(*addr, take)?;
                        v[..take].copy_from_slice(&fetched);
                        v
                    }
                }
                IndexedLayout::Chunked { .. } => {
                    return Err(format!("scalar dataset '{path}' cannot be chunked"));
                }
            }
        } else {
            self.read_rows_raw(&index, 0..(index.dims[0] as usize))?
        };
        Ok((index.dtype, index.dims, raw, index.attrs))
    }

    pub fn read_f64_vec(&self, path: &str) -> Result<Vec<f64>, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::F64 => Ok(raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()),
            _ => Err(format!("dataset '{path}' is not floating-point ({dt:?})")),
        }
    }

    pub fn read_f32_vec(&self, path: &str) -> Result<Vec<f32>, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::F32 => Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::F64 => Ok(raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect()),
            _ => Err(format!("dataset '{path}' is not floating-point ({dt:?})")),
        }
    }

    pub fn read_i64_vec(&self, path: &str) -> Result<Vec<i64>, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::I64 => Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::I32 => Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()),
            _ => Err(format!("dataset '{path}' is not signed integer ({dt:?})")),
        }
    }

    pub fn read_u64_vec(&self, path: &str) -> Result<Vec<u64>, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::U64 => Ok(raw.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()),
            DType::U32 => Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap()) as u64).collect()),
            _ => Err(format!("dataset '{path}' is not unsigned integer ({dt:?})")),
        }
    }

    pub fn read_u8_vec(&self, path: &str) -> Result<Vec<u8>, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::U8 => Ok(raw),
            _ => Err(format!("dataset '{path}' is not u8 byte array ({dt:?})")),
        }
    }

    pub fn read_u32_scalar(&self, path: &str) -> Result<u32, String> {
        let (dt, _, raw, _) = self.read_dataset_raw(path)?;
        match dt {
            DType::U32 if raw.len() >= 4 => Ok(read_u32(&raw, 0)?),
            DType::U64 if raw.len() >= 8 => Ok(read_u64(&raw, 0)? as u32),
            DType::I64 if raw.len() >= 8 => Ok(i64::from_le_bytes(raw[..8].try_into().unwrap()) as u32),
            _ => Err(format!("dataset '{path}' is not a u32 scalar ({dt:?})")),
        }
    }
}

fn decode_chunk_filters(
    mut buf: Vec<u8>,
    filters: &[FilterSpec],
    filter_mask: u32,
    esz: usize,
    chunk_nbytes: usize,
) -> Result<Vec<u8>, String> {
    for (fi, flt) in filters.iter().enumerate().rev() {
        if (filter_mask & (1u32 << fi)) != 0 {
            continue;
        }
        match flt.id {
            FILTER_DEFLATE => {
                let mut dec = ZlibDecoder::new(buf.as_slice());
                let mut plain = Vec::with_capacity(chunk_nbytes);
                dec.read_to_end(&mut plain).map_err(|e| format!("HDF5 zlib decode failed: {e}"))?;
                buf = plain;
            }
            FILTER_SHUFFLE => {
                let width = flt.cd_values.first().copied().unwrap_or(esz as u32) as usize;
                buf = unshuffle_bytes(&buf, width);
            }
            other => {
                return Err(format!("unsupported HDF5 chunk filter ID {other}"));
            }
        }
    }
    if buf.len() < chunk_nbytes {
        buf.resize(chunk_nbytes, 0);
    } else if buf.len() > chunk_nbytes {
        buf.truncate(chunk_nbytes);
    }
    Ok(buf)
}

fn scatter_chunk_rows_window(
    src: &[u8],
    dims: &[u64],
    chunk_dims: &[u64],
    starts: &[u64],
    esz: usize,
    row_range: Range<usize>,
    out: &mut [u8],
) {
    let rank = dims.len();
    let s0 = starts[0] as usize;
    let c0 = chunk_dims[0] as usize;
    let d0 = dims[0] as usize;
    let g0_lo = s0.max(row_range.start);
    let g0_hi = s0.saturating_add(c0).min(d0).min(row_range.end);
    if g0_lo >= g0_hi {
        return;
    }
    let c0_off = g0_lo - s0;
    let o0_off = g0_lo - row_range.start;
    let n0 = g0_hi - g0_lo;

    if rank == 1 {
        out[o0_off * esz..(o0_off + n0) * esz].copy_from_slice(&src[c0_off * esz..(c0_off + n0) * esz]);
        return;
    }
    if chunk_dims[1..] == dims[1..] {
        let trailing: usize = dims[1..].iter().map(|&d| d as usize).product();
        let row_bytes = trailing * esz;
        out[o0_off * row_bytes..(o0_off + n0) * row_bytes]
            .copy_from_slice(&src[c0_off * row_bytes..(c0_off + n0) * row_bytes]);
        return;
    }

    // General N-D scatter for sub-chunking on trailing axes.
    let mut dst_strides = vec![esz; rank];
    let mut src_strides = vec![esz; rank];
    for d in (0..rank - 1).rev() {
        dst_strides[d] = dst_strides[d + 1] * dims[d + 1] as usize;
        src_strides[d] = src_strides[d + 1] * chunk_dims[d + 1] as usize;
    }
    let starts_u: Vec<usize> = starts.iter().map(|&v| v as usize).collect();
    let valid: Vec<usize> =
        (0..rank).map(|d| (dims[d] as usize).saturating_sub(starts_u[d]).min(chunk_dims[d] as usize)).collect();
    if valid[1..].contains(&0) {
        return;
    }
    let inner_bytes = valid[rank - 1] * esz;
    let trailing_outer: usize = valid[1..rank - 1].iter().product();
    let mut idx = vec![0usize; rank.saturating_sub(2)];
    for r0 in 0..n0 {
        idx.fill(0);
        for _ in 0..trailing_outer {
            let mut d_off = (o0_off + r0) * dst_strides[0] + starts_u[rank - 1] * esz;
            let mut s_off = (c0_off + r0) * src_strides[0];
            for (k, &v) in idx.iter().enumerate() {
                let d = k + 1;
                d_off += (starts_u[d] + v) * dst_strides[d];
                s_off += v * src_strides[d];
            }
            out[d_off..d_off + inner_bytes].copy_from_slice(&src[s_off..s_off + inner_bytes]);
            for k in (0..idx.len()).rev() {
                idx[k] += 1;
                if idx[k] < valid[k + 1] {
                    break;
                }
                idx[k] = 0;
            }
        }
    }
}

fn scatter_chunk_bytes(src: &[u8], dims: &[u64], chunk_dims: &[u64], starts: &[u64], esz: usize, out: &mut [u8]) {
    let rank = dims.len();
    if rank == 1 {
        let s0 = starts[0] as usize;
        if s0 >= dims[0] as usize {
            return;
        }
        let valid = (dims[0] as usize - s0).min(chunk_dims[0] as usize);
        out[s0 * esz..(s0 + valid) * esz].copy_from_slice(&src[..valid * esz]);
        return;
    }
    if rank == 2 && chunk_dims[1] == dims[1] {
        let cols = dims[1] as usize;
        let sr = starts[0] as usize;
        if sr >= dims[0] as usize {
            return;
        }
        let valid_r = (dims[0] as usize - sr).min(chunk_dims[0] as usize);
        let row_bytes = cols * esz;
        out[sr * row_bytes..(sr + valid_r) * row_bytes].copy_from_slice(&src[..valid_r * row_bytes]);
        return;
    }
    let mut dst_strides = vec![esz; rank];
    let mut src_strides = vec![esz; rank];
    for d in (0..rank - 1).rev() {
        dst_strides[d] = dst_strides[d + 1] * dims[d + 1] as usize;
        src_strides[d] = src_strides[d + 1] * chunk_dims[d + 1] as usize;
    }
    let starts_u: Vec<usize> = starts.iter().map(|&v| v as usize).collect();
    let valid: Vec<usize> =
        (0..rank).map(|d| (dims[d] as usize).saturating_sub(starts_u[d]).min(chunk_dims[d] as usize)).collect();
    if valid.contains(&0) {
        return;
    }
    let inner_bytes = valid[rank - 1] * esz;
    let outer_count: usize = valid[..rank - 1].iter().product();
    let mut idx = vec![0usize; rank - 1];
    for _ in 0..outer_count {
        let mut d_off = starts_u[rank - 1] * esz;
        let mut s_off = 0usize;
        for d in 0..rank - 1 {
            d_off += (starts_u[d] + idx[d]) * dst_strides[d];
            s_off += idx[d] * src_strides[d];
        }
        out[d_off..d_off + inner_bytes].copy_from_slice(&src[s_off..s_off + inner_bytes]);
        for d in (0..rank - 1).rev() {
            idx[d] += 1;
            if idx[d] < valid[d] {
                break;
            }
            idx[d] = 0;
        }
    }
}

fn read_u32(b: &[u8], off: usize) -> Result<u32, String> {
    if off + 4 > b.len() {
        return Err("truncated u32 in HDF5 metadata".into());
    }
    Ok(u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]]))
}

fn read_u64(b: &[u8], off: usize) -> Result<u64, String> {
    if off + 8 > b.len() {
        return Err("truncated u64 in HDF5 metadata".into());
    }
    Ok(u64::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3], b[off + 4], b[off + 5], b[off + 6], b[off + 7]]))
}

fn decode_dataspace(raw: &[u8]) -> Result<Vec<u64>, String> {
    if raw.len() < 4 {
        return Err("truncated HDF5 dataspace message".into());
    }
    let ver = raw[0];
    let rank = raw[1] as usize;
    let hdr_len = match ver {
        1 => 8,
        2 => 4,
        _ => return Err(format!("unsupported HDF5 dataspace version {ver}")),
    };
    if raw.len() < hdr_len + rank * 8 {
        return Err("truncated HDF5 dataspace dimensions".into());
    }
    let mut dims = Vec::with_capacity(rank);
    for i in 0..rank {
        dims.push(read_u64(raw, hdr_len + i * 8)?);
    }
    Ok(dims)
}

fn decode_layout(raw: &[u8]) -> Result<LayoutInfo, String> {
    if raw.len() < 2 {
        return Err("truncated HDF5 layout message".into());
    }
    let ver = raw[0];
    if ver != 3 {
        return Err(format!("unsupported HDF5 data layout version {ver} (expected 3)"));
    }
    match raw[1] {
        0 => {
            let sz = u16::from_le_bytes([raw[2], raw[3]]) as usize;
            if raw.len() < 4 + sz {
                return Err("truncated compact layout data".into());
            }
            Ok(LayoutInfo::Compact { data: raw[4..4 + sz].to_vec() })
        }
        1 => Ok(LayoutInfo::Contiguous { addr: read_u64(raw, 2)?, size: read_u64(raw, 10)? }),
        2 => {
            let ndims = raw[2] as usize;
            let btree_addr = read_u64(raw, 3)?;
            let mut chunk_dims = Vec::with_capacity(ndims);
            for i in 0..ndims {
                chunk_dims.push(read_u32(raw, 11 + i * 4)?);
            }
            Ok(LayoutInfo::Chunked { btree_addr, chunk_dims })
        }
        c => Err(format!("unsupported HDF5 layout class {c}")),
    }
}

fn decode_filter_pipeline(raw: &[u8]) -> Result<Vec<FilterSpec>, String> {
    if raw.len() < 2 {
        return Err("truncated HDF5 filter pipeline message".into());
    }
    let ver = raw[0];
    let n_filters = raw[1] as usize;
    let mut pos = match ver {
        1 => 8,
        2 => 2,
        _ => return Err(format!("unsupported HDF5 filter pipeline version {ver}")),
    };
    let mut out = Vec::with_capacity(n_filters);
    for _ in 0..n_filters {
        if pos + 4 > raw.len() {
            return Err("truncated HDF5 filter entry".into());
        }
        let id = u16::from_le_bytes([raw[pos], raw[pos + 1]]);
        let (name_len, cd_nelmts, hdr_bytes) = if ver == 1 {
            if pos + 8 > raw.len() {
                return Err("truncated HDF5 v1 filter header".into());
            }
            (
                u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as usize,
                u16::from_le_bytes([raw[pos + 6], raw[pos + 7]]) as usize,
                8,
            )
        } else {
            let name_len = if id >= 256 { u16::from_le_bytes([raw[pos + 2], raw[pos + 3]]) as usize } else { 0 };
            let off = if id >= 256 { 4 } else { 2 };
            if pos + off + 4 > raw.len() {
                return Err("truncated HDF5 v2 filter header".into());
            }
            (name_len, u16::from_le_bytes([raw[pos + off + 2], raw[pos + off + 3]]) as usize, off + 4)
        };
        pos += hdr_bytes;
        pos += if ver == 1 { round_up_8(name_len) } else { name_len };
        let mut cd_values = Vec::with_capacity(cd_nelmts);
        for c in 0..cd_nelmts {
            cd_values.push(read_u32(raw, pos + c * 4)?);
        }
        pos += cd_nelmts * 4;
        if ver == 1 && cd_nelmts % 2 == 1 {
            pos += 4;
        }
        out.push(FilterSpec { id, cd_values });
    }
    Ok(out)
}

/// Reads the data of one global heap object (HDF5 file format specification, "Global Heap").
///
/// A collection starts with the signature `GCOL`, a version byte (1), three reserved bytes and the collection size
/// (8 bytes, includes this 16-byte header). It holds objects `index (u16) | reference count (u16) | reserved (u32) |
/// size (u64) | data padded to a multiple of 8`. Index 0 marks the free space at the end of the collection.
/// `read(addr, len)` returns file bytes at the (base-relative) address.
fn global_heap_object(
    read: &dyn Fn(u64, usize) -> Result<Vec<u8>, String>,
    addr: u64,
    index: u32,
) -> Result<Vec<u8>, String> {
    let head = read(addr, 16)?;
    if &head[..4] != b"GCOL" || head[4] != 1 {
        return Err(format!("bad HDF5 global heap collection at 0x{addr:x}"));
    }
    let total = u64::from_le_bytes(head[8..16].try_into().unwrap()) as usize;
    if total < 16 {
        return Err(format!("bad HDF5 global heap collection size at 0x{addr:x}"));
    }
    let coll = read(addr, total)?;
    let mut pos = 16usize;
    while pos + 16 <= coll.len() {
        let idx = u16::from_le_bytes([coll[pos], coll[pos + 1]]) as u32;
        if idx == 0 {
            break;
        }
        let size = u64::from_le_bytes(coll[pos + 8..pos + 16].try_into().unwrap()) as usize;
        let start = pos + 16;
        let end = start.checked_add(size).filter(|&e| e <= coll.len()).ok_or("truncated HDF5 global heap object")?;
        if idx == index {
            return Ok(coll[start..end].to_vec());
        }
        pos = start.checked_add(round_up_8(size)).ok_or("HDF5 global heap overflow")?;
    }
    Err(format!("HDF5 global heap object {index} not found in collection at 0x{addr:x}"))
}

/// Value of a scalar variable-length string attribute (datatype class 9, kind 1 in bits 0-3 of the first class bit
/// field). The element is `sequence length (u32) | global heap collection address (8 bytes) | object index (u32)`.
/// Arrays of strings and variable-length sequences of other types are not supported.
fn decode_vlen_string_attr(
    dt_raw: &[u8],
    n_elems: usize,
    val_bytes: &[u8],
    read: &dyn Fn(u64, usize) -> Result<Vec<u8>, String>,
) -> Result<AttrValue, String> {
    if dt_raw[1] & 0x0F != 1 {
        return Err("unsupported HDF5 variable-length sequence datatype (only strings are supported)".into());
    }
    if n_elems != 1 {
        return Err("arrays of variable-length HDF5 strings are unsupported".into());
    }
    if val_bytes.len() < 16 {
        return Err("truncated HDF5 variable-length string reference".into());
    }
    let seq_len = u32::from_le_bytes(val_bytes[0..4].try_into().unwrap()) as usize;
    let addr = u64::from_le_bytes(val_bytes[4..12].try_into().unwrap());
    let index = u32::from_le_bytes(val_bytes[12..16].try_into().unwrap());
    if seq_len == 0 || addr == 0 || addr == u64::MAX {
        return Ok(AttrValue::Str(String::new()));
    }
    let obj = global_heap_object(read, addr, index)?;
    let take = seq_len.min(obj.len());
    let end = obj[..take].iter().position(|&b| b == 0).unwrap_or(take);
    Ok(AttrValue::Str(String::from_utf8_lossy(&obj[..end]).into_owned()))
}

/// Decodes one attribute message. `read(addr, len)` gives access to file bytes (base-relative addresses) so that
/// variable-length string values, which are stored as references into a global heap, can be resolved.
fn decode_attribute(
    raw: &[u8],
    read: &dyn Fn(u64, usize) -> Result<Vec<u8>, String>,
) -> Result<(String, AttrValue), String> {
    if raw.len() < 8 {
        return Err("truncated HDF5 attribute message".into());
    }
    let ver = raw[0];
    let name_size = u16::from_le_bytes([raw[2], raw[3]]) as usize;
    let dtype_size = u16::from_le_bytes([raw[4], raw[5]]) as usize;
    let dspace_size = u16::from_le_bytes([raw[6], raw[7]]) as usize;
    let mut pos = match ver {
        1 => 8,
        2 => 8,
        3 => 9, // includes encoding byte
        _ => return Err(format!("unsupported HDF5 attribute version {ver}")),
    };
    if pos + name_size > raw.len() {
        return Err("truncated HDF5 attribute name".into());
    }
    let name_bytes = &raw[pos..pos + name_size];
    let nul = name_bytes.iter().position(|&b| b == 0).unwrap_or(name_bytes.len());
    let name = String::from_utf8(name_bytes[..nul].to_vec()).map_err(|e| format!("UTF-8 attr name: {e}"))?;
    pos += if ver == 1 { round_up_8(name_size) } else { name_size };
    if pos + dtype_size > raw.len() {
        return Err("truncated HDF5 attribute datatype".into());
    }
    let dt_raw = &raw[pos..pos + dtype_size];
    pos += if ver == 1 { round_up_8(dtype_size) } else { dtype_size };
    if pos + dspace_size > raw.len() {
        return Err(format!("attribute '{name}': truncated HDF5 attribute dataspace"));
    }
    let dims = decode_dataspace(&raw[pos..pos + dspace_size]).map_err(|e| format!("attribute '{name}': {e}"))?;
    pos += if ver == 1 { round_up_8(dspace_size) } else { dspace_size };

    let n_elems: usize = if dims.is_empty() { 1 } else { dims.iter().map(|&d| d as usize).product() };
    let val_bytes = &raw[pos..];
    // Datatype class 9: variable-length. Strings (how h5py stores a Python `str`) are heap references.
    if dt_raw.len() >= 8 && dt_raw[0] & 0x0F == 9 {
        let val = decode_vlen_string_attr(dt_raw, n_elems, val_bytes, read)
            .map_err(|e| format!("attribute '{name}': {e}"))?;
        return Ok((name, val));
    }
    let dtype = DType::decode(dt_raw).map_err(|e| format!("attribute '{name}': {e}"))?;
    let val = match dtype {
        DType::FixedStr { len, .. } => {
            let take = len.min(val_bytes.len());
            let sl = &val_bytes[..take];
            let end = sl.iter().position(|&b| b == 0).unwrap_or(sl.len());
            AttrValue::Str(String::from_utf8_lossy(&sl[..end]).into_owned())
        }
        DType::I64 => {
            if dims.is_empty() && val_bytes.len() >= 8 {
                AttrValue::I64(i64::from_le_bytes(val_bytes[..8].try_into().unwrap()))
            } else {
                let mut v = Vec::with_capacity(n_elems.min(val_bytes.len() / 8));
                for c in val_bytes.chunks_exact(8).take(n_elems) {
                    v.push(i64::from_le_bytes(c.try_into().unwrap()));
                }
                AttrValue::I64Array(v)
            }
        }
        DType::I32 => {
            if dims.is_empty() && val_bytes.len() >= 4 {
                AttrValue::I64(i32::from_le_bytes(val_bytes[..4].try_into().unwrap()) as i64)
            } else {
                let mut v = Vec::with_capacity(n_elems.min(val_bytes.len() / 4));
                for c in val_bytes.chunks_exact(4).take(n_elems) {
                    v.push(i32::from_le_bytes(c.try_into().unwrap()) as i64);
                }
                AttrValue::I64Array(v)
            }
        }
        DType::U64 => {
            let v = if val_bytes.len() >= 8 { read_u64(val_bytes, 0)? } else { 0 };
            AttrValue::U64(v)
        }
        DType::U32 => {
            let v = if val_bytes.len() >= 4 { read_u32(val_bytes, 0)? } else { 0 };
            AttrValue::U32(v)
        }
        DType::U8 => AttrValue::U32(val_bytes.first().copied().unwrap_or(0) as u32),
        DType::F64 => {
            let v = if val_bytes.len() >= 8 { f64::from_le_bytes(val_bytes[..8].try_into().unwrap()) } else { 0.0 };
            AttrValue::F64(v)
        }
        DType::F32 => {
            let v =
                if val_bytes.len() >= 4 { f32::from_le_bytes(val_bytes[..4].try_into().unwrap()) as f64 } else { 0.0 };
            AttrValue::F64(v)
        }
    };
    Ok((name, val))
}

// ===========================================================================
// Slice-to-LE-bytes Helpers
// ===========================================================================

fn f64_le_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i64_le_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn points_f32_le_bytes(pts: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pts.len() * 12);
    for p in pts {
        out.extend_from_slice(&p[0].to_le_bytes());
        out.extend_from_slice(&p[1].to_le_bytes());
        out.extend_from_slice(&p[2].to_le_bytes());
    }
    out
}

fn unique_child_name(raw: &str, used: &mut HashSet<String>) -> String {
    let base = sanitize_vtk_name(raw);
    if used.insert(base.clone()) {
        return base;
    }
    let mut idx = 2usize;
    loop {
        let cand = format!("{base}_{idx}");
        if used.insert(cand.clone()) {
            return cand;
        }
        idx += 1;
    }
}

// ===========================================================================
// ParaView VTKHDF 2.1 Writer (`/VTKHDF`)
// ===========================================================================

struct VtkhdfStats {
    #[allow(dead_code)]
    n_points: usize,
    n_cells: usize,
    #[allow(dead_code)]
    n_frames: usize,
    n_field_arrays: usize,
    note: String,
    warnings: Vec<String>,
}

#[derive(Default)]
struct SharedFieldLinks {
    time_addr: Option<u64>,
    channel_addrs: HashMap<usize, u64>,
}

fn write_vtkhdf_field_data_at<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    root: &str,
    res: &CaseResult,
    include_curves_spectra: bool,
    shared: Option<&SharedFieldLinks>,
) -> Result<Vec<(String, usize, bool)>, String> {
    let fd_root = format!("{root}/FieldData");
    w.ensure_group(&fd_root)?;
    let mut used = HashSet::new();
    let mut field_data: Vec<(String, usize, bool)> = Vec::new();

    let n_samples = res.sample_count();
    if n_samples > 0 {
        let tname = unique_child_name("time", &mut used);
        let dst = format!("{fd_root}/{tname}");
        let len = if let Some(addr) = shared.and_then(|s| s.time_addr) {
            w.link_dataset(&dst, addr)?;
            n_samples
        } else {
            let unit = if res.kind == crate::model::StudyKind::Static { "-" } else { "s" };
            let time = res.time_cow();
            w.write_dataset_auto(
                &dst,
                DType::F64,
                &[time.len() as u64],
                &f64_le_bytes(&time),
                &[("unit", AttrValue::Str(unit.into()))],
            )?;
            time.len()
        };
        field_data.push((tname, len, true));
    }

    for (k, ch) in res.channels.iter().enumerate() {
        let ch_len = res.channel_len(k);
        if ch_len == 0 {
            continue;
        }
        let dname = unique_child_name(&format!("{}_{}", ch.comp, ch.name), &mut used);
        let dst = format!("{fd_root}/{dname}");
        let len = if let Some(&addr) = shared.and_then(|s| s.channel_addrs.get(&k)) {
            w.link_dataset(&dst, addr)?;
            ch_len
        } else {
            let vals = res.channel_cow(k);
            w.write_dataset_auto(
                &dst,
                DType::F64,
                &[vals.len() as u64],
                &f64_le_bytes(&vals),
                &[
                    ("comp", AttrValue::Str(ch.comp.clone())),
                    ("name", AttrValue::Str(ch.name.clone())),
                    ("unit", AttrValue::Str(ch.unit.clone())),
                ],
            )?;
            vals.len()
        };
        field_data.push((dname, len, true));
    }

    for (comp, name, val, unit) in &res.metrics {
        let dname = unique_child_name(&format!("metric_{comp}_{name}"), &mut used);
        w.write_dataset_auto(
            &format!("{fd_root}/{dname}"),
            DType::F64,
            &[1],
            &val.to_le_bytes(),
            &[
                ("comp", AttrValue::Str(comp.clone())),
                ("name", AttrValue::Str(name.clone())),
                ("unit", AttrValue::Str(unit.clone())),
            ],
        )?;
        field_data.push((dname, 1, false));
    }

    if include_curves_spectra || field_data.is_empty() {
        for cv in &res.curves {
            if cv.x.is_empty() || cv.y.is_empty() {
                continue;
            }
            let xname = unique_child_name(&format!("curve_{}_{}_{}", cv.comp, cv.name, cv.x_name), &mut used);
            let yname = unique_child_name(&format!("curve_{}_{}", cv.comp, cv.name), &mut used);
            w.write_dataset_auto(
                &format!("{fd_root}/{xname}"),
                DType::F64,
                &[cv.x.len() as u64],
                &f64_le_bytes(&cv.x),
                &[("comp", AttrValue::Str(cv.comp.clone())), ("unit", AttrValue::Str(cv.x_unit.clone()))],
            )?;
            w.write_dataset_auto(
                &format!("{fd_root}/{yname}"),
                DType::F64,
                &[cv.y.len() as u64],
                &f64_le_bytes(&cv.y),
                &[("comp", AttrValue::Str(cv.comp.clone())), ("unit", AttrValue::Str(cv.unit.clone()))],
            )?;
            field_data.push((xname, cv.x.len(), false));
            field_data.push((yname, cv.y.len(), false));
        }
        for sp in &res.spectra {
            if sp.freq.is_empty() || sp.data.is_empty() {
                continue;
            }
            let fname = unique_child_name(&format!("spectrum_{}_{}_freq_Hz", sp.comp, sp.name), &mut used);
            let yname = unique_child_name(&format!("spectrum_{}_{}", sp.comp, sp.name), &mut used);
            w.write_dataset_auto(
                &format!("{fd_root}/{fname}"),
                DType::F64,
                &[sp.freq.len() as u64],
                &f64_le_bytes(&sp.freq),
                &[("unit", AttrValue::Str("Hz".into()))],
            )?;
            w.write_dataset_auto(
                &format!("{fd_root}/{yname}"),
                DType::F64,
                &[sp.data.len() as u64],
                &f64_le_bytes(&sp.data),
                &[("comp", AttrValue::Str(sp.comp.clone())), ("unit", AttrValue::Str(sp.unit.clone()))],
            )?;
            field_data.push((fname, sp.freq.len(), false));
            field_data.push((yname, sp.data.len(), false));
        }
    }
    Ok(field_data)
}

/// Writes `<steps_root>/FieldDataOffsets/<name>` (`[n_steps]` I64) and
/// `<steps_root>/FieldDataSizes/<name>` (`[n_steps, 2]` I64 storing `[n_components, n_tuples]`)
/// for every 1D dataset written under `<root>/FieldData/`.
///
/// Per the VTKHDF 2.1 specification, `FieldDataSizes/<name>` has shape `(NSteps, 2)` where
/// column 0 is component count and column 1 is tuple count. Only time-series arrays (`time` and
/// `res.channels`) with `len == n_steps` are sliced per step (offset `k`, size `[1, 1]`);
/// non-time-series arrays (metrics, curves, spectra) and non-aligned lengths reference the full
/// array at offset `0` with size `[1, len]` for every step.
fn write_field_data_steps_at<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    steps_root: &str,
    n_steps: usize,
    field_data: &[(String, usize, bool)],
) -> Result<(), String> {
    if field_data.is_empty() || n_steps == 0 {
        return Ok(());
    }
    w.ensure_group(&format!("{steps_root}/FieldDataOffsets"))?;
    w.ensure_group(&format!("{steps_root}/FieldDataSizes"))?;
    let step_offs: Vec<i64> = (0..n_steps).map(|k| k as i64).collect();
    let step_offs_raw = i64_le_bytes(&step_offs);
    let step_sizes_one: Vec<i64> = [1i64, 1i64].repeat(n_steps);
    let step_sizes_one_raw = i64_le_bytes(&step_sizes_one);
    let zero_offs: Vec<i64> = vec![0i64; n_steps];
    let zero_offs_raw = i64_le_bytes(&zero_offs);

    for (name, len, is_time_series) in field_data {
        if *is_time_series && *len == n_steps {
            w.write_dataset_auto(
                &format!("{steps_root}/FieldDataOffsets/{name}"),
                DType::I64,
                &[n_steps as u64],
                &step_offs_raw,
                &[],
            )?;
            w.write_dataset_auto(
                &format!("{steps_root}/FieldDataSizes/{name}"),
                DType::I64,
                &[n_steps as u64, 2],
                &step_sizes_one_raw,
                &[],
            )?;
        } else {
            let mut sizes = Vec::with_capacity(n_steps * 2);
            for _ in 0..n_steps {
                sizes.push(1i64);
                sizes.push(*len as i64);
            }
            let sizes_raw = i64_le_bytes(&sizes);
            w.write_dataset_auto(
                &format!("{steps_root}/FieldDataOffsets/{name}"),
                DType::I64,
                &[n_steps as u64],
                &zero_offs_raw,
                &[],
            )?;
            w.write_dataset_auto(
                &format!("{steps_root}/FieldDataSizes/{name}"),
                DType::I64,
                &[n_steps as u64, 2],
                &sizes_raw,
                &[],
            )?;
        }
    }
    Ok(())
}

fn write_empty_vtkhdf_grid_at<W: Write + Seek>(w: &mut Hdf5Writer<W>, root: &str) -> Result<(), String> {
    w.ensure_group(&format!("{root}/PointData"))?;
    w.ensure_group(&format!("{root}/CellData"))?;
    w.write_dataset_auto(&format!("{root}/NumberOfPoints"), DType::I64, &[1], &0i64.to_le_bytes(), &[])?;
    w.write_dataset_auto(&format!("{root}/NumberOfCells"), DType::I64, &[1], &0i64.to_le_bytes(), &[])?;
    w.write_dataset_auto(&format!("{root}/NumberOfConnectivityIds"), DType::I64, &[1], &0i64.to_le_bytes(), &[])?;
    w.write_dataset_auto(&format!("{root}/Points"), DType::F32, &[0, 3], &[], &[])?;
    w.write_dataset_auto(&format!("{root}/Connectivity"), DType::I64, &[0], &[], &[])?;
    w.write_dataset_auto(&format!("{root}/Offsets"), DType::I64, &[1], &0i64.to_le_bytes(), &[])?;
    w.write_dataset_auto(&format!("{root}/Types"), DType::U8, &[0], &[], &[])?;
    Ok(())
}

/// Writes a multi-frame VTKHDF 2.1 UnstructuredGrid whose point/cell count may vary across steps
/// (e.g., SPH or CFD particle clouds with emitters / outlets).
fn write_variable_steps_vtkhdf_at<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    root: &str,
    grids: &[(VtkGrid, f64)],
    field_data: &[(String, usize, bool)],
    warnings: Vec<String>,
) -> Result<VtkhdfStats, String> {
    let n_field_arrays = field_data.len();
    let n_steps = grids.len();
    let mut n_pts_per_step: Vec<i64> = Vec::with_capacity(n_steps);
    let mut n_cells_per_step: Vec<i64> = Vec::with_capacity(n_steps);
    let mut n_conn_per_step: Vec<i64> = Vec::with_capacity(n_steps);
    let mut step_values: Vec<f64> = Vec::with_capacity(n_steps);
    let mut pt_offs: Vec<i64> = Vec::with_capacity(n_steps);
    let mut cell_offs: Vec<i64> = Vec::with_capacity(n_steps);
    let mut conn_offs: Vec<i64> = Vec::with_capacity(n_steps);
    let mut part_offs: Vec<i64> = Vec::with_capacity(n_steps);

    let mut all_pts: Vec<[f32; 3]> = Vec::new();
    let mut all_conn: Vec<i64> = Vec::new();
    let mut all_offsets: Vec<i64> = Vec::new();
    let mut all_types: Vec<u8> = Vec::new();

    for (si, (g, t)) in grids.iter().enumerate() {
        let np = g.points.len();
        let nc = g.types.len();
        let ncon = g.connectivity.len();
        pt_offs.push(all_pts.len() as i64);
        cell_offs.push(all_types.len() as i64);
        conn_offs.push(all_conn.len() as i64);
        part_offs.push(si as i64);
        n_pts_per_step.push(np as i64);
        n_cells_per_step.push(nc as i64);
        n_conn_per_step.push(ncon as i64);
        step_values.push(*t);

        all_pts.extend_from_slice(&g.points);
        all_conn.extend(g.connectivity.iter().map(|&v| v as i64));
        all_offsets.push(0i64);
        all_offsets.extend(g.offsets.iter().map(|&v| v as i64));
        all_types.extend_from_slice(&g.types);
    }

    let total_pts = all_pts.len();
    let total_cells = all_types.len();
    let total_conn = all_conn.len();

    w.write_dataset_auto(
        &format!("{root}/NumberOfPoints"),
        DType::I64,
        &[n_steps as u64],
        &i64_le_bytes(&n_pts_per_step),
        &[],
    )?;
    w.write_dataset_auto(
        &format!("{root}/NumberOfCells"),
        DType::I64,
        &[n_steps as u64],
        &i64_le_bytes(&n_cells_per_step),
        &[],
    )?;
    w.write_dataset_auto(
        &format!("{root}/NumberOfConnectivityIds"),
        DType::I64,
        &[n_steps as u64],
        &i64_le_bytes(&n_conn_per_step),
        &[],
    )?;
    w.write_dataset_auto(
        &format!("{root}/Points"),
        DType::F32,
        &[total_pts as u64, 3],
        &points_f32_le_bytes(&all_pts),
        &[],
    )?;
    w.write_dataset_auto(
        &format!("{root}/Connectivity"),
        DType::I64,
        &[total_conn as u64],
        &i64_le_bytes(&all_conn),
        &[],
    )?;
    w.write_dataset_auto(
        &format!("{root}/Offsets"),
        DType::I64,
        &[all_offsets.len() as u64],
        &i64_le_bytes(&all_offsets),
        &[],
    )?;
    w.write_dataset_auto(&format!("{root}/Types"), DType::U8, &[total_cells as u64], &all_types, &[])?;

    w.ensure_group(&format!("{root}/PointData"))?;
    w.ensure_group(&format!("{root}/CellData"))?;

    let g0 = &grids[0].0;
    let mut pt_names: Vec<String> = Vec::new();
    for a0 in &g0.point_f32 {
        let nc = a0.n_comp;
        let mut combined: Vec<f32> = Vec::with_capacity(total_pts * nc);
        for (g, _) in grids {
            let np = g.points.len();
            if let Some(arr) = g.point_f32.iter().find(|a| a.name == a0.name && a.data.len() == np * nc) {
                combined.extend_from_slice(&arr.data);
            } else {
                combined.resize(combined.len() + np * nc, 0.0);
            }
        }
        let dims = if nc > 1 { vec![total_pts as u64, nc as u64] } else { vec![total_pts as u64] };
        w.write_dataset_auto(&format!("{root}/PointData/{}", a0.name), DType::F32, &dims, &f32_le_bytes(&combined), &[])?;
        pt_names.push(a0.name.clone());
    }
    for a0 in &g0.point_i32 {
        let nc = a0.n_comp;
        let mut combined: Vec<i32> = Vec::with_capacity(total_pts * nc);
        for (g, _) in grids {
            let np = g.points.len();
            if let Some(arr) = g.point_i32.iter().find(|a| a.name == a0.name && a.data.len() == np * nc) {
                combined.extend_from_slice(&arr.data);
            } else {
                combined.resize(combined.len() + np * nc, 0);
            }
        }
        let dims = if nc > 1 { vec![total_pts as u64, nc as u64] } else { vec![total_pts as u64] };
        w.write_dataset_auto(&format!("{root}/PointData/{}", a0.name), DType::I32, &dims, &i32_le_bytes(&combined), &[])?;
        pt_names.push(a0.name.clone());
    }

    let steps_root = format!("{root}/Steps");
    w.ensure_group(&steps_root)?;
    w.set_group_attr(&steps_root, "NSteps", AttrValue::I64(n_steps as i64))?;
    let ones: Vec<i64> = vec![1; n_steps];
    w.write_dataset_auto(&format!("{steps_root}/Values"), DType::F64, &[n_steps as u64], &f64_le_bytes(&step_values), &[])?;
    w.write_dataset_auto(&format!("{steps_root}/NumberOfParts"), DType::I64, &[n_steps as u64], &i64_le_bytes(&ones), &[])?;
    w.write_dataset_auto(&format!("{steps_root}/PartOffsets"), DType::I64, &[n_steps as u64], &i64_le_bytes(&part_offs), &[])?;
    w.write_dataset_auto(&format!("{steps_root}/PointOffsets"), DType::I64, &[n_steps as u64], &i64_le_bytes(&pt_offs), &[])?;
    w.write_dataset_auto(&format!("{steps_root}/CellOffsets"), DType::I64, &[n_steps as u64], &i64_le_bytes(&cell_offs), &[])?;
    w.write_dataset_auto(
        &format!("{steps_root}/ConnectivityIdOffsets"),
        DType::I64,
        &[n_steps as u64],
        &i64_le_bytes(&conn_offs),
        &[],
    )?;
    if !pt_names.is_empty() {
        w.ensure_group(&format!("{steps_root}/PointDataOffsets"))?;
        let raw = i64_le_bytes(&pt_offs);
        for name in pt_names {
            w.write_dataset_auto(&format!("{steps_root}/PointDataOffsets/{name}"), DType::I64, &[n_steps as u64], &raw, &[])?;
        }
    }
    write_field_data_steps_at(w, &steps_root, n_steps, field_data)?;

    Ok(VtkhdfStats {
        n_points: total_pts,
        n_cells: total_cells,
        n_frames: n_steps,
        n_field_arrays,
        note: format!("VTKHDF 2.1 UnstructuredGrid ({total_pts} total pts across {n_steps} variable step(s))"),
        warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn write_vtkhdf_grids_at<W, F>(
    w: &mut Hdf5Writer<W>,
    root: &str,
    frame_indices: &[usize],
    deforming_pts: bool,
    allow_variable_topology: bool,
    field_data: &[(String, usize, bool)],
    warnings: Vec<String>,
    build_frame: F,
) -> Result<VtkhdfStats, String>
where
    W: Write + Seek,
    F: Fn(usize) -> Result<(VtkGrid, f64, String), String>,
{
    let n_field_arrays = field_data.len();
    let (g0, t0, note0) = build_frame(frame_indices[0])?;
    let n_pts = g0.points.len();
    let n_cells = g0.types.len();
    let n_conn = g0.connectivity.len();
    if n_pts == 0 || n_cells == 0 {
        write_empty_vtkhdf_grid_at(w, root)?;
        return Ok(VtkhdfStats {
            n_points: 0,
            n_cells: 0,
            n_frames: 0,
            n_field_arrays,
            note: format!("VTKHDF UnstructuredGrid (0 pts, 0 cells, {n_field_arrays} FieldData array(s))"),
            warnings,
        });
    }

    if frame_indices.len() <= 1 {
        let conn_i64: Vec<i64> = g0.connectivity.iter().map(|&v| v as i64).collect();
        let mut offsets_i64 = Vec::with_capacity(n_cells + 1);
        offsets_i64.push(0i64);
        offsets_i64.extend(g0.offsets.iter().map(|&v| v as i64));
        w.write_dataset_auto(&format!("{root}/NumberOfPoints"), DType::I64, &[1], &(n_pts as i64).to_le_bytes(), &[])?;
        w.write_dataset_auto(&format!("{root}/NumberOfCells"), DType::I64, &[1], &(n_cells as i64).to_le_bytes(), &[])?;
        w.write_dataset_auto(
            &format!("{root}/NumberOfConnectivityIds"),
            DType::I64,
            &[1],
            &(n_conn as i64).to_le_bytes(),
            &[],
        )?;
        w.write_dataset_auto(&format!("{root}/Connectivity"), DType::I64, &[n_conn as u64], &i64_le_bytes(&conn_i64), &[])?;
        w.write_dataset_auto(
            &format!("{root}/Offsets"),
            DType::I64,
            &[(n_cells + 1) as u64],
            &i64_le_bytes(&offsets_i64),
            &[],
        )?;
        w.write_dataset_auto(&format!("{root}/Types"), DType::U8, &[n_cells as u64], &g0.types, &[])?;
        w.ensure_group(&format!("{root}/PointData"))?;
        w.ensure_group(&format!("{root}/CellData"))?;
        write_static_vtkhdf_arrays_at(w, root, &g0)?;
        return Ok(VtkhdfStats {
            n_points: n_pts,
            n_cells,
            n_frames: 1,
            n_field_arrays,
            note: format!("VTKHDF UnstructuredGrid ({note0})"),
            warnings,
        });
    }

    if allow_variable_topology {
        let mut all_grids: Vec<(VtkGrid, f64)> = Vec::with_capacity(frame_indices.len());
        all_grids.push((g0, t0));
        let mut varies = false;
        for &fi in &frame_indices[1..] {
            if let Ok((gk, tk, _)) = build_frame(fi)
                && !gk.points.is_empty()
                && !gk.types.is_empty()
            {
                if gk.points.len() != n_pts || gk.types.len() != n_cells {
                    varies = true;
                }
                all_grids.push((gk, tk));
            }
        }
        if varies {
            return write_variable_steps_vtkhdf_at(w, root, &all_grids, field_data, warnings);
        }
        // All frames had identical counts; fall through using cached grids
        let g0_ref = &all_grids[0].0;
        let conn_i64: Vec<i64> = g0_ref.connectivity.iter().map(|&v| v as i64).collect();
        let mut offsets_i64 = Vec::with_capacity(n_cells + 1);
        offsets_i64.push(0i64);
        offsets_i64.extend(g0_ref.offsets.iter().map(|&v| v as i64));
        w.write_dataset_auto(&format!("{root}/NumberOfPoints"), DType::I64, &[1], &(n_pts as i64).to_le_bytes(), &[])?;
        w.write_dataset_auto(&format!("{root}/NumberOfCells"), DType::I64, &[1], &(n_cells as i64).to_le_bytes(), &[])?;
        w.write_dataset_auto(
            &format!("{root}/NumberOfConnectivityIds"),
            DType::I64,
            &[1],
            &(n_conn as i64).to_le_bytes(),
            &[],
        )?;
        w.write_dataset_auto(&format!("{root}/Connectivity"), DType::I64, &[n_conn as u64], &i64_le_bytes(&conn_i64), &[])?;
        w.write_dataset_auto(
            &format!("{root}/Offsets"),
            DType::I64,
            &[(n_cells + 1) as u64],
            &i64_le_bytes(&offsets_i64),
            &[],
        )?;
        w.write_dataset_auto(&format!("{root}/Types"), DType::U8, &[n_cells as u64], &g0_ref.types, &[])?;
        w.ensure_group(&format!("{root}/PointData"))?;
        w.ensure_group(&format!("{root}/CellData"))?;
        return write_fixed_topology_steps_at(w, root, &all_grids, deforming_pts, field_data, warnings);
    }

    let conn_i64: Vec<i64> = g0.connectivity.iter().map(|&v| v as i64).collect();
    let mut offsets_i64 = Vec::with_capacity(n_cells + 1);
    offsets_i64.push(0i64);
    offsets_i64.extend(g0.offsets.iter().map(|&v| v as i64));
    w.write_dataset_auto(&format!("{root}/NumberOfPoints"), DType::I64, &[1], &(n_pts as i64).to_le_bytes(), &[])?;
    w.write_dataset_auto(&format!("{root}/NumberOfCells"), DType::I64, &[1], &(n_cells as i64).to_le_bytes(), &[])?;
    w.write_dataset_auto(
        &format!("{root}/NumberOfConnectivityIds"),
        DType::I64,
        &[1],
        &(n_conn as i64).to_le_bytes(),
        &[],
    )?;
    w.write_dataset_auto(&format!("{root}/Connectivity"), DType::I64, &[n_conn as u64], &i64_le_bytes(&conn_i64), &[])?;
    w.write_dataset_auto(
        &format!("{root}/Offsets"),
        DType::I64,
        &[(n_cells + 1) as u64],
        &i64_le_bytes(&offsets_i64),
        &[],
    )?;
    w.write_dataset_auto(&format!("{root}/Types"), DType::U8, &[n_cells as u64], &g0.types, &[])?;
    w.ensure_group(&format!("{root}/PointData"))?;
    w.ensure_group(&format!("{root}/CellData"))?;

    let n_steps = frame_indices.len();
    if !deforming_pts {
        w.write_dataset_auto(
            &format!("{root}/Points"),
            DType::F32,
            &[n_pts as u64, 3],
            &points_f32_le_bytes(&g0.points),
            &[],
        )?;
    }
    let mut pts_stream = if deforming_pts {
        Some(ChunkedRowStream::new(&format!("{root}/Points"), DType::F32, vec![(n_steps * n_pts) as u64, 3], vec![])?)
    } else {
        None
    };

    let make_dims =
        |rows: usize, nc: usize| -> Vec<u64> { if nc > 1 { vec![rows as u64, nc as u64] } else { vec![rows as u64] } };
    let mut pt_f32_streams: Vec<(String, ChunkedRowStream)> = g0
        .point_f32
        .iter()
        .filter(|a| a.data.len() == n_pts * a.n_comp)
        .map(|a| {
            let p = format!("{root}/PointData/{}", a.name);
            Ok((a.name.clone(), ChunkedRowStream::new(&p, DType::F32, make_dims(n_steps * n_pts, a.n_comp), vec![])?))
        })
        .collect::<Result<_, String>>()?;
    let mut pt_i32_streams: Vec<(String, ChunkedRowStream)> = g0
        .point_i32
        .iter()
        .filter(|a| a.data.len() == n_pts * a.n_comp)
        .map(|a| {
            let p = format!("{root}/PointData/{}", a.name);
            Ok((a.name.clone(), ChunkedRowStream::new(&p, DType::I32, make_dims(n_steps * n_pts, a.n_comp), vec![])?))
        })
        .collect::<Result<_, String>>()?;
    let mut cell_f32_streams: Vec<(String, ChunkedRowStream)> = g0
        .cell_f32
        .iter()
        .filter(|a| a.data.len() == n_cells * a.n_comp)
        .map(|a| {
            let p = format!("{root}/CellData/{}", a.name);
            Ok((a.name.clone(), ChunkedRowStream::new(&p, DType::F32, make_dims(n_steps * n_cells, a.n_comp), vec![])?))
        })
        .collect::<Result<_, String>>()?;
    let mut cell_i32_streams: Vec<(String, ChunkedRowStream)> = g0
        .cell_i32
        .iter()
        .filter(|a| a.data.len() == n_cells * a.n_comp)
        .map(|a| {
            let p = format!("{root}/CellData/{}", a.name);
            Ok((a.name.clone(), ChunkedRowStream::new(&p, DType::I32, make_dims(n_steps * n_cells, a.n_comp), vec![])?))
        })
        .collect::<Result<_, String>>()?;

    let mut push_frame = |w: &mut Hdf5Writer<W>, grid: &VtkGrid| -> Result<(), String> {
        if let Some(ps) = pts_stream.as_mut() {
            if grid.points.len() == n_pts {
                ps.push_bytes(w, &points_f32_le_bytes(&grid.points))?;
            } else {
                ps.push_bytes(w, &vec![0u8; n_pts * 12])?;
            }
        }
        for (name, st) in pt_f32_streams.iter_mut() {
            let expect = st.row_bytes * n_pts;
            if let Some(arr) = grid.point_f32.iter().find(|a| a.name == *name && a.data.len() * 4 == expect) {
                st.push_bytes(w, &f32_le_bytes(&arr.data))?;
            } else {
                st.push_bytes(w, &vec![0u8; expect])?;
            }
        }
        for (name, st) in pt_i32_streams.iter_mut() {
            let expect = st.row_bytes * n_pts;
            if let Some(arr) = grid.point_i32.iter().find(|a| a.name == *name && a.data.len() * 4 == expect) {
                st.push_bytes(w, &i32_le_bytes(&arr.data))?;
            } else {
                st.push_bytes(w, &vec![0u8; expect])?;
            }
        }
        for (name, st) in cell_f32_streams.iter_mut() {
            let expect = st.row_bytes * n_cells;
            if let Some(arr) = grid.cell_f32.iter().find(|a| a.name == *name && a.data.len() * 4 == expect) {
                st.push_bytes(w, &f32_le_bytes(&arr.data))?;
            } else {
                st.push_bytes(w, &vec![0u8; expect])?;
            }
        }
        for (name, st) in cell_i32_streams.iter_mut() {
            let expect = st.row_bytes * n_cells;
            if let Some(arr) = grid.cell_i32.iter().find(|a| a.name == *name && a.data.len() * 4 == expect) {
                st.push_bytes(w, &i32_le_bytes(&arr.data))?;
            } else {
                st.push_bytes(w, &vec![0u8; expect])?;
            }
        }
        Ok(())
    };

    let mut step_values = Vec::with_capacity(n_steps);
    step_values.push(t0);
    push_frame(w, &g0)?;
    for &fi in &frame_indices[1..] {
        let (gk, tk, _) = build_frame(fi)?;
        step_values.push(tk);
        push_frame(w, &gk)?;
    }

    if let Some(ps) = pts_stream {
        ps.finish(w)?;
    }
    let pt_names: Vec<String> =
        pt_f32_streams.iter().map(|(n, _)| n.clone()).chain(pt_i32_streams.iter().map(|(n, _)| n.clone())).collect();
    let cell_names: Vec<String> = cell_f32_streams
        .iter()
        .map(|(n, _)| n.clone())
        .chain(cell_i32_streams.iter().map(|(n, _)| n.clone()))
        .collect();
    for (_, st) in pt_f32_streams {
        st.finish(w)?;
    }
    for (_, st) in pt_i32_streams {
        st.finish(w)?;
    }
    for (_, st) in cell_f32_streams {
        st.finish(w)?;
    }
    for (_, st) in cell_i32_streams {
        st.finish(w)?;
    }

    write_steps_metadata_at(w, root, &step_values, n_pts, n_cells, deforming_pts, &pt_names, &cell_names, field_data)?;
    Ok(VtkhdfStats {
        n_points: n_pts,
        n_cells,
        n_frames: n_steps,
        n_field_arrays,
        note: format!("VTKHDF 2.1 UnstructuredGrid ({n_pts} pts, {n_cells} cells, {n_steps} step(s))"),
        warnings,
    })
}

fn write_fixed_topology_steps_at<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    root: &str,
    grids: &[(VtkGrid, f64)],
    deforming_pts: bool,
    field_data: &[(String, usize, bool)],
    warnings: Vec<String>,
) -> Result<VtkhdfStats, String> {
    let n_field_arrays = field_data.len();
    let g0 = &grids[0].0;
    let n_steps = grids.len();
    let n_pts = g0.points.len();
    let n_cells = g0.types.len();
    if !deforming_pts {
        w.write_dataset_auto(
            &format!("{root}/Points"),
            DType::F32,
            &[n_pts as u64, 3],
            &points_f32_le_bytes(&g0.points),
            &[],
        )?;
    }
    let mut pts_stream = if deforming_pts {
        Some(ChunkedRowStream::new(&format!("{root}/Points"), DType::F32, vec![(n_steps * n_pts) as u64, 3], vec![])?)
    } else {
        None
    };
    let make_dims =
        |rows: usize, nc: usize| -> Vec<u64> { if nc > 1 { vec![rows as u64, nc as u64] } else { vec![rows as u64] } };
    let mut pt_f32_streams: Vec<(String, ChunkedRowStream)> = g0
        .point_f32
        .iter()
        .filter(|a| a.data.len() == n_pts * a.n_comp)
        .map(|a| {
            let p = format!("{root}/PointData/{}", a.name);
            Ok((a.name.clone(), ChunkedRowStream::new(&p, DType::F32, make_dims(n_steps * n_pts, a.n_comp), vec![])?))
        })
        .collect::<Result<_, String>>()?;
    let mut pt_i32_streams: Vec<(String, ChunkedRowStream)> = g0
        .point_i32
        .iter()
        .filter(|a| a.data.len() == n_pts * a.n_comp)
        .map(|a| {
            let p = format!("{root}/PointData/{}", a.name);
            Ok((a.name.clone(), ChunkedRowStream::new(&p, DType::I32, make_dims(n_steps * n_pts, a.n_comp), vec![])?))
        })
        .collect::<Result<_, String>>()?;

    let mut step_values = Vec::with_capacity(n_steps);
    for (grid, tk) in grids {
        step_values.push(*tk);
        if let Some(ps) = pts_stream.as_mut() {
            ps.push_bytes(w, &points_f32_le_bytes(&grid.points))?;
        }
        for (name, st) in pt_f32_streams.iter_mut() {
            let expect = st.row_bytes * n_pts;
            if let Some(arr) = grid.point_f32.iter().find(|a| a.name == *name && a.data.len() * 4 == expect) {
                st.push_bytes(w, &f32_le_bytes(&arr.data))?;
            } else {
                st.push_bytes(w, &vec![0u8; expect])?;
            }
        }
        for (name, st) in pt_i32_streams.iter_mut() {
            let expect = st.row_bytes * n_pts;
            if let Some(arr) = grid.point_i32.iter().find(|a| a.name == *name && a.data.len() * 4 == expect) {
                st.push_bytes(w, &i32_le_bytes(&arr.data))?;
            } else {
                st.push_bytes(w, &vec![0u8; expect])?;
            }
        }
    }
    if let Some(ps) = pts_stream {
        ps.finish(w)?;
    }
    let pt_names: Vec<String> =
        pt_f32_streams.iter().map(|(n, _)| n.clone()).chain(pt_i32_streams.iter().map(|(n, _)| n.clone())).collect();
    for (_, st) in pt_f32_streams {
        st.finish(w)?;
    }
    for (_, st) in pt_i32_streams {
        st.finish(w)?;
    }
    write_steps_metadata_at(w, root, &step_values, n_pts, n_cells, deforming_pts, &pt_names, &[], field_data)?;
    Ok(VtkhdfStats {
        n_points: n_pts,
        n_cells,
        n_frames: n_steps,
        n_field_arrays,
        note: format!("VTKHDF 2.1 UnstructuredGrid ({n_pts} pts, {n_cells} cells, {n_steps} step(s))"),
        warnings,
    })
}

#[allow(clippy::too_many_arguments)]
fn write_steps_metadata_at<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    root: &str,
    step_values: &[f64],
    n_pts: usize,
    n_cells: usize,
    deforming_pts: bool,
    pt_names: &[String],
    cell_names: &[String],
    field_data: &[(String, usize, bool)],
) -> Result<(), String> {
    let n_steps = step_values.len();
    let steps_root = format!("{root}/Steps");
    w.ensure_group(&steps_root)?;
    w.set_group_attr(&steps_root, "NSteps", AttrValue::I64(n_steps as i64))?;
    let zeros: Vec<i64> = vec![0; n_steps];
    let ones: Vec<i64> = vec![1; n_steps];
    let pt_offs: Vec<i64> = (0..n_steps).map(|s| (s * n_pts) as i64).collect();
    let cell_offs: Vec<i64> = (0..n_steps).map(|s| (s * n_cells) as i64).collect();

    w.write_dataset_auto(&format!("{steps_root}/Values"), DType::F64, &[n_steps as u64], &f64_le_bytes(step_values), &[])?;
    w.write_dataset_auto(&format!("{steps_root}/NumberOfParts"), DType::I64, &[n_steps as u64], &i64_le_bytes(&ones), &[])?;
    w.write_dataset_auto(&format!("{steps_root}/PartOffsets"), DType::I64, &[n_steps as u64], &i64_le_bytes(&zeros), &[])?;
    w.write_dataset_auto(
        &format!("{steps_root}/PointOffsets"),
        DType::I64,
        &[n_steps as u64],
        &i64_le_bytes(if deforming_pts { &pt_offs } else { &zeros }),
        &[],
    )?;
    w.write_dataset_auto(&format!("{steps_root}/CellOffsets"), DType::I64, &[n_steps as u64], &i64_le_bytes(&zeros), &[])?;
    w.write_dataset_auto(
        &format!("{steps_root}/ConnectivityIdOffsets"),
        DType::I64,
        &[n_steps as u64],
        &i64_le_bytes(&zeros),
        &[],
    )?;

    if !pt_names.is_empty() {
        w.ensure_group(&format!("{steps_root}/PointDataOffsets"))?;
        let raw = i64_le_bytes(&pt_offs);
        for name in pt_names {
            w.write_dataset_auto(
                &format!("{steps_root}/PointDataOffsets/{name}"),
                DType::I64,
                &[n_steps as u64],
                &raw,
                &[],
            )?;
        }
    }
    if !cell_names.is_empty() {
        w.ensure_group(&format!("{steps_root}/CellDataOffsets"))?;
        let raw = i64_le_bytes(&cell_offs);
        for name in cell_names {
            w.write_dataset_auto(
                &format!("{steps_root}/CellDataOffsets/{name}"),
                DType::I64,
                &[n_steps as u64],
                &raw,
                &[],
            )?;
        }
    }
    write_field_data_steps_at(w, &steps_root, n_steps, field_data)?;
    Ok(())
}

fn write_vtkhdf_group_at<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    root: &str,
    res_opt: Option<&CaseResult>,
    opts: &VtkExtendedOptions,
    max_spatial_tuples: Option<usize>,
    include_curves_spectra: bool,
    shared: Option<&SharedFieldLinks>,
) -> Result<VtkhdfStats, String> {
    w.ensure_group(root)?;
    w.set_group_attr(root, "Version", AttrValue::I64Array(vec![2, 1]))?;
    w.set_group_attr(root, "Type", AttrValue::Str("UnstructuredGrid".into()))?;

    let Some(res) = res_opt else {
        write_empty_vtkhdf_grid_at(w, root)?;
        w.ensure_group(&format!("{root}/FieldData"))?;
        return Ok(VtkhdfStats {
            n_points: 0,
            n_cells: 0,
            n_frames: 0,
            n_field_arrays: 0,
            note: "empty VTKHDF UnstructuredGrid".into(),
            warnings: vec![],
        });
    };

    let field_data = write_vtkhdf_field_data_at(w, root, res, include_curves_spectra, shared)?;
    let n_field_arrays = field_data.len();

    let Ok(src) = resolve_vtk_source_ext(res, opts) else {
        write_empty_vtkhdf_grid_at(w, root)?;
        return Ok(VtkhdfStats {
            n_points: 0,
            n_cells: 0,
            n_frames: 0,
            n_field_arrays,
            note: format!("VTKHDF UnstructuredGrid (0 pts, 0 cells, {n_field_arrays} FieldData array(s))"),
            warnings: vec![],
        });
    };

    let warnings = collect_skipped_vtk_warnings(res, src, &opts.vtk.domain);
    let total_frames = vtk_frame_count_ext(res, src, &opts.vtk.domain, opts.mode_index);
    let mut frame_indices: Vec<usize> = if let Some(f) = opts.vtk.frame {
        vec![f.min(total_frames.saturating_sub(1))]
    } else if total_frames <= 1 {
        vec![0]
    } else {
        (0..total_frames).collect()
    };

    if let Some(budget) = max_spatial_tuples
        && frame_indices.len() > 1
        && let Ok((g0, _, _)) = build_vtk_grid_ext(res, src, Some(frame_indices[0]), &opts.vtk.domain, opts.mode_index)
    {
        let per_step = (g0.points.len() + g0.types.len()).max(1);
        let max_steps = (budget / per_step).clamp(2, 64);
        if frame_indices.len() > max_steps {
            let last = total_frames - 1;
            frame_indices = (0..max_steps).map(|k| k * last / (max_steps - 1)).collect();
            frame_indices.dedup();
        }
    }

    let deforming_pts = vtk_source_has_deforming_points(res, src, &opts.vtk.domain);
    let allow_var = src == VtkExtendedSource::Particles;
    write_vtkhdf_grids_at(w, root, &frame_indices, deforming_pts, allow_var, &field_data, warnings, |fi| {
        build_vtk_grid_ext(res, src, Some(fi), &opts.vtk.domain, opts.mode_index)
    })
}

fn write_vtkhdf_entry_at<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    root: &str,
    res: &CaseResult,
    entry: &VtkDomainEntry,
    opts: &VtkOptions,
    include_field_data: bool,
) -> Result<VtkhdfStats, String> {
    w.ensure_group(root)?;
    w.set_group_attr(root, "Version", AttrValue::I64Array(vec![2, 1]))?;
    w.set_group_attr(root, "Type", AttrValue::Str("UnstructuredGrid".into()))?;
    let field_data = if include_field_data {
        write_vtkhdf_field_data_at(w, root, res, true, None)?
    } else {
        w.ensure_group(&format!("{root}/FieldData"))?;
        vec![]
    };
    let total_frames = entry.n_frames;
    let frame_indices: Vec<usize> = if let Some(f) = opts.frame {
        vec![f.min(total_frames.saturating_sub(1))]
    } else if total_frames <= 1 {
        vec![0]
    } else {
        (0..total_frames).collect()
    };
    let deforming_pts = vtk_entry_has_deforming_points(res, entry);
    let allow_var = entry.source == VtkExtendedSource::Particles;
    write_vtkhdf_grids_at(w, root, &frame_indices, deforming_pts, allow_var, &field_data, vec![], |fi| {
        build_vtk_grid_for_entry(res, entry, Some(fi), &opts.domain, None)
    })
}

fn write_vtkhdf_group<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    res_opt: Option<&CaseResult>,
    opts: &VtkOptions,
    max_spatial_tuples: Option<usize>,
    include_curves_spectra: bool,
    shared: Option<&SharedFieldLinks>,
) -> Result<VtkhdfStats, String> {
    write_vtkhdf_group_at(
        w,
        "/VTKHDF",
        res_opt,
        &VtkExtendedOptions::from_vtk(opts.clone()),
        max_spatial_tuples,
        include_curves_spectra,
        shared,
    )
}

fn write_static_vtkhdf_arrays_at<W: Write + Seek>(w: &mut Hdf5Writer<W>, root: &str, grid: &VtkGrid) -> Result<(), String> {
    let n_pts = grid.points.len();
    let n_cells = grid.types.len();
    w.write_dataset_auto(&format!("{root}/Points"), DType::F32, &[n_pts as u64, 3], &points_f32_le_bytes(&grid.points), &[])?;
    for arr in &grid.point_f32 {
        if arr.data.len() != n_pts * arr.n_comp {
            continue;
        }
        let dims = if arr.n_comp > 1 { vec![n_pts as u64, arr.n_comp as u64] } else { vec![n_pts as u64] };
        w.write_dataset_auto(
            &format!("{root}/PointData/{}", arr.name),
            DType::F32,
            &dims,
            &f32_le_bytes(&arr.data),
            &[],
        )?;
    }
    for arr in &grid.point_i32 {
        if arr.data.len() != n_pts * arr.n_comp {
            continue;
        }
        let dims = if arr.n_comp > 1 { vec![n_pts as u64, arr.n_comp as u64] } else { vec![n_pts as u64] };
        w.write_dataset_auto(
            &format!("{root}/PointData/{}", arr.name),
            DType::I32,
            &dims,
            &i32_le_bytes(&arr.data),
            &[],
        )?;
    }
    for arr in &grid.cell_f32 {
        if arr.data.len() != n_cells * arr.n_comp {
            continue;
        }
        let dims = if arr.n_comp > 1 { vec![n_cells as u64, arr.n_comp as u64] } else { vec![n_cells as u64] };
        w.write_dataset_auto(
            &format!("{root}/CellData/{}", arr.name),
            DType::F32,
            &dims,
            &f32_le_bytes(&arr.data),
            &[],
        )?;
    }
    for arr in &grid.cell_i32 {
        if arr.data.len() != n_cells * arr.n_comp {
            continue;
        }
        let dims = if arr.n_comp > 1 { vec![n_cells as u64, arr.n_comp as u64] } else { vec![n_cells as u64] };
        w.write_dataset_auto(
            &format!("{root}/CellData/{}", arr.name),
            DType::I32,
            &dims,
            &i32_le_bytes(&arr.data),
            &[],
        )?;
    }
    Ok(())
}

// ===========================================================================
// Atomic File Writer Helper
// ===========================================================================

fn write_atomic_hdf5<F>(path: &Path, write_fn: F) -> Result<u64, String>
where
    F: FnOnce(Hdf5Writer<BufWriter<File>>) -> Result<BufWriter<File>, String>,
{
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("cannot create directory {}: {e}", parent.display()))?;
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("results.ompr");
    let tmp = path.with_file_name(format!(".{fname}.tmp.{}.{seq}", std::process::id()));

    let res: Result<u64, String> = (|| {
        let f = File::create(&tmp).map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
        let bw = BufWriter::with_capacity(256 * 1024, f);
        let hw = Hdf5Writer::new(bw)?;
        let mut bw = write_fn(hw)?;
        bw.flush().map_err(|e| format!("flush {}: {e}", tmp.display()))?;
        let len = bw.get_ref().metadata().map(|m| m.len()).unwrap_or(0);
        Ok(len)
    })();

    let bytes = match res {
        Ok(b) => b,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot rename {} to {}: {e}", tmp.display(), path.display()));
    }
    Ok(bytes)
}

// ===========================================================================
// Public High-Level Entry Points: `.vtkhdf` Export & `.ompr` Save/Load
// ===========================================================================

/// Exports a [`CaseResult`] directly to a ParaView-compatible compressed VTKHDF 2.1 file (`.vtkhdf`, `.h5`, `.hdf5`).
///
/// For 3D solid FE parts with [`crate::result::FeVolumeCells`], writes true 3D volume cells
/// (`VTK_TETRA = 10`, `VTK_HEXAHEDRON = 12`, `VTK_WEDGE = 13`, `VTK_PYRAMID = 14`,
/// `VTK_QUADRATIC_TETRA = 24`, `VTK_QUADRATIC_HEXAHEDRON = 25`) under `/VTKHDF/Types`,
/// `/VTKHDF/Connectivity`, and `/VTKHDF/Offsets`, together with per-cell stress tensors, principal
/// stresses, Tresca intensity, von Mises stress, plastic strain, and temperature CellData, plus
/// nodal displacement and temperature PointData. Falls back cleanly to surface triangles / lines
/// when `fe_volumes` is empty.
pub fn export_vtkhdf(path: &Path, result: &CaseResult, opts: &VtkOptions) -> Result<ExportSummary, String> {
    export_vtkhdf_ext(path, result, &VtkExtendedOptions::from_vtk(opts.clone()))
}

/// Exports a [`CaseResult`] to a ParaView-compatible compressed VTKHDF 2.1 file using
/// [`VtkExtendedOptions`] (supporting `mode_index`, `Particles`, `Nozzle`, and `Harmonics`) and
/// reporting any skipped spatial domains in [`ExportSummary::warnings`].
pub fn export_vtkhdf_ext(
    path: &Path,
    result: &CaseResult,
    opts: &VtkExtendedOptions,
) -> Result<ExportSummary, String> {
    let has_spatial = resolve_vtk_source_ext(result, opts).is_ok();
    let n_samples = result.sample_count();
    let has_field_data = n_samples > 0
        || (0..result.channels.len()).any(|k| result.channel_len(k) > 0)
        || !result.metrics.is_empty()
        || !result.curves.is_empty()
        || !result.spectra.is_empty();
    if !has_spatial && !has_field_data {
        return Err(
            "no spatial fields, time-series channels, curves, spectra, or metrics available to export as VTKHDF".into(),
        );
    }

    let mut stats_out: Option<VtkhdfStats> = None;
    let bytes = write_atomic_hdf5(path, |mut w| {
        let stats = write_vtkhdf_group_at(&mut w, "/VTKHDF", Some(result), opts, None, true, None)?;
        stats_out = Some(stats);
        w.finish()
    })? as usize;

    let stats = stats_out.ok_or_else(|| "internal error: VTKHDF writer did not produce stats".to_string())?;
    let records = if stats.n_cells > 0 {
        stats.n_cells
    } else if n_samples > 0 {
        n_samples
    } else {
        stats.n_field_arrays
    };
    let warn_suffix = if stats.warnings.is_empty() {
        String::new()
    } else {
        format!("; warning: {} skipped source/domain(s)", stats.warnings.len())
    };

    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::VtkHdf,
        bytes,
        records,
        note: format!("{}{warn_suffix}", stats.note),
        extra_files: vec![],
        warnings: stats.warnings,
    })
}

/// Exports ALL cases into one compressed VTKHDF 2.1 archive:
/// * Case 0 is written at `/VTKHDF` for immediate single-case ParaView compatibility.
/// * When `results.len() > 1`, every case `r` is also written under `/omp_cases/case_<id>/VTKHDF`
///   with `case` and `case_name` group attributes so no parametric sweep cases are silently dropped.
pub fn export_vtkhdf_cases(path: &Path, results: &[CaseResult], opts: &VtkOptions) -> Result<ExportSummary, String> {
    if results.is_empty() {
        return Err("no simulation results available to export as VTKHDF".into());
    }
    if results.len() == 1 {
        return export_vtkhdf(path, &results[0], opts);
    }
    let ext = VtkExtendedOptions::from_vtk(opts.clone());
    let mut total_records = 0usize;
    let mut warnings: Vec<String> = Vec::new();
    let bytes = write_atomic_hdf5(path, |mut w| {
        let st0 = write_vtkhdf_group_at(&mut w, "/VTKHDF", Some(&results[0]), &ext, None, true, None)?;
        total_records += st0.n_cells.max(st0.n_field_arrays);
        w.ensure_group("/omp_cases")?;
        w.set_group_attr("/omp_cases", "num_cases", AttrValue::U64(results.len() as u64))?;
        for r in results {
            let croot = format!("/omp_cases/case_{}", r.case);
            w.ensure_group(&croot)?;
            w.set_group_attr(&croot, "case", AttrValue::U64(r.case as u64))?;
            w.set_group_attr(&croot, "case_name", AttrValue::Str(r.case_name.clone()))?;
            let st = write_vtkhdf_group_at(&mut w, &format!("{croot}/VTKHDF"), Some(r), &ext, None, true, None)?;
            for warn in st.warnings {
                warnings.push(format!("case {} ('{}'): {warn}", r.case, r.case_name));
            }
            if r.case != results[0].case {
                total_records += st.n_cells.max(st.n_field_arrays);
            }
        }
        w.finish()
    })? as usize;

    let warn_suffix = if warnings.is_empty() {
        String::new()
    } else {
        format!("; warning: {} skipped source/domain(s)", warnings.len())
    };
    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::VtkHdf,
        bytes,
        records: total_records,
        note: format!("VTKHDF 2.1 multi-case archive ({} cases; case 0 at /VTKHDF, all at /omp_cases/case_N/VTKHDF){warn_suffix}", results.len()),
        extra_files: vec![],
        warnings,
    })
}

/// Exports ALL spatial domains of `result` into a single compressed VTKHDF 2.1 archive:
/// domain 0 at `/VTKHDF` (with `FieldData`) and every additional domain under `/omp_domains/<tag>/VTKHDF`.
pub fn export_vtkhdf_all_domains(path: &Path, result: &CaseResult, opts: &VtkOptions) -> Result<ExportSummary, String> {
    let entries = enumerate_vtk_domains(result, &opts.domain);
    if entries.is_empty() {
        return export_vtkhdf(path, result, opts);
    }
    let mut total_cells = 0usize;
    let mut warnings: Vec<String> = Vec::new();
    let bytes = write_atomic_hdf5(path, |mut w| {
        let st0 = write_vtkhdf_entry_at(&mut w, "/VTKHDF", result, &entries[0], opts, true)?;
        total_cells += st0.n_cells;
        if entries.len() > 1 {
            w.ensure_group("/omp_domains")?;
            w.set_group_attr("/omp_domains", "num_domains", AttrValue::U64(entries.len() as u64))?;
            for entry in &entries[1..] {
                let droot = format!("/omp_domains/{}", entry.tag);
                w.ensure_group(&droot)?;
                w.set_group_attr(&droot, "label", AttrValue::Str(entry.label.clone()))?;
                w.set_group_attr(&droot, "source", AttrValue::Str(entry.source.name().into()))?;
                match write_vtkhdf_entry_at(&mut w, &format!("{droot}/VTKHDF"), result, entry, opts, false) {
                    Ok(st) => total_cells += st.n_cells,
                    Err(e) => warnings.push(format!("skipped '{}': {e}", entry.label)),
                }
            }
        }
        w.finish()
    })? as usize;

    Ok(ExportSummary {
        path: path.to_path_buf(),
        format: ExportFormat::VtkHdf,
        bytes,
        records: total_cells,
        note: format!("VTKHDF 2.1 all-domains archive ({} domain(s), {total_cells} total cells)", entries.len()),
        extra_files: vec![],
        warnings,
    })
}

const BIN_FRAME_CHUNK_BYTES: usize = 256 * 1024;
const BIN_FRAME_DEFLATE_LEVEL: u32 = 1;

fn write_bin_frame_stream<W: Write + Seek, T, F>(
    w: &mut Hdf5Writer<W>,
    group: &str,
    items: &[T],
    encode: F,
) -> Result<(), String>
where
    F: Fn(&T) -> Result<Vec<u8>, String>,
{
    if items.is_empty() {
        return Ok(());
    }
    w.ensure_group(group)?;
    let mut blob = ResizableChunkStream::new(
        &format!("{group}/blob"),
        DType::U8,
        &[],
        Some(BIN_FRAME_CHUNK_BYTES),
        BIN_FRAME_DEFLATE_LEVEL,
        vec![],
    )?;
    let mut offsets = Vec::with_capacity(items.len() + 1);
    offsets.push(0u64);
    let mut pos = 0u64;
    for item in items {
        let enc = encode(item)?;
        blob.push_rows(w, &enc)?;
        pos += enc.len() as u64;
        offsets.push(pos);
    }
    blob.finish(w)?;
    let off_bytes: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
    w.write_dataset_auto(&format!("{group}/offsets"), DType::U64, &[offsets.len() as u64], &off_bytes, &[])
}

fn read_bin_frame_stream<S: Hdf5Source, T, F>(
    reader: &Hdf5RandomAccessReader<S>,
    group: &str,
    decode: F,
) -> Result<Vec<T>, String>
where
    F: Fn(&[u8]) -> Result<T, String>,
{
    let off_path = format!("{group}/offsets");
    let blob_path = format!("{group}/blob");
    if !reader.exists(&off_path) || !reader.exists(&blob_path) {
        return Ok(Vec::new());
    }
    let offsets = reader.read_u64_vec(&off_path)?;
    let n = offsets.len().saturating_sub(1);
    if n == 0 {
        return Ok(Vec::new());
    }
    let blob_idx = reader.index_dataset(&blob_path)?;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let start = usize::try_from(offsets[i]).map_err(|_| "binary frame offset overflow")?;
        let end = usize::try_from(offsets[i + 1]).map_err(|_| "binary frame offset overflow")?;
        if start > end {
            return Err(format!("corrupted binary frame offsets in '{group}' at {i}"));
        }
        let raw = reader.read_u8_slice(&blob_idx, start..end)?;
        out.push(decode(&raw)?);
    }
    Ok(out)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SensorFrameBinMeta {
    t: f64,
    width: u32,
    height: u32,
    offset: u64,
    len: u64,
    #[serde(default)]
    sensor_pos: [f64; 3],
    #[serde(default = "default_unit_quat")]
    sensor_quat: [f64; 4],
}

fn default_unit_quat() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SensorCaptureBinMeta {
    comp: String,
    kind: String,
    variant: String,
    frames: Vec<SensorFrameBinMeta>,
    #[serde(default)]
    comp_id: u32,
    #[serde(default)]
    body_idx: i32,
    #[serde(default)]
    mount_offset: [f64; 3],
    #[serde(default = "default_unit_quat")]
    mount_quat: [f64; 4],
    #[serde(default)]
    fov_deg: f64,
    #[serde(default)]
    aspect: f64,
    #[serde(default)]
    max_range: f64,
    #[serde(default)]
    exposure_label: String,
    #[serde(default)]
    vision_overlays: Vec<crate::sensors::VisionOverlayFrame>,
}

fn write_sensor_raw_hdf5<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    base: &str,
    captures: &[crate::sensors::SensorRawCapture],
) -> Result<(), String> {
    if captures.is_empty() {
        return Ok(());
    }
    w.ensure_group(base)?;
    for (ci, cap) in captures.iter().enumerate() {
        let sdir = format!("{base}/s{ci:04}");
        w.ensure_group(&sdir)?;
        let (variant, frames_meta) = match &cap.data {
            crate::sensors::SensorRawData::CameraRgba(frames) => {
                let mut stream = ResizableChunkStream::new(
                    &format!("{sdir}/data"),
                    DType::U8,
                    &[],
                    Some(BIN_FRAME_CHUNK_BYTES),
                    BIN_FRAME_DEFLATE_LEVEL,
                    vec![],
                )?;
                let mut metas = Vec::with_capacity(frames.len());
                let mut off = 0u64;
                for f in frames {
                    stream.push_rows(w, &f.rgba)?;
                    let len = f.rgba.len() as u64;
                    metas.push(SensorFrameBinMeta {
                        t: f.t,
                        width: f.width,
                        height: f.height,
                        offset: off,
                        len,
                        sensor_pos: [0.0; 3],
                        sensor_quat: default_unit_quat(),
                    });
                    off += len;
                }
                stream.finish(w)?;
                ("rgba".to_string(), metas)
            }
            crate::sensors::SensorRawData::CameraDepth(frames) => {
                let mut stream = ResizableChunkStream::new(
                    &format!("{sdir}/data"),
                    DType::F32,
                    &[],
                    Some(BIN_FRAME_CHUNK_BYTES / 4),
                    BIN_FRAME_DEFLATE_LEVEL,
                    vec![],
                )?;
                let mut metas = Vec::with_capacity(frames.len());
                let mut off = 0u64;
                for f in frames {
                    stream.push_rows(w, &f32_le_bytes(&f.depth))?;
                    let len = f.depth.len() as u64;
                    metas.push(SensorFrameBinMeta {
                        t: f.t,
                        width: f.width,
                        height: f.height,
                        offset: off,
                        len,
                        sensor_pos: [0.0; 3],
                        sensor_quat: default_unit_quat(),
                    });
                    off += len;
                }
                stream.finish(w)?;
                ("depth".to_string(), metas)
            }
            crate::sensors::SensorRawData::Lidar(scans) => {
                let mut stream = ResizableChunkStream::new(
                    &format!("{sdir}/data"),
                    DType::F32,
                    &[],
                    Some(BIN_FRAME_CHUNK_BYTES / 4),
                    BIN_FRAME_DEFLATE_LEVEL,
                    vec![],
                )?;
                let mut metas = Vec::with_capacity(scans.len());
                let mut off = 0u64;
                for s in scans {
                    let mut raw = Vec::with_capacity(s.points.len() * 16);
                    for p in &s.points {
                        for v in p {
                            raw.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    stream.push_rows(w, &raw)?;
                    let len = (s.points.len() * 4) as u64;
                    metas.push(SensorFrameBinMeta {
                        t: s.t,
                        width: 0,
                        height: 0,
                        offset: off,
                        len,
                        sensor_pos: s.sensor_pos,
                        sensor_quat: s.sensor_quat,
                    });
                    off += len;
                }
                stream.finish(w)?;
                ("lidar".to_string(), metas)
            }
            crate::sensors::SensorRawData::Radar(scans) => {
                let mut stream = ResizableChunkStream::new(
                    &format!("{sdir}/data"),
                    DType::F32,
                    &[],
                    Some(BIN_FRAME_CHUNK_BYTES / 4),
                    BIN_FRAME_DEFLATE_LEVEL,
                    vec![],
                )?;
                let mut metas = Vec::with_capacity(scans.len());
                let mut off = 0u64;
                for s in scans {
                    let mut raw = Vec::with_capacity(s.targets.len() * 32);
                    for tgt in &s.targets {
                        for v in [
                            tgt.range_m,
                            tgt.azimuth_deg,
                            tgt.elevation_deg,
                            tgt.radial_speed_m_s,
                            tgt.amplitude,
                            tgt.world_pos[0],
                            tgt.world_pos[1],
                            tgt.world_pos[2],
                        ] {
                            raw.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    stream.push_rows(w, &raw)?;
                    let len = (s.targets.len() * 8) as u64;
                    metas.push(SensorFrameBinMeta {
                        t: s.t,
                        width: 0,
                        height: 0,
                        offset: off,
                        len,
                        sensor_pos: s.sensor_pos,
                        sensor_quat: s.sensor_quat,
                    });
                    off += len;
                }
                stream.finish(w)?;
                ("radar".to_string(), metas)
            }
        };
        let meta = SensorCaptureBinMeta {
            comp: cap.comp.clone(),
            kind: cap.kind.clone(),
            variant,
            frames: frames_meta,
            comp_id: cap.comp_id,
            body_idx: cap.body_idx,
            mount_offset: cap.mount_offset,
            mount_quat: cap.mount_quat,
            fov_deg: cap.fov_deg,
            aspect: cap.aspect,
            max_range: cap.max_range,
            exposure_label: cap.exposure_label.clone(),
            vision_overlays: cap.vision_overlays.clone(),
        };
        let meta_bytes = serde_json::to_vec(&meta).map_err(|e| format!("serialize sensor_raw meta: {e}"))?;
        w.write_dataset_auto(&format!("{sdir}/meta_json"), DType::U8, &[meta_bytes.len() as u64], &meta_bytes, &[])?;
    }
    Ok(())
}

fn read_sensor_raw_hdf5<S: Hdf5Source>(
    reader: &Hdf5RandomAccessReader<S>,
    base: &str,
) -> Result<Vec<crate::sensors::SensorRawCapture>, String> {
    if !reader.exists(base) {
        return Ok(Vec::new());
    }
    let mut names = reader.list_group(base)?;
    names.sort_by_key(|n| n.strip_prefix('s').and_then(|s| s.parse::<usize>().ok()).unwrap_or(usize::MAX));
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let sdir = format!("{base}/{name}");
        let meta_bytes = reader.read_u8_vec(&format!("{sdir}/meta_json"))?;
        let meta: SensorCaptureBinMeta =
            serde_json::from_slice(&meta_bytes).map_err(|e| format!("parse {sdir}/meta_json: {e}"))?;
        let data_path = format!("{sdir}/data");
        let data = match meta.variant.as_str() {
            "rgba" => {
                let idx = if reader.exists(&data_path) { Some(reader.index_dataset(&data_path)?) } else { None };
                let mut frames = Vec::with_capacity(meta.frames.len());
                for fm in meta.frames {
                    let s = usize::try_from(fm.offset).map_err(|_| "sensor rgba offset overflow")?;
                    let e = s.checked_add(usize::try_from(fm.len).map_err(|_| "sensor rgba len overflow")?)
                        .ok_or("sensor rgba end overflow")?;
                    let rgba = match &idx {
                        Some(di) if e > s => reader.read_u8_slice(di, s..e)?,
                        _ => Vec::new(),
                    };
                    frames.push(crate::sensors::CameraRgbaFrame { t: fm.t, width: fm.width, height: fm.height, rgba });
                }
                crate::sensors::SensorRawData::CameraRgba(frames)
            }
            "depth" => {
                let idx = if reader.exists(&data_path) { Some(reader.index_dataset(&data_path)?) } else { None };
                let mut frames = Vec::with_capacity(meta.frames.len());
                for fm in meta.frames {
                    let s = usize::try_from(fm.offset).map_err(|_| "sensor depth offset overflow")?;
                    let e = s.checked_add(usize::try_from(fm.len).map_err(|_| "sensor depth len overflow")?)
                        .ok_or("sensor depth end overflow")?;
                    let depth = match &idx {
                        Some(di) if e > s => reader.read_f32_slice(di, s..e)?,
                        _ => Vec::new(),
                    };
                    frames.push(crate::sensors::CameraDepthFrame {
                        t: fm.t,
                        width: fm.width,
                        height: fm.height,
                        depth,
                    });
                }
                crate::sensors::SensorRawData::CameraDepth(frames)
            }
            "lidar" => {
                let idx = if reader.exists(&data_path) { Some(reader.index_dataset(&data_path)?) } else { None };
                let mut scans = Vec::with_capacity(meta.frames.len());
                for fm in meta.frames {
                    let s = usize::try_from(fm.offset).map_err(|_| "sensor lidar offset overflow")?;
                    let e = s.checked_add(usize::try_from(fm.len).map_err(|_| "sensor lidar len overflow")?)
                        .ok_or("sensor lidar end overflow")?;
                    let flat = match &idx {
                        Some(di) if e > s => reader.read_f32_slice(di, s..e)?,
                        _ => Vec::new(),
                    };
                    let points: Vec<[f32; 4]> =
                        flat.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
                    scans.push(crate::sensors::LidarPointCloud {
                        t: fm.t,
                        points,
                        sensor_pos: fm.sensor_pos,
                        sensor_quat: fm.sensor_quat,
                    });
                }
                crate::sensors::SensorRawData::Lidar(scans)
            }
            "radar" => {
                let idx = if reader.exists(&data_path) { Some(reader.index_dataset(&data_path)?) } else { None };
                let mut scans = Vec::with_capacity(meta.frames.len());
                for fm in meta.frames {
                    let s = usize::try_from(fm.offset).map_err(|_| "sensor radar offset overflow")?;
                    let e = s.checked_add(usize::try_from(fm.len).map_err(|_| "sensor radar len overflow")?)
                        .ok_or("sensor radar end overflow")?;
                    let flat = match &idx {
                        Some(di) if e > s => reader.read_f32_slice(di, s..e)?,
                        _ => Vec::new(),
                    };
                    let targets: Vec<crate::sensors::RadarTargetReturn> = flat
                        .chunks_exact(8)
                        .map(|c| crate::sensors::RadarTargetReturn {
                            range_m: c[0],
                            azimuth_deg: c[1],
                            elevation_deg: c[2],
                            radial_speed_m_s: c[3],
                            amplitude: c[4],
                            world_pos: [c[5], c[6], c[7]],
                        })
                        .collect();
                    scans.push(crate::sensors::RadarScanFrame {
                        t: fm.t,
                        sensor_pos: fm.sensor_pos,
                        sensor_quat: fm.sensor_quat,
                        targets,
                    });
                }
                crate::sensors::SensorRawData::Radar(scans)
            }
            other => return Err(format!("unsupported sensor_raw variant '{other}' in '{sdir}'")),
        };
        out.push(crate::sensors::SensorRawCapture {
            comp: meta.comp,
            kind: meta.kind,
            data,
            comp_id: meta.comp_id,
            body_idx: meta.body_idx,
            mount_offset: meta.mount_offset,
            mount_quat: meta.mount_quat,
            fov_deg: meta.fov_deg,
            aspect: meta.aspect,
            max_range: meta.max_range,
            exposure_label: meta.exposure_label,
            vision_overlays: meta.vision_overlays,
        });
    }
    Ok(out)
}

/// Writes an OpenMultiPhysics `.ompr` / `.vtkhdf` compressed HDF5 archive containing BOTH:
/// * `/VTKHDF` (ParaView-native VTKHDF 2.1 UnstructuredGrid + FieldData)
/// * `/omp` (100% lossless project, cases, channels, metadata, optimization & Monte Carlo results)
pub fn save_ompr_hdf5(
    path: &Path,
    project: &Project,
    results: &[CaseResult],
    opt_result: Option<&OptimizationResult>,
    mc_result: Option<&MonteCarloResult>,
) -> Result<(), String> {
    let project_json = serde_json::to_vec(project).map_err(|e| format!("serialize project: {e}"))?;
    let opt_json = opt_result.map(serde_json::to_vec).transpose().map_err(|e| format!("serialize opt_result: {e}"))?;
    let mc_json = mc_result.map(serde_json::to_vec).transpose().map_err(|e| format!("serialize mc_result: {e}"))?;

    write_atomic_hdf5(path, |mut w| {
        // 1. /omp lossless OpenMultiPhysics schema (written first so /VTKHDF/FieldData can hard-link case 0 arrays with zero duplication)
        w.ensure_group("/omp")?;
        w.write_dataset_auto("/omp/format_version", DType::U32, &[], &OMPR_HDF5_FORMAT_VERSION.to_le_bytes(), &[])?;
        w.write_dataset_auto("/omp/num_cases", DType::U32, &[], &(results.len() as u32).to_le_bytes(), &[])?;
        w.write_dataset_auto("/omp/project_json", DType::U8, &[project_json.len() as u64], &project_json, &[])?;

        if let Some(oj) = opt_json.as_ref() {
            w.write_dataset_auto("/omp/opt_json", DType::U8, &[oj.len() as u64], oj, &[])?;
        }
        if let Some(mj) = mc_json.as_ref() {
            w.write_dataset_auto("/omp/mc_json", DType::U8, &[mj.len() as u64], mj, &[])?;
        }

        let mut shared_links = SharedFieldLinks::default();
        w.ensure_group("/omp/cases")?;
        for (ci, r) in results.iter().enumerate() {
            let cdir = format!("/omp/cases/case_{ci}");
            w.ensure_group(&cdir)?;
            let time_unit = if r.kind == crate::model::StudyKind::Static { "-" } else { "s" };
            let n_samples = r.sample_count();
            let time_vals = r.time_cow();
            w.write_dataset_auto(
                &format!("{cdir}/time"),
                DType::F64,
                &[time_vals.len() as u64],
                &f64_le_bytes(&time_vals),
                &[("unit", AttrValue::Str(time_unit.into()))],
            )?;
            let case_time_addr = w.last_dataset_addr();
            if ci == 0 && n_samples > 0 {
                shared_links.time_addr = case_time_addr;
            }
            let meta_json = serialize_case_meta_json(r)?;
            w.write_dataset_auto(&format!("{cdir}/meta_json"), DType::U8, &[meta_json.len() as u64], &meta_json, &[])?;

            let ch_dir = format!("{cdir}/channels");
            w.ensure_group(&ch_dir)?;
            let mut used = HashSet::new();
            let mut case_ch_addrs: HashMap<usize, u64> = HashMap::new();
            let n_ch = r.data.len().max(r.store.as_ref().map_or(0, |s| s.channel_count()));
            for k in 0..n_ch {
                let vals = r.channel_cow(k);
                let (comp, name, unit) = r
                    .channels
                    .get(k)
                    .map(|m| (m.comp.as_str(), m.name.as_str(), m.unit.as_str()))
                    .unwrap_or(("", "channel", ""));
                let label = sanitize_vtk_name(&format!("{comp}_{name}"));
                let ds_name = unique_child_name(&format!("c{k:04}_{label}"), &mut used);
                w.write_dataset_auto(
                    &format!("{ch_dir}/{ds_name}"),
                    DType::F64,
                    &[vals.len() as u64],
                    &f64_le_bytes(&vals),
                    &[
                        ("index", AttrValue::U64(k as u64)),
                        ("comp", AttrValue::Str(comp.into())),
                        ("name", AttrValue::Str(name.into())),
                        ("unit", AttrValue::Str(unit.into())),
                    ],
                )?;
                if let Some(addr) = w.last_dataset_addr() {
                    case_ch_addrs.insert(k, addr);
                    if ci == 0 && !vals.is_empty() {
                        shared_links.channel_addrs.insert(k, addr);
                    }
                }
            }
            if r.store.is_some() || !r.frames.is_empty() {
                crate::result_store::write_case_store_into_hdf5(
                    &mut w,
                    &format!("{cdir}/store"),
                    r,
                    case_time_addr,
                    &case_ch_addrs,
                )?;
            }
            if !r.flow_frames.is_empty() {
                write_bin_frame_stream(
                    &mut w,
                    &format!("{cdir}/flow_frames"),
                    &r.flow_frames,
                    crate::result_store::encode_flow_frame,
                )?;
            }
            if !r.sensor_raw.is_empty() {
                write_sensor_raw_hdf5(&mut w, &format!("{cdir}/sensor_raw"), &r.sensor_raw)?;
            }
            if let Some(mv) = &r.mag
                && mv.domains.iter().any(|d| !d.frames.is_empty())
            {
                let mdir = format!("{cdir}/mag_frames");
                w.ensure_group(&mdir)?;
                for (di, d) in mv.domains.iter().enumerate() {
                    if !d.frames.is_empty() {
                        write_bin_frame_stream(
                            &mut w,
                            &format!("{mdir}/d{di:04}"),
                            &d.frames,
                            crate::result_store::encode_mag_frame,
                        )?;
                    }
                }
            }
            if let Some(mv3) = &r.mag_3d
                && mv3.domains.iter().any(|d| !d.frames.is_empty())
            {
                let m3dir = format!("{cdir}/mag3d_frames");
                w.ensure_group(&m3dir)?;
                for (di, d) in mv3.domains.iter().enumerate() {
                    if !d.frames.is_empty() {
                        write_bin_frame_stream(
                            &mut w,
                            &format!("{m3dir}/d{di:04}"),
                            &d.frames,
                            crate::result_store::encode_mag3d_frame,
                        )?;
                    }
                }
            }
        }

        // 2. /VTKHDF for direct ParaView compatibility (hard-links case 0 time & channel datasets)
        let vtk_opts = VtkOptions::default();
        write_vtkhdf_group(&mut w, results.first(), &vtk_opts, Some(2_500_000), false, Some(&shared_links))?;
        w.finish()
    })?;
    Ok(())
}

/// Loads an OpenMultiPhysics HDF5 `.ompr` archive from an in-memory byte slice.
pub fn load_ompr_hdf5(
    raw: &[u8],
) -> Result<(Project, Vec<CaseResult>, Option<OptimizationResult>, Option<MonteCarloResult>), String> {
    let reader = Hdf5RandomAccessReader::open(raw)?;
    load_ompr_from_ra(&reader, None)
}

/// Opens an OpenMultiPhysics HDF5 `.ompr` (or standalone `/omp_store`) file lazily without
/// reading the whole archive into memory, attaching a [`crate::result_store::FileBackedStore`]
/// whenever `/omp_store/meta_json` or `/omp/cases/case_N/store/meta_json` is present.
pub fn load_ompr_hdf5_paged(
    path: &Path,
) -> Result<(Project, Vec<CaseResult>, Option<OptimizationResult>, Option<MonteCarloResult>), String> {
    let reader = Hdf5RandomAccessReader::open_file(path)?;
    load_ompr_from_ra(&reader, Some(path))
}

fn load_ompr_from_ra<S: Hdf5Source>(
    reader: &Hdf5RandomAccessReader<S>,
    file_path: Option<&Path>,
) -> Result<(Project, Vec<CaseResult>, Option<OptimizationResult>, Option<MonteCarloResult>), String> {
    if let Some(p) = file_path
        && reader.exists("/omp_store/meta_json")
        && !reader.exists("/omp/cases")
    {
        let mut project: Project = if reader.exists("/omp/project_json") {
            let bytes = reader.read_u8_vec("/omp/project_json")?;
            serde_json::from_slice(&bytes).map_err(|e| format!("parse project_json: {e}"))?
        } else {
            Project::default()
        };
        crate::subassembly::sync_instances(&mut project);
        let store = Arc::new(crate::result_store::FileBackedStore::open(p)?);
        let mut cr = crate::run::empty_result(&project, 0);
        cr.attach_store(store);
        return Ok((project, vec![cr], None, None));
    }

    let fmt_ver = reader.read_u32_scalar("/omp/format_version")?;
    if fmt_ver != OMPR_HDF5_FORMAT_VERSION {
        return Err(format!("unsupported OMP HDF5 format version {fmt_ver} (expected {OMPR_HDF5_FORMAT_VERSION})"));
    }
    let proj_bytes = reader.read_u8_vec("/omp/project_json")?;
    let mut project: Project = serde_json::from_slice(&proj_bytes).map_err(|e| format!("parse project_json: {e}"))?;
    crate::subassembly::sync_instances(&mut project);
    let opt_result: Option<OptimizationResult> = if reader.exists("/omp/opt_json") {
        Some(
            serde_json::from_slice(&reader.read_u8_vec("/omp/opt_json")?)
                .map_err(|e| format!("parse opt_json: {e}"))?,
        )
    } else {
        None
    };
    let mc_result: Option<MonteCarloResult> = if reader.exists("/omp/mc_json") {
        Some(serde_json::from_slice(&reader.read_u8_vec("/omp/mc_json")?).map_err(|e| format!("parse mc_json: {e}"))?)
    } else {
        None
    };

    let mut results = Vec::new();
    if reader.exists("/omp/cases") {
        let mut case_names = reader.list_group("/omp/cases")?;
        case_names
            .sort_by_key(|name| name.strip_prefix("case_").and_then(|s| s.parse::<usize>().ok()).unwrap_or(usize::MAX));
        for cname in case_names {
            let cdir = format!("/omp/cases/{cname}");
            let mut cr: CaseResult = serde_json::from_slice(&reader.read_u8_vec(&format!("{cdir}/meta_json"))?)
                .map_err(|e| format!("parse {cdir}/meta_json: {e}"))?;
            // Reconstruct binary-stored heavy domain payloads when present (legacy JSON payloads stay intact).
            if reader.exists(&format!("{cdir}/flow_frames/offsets")) {
                cr.flow_frames = read_bin_frame_stream(
                    reader,
                    &format!("{cdir}/flow_frames"),
                    crate::result_store::decode_flow_frame,
                )?;
            }
            if reader.exists(&format!("{cdir}/sensor_raw")) {
                cr.sensor_raw = read_sensor_raw_hdf5(reader, &format!("{cdir}/sensor_raw"))?;
            }
            let mag_dir = format!("{cdir}/mag_frames");
            if reader.exists(&mag_dir)
                && let Some(mv) = cr.mag.as_mut()
            {
                for dname in reader.list_group(&mag_dir)? {
                    if let Some(di) = dname.strip_prefix('d').and_then(|s| s.parse::<usize>().ok())
                        && let Some(dom) = mv.domains.get_mut(di)
                    {
                        dom.frames = read_bin_frame_stream(
                            reader,
                            &format!("{mag_dir}/{dname}"),
                            crate::result_store::decode_mag_frame,
                        )?;
                    }
                }
            }
            let mag3d_dir = format!("{cdir}/mag3d_frames");
            if reader.exists(&mag3d_dir)
                && let Some(mv3) = cr.mag_3d.as_mut()
            {
                for dname in reader.list_group(&mag3d_dir)? {
                    if let Some(di) = dname.strip_prefix('d').and_then(|s| s.parse::<usize>().ok())
                        && let Some(dom) = mv3.domains.get_mut(di)
                    {
                        dom.frames = read_bin_frame_stream(
                            reader,
                            &format!("{mag3d_dir}/{dname}"),
                            crate::result_store::decode_mag3d_frame,
                        )?;
                    }
                }
            }
            let store_pfx = format!("{cdir}/store");
            let has_store = reader.exists(&format!("{store_pfx}/meta_json"));
            if has_store {
                let paged_attr = reader
                    .read_attrs(&store_pfx)
                    .ok()
                    .and_then(|attrs| attrs.get("paged").and_then(|v| v.as_u64()));
                let store_stats = crate::result_store::read_store_stats(reader, &store_pfx)?;
                let spill_limit = crate::result_store::effective_spill_threshold_bytes();
                let stay_paged = file_path.is_some()
                    && (paged_attr != Some(0)
                        || spill_limit.is_some_and(|lim| store_stats.estimated_ram_bytes > lim));
                if stay_paged && let Some(p) = file_path {
                    let store = Arc::new(crate::result_store::FileBackedStore::open_at_prefix(
                        p,
                        &store_pfx,
                        crate::result_store::cache_budget_bytes(),
                        false,
                    )?);
                    cr.attach_store(store);
                    results.push(cr);
                    continue;
                }
            }
            if reader.exists(&format!("{cdir}/time")) {
                cr.time = reader.read_f64_vec(&format!("{cdir}/time"))?;
            }
            if reader.exists(&format!("{cdir}/channels")) {
                let ch_names = reader.list_group(&format!("{cdir}/channels"))?;
                let mut indexed: Vec<(usize, Vec<f64>)> = Vec::with_capacity(ch_names.len());
                for ch_name in ch_names {
                    let (_, _, raw_ch, attrs) = reader.read_dataset_raw(&format!("{cdir}/channels/{ch_name}"))?;
                    let vals: Vec<f64> =
                        raw_ch.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
                    let idx = attrs
                        .get("index")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                        .or_else(|| {
                            ch_name
                                .strip_prefix('c')
                                .and_then(|s| s.split('_').next())
                                .and_then(|s| s.parse::<usize>().ok())
                        })
                        .unwrap_or(indexed.len());
                    indexed.push((idx, vals));
                }
                if let Some(max_idx) = indexed.iter().map(|(i, _)| *i).max() {
                    cr.data = vec![Vec::new(); cr.channels.len().max(max_idx + 1)];
                    for (idx, vals) in indexed {
                        cr.data[idx] = vals;
                    }
                }
            }
            if has_store && cr.frames.is_empty() {
                cr.frames = crate::result_store::read_frames_from_store_hdf5(reader, &store_pfx)?;
            }
            cr.bump_store_generation();
            results.push(cr);
        }
    }
    Ok((project, results, opt_result, mc_result))
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assemble::{NodeSrc, Visual};
    use crate::model::StudyKind;
    use crate::run::{ChannelMeta, Curve, CurveDomain, Snapshot, load_file_full, save_file_full};

    fn sample_spatial_case_result(n_frames: usize, n_samples: usize) -> CaseResult {
        let mut time = Vec::with_capacity(n_samples);
        let mut v_sig = Vec::with_capacity(n_samples);
        let mut i_sig = Vec::with_capacity(n_samples);
        for k in 0..n_samples {
            let t = k as f64 * 1e-4;
            time.push(t);
            v_sig.push(12.0 * (2.0 * std::f64::consts::PI * 50.0 * t).sin());
            i_sig.push(if k == 0 { f64::NAN } else { 0.25 * (t * 1e2).cos() });
        }

        let mut frames = Vec::with_capacity(n_frames);
        for fi in 0..n_frames {
            let s = fi as f32 * 0.01;
            frames.push(Snapshot {
                t: fi as f64 * 0.01,
                nodes: vec![[0.0, 0.0, 0.0], [1.0, 0.0, s], [0.0, 1.0, 2.0 * s]],
                stress: vec![vec![1.0e6 * (1.0 + fi as f32)]],
                ..Default::default()
            });
        }

        CaseResult {
            case: 0,
            case_name: "Nominal".into(),
            kind: StudyKind::Transient,
            solver_wall_time: None,
            simulated_time: None,
            channels: vec![
                ChannelMeta { comp: "R1".into(), name: "voltage".into(), unit: "V".into() },
                ChannelMeta { comp: "R1".into(), name: "current [probe]".into(), unit: "A".into() },
            ],
            time,
            data: vec![v_sig, i_sig],
            frames,
            modes: vec![],
            spectra: vec![],
            visuals: vec![Visual::Mesh {
                comp: 1,
                src: NodeSrc::Global,
                nodes: Arc::new(vec![0, 1, 2]),
                tris: Arc::new(vec![[0, 1, 2]]),
                tri_elem: Arc::new(vec![0]),
                lines: Arc::new(vec![]),
                color: [100, 150, 200],
                name: "Plate".into(),
                stress: Some(0),
                scalar: false,
                efield: None,
                line_radius: 0.0,
            }],
            arrows: vec![],
            fields: vec![],
            metrics: vec![("R1".into(), "peak power".into(), 1.44, "W".into())],
            size: 1.0,
            log: vec!["completed".into()],
            error: None,
            wall_time: 0.05,
            n_coords: (9, 0, 0),
            field_name: String::new(),
            harmonics: vec![],
            flow: None,
            flow_frames: vec![],
            audio: vec![],
            curves: vec![Curve {
                comp: "D1".into(),
                name: "I-V".into(),
                x_name: "V".into(),
                x_unit: "V".into(),
                unit: "A".into(),
                x: vec![0.0, 0.7, 1.0],
                y: vec![0.0, 0.01, 1.2],
                log_x: false,
                log_y: false,
                domain: CurveDomain::Circuit,
            }],
            pathways: vec![],
            circ: None,
            mech: None,
            therm: None,
            vehicles: vec![],
            cfd: None,
            nozzle_fields: vec![],
            pde_fields: vec![],
            mag: None,
            mag_3d: None,
            sensor_raw: vec![],
            audit: None,
            topopt: None,
            store: None,
            store_key: crate::result_store::StoreKey::fresh(),
            sections: Default::default(),
            fe_volumes: vec![],
            stress_tensors: vec![],
            fatigue_maps: vec![],
        }
    }

    #[test]
    fn superblock_v0_and_shuffle_deflate_chunked_roundtrip() {
        let mut w = Hdf5Writer::new_in_memory().unwrap();
        w.set_group_attr("/VTKHDF", "Version", AttrValue::I64Array(vec![2, 1])).unwrap();
        w.set_group_attr("/VTKHDF", "Type", AttrValue::Str("UnstructuredGrid".into())).unwrap();

        // Force multiple chunks on 1D and 2D arrays across non-exact chunk boundaries.
        let arr1d: Vec<f64> = (0..500).map(|i| (i as f64) * 0.125 + 1.5).collect();
        w.write_dataset_chunked(
            "/VTKHDF/FieldData/wave",
            DType::F64,
            &[500],
            &[64],
            &f64_le_bytes(&arr1d),
            true,
            6,
            &[("unit", AttrValue::Str("V".into()))],
        )
        .unwrap();

        let pts: Vec<[f32; 3]> = (0..130).map(|i| [i as f32, i as f32 * 0.5, -1.25]).collect();
        w.write_dataset_chunked(
            "/VTKHDF/Points",
            DType::F32,
            &[130, 3],
            &[32, 3],
            &points_f32_le_bytes(&pts),
            true,
            6,
            &[],
        )
        .unwrap();

        let bytes = w.finish_bytes().unwrap();
        assert!(bytes.starts_with(&HDF5_SIGNATURE));
        assert_eq!(bytes[8], 0); // Superblock v0
        assert_eq!(bytes[13], 8); // sizeof_addr
        assert_eq!(bytes[14], 8); // sizeof_size
        assert_eq!(u64::from_le_bytes(bytes[40..48].try_into().unwrap()), bytes.len() as u64);

        let r = Hdf5Reader::open(&bytes).unwrap();
        let v_attrs = r.read_attrs("/VTKHDF").unwrap();
        assert_eq!(v_attrs.get("Version").and_then(|v| v.as_i64_slice()), Some(&[2i64, 1i64][..]));
        assert_eq!(v_attrs.get("Type").and_then(|v| v.as_str()), Some("UnstructuredGrid"));

        let read_1d = r.read_f64_vec("/VTKHDF/FieldData/wave").unwrap();
        assert_eq!(read_1d, arr1d);

        let (_, dims_pts, raw_pts, _) = r.read_dataset_raw("/VTKHDF/Points").unwrap();
        assert_eq!(dims_pts, vec![130, 3]);
        assert_eq!(raw_pts, points_f32_le_bytes(&pts));
    }

    #[test]
    fn multilevel_group_and_chunk_btrees_scale_past_2k() {
        // Test > 32 * 8 = 256 links in one group (triggers multi-level Group B-tree)
        // and > 64 chunks in one dataset (triggers multi-level Chunk B-tree).
        let mut w = Hdf5Writer::new_in_memory().unwrap();
        for i in 0..300 {
            w.write_dataset_contiguous(&format!("/many/item_{i:04}"), DType::U32, &[], &(i as u32).to_le_bytes(), &[])
                .unwrap();
        }
        let big: Vec<i64> = (0..1000).map(|i| i * 7 - 500).collect();
        w.write_dataset_chunked(
            "/many/chunked_big",
            DType::I64,
            &[1000],
            &[10], // 100 chunks -> 2-level Chunk B-tree (> 64)
            &i64_le_bytes(&big),
            true,
            6,
            &[],
        )
        .unwrap();

        let bytes = w.finish_bytes().unwrap();
        let r = Hdf5Reader::open(&bytes).unwrap();
        let children = r.list_group("/many").unwrap();
        assert_eq!(children.len(), 301);
        assert_eq!(r.read_u32_scalar("/many/item_0299").unwrap(), 299);
        assert_eq!(r.read_u32_scalar("/many/item_0000").unwrap(), 0);
        assert_eq!(r.read_i64_vec("/many/chunked_big").unwrap(), big);
    }

    #[test]
    fn vtkhdf_multiframe_and_0d_fallback() {
        // 1. Multi-frame FE UnstructuredGrid export -> /VTKHDF/Steps
        let res = sample_spatial_case_result(4, 200);
        let p1 = std::env::temp_dir().join(format!("omp_test_vtkhdf_fe_{}.vtkhdf", std::process::id()));
        let sum = export_vtkhdf(&p1, &res, &VtkOptions::default()).unwrap();
        assert!(sum.bytes > 0);

        let raw1 = std::fs::read(&p1).unwrap();
        let _ = std::fs::remove_file(&p1);
        let r1 = Hdf5Reader::open(&raw1).unwrap();
        let root_attrs = r1.read_attrs("/VTKHDF").unwrap();
        assert_eq!(root_attrs.get("Version").and_then(|v| v.as_i64_slice()), Some(&[2i64, 1i64][..]));
        assert_eq!(root_attrs.get("Type").and_then(|v| v.as_str()), Some("UnstructuredGrid"));
        assert_eq!(r1.read_i64_vec("/VTKHDF/NumberOfPoints").unwrap(), vec![3]);
        assert_eq!(r1.read_i64_vec("/VTKHDF/NumberOfCells").unwrap(), vec![1]);
        assert_eq!(r1.read_i64_vec("/VTKHDF/Offsets").unwrap(), vec![0, 3]);
        assert_eq!(r1.read_u8_vec("/VTKHDF/Types").unwrap(), vec![5]);
        let steps_attrs = r1.read_attrs("/VTKHDF/Steps").unwrap();
        assert_eq!(steps_attrs.get("NSteps").and_then(|v| v.as_i64()), Some(4));
        assert_eq!(r1.read_f64_vec("/VTKHDF/Steps/Values").unwrap().len(), 4);
        assert_eq!(r1.read_i64_vec("/VTKHDF/Steps/PointOffsets").unwrap(), vec![0, 3, 6, 9]);
        assert_eq!(r1.read_i64_vec("/VTKHDF/Steps/PointDataOffsets/displacement").unwrap(), vec![0, 3, 6, 9]);
        assert_eq!(r1.read_f32_vec("/VTKHDF/PointData/displacement").unwrap().len(), 4 * 3 * 3);
        assert_eq!(r1.read_f32_vec("/VTKHDF/CellData/von_mises_stress_Pa").unwrap().len(), 4);
        assert_eq!(r1.read_f64_vec("/VTKHDF/FieldData/time").unwrap().len(), 200);
        assert_eq!(r1.read_i64_vec("/VTKHDF/Steps/FieldDataOffsets/time").unwrap(), vec![0, 0, 0, 0]);
        assert_eq!(
            r1.read_i64_vec("/VTKHDF/Steps/FieldDataSizes/time").unwrap(),
            vec![1, 200, 1, 200, 1, 200, 1, 200]
        );

        // 2. Pure 0D model (no spatial mesh) still writes valid VTKHDF with FieldData.
        let mut res0d = sample_spatial_case_result(0, 50);
        res0d.visuals.clear();
        res0d.frames.clear();
        let p2 = std::env::temp_dir().join(format!("omp_test_vtkhdf_0d_{}.vtkhdf", std::process::id()));
        export_vtkhdf(&p2, &res0d, &VtkOptions::default()).unwrap();
        let raw2 = std::fs::read(&p2).unwrap();
        let _ = std::fs::remove_file(&p2);
        let r2 = Hdf5Reader::open(&raw2).unwrap();
        assert_eq!(r2.read_i64_vec("/VTKHDF/NumberOfPoints").unwrap(), vec![0]);
        assert_eq!(r2.read_i64_vec("/VTKHDF/NumberOfCells").unwrap(), vec![0]);
        assert_eq!(r2.read_i64_vec("/VTKHDF/Offsets").unwrap(), vec![0]);
        assert_eq!(r2.read_f64_vec("/VTKHDF/FieldData/R1_voltage").unwrap().len(), 50);
    }

    #[test]
    fn vtkhdf_solid_fe_volume_cells_static_and_multiframe() {
        let mut res = sample_spatial_case_result(3, 10);
        let node_ids: Arc<Vec<i32>> = Arc::new((0..12).collect());
        res.visuals = vec![Visual::Mesh {
            comp: 10,
            src: NodeSrc::Global,
            nodes: node_ids.clone(),
            tris: Arc::new(vec![[0, 1, 2]]),
            tri_elem: Arc::new(vec![0]),
            lines: Arc::new(vec![]),
            color: [170, 170, 200],
            name: "Block".into(),
            stress: Some(0),
            scalar: false,
            efield: None,
            line_radius: 0.0,
        }];
        res.fe_volumes = vec![crate::result::FeVolumeCells {
            comp: 10,
            name: "Block".into(),
            src: NodeSrc::Global,
            nodes: node_ids,
            conn: Arc::new(vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
            offsets: Arc::new(vec![4, 12]),
            vtk_types: Arc::new(vec![10, 12]),
            elem_ids: Arc::new(vec![0, 1]),
        }];
        res.frames.clear();
        res.stress_tensors.clear();
        for fi in 0..3 {
            let dz = fi as f32 * 0.005;
            let nodes = vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0 + dz],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [3.0, 1.0, 0.0],
                [2.0, 1.0, 0.0],
                [2.0, 0.0, 1.0],
                [3.0, 0.0, 1.0],
                [3.0, 1.0, 1.0],
                [2.0, 1.0, 1.0 + dz],
            ];
            let s = 10.0e6 * (fi as f32 + 1.0);
            res.frames.push(Snapshot {
                t: fi as f64 * 0.1,
                nodes,
                stress: vec![vec![s, 2.0 * s]],
                ..Default::default()
            });
            res.stress_tensors.push(crate::result::StressTensorFrame {
                part: "Block".into(),
                t: fi as f64 * 0.1,
                tensors: vec![[s, 0.0, 0.0, 0.0, 0.0, 0.0], [2.0 * s, 0.0, 0.0, 0.0, 0.0, 0.0]],
                shell_resultants: vec![],
                max_vm: 2.0 * s as f64,
                max_elem: 1,
                max_pos: [2.5, 0.5, 0.5],
                ..Default::default()
            });
        }

        // Single-frame (static) export
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p_static = std::env::temp_dir().join(format!("omp_test_vtkhdf_vol_s_{}_{seq}.vtkhdf", std::process::id()));
        let opts_static = VtkOptions { frame: Some(2), ..Default::default() };
        export_vtkhdf(&p_static, &res, &opts_static).unwrap();
        let raw_s = std::fs::read(&p_static).unwrap();
        let _ = std::fs::remove_file(&p_static);
        let rs = Hdf5Reader::open(&raw_s).unwrap();
        assert_eq!(rs.read_u8_vec("/VTKHDF/Types").unwrap(), vec![10, 12]);
        assert_eq!(rs.read_i64_vec("/VTKHDF/Offsets").unwrap(), vec![0, 4, 12]);
        assert_eq!(rs.read_i64_vec("/VTKHDF/Connectivity").unwrap(), (0..12i64).collect::<Vec<_>>());
        assert_eq!(rs.read_f32_vec("/VTKHDF/CellData/stress_tensor_Pa").unwrap().len(), 12);
        assert_eq!(rs.read_f32_vec("/VTKHDF/CellData/sigma_1").unwrap(), vec![30.0e6, 60.0e6]);

        // Multi-frame temporal export -> /VTKHDF/Steps/CellDataOffsets/stress_tensor_Pa
        let seq2 = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p_multi = std::env::temp_dir().join(format!("omp_test_vtkhdf_vol_m_{}_{seq2}.vtkhdf", std::process::id()));
        export_vtkhdf(&p_multi, &res, &VtkOptions::default()).unwrap();
        let raw_m = std::fs::read(&p_multi).unwrap();
        let _ = std::fs::remove_file(&p_multi);
        let rm = Hdf5Reader::open(&raw_m).unwrap();
        assert_eq!(rm.read_u8_vec("/VTKHDF/Types").unwrap(), vec![10, 12]);
        assert_eq!(rm.read_i64_vec("/VTKHDF/Offsets").unwrap(), vec![0, 4, 12]);
        assert_eq!(rm.read_i64_vec("/VTKHDF/Steps/CellDataOffsets/stress_tensor_Pa").unwrap(), vec![0, 2, 4]);
        assert_eq!(rm.read_f32_vec("/VTKHDF/CellData/stress_tensor_Pa").unwrap().len(), 3 * 2 * 6);
        assert_eq!(rm.read_f32_vec("/VTKHDF/CellData/tresca").unwrap().len(), 3 * 2);
    }

    #[test]
    fn ompr_hdf5_roundtrip_and_smaller_than_gzip_json() {
        let mut proj = Project::default();
        proj.name = "HDF5 Roundtrip Test".into();
        let r0 = sample_spatial_case_result(10, 4000);

        let path = std::env::temp_dir().join(format!("omp_test_ompr_{}.ompr", std::process::id()));
        save_file_full(&path, &proj, Some(std::slice::from_ref(&r0)), None, None).unwrap();
        let hdf5_bytes = std::fs::read(&path).unwrap();
        assert!(is_hdf5_bytes(&hdf5_bytes));

        let (loaded_proj, loaded_res, opt_r, mc_r) = load_file_full(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded_proj, proj);
        assert!(opt_r.is_none());
        assert!(mc_r.is_none());
        assert_eq!(loaded_res.len(), 1);
        assert_eq!(loaded_res[0].time, r0.time);
        assert_eq!(loaded_res[0].data[0], r0.data[0]);
        // NaN preserved bit-for-bit in IEEE-754 binary array.
        assert!(loaded_res[0].data[1][0].is_nan());
        assert_eq!(&loaded_res[0].data[1][1..], &r0.data[1][1..]);
        assert_eq!(loaded_res[0].frames.len(), r0.frames.len());
        assert_eq!(loaded_res[0].metrics, r0.metrics);

        // Compare size against legacy gzip-compressed JSON of the same SavedModel.
        #[derive(serde::Serialize)]
        struct Legacy<'a> {
            format: &'static str,
            project: &'a Project,
            results: &'a [CaseResult],
        }
        let legacy = Legacy { format: crate::run::RESULTS_FORMAT, project: &proj, results: std::slice::from_ref(&r0) };
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), Compression::fast());
        serde_json::to_writer(&mut gz, &legacy).unwrap();
        let gz_bytes = gz.finish().unwrap();
        assert!(
            hdf5_bytes.len() < gz_bytes.len(),
            "expected HDF5 ({} B) smaller than gzip JSON ({} B)",
            hdf5_bytes.len(),
            gz_bytes.len()
        );
    }

    #[test]
    fn ompr_binary_frames_and_legacy_json_fallback_roundtrip() {
        let mut proj = Project::default();
        proj.name = "Binary Frame Roundtrip".into();
        let mut r0 = sample_spatial_case_result(6, 120);
        r0.frames[2].bodies = vec![[1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0]];
        r0.frames[2].contacts = vec![[0.1, 0.2, 0.3, 10.0, 20.0, 30.0]];
        r0.frames[2].scalars = vec![42.5, f64::NAN];
        r0.flow_frames = vec![crate::gas::viz::FlowFrame {
            t: 0.01,
            pipes: vec![vec![101_325.0, 300.0, 5.0, 1.18, 347.0]],
            pipe_x: vec![vec![0.79, 0.21]],
            vols: vec![[1.1e5, 310.0, 1.2, 0.0, 0.0]],
            vol_x: vec![vec![0.79, 0.21]],
            flows: vec![[0.02, 1.0, 0.5]],
            cyls: vec![],
            rotors: vec![],
            shafts: vec![1.25],
            mics: vec![0.01],
            ecus: vec![vec![1500.0, f32::NAN]],
            sparks: vec![],
        }];
        r0.sensor_raw = vec![
            crate::sensors::SensorRawCapture {
                comp: "Cam1".into(),
                kind: "sens_camera".into(),
                data: crate::sensors::SensorRawData::CameraRgba(vec![crate::sensors::CameraRgbaFrame {
                    t: 0.01,
                    width: 2,
                    height: 1,
                    rgba: vec![255, 0, 128, 255, 10, 20, 30, 255],
                }]),
                comp_id: 0,
                body_idx: -1,
                mount_offset: [0.0; 3],
                mount_quat: [1.0, 0.0, 0.0, 0.0],
                fov_deg: 0.0,
                aspect: 0.0,
                max_range: 0.0,
                exposure_label: String::new(),
                vision_overlays: Vec::new(),
            },
            crate::sensors::SensorRawCapture {
                comp: "Lidar1".into(),
                kind: "sens_lidar".into(),
                data: crate::sensors::SensorRawData::Lidar(vec![crate::sensors::LidarPointCloud {
                    t: 0.02,
                    points: vec![[1.0, 2.0, 3.0, 0.75], [-0.5, 0.0, 4.0, 0.5]],
                    sensor_pos: [0.0; 3],
                    sensor_quat: [1.0, 0.0, 0.0, 0.0],
                }]),
                comp_id: 0,
                body_idx: -1,
                mount_offset: [0.0; 3],
                mount_quat: [1.0, 0.0, 0.0, 0.0],
                fov_deg: 0.0,
                aspect: 0.0,
                max_range: 0.0,
                exposure_label: String::new(),
                vision_overlays: Vec::new(),
            },
        ];
        r0.mag = Some(crate::mag::viz::MagViz {
            domains: vec![crate::mag::viz::MagDomainViz {
                comp: "Mag2D".into(),
                nodes: vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                tris: vec![[0, 1, 2]],
                elem_region: vec![0],
                region_names: vec!["Air".into()],
                frames: vec![crate::mag::viz::MagFrame {
                    t: 0.01,
                    potential: vec![0.1, 0.2, 0.3],
                    bx: vec![0.5],
                    by: vec![-0.25],
                    hx: vec![400.0],
                    hy: vec![-200.0],
                    j_mag: vec![1e5],
                    loss_density: vec![10.0],
                    energy_density: vec![125.0],
                    rotor_angle: 0.2,
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        });
        r0.mag_3d = Some(crate::mag::viz::Mag3dViz {
            domains: vec![crate::mag::viz::Mag3dDomainViz {
                comp: "Mag3D".into(),
                verts: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                tets: vec![[0, 1, 2, 3]],
                elem_region: vec![0],
                region_names: vec!["Air".into()],
                frames: vec![crate::mag::viz::Mag3dFrame::from_slices(
                    0.01,
                    None,
                    &[0.1, 0.2, 0.3, 0.4],
                    &[0.8],
                    &[0.1],
                    &[-0.2],
                    &[0.0],
                    &[0.0],
                )],
                ..Default::default()
            }],
            ..Default::default()
        });

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("omp_test_bin_ompr_{}_{seq}.ompr", std::process::id()));
        save_ompr_hdf5(&path, &proj, std::slice::from_ref(&r0), None, None).unwrap();
        let raw = std::fs::read(&path).unwrap();

        // 1. Verify heavy arrays were stripped out of meta_json and written to binary HDF5 datasets.
        let rd = Hdf5Reader::open(&raw).unwrap();
        let meta_val: serde_json::Value =
            serde_json::from_slice(&rd.read_u8_vec("/omp/cases/case_0/meta_json").unwrap()).unwrap();
        assert_eq!(meta_val["frames"].as_array().map(Vec::len), Some(0));
        assert!(meta_val.get("flow_frames").and_then(|v| v.as_array()).is_none_or(Vec::is_empty));
        assert!(meta_val.get("sensor_raw").and_then(|v| v.as_array()).is_none_or(Vec::is_empty));
        assert_eq!(meta_val["mag"]["domains"][0]["frames"].as_array().map(Vec::len), Some(0));
        assert_eq!(meta_val["mag_3d"]["domains"][0]["frames"].as_array().map(Vec::len), Some(0));
        assert!(rd.exists("/omp/cases/case_0/store/frames/blob"));
        assert!(rd.exists("/omp/cases/case_0/flow_frames/blob"));
        assert!(rd.exists("/omp/cases/case_0/sensor_raw/s0000/data"));
        assert!(rd.exists("/omp/cases/case_0/mag_frames/d0000/blob"));
        assert!(rd.exists("/omp/cases/case_0/mag3d_frames/d0000/blob"));

        // 2. Round-trip via both in-memory load_ompr_hdf5 and file-based load_ompr_hdf5_paged.
        for (_, loaded_cases, _, _) in [load_ompr_hdf5(&raw).unwrap(), load_ompr_hdf5_paged(&path).unwrap()] {
            assert_eq!(loaded_cases.len(), 1);
            let lr = &loaded_cases[0];
            assert_eq!(lr.time, r0.time);
            assert_eq!(lr.data[0], r0.data[0]);
            assert!(lr.data[1][0].is_nan());
            assert_eq!(&lr.data[1][1..], &r0.data[1][1..]);
            assert_eq!(lr.metrics, r0.metrics);
            assert_eq!(lr.frames.len(), r0.frames.len());
            assert_eq!(lr.frames[2].nodes, r0.frames[2].nodes);
            assert_eq!(lr.frames[2].stress, r0.frames[2].stress);
            assert_eq!(lr.frames[2].bodies, r0.frames[2].bodies);
            assert_eq!(lr.frames[2].contacts, r0.frames[2].contacts);
            assert!(lr.frames[2].scalars[1].is_nan());
            assert_eq!(lr.flow_frames.len(), 1);
            assert_eq!(lr.flow_frames[0].pipes, r0.flow_frames[0].pipes);
            assert!(lr.flow_frames[0].ecus[0][1].is_nan());
            assert_eq!(lr.sensor_raw.len(), 2);
            match &lr.sensor_raw[0].data {
                crate::sensors::SensorRawData::CameraRgba(fs) => {
                    assert_eq!(fs[0].rgba, vec![255, 0, 128, 255, 10, 20, 30, 255]);
                }
                _ => panic!("expected CameraRgba"),
            }
            match &lr.sensor_raw[1].data {
                crate::sensors::SensorRawData::Lidar(ls) => {
                    assert_eq!(ls[0].points, vec![[1.0, 2.0, 3.0, 0.75], [-0.5, 0.0, 4.0, 0.5]]);
                }
                _ => panic!("expected Lidar"),
            }
            assert_eq!(lr.mag.as_ref().unwrap().domains[0].frames.len(), 1);
            assert_eq!(lr.mag.as_ref().unwrap().domains[0].frames[0].bx, vec![0.5]);
            assert_eq!(lr.mag_3d.as_ref().unwrap().domains[0].frames.len(), 1);
            assert_eq!(lr.mag_3d.as_ref().unwrap().domains[0].frames[0].bx.q, r0.mag_3d.as_ref().unwrap().domains[0].frames[0].bx.q);
        }
        let _ = std::fs::remove_file(&path);

        // 3. Legacy JSON-frames fallback: .ompr file with frames embedded inside meta_json and no /store group.
        // (JSON cannot represent NaN inside plain Vec<f64>/Vec<f32>, so sanitize NaNs in the synthetic legacy copy.)
        let mut legacy_case = r0.clone();
        legacy_case.time.clear();
        legacy_case.data.clear();
        legacy_case.frames[2].scalars = vec![42.5, 0.0];
        legacy_case.flow_frames[0].ecus = vec![vec![1500.0, 0.0]];
        let legacy_meta = serde_json::to_vec(&legacy_case).unwrap();
        let proj_json = serde_json::to_vec(&proj).unwrap();
        let mut lw = Hdf5Writer::new_in_memory().unwrap();
        lw.ensure_group("/omp/cases/case_0/channels").unwrap();
        lw.write_dataset_auto("/omp/format_version", DType::U32, &[], &OMPR_HDF5_FORMAT_VERSION.to_le_bytes(), &[]).unwrap();
        lw.write_dataset_auto("/omp/num_cases", DType::U32, &[], &1u32.to_le_bytes(), &[]).unwrap();
        lw.write_dataset_auto("/omp/project_json", DType::U8, &[proj_json.len() as u64], &proj_json, &[]).unwrap();
        lw.write_dataset_auto("/omp/cases/case_0/time", DType::F64, &[r0.time.len() as u64], &f64_le_bytes(&r0.time), &[]).unwrap();
        lw.write_dataset_auto("/omp/cases/case_0/meta_json", DType::U8, &[legacy_meta.len() as u64], &legacy_meta, &[]).unwrap();
        for (k, col) in r0.data.iter().enumerate() {
            lw.write_dataset_auto(
                &format!("/omp/cases/case_0/channels/c{k:04}"),
                DType::F64,
                &[col.len() as u64],
                &f64_le_bytes(col),
                &[("index", AttrValue::U64(k as u64))],
            )
            .unwrap();
        }
        let legacy_bytes = lw.finish_bytes().unwrap();
        let (lp, lres, _, _) = load_ompr_hdf5(&legacy_bytes).unwrap();
        assert_eq!(lp, proj);
        assert_eq!(lres.len(), 1);
        assert_eq!(lres[0].time, r0.time);
        assert_eq!(lres[0].data[0], r0.data[0]);
        assert_eq!(lres[0].metrics, r0.metrics);
        assert_eq!(lres[0].frames.len(), r0.frames.len());
        assert_eq!(lres[0].frames[2].nodes, r0.frames[2].nodes);
        assert_eq!(lres[0].flow_frames.len(), 1);
        assert_eq!(lres[0].sensor_raw.len(), 2);
        assert_eq!(lres[0].mag.as_ref().unwrap().domains[0].frames.len(), 1);
        assert_eq!(lres[0].mag_3d.as_ref().unwrap().domains[0].frames.len(), 1);
    }

    #[test]
    fn random_access_file_chunked_read_matches_in_memory_bit_for_bit() {
        let tmp_path = std::env::temp_dir().join(format!(
            "omp_test_hdf5_randaccess_{}_{}.h5",
            std::process::id(),
            TMP_SEQ.fetch_add(1, Ordering::Relaxed)
        ));

        // 1D multi-chunk (> 64 chunks => 2-level Chunk B-tree), 2D multi-chunk, and 3D sub-chunked.
        let arr1d: Vec<f64> = (0..1000).map(|i| if i == 333 { f64::NAN } else { (i as f64) * 0.25 - 42.5 }).collect();
        let arr2d: Vec<f32> = (0..(137 * 5)).map(|i| (i as f32) * 0.125 - 7.0).collect();
        let arr3d: Vec<i64> = (0..(15 * 6 * 5)).map(|i| i as i64 * 13 - 200).collect();

        {
            let file = File::create(&tmp_path).unwrap();
            let mut w = Hdf5Writer::new(BufWriter::new(file)).unwrap();
            w.write_dataset_chunked(
                "/data/wave",
                DType::F64,
                &[1000],
                &[13], // 77 chunks -> 2-level Chunk B-tree
                &f64_le_bytes(&arr1d),
                true,
                6,
                &[("unit", AttrValue::Str("V".into()))],
            )
            .unwrap();
            w.write_dataset_chunked(
                "/data/grid2d",
                DType::F32,
                &[137, 5],
                &[17, 5],
                &f32_le_bytes(&arr2d),
                true,
                1,
                &[],
            )
            .unwrap();
            w.write_dataset_chunked(
                "/data/cube3d",
                DType::I64,
                &[15, 6, 5],
                &[4, 3, 2], // sub-chunked on ALL 3 axes
                &i64_le_bytes(&arr3d),
                true,
                6,
                &[],
            )
            .unwrap();
            w.write_dataset_contiguous(
                "/data/small",
                DType::U64,
                &[4],
                &[10u64, 20, 30, 40].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
                &[],
            )
            .unwrap();
            w.finish().unwrap();
        }

        // Reference in-memory Hdf5Reader.
        let full_bytes = std::fs::read(&tmp_path).unwrap();
        let mem_reader = Hdf5Reader::open(&full_bytes).unwrap();
        let (_, _, ref_1d_raw, _) = mem_reader.read_dataset_raw("/data/wave").unwrap();
        let (_, _, ref_2d_raw, _) = mem_reader.read_dataset_raw("/data/grid2d").unwrap();
        let (_, _, ref_3d_raw, _) = mem_reader.read_dataset_raw("/data/cube3d").unwrap();

        // Seekable File-backed reader (never calls std::fs::read).
        let ra = Hdf5RandomAccessReader::open_file(&tmp_path).unwrap();
        let idx1 = ra.index_dataset("/data/wave").unwrap();
        let idx2 = ra.index_dataset("/data/grid2d").unwrap();
        let idx3 = ra.index_dataset("/data/cube3d").unwrap();
        let idx_small = ra.index_dataset("/data/small").unwrap();

        assert_eq!(idx1.chunk_count(), 77);
        assert_eq!(idx1.dims(), &[1000]);
        assert_eq!(idx1.chunk_dims(), &[13]);
        assert_eq!(idx1.attrs().get("unit").and_then(|v| v.as_str()), Some("V"));

        // Full read bit-for-bit equality (including NaN bit pattern!).
        assert_eq!(ra.read_rows_raw(&idx1, 0..1000).unwrap(), ref_1d_raw);
        assert_eq!(ra.read_rows_raw(&idx2, 0..137).unwrap(), ref_2d_raw);
        assert_eq!(ra.read_rows_raw(&idx3, 0..15).unwrap(), ref_3d_raw);
        assert_eq!(ra.read_u64_slice(&idx_small, 1..4).unwrap(), vec![20, 30, 40]);

        // Cross-chunk random slices on 1D, 2D, and 3D sub-chunked datasets.
        for range in [0..1, 12..15, 330..340, 995..1000, 100..100] {
            let got = ra.read_rows_raw(&idx1, range.clone()).unwrap();
            assert_eq!(got, ref_1d_raw[range.start * 8..range.end * 8]);
        }
        for range in [0..5, 16..35, 130..137] {
            let got = ra.read_rows_raw(&idx2, range.clone()).unwrap();
            let rb = 5 * 4;
            assert_eq!(got, ref_2d_raw[range.start * rb..range.end * rb]);
        }
        for range in [0..4, 3..9, 11..15] {
            let got = ra.read_rows_raw(&idx3, range.clone()).unwrap();
            let rb = 6 * 5 * 8;
            assert_eq!(got, ref_3d_raw[range.start * rb..range.end * rb]);
        }

        // Verify direct `std::fs::File` source works on Unix/Windows.
        #[cfg(any(unix, windows))]
        {
            let direct = Hdf5RandomAccessReader::open(File::open(&tmp_path).unwrap()).unwrap();
            let idx_direct = direct.index_dataset("/data/wave").unwrap();
            assert_eq!(direct.read_rows_raw(&idx_direct, 500..520).unwrap(), ref_1d_raw[500 * 8..520 * 8]);
        }

        // Verify positional I/O touches only overlapping chunks (not the entire file).
        struct CountingSource {
            inner: FileHdf5Source,
            bytes_read: AtomicU64,
        }
        impl Hdf5Source for CountingSource {
            fn len(&self) -> u64 {
                self.inner.len()
            }
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), String> {
                self.bytes_read.fetch_add(buf.len() as u64, Ordering::Relaxed);
                self.inner.read_exact_at(offset, buf)
            }
        }
        let counting =
            CountingSource { inner: FileHdf5Source::open(&tmp_path).unwrap(), bytes_read: AtomicU64::new(0) };
        let ra_count = Hdf5RandomAccessReader::open(counting).unwrap();
        let idx_c = ra_count.index_dataset("/data/wave").unwrap();
        ra_count.source().bytes_read.store(0, Ordering::Relaxed);
        let one_slice = ra_count.read_f64_slice(&idx_c, 500..505).unwrap();
        assert_eq!(one_slice.len(), 5);
        assert_eq!(one_slice[0], arr1d[500]);
        let read_for_slice = ra_count.source().bytes_read.load(Ordering::Relaxed);
        assert!(
            read_for_slice < (full_bytes.len() as u64) / 4,
            "expected random slice read ({read_for_slice} B) to be much smaller than file ({} B)",
            full_bytes.len()
        );

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn resizable_chunk_stream_interleaved_roundtrip() {
        let mut w = Hdf5Writer::new_in_memory().unwrap();
        let mut s_time = ResizableChunkStream::new("/stream/time", DType::F64, &[], Some(32), 1, vec![]).unwrap();
        let mut s_vec = ResizableChunkStream::new("/stream/pts", DType::F32, &[3], Some(16), 1, vec![]).unwrap();
        let mut s_empty = ResizableChunkStream::new("/stream/empty", DType::F64, &[], Some(16), 1, vec![]).unwrap();
        let mut s_small = ResizableChunkStream::new("/stream/small", DType::U64, &[], Some(64), 1, vec![]).unwrap();

        let mut expected_time = Vec::new();
        let mut expected_pts = Vec::new();
        for step in 0..105 {
            let t = step as f64 * 0.01;
            expected_time.push(t);
            s_time.push_rows(&mut w, &t.to_le_bytes()).unwrap();

            let p = [step as f32, -(step as f32) * 0.5, 1.25];
            expected_pts.extend_from_slice(&p);
            let mut pb = [0u8; 12];
            pb[0..4].copy_from_slice(&p[0].to_le_bytes());
            pb[4..8].copy_from_slice(&p[1].to_le_bytes());
            pb[8..12].copy_from_slice(&p[2].to_le_bytes());
            s_vec.push_rows(&mut w, &pb).unwrap();
        }
        s_small.push_rows(&mut w, &[7u64, 11, 13].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();

        assert_eq!(s_time.rows_written(), 105);
        assert_eq!(s_empty.rows_written(), 0);
        s_time.finish(&mut w).unwrap();
        s_vec.finish(&mut w).unwrap();
        s_empty.finish(&mut w).unwrap();
        s_small.finish(&mut w).unwrap();

        let bytes = w.finish_bytes().unwrap();
        let ra = Hdf5RandomAccessReader::open(bytes.as_slice()).unwrap();
        let idx_t = ra.index_dataset("/stream/time").unwrap();
        let idx_p = ra.index_dataset("/stream/pts").unwrap();
        assert_eq!(idx_t.dims(), &[105]);
        assert_eq!(idx_t.chunk_dims(), &[32]);
        assert_eq!(idx_p.dims(), &[105, 3]);
        assert_eq!(idx_p.chunk_dims(), &[16, 3]);
        assert_eq!(ra.read_f64_slice(&idx_t, 0..105).unwrap(), expected_time);
        assert_eq!(ra.read_f64_slice(&idx_t, 30..40).unwrap(), expected_time[30..40]);
        assert_eq!(ra.read_f32_slice(&idx_p, 15..20).unwrap(), expected_pts[15 * 3..20 * 3]);
        assert_eq!(ra.read_f64_vec("/stream/empty").unwrap(), Vec::<f64>::new());
        assert_eq!(ra.read_u64_vec("/stream/small").unwrap(), vec![7, 11, 13]);
    }

    #[test]
    fn vtkhdf_multi_case_and_all_domains_export() {
        let mut r0 = sample_spatial_case_result(2, 10);
        r0.case = 0;
        r0.case_name = "Base".into();
        let mut r1 = sample_spatial_case_result(2, 10);
        r1.case = 1;
        r1.case_name = "Hot".into();

        // Multi-case VTKHDF: /VTKHDF for case 0 + /omp_cases/case_0/VTKHDF & case_1/VTKHDF
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p_mc = std::env::temp_dir().join(format!("omp_test_vtkhdf_mc_{}_{seq}.vtkhdf", std::process::id()));
        let sum = export_vtkhdf_cases(&p_mc, &[r0.clone(), r1], &VtkOptions::default()).unwrap();
        assert!(sum.bytes > 0);
        let raw = std::fs::read(&p_mc).unwrap();
        let _ = std::fs::remove_file(&p_mc);
        let rd = Hdf5Reader::open(&raw).unwrap();
        assert!(rd.exists("/VTKHDF/Points"));
        assert!(rd.exists("/omp_cases/case_0/VTKHDF/Points"));
        assert!(rd.exists("/omp_cases/case_1/VTKHDF/Points"));
        let c1_attrs = rd.read_attrs("/omp_cases/case_1").unwrap();
        assert_eq!(c1_attrs.get("case_name").and_then(|v| v.as_str()), Some("Hot"));

        // Rotating 2D magnetics + H_im_Am + multi-domain all-domains export
        r0.mag = Some(crate::mag::viz::MagViz {
            domains: vec![crate::mag::viz::MagDomainViz {
                comp: "Motor (rotor)".into(),
                nodes: vec![[1.0, 0.0], [2.0, 0.0], [1.0, 1.0]],
                tris: vec![[0, 1, 2]],
                elem_region: vec![0],
                region_names: vec!["Rotor".into()],
                frames: vec![
                    crate::mag::viz::MagFrame {
                        t: 0.0,
                        potential: vec![0.1, 0.2, 0.3],
                        bx: vec![1.0],
                        by: vec![0.0],
                        hx: vec![100.0],
                        hy: vec![0.0],
                        hx_im: vec![10.0],
                        hy_im: vec![20.0],
                        rotor_angle: 0.0,
                        ..Default::default()
                    },
                    crate::mag::viz::MagFrame {
                        t: 0.01,
                        potential: vec![0.1, 0.2, 0.3],
                        bx: vec![1.0],
                        by: vec![0.0],
                        hx: vec![100.0],
                        hy: vec![0.0],
                        hx_im: vec![10.0],
                        hy_im: vec![20.0],
                        rotor_angle: std::f64::consts::FRAC_PI_2,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }],
            ..Default::default()
        });

        let seq2 = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p_all = std::env::temp_dir().join(format!("omp_test_vtkhdf_all_{}_{seq2}.vtkhdf", std::process::id()));
        let sum_all = export_vtkhdf_all_domains(&p_all, &r0, &VtkOptions::default()).unwrap();
        assert!(sum_all.bytes > 0);
        let raw_all = std::fs::read(&p_all).unwrap();
        let _ = std::fs::remove_file(&p_all);
        let rd_all = Hdf5Reader::open(&raw_all).unwrap();
        assert!(rd_all.exists("/VTKHDF/Points"));
        assert!(rd_all.exists("/omp_domains/mag2d_Motor_rotor/VTKHDF/CellData/H_im_Am"));
        assert_eq!(
            rd_all.read_i64_vec("/omp_domains/mag2d_Motor_rotor/VTKHDF/Steps/PointOffsets").unwrap(),
            vec![0, 3]
        );
    }

    #[test]
    fn vtkhdf_variable_count_particles_nozzle_and_harmonics() {
        let mut res = sample_spatial_case_result(0, 5);
        res.visuals.clear();
        res.frames = vec![
            Snapshot { t: 0.0, particles: vec![vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], ..Default::default() },
            Snapshot {
                t: 0.1,
                particles: vec![vec![[0.1, 0.0, 0.0], [1.1, 0.0, 0.0], [2.0, 0.0, 0.0]]],
                ..Default::default()
            },
        ];
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p_pt = std::env::temp_dir().join(format!("omp_test_vtkhdf_pts_{}_{seq}.vtkhdf", std::process::id()));
        let opts = VtkExtendedOptions {
            vtk: VtkOptions::default(),
            source_ext: Some(VtkExtendedSource::Particles),
            mode_index: None,
        };
        export_vtkhdf_ext(&p_pt, &res, &opts).unwrap();
        let raw = std::fs::read(&p_pt).unwrap();
        let _ = std::fs::remove_file(&p_pt);
        let rd = Hdf5Reader::open(&raw).unwrap();
        assert_eq!(rd.read_i64_vec("/VTKHDF/NumberOfPoints").unwrap(), vec![2, 3]);
        assert_eq!(rd.read_i64_vec("/VTKHDF/Steps/PointOffsets").unwrap(), vec![0, 2]);
        assert_eq!(rd.read_u8_vec("/VTKHDF/Types").unwrap(), vec![1, 1, 1, 1, 1]);
    }
}
