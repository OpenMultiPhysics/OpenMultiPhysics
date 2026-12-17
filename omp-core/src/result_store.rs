//! Scalable result storage (`ResultStore`), streaming spill-to-HDF5 sink, byte-budgeted LRU
//! frame cache, and typed per-domain result sections (`DomainSections`).
//!
//! # Architecture (`services` layer)
//!
//! * [`StoreKey`] replaces raw slice pointer addresses (`.as_ptr()`) with a monotonic
//!   `(store_id, generation)` handle that stays valid across lazy and paged backends.
//! * [`StoreStats`] tracks sample/frame counts, per-channel running summaries, 3D field bounds,
//!   and estimated RAM / spilled disk byte footprints incrementally during writes so viewers and
//!   CLI inspection commands do not have to scan multi-GB archives.
//! * [`DomainResult`] and [`DomainSections`] store heterogeneous domain-specific payloads in a
//!   deterministic `BTreeMap<String, SectionSlot>` with compile-time typed access, copy-on-write
//!   cloning, lazy JSON deserialization, and lazy HDF5 section loading.
//! * [`ResultStore`] abstracts over [`InMemoryStore`] (zero-copy fast path below
//!   `OMP_RESULT_SPILL_MB`) and [`FileBackedStore`] (chunked HDF5 random-access backend using
//!   [`Hdf5RandomAccessReader`] + [`DatasetChunkIndex`] + a byte-budgeted [`FrameLruCache`]).
//! * [`SpillingResultSink`] starts in RAM and transparently streams chunks to disk via
//!   interleaved [`ResizableChunkStream`] writers once the configured RAM budget is exceeded.

use crate::io::hdf5::{
    AttrValue, DType, DatasetChunkIndex, FileHdf5Source, Hdf5RandomAccessReader, Hdf5Source, Hdf5Writer,
    ResizableChunkStream,
};
use crate::result::{Snapshot, SoilAccum, TerrainTile, soil_at as replay_soil_at};
use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

// ===========================================================================
// Constants & Configuration Helpers
// ===========================================================================

/// Environment variable overriding the automatic RAM-to-HDF5 spill threshold (in MiB; `0` = disabled).
pub const SPILL_THRESHOLD_ENV: &str = "OMP_RESULT_SPILL_MB";
/// Minimum automatic RAM-to-HDF5 spill threshold (512 MiB).
pub const MIN_AUTO_SPILL_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum automatic RAM-to-HDF5 spill threshold (2 GiB).
pub const MAX_AUTO_SPILL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Default spill threshold floor in MiB.
pub const DEFAULT_SPILL_THRESHOLD_MB: u64 = 512;

/// Environment variable overriding the [`FileBackedStore`] decoded-frame LRU cache budget (MiB).
pub const CACHE_BUDGET_ENV: &str = "OMP_RESULT_CACHE_MB";
/// Default LRU frame cache budget (64 MiB).
pub const DEFAULT_CACHE_BUDGET_MB: u64 = 64;

/// Binary schema version written under `/omp_store/format_version`.
pub const RESULT_STORE_FORMAT_VERSION: u32 = 1;

const SNAPSHOT_BIN_MAGIC: &[u8; 4] = b"OMPS";
const SNAPSHOT_BIN_VERSION: u32 = 1;
const FLOW_FRAME_BIN_MAGIC: &[u8; 4] = b"OMPF";
const FLOW_FRAME_BIN_VERSION: u32 = 1;
const MAG_FRAME_BIN_MAGIC: &[u8; 4] = b"OMPM";
const MAG_FRAME_BIN_VERSION: u32 = 2;
const MAG3D_FRAME_BIN_MAGIC: &[u8; 4] = b"OMP3";
const MAG3D_FRAME_BIN_VERSION: u32 = 1;
const DEFAULT_CHANNEL_CHUNK_ELEMS: usize = 65_536;
const DEFAULT_FRAME_BLOB_CHUNK_BYTES: usize = 256 * 1024;
const DEFAULT_STREAM_DEFLATE_LEVEL: u32 = 1;
const SOIL_KEYFRAME_STRIDE: usize = 64;

static NEXT_STORE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SPILL_SEQ: AtomicU64 = AtomicU64::new(0);

/// Computes the automatic RAM-adaptive spill threshold from host free RAM:
/// `min(2 GiB, max(512 MiB, 25% of available_ram_bytes))`.
pub fn auto_spill_threshold_bytes_for(available_ram_bytes: u64) -> u64 {
    (available_ram_bytes / 4).clamp(MIN_AUTO_SPILL_BYTES, MAX_AUTO_SPILL_BYTES)
}

/// Returns the effective RAM-to-HDF5 spill threshold in bytes, or `None` when explicitly disabled
/// via `OMP_RESULT_SPILL_MB=0`.
///
/// * `OMP_RESULT_SPILL_MB=0` — disables automatic spilling (`None`).
/// * `OMP_RESULT_SPILL_MB=N` (`N > 0`) — fixed `N` MiB threshold.
/// * Unset — automatic RAM-adaptive threshold `min(2 GiB, max(512 MiB, 25% of available free RAM))`.
pub fn effective_spill_threshold_bytes() -> Option<u64> {
    if let Ok(raw) = std::env::var(SPILL_THRESHOLD_ENV)
        && let Ok(mb) = raw.trim().parse::<u64>()
    {
        return (mb > 0).then(|| mb.saturating_mul(1024 * 1024));
    }
    Some(auto_spill_threshold_bytes_for(crate::preflight::available_ram_bytes()))
}

/// Returns the configured spill threshold in bytes (`u64::MAX` when disabled via `OMP_RESULT_SPILL_MB=0`).
pub fn spill_threshold_bytes() -> u64 {
    effective_spill_threshold_bytes().unwrap_or(u64::MAX)
}

/// Returns the configured LRU cache byte budget (from `OMP_RESULT_CACHE_MB`, default 64 MiB).
pub fn cache_budget_bytes() -> usize {
    let mb = std::env::var(CACHE_BUDGET_ENV)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CACHE_BUDGET_MB)
        .max(1);
    (mb.saturating_mul(1024 * 1024)).min(usize::MAX as u64) as usize
}

fn next_temp_spill_path(dir: Option<&Path>) -> PathBuf {
    let base = dir.map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let seq = NEXT_SPILL_SEQ.fetch_add(1, Ordering::Relaxed);
    base.join(format!("omp-spill-{}-{seq}.ompr", std::process::id()))
}

// ===========================================================================
// StoreKey — Stable Monotonic Cache Identity
// ===========================================================================

/// Stable `(store_id, generation)` identity replacing raw `.as_ptr()` cache keys.
///
/// Each store instance receives a process-wide unique `store_id` (`self.0 >= 1`), and every
/// mutating append increments `generation` (`self.1`). Consumers can safely key derived caches
/// on `StoreKey` regardless of whether frames live in RAM or are paged on demand from HDF5.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct StoreKey(pub u64, pub u64);

impl StoreKey {
    /// Allocates a new unique store identity with generation `0`.
    pub fn fresh() -> Self {
        Self(NEXT_STORE_ID.fetch_add(1, Ordering::Relaxed), 0)
    }

    /// Unique store identifier.
    #[inline]
    pub fn store_id(self) -> u64 {
        self.0
    }

    /// Monotonic mutation generation for this store.
    #[inline]
    pub fn generation(self) -> u64 {
        self.1
    }

    /// Returns the same `store_id` with `generation` incremented by 1.
    #[inline]
    pub fn next_generation(self) -> Self {
        Self(self.0, self.1.wrapping_add(1))
    }
}

// ===========================================================================
// StoreStats — Incremental Summary Statistics
// ===========================================================================

/// Incremental per-channel scalar statistics maintained during result writes.
///
/// All fields are kept finite (never `NaN` or `±Inf`) so the summary round-trips cleanly
/// through standard JSON metadata datasets.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ChannelSummary {
    pub min: f64,
    pub max: f64,
    pub final_val: f64,
    pub sum: f64,
    pub sum_sq: f64,
    pub finite_count: u64,
}

impl ChannelSummary {
    /// Incorporates one sample `v` into the running summary (non-finite values are skipped).
    pub fn push(&mut self, v: f64) {
        if !v.is_finite() {
            return;
        }
        if self.finite_count == 0 {
            self.min = v;
            self.max = v;
        } else {
            if v < self.min {
                self.min = v;
            }
            if v > self.max {
                self.max = v;
            }
        }
        self.final_val = v;
        self.sum += v;
        self.sum_sq += v * v;
        self.finite_count += 1;
    }

    /// Arithmetic mean over all finite samples, or `None` if no finite samples were observed.
    pub fn mean(&self) -> Option<f64> {
        (self.finite_count > 0).then(|| self.sum / self.finite_count as f64)
    }

    /// Root-mean-square over all finite samples, or `None` if no finite samples were observed.
    pub fn rms(&self) -> Option<f64> {
        (self.finite_count > 0).then(|| (self.sum_sq / self.finite_count as f64).sqrt())
    }
}

/// Incremental metadata & footprint statistics for a [`ResultStore`].
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StoreStats {
    pub n_samples: usize,
    pub n_channels: usize,
    pub n_frames: usize,
    pub t_min: f64,
    pub t_max: f64,
    pub estimated_ram_bytes: u64,
    pub spilled_disk_bytes: u64,
    #[serde(default)]
    pub channel_stats: Vec<ChannelSummary>,
    #[serde(default)]
    pub has_stress: bool,
    #[serde(default)]
    pub has_contacts: bool,
    #[serde(default)]
    pub has_soil: bool,
    #[serde(default)]
    pub stress_range: Option<(f32, f32)>,
    #[serde(default)]
    pub field_range: Option<(f32, f32)>,
    #[serde(default)]
    pub temp_range: Option<(f32, f32)>,
    #[serde(default)]
    pub efield_range: Option<(f32, f32)>,
    #[serde(default)]
    pub plastic_range: Option<(f32, f32)>,
}

fn extend_range_f32(slot: &mut Option<(f32, f32)>, v: f32) {
    if !v.is_finite() {
        return;
    }
    match slot {
        Some((lo, hi)) => {
            if v < *lo {
                *lo = v;
            }
            if v > *hi {
                *hi = v;
            }
        }
        None => *slot = Some((v, v)),
    }
}

impl StoreStats {
    /// Estimates the in-memory payload size of one [`Snapshot`] in bytes.
    pub fn approx_snapshot_bytes(snap: &Snapshot) -> u64 {
        let mut bytes: usize = std::mem::size_of::<Snapshot>();
        bytes += snap.bodies.len() * std::mem::size_of::<[f64; 7]>();
        bytes += snap.nodes.len() * std::mem::size_of::<[f32; 3]>();
        for part in &snap.mp {
            bytes += std::mem::size_of::<Vec<[f32; 4]>>() + part.len() * std::mem::size_of::<[f32; 4]>();
        }
        bytes += snap.field.len() * std::mem::size_of::<f32>();
        for part in &snap.stress {
            bytes += std::mem::size_of::<Vec<f32>>() + part.len() * std::mem::size_of::<f32>();
        }
        bytes += snap.arrows.len() * std::mem::size_of::<[f32; 6]>();
        bytes += snap.contacts.len() * std::mem::size_of::<[f32; 6]>();
        for cloud in &snap.particles {
            bytes += std::mem::size_of::<Vec<[f32; 3]>>() + cloud.len() * std::mem::size_of::<[f32; 3]>();
        }
        for terrain in &snap.soil {
            bytes += std::mem::size_of::<Vec<TerrainTile>>();
            for tile in terrain {
                bytes += std::mem::size_of::<TerrainTile>() + tile.h.len() * std::mem::size_of::<f32>();
            }
        }
        for part in &snap.efield {
            bytes += std::mem::size_of::<Vec<f32>>() + part.len() * std::mem::size_of::<f32>();
        }
        for part in &snap.plastic {
            bytes += std::mem::size_of::<Vec<f32>>() + part.len() * std::mem::size_of::<f32>();
        }
        bytes += snap.scalars.len() * std::mem::size_of::<f64>();
        bytes as u64
    }

    /// Updates running sample count, time range, channel summaries, and RAM estimate.
    pub fn record_sample(&mut self, t: f64, values: &[f64]) {
        if t.is_finite() {
            if self.n_samples == 0 {
                self.t_min = t;
                self.t_max = t;
            } else {
                if t < self.t_min {
                    self.t_min = t;
                }
                if t > self.t_max {
                    self.t_max = t;
                }
            }
        }
        if values.len() > self.n_channels {
            self.n_channels = values.len();
        }
        if self.channel_stats.len() < self.n_channels {
            self.channel_stats.resize_with(self.n_channels, ChannelSummary::default);
        }
        for (stat, &v) in self.channel_stats.iter_mut().zip(values.iter()) {
            stat.push(v);
        }
        self.n_samples += 1;
        let row_bytes = ((1 + self.n_channels) * std::mem::size_of::<f64>()) as u64;
        self.estimated_ram_bytes = self.estimated_ram_bytes.saturating_add(row_bytes);
    }

    /// Updates frame count, 3D field presence flags, global scalar bounds, and RAM estimate.
    pub fn record_frame(&mut self, snap: &Snapshot) -> u64 {
        self.n_frames += 1;
        if !snap.contacts.is_empty() {
            self.has_contacts = true;
        }
        if snap.soil.iter().any(|t| !t.is_empty()) {
            self.has_soil = true;
        }
        for part in &snap.stress {
            if !part.is_empty() {
                self.has_stress = true;
            }
            for &v in part {
                extend_range_f32(&mut self.stress_range, v);
            }
        }
        for &v in &snap.field {
            extend_range_f32(&mut self.field_range, v);
        }
        for part in &snap.mp {
            for &node in part {
                extend_range_f32(&mut self.temp_range, node[3]);
            }
        }
        for part in &snap.efield {
            for &v in part {
                extend_range_f32(&mut self.efield_range, v);
            }
        }
        for part in &snap.plastic {
            for &v in part {
                extend_range_f32(&mut self.plastic_range, v);
            }
        }
        let approx = Self::approx_snapshot_bytes(snap);
        self.estimated_ram_bytes = self.estimated_ram_bytes.saturating_add(approx);
        approx
    }
}

// ===========================================================================
// DomainResult & DomainSections — Typed, Lazy, Serializable Section Map
// ===========================================================================

/// Trait implemented by typed domain-specific result payloads stored inside [`DomainSections`].
///
/// Heavy 3D/temporal domains may override [`write_hdf5`](Self::write_hdf5) and
/// [`read_hdf5`](Self::read_hdf5) to persist chunked binary HDF5 datasets alongside lightweight
/// metadata; smaller sections inherit the compact `{base}/json` default automatically.
pub trait DomainResult:
    serde::Serialize + serde::de::DeserializeOwned + Clone + fmt::Debug + Send + Sync + 'static
{
    /// Stable JSON map key and HDF5 subgroup name (e.g. `"cfd"`, `"mag_3d"`, `"topopt"`).
    const SECTION_KEY: &'static str;

    /// Serializes this section under HDF5 group `base`.
    fn write_hdf5<W: Write + Seek>(&self, w: &mut Hdf5Writer<W>, base: &str) -> Result<(), String> {
        let bytes = serde_json::to_vec(self).map_err(|e| format!("serialize section '{}': {e}", Self::SECTION_KEY))?;
        w.write_dataset_auto(&format!("{base}/json"), DType::U8, &[bytes.len() as u64], &bytes, &[])
    }

    /// Loads this section from HDF5 group `base` via a random-access reader.
    fn read_hdf5<S: Hdf5Source>(r: &Hdf5RandomAccessReader<S>, base: &str) -> Result<Self, String> {
        let bytes = r.read_u8_vec(&format!("{base}/json"))?;
        serde_json::from_slice(&bytes).map_err(|e| format!("parse section '{}': {e}", Self::SECTION_KEY))
    }
}

trait ErasedSection: Send + Sync + fmt::Debug {
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn into_arc_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync>;
    fn clone_arc(&self) -> Arc<dyn ErasedSection>;
    fn to_json_value(&self) -> Result<serde_json::Value, String>;
}

impl<T: DomainResult> ErasedSection for T {
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_arc_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }

    fn clone_arc(&self) -> Arc<dyn ErasedSection> {
        Arc::new(self.clone())
    }

    fn to_json_value(&self) -> Result<serde_json::Value, String> {
        serde_json::to_value(self).map_err(|e| format!("serialize section '{}': {e}", T::SECTION_KEY))
    }
}

/// Shared random-access HDF5 reader handle used by lazy HDF5 section slots.
pub type SharedHdf5Reader = Arc<Hdf5RandomAccessReader<Arc<dyn Hdf5Source>>>;

enum SlotState {
    Typed(Arc<dyn ErasedSection>),
    Json(serde_json::Value),
    LazyHdf5 { reader: SharedHdf5Reader, group_path: String },
}

impl Clone for SlotState {
    fn clone(&self) -> Self {
        match self {
            SlotState::Typed(arc) => SlotState::Typed(Arc::clone(arc)),
            SlotState::Json(v) => SlotState::Json(v.clone()),
            SlotState::LazyHdf5 { reader, group_path } => {
                SlotState::LazyHdf5 { reader: Arc::clone(reader), group_path: group_path.clone() }
            }
        }
    }
}

impl fmt::Debug for SlotState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SlotState::Typed(v) => f.debug_tuple("Typed").field(v).finish(),
            SlotState::Json(v) => f.debug_tuple("Json").field(v).finish(),
            SlotState::LazyHdf5 { group_path, .. } => {
                f.debug_struct("LazyHdf5").field("group_path", group_path).finish()
            }
        }
    }
}

/// Single entry inside [`DomainSections`], supporting eager typed values, lazy JSON values,
/// and lazy HDF5-backed loading with transparent promotion on first typed access.
pub struct SectionSlot {
    state: RwLock<SlotState>,
}

impl SectionSlot {
    fn from_typed<T: DomainResult>(value: T) -> Self {
        Self { state: RwLock::new(SlotState::Typed(Arc::new(value))) }
    }

    fn from_json(value: serde_json::Value) -> Self {
        Self { state: RwLock::new(SlotState::Json(value)) }
    }

    fn from_lazy_hdf5(reader: SharedHdf5Reader, group_path: String) -> Self {
        Self { state: RwLock::new(SlotState::LazyHdf5 { reader, group_path }) }
    }

    fn is_loaded(&self) -> bool {
        self.state.read().map(|g| matches!(&*g, SlotState::Typed(_))).unwrap_or(false)
    }

    fn to_json_value(&self) -> Result<serde_json::Value, String> {
        let guard = self.state.read().map_err(|_| "section lock poisoned".to_string())?;
        match &*guard {
            SlotState::Typed(arc) => arc.to_json_value(),
            SlotState::Json(v) => Ok(v.clone()),
            SlotState::LazyHdf5 { reader, group_path } => {
                let json_path = format!("{group_path}/json");
                let bytes = reader
                    .read_u8_vec(&json_path)
                    .map_err(|e| format!("lazy HDF5 section '{group_path}' cannot serialize to JSON ({e})"))?;
                serde_json::from_slice(&bytes).map_err(|e| format!("parse lazy HDF5 JSON at '{json_path}': {e}"))
            }
        }
    }

    fn get_typed<T: DomainResult>(&self) -> Result<Arc<T>, String> {
        // Fast path: already materialized in memory.
        {
            let guard = self.state.read().map_err(|_| "section lock poisoned".to_string())?;
            if let SlotState::Typed(arc) = &*guard {
                return Arc::clone(arc).into_arc_any().downcast::<T>().map_err(|_| {
                    format!(
                        "section '{}' has mismatched runtime type (requested {})",
                        T::SECTION_KEY,
                        std::any::type_name::<T>()
                    )
                });
            }
        }

        // Slow path: promote lazy JSON or HDF5 slot under write lock.
        let mut guard = self.state.write().map_err(|_| "section lock poisoned".to_string())?;
        match &*guard {
            SlotState::Typed(arc) => Arc::clone(arc).into_arc_any().downcast::<T>().map_err(|_| {
                format!(
                    "section '{}' has mismatched runtime type (requested {})",
                    T::SECTION_KEY,
                    std::any::type_name::<T>()
                )
            }),
            SlotState::Json(val) => {
                let decoded: T = serde_json::from_value(val.clone())
                    .map_err(|e| format!("decode JSON section '{}': {e}", T::SECTION_KEY))?;
                let arc = Arc::new(decoded);
                let erased: Arc<dyn ErasedSection> = Arc::clone(&arc) as Arc<dyn ErasedSection>;
                *guard = SlotState::Typed(erased);
                Ok(arc)
            }
            SlotState::LazyHdf5 { reader, group_path } => {
                let decoded = T::read_hdf5(reader.as_ref(), group_path)?;
                let arc = Arc::new(decoded);
                let erased: Arc<dyn ErasedSection> = Arc::clone(&arc) as Arc<dyn ErasedSection>;
                *guard = SlotState::Typed(erased);
                Ok(arc)
            }
        }
    }

    fn get_typed_mut<T: DomainResult>(&mut self) -> Result<&mut T, String> {
        let state = self.state.get_mut().map_err(|_| "section lock poisoned".to_string())?;
        match state {
            SlotState::Typed(_) => {}
            SlotState::Json(val) => {
                let decoded: T = serde_json::from_value(val.clone())
                    .map_err(|e| format!("decode JSON section '{}': {e}", T::SECTION_KEY))?;
                *state = SlotState::Typed(Arc::new(decoded));
            }
            SlotState::LazyHdf5 { reader, group_path } => {
                let decoded = T::read_hdf5(reader.as_ref(), group_path)?;
                *state = SlotState::Typed(Arc::new(decoded));
            }
        }
        let SlotState::Typed(arc) = state else {
            unreachable!("slot promoted to Typed");
        };
        if Arc::get_mut(arc).is_none() {
            *arc = arc.clone_arc();
        }
        let inner = Arc::get_mut(arc).expect("unique Arc after copy-on-write clone");
        inner.as_any_mut().downcast_mut::<T>().ok_or_else(|| {
            format!(
                "section '{}' has mismatched runtime type (requested {})",
                T::SECTION_KEY,
                std::any::type_name::<T>()
            )
        })
    }

    fn into_typed<T: DomainResult>(self) -> Result<T, String> {
        let state = self.state.into_inner().map_err(|_| "section lock poisoned".to_string())?;
        match state {
            SlotState::Typed(arc) => {
                let typed_arc = arc.into_arc_any().downcast::<T>().map_err(|_| {
                    format!(
                        "section '{}' has mismatched runtime type (requested {})",
                        T::SECTION_KEY,
                        std::any::type_name::<T>()
                    )
                })?;
                Ok(Arc::try_unwrap(typed_arc).unwrap_or_else(|shared| (*shared).clone()))
            }
            SlotState::Json(val) => {
                serde_json::from_value(val).map_err(|e| format!("decode JSON section '{}': {e}", T::SECTION_KEY))
            }
            SlotState::LazyHdf5 { reader, group_path } => T::read_hdf5(reader.as_ref(), &group_path),
        }
    }
}

impl Clone for SectionSlot {
    fn clone(&self) -> Self {
        let cloned = self.state.read().map(|g| g.clone()).unwrap_or_else(|e| e.into_inner().clone());
        Self { state: RwLock::new(cloned) }
    }
}

impl fmt::Debug for SectionSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.state.read() {
            Ok(g) => fmt::Debug::fmt(&*g, f),
            Err(_) => f.write_str("<poisoned SectionSlot>"),
        }
    }
}

/// Deterministic, serializable container for heterogeneous typed domain result sections.
///
/// Unknown sections deserialized from JSON stay in lazy `Json` slots and round-trip losslessly
/// across versions; HDF5-backed sections stay unopened until a consumer calls [`get`](Self::get).
#[derive(Clone, Debug, Default)]
pub struct DomainSections {
    slots: BTreeMap<String, SectionSlot>,
}

impl DomainSections {
    /// Creates an empty section map.
    pub fn new() -> Self {
        Self { slots: BTreeMap::new() }
    }

    /// Number of registered sections (loaded or lazy).
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` when no sections are present.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Iterates section keys in deterministic lexicographical order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.slots.keys().map(String::as_str)
    }

    /// Returns `true` if a section with key `key` is registered (does not trigger lazy load).
    pub fn contains_key(&self, key: &str) -> bool {
        self.slots.contains_key(key)
    }

    /// Returns `true` if section `T::SECTION_KEY` is registered (does not trigger lazy load).
    pub fn contains<T: DomainResult>(&self) -> bool {
        self.slots.contains_key(T::SECTION_KEY)
    }

    /// Returns `true` if `key` is already materialized as a typed in-memory value.
    pub fn is_loaded(&self, key: &str) -> bool {
        self.slots.get(key).is_some_and(SectionSlot::is_loaded)
    }

    /// Inserts or replaces an eager in-memory typed section under `T::SECTION_KEY`.
    pub fn insert<T: DomainResult>(&mut self, value: T) {
        self.slots.insert(T::SECTION_KEY.to_string(), SectionSlot::from_typed(value));
    }

    /// Inserts a lazy JSON payload under `key` (decoded only on first typed [`get`](Self::get)).
    pub fn insert_json(&mut self, key: impl Into<String>, value: serde_json::Value) {
        self.slots.insert(key.into(), SectionSlot::from_json(value));
    }

    /// Registers an unopened HDF5-backed section under `key` pointing at `group_path`.
    pub fn register_lazy_hdf5(
        &mut self,
        key: impl Into<String>,
        reader: SharedHdf5Reader,
        group_path: impl Into<String>,
    ) {
        self.slots.insert(key.into(), SectionSlot::from_lazy_hdf5(reader, group_path.into()));
    }

    /// Retrieves section `T`, lazily decoding from JSON or HDF5 and caching on first access.
    pub fn get<T: DomainResult>(&self) -> Result<Option<Arc<T>>, String> {
        let Some(slot) = self.slots.get(T::SECTION_KEY) else {
            return Ok(None);
        };
        slot.get_typed::<T>().map(Some)
    }

    /// Mutably accesses section `T` (promoting lazy slots and copy-on-write cloning if shared).
    pub fn get_mut<T: DomainResult>(&mut self) -> Result<Option<&mut T>, String> {
        let Some(slot) = self.slots.get_mut(T::SECTION_KEY) else {
            return Ok(None);
        };
        slot.get_typed_mut::<T>().map(Some)
    }

    /// Removes and returns owned section `T`, decoding first if stored lazily.
    pub fn remove<T: DomainResult>(&mut self) -> Result<Option<T>, String> {
        let Some(slot) = self.slots.remove(T::SECTION_KEY) else {
            return Ok(None);
        };
        slot.into_typed::<T>().map(Some)
    }

    /// Removes any section registered under `key`, returning `true` if one existed.
    pub fn remove_key(&mut self, key: &str) -> bool {
        self.slots.remove(key).is_some()
    }

    /// Writes typed section `T` to HDF5 under `{sections_root}/{T::SECTION_KEY}` using
    /// [`DomainResult::write_hdf5`]. Returns `Ok(false)` if the section is absent.
    pub fn write_section_hdf5<T: DomainResult, W: Write + Seek>(
        &self,
        w: &mut Hdf5Writer<W>,
        sections_root: &str,
    ) -> Result<bool, String> {
        let Some(val) = self.get::<T>()? else {
            return Ok(false);
        };
        let base = format!("{}/{}", sections_root.trim_end_matches('/'), T::SECTION_KEY);
        w.ensure_group(&base)?;
        val.write_hdf5(w, &base)?;
        Ok(true)
    }

    /// Writes all sections as compact `{sections_root}/{key}/json` HDF5 datasets.
    pub fn write_all_json_hdf5<W: Write + Seek>(
        &self,
        w: &mut Hdf5Writer<W>,
        sections_root: &str,
    ) -> Result<(), String> {
        let root = sections_root.trim_end_matches('/');
        w.ensure_group(root)?;
        for (key, slot) in &self.slots {
            let val = slot.to_json_value()?;
            let bytes = serde_json::to_vec(&val).map_err(|e| format!("serialize section '{key}' JSON: {e}"))?;
            let ds_path = format!("{root}/{key}/json");
            w.write_dataset_auto(&ds_path, DType::U8, &[bytes.len() as u64], &bytes, &[])?;
        }
        Ok(())
    }
}

impl serde::Serialize for DomainSections {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.slots.len()))?;
        for (key, slot) in &self.slots {
            let val = slot.to_json_value().map_err(serde::ser::Error::custom)?;
            map.serialize_entry(key, &val)?;
        }
        map.end()
    }
}

impl<'de> serde::Deserialize<'de> for DomainSections {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw: BTreeMap<String, serde_json::Value> = BTreeMap::deserialize(deserializer)?;
        let slots = raw.into_iter().map(|(k, v)| (k, SectionSlot::from_json(v))).collect();
        Ok(Self { slots })
    }
}

// ===========================================================================
// Byte-Budgeted LRU Frame Cache
// ===========================================================================

/// Runtime telemetry snapshot for [`FrameLruCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub entries: usize,
    pub bytes_used: usize,
    pub budget_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

struct CachedFrame {
    snap: Arc<Snapshot>,
    approx_bytes: usize,
    last_used: u64,
}

/// Byte-budgeted least-recently-used cache for decoded [`Snapshot`] frames.
///
/// By default frame `0` (the undeformed reference pose used for displacement deltas) is pinned
/// so playback scrubbing never evicts it.
pub struct FrameLruCache {
    budget_bytes: usize,
    bytes_used: usize,
    pin_frame_zero: bool,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    entries: HashMap<usize, CachedFrame>,
}

impl FrameLruCache {
    /// Creates an empty LRU cache capped at `budget_bytes` (frame 0 pinned by default).
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes: budget_bytes.max(1),
            bytes_used: 0,
            pin_frame_zero: true,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            entries: HashMap::new(),
        }
    }

    /// Configures whether frame `0` is pinned against LRU eviction.
    pub fn set_pin_frame_zero(&mut self, pin: bool) {
        self.pin_frame_zero = pin;
    }

    /// Looks up `frame_idx`, refreshing its recency timestamp on a hit.
    pub fn get(&mut self, frame_idx: usize) -> Option<Arc<Snapshot>> {
        if let Some(entry) = self.entries.get_mut(&frame_idx) {
            self.tick = self.tick.wrapping_add(1);
            entry.last_used = self.tick;
            self.hits += 1;
            Some(Arc::clone(&entry.snap))
        } else {
            self.misses += 1;
            None
        }
    }

    /// Inserts `snap` (with byte estimate `approx_bytes`) and evicts least-recently-used entries
    /// until `bytes_used <= budget_bytes` (or only pinned / freshly inserted entries remain).
    pub fn insert(&mut self, frame_idx: usize, snap: Arc<Snapshot>, approx_bytes: usize) {
        let size = approx_bytes.max(1);
        self.tick = self.tick.wrapping_add(1);
        if let Some(prev) =
            self.entries.insert(frame_idx, CachedFrame { snap, approx_bytes: size, last_used: self.tick })
        {
            self.bytes_used = self.bytes_used.saturating_sub(prev.approx_bytes);
        }
        self.bytes_used = self.bytes_used.saturating_add(size);

        while self.bytes_used > self.budget_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|&(&idx, _)| idx != frame_idx && !(self.pin_frame_zero && idx == 0))
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(&idx, _)| idx);
            let Some(victim_idx) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_idx) {
                self.bytes_used = self.bytes_used.saturating_sub(removed.approx_bytes);
                self.evictions += 1;
            }
        }
    }

    /// Drops all cached frames while keeping cumulative telemetry counters intact.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.bytes_used = 0;
    }

    /// Returns a snapshot of current cache occupancy and hit/miss/eviction counters.
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            entries: self.entries.len(),
            bytes_used: self.bytes_used,
            budget_bytes: self.budget_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }
}

// ===========================================================================
// ResultStore & ResultSink Traits
// ===========================================================================

/// Zero-copy borrow of a [`Snapshot`] from either in-memory `CaseResult::frames` or an
/// LRU-cached `Arc<Snapshot>` in a disk-backed [`ResultStore`].
#[derive(Clone, Debug)]
pub enum FrameRef<'a> {
    Borrowed(&'a Snapshot),
    Shared(Arc<Snapshot>),
}

impl FrameRef<'_> {
    /// Returns an owned [`Snapshot`], unwrapping the `Arc` when uniquely held or cloning otherwise.
    pub fn into_owned(self) -> Snapshot {
        match self {
            FrameRef::Borrowed(s) => s.clone(),
            FrameRef::Shared(arc) => Arc::try_unwrap(arc).unwrap_or_else(|shared| (*shared).clone()),
        }
    }
}

impl std::ops::Deref for FrameRef<'_> {
    type Target = Snapshot;
    #[inline]
    fn deref(&self) -> &Snapshot {
        match self {
            FrameRef::Borrowed(s) => s,
            FrameRef::Shared(arc) => arc,
        }
    }
}

impl AsRef<Snapshot> for FrameRef<'_> {
    #[inline]
    fn as_ref(&self) -> &Snapshot {
        self
    }
}

/// Read-only random-access storage abstraction for scalar time-series, 3D snapshots, terrain
/// histories, and opaque per-domain temporal frames.
pub trait ResultStore: Send + Sync + fmt::Debug {
    /// Stable `(store_id, generation)` handle for consumer cache keys.
    fn key(&self) -> StoreKey;

    /// Incremental summary statistics (counts, bounds, RAM and disk footprints).
    fn stats(&self) -> StoreStats;

    /// Number of scalar time samples.
    fn time_len(&self) -> usize;

    /// Reads `time[range]` (bounds-checked).
    fn time_slice(&self, range: Range<usize>) -> Result<Vec<f64>, String>;

    /// Number of scalar output channels.
    fn channel_count(&self) -> usize;

    /// Reads `channel[ch][range]` (bounds-checked).
    fn channel_slice(&self, ch: usize, range: Range<usize>) -> Result<Vec<f64>, String>;

    /// Zero-copy fast path for in-memory stores; returns `None` for disk-backed stores.
    fn time_as_slice(&self) -> Option<&[f64]> {
        None
    }

    /// Zero-copy fast path for in-memory stores; returns `None` for disk-backed stores.
    fn channel_as_slice(&self, _ch: usize) -> Option<&[f64]> {
        None
    }

    /// Number of recorded 3D animation snapshots.
    fn frame_len(&self) -> usize;

    /// Fetches snapshot `idx` (O(1) borrow in RAM; chunk-indexed + LRU-cached on disk).
    fn frame(&self, idx: usize) -> Result<Arc<Snapshot>, String>;

    /// Returns timestamps for all recorded 3D snapshots without decoding full frames on disk.
    fn frame_times(&self) -> Result<Vec<f64>, String> {
        let n = self.frame_len();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.frame(i)?.t);
        }
        Ok(out)
    }

    /// Reconstructs deformable terrain tiles at frame `idx` (uses periodic keyframes on disk).
    fn soil_at(&self, idx: usize) -> Result<Vec<Vec<TerrainTile>>, String>;

    /// Number of temporal frames stored for domain section `(section_id, domain_idx)`.
    fn domain_frame_len(&self, section_id: &str, domain_idx: usize) -> usize;

    /// Fetches raw binary bytes for domain temporal frame `(section_id, domain_idx, idx)`.
    fn domain_frame_bytes(&self, section_id: &str, domain_idx: usize, idx: usize) -> Result<Arc<[u8]>, String>;

    /// Lists all `(section_id, domain_idx)` keys that have stored domain temporal frames.
    fn domain_frame_keys(&self) -> Vec<(String, usize)> {
        Vec::new()
    }

    /// Returns the backing `.ompr` HDF5 file path when disk-backed, or `None` when in RAM.
    fn backing_path(&self) -> Option<&Path> {
        None
    }

    /// Returns `true` when backed by an on-disk HDF5 store.
    fn is_file_backed(&self) -> bool {
        self.backing_path().is_some()
    }
}

/// Append-only streaming writer handle consumed during simulation runs.
pub trait ResultSink: Send {
    fn push_sample(&mut self, t: f64, channel_values: &[f64]) -> Result<(), String>;
    fn push_frame(&mut self, snap: Snapshot) -> Result<(), String>;
    fn push_domain_frame(&mut self, section_id: &str, domain_idx: usize, payload: &[u8]) -> Result<(), String>;
    fn stats(&self) -> StoreStats;
    fn flush(&mut self) -> Result<(), String>;
    fn finalize(self: Box<Self>) -> Result<Arc<dyn ResultStore>, String>;
}

// ===========================================================================
// Compact Little-Endian Binary Snapshot & Soil Codec
// ===========================================================================

fn put_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}
fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_opt_f64(out: &mut Vec<u8>, v: Option<f64>) {
    match v {
        Some(x) => {
            put_u8(out, 1);
            put_f64(out, x);
        }
        None => put_u8(out, 0),
    }
}

fn put_f32_vec(out: &mut Vec<u8>, xs: &[f32], label: &str) -> Result<(), String> {
    put_len(out, xs.len(), label)?;
    for &v in xs {
        put_f32(out, v);
    }
    Ok(())
}

fn put_qfield(out: &mut Vec<u8>, qf: &crate::cfd::viz::QField, label: &str) -> Result<(), String> {
    put_f32(out, qf.lo);
    put_f32(out, qf.hi);
    put_len(out, qf.q.len(), label)?;
    for &v in &qf.q {
        put_u16(out, v);
    }
    Ok(())
}

fn put_len(out: &mut Vec<u8>, n: usize, label: &str) -> Result<(), String> {
    put_u32(out, u32::try_from(n).map_err(|_| format!("{label} len overflow"))?);
    Ok(())
}

fn put_f32_arrays<const N: usize>(out: &mut Vec<u8>, xs: &[[f32; N]], label: &str) -> Result<(), String> {
    put_len(out, xs.len(), label)?;
    for row in xs {
        for &v in row {
            put_f32(out, v);
        }
    }
    Ok(())
}

fn put_f32_parts(out: &mut Vec<u8>, parts: &[Vec<f32>], label: &str) -> Result<(), String> {
    put_len(out, parts.len(), label)?;
    for part in parts {
        put_len(out, part.len(), label)?;
        for &v in part {
            put_f32(out, v);
        }
    }
    Ok(())
}

fn encode_soil_tiles_into(out: &mut Vec<u8>, soil: &[Vec<TerrainTile>]) -> Result<(), String> {
    put_len(out, soil.len(), "soil terrain")?;
    for terrain in soil {
        put_len(out, terrain.len(), "soil tile")?;
        for tile in terrain {
            put_i32(out, tile.i);
            put_i32(out, tile.j);
            put_len(out, tile.h.len(), "soil height")?;
            for &h in tile.h.iter() {
                put_f32(out, h);
            }
        }
    }
    Ok(())
}

pub(crate) fn encode_snapshot(snap: &Snapshot) -> Result<Vec<u8>, String> {
    let cap = (StoreStats::approx_snapshot_bytes(snap) as usize).saturating_add(64);
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(SNAPSHOT_BIN_MAGIC);
    put_u32(&mut out, SNAPSHOT_BIN_VERSION);
    put_f64(&mut out, snap.t);

    put_len(&mut out, snap.bodies.len(), "bodies")?;
    for b in &snap.bodies {
        for &v in b {
            put_f64(&mut out, v);
        }
    }
    put_f32_arrays(&mut out, &snap.nodes, "nodes")?;
    put_len(&mut out, snap.mp.len(), "mp parts")?;
    for part in &snap.mp {
        put_f32_arrays(&mut out, part, "mp nodes")?;
    }
    put_len(&mut out, snap.field.len(), "field")?;
    for &v in &snap.field {
        put_f32(&mut out, v);
    }
    put_f32_parts(&mut out, &snap.stress, "stress")?;
    put_f32_arrays(&mut out, &snap.arrows, "arrows")?;
    put_f32_arrays(&mut out, &snap.contacts, "contacts")?;
    put_len(&mut out, snap.particles.len(), "particles")?;
    for cloud in &snap.particles {
        put_f32_arrays(&mut out, cloud, "cloud")?;
    }
    encode_soil_tiles_into(&mut out, &snap.soil)?;
    put_f32_parts(&mut out, &snap.efield, "efield")?;
    put_f32_parts(&mut out, &snap.plastic, "plastic")?;
    put_len(&mut out, snap.scalars.len(), "scalars")?;
    for &v in &snap.scalars {
        put_f64(&mut out, v);
    }
    Ok(out)
}

struct BinCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| "binary snapshot offset overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "truncated binary snapshot at offset {} (needed {n} B, len {})",
                self.pos,
                self.buf.len()
            ));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn opt_f64(&mut self) -> Result<Option<f64>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.f64()?)),
            other => Err(format!("invalid optional f64 tag {other}")),
        }
    }
    fn u16_vec(&mut self) -> Result<Vec<u16>, String> {
        let n = self.u32()? as usize;
        let bytes = self.take(n.checked_mul(2).ok_or("u16 vec overflow")?)?;
        Ok(bytes.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn qfield(&mut self) -> Result<crate::cfd::viz::QField, String> {
        let lo = self.f32()?;
        let hi = self.f32()?;
        let q = self.u16_vec()?;
        Ok(crate::cfd::viz::QField { lo, hi, q })
    }

    fn f32_vec(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u32()? as usize;
        let bytes = self.take(n.checked_mul(4).ok_or("f32 vec overflow")?)?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }

    fn f64_vec(&mut self) -> Result<Vec<f64>, String> {
        let n = self.u32()? as usize;
        let bytes = self.take(n.checked_mul(8).ok_or("f64 vec overflow")?)?;
        Ok(bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
    }

    fn f32_arrays<const N: usize>(&mut self) -> Result<Vec<[f32; N]>, String> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut row = [0.0f32; N];
            for slot in &mut row {
                *slot = self.f32()?;
            }
            out.push(row);
        }
        Ok(out)
    }

    fn f32_parts(&mut self) -> Result<Vec<Vec<f32>>, String> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.f32_vec()?);
        }
        Ok(out)
    }
}

fn decode_soil_tiles(cur: &mut BinCursor<'_>) -> Result<Vec<Vec<TerrainTile>>, String> {
    let n_terrains = cur.u32()? as usize;
    let mut soil = Vec::with_capacity(n_terrains);
    for _ in 0..n_terrains {
        let n_tiles = cur.u32()? as usize;
        let mut tiles = Vec::with_capacity(n_tiles);
        for _ in 0..n_tiles {
            tiles.push(TerrainTile { i: cur.i32()?, j: cur.i32()?, h: Arc::new(cur.f32_vec()?) });
        }
        soil.push(tiles);
    }
    Ok(soil)
}

pub(crate) fn decode_snapshot(raw: &[u8]) -> Result<Snapshot, String> {
    let mut cur = BinCursor::new(raw);
    if cur.take(4)? != SNAPSHOT_BIN_MAGIC {
        return Err("invalid binary snapshot magic".into());
    }
    let ver = cur.u32()?;
    if ver != SNAPSHOT_BIN_VERSION {
        return Err(format!("unsupported binary snapshot version {ver}"));
    }
    let t = cur.f64()?;
    let n_bodies = cur.u32()? as usize;
    let mut bodies = Vec::with_capacity(n_bodies);
    for _ in 0..n_bodies {
        bodies.push([cur.f64()?, cur.f64()?, cur.f64()?, cur.f64()?, cur.f64()?, cur.f64()?, cur.f64()?]);
    }
    let nodes = cur.f32_arrays::<3>()?;
    let n_mp = cur.u32()? as usize;
    let mut mp = Vec::with_capacity(n_mp);
    for _ in 0..n_mp {
        mp.push(cur.f32_arrays::<4>()?);
    }
    let field = cur.f32_vec()?;
    let stress = cur.f32_parts()?;
    let arrows = cur.f32_arrays::<6>()?;
    let contacts = cur.f32_arrays::<6>()?;
    let n_clouds = cur.u32()? as usize;
    let mut particles = Vec::with_capacity(n_clouds);
    for _ in 0..n_clouds {
        particles.push(cur.f32_arrays::<3>()?);
    }
    let soil = decode_soil_tiles(&mut cur)?;
    let efield = cur.f32_parts()?;
    let plastic = cur.f32_parts()?;
    let scalars = cur.f64_vec()?;
    Ok(Snapshot { t, bodies, nodes, mp, field, stress, arrows, contacts, particles, soil, efield, plastic, scalars })
}

/// Estimates the in-memory payload size of one [`crate::gas::viz::FlowFrame`] in bytes.
pub(crate) fn approx_flow_frame_bytes(ff: &crate::gas::viz::FlowFrame) -> u64 {
    let mut bytes = std::mem::size_of::<crate::gas::viz::FlowFrame>();
    for p in &ff.pipes {
        bytes += std::mem::size_of::<Vec<f32>>() + p.len() * 4;
    }
    for p in &ff.pipe_x {
        bytes += std::mem::size_of::<Vec<f32>>() + p.len() * 4;
    }
    bytes += ff.vols.len() * std::mem::size_of::<[f32; 5]>();
    for v in &ff.vol_x {
        bytes += std::mem::size_of::<Vec<f32>>() + v.len() * 4;
    }
    bytes += ff.flows.len() * std::mem::size_of::<[f32; 3]>();
    bytes += ff.cyls.len() * std::mem::size_of::<[f32; 7]>();
    bytes += ff.rotors.len() * std::mem::size_of::<[f32; 10]>();
    bytes += ff.shafts.len() * 4;
    bytes += ff.mics.len() * 4;
    for e in &ff.ecus {
        bytes += std::mem::size_of::<Vec<f32>>() + e.len() * 4;
    }
    bytes += ff.sparks.len() * std::mem::size_of::<[f32; 4]>();
    bytes as u64
}

pub(crate) fn encode_flow_frame(ff: &crate::gas::viz::FlowFrame) -> Result<Vec<u8>, String> {
    let cap = (approx_flow_frame_bytes(ff) as usize).saturating_add(64);
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(FLOW_FRAME_BIN_MAGIC);
    put_u32(&mut out, FLOW_FRAME_BIN_VERSION);
    put_f64(&mut out, ff.t);
    put_f32_parts(&mut out, &ff.pipes, "flow pipes")?;
    put_f32_parts(&mut out, &ff.pipe_x, "flow pipe_x")?;
    put_f32_arrays(&mut out, &ff.vols, "flow vols")?;
    put_f32_parts(&mut out, &ff.vol_x, "flow vol_x")?;
    put_f32_arrays(&mut out, &ff.flows, "flow flows")?;
    put_f32_arrays(&mut out, &ff.cyls, "flow cyls")?;
    put_f32_arrays(&mut out, &ff.rotors, "flow rotors")?;
    put_f32_vec(&mut out, &ff.shafts, "flow shafts")?;
    put_f32_vec(&mut out, &ff.mics, "flow mics")?;
    put_f32_parts(&mut out, &ff.ecus, "flow ecus")?;
    put_f32_arrays(&mut out, &ff.sparks, "flow sparks")?;
    Ok(out)
}

pub(crate) fn decode_flow_frame(raw: &[u8]) -> Result<crate::gas::viz::FlowFrame, String> {
    let mut cur = BinCursor::new(raw);
    if cur.take(4)? != FLOW_FRAME_BIN_MAGIC {
        return Err("invalid binary flow frame magic".into());
    }
    let ver = cur.u32()?;
    if ver != FLOW_FRAME_BIN_VERSION {
        return Err(format!("unsupported binary flow frame version {ver}"));
    }
    Ok(crate::gas::viz::FlowFrame {
        t: cur.f64()?,
        pipes: cur.f32_parts()?,
        pipe_x: cur.f32_parts()?,
        vols: cur.f32_arrays::<5>()?,
        vol_x: cur.f32_parts()?,
        flows: cur.f32_arrays::<3>()?,
        cyls: cur.f32_arrays::<7>()?,
        rotors: cur.f32_arrays::<10>()?,
        shafts: cur.f32_vec()?,
        mics: cur.f32_vec()?,
        ecus: cur.f32_parts()?,
        sparks: cur.f32_arrays::<4>()?,
    })
}

pub(crate) fn encode_mag_frame(mf: &crate::mag::viz::MagFrame) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(64 + (mf.potential.len() + mf.bx.len() * 8) * 4);
    out.extend_from_slice(MAG_FRAME_BIN_MAGIC);
    put_u32(&mut out, MAG_FRAME_BIN_VERSION);
    put_f64(&mut out, mf.t);
    put_opt_f64(&mut out, mf.freq);
    put_f32_vec(&mut out, &mf.potential, "mag potential")?;
    put_f32_vec(&mut out, &mf.potential_im, "mag potential_im")?;
    put_f32_vec(&mut out, &mf.bx, "mag bx")?;
    put_f32_vec(&mut out, &mf.by, "mag by")?;
    put_f32_vec(&mut out, &mf.bx_im, "mag bx_im")?;
    put_f32_vec(&mut out, &mf.by_im, "mag by_im")?;
    put_f32_vec(&mut out, &mf.b_mag, "mag b_mag")?;
    put_f32_vec(&mut out, &mf.hx, "mag hx")?;
    put_f32_vec(&mut out, &mf.hy, "mag hy")?;
    put_f32_vec(&mut out, &mf.hx_im, "mag hx_im")?;
    put_f32_vec(&mut out, &mf.hy_im, "mag hy_im")?;
    put_f32_vec(&mut out, &mf.j_mag, "mag j_mag")?;
    put_f32_vec(&mut out, &mf.loss_density, "mag loss_density")?;
    put_f32_vec(&mut out, &mf.energy_density, "mag energy_density")?;
    put_f64(&mut out, mf.rotor_angle);
    put_f64(&mut out, mf.translation);
    put_f32_vec(&mut out, &mf.j_signed, "mag j_signed")?;
    put_f32_vec(&mut out, &mf.j_signed_im, "mag j_signed_im")?;
    put_f32_vec(&mut out, &mf.demag_margin_pct, "mag demag_margin_pct")?;
    Ok(out)
}

pub(crate) fn decode_mag_frame(raw: &[u8]) -> Result<crate::mag::viz::MagFrame, String> {
    let mut cur = BinCursor::new(raw);
    if cur.take(4)? != MAG_FRAME_BIN_MAGIC {
        return Err("invalid binary mag frame magic".into());
    }
    let ver = cur.u32()?;
    if ver != 1 && ver != MAG_FRAME_BIN_VERSION {
        return Err(format!("unsupported binary mag frame version {ver}"));
    }
    let mut mf = crate::mag::viz::MagFrame {
        t: cur.f64()?,
        freq: cur.opt_f64()?,
        potential: cur.f32_vec()?,
        potential_im: cur.f32_vec()?,
        bx: cur.f32_vec()?,
        by: cur.f32_vec()?,
        bx_im: cur.f32_vec()?,
        by_im: cur.f32_vec()?,
        b_mag: cur.f32_vec()?,
        hx: cur.f32_vec()?,
        hy: cur.f32_vec()?,
        hx_im: cur.f32_vec()?,
        hy_im: cur.f32_vec()?,
        j_mag: cur.f32_vec()?,
        loss_density: cur.f32_vec()?,
        energy_density: cur.f32_vec()?,
        rotor_angle: cur.f64()?,
        translation: cur.f64()?,
        ..Default::default()
    };
    if ver >= 2 {
        mf.j_signed = cur.f32_vec()?;
        mf.j_signed_im = cur.f32_vec()?;
        mf.demag_margin_pct = cur.f32_vec()?;
    }
    Ok(mf)
}

pub(crate) fn encode_mag3d_frame(mf: &crate::mag::viz::Mag3dFrame) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(128 + mf.bx.q.len() * 16);
    out.extend_from_slice(MAG3D_FRAME_BIN_MAGIC);
    put_u32(&mut out, MAG3D_FRAME_BIN_VERSION);
    put_f64(&mut out, mf.t);
    put_opt_f64(&mut out, mf.freq);
    put_qfield(&mut out, &mf.phi, "mag3d phi")?;
    put_qfield(&mut out, &mf.bx, "mag3d bx")?;
    put_qfield(&mut out, &mf.by, "mag3d by")?;
    put_qfield(&mut out, &mf.bz, "mag3d bz")?;
    put_qfield(&mut out, &mf.bx_im, "mag3d bx_im")?;
    put_qfield(&mut out, &mf.by_im, "mag3d by_im")?;
    put_qfield(&mut out, &mf.bz_im, "mag3d bz_im")?;
    put_qfield(&mut out, &mf.b_mag, "mag3d b_mag")?;
    put_qfield(&mut out, &mf.hx, "mag3d hx")?;
    put_qfield(&mut out, &mf.hy, "mag3d hy")?;
    put_qfield(&mut out, &mf.hz, "mag3d hz")?;
    put_qfield(&mut out, &mf.h_mag, "mag3d h_mag")?;
    put_qfield(&mut out, &mf.energy_density, "mag3d energy_density")?;
    put_qfield(&mut out, &mf.j_mag, "mag3d j_mag")?;
    put_qfield(&mut out, &mf.loss_density, "mag3d loss_density")?;
    Ok(out)
}

pub(crate) fn decode_mag3d_frame(raw: &[u8]) -> Result<crate::mag::viz::Mag3dFrame, String> {
    let mut cur = BinCursor::new(raw);
    if cur.take(4)? != MAG3D_FRAME_BIN_MAGIC {
        return Err("invalid binary mag3d frame magic".into());
    }
    let ver = cur.u32()?;
    if ver != MAG3D_FRAME_BIN_VERSION {
        return Err(format!("unsupported binary mag3d frame version {ver}"));
    }
    Ok(crate::mag::viz::Mag3dFrame {
        t: cur.f64()?,
        freq: cur.opt_f64()?,
        phi: cur.qfield()?,
        bx: cur.qfield()?,
        by: cur.qfield()?,
        bz: cur.qfield()?,
        bx_im: cur.qfield()?,
        by_im: cur.qfield()?,
        bz_im: cur.qfield()?,
        b_mag: cur.qfield()?,
        hx: cur.qfield()?,
        hy: cur.qfield()?,
        hz: cur.qfield()?,
        h_mag: cur.qfield()?,
        energy_density: cur.qfield()?,
        j_mag: cur.qfield()?,
        loss_density: cur.qfield()?,
    })
}

// ===========================================================================
// Backend 1: InMemoryStore (Zero-Copy Default)
// ===========================================================================

/// In-memory [`ResultStore`] implementation providing zero-copy slice access for small and
/// medium runs below `OMP_RESULT_SPILL_MB`.
#[derive(Clone, Debug)]
pub struct InMemoryStore {
    key: StoreKey,
    time: Vec<f64>,
    channels: Vec<Vec<f64>>,
    frames: Vec<Arc<Snapshot>>,
    domain_frames: BTreeMap<(String, usize), Vec<Arc<[u8]>>>,
    sections: DomainSections,
    stats: StoreStats,
}

impl InMemoryStore {
    /// Creates an empty in-memory store with `n_channels` pre-allocated channel vectors.
    pub fn new(n_channels: usize) -> Self {
        let stats =
            StoreStats { n_channels, channel_stats: vec![ChannelSummary::default(); n_channels], ..Default::default() };
        Self {
            key: StoreKey::fresh(),
            time: Vec::new(),
            channels: vec![Vec::new(); n_channels],
            frames: Vec::new(),
            domain_frames: BTreeMap::new(),
            sections: DomainSections::new(),
            stats,
        }
    }

    /// Builds an in-memory store from existing time, channel, and snapshot vectors, computing
    /// [`StoreStats`] in one pass.
    pub fn from_parts(time: Vec<f64>, channels: Vec<Vec<f64>>, frames: Vec<Snapshot>) -> Self {
        let n_channels = channels.len();
        let mut stats =
            StoreStats { n_channels, channel_stats: vec![ChannelSummary::default(); n_channels], ..Default::default() };
        let mut row_scratch = vec![f64::NAN; n_channels];
        for (i, &t) in time.iter().enumerate() {
            for (ch, vals) in channels.iter().enumerate() {
                row_scratch[ch] = vals.get(i).copied().unwrap_or(f64::NAN);
            }
            stats.record_sample(t, &row_scratch);
        }
        let arc_frames: Vec<Arc<Snapshot>> = frames
            .into_iter()
            .map(|snap| {
                stats.record_frame(&snap);
                Arc::new(snap)
            })
            .collect();
        Self {
            key: StoreKey::fresh(),
            time,
            channels,
            frames: arc_frames,
            domain_frames: BTreeMap::new(),
            sections: DomainSections::new(),
            stats,
        }
    }

    /// Appends one scalar time sample across all channels and increments `generation`.
    pub fn push_sample(&mut self, t: f64, values: &[f64]) {
        let prev_samples = self.time.len();
        if values.len() > self.channels.len() {
            let old = self.channels.len();
            self.channels.resize_with(values.len(), || vec![f64::NAN; prev_samples]);
            self.stats.n_channels = values.len();
            self.stats.channel_stats.resize_with(values.len(), ChannelSummary::default);
            let added = values.len() - old;
            self.stats.estimated_ram_bytes = self
                .stats
                .estimated_ram_bytes
                .saturating_add((added * prev_samples * std::mem::size_of::<f64>()) as u64);
        }
        self.time.push(t);
        for (k, ch) in self.channels.iter_mut().enumerate() {
            ch.push(values.get(k).copied().unwrap_or(f64::NAN));
        }
        self.stats.record_sample(t, values);
        self.key = self.key.next_generation();
    }

    /// Appends one 3D [`Snapshot`] and increments `generation`.
    pub fn push_frame(&mut self, snap: Snapshot) {
        self.push_frame_arc(Arc::new(snap));
    }

    /// Appends a shared `Arc<Snapshot>` without cloning and increments `generation`.
    pub fn push_frame_arc(&mut self, snap: Arc<Snapshot>) {
        self.stats.record_frame(&snap);
        self.frames.push(snap);
        self.key = self.key.next_generation();
    }

    /// Consumes this in-memory store into owned `(time, channels, frames)` without copying frames
    /// when their `Arc` references are uniquely held.
    pub fn into_parts(self) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Snapshot>) {
        let frames = self
            .frames
            .into_iter()
            .map(|a| Arc::try_unwrap(a).unwrap_or_else(|shared| (*shared).clone()))
            .collect();
        (self.time, self.channels, frames)
    }

    /// Appends one opaque binary temporal frame for `(section_id, domain_idx)`.
    pub fn push_domain_frame(&mut self, section_id: &str, domain_idx: usize, payload: Vec<u8>) {
        let nbytes = payload.len() as u64;
        self.domain_frames
            .entry((section_id.to_string(), domain_idx))
            .or_default()
            .push(Arc::from(payload.into_boxed_slice()));
        self.stats.estimated_ram_bytes = self.stats.estimated_ram_bytes.saturating_add(nbytes);
        self.key = self.key.next_generation();
    }

    /// Borrows typed per-domain result sections attached to this store.
    pub fn sections(&self) -> &DomainSections {
        &self.sections
    }

    /// Mutably borrows typed per-domain result sections attached to this store.
    pub fn sections_mut(&mut self) -> &mut DomainSections {
        self.key = self.key.next_generation();
        &mut self.sections
    }

    /// Spills all data to a chunked HDF5 store at `path` and opens a [`FileBackedStore`].
    pub fn spill_to_hdf5(&self, path: &Path) -> Result<FileBackedStore, String> {
        self.spill_to_hdf5_with_options(path, cache_budget_bytes(), false)
    }

    /// Spills to `path` with explicit cache budget and `remove_on_drop` lifetime control.
    pub fn spill_to_hdf5_with_options(
        &self,
        path: &Path,
        cache_budget_bytes: usize,
        remove_on_drop: bool,
    ) -> Result<FileBackedStore, String> {
        let mut writer = SpilledHdf5Writer::create(
            path,
            self.channels.len(),
            DEFAULT_CHANNEL_CHUNK_ELEMS,
            DEFAULT_FRAME_BLOB_CHUNK_BYTES,
        )?;
        let mut row = vec![f64::NAN; self.channels.len()];
        for (i, &t) in self.time.iter().enumerate() {
            for (k, ch) in self.channels.iter().enumerate() {
                row[k] = ch.get(i).copied().unwrap_or(f64::NAN);
            }
            writer.push_sample(t, &row)?;
        }
        for snap in &self.frames {
            writer.push_frame(snap)?;
        }
        for ((sec, dom), frames) in &self.domain_frames {
            for payload in frames {
                writer.push_domain_frame(sec, *dom, payload)?;
            }
        }
        writer.finish_and_open(cache_budget_bytes, remove_on_drop)
    }

    /// Spills to a temporary HDF5 file in `std::env::temp_dir()` (automatically deleted on drop).
    pub fn spill_to_temp(&self) -> Result<FileBackedStore, String> {
        let path = next_temp_spill_path(None);
        self.spill_to_hdf5_with_options(&path, cache_budget_bytes(), true)
    }
}

impl Default for InMemoryStore {
    fn default() -> Self {
        Self::new(0)
    }
}

impl ResultStore for InMemoryStore {
    fn key(&self) -> StoreKey {
        self.key
    }

    fn stats(&self) -> StoreStats {
        self.stats.clone()
    }

    fn time_len(&self) -> usize {
        self.time.len()
    }

    fn time_slice(&self, range: Range<usize>) -> Result<Vec<f64>, String> {
        if range.start > range.end || range.end > self.time.len() {
            return Err(format!("time slice {}..{} out of bounds (len {})", range.start, range.end, self.time.len()));
        }
        Ok(self.time[range].to_vec())
    }

    fn channel_count(&self) -> usize {
        self.channels.len()
    }

    fn channel_slice(&self, ch: usize, range: Range<usize>) -> Result<Vec<f64>, String> {
        let col = self
            .channels
            .get(ch)
            .ok_or_else(|| format!("channel index {ch} out of bounds (count {})", self.channels.len()))?;
        if range.start > range.end || range.end > col.len() {
            return Err(format!("channel {ch} slice {}..{} out of bounds (len {})", range.start, range.end, col.len()));
        }
        Ok(col[range].to_vec())
    }

    fn time_as_slice(&self) -> Option<&[f64]> {
        Some(self.time.as_slice())
    }

    fn channel_as_slice(&self, ch: usize) -> Option<&[f64]> {
        self.channels.get(ch).map(Vec::as_slice)
    }

    fn frame_len(&self) -> usize {
        self.frames.len()
    }

    fn frame(&self, idx: usize) -> Result<Arc<Snapshot>, String> {
        self.frames
            .get(idx)
            .map(Arc::clone)
            .ok_or_else(|| format!("frame index {idx} out of bounds (len {})", self.frames.len()))
    }

    fn frame_times(&self) -> Result<Vec<f64>, String> {
        Ok(self.frames.iter().map(|f| f.t).collect())
    }

    fn soil_at(&self, idx: usize) -> Result<Vec<Vec<TerrainTile>>, String> {
        if !self.stats.has_soil || self.frames.is_empty() {
            return Ok(Vec::new());
        }
        if idx >= self.frames.len() {
            return Err(format!("soil frame index {idx} out of bounds (len {})", self.frames.len()));
        }
        let mut acc = SoilAccum::default();
        for f in &self.frames[..=idx] {
            acc.apply(&f.soil);
        }
        Ok(acc.snapshot_tiles())
    }

    fn domain_frame_len(&self, section_id: &str, domain_idx: usize) -> usize {
        self.domain_frames.get(&(section_id.to_string(), domain_idx)).map_or(0, Vec::len)
    }

    fn domain_frame_bytes(&self, section_id: &str, domain_idx: usize, idx: usize) -> Result<Arc<[u8]>, String> {
        let frames = self
            .domain_frames
            .get(&(section_id.to_string(), domain_idx))
            .ok_or_else(|| format!("domain frames '{section_id}[{domain_idx}]' not found"))?;
        frames.get(idx).map(Arc::clone).ok_or_else(|| {
            format!("domain frame index {idx} out of bounds for '{section_id}[{domain_idx}]' (len {})", frames.len())
        })
    }

    fn domain_frame_keys(&self) -> Vec<(String, usize)> {
        self.domain_frames.keys().cloned().collect()
    }
}

// ===========================================================================
// On-Disk HDF5 Store Metadata & Streaming Writer
// ===========================================================================

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct DomainFrameDesc {
    section_id: String,
    domain_idx: usize,
    ds_key: String,
    n_frames: usize,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct SoilKeyframeEntry {
    frame_idx: usize,
    byte_start: u64,
    byte_end: u64,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct StoreMeta {
    format_version: u32,
    stats: StoreStats,
    n_channels: usize,
    #[serde(default)]
    domain_frames: Vec<DomainFrameDesc>,
    #[serde(default)]
    soil_keyframes: Vec<SoilKeyframeEntry>,
}

struct DomainStreamState {
    ds_key: String,
    stream: ResizableChunkStream,
    offsets: Vec<u64>,
    bytes_written: u64,
}

struct SpilledHdf5Writer {
    path: PathBuf,
    writer: Option<Hdf5Writer<BufWriter<File>>>,
    time_stream: Option<ResizableChunkStream>,
    channel_streams: Vec<ResizableChunkStream>,
    channel_chunk_elems: usize,
    frame_t_stream: Option<ResizableChunkStream>,
    frame_blob_stream: Option<ResizableChunkStream>,
    frame_blob_chunk_bytes: usize,
    frame_offsets: Vec<u64>,
    frame_bytes_written: u64,
    soil_acc: SoilAccum,
    soil_kf_stream: Option<ResizableChunkStream>,
    soil_kf_bytes_written: u64,
    soil_keyframes: Vec<SoilKeyframeEntry>,
    domain_streams: BTreeMap<(String, usize), DomainStreamState>,
    stats: StoreStats,
    cleanup_on_drop: bool,
}

impl SpilledHdf5Writer {
    fn create(
        path: &Path,
        n_channels: usize,
        channel_chunk_elems: usize,
        frame_blob_chunk_bytes: usize,
    ) -> Result<Self, String> {
        let file = File::create(path).map_err(|e| format!("create spill HDF5 file '{}': {e}", path.display()))?;
        let mut writer = Hdf5Writer::new(BufWriter::new(file))?;
        writer.ensure_group("/omp_store")?;
        writer.ensure_group("/omp_store/channels")?;
        writer.ensure_group("/omp_store/frames")?;

        let time_stream = ResizableChunkStream::new(
            "/omp_store/time",
            DType::F64,
            &[],
            Some(channel_chunk_elems),
            DEFAULT_STREAM_DEFLATE_LEVEL,
            vec![],
        )?;
        let mut channel_streams = Vec::with_capacity(n_channels);
        for k in 0..n_channels {
            channel_streams.push(ResizableChunkStream::new(
                &format!("/omp_store/channels/c{k:04}"),
                DType::F64,
                &[],
                Some(channel_chunk_elems),
                DEFAULT_STREAM_DEFLATE_LEVEL,
                vec![("index".into(), AttrValue::U64(k as u64))],
            )?);
        }
        let frame_t_stream = ResizableChunkStream::new(
            "/omp_store/frames/t",
            DType::F64,
            &[],
            Some(4096),
            DEFAULT_STREAM_DEFLATE_LEVEL,
            vec![],
        )?;
        let frame_blob_stream = ResizableChunkStream::new(
            "/omp_store/frames/blob",
            DType::U8,
            &[],
            Some(frame_blob_chunk_bytes),
            DEFAULT_STREAM_DEFLATE_LEVEL,
            vec![],
        )?;

        let stats =
            StoreStats { n_channels, channel_stats: vec![ChannelSummary::default(); n_channels], ..Default::default() };

        Ok(Self {
            path: path.to_path_buf(),
            writer: Some(writer),
            time_stream: Some(time_stream),
            channel_streams,
            channel_chunk_elems,
            frame_t_stream: Some(frame_t_stream),
            frame_blob_stream: Some(frame_blob_stream),
            frame_blob_chunk_bytes,
            frame_offsets: vec![0],
            frame_bytes_written: 0,
            soil_acc: SoilAccum::default(),
            soil_kf_stream: None,
            soil_kf_bytes_written: 0,
            soil_keyframes: Vec::new(),
            domain_streams: BTreeMap::new(),
            stats,
            cleanup_on_drop: true,
        })
    }

    fn push_sample(&mut self, t: f64, values: &[f64]) -> Result<(), String> {
        let w = self.writer.as_mut().ok_or("spill writer already finished")?;
        let prev_samples = self.stats.n_samples;
        if values.len() > self.channel_streams.len() {
            let old = self.channel_streams.len();
            let nan_bytes = f64::NAN.to_le_bytes();
            for k in old..values.len() {
                let mut stream = ResizableChunkStream::new(
                    &format!("/omp_store/channels/c{k:04}"),
                    DType::F64,
                    &[],
                    Some(self.channel_chunk_elems),
                    DEFAULT_STREAM_DEFLATE_LEVEL,
                    vec![("index".into(), AttrValue::U64(k as u64))],
                )?;
                if prev_samples > 0 {
                    let mut pad = Vec::with_capacity(prev_samples * 8);
                    for _ in 0..prev_samples {
                        pad.extend_from_slice(&nan_bytes);
                    }
                    stream.push_rows(w, &pad)?;
                }
                self.channel_streams.push(stream);
            }
            self.stats.n_channels = values.len();
            self.stats.channel_stats.resize_with(values.len(), ChannelSummary::default);
        }

        self.time_stream.as_mut().ok_or("spill writer already finished")?.push_rows(w, &t.to_le_bytes())?;
        for (k, stream) in self.channel_streams.iter_mut().enumerate() {
            let v = values.get(k).copied().unwrap_or(f64::NAN);
            stream.push_rows(w, &v.to_le_bytes())?;
        }
        self.stats.record_sample(t, values);
        Ok(())
    }

    fn push_frame(&mut self, snap: &Snapshot) -> Result<(), String> {
        let w = self.writer.as_mut().ok_or("spill writer already finished")?;
        let frame_idx = self.stats.n_frames;
        let encoded = encode_snapshot(snap)?;
        self.frame_t_stream.as_mut().ok_or("spill writer already finished")?.push_rows(w, &snap.t.to_le_bytes())?;
        self.frame_blob_stream.as_mut().ok_or("spill writer already finished")?.push_rows(w, &encoded)?;
        self.frame_bytes_written += encoded.len() as u64;
        self.frame_offsets.push(self.frame_bytes_written);
        self.stats.record_frame(snap);

        if self.stats.has_soil {
            self.soil_acc.apply(&snap.soil);
            let need_kf = self.soil_keyframes.is_empty() || frame_idx.is_multiple_of(SOIL_KEYFRAME_STRIDE);
            if need_kf {
                let kf_stream = match self.soil_kf_stream.as_mut() {
                    Some(s) => s,
                    None => {
                        let s = ResizableChunkStream::new(
                            "/omp_store/frames/soil_kf_blob",
                            DType::U8,
                            &[],
                            Some(self.frame_blob_chunk_bytes),
                            DEFAULT_STREAM_DEFLATE_LEVEL,
                            vec![],
                        )?;
                        self.soil_kf_stream.insert(s)
                    }
                };
                let tiles = self.soil_acc.snapshot_tiles();
                let mut kf_bytes = Vec::new();
                encode_soil_tiles_into(&mut kf_bytes, &tiles)?;
                let start = self.soil_kf_bytes_written;
                kf_stream.push_rows(w, &kf_bytes)?;
                self.soil_kf_bytes_written += kf_bytes.len() as u64;
                self.soil_keyframes.push(SoilKeyframeEntry {
                    frame_idx,
                    byte_start: start,
                    byte_end: self.soil_kf_bytes_written,
                });
            }
        }
        Ok(())
    }

    fn push_domain_frame(&mut self, section_id: &str, domain_idx: usize, payload: &[u8]) -> Result<(), String> {
        let w = self.writer.as_mut().ok_or("spill writer already finished")?;
        let map_key = (section_id.to_string(), domain_idx);
        let next_id = self.domain_streams.len();
        let entry = match self.domain_streams.get_mut(&map_key) {
            Some(e) => e,
            None => {
                let ds_key = format!("dom_{next_id:04}");
                w.ensure_group(&format!("/omp_store/domain_frames/{ds_key}"))?;
                let stream = ResizableChunkStream::new(
                    &format!("/omp_store/domain_frames/{ds_key}/blob"),
                    DType::U8,
                    &[],
                    Some(self.frame_blob_chunk_bytes),
                    DEFAULT_STREAM_DEFLATE_LEVEL,
                    vec![],
                )?;
                self.domain_streams.entry(map_key).or_insert(DomainStreamState {
                    ds_key,
                    stream,
                    offsets: vec![0],
                    bytes_written: 0,
                })
            }
        };
        entry.stream.push_rows(w, payload)?;
        entry.bytes_written += payload.len() as u64;
        entry.offsets.push(entry.bytes_written);
        self.stats.estimated_ram_bytes = self.stats.estimated_ram_bytes.saturating_add(payload.len() as u64);
        Ok(())
    }

    fn flush(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn finish_and_open(mut self, cache_budget_bytes: usize, remove_on_drop: bool) -> Result<FileBackedStore, String> {
        let mut w = self.writer.take().ok_or("spill writer already finished")?;
        if let Some(s) = self.time_stream.take() {
            s.finish(&mut w)?;
        }
        for stream in self.channel_streams.drain(..) {
            stream.finish(&mut w)?;
        }
        if let Some(s) = self.frame_t_stream.take() {
            s.finish(&mut w)?;
        }
        if let Some(s) = self.frame_blob_stream.take() {
            s.finish(&mut w)?;
        }

        let frame_off_bytes: Vec<u8> = self.frame_offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.write_dataset_auto(
            "/omp_store/frames/offsets",
            DType::U64,
            &[self.frame_offsets.len() as u64],
            &frame_off_bytes,
            &[],
        )?;

        if let Some(kf_stream) = self.soil_kf_stream.take() {
            kf_stream.finish(&mut w)?;
        }

        let mut domain_descs = Vec::with_capacity(self.domain_streams.len());
        let streams = std::mem::take(&mut self.domain_streams);
        for ((section_id, domain_idx), state) in streams {
            let n_frames = state.offsets.len().saturating_sub(1);
            let ds_key = state.ds_key.clone();
            state.stream.finish(&mut w)?;
            let off_bytes: Vec<u8> = state.offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
            w.write_dataset_auto(
                &format!("/omp_store/domain_frames/{ds_key}/offsets"),
                DType::U64,
                &[state.offsets.len() as u64],
                &off_bytes,
                &[],
            )?;
            domain_descs.push(DomainFrameDesc { section_id, domain_idx, ds_key, n_frames });
        }

        w.write_dataset_auto(
            "/omp_store/format_version",
            DType::U32,
            &[],
            &RESULT_STORE_FORMAT_VERSION.to_le_bytes(),
            &[],
        )?;

        let meta = StoreMeta {
            format_version: RESULT_STORE_FORMAT_VERSION,
            stats: self.stats.clone(),
            n_channels: self.stats.n_channels,
            domain_frames: domain_descs,
            soil_keyframes: std::mem::take(&mut self.soil_keyframes),
        };
        let meta_bytes = serde_json::to_vec(&meta).map_err(|e| format!("serialize store meta: {e}"))?;
        w.write_dataset_auto("/omp_store/meta_json", DType::U8, &[meta_bytes.len() as u64], &meta_bytes, &[])?;

        let mut buf_file = w.finish()?;
        buf_file.flush().map_err(|e| format!("flush spill HDF5 file: {e}"))?;
        drop(buf_file);

        // Transfer file ownership to FileBackedStore before disarming writer cleanup.
        let path = self.path.clone();
        self.cleanup_on_drop = false;
        FileBackedStore::open_with_options(&path, cache_budget_bytes, remove_on_drop)
    }
}

impl Drop for SpilledHdf5Writer {
    fn drop(&mut self) {
        if self.cleanup_on_drop {
            self.writer.take();
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// ===========================================================================
// Backend 2: FileBackedStore (Chunk-Indexed HDF5 + Byte-Budgeted LRU Cache)
// ===========================================================================

struct IndexedDomainFrames {
    n_frames: usize,
    offsets_idx: DatasetChunkIndex,
    blob_idx: DatasetChunkIndex,
}

/// Chunked HDF5-backed random-access [`ResultStore`] with a byte-budgeted [`FrameLruCache`].
///
/// Opening a multi-GB store parses only the HDF5 superblock, `/omp_store/meta_json`, and
/// dataset chunk B-tree indices — never calling `std::fs::read` on the full file.
pub struct FileBackedStore {
    key: StoreKey,
    path: PathBuf,
    prefix: String,
    remove_on_drop: bool,
    reader: Hdf5RandomAccessReader<FileHdf5Source>,
    stats: StoreStats,
    time_idx: DatasetChunkIndex,
    channel_indices: Vec<DatasetChunkIndex>,
    frame_offsets_idx: DatasetChunkIndex,
    frame_blob_idx: DatasetChunkIndex,
    soil_kf_blob_idx: Option<DatasetChunkIndex>,
    soil_keyframes: Vec<SoilKeyframeEntry>,
    domain_indices: BTreeMap<(String, usize), IndexedDomainFrames>,
    frame_cache: Mutex<FrameLruCache>,
}

impl FileBackedStore {
    /// Opens an existing chunked HDF5 result store from `path` with the default LRU cache budget.
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::open_with_options(path, cache_budget_bytes(), false)
    }

    /// Opens an existing chunked HDF5 result store with explicit cache budget and drop policy.
    pub fn open_with_options(path: &Path, cache_budget_bytes: usize, remove_on_drop: bool) -> Result<Self, String> {
        Self::open_at_prefix(path, "/omp_store", cache_budget_bytes, remove_on_drop)
    }

    /// Opens a chunked HDF5 result store located under group `prefix` (e.g. `"/omp_store"` or
    /// `"/omp/cases/case_0/store"`) without reading the full file into memory.
    pub fn open_at_prefix(
        path: &Path,
        prefix: &str,
        cache_budget_bytes: usize,
        remove_on_drop: bool,
    ) -> Result<Self, String> {
        let pfx = prefix.trim_end_matches('/').to_string();
        let reader = Hdf5RandomAccessReader::open_file(path)?;
        let disk_bytes = reader.source().len();
        let ver = reader.read_u32_scalar(&format!("{pfx}/format_version"))?;
        if ver != RESULT_STORE_FORMAT_VERSION {
            return Err(format!(
                "unsupported result store format version {ver} (expected {RESULT_STORE_FORMAT_VERSION})"
            ));
        }

        let meta_bytes = reader.read_u8_vec(&format!("{pfx}/meta_json"))?;
        let mut meta: StoreMeta =
            serde_json::from_slice(&meta_bytes).map_err(|e| format!("parse store meta_json: {e}"))?;
        meta.stats.spilled_disk_bytes = disk_bytes;
        meta.stats.estimated_ram_bytes = 0;

        let time_idx = reader.index_dataset(&format!("{pfx}/time"))?;
        let mut channel_indices = Vec::with_capacity(meta.n_channels);
        for k in 0..meta.n_channels {
            channel_indices.push(reader.index_dataset(&format!("{pfx}/channels/c{k:04}"))?);
        }
        let frame_offsets_idx = reader.index_dataset(&format!("{pfx}/frames/offsets"))?;
        let frame_blob_idx = reader.index_dataset(&format!("{pfx}/frames/blob"))?;
        let kf_path = format!("{pfx}/frames/soil_kf_blob");
        let soil_kf_blob_idx = if reader.exists(&kf_path) { Some(reader.index_dataset(&kf_path)?) } else { None };

        let mut domain_indices = BTreeMap::new();
        for desc in meta.domain_frames {
            let offsets_idx = reader.index_dataset(&format!("{pfx}/domain_frames/{}/offsets", desc.ds_key))?;
            let blob_idx = reader.index_dataset(&format!("{pfx}/domain_frames/{}/blob", desc.ds_key))?;
            domain_indices.insert(
                (desc.section_id, desc.domain_idx),
                IndexedDomainFrames { n_frames: desc.n_frames, offsets_idx, blob_idx },
            );
        }

        Ok(Self {
            key: StoreKey::fresh(),
            path: path.to_path_buf(),
            prefix: pfx,
            remove_on_drop,
            reader,
            stats: meta.stats,
            time_idx,
            channel_indices,
            frame_offsets_idx,
            frame_blob_idx,
            soil_kf_blob_idx,
            soil_keyframes: meta.soil_keyframes,
            domain_indices,
            frame_cache: Mutex::new(FrameLruCache::new(cache_budget_bytes)),
        })
    }

    /// Returns current LRU frame cache occupancy and hit/miss/eviction statistics.
    pub fn cache_stats(&self) -> CacheStats {
        self.frame_cache.lock().map(|c| c.stats()).unwrap_or_else(|e| e.into_inner().stats())
    }

    /// Configures whether frame `0` is pinned in the LRU cache.
    pub fn set_pin_frame_zero(&self, pin: bool) {
        if let Ok(mut guard) = self.frame_cache.lock() {
            guard.set_pin_frame_zero(pin);
        }
    }

    /// Clears all decoded frames currently held in the LRU cache.
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.frame_cache.lock() {
            guard.clear();
        }
    }

    /// Persists a temporary spill file to `dest` via hard-link or copy (disabling auto-removal).
    pub fn persist_to(&mut self, dest: &Path) -> Result<(), String> {
        if dest == self.path {
            self.remove_on_drop = false;
            return Ok(());
        }
        if dest.exists() {
            let _ = std::fs::remove_file(dest);
        }
        if std::fs::hard_link(&self.path, dest).is_err() {
            std::fs::copy(&self.path, dest)
                .map_err(|e| format!("copy spill store '{}' -> '{}': {e}", self.path.display(), dest.display()))?;
        }
        let old = std::mem::replace(&mut self.path, dest.to_path_buf());
        if self.remove_on_drop {
            let _ = std::fs::remove_file(&old);
        }
        self.remove_on_drop = false;
        Ok(())
    }

    fn read_frame_from_disk(&self, idx: usize) -> Result<Arc<Snapshot>, String> {
        if idx >= self.stats.n_frames {
            return Err(format!("frame index {idx} out of bounds (len {})", self.stats.n_frames));
        }
        let bounds = self.reader.read_u64_slice(&self.frame_offsets_idx, idx..idx + 2)?;
        if bounds.len() != 2 || bounds[0] > bounds[1] {
            return Err(format!("corrupted frame offset table at frame {idx}"));
        }
        let start = usize::try_from(bounds[0]).map_err(|_| "frame offset overflow")?;
        let end = usize::try_from(bounds[1]).map_err(|_| "frame offset overflow")?;
        let bytes = self.reader.read_u8_slice(&self.frame_blob_idx, start..end)?;
        let snap = decode_snapshot(&bytes)?;
        Ok(Arc::new(snap))
    }
}

impl Drop for FileBackedStore {
    fn drop(&mut self) {
        if self.remove_on_drop {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

impl fmt::Debug for FileBackedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileBackedStore")
            .field("key", &self.key)
            .field("path", &self.path)
            .field("stats", &self.stats)
            .field("cache", &self.cache_stats())
            .finish()
    }
}

impl ResultStore for FileBackedStore {
    fn key(&self) -> StoreKey {
        self.key
    }

    fn stats(&self) -> StoreStats {
        let mut s = self.stats.clone();
        s.estimated_ram_bytes = self.cache_stats().bytes_used as u64;
        s
    }

    fn time_len(&self) -> usize {
        self.time_idx.row_count() as usize
    }

    fn time_slice(&self, range: Range<usize>) -> Result<Vec<f64>, String> {
        self.reader.read_f64_slice(&self.time_idx, range)
    }

    fn channel_count(&self) -> usize {
        self.channel_indices.len()
    }

    fn channel_slice(&self, ch: usize, range: Range<usize>) -> Result<Vec<f64>, String> {
        let idx = self
            .channel_indices
            .get(ch)
            .ok_or_else(|| format!("channel index {ch} out of bounds (count {})", self.channel_indices.len()))?;
        self.reader.read_f64_slice(idx, range)
    }

    fn frame_len(&self) -> usize {
        self.stats.n_frames
    }

    fn frame(&self, idx: usize) -> Result<Arc<Snapshot>, String> {
        if idx >= self.stats.n_frames {
            return Err(format!("frame index {idx} out of bounds (len {})", self.stats.n_frames));
        }
        {
            let mut cache = self.frame_cache.lock().map_err(|_| "frame cache lock poisoned")?;
            if let Some(hit) = cache.get(idx) {
                return Ok(hit);
            }
        }
        let decoded = self.read_frame_from_disk(idx)?;
        let approx = StoreStats::approx_snapshot_bytes(&decoded) as usize;
        {
            let mut cache = self.frame_cache.lock().map_err(|_| "frame cache lock poisoned")?;
            cache.insert(idx, Arc::clone(&decoded), approx);
        }
        Ok(decoded)
    }

    fn frame_times(&self) -> Result<Vec<f64>, String> {
        if self.stats.n_frames == 0 {
            return Ok(Vec::new());
        }
        self.reader.read_f64_vec(&format!("{}/frames/t", self.prefix))
    }

    fn soil_at(&self, idx: usize) -> Result<Vec<Vec<TerrainTile>>, String> {
        if !self.stats.has_soil || self.stats.n_frames == 0 {
            return Ok(Vec::new());
        }
        if idx >= self.stats.n_frames {
            return Err(format!("soil frame index {idx} out of bounds (len {})", self.stats.n_frames));
        }
        let mut acc = SoilAccum::default();
        let mut replay_start = 0usize;

        if let Some(kf_blob) = self.soil_kf_blob_idx.as_ref() {
            // Find the latest keyframe at or before `idx`.
            let pos = self.soil_keyframes.partition_point(|k| k.frame_idx <= idx);
            if pos > 0 {
                let kf = &self.soil_keyframes[pos - 1];
                let s = usize::try_from(kf.byte_start).map_err(|_| "soil kf offset overflow")?;
                let e = usize::try_from(kf.byte_end).map_err(|_| "soil kf offset overflow")?;
                let raw = self.reader.read_u8_slice(kf_blob, s..e)?;
                let mut cur = BinCursor::new(&raw);
                let tiles = decode_soil_tiles(&mut cur)?;
                acc.apply(&tiles);
                replay_start = kf.frame_idx + 1;
            }
        }

        for f in replay_start..=idx {
            let snap = self.frame(f)?;
            acc.apply(&snap.soil);
        }
        Ok(acc.snapshot_tiles())
    }

    fn domain_frame_len(&self, section_id: &str, domain_idx: usize) -> usize {
        self.domain_indices.get(&(section_id.to_string(), domain_idx)).map_or(0, |d| d.n_frames)
    }

    fn domain_frame_bytes(&self, section_id: &str, domain_idx: usize, idx: usize) -> Result<Arc<[u8]>, String> {
        let dom = self
            .domain_indices
            .get(&(section_id.to_string(), domain_idx))
            .ok_or_else(|| format!("domain frames '{section_id}[{domain_idx}]' not found"))?;
        if idx >= dom.n_frames {
            return Err(format!(
                "domain frame index {idx} out of bounds for '{section_id}[{domain_idx}]' (len {})",
                dom.n_frames
            ));
        }
        let bounds = self.reader.read_u64_slice(&dom.offsets_idx, idx..idx + 2)?;
        if bounds.len() != 2 || bounds[0] > bounds[1] {
            return Err(format!("corrupted domain frame offset table at {idx}"));
        }
        let s = usize::try_from(bounds[0]).map_err(|_| "domain frame offset overflow")?;
        let e = usize::try_from(bounds[1]).map_err(|_| "domain frame offset overflow")?;
        let bytes = self.reader.read_u8_slice(&dom.blob_idx, s..e)?;
        Ok(Arc::from(bytes.into_boxed_slice()))
    }

    fn domain_frame_keys(&self) -> Vec<(String, usize)> {
        self.domain_indices.keys().cloned().collect()
    }

    fn backing_path(&self) -> Option<&Path> {
        Some(&self.path)
    }
}

// ===========================================================================
// AnyResultStore Enum & SpillingResultSink
// ===========================================================================

/// Concrete enum wrapping either [`InMemoryStore`] or [`FileBackedStore`] for zero-allocation
/// dispatch when callers do not need `Arc<dyn ResultStore>`.
#[derive(Debug)]
pub enum AnyResultStore {
    InMemory(InMemoryStore),
    FileBacked(FileBackedStore),
}

impl AnyResultStore {
    pub fn as_in_memory(&self) -> Option<&InMemoryStore> {
        match self {
            AnyResultStore::InMemory(s) => Some(s),
            AnyResultStore::FileBacked(_) => None,
        }
    }

    pub fn as_file_backed(&self) -> Option<&FileBackedStore> {
        match self {
            AnyResultStore::InMemory(_) => None,
            AnyResultStore::FileBacked(s) => Some(s),
        }
    }
}

/// Streams a [`ResultStore`] into group `prefix` inside an open [`Hdf5Writer`] at `O(chunk)`
/// memory, optionally hard-linking already-written `time` and `channels` datasets to avoid duplication.
pub fn write_store_into_hdf5<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    prefix: &str,
    store: &dyn ResultStore,
    linked_time_addr: Option<u64>,
    linked_channel_addrs: &HashMap<usize, u64>,
) -> Result<(), String> {
    let pfx = prefix.trim_end_matches('/');
    w.ensure_group(pfx)?;
    w.ensure_group(&format!("{pfx}/channels"))?;
    w.ensure_group(&format!("{pfx}/frames"))?;
    let n_samples = store.time_len();
    let n_channels = store.channel_count();
    let chunk = DEFAULT_CHANNEL_CHUNK_ELEMS;

    if let Some(addr) = linked_time_addr {
        w.link_dataset(&format!("{pfx}/time"), addr)?;
    } else {
        let mut ts = ResizableChunkStream::new(
            &format!("{pfx}/time"),
            DType::F64,
            &[],
            Some(chunk),
            DEFAULT_STREAM_DEFLATE_LEVEL,
            vec![],
        )?;
        for start in (0..n_samples).step_by(chunk) {
            let vals = store.time_slice(start..(start + chunk).min(n_samples))?;
            let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            ts.push_rows(w, &bytes)?;
        }
        ts.finish(w)?;
    }
    for k in 0..n_channels {
        let cpath = format!("{pfx}/channels/c{k:04}");
        if let Some(&addr) = linked_channel_addrs.get(&k) {
            w.link_dataset(&cpath, addr)?;
        } else {
            let mut cs = ResizableChunkStream::new(
                &cpath,
                DType::F64,
                &[],
                Some(chunk),
                DEFAULT_STREAM_DEFLATE_LEVEL,
                vec![("index".into(), AttrValue::U64(k as u64))],
            )?;
            for start in (0..n_samples).step_by(chunk) {
                let vals = store.channel_slice(k, start..(start + chunk).min(n_samples))?;
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                cs.push_rows(w, &bytes)?;
            }
            cs.finish(w)?;
        }
    }

    let n_frames = store.frame_len();
    let mut ft = ResizableChunkStream::new(
        &format!("{pfx}/frames/t"),
        DType::F64,
        &[],
        Some(4096),
        DEFAULT_STREAM_DEFLATE_LEVEL,
        vec![],
    )?;
    let mut fb = ResizableChunkStream::new(
        &format!("{pfx}/frames/blob"),
        DType::U8,
        &[],
        Some(DEFAULT_FRAME_BLOB_CHUNK_BYTES),
        DEFAULT_STREAM_DEFLATE_LEVEL,
        vec![],
    )?;
    let mut frame_offsets = Vec::with_capacity(n_frames + 1);
    frame_offsets.push(0u64);
    let mut blob_pos = 0u64;
    let mut soil_acc = SoilAccum::default();
    let mut soil_kf_stream: Option<ResizableChunkStream> = None;
    let mut soil_kf_pos = 0u64;
    let mut soil_keyframes = Vec::new();
    let stats = store.stats();

    for fi in 0..n_frames {
        let snap = store.frame(fi)?;
        let enc = encode_snapshot(&snap)?;
        ft.push_rows(w, &snap.t.to_le_bytes())?;
        fb.push_rows(w, &enc)?;
        blob_pos += enc.len() as u64;
        frame_offsets.push(blob_pos);
        if stats.has_soil {
            soil_acc.apply(&snap.soil);
            if soil_keyframes.is_empty() || fi.is_multiple_of(SOIL_KEYFRAME_STRIDE) {
                let s = match soil_kf_stream.as_mut() {
                    Some(s) => s,
                    None => soil_kf_stream.insert(ResizableChunkStream::new(
                        &format!("{pfx}/frames/soil_kf_blob"),
                        DType::U8,
                        &[],
                        Some(DEFAULT_FRAME_BLOB_CHUNK_BYTES),
                        DEFAULT_STREAM_DEFLATE_LEVEL,
                        vec![],
                    )?),
                };
                let mut kf_bytes = Vec::new();
                encode_soil_tiles_into(&mut kf_bytes, &soil_acc.snapshot_tiles())?;
                let start = soil_kf_pos;
                s.push_rows(w, &kf_bytes)?;
                soil_kf_pos += kf_bytes.len() as u64;
                soil_keyframes.push(SoilKeyframeEntry { frame_idx: fi, byte_start: start, byte_end: soil_kf_pos });
            }
        }
    }
    ft.finish(w)?;
    fb.finish(w)?;
    let off_bytes: Vec<u8> = frame_offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
    w.write_dataset_auto(&format!("{pfx}/frames/offsets"), DType::U64, &[frame_offsets.len() as u64], &off_bytes, &[])?;
    if let Some(s) = soil_kf_stream {
        s.finish(w)?;
    }
    let mut domain_descs = Vec::new();
    for (seq, (section_id, domain_idx)) in store.domain_frame_keys().into_iter().enumerate() {
        let n_df = store.domain_frame_len(&section_id, domain_idx);
        if n_df == 0 {
            continue;
        }
        let ds_key = format!("dom_{seq:04}");
        w.ensure_group(&format!("{pfx}/domain_frames/{ds_key}"))?;
        let mut ds_blob = ResizableChunkStream::new(
            &format!("{pfx}/domain_frames/{ds_key}/blob"),
            DType::U8,
            &[],
            Some(DEFAULT_FRAME_BLOB_CHUNK_BYTES),
            DEFAULT_STREAM_DEFLATE_LEVEL,
            vec![],
        )?;
        let mut offs = Vec::with_capacity(n_df + 1);
        offs.push(0u64);
        let mut pos = 0u64;
        for fi in 0..n_df {
            let bytes = store.domain_frame_bytes(&section_id, domain_idx, fi)?;
            ds_blob.push_rows(w, &bytes)?;
            pos += bytes.len() as u64;
            offs.push(pos);
        }
        ds_blob.finish(w)?;
        let off_bytes: Vec<u8> = offs.iter().flat_map(|v| v.to_le_bytes()).collect();
        w.write_dataset_auto(
            &format!("{pfx}/domain_frames/{ds_key}/offsets"),
            DType::U64,
            &[offs.len() as u64],
            &off_bytes,
            &[],
        )?;
        domain_descs.push(DomainFrameDesc { section_id, domain_idx, ds_key, n_frames: n_df });
    }
    w.write_dataset_auto(
        &format!("{pfx}/format_version"),
        DType::U32,
        &[],
        &RESULT_STORE_FORMAT_VERSION.to_le_bytes(),
        &[],
    )?;
    let meta = StoreMeta {
        format_version: RESULT_STORE_FORMAT_VERSION,
        stats,
        n_channels,
        domain_frames: domain_descs,
        soil_keyframes,
    };
    let meta_bytes = serde_json::to_vec(&meta).map_err(|e| format!("serialize store meta: {e}"))?;
    w.write_dataset_auto(&format!("{pfx}/meta_json"), DType::U8, &[meta_bytes.len() as u64], &meta_bytes, &[])
}

/// Streams a [`crate::run::CaseResult`]'s 3D snapshots (either from an attached [`ResultStore`] or
/// directly from in-memory `CaseResult::frames` without cloning) into HDF5 group `prefix`,
/// hard-linking already-written `time` and `channels` datasets to avoid duplication.
///
/// Marks the group attribute `paged = 1` when `r` was already backed by a [`ResultStore`], or
/// `paged = 0` for in-memory results (allowing [`crate::io::hdf5::load_ompr_hdf5_paged`] to
/// materialize small results into `CaseResult::frames` while keeping large/spilled archives paged).
pub(crate) fn write_case_store_into_hdf5<W: Write + Seek>(
    w: &mut Hdf5Writer<W>,
    prefix: &str,
    r: &crate::run::CaseResult,
    linked_time_addr: Option<u64>,
    linked_channel_addrs: &HashMap<usize, u64>,
) -> Result<(), String> {
    let pfx = prefix.trim_end_matches('/');
    if let Some(store) = &r.store
        && r.frames.is_empty()
    {
        write_store_into_hdf5(w, pfx, store.as_ref(), linked_time_addr, linked_channel_addrs)?;
        w.set_group_attr(pfx, "paged", AttrValue::U32(1))?;
        return Ok(());
    }
    if r.frames.is_empty() {
        return Ok(());
    }

    w.ensure_group(pfx)?;
    w.ensure_group(&format!("{pfx}/channels"))?;
    w.ensure_group(&format!("{pfx}/frames"))?;
    w.set_group_attr(pfx, "paged", AttrValue::U32(0))?;

    let n_samples = r.time.len();
    let n_channels = r.data.len();
    let chunk = DEFAULT_CHANNEL_CHUNK_ELEMS;

    if let Some(addr) = linked_time_addr {
        w.link_dataset(&format!("{pfx}/time"), addr)?;
    } else {
        let mut ts = ResizableChunkStream::new(
            &format!("{pfx}/time"),
            DType::F64,
            &[],
            Some(chunk),
            DEFAULT_STREAM_DEFLATE_LEVEL,
            vec![],
        )?;
        for start in (0..n_samples).step_by(chunk) {
            let end = (start + chunk).min(n_samples);
            let bytes: Vec<u8> = r.time[start..end].iter().flat_map(|v| v.to_le_bytes()).collect();
            ts.push_rows(w, &bytes)?;
        }
        ts.finish(w)?;
    }
    for k in 0..n_channels {
        let cpath = format!("{pfx}/channels/c{k:04}");
        if let Some(&addr) = linked_channel_addrs.get(&k) {
            w.link_dataset(&cpath, addr)?;
        } else {
            let mut cs = ResizableChunkStream::new(
                &cpath,
                DType::F64,
                &[],
                Some(chunk),
                DEFAULT_STREAM_DEFLATE_LEVEL,
                vec![("index".into(), AttrValue::U64(k as u64))],
            )?;
            let col = &r.data[k];
            for start in (0..col.len()).step_by(chunk) {
                let end = (start + chunk).min(col.len());
                let bytes: Vec<u8> = col[start..end].iter().flat_map(|v| v.to_le_bytes()).collect();
                cs.push_rows(w, &bytes)?;
            }
            cs.finish(w)?;
        }
    }

    let mut stats = StoreStats {
        n_samples,
        n_channels,
        t_min: r.time.iter().copied().filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min),
        t_max: r.time.iter().copied().filter(|v| v.is_finite()).fold(f64::NEG_INFINITY, f64::max),
        estimated_ram_bytes: ((n_samples.saturating_mul(1 + n_channels)) * std::mem::size_of::<f64>()) as u64,
        ..Default::default()
    };
    if !stats.t_min.is_finite() {
        stats.t_min = 0.0;
    }
    if !stats.t_max.is_finite() {
        stats.t_max = 0.0;
    }
    stats.channel_stats = r
        .data
        .iter()
        .map(|col| {
            let mut cs = ChannelSummary::default();
            for &v in col {
                cs.push(v);
            }
            cs
        })
        .collect();

    let n_frames = r.frames.len();
    let mut ft = ResizableChunkStream::new(
        &format!("{pfx}/frames/t"),
        DType::F64,
        &[],
        Some(4096),
        DEFAULT_STREAM_DEFLATE_LEVEL,
        vec![],
    )?;
    let mut fb = ResizableChunkStream::new(
        &format!("{pfx}/frames/blob"),
        DType::U8,
        &[],
        Some(DEFAULT_FRAME_BLOB_CHUNK_BYTES),
        DEFAULT_STREAM_DEFLATE_LEVEL,
        vec![],
    )?;
    let mut frame_offsets = Vec::with_capacity(n_frames + 1);
    frame_offsets.push(0u64);
    let mut blob_pos = 0u64;
    let mut soil_acc = SoilAccum::default();
    let mut soil_kf_stream: Option<ResizableChunkStream> = None;
    let mut soil_kf_pos = 0u64;
    let mut soil_keyframes = Vec::new();

    for (fi, snap) in r.frames.iter().enumerate() {
        stats.record_frame(snap);
        let enc = encode_snapshot(snap)?;
        ft.push_rows(w, &snap.t.to_le_bytes())?;
        fb.push_rows(w, &enc)?;
        blob_pos += enc.len() as u64;
        frame_offsets.push(blob_pos);
        if stats.has_soil {
            soil_acc.apply(&snap.soil);
            if soil_keyframes.is_empty() || fi.is_multiple_of(SOIL_KEYFRAME_STRIDE) {
                let s = match soil_kf_stream.as_mut() {
                    Some(s) => s,
                    None => soil_kf_stream.insert(ResizableChunkStream::new(
                        &format!("{pfx}/frames/soil_kf_blob"),
                        DType::U8,
                        &[],
                        Some(DEFAULT_FRAME_BLOB_CHUNK_BYTES),
                        DEFAULT_STREAM_DEFLATE_LEVEL,
                        vec![],
                    )?),
                };
                let mut kf_bytes = Vec::new();
                encode_soil_tiles_into(&mut kf_bytes, &soil_acc.snapshot_tiles())?;
                let start = soil_kf_pos;
                s.push_rows(w, &kf_bytes)?;
                soil_kf_pos += kf_bytes.len() as u64;
                soil_keyframes.push(SoilKeyframeEntry { frame_idx: fi, byte_start: start, byte_end: soil_kf_pos });
            }
        }
    }
    ft.finish(w)?;
    fb.finish(w)?;
    let off_bytes: Vec<u8> = frame_offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
    w.write_dataset_auto(&format!("{pfx}/frames/offsets"), DType::U64, &[frame_offsets.len() as u64], &off_bytes, &[])?;
    if let Some(s) = soil_kf_stream {
        s.finish(w)?;
    }
    w.write_dataset_auto(
        &format!("{pfx}/format_version"),
        DType::U32,
        &[],
        &RESULT_STORE_FORMAT_VERSION.to_le_bytes(),
        &[],
    )?;
    let meta = StoreMeta {
        format_version: RESULT_STORE_FORMAT_VERSION,
        stats,
        n_channels,
        domain_frames: Vec::new(),
        soil_keyframes,
    };
    let meta_bytes = serde_json::to_vec(&meta).map_err(|e| format!("serialize store meta: {e}"))?;
    w.write_dataset_auto(&format!("{pfx}/meta_json"), DType::U8, &[meta_bytes.len() as u64], &meta_bytes, &[])
}

/// Reads the [`StoreStats`] header of an embedded HDF5 result store without loading frame payloads.
pub(crate) fn read_store_stats<S: Hdf5Source>(
    reader: &Hdf5RandomAccessReader<S>,
    prefix: &str,
) -> Result<StoreStats, String> {
    let pfx = prefix.trim_end_matches('/');
    let meta_bytes = reader.read_u8_vec(&format!("{pfx}/meta_json"))?;
    let meta: StoreMeta = serde_json::from_slice(&meta_bytes).map_err(|e| format!("parse {pfx}/meta_json: {e}"))?;
    Ok(meta.stats)
}

/// Decodes all binary snapshots from an embedded HDF5 result store at `prefix`.
pub(crate) fn read_frames_from_store_hdf5<S: Hdf5Source>(
    reader: &Hdf5RandomAccessReader<S>,
    prefix: &str,
) -> Result<Vec<Snapshot>, String> {
    let pfx = prefix.trim_end_matches('/');
    let off_path = format!("{pfx}/frames/offsets");
    let blob_path = format!("{pfx}/frames/blob");
    if !reader.exists(&off_path) || !reader.exists(&blob_path) {
        return Ok(Vec::new());
    }
    let offsets = reader.read_u64_vec(&off_path)?;
    let n_frames = offsets.len().saturating_sub(1);
    if n_frames == 0 {
        return Ok(Vec::new());
    }
    let blob_idx = reader.index_dataset(&blob_path)?;
    let mut frames = Vec::with_capacity(n_frames);
    for fi in 0..n_frames {
        let start = usize::try_from(offsets[fi]).map_err(|_| "frame offset overflow")?;
        let end = usize::try_from(offsets[fi + 1]).map_err(|_| "frame offset overflow")?;
        if start > end {
            return Err(format!("corrupted frame offset table at frame {fi}"));
        }
        let raw = reader.read_u8_slice(&blob_idx, start..end)?;
        frames.push(decode_snapshot(&raw)?);
    }
    Ok(frames)
}

macro_rules! delegate_any_store {
    ($self:expr, $method:ident $(, $arg:expr)*) => {
        match $self {
            AnyResultStore::InMemory(s) => s.$method($($arg),*),
            AnyResultStore::FileBacked(s) => s.$method($($arg),*),
        }
    };
}

impl ResultStore for AnyResultStore {
    fn key(&self) -> StoreKey {
        delegate_any_store!(self, key)
    }
    fn stats(&self) -> StoreStats {
        delegate_any_store!(self, stats)
    }
    fn time_len(&self) -> usize {
        delegate_any_store!(self, time_len)
    }
    fn time_slice(&self, range: Range<usize>) -> Result<Vec<f64>, String> {
        delegate_any_store!(self, time_slice, range)
    }
    fn channel_count(&self) -> usize {
        delegate_any_store!(self, channel_count)
    }
    fn channel_slice(&self, ch: usize, range: Range<usize>) -> Result<Vec<f64>, String> {
        delegate_any_store!(self, channel_slice, ch, range)
    }
    fn time_as_slice(&self) -> Option<&[f64]> {
        delegate_any_store!(self, time_as_slice)
    }
    fn channel_as_slice(&self, ch: usize) -> Option<&[f64]> {
        delegate_any_store!(self, channel_as_slice, ch)
    }
    fn frame_len(&self) -> usize {
        delegate_any_store!(self, frame_len)
    }
    fn frame(&self, idx: usize) -> Result<Arc<Snapshot>, String> {
        delegate_any_store!(self, frame, idx)
    }
    fn frame_times(&self) -> Result<Vec<f64>, String> {
        delegate_any_store!(self, frame_times)
    }
    fn soil_at(&self, idx: usize) -> Result<Vec<Vec<TerrainTile>>, String> {
        delegate_any_store!(self, soil_at, idx)
    }
    fn domain_frame_len(&self, section_id: &str, domain_idx: usize) -> usize {
        delegate_any_store!(self, domain_frame_len, section_id, domain_idx)
    }
    fn domain_frame_bytes(&self, section_id: &str, domain_idx: usize, idx: usize) -> Result<Arc<[u8]>, String> {
        delegate_any_store!(self, domain_frame_bytes, section_id, domain_idx, idx)
    }
    fn domain_frame_keys(&self) -> Vec<(String, usize)> {
        delegate_any_store!(self, domain_frame_keys)
    }
    fn backing_path(&self) -> Option<&Path> {
        delegate_any_store!(self, backing_path)
    }
}

/// Output of [`SpillingResultSink::finalize_for_case`]: either zero-copy in-memory vectors
/// (when the run stayed within the RAM budget) or a temporary chunked HDF5 [`FileBackedStore`]
/// (when the sink streamed to disk mid-run).
pub enum FinalizedSink {
    InMemory { time: Vec<f64>, channels: Vec<Vec<f64>>, frames: Vec<Snapshot> },
    Spilled(Arc<dyn ResultStore>),
}

enum SinkMode {
    InMemory(InMemoryStore),
    Spilled(Box<SpilledHdf5Writer>),
}

/// Adaptive [`ResultSink`] that accumulates in [`InMemoryStore`] below `spill_threshold_bytes`
/// and transparently spills mid-stream to a chunked HDF5 [`FileBackedStore`] once exceeded.
pub struct SpillingResultSink {
    mode: SinkMode,
    spill_threshold_bytes: u64,
    external_ram_bytes: u64,
    cache_budget_bytes: usize,
    spill_dir: Option<PathBuf>,
    target_path: Option<PathBuf>,
    remove_on_drop: bool,
}

impl SpillingResultSink {
    /// Creates a sink using `OMP_RESULT_SPILL_MB` (or automatic RAM-adaptive default) and `OMP_RESULT_CACHE_MB`.
    pub fn new(n_channels: usize) -> Self {
        Self::with_config(n_channels, spill_threshold_bytes(), cache_budget_bytes(), None)
    }

    /// Creates a sink with explicit spill threshold, LRU cache budget, and optional spill directory.
    pub fn with_config(
        n_channels: usize,
        spill_threshold_bytes: u64,
        cache_budget_bytes: usize,
        spill_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            mode: SinkMode::InMemory(InMemoryStore::new(n_channels)),
            spill_threshold_bytes,
            external_ram_bytes: 0,
            cache_budget_bytes,
            spill_dir,
            target_path: None,
            remove_on_drop: true,
        }
    }

    /// Directs any spill file to a fixed destination path (disabling automatic temp deletion).
    pub fn with_target_path(mut self, path: PathBuf) -> Self {
        self.target_path = Some(path);
        self.remove_on_drop = false;
        self
    }

    /// Returns `true` if this sink has already transitioned to streaming HDF5 on disk.
    pub fn is_spilled(&self) -> bool {
        matches!(self.mode, SinkMode::Spilled(_))
    }

    /// Configured RAM threshold in bytes (`u64::MAX` when spilling is disabled).
    pub fn threshold_bytes(&self) -> u64 {
        self.spill_threshold_bytes
    }

    /// Number of scalar time samples pushed so far.
    pub fn sample_count(&self) -> usize {
        match &self.mode {
            SinkMode::InMemory(mem) => mem.stats.n_samples,
            SinkMode::Spilled(writer) => writer.stats.n_samples,
        }
    }

    /// Number of 3D snapshots pushed so far.
    pub fn frame_count(&self) -> usize {
        match &self.mode {
            SinkMode::InMemory(mem) => mem.stats.n_frames,
            SinkMode::Spilled(writer) => writer.stats.n_frames,
        }
    }

    /// Accounts for memory accumulated in companion domain buffers (e.g. `flow_frames`, CFD/SPH,
    /// magnetics frames) and triggers spilling if total live footprint exceeds the threshold.
    pub fn add_external_bytes(&mut self, bytes: u64) -> Result<(), String> {
        self.external_ram_bytes = self.external_ram_bytes.saturating_add(bytes);
        self.maybe_spill()
    }

    /// Appends a shared `Arc<Snapshot>` without cloning when in-memory, spilling mid-stream if
    /// the configured RAM budget is exceeded.
    pub fn push_frame_arc(&mut self, snap: Arc<Snapshot>) -> Result<(), String> {
        match &mut self.mode {
            SinkMode::InMemory(mem) => {
                mem.push_frame_arc(snap);
                self.maybe_spill()?;
            }
            SinkMode::Spilled(writer) => writer.push_frame(&snap)?,
        }
        Ok(())
    }

    fn maybe_spill(&mut self) -> Result<(), String> {
        if self.spill_threshold_bytes == u64::MAX {
            return Ok(());
        }
        let SinkMode::InMemory(mem) = &self.mode else {
            return Ok(());
        };
        let total_est = mem.stats.estimated_ram_bytes.saturating_add(self.external_ram_bytes);
        if total_est <= self.spill_threshold_bytes {
            return Ok(());
        }
        let spill_path = self.target_path.clone().unwrap_or_else(|| next_temp_spill_path(self.spill_dir.as_deref()));

        let mut writer = SpilledHdf5Writer::create(
            &spill_path,
            mem.channels.len(),
            DEFAULT_CHANNEL_CHUNK_ELEMS,
            DEFAULT_FRAME_BLOB_CHUNK_BYTES,
        )?;
        let mut row = vec![f64::NAN; mem.channels.len()];
        for (i, &t) in mem.time.iter().enumerate() {
            for (k, ch) in mem.channels.iter().enumerate() {
                row[k] = ch.get(i).copied().unwrap_or(f64::NAN);
            }
            writer.push_sample(t, &row)?;
        }
        for snap in &mem.frames {
            writer.push_frame(snap)?;
        }
        for ((sec, dom), frames) in &mem.domain_frames {
            for payload in frames {
                writer.push_domain_frame(sec, *dom, payload)?;
            }
        }
        // Transition only after all buffered data is safely flushed; previous InMemoryStore drops here.
        self.mode = SinkMode::Spilled(Box::new(writer));
        Ok(())
    }

    /// Finalizes the sink into a concrete [`AnyResultStore`].
    pub fn finalize_store(self) -> Result<AnyResultStore, String> {
        match self.mode {
            SinkMode::InMemory(mem) => Ok(AnyResultStore::InMemory(mem)),
            SinkMode::Spilled(writer) => {
                let store = writer.finish_and_open(self.cache_budget_bytes, self.remove_on_drop)?;
                Ok(AnyResultStore::FileBacked(store))
            }
        }
    }

    /// Finalizes the sink for [`crate::run::CaseResult`]: moves in-memory arrays zero-copy when
    /// unspilled, or returns the opened temp [`FileBackedStore`] when spilled mid-run.
    pub fn finalize_for_case(self) -> Result<FinalizedSink, String> {
        match self.mode {
            SinkMode::InMemory(mem) => {
                let (time, channels, frames) = mem.into_parts();
                Ok(FinalizedSink::InMemory { time, channels, frames })
            }
            SinkMode::Spilled(writer) => {
                let store = writer.finish_and_open(self.cache_budget_bytes, self.remove_on_drop)?;
                Ok(FinalizedSink::Spilled(Arc::new(store)))
            }
        }
    }
}

impl ResultSink for SpillingResultSink {
    fn push_sample(&mut self, t: f64, channel_values: &[f64]) -> Result<(), String> {
        match &mut self.mode {
            SinkMode::InMemory(mem) => {
                mem.push_sample(t, channel_values);
                self.maybe_spill()?;
            }
            SinkMode::Spilled(writer) => writer.push_sample(t, channel_values)?,
        }
        Ok(())
    }

    fn push_frame(&mut self, snap: Snapshot) -> Result<(), String> {
        match &mut self.mode {
            SinkMode::InMemory(mem) => {
                mem.push_frame(snap);
                self.maybe_spill()?;
            }
            SinkMode::Spilled(writer) => writer.push_frame(&snap)?,
        }
        Ok(())
    }

    fn push_domain_frame(&mut self, section_id: &str, domain_idx: usize, payload: &[u8]) -> Result<(), String> {
        match &mut self.mode {
            SinkMode::InMemory(mem) => {
                mem.push_domain_frame(section_id, domain_idx, payload.to_vec());
                self.maybe_spill()?;
            }
            SinkMode::Spilled(writer) => writer.push_domain_frame(section_id, domain_idx, payload)?,
        }
        Ok(())
    }

    fn stats(&self) -> StoreStats {
        match &self.mode {
            SinkMode::InMemory(mem) => mem.stats(),
            SinkMode::Spilled(writer) => writer.stats.clone(),
        }
    }

    fn flush(&mut self) -> Result<(), String> {
        match &mut self.mode {
            SinkMode::InMemory(_) => Ok(()),
            SinkMode::Spilled(writer) => writer.flush(),
        }
    }

    fn finalize(self: Box<Self>) -> Result<Arc<dyn ResultStore>, String> {
        match self.finalize_store()? {
            AnyResultStore::InMemory(s) => Ok(Arc::new(s)),
            AnyResultStore::FileBacked(s) => Ok(Arc::new(s)),
        }
    }
}

/// Re-export helper so tests and callers can cross-check `ResultStore::soil_at` against direct replay.
pub fn replay_soil_from_slice(frames: &[Snapshot], idx: usize) -> Vec<Vec<TerrainTile>> {
    replay_soil_at(frames, idx)
}

// ===========================================================================
// CaseResult Integration Helpers (ResultStore-backed & In-Memory Accessors)
// ===========================================================================

impl crate::run::CaseResult {
    /// Stable monotonic `(store_id, generation)` identity for cache keys (replaces `.as_ptr()`).
    #[inline]
    pub fn store_key(&self) -> StoreKey {
        if let Some(store) = &self.store {
            return store.key();
        }
        if self.store_key.store_id() != 0 {
            self.store_key
        } else {
            StoreKey(0, ((self.time.len() as u64) << 32) ^ (self.frames.len() as u64) ^ ((self.case as u64) << 56))
        }
    }

    /// Bumps the monotonic cache-invalidation generation after mutating in-memory arrays/frames.
    #[inline]
    pub fn bump_store_generation(&mut self) {
        if self.store_key.store_id() == 0 {
            self.store_key = StoreKey::fresh();
        }
        self.store_key = self.store_key.next_generation();
    }

    /// Attaches a [`ResultStore`] backend and synchronizes [`Self::store_key`].
    pub fn attach_store(&mut self, store: Arc<dyn ResultStore>) {
        self.store_key = store.key();
        self.store = Some(store);
    }

    /// Returns incremental [`StoreStats`] when backed by a [`ResultStore`].
    #[inline]
    pub fn store_stats(&self) -> Option<StoreStats> {
        self.store.as_ref().map(|s| s.stats())
    }

    /// Number of scalar time samples (in-memory `time` or attached `ResultStore`).
    #[inline]
    pub fn sample_count(&self) -> usize {
        if !self.time.is_empty() {
            self.time.len()
        } else if let Some(store) = &self.store {
            store.time_len()
        } else {
            0
        }
    }

    /// Number of recorded 3D animation snapshots (in-memory `frames` or attached `ResultStore`).
    #[inline]
    pub fn frame_count(&self) -> usize {
        if !self.frames.is_empty() {
            self.frames.len()
        } else if let Some(store) = &self.store {
            store.frame_len()
        } else {
            0
        }
    }

    /// Number of samples recorded for channel `ch`.
    #[inline]
    pub fn channel_len(&self, ch: usize) -> usize {
        if let Some(d) = self.data.get(ch)
            && !d.is_empty()
        {
            return d.len();
        }
        if let Some(store) = &self.store
            && ch < store.channel_count()
        {
            return store.time_len();
        }
        0
    }

    /// Reads time samples over `range` (clamped to [`Self::sample_count`]).
    pub fn time_slice(&self, range: std::ops::Range<usize>) -> Vec<f64> {
        let n = self.sample_count();
        let (start, end) = (range.start.min(n), range.end.min(n));
        if start >= end {
            return Vec::new();
        }
        if !self.time.is_empty() {
            self.time[start..end].to_vec()
        } else if let Some(store) = &self.store {
            store.time_slice(start..end).unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    /// Borrows `time` zero-copy when in-memory, or reads from the attached store.
    pub fn time_cow(&self) -> std::borrow::Cow<'_, [f64]> {
        if !self.time.is_empty() {
            std::borrow::Cow::Borrowed(&self.time)
        } else if let Some(store) = &self.store {
            if let Some(sl) = store.time_as_slice() {
                std::borrow::Cow::Borrowed(sl)
            } else {
                std::borrow::Cow::Owned(store.time_slice(0..store.time_len()).unwrap_or_default())
            }
        } else {
            std::borrow::Cow::Borrowed(&[])
        }
    }

    /// Returns time sample `idx` (single-element slice on disk-backed stores).
    pub fn time_at(&self, idx: usize) -> Option<f64> {
        if !self.time.is_empty() {
            self.time.get(idx).copied()
        } else if let Some(store) = &self.store {
            (idx < store.time_len())
                .then(|| store.time_slice(idx..idx + 1).ok().and_then(|v| v.first().copied()))
                .flatten()
        } else {
            None
        }
    }

    /// Reads channel `ch` values over `range` (clamped to [`Self::channel_len`]).
    pub fn channel_slice(&self, ch: usize, range: std::ops::Range<usize>) -> Vec<f64> {
        let n = self.channel_len(ch);
        let (start, end) = (range.start.min(n), range.end.min(n));
        if start >= end {
            return Vec::new();
        }
        if let Some(d) = self.data.get(ch)
            && !d.is_empty()
        {
            d[start..end].to_vec()
        } else if let Some(store) = &self.store {
            store.channel_slice(ch, start..end).unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    /// Borrows channel `ch` zero-copy when in-memory, or reads from the attached store.
    pub fn channel_cow(&self, ch: usize) -> std::borrow::Cow<'_, [f64]> {
        if let Some(d) = self.data.get(ch)
            && !d.is_empty()
        {
            std::borrow::Cow::Borrowed(d)
        } else if let Some(store) = &self.store {
            if let Some(sl) = store.channel_as_slice(ch) {
                std::borrow::Cow::Borrowed(sl)
            } else if ch < store.channel_count() {
                std::borrow::Cow::Owned(store.channel_slice(ch, 0..store.time_len()).unwrap_or_default())
            } else {
                std::borrow::Cow::Borrowed(&[])
            }
        } else {
            std::borrow::Cow::Borrowed(&[])
        }
    }

    /// Returns channel `ch` value at sample `idx` (single-element slice on disk-backed stores).
    pub fn channel_at(&self, ch: usize, idx: usize) -> Option<f64> {
        if let Some(d) = self.data.get(ch)
            && !d.is_empty()
        {
            d.get(idx).copied()
        } else if let Some(store) = &self.store {
            (ch < store.channel_count() && idx < store.time_len())
                .then(|| store.channel_slice(ch, idx..idx + 1).ok().and_then(|v| v.first().copied()))
                .flatten()
        } else {
            None
        }
    }

    /// Returns per-channel summary stats in O(1) when tracked by `ResultStore::stats()`.
    pub fn channel_summary(&self, ch: usize) -> Option<ChannelSummary> {
        if let Some(d) = self.data.get(ch)
            && !d.is_empty()
        {
            let mut cs = ChannelSummary::default();
            for &v in d {
                cs.push(v);
            }
            return Some(cs);
        }
        if let Some(store) = &self.store {
            let st = store.stats();
            if let Some(cs) = st.channel_stats.get(ch)
                && cs.finite_count > 0
            {
                return Some(cs.clone());
            }
            if ch < store.channel_count() && store.time_len() > 0 {
                let mut cs = ChannelSummary::default();
                for v in store.channel_slice(ch, 0..store.time_len()).unwrap_or_default() {
                    cs.push(v);
                }
                return Some(cs);
            }
        }
        None
    }

    /// Fetches 3D snapshot `idx` zero-copy from RAM or via LRU-cached `Arc<Snapshot>` from disk.
    pub fn frame_at(&self, idx: usize) -> Option<FrameRef<'_>> {
        if !self.frames.is_empty() {
            self.frames.get(idx).map(FrameRef::Borrowed)
        } else if let Some(store) = &self.store {
            store.frame(idx).ok().map(FrameRef::Shared)
        } else {
            None
        }
    }

    /// Returns timestamps for all 3D snapshots without decoding full frames on disk-backed stores.
    pub fn frame_times(&self) -> Vec<f64> {
        if !self.frames.is_empty() {
            self.frames.iter().map(|f| f.t).collect()
        } else if let Some(store) = &self.store {
            store.frame_times().unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    /// Returns `true` if any recorded frame contains contact vectors (O(1) on disk-backed stores).
    pub fn has_contacts(&self) -> bool {
        if !self.frames.is_empty() {
            self.frames.iter().any(|f| !f.contacts.is_empty())
        } else if let Some(store) = &self.store {
            store.stats().has_contacts
        } else {
            false
        }
    }

    /// Returns `true` if deformable terrain tiles are recorded (O(1) on disk-backed stores).
    pub fn has_soil(&self) -> bool {
        if !self.frames.is_empty() {
            self.frames.first().is_some_and(|f| f.soil.iter().any(|t| !t.is_empty()))
        } else if let Some(store) = &self.store {
            store.stats().has_soil
        } else {
            false
        }
    }

    /// Reconstructs deformable terrain tiles at frame `idx` (keyframe-accelerated when disk-backed).
    pub fn soil_at(&self, idx: usize) -> Vec<Vec<TerrainTile>> {
        if !self.frames.is_empty() {
            crate::result::soil_at(&self.frames, idx)
        } else if let Some(store) = &self.store {
            store.soil_at(idx).unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    /// Reconstructs deformable terrain at `idx` using `acc` (keyed by [`StoreKey`]) when in-memory,
    /// or HDF5 periodic keyframes when disk-backed.
    pub fn soil_at_accum(&self, acc: &mut SoilAccum, idx: usize) -> Vec<Vec<TerrainTile>> {
        if !self.frames.is_empty() {
            let k = self.store_key();
            acc.at_keyed(k.store_id(), k.generation(), &self.frames, idx)
        } else if let Some(store) = &self.store {
            store.soil_at(idx).unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    /// Spills in-memory `time`, `data`, and `frames` to a temporary chunked HDF5 [`FileBackedStore`]
    /// when the estimated footprint exceeds [`effective_spill_threshold_bytes`] (enabled by default
    /// at `min(2 GiB, max(512 MiB, 25% of free RAM))`, overridable or disabled via `OMP_RESULT_SPILL_MB`).
    pub fn maybe_spill_from_env(&mut self) -> Result<bool, String> {
        if self.store.is_some() {
            return Ok(false);
        }
        let Some(threshold) = effective_spill_threshold_bytes() else {
            return Ok(false);
        };
        let mut approx = (self.time.len() * std::mem::size_of::<f64>()) as u64;
        for ch in &self.data {
            approx = approx.saturating_add((ch.len() * std::mem::size_of::<f64>()) as u64);
        }
        for snap in &self.frames {
            approx = approx.saturating_add(StoreStats::approx_snapshot_bytes(snap));
        }
        for ff in &self.flow_frames {
            approx = approx.saturating_add(approx_flow_frame_bytes(ff));
        }
        if approx <= threshold {
            return Ok(false);
        }
        let mem = InMemoryStore::from_parts(
            std::mem::take(&mut self.time),
            std::mem::take(&mut self.data),
            std::mem::take(&mut self.frames),
        );
        let disk = mem.spill_to_temp()?;
        self.attach_store(Arc::new(disk));
        Ok(true)
    }
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn make_rich_snapshot(fi: usize) -> Snapshot {
        let s = fi as f32 * 0.25;
        let soil = if fi == 0 {
            vec![vec![
                TerrainTile { i: 0, j: 0, h: Arc::new(vec![1.0, 2.0, 3.0, 4.0]) },
                TerrainTile { i: 1, j: 0, h: Arc::new(vec![5.0, 6.0, 7.0, 8.0]) },
            ]]
        } else if fi % 5 == 0 {
            vec![vec![TerrainTile { i: (fi % 2) as i32, j: 0, h: Arc::new(vec![s, s + 1.0, s + 2.0, s + 3.0]) }]]
        } else {
            vec![]
        };

        Snapshot {
            t: fi as f64 * 0.01,
            bodies: vec![[fi as f64, 0.5, -1.0, 1.0, 0.0, 0.0, 0.0]],
            nodes: vec![[0.0, 0.0, s], [1.0, s, 0.0], [0.0, 1.0, -s]],
            mp: vec![vec![[0.0, 0.0, 0.0, 300.0 + s], [1.0, 0.0, 0.0, 310.0 + s]]],
            field: vec![s, -s, 2.0 * s],
            stress: vec![vec![1.0e6 * (1.0 + s), 2.5e6 * (1.0 + s)]],
            arrows: vec![[1.0, 2.0, 3.0, 0.1, 0.2, s]],
            contacts: if fi % 3 == 0 { vec![[0.1, 0.2, 0.3, 10.0, 20.0, 30.0 + s]] } else { vec![] },
            particles: vec![vec![[s, 0.0, 1.0], [0.0, s, 2.0]]],
            soil,
            efield: vec![vec![100.0 + s]],
            plastic: vec![vec![0.001 * s]],
            scalars: vec![fi as f64 * 1.5, if fi == 2 { f64::NAN } else { -0.25 }],
        }
    }

    fn assert_snapshots_bit_equal(a: &Snapshot, b: &Snapshot) {
        assert_eq!(a.t.to_bits(), b.t.to_bits());
        assert_eq!(a.bodies.len(), b.bodies.len());
        for (x, y) in a.bodies.iter().zip(&b.bodies) {
            for k in 0..7 {
                assert_eq!(x[k].to_bits(), y[k].to_bits());
            }
        }
        assert_eq!(a.nodes, b.nodes);
        assert_eq!(a.mp, b.mp);
        assert_eq!(a.field, b.field);
        assert_eq!(a.stress, b.stress);
        assert_eq!(a.arrows, b.arrows);
        assert_eq!(a.contacts, b.contacts);
        assert_eq!(a.particles, b.particles);
        assert_eq!(a.soil.len(), b.soil.len());
        for (ta, tb) in a.soil.iter().zip(&b.soil) {
            assert_eq!(ta.len(), tb.len());
            for (u, v) in ta.iter().zip(tb) {
                assert_eq!((u.i, u.j, u.h.as_ref()), (v.i, v.j, v.h.as_ref()));
            }
        }
        assert_eq!(a.efield, b.efield);
        assert_eq!(a.plastic, b.plastic);
        assert_eq!(a.scalars.len(), b.scalars.len());
        for (x, y) in a.scalars.iter().zip(&b.scalars) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn store_key_uniqueness_and_generation_monotonicity() {
        let mut seen = HashSet::new();
        let handles: Vec<_> =
            (0..4).map(|_| std::thread::spawn(|| (0..256).map(|_| StoreKey::fresh()).collect::<Vec<_>>())).collect();
        for h in handles {
            for key in h.join().unwrap() {
                assert!(key.store_id() > 0);
                assert_eq!(key.generation(), 0);
                assert!(seen.insert(key.store_id()), "duplicate StoreKey id {}", key.store_id());
            }
        }
        let k0 = StoreKey::fresh();
        let k1 = k0.next_generation();
        let k2 = k1.next_generation();
        assert_eq!(k0.store_id(), k1.store_id());
        assert_eq!(k1.generation(), 1);
        assert_eq!(k2.generation(), 2);
        assert_ne!(k0, k1);
        assert_ne!(k1, k2);
    }

    #[test]
    fn in_memory_store_zero_copy_stats_and_soil() {
        let mut store = InMemoryStore::new(2);
        let k0 = store.key();
        store.push_sample(0.0, &[1.0, f64::NAN]);
        store.push_sample(0.5, &[3.0, -2.0]);
        store.push_sample(1.0, &[5.0, 4.0]);
        assert!(store.key().generation() > k0.generation());
        assert_eq!(store.key().store_id(), k0.store_id());

        let frames: Vec<Snapshot> = (0..12).map(make_rich_snapshot).collect();
        for f in &frames {
            store.push_frame(f.clone());
        }
        store.push_domain_frame("cfd", 0, vec![10, 20, 30, 40]);

        // Zero-copy slice fast paths work on InMemoryStore.
        assert_eq!(store.time_as_slice(), Some(&[0.0, 0.5, 1.0][..]));
        assert_eq!(store.channel_as_slice(0), Some(&[1.0, 3.0, 5.0][..]));
        assert_eq!(store.time_slice(1..3).unwrap(), vec![0.5, 1.0]);
        assert_eq!(store.channel_slice(1, 1..3).unwrap(), vec![-2.0, 4.0]);
        assert!(!store.is_file_backed());
        assert_eq!(store.domain_frame_len("cfd", 0), 1);
        assert_eq!(&*store.domain_frame_bytes("cfd", 0, 0).unwrap(), &[10, 20, 30, 40]);

        let st = store.stats();
        assert_eq!(st.n_samples, 3);
        assert_eq!(st.n_channels, 2);
        assert_eq!(st.n_frames, 12);
        assert_eq!(st.t_min, 0.0);
        assert_eq!(st.t_max, 1.0);
        assert!(st.estimated_ram_bytes > 0);
        assert_eq!(st.spilled_disk_bytes, 0);
        assert_eq!(st.channel_stats[0].min, 1.0);
        assert_eq!(st.channel_stats[0].max, 5.0);
        assert_eq!(st.channel_stats[0].mean(), Some(3.0));
        assert_eq!(st.channel_stats[1].finite_count, 2);
        assert!(st.has_stress && st.has_contacts && st.has_soil);

        let expected_soil = replay_soil_from_slice(&frames, 10);
        let got_soil = store.soil_at(10).unwrap();
        assert_eq!(got_soil.len(), expected_soil.len());
        for (a, b) in got_soil[0].iter().zip(&expected_soil[0]) {
            assert_eq!((a.i, a.j, a.h.as_ref()), (b.i, b.j, b.h.as_ref()));
        }
    }

    #[test]
    fn file_backed_store_spill_reload_bit_exact_and_soil_keyframes() {
        let mut mem = InMemoryStore::new(3);
        for i in 0..250 {
            let t = i as f64 * 0.002;
            mem.push_sample(t, &[(t * 10.0).sin(), if i == 77 { f64::NAN } else { (t * 5.0).cos() }, i as f64 * -0.5]);
        }
        // 135 frames spans > 2 soil keyframe intervals (64, 128).
        let frames: Vec<Snapshot> = (0..135).map(make_rich_snapshot).collect();
        for f in &frames {
            mem.push_frame(f.clone());
        }
        for i in 0..5u8 {
            mem.push_domain_frame("mag_3d", 0, vec![i, i.wrapping_add(1), i.wrapping_add(2), 0xAA]);
        }

        let spill_path = next_temp_spill_path(None);
        let disk = mem.spill_to_hdf5_with_options(&spill_path, 4 * 1024 * 1024, false).unwrap();
        assert!(disk.is_file_backed());
        assert_eq!(disk.backing_path(), Some(spill_path.as_path()));
        assert!(disk.time_as_slice().is_none());
        assert!(disk.channel_as_slice(0).is_none());
        assert!(disk.stats().spilled_disk_bytes > 0);
        assert_eq!(disk.time_len(), 250);
        assert_eq!(disk.channel_count(), 3);
        assert_eq!(disk.frame_len(), 135);

        // Reopen independently from disk to verify persistence without in-memory state.
        drop(disk);
        let reopened = FileBackedStore::open_with_options(&spill_path, 4 * 1024 * 1024, true).unwrap();
        assert_eq!(reopened.time_slice(0..250).unwrap(), mem.time_slice(0..250).unwrap());
        assert_eq!(reopened.channel_slice(0, 50..120).unwrap(), mem.channel_slice(0, 50..120).unwrap());
        let ch1 = reopened.channel_slice(1, 75..80).unwrap();
        assert!(ch1[2].is_nan());
        assert_eq!(ch1[0], mem.channel_slice(1, 75..76).unwrap()[0]);

        // Bit-exact snapshot reload across multiple positions (including NaN scalar at frame 2).
        for idx in [0, 2, 31, 64, 99, 134] {
            let loaded = reopened.frame(idx).unwrap();
            assert_snapshots_bit_equal(&loaded, &frames[idx]);
        }

        // Verify keyframe-accelerated soil reconstruction matches full replay from frame 0.
        for idx in [0, 7, 63, 64, 65, 128, 134] {
            let expected = replay_soil_from_slice(&frames, idx);
            let got = reopened.soil_at(idx).unwrap();
            assert_eq!(got.len(), expected.len());
            assert_eq!(got[0].len(), expected[0].len());
            for (a, b) in got[0].iter().zip(&expected[0]) {
                assert_eq!((a.i, a.j, a.h.as_ref()), (b.i, b.j, b.h.as_ref()));
            }
        }

        // Verify domain temporal frames round-trip.
        assert_eq!(reopened.domain_frame_len("mag_3d", 0), 5);
        assert_eq!(&*reopened.domain_frame_bytes("mag_3d", 0, 3).unwrap(), &[3, 4, 5, 0xAA]);

        drop(reopened);
        assert!(!spill_path.exists(), "remove_on_drop should clean up spill file");
    }

    #[test]
    fn file_backed_store_lru_eviction_and_frame_zero_pinning() {
        let mut mem = InMemoryStore::new(1);
        for fi in 0..16 {
            let mut snap = make_rich_snapshot(fi);
            // Make each frame ~2.5 KB so a 7 KB budget holds at most 2-3 frames.
            snap.field = vec![fi as f32; 512];
            mem.push_frame(snap);
        }

        let spill_path = next_temp_spill_path(None);
        let one_frame_bytes = StoreStats::approx_snapshot_bytes(&mem.frame(0).unwrap()) as usize;
        let budget = one_frame_bytes * 3 + one_frame_bytes / 2;
        let disk = mem.spill_to_hdf5_with_options(&spill_path, budget, true).unwrap();

        // Load frame 0 (pinned), then frames 1..10 -> must trigger LRU evictions while keeping frame 0 hot.
        let _ = disk.frame(0).unwrap();
        for fi in 1..10 {
            let _ = disk.frame(fi).unwrap();
        }
        let st1 = disk.cache_stats();
        assert!(st1.evictions >= 5, "expected LRU evictions, got {st1:?}");
        assert!(st1.bytes_used <= budget, "cache bytes {} exceeded budget {budget}", st1.bytes_used);

        // Frame 0 must still be a cache hit because it is pinned.
        let hits_before = st1.hits;
        let _ = disk.frame(0).unwrap();
        assert_eq!(disk.cache_stats().hits, hits_before + 1, "frame 0 should stay pinned in cache");

        // Disable frame-0 pinning and scrub through remaining frames -> frame 0 is eventually evicted.
        disk.set_pin_frame_zero(false);
        for fi in 10..16 {
            let _ = disk.frame(fi).unwrap();
        }
        let misses_before = disk.cache_stats().misses;
        let _ = disk.frame(0).unwrap();
        assert_eq!(disk.cache_stats().misses, misses_before + 1, "unpinned frame 0 should have been evicted");
    }

    #[test]
    fn spilling_result_sink_auto_spill_mid_stream_and_below_threshold_stays_in_memory() {
        // 1. Below threshold -> stays zero-copy InMemoryStore.
        let mut small_sink = SpillingResultSink::with_config(2, 10 * 1024 * 1024, 1024 * 1024, None);
        small_sink.push_sample(0.0, &[1.0, 2.0]).unwrap();
        small_sink.push_frame(make_rich_snapshot(0)).unwrap();
        assert!(!small_sink.is_spilled());
        let small_store = small_sink.finalize_store().unwrap();
        assert!(small_store.as_in_memory().is_some());
        assert_eq!(small_store.time_as_slice(), Some(&[0.0][..]));

        // 2. Tight threshold (1 KiB) -> transitions mid-stream to HDF5 on disk!
        let mut big_sink = SpillingResultSink::with_config(2, 1024, 256 * 1024, None);
        for i in 0..30 {
            big_sink.push_sample(i as f64 * 0.1, &[i as f64, -(i as f64)]).unwrap();
            big_sink.push_frame(make_rich_snapshot(i)).unwrap();
        }
        assert!(big_sink.is_spilled(), "sink should have spilled mid-stream");
        let store = big_sink.finalize_store().unwrap();
        assert!(store.as_file_backed().is_some());
        assert_eq!(store.time_len(), 30);
        assert_eq!(store.frame_len(), 30);
        assert_snapshots_bit_equal(&store.frame(29).unwrap(), &make_rich_snapshot(29));
        assert_eq!(store.channel_slice(1, 25..30).unwrap(), vec![-25.0, -26.0, -27.0, -28.0, -29.0]);
    }

    #[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct DummyAeroSection {
        mach: f64,
        cl_history: Vec<f64>,
    }

    impl DomainResult for DummyAeroSection {
        const SECTION_KEY: &'static str = "aero_dummy";
    }

    #[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    struct DummyBinarySection {
        label: String,
        samples: Vec<f32>,
    }

    impl DomainResult for DummyBinarySection {
        const SECTION_KEY: &'static str = "bin_dummy";

        fn write_hdf5<W: Write + Seek>(&self, w: &mut Hdf5Writer<W>, base: &str) -> Result<(), String> {
            let meta = serde_json::to_vec(&self.label).map_err(|e| e.to_string())?;
            w.write_dataset_auto(&format!("{base}/label"), DType::U8, &[meta.len() as u64], &meta, &[])?;
            let raw: Vec<u8> = self.samples.iter().flat_map(|v| v.to_le_bytes()).collect();
            w.write_dataset_auto(&format!("{base}/samples"), DType::F32, &[self.samples.len() as u64], &raw, &[])
        }

        fn read_hdf5<S: Hdf5Source>(r: &Hdf5RandomAccessReader<S>, base: &str) -> Result<Self, String> {
            let meta = r.read_u8_vec(&format!("{base}/label"))?;
            let label: String = serde_json::from_slice(&meta).map_err(|e| e.to_string())?;
            let samples = r.read_f32_vec(&format!("{base}/samples"))?;
            Ok(Self { label, samples })
        }
    }

    #[test]
    fn domain_sections_typed_insert_get_mut_clone_and_json_roundtrip() {
        let mut secs = DomainSections::new();
        secs.insert(DummyAeroSection { mach: 0.82, cl_history: vec![0.4, 0.45, 0.5] });
        secs.insert_json("future_domain_v9", serde_json::json!({"version": 9, "ok": true}));

        assert_eq!(secs.len(), 2);
        assert!(secs.contains::<DummyAeroSection>());
        assert!(secs.is_loaded(DummyAeroSection::SECTION_KEY));
        assert!(!secs.is_loaded("future_domain_v9"));

        // Clone shares Arc initially; mutating clone via get_mut must copy-on-write isolate!
        let mut cloned = secs.clone();
        cloned.get_mut::<DummyAeroSection>().unwrap().unwrap().mach = 1.25;
        assert_eq!(secs.get::<DummyAeroSection>().unwrap().unwrap().mach, 0.82);
        assert_eq!(cloned.get::<DummyAeroSection>().unwrap().unwrap().mach, 1.25);

        // JSON serialize -> deserialize preserves typed and unknown sections lazily.
        let json = serde_json::to_string(&secs).unwrap();
        let parsed: DomainSections = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.len(), 2);
        assert!(!parsed.is_loaded(DummyAeroSection::SECTION_KEY));
        assert!(parsed.contains_key("future_domain_v9"));

        // First typed get lazily materializes and caches the section.
        let aero = parsed.get::<DummyAeroSection>().unwrap().unwrap();
        assert_eq!(aero.mach, 0.82);
        assert_eq!(aero.cl_history, vec![0.4, 0.45, 0.5]);
        assert!(parsed.is_loaded(DummyAeroSection::SECTION_KEY));

        // Unknown section still round-trips losslessly on re-serialization.
        let re_json = serde_json::to_string(&parsed).unwrap();
        let re_val: serde_json::Value = serde_json::from_str(&re_json).unwrap();
        assert_eq!(re_val["future_domain_v9"]["version"], 9);
    }

    #[test]
    fn domain_sections_lazy_hdf5_loading_and_custom_binary_codec() {
        let mut secs = DomainSections::new();
        let expected_bin =
            DummyBinarySection { label: "probe-A".into(), samples: (0..256).map(|i| i as f32 * 0.5 - 10.0).collect() };
        let expected_aero = DummyAeroSection { mach: 0.75, cl_history: vec![0.1, 0.2] };
        secs.insert(expected_bin.clone());
        secs.insert(expected_aero.clone());

        let mut w = Hdf5Writer::new_in_memory().unwrap();
        assert!(secs.write_section_hdf5::<DummyBinarySection, _>(&mut w, "/sections").unwrap());
        assert!(secs.write_section_hdf5::<DummyAeroSection, _>(&mut w, "/sections").unwrap());
        let h5_bytes = w.finish_bytes().unwrap();

        let src: Arc<dyn Hdf5Source> = Arc::new(h5_bytes);
        let reader: SharedHdf5Reader = Arc::new(Hdf5RandomAccessReader::open(src).unwrap());

        let mut lazy_secs = DomainSections::new();
        lazy_secs.register_lazy_hdf5(DummyBinarySection::SECTION_KEY, Arc::clone(&reader), "/sections/bin_dummy");
        lazy_secs.register_lazy_hdf5(DummyAeroSection::SECTION_KEY, Arc::clone(&reader), "/sections/aero_dummy");

        assert!(!lazy_secs.is_loaded(DummyBinarySection::SECTION_KEY));
        assert!(!lazy_secs.is_loaded(DummyAeroSection::SECTION_KEY));

        // Accessing only the binary section leaves aero unopened.
        let got_bin = lazy_secs.get::<DummyBinarySection>().unwrap().unwrap();
        assert_eq!(*got_bin, expected_bin);
        assert!(lazy_secs.is_loaded(DummyBinarySection::SECTION_KEY));
        assert!(!lazy_secs.is_loaded(DummyAeroSection::SECTION_KEY));

        // Accessing aero decodes it via the default JSON HDF5 codec.
        let got_aero = lazy_secs.get::<DummyAeroSection>().unwrap().unwrap();
        assert_eq!(*got_aero, expected_aero);
        assert!(lazy_secs.is_loaded(DummyAeroSection::SECTION_KEY));
    }

    #[test]
    fn auto_spill_threshold_clamps_to_512m_to_2g_range() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        assert_eq!(auto_spill_threshold_bytes_for(512 * MIB), 512 * MIB);
        assert_eq!(auto_spill_threshold_bytes_for(2 * GIB), 512 * MIB);
        assert_eq!(auto_spill_threshold_bytes_for(4 * GIB), 1 * GIB);
        assert_eq!(auto_spill_threshold_bytes_for(6 * GIB), 1536 * MIB);
        assert_eq!(auto_spill_threshold_bytes_for(8 * GIB), 2 * GIB);
        assert_eq!(auto_spill_threshold_bytes_for(64 * GIB), 2 * GIB);
    }

    #[test]
    fn binary_domain_frame_codecs_roundtrip_bit_exact() {
        let ff = crate::gas::viz::FlowFrame {
            t: 0.125,
            pipes: vec![vec![1e5, 300.0, 12.5, 1.18, 347.0]],
            pipe_x: vec![vec![0.79, 0.21]],
            vols: vec![[1.2e5, 350.0, 1.2, 1.0, 500.0]],
            vol_x: vec![vec![0.75, 0.25]],
            flows: vec![[0.05, 0.8, 1.1]],
            cyls: vec![[1.0, 0.02, 0.008, 0.0, 0.5, 1e4, 180.0]],
            rotors: vec![[0.5; 10]],
            shafts: vec![3.14],
            mics: vec![-0.02],
            ecus: vec![vec![2500.0, f32::NAN, 14.7]],
            sparks: vec![[15.0, 2.0, 0.01, 1.0]],
        };
        let ff_dec = decode_flow_frame(&encode_flow_frame(&ff).unwrap()).unwrap();
        assert_eq!(ff_dec.t.to_bits(), ff.t.to_bits());
        assert_eq!(ff_dec.pipes, ff.pipes);
        assert_eq!(ff_dec.vols, ff.vols);
        assert_eq!(ff_dec.rotors, ff.rotors);
        assert!(ff_dec.ecus[0][1].is_nan());
        assert_eq!(ff_dec.ecus[0][0], 2500.0);
        assert_eq!(ff_dec.sparks, ff.sparks);

        let mf = crate::mag::viz::MagFrame {
            t: 0.02,
            freq: Some(50.0),
            potential: vec![0.1, -0.2],
            potential_im: vec![0.05, 0.01],
            bx: vec![1.2, 0.8],
            by: vec![-0.4, 0.3],
            bx_im: vec![0.01, 0.02],
            by_im: vec![-0.01, 0.03],
            b_mag: vec![1.26, 0.85],
            hx: vec![1000.0, 500.0],
            hy: vec![-200.0, 150.0],
            hx_im: vec![10.0, 5.0],
            hy_im: vec![-2.0, 1.0],
            j_mag: vec![1e6, 2e6],
            j_signed: vec![1e6, -2e6],
            j_signed_im: vec![0.1e6, -0.2e6],
            loss_density: vec![500.0, 800.0],
            energy_density: vec![600.0, 200.0],
            demag_margin_pct: vec![100.0, 42.5],
            rotor_angle: 0.785,
            translation: 0.005,
        };
        let mf_dec = decode_mag_frame(&encode_mag_frame(&mf).unwrap()).unwrap();
        assert_eq!(mf_dec.t.to_bits(), mf.t.to_bits());
        assert_eq!(mf_dec.freq, mf.freq);
        assert_eq!(mf_dec.bx, mf.bx);
        assert_eq!(mf_dec.j_signed, mf.j_signed);
        assert_eq!(mf_dec.j_signed_im, mf.j_signed_im);
        assert_eq!(mf_dec.energy_density, mf.energy_density);
        assert_eq!(mf_dec.demag_margin_pct, mf.demag_margin_pct);
        assert_eq!(mf_dec.rotor_angle.to_bits(), mf.rotor_angle.to_bits());
        assert_eq!(mf_dec.translation.to_bits(), mf.translation.to_bits());

        let m3 = crate::mag::viz::Mag3dFrame::from_slices(
            0.05,
            None,
            &[0.1, 0.2],
            &[0.5, 1.0],
            &[0.0, -0.5],
            &[0.2, 0.3],
            &[1e4, 2e4],
            &[10.0, 20.0],
        )
        .with_h_and_energy(&[400.0, 800.0], &[0.0, -400.0], &[160.0, 240.0], &[]);
        let m3_dec = decode_mag3d_frame(&encode_mag3d_frame(&m3).unwrap()).unwrap();
        assert_eq!(m3_dec.t.to_bits(), m3.t.to_bits());
        assert_eq!(m3_dec.bx.lo, m3.bx.lo);
        assert_eq!(m3_dec.bx.hi, m3.bx.hi);
        assert_eq!(m3_dec.bx.q, m3.bx.q);
        assert_eq!(m3_dec.energy_density.q, m3.energy_density.q);
    }
}
