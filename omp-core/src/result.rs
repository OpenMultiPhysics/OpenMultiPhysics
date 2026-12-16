//! Result metadata, curve, snapshot, modal, harmonic, and terrain-tile primitives.
//!
//! Pure `kernel` layer: zero dependencies on other `omp-core` modules.

use std::collections::HashMap;
use std::sync::Arc;

/// File format identifier for saved `.ompr` models with embedded results.
pub const RESULTS_FORMAT: &str = "omp-model-with-results-1";

/// State of all visual entities at one instant.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Snapshot {
    pub t: f64,
    /// pos + quat per body (body id order)
    pub bodies: Vec<[f64; 7]>,
    pub nodes: Vec<[f32; 3]>,
    /// per multiphysics part: x, y, z, T per node
    pub mp: Vec<Vec<[f32; 4]>>,
    /// scalar field per global node (Tetra 4_P parts; empty if none)
    pub field: Vec<f32>,
    /// von Mises stress per element, per stress part
    pub stress: Vec<Vec<f32>>,
    /// force (3) and moment (3) of each arrow of `CaseResult::arrows`, absolute frame
    #[serde(default)]
    pub arrows: Vec<[f32; 6]>,
    /// contact points: position (3) and force (3) on the second body of each pair, absolute frame
    /// (the strongest few per frame)
    #[serde(default)]
    pub contacts: Vec<[f32; 6]>,
    /// particle positions per particle cloud
    #[serde(default)]
    pub particles: Vec<Vec<[f32; 3]>>,
    /// deformable terrain, per terrain: the tiles sampled at this instant whose heights changed since
    /// they were last stored (every tile in reach of the vehicle in the first frame). The ground at
    /// frame k is the latest version of every tile over the frames 0..=k, see [`soil_at`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub soil: Vec<Vec<TerrainTile>>,
    /// |E| per element [V/m] of each electrostatics part (index into `Built::electro`)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub efield: Vec<Vec<f32>>,
    /// equivalent plastic strain per element of each stress part (same index as `stress`; empty for parts without J2 plasticity)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plastic: Vec<Vec<f32>>,
    /// per-frame values of visuals that are not made of Chrono bodies: the valvetrain visuals
    /// (`Visual::Valvetrain`) each read a slice of their own (cam angle [deg], cam lift [mm], valve lift [mm], lifts of
    /// the followers [mm], as the result channels of the same step); see `valvetrain::link::VtRt::viz_values`
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scalars: Vec<f64>,
}

/// Number of grid cells along a side of a deformable terrain tile.
pub const TERRAIN_TILE: usize = 32;

/// Maximum tile count for pre-populating and retaining an entire deformable terrain in memory.
/// Each tile is `(TERRAIN_TILE + 1)²` `f32` values (~4.3 KB); undisturbed tiles share one `Arc`,
/// and even if every single tile deforms, 2048 tiles stay under ~9 MB (covering e.g. 100 m × 40 m
/// at 0.05 m or 110 m × 110 m at 0.08 m). Larger patches stay sparse in memory while still
/// rendering their full extent seamlessly.
pub const MAX_FULL_TERRAIN_TILES: usize = 2048;

/// Heights of a deformable terrain tile: `(TERRAIN_TILE + 1)²` grid points (row-major, x fastest)
/// with the grid step of the terrain, starting at (i, j) · TERRAIN_TILE · step. Neighbouring tiles
/// share their edge points; tiles unchanged between frames share their heights.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TerrainTile {
    pub i: i32,
    pub j: i32,
    pub h: Arc<Vec<f32>>,
}

/// [`soil_at`] for a playing animation: the tiles accumulated up to the frame asked last are kept,
/// so stepping forward applies only the frames in between (stepping back starts over).
#[derive(Default)]
pub struct SoilAccum {
    /// `(store_id, generation, frame_count)` the accumulated state belongs to
    key: (u64, u64, usize),
    /// frames applied: 0..next
    next: usize,
    maps: Vec<HashMap<(i32, i32), Arc<Vec<f32>>>>,
}

impl SoilAccum {
    /// Clears all accumulated tiles (used when resetting or starting a new live session).
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Applies one incremental `Snapshot::soil` delta in place. Returns `true` if any tile was
    /// added or updated.
    pub fn apply(&mut self, delta: &[Vec<TerrainTile>]) -> bool {
        if self.maps.len() < delta.len() {
            self.maps.resize_with(delta.len(), HashMap::new);
        }
        let mut changed = false;
        for (m, tiles) in self.maps.iter_mut().zip(delta) {
            for t in tiles {
                m.insert((t.i, t.j), t.h.clone());
                changed = true;
            }
        }
        changed
    }

    /// Returns the full set of currently accumulated tiles per terrain (sorted by row, then column).
    pub fn snapshot_tiles(&self) -> Vec<Vec<TerrainTile>> {
        self.maps
            .iter()
            .map(|m| {
                let mut v: Vec<TerrainTile> = m.iter().map(|(&(i, j), h)| TerrainTile { i, j, h: h.clone() }).collect();
                v.sort_by_key(|t| (t.j, t.i));
                v
            })
            .collect()
    }

    /// Deformable terrain at frame `k` keyed by monotonic `(store_id, generation)` instead of raw pointer address.
    pub fn at_keyed(&mut self, store_id: u64, generation: u64, frames: &[Snapshot], k: usize) -> Vec<Vec<TerrainTile>> {
        let key = (store_id, generation, frames.len());
        if key != self.key || k + 1 < self.next {
            *self = SoilAccum { key, ..Default::default() };
        }
        for f in frames.iter().take(k + 1).skip(self.next) {
            self.apply(&f.soil);
        }
        self.next = self.next.max((k + 1).min(frames.len()));
        self.snapshot_tiles()
    }

    /// Backward-compatible wrapper when no `StoreKey` is available (keys on frame count and first/last timestamps).
    pub fn at(&mut self, frames: &[Snapshot], k: usize) -> Vec<Vec<TerrainTile>> {
        let t0 = frames.first().map_or(0, |f| f.t.to_bits());
        let t1 = frames.last().map_or(0, |f| f.t.to_bits());
        self.at_keyed(t0, t1, frames, k)
    }
}

/// Deformable terrain at frame `k`: per terrain, the latest version of every tile stored in the
/// frames 0..=k (sorted by row, then column).
pub fn soil_at(frames: &[Snapshot], k: usize) -> Vec<Vec<TerrainTile>> {
    let mut maps: Vec<HashMap<(i32, i32), Arc<Vec<f32>>>> = vec![];
    for f in frames.iter().take(k + 1) {
        if maps.len() < f.soil.len() {
            maps.resize_with(f.soil.len(), HashMap::new);
        }
        for (m, tiles) in maps.iter_mut().zip(&f.soil) {
            for t in tiles {
                m.insert((t.i, t.j), t.h.clone());
            }
        }
    }
    maps.into_iter()
        .map(|m| {
            let mut v: Vec<TerrainTile> = m.into_iter().map(|((i, j), h)| TerrainTile { i, j, h }).collect();
            v.sort_by_key(|t| (t.j, t.i));
            v
        })
        .collect()
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Mode {
    /// natural frequency [Hz]; the load factor for a buckling study
    pub freq: f64,
    pub damping: f64,
    /// effective modal mass along x, y, z [kg] (zeros when not computed: frequency studies, modal-reduced parts)
    #[serde(default)]
    pub eff_mass: [f64; 3],
    /// one cycle of the mode shape
    pub frames: Vec<Snapshot>,
}

/// Complex amplitudes (Re, Im) of the visual state at one frequency of a frequency-response
/// study, in physical units: the state at phase ωt is x0 + Re(X e^{jωt}) with x0 the first
/// frame of the result. Entries follow the layout of [`Snapshot`].
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Harmonic {
    pub freq: f64,
    /// per body: translation (3) [m] and small rotation vector (3, absolute frame) [rad]
    pub bodies: Vec<[[f32; 2]; 6]>,
    /// global FE node displacements [m]
    pub nodes: Vec<[[f32; 2]; 3]>,
    /// per multiphysics part and node: displacement (3) [m] and temperature [K]
    pub mp: Vec<Vec<[[f32; 2]; 4]>>,
    /// scalar node field
    pub field: Vec<[f32; 2]>,
    /// von Mises stress per element per stress part (linearized about x0) [Pa]
    pub stress: Vec<Vec<[f32; 2]>>,
    /// force (3) and moment (3) of each arrow of `CaseResult::arrows`
    pub arrows: Vec<[[f32; 2]; 6]>,
}

/// Metadata identifying a scalar time-history output channel.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ChannelMeta {
    pub comp: String,
    pub name: String,
    pub unit: String,
}

/// Physics / solver domain that produced a [`Curve`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CurveDomain {
    #[default]
    Other,
    Chemistry,
    Circuit,
    Refrig,
    Nozzle,
    Valvetrain,
}

/// An x–y result curve over an arbitrary axis (chemistry sweeps, circuit DC sweeps, refrigerant
/// thermodynamic cycles, nozzle axial profiles, valvetrain cam/valve kinematics, ...). Time
/// histories are channels, frequency curves spectra.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Curve {
    /// component that produced it
    pub comp: String,
    pub name: String,
    pub x_name: String,
    pub x_unit: String,
    pub unit: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// view hints: logarithmic axes by default
    #[serde(default)]
    pub log_x: bool,
    #[serde(default)]
    pub log_y: bool,
    /// physics / solver domain that produced this curve
    #[serde(default)]
    pub domain: CurveDomain,
}
