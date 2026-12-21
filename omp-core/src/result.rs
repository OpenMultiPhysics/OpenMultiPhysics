//! Result metadata, curve, snapshot, modal, harmonic, stress-tensor, volume-mesh, fatigue-map,
//! and terrain-tile primitives.
//!
//! Pure `kernel` layer: depends only on `crate::scene::NodeSrc` (also `kernel`).

use crate::scene::NodeSrc;
use std::collections::HashMap;
use std::f64::consts::PI;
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

/// Standard VTK cell type ID for a 4-node linear tetrahedron (`VTK_TETRA`).
pub const VTK_TETRA: u8 = 10;
/// Standard VTK cell type ID for an 8-node linear hexahedron (`VTK_HEXAHEDRON`).
pub const VTK_HEXAHEDRON: u8 = 12;
/// Standard VTK cell type ID for a 6-node linear triangular prism / wedge (`VTK_WEDGE`).
pub const VTK_WEDGE: u8 = 13;
/// Standard VTK cell type ID for a 5-node linear pyramid (`VTK_PYRAMID`).
pub const VTK_PYRAMID: u8 = 14;
/// Standard VTK cell type ID for a 10-node quadratic tetrahedron (`VTK_QUADRATIC_TETRA`).
pub const VTK_QUADRATIC_TETRA: u8 = 24;
/// Standard VTK cell type ID for a 20-node quadratic hexahedron (`VTK_QUADRATIC_HEXAHEDRON`).
pub const VTK_QUADRATIC_HEXAHEDRON: u8 = 25;

/// Full 3D elemental stress tensor and optional shell section resultants for one FE part at one instant.
///
/// # Governing equations and sign conventions (SI units)
/// * **Voigt stress ordering**:
///   `[sxx, syy, szz, sxy, syz, sxz]` in [Pa] (tension positive).
/// * **Shell section resultants**:
///   `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]` with membrane forces and transverse shears in [N/m]
///   and bending/twisting moments in [N·m/m].
/// * **von Mises equivalent stress** [Pa]:
///   $$\sigma_{\text{vM}} = \sqrt{\tfrac12\big[(\sigma_{xx}-\sigma_{yy})^2 + (\sigma_{yy}-\sigma_{zz})^2 + (\sigma_{zz}-\sigma_{xx})^2 + 6(\tau_{xy}^2 + \tau_{yz}^2 + \tau_{xz}^2)\big]}$$
/// * **Principal stresses** $\sigma_1 \ge \sigma_2 \ge \sigma_3$ [Pa]:
///   analytic Cardano / Smith (1961) trigonometric eigensolver for the symmetric 3×3 Cauchy tensor.
/// * **Tresca stress intensity** [Pa]: $S_{\text{int}} = \sigma_1 - \sigma_3$.
/// * **Hydrostatic (mean normal) stress** [Pa]: $\sigma_h = (\sigma_{xx} + \sigma_{yy} + \sigma_{zz}) / 3$.
/// * **Signed von Mises stress** [Pa] (uniaxial-equivalent fatigue scalarization):
///   $\sigma_{\text{vM,s}} = \operatorname{sign}(\sigma_1 + \sigma_2 + \sigma_3)\,\sigma_{\text{vM}}$
///   (where $\sigma_1 + \sigma_2 + \sigma_3 = \sigma_{xx} + \sigma_{yy} + \sigma_{zz}$; negative trace
///   takes $-1$, non-negative trace takes $+1$, and $\sigma_{\text{vM}} = 0$ gives `0.0`).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct StressTensorFrame {
    pub part: String,
    pub t: f64,
    /// Per-element Voigt stress tensors `[sxx, syy, szz, sxy, syz, sxz]` [Pa].
    pub tensors: Vec<[f32; 6]>,
    /// Optional per-element shell section resultants `[Nxx, Nyy, Nxy, Mxx, Myy, Mxy, Qx, Qy]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shell_resultants: Vec<[f32; 8]>,
    /// Optional Zienkiewicz-Zhu (1992) SPR-recovered nodal Voigt Cauchy stress tensors
    /// `[sxx, syy, szz, sxy, syz, sxz]` [Pa] in global coordinates.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodal_tensors: Vec<[f32; 6]>,
    /// Optional world coordinates `[x, y, z]` [m] aligned 1-to-1 with `nodal_tensors`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodal_coords: Vec<[f32; 3]>,
    pub max_vm: f64,
    pub max_elem: u32,
    pub max_pos: [f64; 3],
}

#[inline]
fn sort_desc3(v: &mut [f64; 3]) {
    if v[0] < v[1] {
        v.swap(0, 1);
    }
    if v[1] < v[2] {
        v.swap(1, 2);
    }
    if v[0] < v[1] {
        v.swap(0, 1);
    }
}

impl StressTensorFrame {
    /// Converts element `elem`'s stored Voigt tensor to `f64` `[sxx, syy, szz, sxy, syz, sxz]` [Pa].
    #[inline]
    pub fn tensor_f64(&self, elem: usize) -> Option<[f64; 6]> {
        self.tensors.get(elem).map(|t| [t[0] as f64, t[1] as f64, t[2] as f64, t[3] as f64, t[4] as f64, t[5] as f64])
    }

    /// von Mises equivalent stress [Pa] of a Voigt tensor `[sxx, syy, szz, sxy, syz, sxz]`.
    #[inline]
    pub fn tensor_von_mises(s: [f64; 6]) -> f64 {
        let [sxx, syy, szz, sxy, syz, sxz] = s;
        let d1 = sxx - syy;
        let d2 = syy - szz;
        let d3 = szz - sxx;
        (0.5 * (d1 * d1 + d2 * d2 + d3 * d3 + 6.0 * (sxy * sxy + syz * syz + sxz * sxz))).max(0.0).sqrt()
    }

    /// Exact sorted principal stresses `[s1, s2, s3]` ($\sigma_1 \ge \sigma_2 \ge \sigma_3$) [Pa]
    /// of a symmetric 3×3 Voigt stress tensor `[sxx, syy, szz, sxy, syz, sxz]` via the analytic
    /// Cardano / Smith (1961) trigonometric eigensolver.
    pub fn tensor_principals(s: [f64; 6]) -> [f64; 3] {
        let [sxx, syy, szz, sxy, syz, sxz] = s;
        let p1 = sxy * sxy + sxz * sxz + syz * syz;
        if p1 <= 1e-30 * (sxx * sxx + syy * syy + szz * szz + 1.0) {
            let mut e = [sxx, syy, szz];
            sort_desc3(&mut e);
            return e;
        }
        let q = (sxx + syy + szz) / 3.0;
        let dxx = sxx - q;
        let dyy = syy - q;
        let dzz = szz - q;
        let p2 = dxx * dxx + dyy * dyy + dzz * dzz + 2.0 * p1;
        let p = (p2 / 6.0).sqrt();
        if p == 0.0 || !p.is_finite() {
            return [q, q, q];
        }
        let inv_p = 1.0 / p;
        let b00 = dxx * inv_p;
        let b11 = dyy * inv_p;
        let b22 = dzz * inv_p;
        let b01 = sxy * inv_p;
        let b02 = sxz * inv_p;
        let b12 = syz * inv_p;
        let det_b =
            b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
        let r = (0.5 * det_b).clamp(-1.0, 1.0);
        let phi = r.acos() / 3.0;
        let eig1 = q + 2.0 * p * phi.cos();
        let eig3 = q + 2.0 * p * (phi + 2.0 * PI / 3.0).cos();
        let eig2 = 3.0 * q - eig1 - eig3;
        let mut e = [eig1, eig2, eig3];
        sort_desc3(&mut e);
        e
    }

    /// Tresca stress intensity `s1 - s3` [Pa] of a Voigt tensor `[sxx, syy, szz, sxy, syz, sxz]`.
    #[inline]
    pub fn tensor_tresca(s: [f64; 6]) -> f64 {
        let p = Self::tensor_principals(s);
        p[0] - p[2]
    }

    /// Hydrostatic (mean normal) stress `(sxx + syy + szz) / 3` [Pa] of a Voigt tensor.
    #[inline]
    pub fn tensor_hydrostatic(s: [f64; 6]) -> f64 {
        (s[0] + s[1] + s[2]) / 3.0
    }

    /// Signed von Mises stress `sign(s1 + s2 + s3) * vm` [Pa] for fatigue cycle counting.
    ///
    /// Because the trace $I_1 = \sigma_1 + \sigma_2 + \sigma_3 = \sigma_{xx} + \sigma_{yy} + \sigma_{zz}$
    /// is invariant, this avoids an eigensolve: negative trace returns `-vm`, non-negative trace
    /// returns `+vm` (and zero von Mises returns `0.0`).
    #[inline]
    pub fn tensor_signed_von_mises(s: [f64; 6]) -> f64 {
        let vm = Self::tensor_von_mises(s);
        if vm == 0.0 {
            return 0.0;
        }
        let trace = s[0] + s[1] + s[2];
        if trace < 0.0 { -vm } else { vm }
    }

    /// von Mises stress [Pa] for a single element `elem`.
    #[inline]
    pub fn von_mises_at(&self, elem: usize) -> Option<f64> {
        self.tensor_f64(elem).map(Self::tensor_von_mises)
    }

    /// Principal stresses `[s1, s2, s3]` [Pa] for a single element `elem`.
    #[inline]
    pub fn principals_at(&self, elem: usize) -> Option<[f64; 3]> {
        self.tensor_f64(elem).map(Self::tensor_principals)
    }

    /// Tresca stress intensity `s1 - s3` [Pa] for a single element `elem`.
    #[inline]
    pub fn tresca_at(&self, elem: usize) -> Option<f64> {
        self.tensor_f64(elem).map(Self::tensor_tresca)
    }

    /// Hydrostatic stress `(sxx + syy + szz) / 3` [Pa] for a single element `elem`.
    #[inline]
    pub fn hydrostatic_at(&self, elem: usize) -> Option<f64> {
        self.tensor_f64(elem).map(Self::tensor_hydrostatic)
    }

    /// Signed von Mises stress [Pa] for a single element `elem`.
    #[inline]
    pub fn signed_von_mises_at(&self, elem: usize) -> Option<f64> {
        self.tensor_f64(elem).map(Self::tensor_signed_von_mises)
    }

    /// Per-element von Mises stress vector [Pa].
    pub fn von_mises(&self) -> Vec<f64> {
        self.tensors
            .iter()
            .map(|t| Self::tensor_von_mises([t[0] as f64, t[1] as f64, t[2] as f64, t[3] as f64, t[4] as f64, t[5] as f64]))
            .collect()
    }

    /// Per-element sorted principal stresses `[s1, s2, s3]` [Pa].
    pub fn principals(&self) -> Vec<[f64; 3]> {
        self.tensors
            .iter()
            .map(|t| Self::tensor_principals([t[0] as f64, t[1] as f64, t[2] as f64, t[3] as f64, t[4] as f64, t[5] as f64]))
            .collect()
    }

    /// Per-element Tresca stress intensity `s1 - s3` [Pa].
    pub fn tresca(&self) -> Vec<f64> {
        self.tensors
            .iter()
            .map(|t| Self::tensor_tresca([t[0] as f64, t[1] as f64, t[2] as f64, t[3] as f64, t[4] as f64, t[5] as f64]))
            .collect()
    }

    /// Per-element hydrostatic stress `(sxx + syy + szz) / 3` [Pa].
    pub fn hydrostatic(&self) -> Vec<f64> {
        self.tensors
            .iter()
            .map(|t| Self::tensor_hydrostatic([t[0] as f64, t[1] as f64, t[2] as f64, t[3] as f64, t[4] as f64, t[5] as f64]))
            .collect()
    }

    /// Per-element signed von Mises stress `sign(s1 + s2 + s3) * vm` [Pa].
    pub fn signed_von_mises(&self) -> Vec<f64> {
        self.tensors
            .iter()
            .map(|t| {
                Self::tensor_signed_von_mises([
                    t[0] as f64,
                    t[1] as f64,
                    t[2] as f64,
                    t[3] as f64,
                    t[4] as f64,
                    t[5] as f64,
                ])
            })
            .collect()
    }

    /// Recomputes `max_vm`, `max_elem`, and (when element positions are supplied) `max_pos` from `tensors`.
    pub fn recompute_max(&mut self, elem_positions: Option<&[[f64; 3]]>) {
        let mut best_vm = 0.0f64;
        let mut best_elem = 0u32;
        for (i, t) in self.tensors.iter().enumerate() {
            let vm =
                Self::tensor_von_mises([t[0] as f64, t[1] as f64, t[2] as f64, t[3] as f64, t[4] as f64, t[5] as f64]);
            if vm.is_finite() && (i == 0 || vm > best_vm) {
                best_vm = vm;
                best_elem = i as u32;
            }
        }
        self.max_vm = best_vm;
        self.max_elem = best_elem;
        if let Some(pos) = elem_positions.and_then(|ps| ps.get(best_elem as usize)) {
            self.max_pos = *pos;
        }
    }
}

/// 3D finite-element volume cell connectivity for unstructured VTU / VTKHDF export and
/// volumetric post-processing.
///
/// `vtk_types` uses standard VTK cell type identifiers:
/// `10` = [`VTK_TETRA`], `12` = [`VTK_HEXAHEDRON`], `13` = [`VTK_WEDGE`],
/// `14` = [`VTK_PYRAMID`], `24` = [`VTK_QUADRATIC_TETRA`], `25` = [`VTK_QUADRATIC_HEXAHEDRON`].
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FeVolumeCells {
    pub comp: u32,
    pub name: String,
    pub src: NodeSrc,
    pub nodes: Arc<Vec<i32>>,
    pub conn: Arc<Vec<u32>>,
    pub offsets: Arc<Vec<u32>>,
    pub vtk_types: Arc<Vec<u8>>,
    pub elem_ids: Arc<Vec<u32>>,
}

impl FeVolumeCells {
    /// Number of volume cells stored in this part.
    #[inline]
    pub fn cell_count(&self) -> usize {
        self.offsets.len().min(self.vtk_types.len())
    }

    /// Local node indices (indexing into `self.nodes`) for volume cell `cell`.
    #[inline]
    pub fn cell_nodes(&self, cell: usize) -> Option<&[u32]> {
        if cell >= self.cell_count() {
            return None;
        }
        let start = if cell == 0 { 0usize } else { *self.offsets.get(cell - 1)? as usize };
        let end = *self.offsets.get(cell)? as usize;
        if start <= end && end <= self.conn.len() { Some(&self.conn[start..end]) } else { None }
    }
}

/// Per-element high-cycle fatigue life and Palmgren–Miner damage map across an FE part.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct FatigueMapResult {
    pub part: String,
    /// Equivalent cycles to failure per element (`f64::INFINITY` when damage is zero).
    pub elem_life_cycles: Vec<f64>,
    /// Cumulative Palmgren–Miner damage per element over the analyzed load history [-].
    pub elem_damage: Vec<f64>,
    /// Minimum life across all elements [cycles].
    pub min_life_cycles: f64,
    /// Maximum Palmgren–Miner damage across all elements [-].
    pub max_damage: f64,
    /// Element index of the critical fatigue hot-spot.
    pub critical_elem: u32,
    /// World coordinates `[x, y, z]` [m] of the critical element centroid.
    pub critical_pos: [f64; 3],
    /// Human-readable description of the counting / S-N / mean-stress method.
    pub method: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stress_tensor_invariants_match_exact_closed_form() {
        // 1. Uniaxial tension +100 MPa -> principals [100, 0, 0], vM = 100, Tresca = 100, signed vM = +100
        let t_pos = [100.0e6, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!((StressTensorFrame::tensor_von_mises(t_pos) - 100.0e6).abs() < 1e-6);
        assert!((StressTensorFrame::tensor_signed_von_mises(t_pos) - 100.0e6).abs() < 1e-6);
        assert!((StressTensorFrame::tensor_tresca(t_pos) - 100.0e6).abs() < 1e-6);
        assert!((StressTensorFrame::tensor_hydrostatic(t_pos) - 100.0e6 / 3.0).abs() < 1e-6);

        // 2. Uniaxial compression -80 MPa -> signed vM = -80 MPa, vM = +80 MPa, principals [0, 0, -80]
        let t_neg = [-80.0e6, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!((StressTensorFrame::tensor_von_mises(t_neg) - 80.0e6).abs() < 1e-6);
        assert!((StressTensorFrame::tensor_signed_von_mises(t_neg) + 80.0e6).abs() < 1e-6);
        let p_neg = StressTensorFrame::tensor_principals(t_neg);
        assert!(p_neg[0].abs() < 1e-6 && p_neg[1].abs() < 1e-6 && (p_neg[2] + 80.0e6).abs() < 1e-6);

        // 3. Pure shear tau_xy = 50 MPa -> principals [50, 0, -50], Tresca = 100, vM = 50*sqrt(3)
        let t_sh = [0.0, 0.0, 0.0, 50.0e6, 0.0, 0.0];
        let p_sh = StressTensorFrame::tensor_principals(t_sh);
        assert!((p_sh[0] - 50.0e6).abs() < 1e-6);
        assert!(p_sh[1].abs() < 1e-6);
        assert!((p_sh[2] + 50.0e6).abs() < 1e-6);
        assert!((StressTensorFrame::tensor_tresca(t_sh) - 100.0e6).abs() < 1e-6);
        assert!((StressTensorFrame::tensor_von_mises(t_sh) - 50.0e6 * 3.0_f64.sqrt()).abs() < 1e-4);

        // 4. General 3D rotated tensor with known eigenvalues (300, 100, -50) MPa via orthonormal rotation Q
        let th = 0.7_f64;
        let ph = -0.4_f64;
        let (ct, st) = (th.cos(), th.sin());
        let (cp, sp) = (ph.cos(), ph.sin());
        // R = Rz(th) * Ry(ph)
        let r = [
            [ct * cp, -st, ct * sp],
            [st * cp, ct, st * sp],
            [-sp, 0.0, cp],
        ];
        let lam = [300.0e6, 100.0e6, -50.0e6];
        let mut m = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = (0..3).map(|k| r[i][k] * lam[k] * r[j][k]).sum();
            }
        }
        let voigt = [m[0][0], m[1][1], m[2][2], m[0][1], m[1][2], m[0][2]];
        let p = StressTensorFrame::tensor_principals(voigt);
        assert!((p[0] - 300.0e6).abs() < 1e-3);
        assert!((p[1] - 100.0e6).abs() < 1e-3);
        assert!((p[2] + 50.0e6).abs() < 1e-3);
        assert!((StressTensorFrame::tensor_tresca(voigt) - 350.0e6).abs() < 1e-3);
        assert!((StressTensorFrame::tensor_hydrostatic(voigt) - 350.0e6 / 3.0).abs() < 1e-3);

        // Frame vector helpers
        let mut frame = StressTensorFrame {
            part: "Beam".into(),
            t: 0.1,
            tensors: vec![[100.0e6, 0.0, 0.0, 0.0, 0.0, 0.0], [-80.0e6, 0.0, 0.0, 0.0, 0.0, 0.0]],
            ..Default::default()
        };
        frame.recompute_max(Some(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]));
        assert_eq!(frame.max_elem, 0);
        assert!((frame.max_vm - 100.0e6).abs() < 1.0);
        assert_eq!(frame.max_pos, [1.0, 2.0, 3.0]);
        assert_eq!(frame.signed_von_mises().len(), 2);
        assert!(frame.signed_von_mises()[1] < 0.0);
    }
}
