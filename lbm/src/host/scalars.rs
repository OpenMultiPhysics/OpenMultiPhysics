//! Transported scalars (`SCALARS`, `SPINIT`, `SPFACE`, `SOURCE`, `QWALL`, `SCALBUDGET`, `SCAL`,
//! `SCALIN`) host state, source map packing, and finite-volume substep control.

use std::collections::{BTreeMap, BTreeSet};

use crate::flags::{CELL_EQUIL, CELL_SOLID, MASK_BOUNDARY, is_fluid_or_moving};
use crate::host::engine::{FACE_NAMES, FaceConfig};
use crate::host::objects::{LbmObject, coords};
use crate::host::probes::nearest_cell;
use crate::host::thermal::find_object_shell_cells;

pub const SC_MAX_SPECIES: u32 = 16;
pub const SC_BLOCK: u64 = 8;
pub const SC_SAFETY: f32 = 0.9;
pub const MAX_SOURCE_ID: i64 = 65_534;

/// A mass/heat/species source (`SOURCE` id in `0..=65534` or `QWALL` key `-1 - obj_id`).
#[derive(Clone, Debug)]
pub struct SourceEntry {
    pub cells: Vec<u32>,
    pub points: Vec<[f32; 3]>,
    pub m: f32,
    pub h: f32,
    pub t_mass: f32,
    pub y: Vec<f32>,
    pub obj_id: Option<u16>,
    pub qwall_at: Option<[f32; 3]>,
    pub dirty: bool,
    pub cells_dirty: bool,
}

impl Default for SourceEntry {
    fn default() -> Self {
        Self {
            cells: Vec::new(),
            points: Vec::new(),
            m: 0.0,
            h: 0.0,
            t_mass: 1.0,
            y: Vec::new(),
            obj_id: None,
            qwall_at: None,
            dirty: true,
            cells_dirty: true,
        }
    }
}

/// Packed GPU source lookup map (`sid` per cell, 1-based; `0` = none) and row table
/// (`3 + ns` floats per active source: `[m/nc, (nt>0 ? h/nc : 0.0), T - 1.0, Y_0..Y_{ns-1}]`),
/// followed at `vol_src_off` by `ns` constant per-species volumetric source rates (`SCALAR_SOURCE`).
#[derive(Clone, Debug)]
pub struct SourceMapData {
    pub sid: Vec<u32>,
    pub tab: Vec<f32>,
    pub vol_src_off: u32,
}

/// Host state for transported scalars, `SOURCE`, `QWALL`, `SCALAR_SOURCE`, and `SC_T`.
#[derive(Clone, Debug)]
pub struct ScalarsState {
    pub ns: u32,
    pub nt: u32,
    pub dy: f32,
    pub dt: f32,
    /// Constant volumetric source `s_lat` added per LBM step to species `idx` in fluid cells
    /// (`SCALAR_SOURCE <idx> <s_lat>`; with `s_lat = dt_phys`, evolves Local Mean Age of Air).
    pub scalar_sources: [f32; SC_MAX_SPECIES as usize],
    /// Turbulent Schmidt number `Sc_t` (`<= 0` = disabled; adds `D_t = nu_sgs / Sc_t` when LES is active).
    pub sc_t: f32,
    /// Offset in the uploaded GPU `tab` buffer where `scalar_sources[0..ns]` begins.
    pub vol_src_off: u32,
    pub cur_buf: usize,
    pub init_y: Vec<f32>,
    pub face_y: [Option<Vec<f32>>; 6],
    pub sources: BTreeMap<i64, SourceEntry>,
    pub bcells: Vec<u32>,
    pub map_dirty: bool,
    pub sid_dirty: bool,
    pub pending_steps: u64,
    pub sub_max: u32,
    /// Last device-measured positivity rate `cmax` for non-blocking `sc_mass` substep planning.
    pub cached_cmax: Option<f32>,
    /// Number of initial synchronous `cmax` reads remaining before switching to cached planning.
    pub cmax_sync_warmup: u32,
    /// Whether `sc.cmax_buf` holds a fresh enqueued `sc_mass` reduction to read at end of `STEP`.
    pub cmax_enqueued: bool,
}

impl Default for ScalarsState {
    fn default() -> Self {
        Self {
            ns: 0,
            nt: 0,
            dy: 0.0,
            dt: 0.0,
            scalar_sources: [0.0; SC_MAX_SPECIES as usize],
            sc_t: 0.0,
            vol_src_off: 0,
            cur_buf: 0,
            init_y: Vec::new(),
            face_y: [None, None, None, None, None, None],
            sources: BTreeMap::new(),
            bcells: Vec::new(),
            map_dirty: true,
            sid_dirty: true,
            pending_steps: 0,
            sub_max: 0,
            cached_cmax: None,
            cmax_sync_warmup: 2,
            cmax_enqueued: false,
        }
    }
}

impl ScalarsState {
    #[inline]
    pub fn is_on(&self) -> bool {
        self.ns + self.nt > 0
    }

    #[inline]
    pub fn total_scalars(&self) -> u32 {
        self.ns + self.nt
    }

    #[inline]
    pub fn device_bytes_per_cell(&self) -> u32 {
        if self.is_on() { 8 * self.total_scalars() + 8 } else { 0 }
    }

    #[inline]
    pub fn has_vol_sources(&self) -> bool {
        self.scalar_sources[..(self.ns as usize).min(SC_MAX_SPECIES as usize)].iter().any(|&v| v != 0.0)
    }

    #[inline]
    pub fn sc_t_active(&self, les: bool) -> bool {
        les && self.sc_t > 0.0
    }

    /// Configures `SCALAR_SOURCE <idx> <s_lat>`: adds constant volumetric source `s_lat` per LBM
    /// step to scalar species `idx` in all fluid cells.
    pub fn set_scalar_source(&mut self, idx: i64, s_lat: f32) -> Result<(), String> {
        if self.ns == 0 {
            return Err("SCALAR_SOURCE needs SCALARS with ns > 0 first".to_string());
        }
        if idx < 0 || (idx as u32) >= self.ns {
            return Err(format!("SCALAR_SOURCE: species index {idx} out of range (0..{})", self.ns));
        }
        if !s_lat.is_finite() {
            return Err("SCALAR_SOURCE: source rate must be finite".to_string());
        }
        self.scalar_sources[idx as usize] = s_lat;
        self.map_dirty = true;
        Ok(())
    }

    /// Configures `SC_T <val>` (or `0` / `off` to disable): turbulent Schmidt number for subgrid
    /// scalar diffusivity `D_t = nu_sgs / Sc_t` when Smagorinsky–Lilly LES is active.
    pub fn set_sc_t(&mut self, val: f32) -> Result<(), String> {
        if !val.is_finite() || val < 0.0 {
            return Err("SC_T: turbulent Schmidt number must be >= 0 (0 disables)".to_string());
        }
        self.sc_t = val;
        self.cached_cmax = None;
        self.cmax_sync_warmup = self.cmax_sync_warmup.max(1);
        Ok(())
    }

    /// Applies `SCALARS ns nt Dy Dt` (`lbm/PROTOCOL.md`). Returns reported `device bytes per cell`.
    pub fn configure(
        &mut self,
        ns: i64,
        nt: i64,
        dy: f32,
        dt: f32,
        thermal: bool,
        fs: bool,
        started: bool,
    ) -> Result<u32, String> {
        if fs {
            return Err("SCALARS: transported scalars are not supported with free surface (fs=1)".to_string());
        }
        if started {
            return Err("SCALARS is only allowed before START".to_string());
        }
        if !(0..=SC_MAX_SPECIES as i64).contains(&ns) {
            return Err(format!("SCALARS: ns must be 0 ... {SC_MAX_SPECIES}"));
        }
        if nt != 0 && nt != 1 {
            return Err("SCALARS: nt must be 0 or 1".to_string());
        }
        if nt == 1 && thermal {
            return Err(
                "SCALARS: the thermal variants carry the temperature on their own lattice (nt must be 0)".to_string()
            );
        }
        if !dy.is_finite() || !dt.is_finite() || dy < 0.0 || dt < 0.0 {
            return Err("SCALARS: the diffusivities must be >= 0".to_string());
        }

        self.ns = ns as u32;
        self.nt = nt as u32;
        self.dy = dy;
        self.dt = dt;
        self.scalar_sources = [0.0; SC_MAX_SPECIES as usize];
        self.init_y = vec![0.0; self.ns as usize];
        self.face_y = [None, None, None, None, None, None];
        for src in self.sources.values_mut() {
            src.y.resize(self.ns as usize, 0.0);
        }
        self.map_dirty = true;
        self.sid_dirty = true;
        Ok(self.device_bytes_per_cell())
    }

    /// Sets `SPINIT Y1 ... Yns` (`lbm/PROTOCOL.md`).
    pub fn set_spinit(&mut self, args: &[&str], started: bool) -> Result<(), String> {
        if started {
            return Err("SPINIT is only allowed before START".to_string());
        }
        if args.len() != self.ns as usize {
            return Err(format!("SPINIT expects {} mass fractions, got {}", self.ns, args.len()));
        }
        self.init_y = parse_composition("SPINIT", args, self.ns)?;
        Ok(())
    }

    /// Sets `SPFACE face Y1 ... Yns` (`lbm/PROTOCOL.md`).
    /// Returns the face index `0..6`.
    pub fn set_spface(&mut self, face_name: &str, y_tokens: &[&str]) -> Result<usize, String> {
        let face_idx = FACE_NAMES
            .iter()
            .position(|&name| name == face_name)
            .ok_or_else(|| format!("SPFACE: unknown face {face_name} (x0 x1 y0 y1 z0 z1)"))?;
        if y_tokens.len() != self.ns as usize {
            return Err(format!("SPFACE expects {} mass fractions, got {}", self.ns, y_tokens.len()));
        }
        self.face_y[face_idx] = Some(parse_composition("SPFACE", y_tokens, self.ns)?);
        Ok(face_idx)
    }

    /// Returns the composition slice configured for face `f`, falling back to `init_y`.
    pub fn face_composition(&self, face_idx: usize) -> &[f32] {
        match self.face_y[face_idx] {
            Some(ref y) if y.len() == self.ns as usize => y.as_slice(),
            _ => self.init_y.as_slice(),
        }
    }

    /// Registers, updates, or removes (`n == 0`) a `SOURCE` entry (`lbm/PROTOCOL.md`).
    /// Returns `Some(cell_count)` when added/updated, or `None` when removed (`n == 0`).
    pub fn set_source(
        &mut self,
        id: i64,
        count: i64,
        m: f32,
        h: f32,
        t_mass: f32,
        y_tokens: &[&str],
        payload: &[f32],
        nx: u32,
        ny: u32,
        nz: u32,
        started: bool,
        fs: bool,
        flags: &[u32],
    ) -> Result<Option<usize>, String> {
        if fs {
            return Err("SOURCE: sources are not supported with free surface (fs=1)".to_string());
        }
        if !(0..=MAX_SOURCE_ID).contains(&id) {
            return Err(format!("SOURCE: id must be 0 ... {MAX_SOURCE_ID}"));
        }
        if count < 0 || payload.len() != (count as usize) * 3 {
            return Err("SOURCE: payload length mismatch".to_string());
        }
        if payload.iter().any(|v| !v.is_finite()) {
            return Err("SOURCE: the payload contains a non-finite number".to_string());
        }
        if !m.is_finite() || !h.is_finite() || !t_mass.is_finite() || m < 0.0 {
            return Err("SOURCE: the mass must be >= 0 (a source, not a sink)".to_string());
        }
        if y_tokens.len() != self.ns as usize {
            return Err(format!("SOURCE expects {} species mass fractions, got {}", self.ns, y_tokens.len()));
        }
        let y = parse_composition("SOURCE", y_tokens, self.ns)?;

        if count == 0 {
            if self.sources.remove(&id).is_some() {
                self.map_dirty = true;
                self.sid_dirty = true;
            }
            return Ok(None);
        }

        let mut pts = Vec::with_capacity(count as usize);
        for chunk in payload.chunks_exact(3) {
            pts.push([chunk[0], chunk[1], if nz == 1 { 0.5 } else { chunk[2] }]);
        }

        let entry = self.sources.entry(id).or_default();
        let same_pts = entry.points == pts;
        if entry.m != m || entry.h != h || entry.t_mass != t_mass || entry.y != y {
            entry.dirty = true;
            self.map_dirty = true;
        }
        entry.m = m;
        entry.h = h;
        entry.t_mass = t_mass;
        entry.y = y;
        if !same_pts {
            entry.points = pts;
            if started {
                resolve_source_cells(entry, nx, ny, nz, started, flags);
                self.map_dirty = true;
                self.sid_dirty = true;
            }
        }
        Ok(Some(entry.cells.len()))
    }

    /// Registers, updates, or removes (`h == 0`) a `QWALL` entry (`lbm/PROTOCOL.md`).
    /// Returns `Some(cell_count)` when active or `None` when removed (`h == 0`).
    pub fn set_qwall(
        &mut self,
        obj_id: u16,
        h: f32,
        thermal: bool,
        fs: bool,
        started: bool,
        faces: &[FaceConfig; 6],
        nx: u32,
        ny: u32,
        nz: u32,
        objects: &BTreeMap<u16, LbmObject>,
        flags: &[u32],
    ) -> Result<Option<usize>, String> {
        if fs {
            return Err("QWALL: wall heat sources are not supported with free surface (fs=1)".to_string());
        }
        if !h.is_finite() {
            return Err("QWALL: heat rate must be finite".to_string());
        }
        if !thermal && self.nt == 0 && h != 0.0 {
            return Err("QWALL needs a thermal variant or a passive temperature (SCALARS … 1 …)".to_string());
        }
        let key = -1 - (obj_id as i64);
        if h == 0.0 {
            if self.sources.remove(&key).is_some() {
                self.map_dirty = true;
                self.sid_dirty = true;
            }
            return Ok(None);
        }

        let entry = self.sources.entry(key).or_default();
        entry.obj_id = Some(obj_id);
        if entry.h != h {
            entry.h = h;
            entry.dirty = true;
            self.map_dirty = true;
        }
        entry.m = 0.0;
        entry.t_mass = 1.0;
        entry.y.clear();
        entry.y.resize(self.ns as usize, 0.0);

        if started {
            self.refresh_qwall_sources(faces, nx, ny, nz, objects, flags);
        }
        let nc = self.sources.get(&key).map_or(0, |s| s.cells.len());
        Ok(Some(nc))
    }

    /// Recomputes `QWALL` adjacent fluid cells for objects that moved.
    pub fn refresh_qwall_sources(
        &mut self,
        faces: &[FaceConfig; 6],
        nx: u32,
        ny: u32,
        nz: u32,
        objects: &BTreeMap<u16, LbmObject>,
        flags: &[u32],
    ) {
        for s in self.sources.values_mut() {
            let Some(obj_id) = s.obj_id else { continue };
            let Some(obj) = objects.get(&obj_id) else {
                if !s.cells.is_empty() {
                    s.cells.clear();
                    s.dirty = true;
                    s.cells_dirty = true;
                    self.map_dirty = true;
                    self.sid_dirty = true;
                }
                continue;
            };
            let Some(ref vox) = obj.vox else {
                if !s.cells.is_empty() {
                    s.cells.clear();
                    s.dirty = true;
                    s.cells_dirty = true;
                    self.map_dirty = true;
                    self.sid_dirty = true;
                }
                continue;
            };
            let same = !vox.moving() && s.qwall_at == Some(vox.c) && !s.cells.is_empty();
            if same {
                continue;
            }
            let cells = find_object_shell_cells(faces, nx, ny, nz, &obj.cells, flags);
            s.qwall_at = Some(vox.c);
            if cells != s.cells {
                s.cells = cells;
                s.dirty = true;
                s.cells_dirty = true;
                self.map_dirty = true;
                self.sid_dirty = true;
            }
        }
    }

    /// Allocates and initializes the host scalar SoA plane buffer `(ns + nt) * n_cells`
    /// with `SPINIT` values and `SPFACE` far-field compositions.
    pub fn build_initial_host_buffer(
        &self,
        faces: &[FaceConfig; 6],
        nx: u32,
        ny: u32,
        nz: u32,
        flags: &[u32],
        init_t: f32,
    ) -> Vec<f32> {
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        let nsc = self.total_scalars() as usize;
        let mut y = vec![0.0_f32; nsc * n_cells];
        for k in 0..self.ns as usize {
            let v = self.init_y.get(k).copied().unwrap_or(0.0);
            y[k * n_cells..(k + 1) * n_cells].fill(v);
        }
        if self.nt > 0 {
            let k = self.ns as usize;
            y[k * n_cells..(k + 1) * n_cells].fill(init_t - 1.0);
        }

        for (f_idx, face) in faces.iter().enumerate() {
            let axis = f_idx / 2;
            if (nz == 1 && axis == 2) || !face.kind.is_equil() {
                continue;
            }
            let yf = self.face_composition(f_idx);
            let th = face.temp - 1.0;
            for_face_layer_indices(f_idx, nx, ny, nz, |n| {
                if (flags[n] & MASK_BOUNDARY) != CELL_EQUIL {
                    return;
                }
                for k in 0..self.ns as usize {
                    y[k * n_cells + n] = yf.get(k).copied().unwrap_or(0.0);
                }
                if self.nt > 0 {
                    y[(self.ns as usize) * n_cells + n] = th;
                }
            });
        }
        y
    }

    /// Finds fluid cells adjacent to `CELL_EQUIL` far-field cells across periodic/domain neighbors
    /// for boundary flux accounting.
    pub fn rebuild_boundary_cells(&mut self, nx: u32, ny: u32, nz: u32, flags: &[u32]) {
        self.bcells.clear();
        let dim = if nz == 1 { 2 } else { 3 };
        const OFFSETS: [[i64; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
        for (nu, &fl) in flags.iter().enumerate() {
            if !is_fluid_or_moving(fl) {
                continue;
            }
            let (x, y, z) = coords(nu as u32, nx, ny);
            let mut touches_far = false;
            for &[ox, oy, oz] in &OFFSETS[..2 * dim] {
                let wx = (x as i64 + ox).rem_euclid(nx as i64) as usize;
                let wy = (y as i64 + oy).rem_euclid(ny as i64) as usize;
                let wz = (z as i64 + oz).rem_euclid(nz as i64) as usize;
                let nb = (wz * (ny as usize) + wy) * (nx as usize) + wx;
                if (flags[nb] & MASK_BOUNDARY) == CELL_EQUIL {
                    touches_far = true;
                    break;
                }
            }
            if touches_far {
                self.bcells.push(nu as u32);
            }
        }
    }

    /// Builds `sid` (`n_cells`, 1-based source slot or 0) and `tab` (`3 + ns` floats per active
    /// source) for `SOURCE` and `QWALL` entries.
    pub fn build_source_map(&mut self, n_cells: usize) -> SourceMapData {
        self.map_dirty = false;
        self.sid_dirty = false;
        let mut sid = vec![0_u32; n_cells];
        let mut tab = Vec::new();
        let mut k = 0_u32;

        for s in self.sources.values() {
            let nc = s.cells.len();
            if nc == 0 || k >= 65_535 {
                continue;
            }
            k += 1;
            let inv_nc = 1.0 / (nc as f32);
            tab.push(s.m * inv_nc);
            tab.push(if self.nt > 0 { s.h * inv_nc } else { 0.0 });
            tab.push(s.t_mass - 1.0);
            for j in 0..self.ns as usize {
                tab.push(s.y.get(j).copied().unwrap_or(0.0));
            }
            for &cell in &s.cells {
                sid[cell as usize] = k;
            }
        }
        if tab.is_empty() {
            tab.resize(3 + self.ns as usize, 0.0);
        }
        let vol_src_off = tab.len() as u32;
        for j in 0..self.ns as usize {
            tab.push(self.scalar_sources[j]);
        }
        self.vol_src_off = vol_src_off;
        SourceMapData { sid, tab, vol_src_off }
    }

    /// Clears `pending_steps` and computes `(nsub, dt_sub, ceil_sub_per_step)` from the positivity
    /// Courant limit `cmax`.
    pub fn take_substep_plan(&mut self, cmax: f32) -> Option<(u64, u32, f32)> {
        let k = self.pending_steps;
        self.pending_steps = 0;
        if !self.is_on() || k == 0 {
            return None;
        }
        let want = ((k as f64) * (cmax as f64) / (SC_SAFETY as f64)).ceil();
        let nsub = want.clamp(1.0, 4096.0) as u32;
        let per_step = ((nsub as f64) / (k as f64)).ceil() as u32;
        self.sub_max = self.sub_max.max(per_step);
        let dt_sub = (k as f32) / (nsub as f32);
        Some((k, nsub, dt_sub))
    }

    /// Computes `SCALBUDGET` inventories $\sum_{\text{fluid}} \rho \cdot Y_k$.
    pub fn compute_budget_inventories(
        &self,
        n_cells: usize,
        flags: &[u32],
        rho: &[f32],
        scalar_buf: &[f32],
    ) -> Vec<f64> {
        let nsc = self.total_scalars() as usize;
        let mut out = vec![0.0_f64; nsc];
        for (n, (&fl, &r)) in flags.iter().zip(rho.iter()).enumerate() {
            if !is_fluid_or_moving(fl) {
                continue;
            }
            let rf = r as f64;
            for k in 0..nsc {
                out[k] += rf * (scalar_buf[k * n_cells + n] as f64);
            }
        }
        out
    }

    /// Reduces `bacc` (`nb * 2 * nsc` floats) into `(net_flux, inflow_flux)` vectors for
    /// `@@OMP SCAL` and `@@OMP SCALIN`.
    pub fn reduce_boundary_fluxes(&self, bacc: &[f32]) -> (Vec<f64>, Vec<f64>) {
        let nsc = self.total_scalars() as usize;
        let mut fl = vec![0.0_f64; nsc];
        let mut fin = vec![0.0_f64; nsc];
        for i in 0..self.bcells.len() {
            let base = i * 2 * nsc;
            for q in 0..nsc {
                fl[q] += bacc[base + q] as f64;
                fin[q] += bacc[base + nsc + q] as f64;
            }
        }
        (fl, fin)
    }
}

/// Parses `ns` mass fractions in `[0, 1]` whose sum is `<= 1 + 1e-4`.
pub fn parse_composition(cmd: &str, tokens: &[&str], ns: u32) -> Result<Vec<f32>, String> {
    if tokens.len() != ns as usize {
        return Err(format!("{cmd}: expected {ns} mass fractions"));
    }
    let mut y = Vec::with_capacity(ns as usize);
    let mut sum = 0.0_f64;
    for &tok in tokens {
        let v = tok.parse::<f32>().map_err(|_| format!("{cmd}: invalid mass fraction '{tok}'"))?;
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!("{cmd}: mass fractions must be 0 ... 1"));
        }
        y.push(v);
        sum += v as f64;
    }
    if sum > 1.0 + 1e-4 {
        return Err(format!("{cmd}: the mass fractions add up to more than 1"));
    }
    Ok(y)
}

fn resolve_source_cells(s: &mut SourceEntry, nx: u32, ny: u32, nz: u32, started: bool, flags: &[u32]) {
    let mut uniq = BTreeSet::new();
    for &p in &s.points {
        uniq.insert(nearest_cell(p[0], p[1], p[2], nx, ny, nz) as u32);
    }
    s.cells.clear();
    for n in uniq {
        if !started || is_fluid_or_moving(flags[n as usize]) {
            s.cells.push(n);
        }
    }
    s.dirty = true;
    s.cells_dirty = true;
}

fn for_face_layer_indices<F: FnMut(usize)>(f: usize, nx: u32, ny: u32, nz: u32, mut func: F) {
    let n_dims = [nx, ny, nz];
    let axis = f / 2;
    let layer = if f % 2 == 1 { n_dims[axis] - 1 } else { 0 };
    for z in 0..nz {
        if axis == 2 && z != layer {
            continue;
        }
        for y in 0..ny {
            if axis == 1 && y != layer {
                continue;
            }
            for x in 0..nx {
                if axis == 0 && x != layer {
                    continue;
                }
                let n = ((z as usize) * (ny as usize) + (y as usize)) * (nx as usize) + (x as usize);
                func(n);
            }
        }
    }
}

/// Refreshes `SOURCE` cell lists after `START` once final solid flags exist.
pub fn resolve_all_non_qwall_sources(state: &mut ScalarsState, nx: u32, ny: u32, nz: u32, flags: &[u32]) {
    for src in state.sources.values_mut() {
        if src.obj_id.is_none() {
            resolve_source_cells(src, nx, ny, nz, true, flags);
        }
    }
    state.map_dirty = true;
    state.sid_dirty = true;
}

/// Checks whether a scalar cell is solid (`CELL_SOLID`) for consistency in host helpers.
#[inline]
pub fn is_solid_cell(flag: u32) -> bool {
    (flag & MASK_BOUNDARY) == CELL_SOLID
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flags::CELL_FLUID;

    #[test]
    fn scalars_validation_and_bytes_per_cell() {
        let mut st = ScalarsState::default();
        assert!(st.configure(2, 0, 0.01, 0.0, false, true, false).is_err());
        assert!(st.configure(2, 1, 0.01, 0.01, true, false, false).is_err());

        let bytes = st.configure(2, 1, 0.01, 0.02, false, false, false).unwrap();
        assert_eq!(bytes, 8 * 3 + 8);

        st.set_spinit(&["0.2", "0.3"], false).unwrap();
        assert!(st.set_spinit(&["0.6", "0.5"], false).is_err());

        let f_idx = st.set_spface("x0", &["0.0", "0.23"]).unwrap();
        assert_eq!(f_idx, 0);
        assert_eq!(st.face_composition(0), &[0.0, 0.23]);
        assert_eq!(st.face_composition(1), &[0.2, 0.3]);
    }

    #[test]
    fn source_map_substeps_and_scalbudget() {
        let mut st = ScalarsState::default();
        st.configure(2, 1, 0.01, 0.02, false, false, false).unwrap();
        let flags = vec![CELL_FLUID; 16];
        let nc = st
            .set_source(
                10,
                2,
                0.4,
                0.6,
                1.5,
                &["1.0", "0.0"],
                &[0.5, 0.5, 0.5, 1.5, 0.5, 0.5],
                4,
                4,
                1,
                true,
                false,
                &flags,
            )
            .unwrap();
        assert_eq!(nc, Some(2));

        let map = st.build_source_map(16);
        assert_eq!(map.sid[0], 1);
        assert_eq!(map.sid[1], 1);
        assert_eq!(map.vol_src_off, 5);
        assert_eq!(map.tab.len(), 7);
        assert!((map.tab[0] - 0.2).abs() < 1e-6); // m / nc
        assert!((map.tab[1] - 0.3).abs() < 1e-6); // h / nc
        assert!((map.tab[2] - 0.5).abs() < 1e-6); // T - 1

        st.set_scalar_source(0, 0.025).unwrap();
        st.set_sc_t(0.7).unwrap();
        assert!(st.has_vol_sources());
        assert!(st.sc_t_active(true));
        assert!(!st.sc_t_active(false));
        let map2 = st.build_source_map(16);
        assert!((map2.tab[map2.vol_src_off as usize] - 0.025).abs() < 1e-7);
        assert!((map2.tab[map2.vol_src_off as usize + 1]).abs() < 1e-7);

        st.pending_steps = 4;
        let (_k, nsub, dt_sub) = st.take_substep_plan(0.45).unwrap();
        assert_eq!(nsub, 2);
        assert!((dt_sub - 2.0).abs() < 1e-6);

        let rho = vec![1.0_f32; 16];
        let mut buf = vec![0.0_f32; 3 * 16];
        buf[0..16].fill(0.25);
        buf[16..32].fill(0.5);
        buf[32..48].fill(-0.1);
        let inv = st.compute_budget_inventories(16, &flags, &rho, &buf);
        assert!((inv[0] - 4.0).abs() < 1e-12);
        assert!((inv[1] - 8.0).abs() < 1e-12);
        assert!((inv[2] - (-1.6)).abs() < 1e-6);
    }
}
