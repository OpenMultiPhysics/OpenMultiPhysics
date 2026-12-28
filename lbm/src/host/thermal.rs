//! Host thermal orchestration (`TWALL`, `HEAT`, `TRANGE`, moving-wall thermal reconciliation,
//! and object shell discovery) (`lbm/PROTOCOL.md`).

use std::collections::{BTreeMap, BTreeSet};

use crate::flags::{CELL_EQUIL, CELL_SOLID, CELL_TEMP_FIXED, MASK_BOUNDARY, is_fluid_or_moving};
use crate::host::engine::FaceConfig;
use crate::host::objects::{cell_at, coords};

/// Parsed `TWALL` command payload (`TWALL id T [T1]` or `TWALL id off`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwallCommand {
    pub id: u16,
    pub enable: bool,
    pub t_start: f32,
    pub t_end: f32,
}

impl TwallCommand {
    /// Parses `TWALL id T [T1]` or `TWALL id off` (`lbm/PROTOCOL.md`).
    ///
    /// Protocol v1 compatibility: a single negative temperature (`TWALL id -1`) disables the shell,
    /// whereas providing a ramp endpoint (`TWALL id T T1`) treats any finite temperature as active.
    pub fn parse(tokens: &[&str], thermal: bool) -> Result<Self, String> {
        if tokens.len() != 3 && tokens.len() != 4 {
            return Err("TWALL: expected TWALL id T [T1] or TWALL id off".to_string());
        }
        if !thermal {
            return Err("TWALL needs a thermal variant".to_string());
        }
        let id_i = tokens[1].parse::<i64>().map_err(|_| format!("TWALL: bad object id {}", tokens[1]))?;
        if !(0..=255).contains(&id_i) {
            return Err("TWALL: id must be 0 ... 255".to_string());
        }

        let enable = if tokens[2] == "off" {
            false
        } else {
            let t0 = tokens[2].parse::<f32>().map_err(|_| format!("TWALL: bad temperature {}", tokens[2]))?;
            !(tokens.len() == 3 && t0 < 0.0)
        };

        let t_start = if enable {
            tokens[2].parse::<f32>().map_err(|_| format!("TWALL: bad temperature {}", tokens[2]))?
        } else {
            1.0
        };
        let t_end = if enable && tokens.len() == 4 {
            tokens[3].parse::<f32>().map_err(|_| format!("TWALL: bad temperature {}", tokens[3]))?
        } else {
            t_start
        };

        if !t_start.is_finite() || !t_end.is_finite() {
            return Err("TWALL: the temperatures must be finite".to_string());
        }

        Ok(Self { id: id_i as u16, enable, t_start, t_end })
    }
}

/// Spatially-resolved 3D wall temperature grid (`TWALL_FIELD`) in global lattice cell coordinates.
///
/// Sample point `(ix, iy, iz)` lies at `(origin[0] + (ix + 0.5)*dx, origin[1] + (iy + 0.5)*dx,
/// origin[2] + (iz + 0.5)*dx)` with linear index `(iz * ny + iy) * nx + ix`, storing lattice
/// temperature `T_lat = 1 + (T_wall - T0) / T_span`.
#[derive(Clone, Debug, PartialEq)]
pub struct TwallFieldGrid {
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub origin: [f32; 3],
    pub dx: f32,
    pub values: Vec<f32>,
}

impl TwallFieldGrid {
    #[inline]
    pub fn len(&self) -> usize {
        (self.nx as usize) * (self.ny as usize) * (self.nz as usize)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn dims(&self) -> [u32; 3] {
        [self.nx, self.ny, self.nz]
    }

    /// Trilinearly interpolates lattice wall temperature at global cell coordinate `p` (clamped).
    pub fn sample(&self, p: [f32; 3]) -> f32 {
        let (nx, ny, nz) = (self.nx as usize, self.ny as usize, self.nz as usize);
        if nx == 0 || ny == 0 || nz == 0 || self.values.len() < nx * ny * nz {
            return 1.0;
        }
        let inv_dx = 1.0_f32 / self.dx.max(1.0e-12_f32);
        let fx = ((p[0] - self.origin[0]) * inv_dx - 0.5_f32).clamp(0.0_f32, (nx - 1) as f32);
        let fy = ((p[1] - self.origin[1]) * inv_dx - 0.5_f32).clamp(0.0_f32, (ny - 1) as f32);
        let fz = ((p[2] - self.origin[2]) * inv_dx - 0.5_f32).clamp(0.0_f32, (nz - 1) as f32);
        let i0 = (fx.floor() as usize).min(nx - 1);
        let j0 = (fy.floor() as usize).min(ny - 1);
        let k0 = (fz.floor() as usize).min(nz - 1);
        let i1 = (i0 + 1).min(nx - 1);
        let j1 = (j0 + 1).min(ny - 1);
        let k1 = (k0 + 1).min(nz - 1);
        let tx = fx - i0 as f32;
        let ty = fy - j0 as f32;
        let tz = fz - k0 as f32;
        let idx = |i: usize, j: usize, k: usize| (k * ny + j) * nx + i;
        let c000 = self.values[idx(i0, j0, k0)];
        let c100 = self.values[idx(i1, j0, k0)];
        let c010 = self.values[idx(i0, j1, k0)];
        let c110 = self.values[idx(i1, j1, k0)];
        let c001 = self.values[idx(i0, j0, k1)];
        let c101 = self.values[idx(i1, j0, k1)];
        let c011 = self.values[idx(i0, j1, k1)];
        let c111 = self.values[idx(i1, j1, k1)];
        let c00 = c000 * (1.0 - tx) + c100 * tx;
        let c10 = c010 * (1.0 - tx) + c110 * tx;
        let c01 = c001 * (1.0 - tx) + c101 * tx;
        let c11 = c011 * (1.0 - tx) + c111 * tx;
        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tz) + c1 * tz
    }

    /// Nearest grid bin index `(iz * ny + iy) * nx + ix` for conservative heat-flux binning.
    #[inline]
    pub fn nearest_bin(&self, p: [f32; 3]) -> usize {
        let (nx, ny, nz) = (self.nx as usize, self.ny as usize, self.nz as usize);
        let inv_dx = 1.0_f32 / self.dx.max(1.0e-12_f32);
        let ix = (((p[0] - self.origin[0]) * inv_dx).floor() as isize).clamp(0, nx as isize - 1) as usize;
        let iy = (((p[1] - self.origin[1]) * inv_dx).floor() as isize).clamp(0, ny as isize - 1) as usize;
        let iz = (((p[2] - self.origin[2]) * inv_dx).floor() as isize).clamp(0, nz as isize - 1) as usize;
        (iz * ny + iy) * nx + ix
    }

    /// Evaluates trilinearly interpolated lattice wall temperatures at all `shell_cells` centers.
    pub fn sample_shell(&self, shell_cells: &[u32], dom_nx: u32, dom_ny: u32) -> Vec<f32> {
        shell_cells
            .iter()
            .map(|&n| {
                let (x, y, z) = coords(n, dom_nx, dom_ny);
                self.sample([x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5])
            })
            .collect()
    }
}

/// Per-object thermal shell and moving-wall thermal reconciliation state.
#[derive(Clone, Debug)]
pub struct ObjectThermalState {
    pub tw_on: bool,
    pub twall: f32,
    pub twall1: f32,
    /// Optional spatially-resolved 3D wall temperature grid (`TWALL_FIELD`).
    pub tw_field: Option<TwallFieldGrid>,
    /// Per-shell-cell lattice wall temperatures sampled from `tw_field` (empty for scalar `TWALL`).
    pub shell_tw: Vec<f32>,
    /// True when `tw_field` changed and GPU per-cell wall temperatures need upload.
    pub tw_field_dirty: bool,
    pub shell_cells: Vec<u32>,
    pub shell_dirty: bool,
    /// Heat accumulated by the shell during the current `STEP` call (lattice `T * cell_vol`).
    pub sq: f64,
    /// Per-bin heat accumulated during the current `STEP` call when `tw_field` is active
    /// (`sum(q_field_acc) == sq` identically).
    pub q_field_acc: Vec<f64>,
    /// Excess heat injected by the moving-wall thermal bounce-back term beyond `T0 = 1`
    /// in the current re-voxelization block (`omp_moving_heat`, reconciled in `move_object`).
    pub hmv: f64,
    /// Mean heat flux per step emitted on `@@OMP F <id> ... <q>`.
    pub last_q: f32,
    /// Mean per-step binned lattice heat emitted on `@@OMP QFIELD <id> <nx> <ny> <nz> <bytes>`.
    pub last_q_field: Option<([u32; 3], Vec<f32>)>,
}

impl Default for ObjectThermalState {
    fn default() -> Self {
        Self {
            tw_on: false,
            twall: 1.0,
            twall1: 1.0,
            tw_field: None,
            shell_tw: Vec::new(),
            tw_field_dirty: false,
            shell_cells: Vec::new(),
            shell_dirty: true,
            sq: 0.0,
            q_field_acc: Vec::new(),
            hmv: 0.0,
            last_q: 0.0,
            last_q_field: None,
        }
    }
}

/// Collection of per-object thermal states indexed by object id (`0..=255`).
#[derive(Clone, Debug, Default)]
pub struct ThermalState {
    pub objects: BTreeMap<u16, ObjectThermalState>,
}

impl ThermalState {
    pub fn entry_mut(&mut self, id: u16) -> &mut ObjectThermalState {
        self.objects.entry(id).or_default()
    }

    pub fn active_twall_ids(&self) -> Vec<u16> {
        self.objects.iter().filter_map(|(&id, st)| st.tw_on.then_some(id)).collect()
    }

    pub fn any_active_shell(&self) -> bool {
        self.objects.values().any(|st| st.tw_on && !st.shell_cells.is_empty())
    }

    pub fn begin_step_call(&mut self) {
        for st in self.objects.values_mut() {
            st.sq = 0.0;
            if let Some(ref g) = st.tw_field {
                st.q_field_acc.resize(g.len(), 0.0);
                st.q_field_acc.fill(0.0);
            } else {
                st.q_field_acc.clear();
            }
            st.last_q_field = None;
        }
    }

    pub fn finish_step_call(&mut self, n_steps: u64) {
        for st in self.objects.values_mut() {
            st.last_q = if n_steps > 0 { (st.sq / (n_steps as f64)) as f32 } else { 0.0 };
            if let Some(ref g) = st.tw_field {
                let inv = if n_steps > 0 { 1.0 / (n_steps as f64) } else { 0.0 };
                let bins: Vec<f32> = if st.q_field_acc.len() == g.len() {
                    st.q_field_acc.iter().map(|&q| (q * inv) as f32).collect()
                } else {
                    vec![0.0_f32; g.len()]
                };
                st.last_q_field = Some((g.dims(), bins));
            } else {
                st.last_q_field = None;
            }
            if n_steps > 0 {
                st.twall = st.twall1;
            }
        }
    }

    pub fn last_q(&self, id: u16) -> f32 {
        self.objects.get(&id).map_or(0.0, |st| st.last_q)
    }

    pub fn total_hmv(&self) -> f64 {
        self.objects.values().map(|st| st.hmv).sum()
    }
}

/// Evaluates the linear temperature ramp across the `n` steps of the current `STEP` call:
/// `T(s) = twall + (twall1 - twall) * (s + 0.5) / max(n, 1)`.
#[inline]
pub fn shell_ramp_temperature(twall: f32, twall1: f32, step_idx: u64, total_steps: u64) -> f32 {
    let denom = total_steps.max(1) as f64;
    let frac = ((step_idx as f64) + 0.5) / denom;
    (twall as f64 + ((twall1 as f64) - (twall as f64)) * frac) as f32
}

/// Folds the GPU per-cell `(sum, compensation)` Kahan accumulator buffer (`2 * ns` floats) into a
/// double-precision heat total.
pub fn kahan_fold_pairs(acc_pairs: &[f32]) -> f64 {
    let mut total = 0.0_f64;
    for pair in acc_pairs.chunks_exact(2) {
        total += (pair[0] as f64) - (pair[1] as f64);
    }
    total
}

/// Folds the GPU per-cell Kahan accumulator buffer (`2 * ns` floats) into both the total heat
/// sum and the conservative per-bin `q_field_acc` accumulator for a `TWALL_FIELD` object.
///
/// Guarantees `sum(delta q_field_acc) == return_value` identically.
pub fn fold_shell_pairs_into_field(
    acc_pairs: &[f32],
    global_shell_cells: &[u32],
    dom_nx: u32,
    dom_ny: u32,
    grid: &TwallFieldGrid,
    q_field_acc: &mut [f64],
) -> f64 {
    let mut total = 0.0_f64;
    for (pair, &cell) in acc_pairs.chunks_exact(2).zip(global_shell_cells.iter()) {
        let dq = (pair[0] as f64) - (pair[1] as f64);
        total += dq;
        let (x, y, z) = coords(cell, dom_nx, dom_ny);
        let bin = grid.nearest_bin([x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5]);
        if let Some(slot) = q_field_acc.get_mut(bin) {
            *slot += dq;
        }
    }
    total
}

/// Finds all unique fluid cells in the 6-neighborhood of `obj_cells` (`is_fluid_or_moving` and not
/// already `CELL_TEMP_FIXED`), wrapping across periodic boundaries. Used both for `TWALL` shells and
/// `QWALL` adjacent heat cells.
pub fn find_object_shell_cells(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    obj_cells: &[u32],
    flags: &[u32],
) -> Vec<u32> {
    let dim = if nz == 1 { 2 } else { 3 };
    const OFFSETS: [[i64; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
    let mut seen = BTreeSet::new();
    for &n in obj_cells {
        let (x, y, z) = coords(n, nx, ny);
        for &[ox, oy, oz] in &OFFSETS[..2 * dim] {
            if let Some(nb) = cell_at(faces, nx, ny, nz, x as i64 + ox, y as i64 + oy, z as i64 + oz) {
                let f = flags[nb as usize];
                if is_fluid_or_moving(f) && (f & CELL_TEMP_FIXED) == 0 {
                    seen.insert(nb);
                }
            }
        }
    }
    seen.into_iter().collect()
}

/// Marks `shell_cells` as `CELL_TEMP_FIXED` in host `flags` and sets `temp[j] = twall` (`make_shell`).
pub fn apply_shell_to_host(shell_cells: &[u32], twall: f32, flags: &mut [u32], temp: &mut [f32]) {
    for &j in shell_cells {
        let ju = j as usize;
        flags[ju] |= CELL_TEMP_FIXED;
        temp[ju] = twall;
    }
}

/// Marks `shell_cells` as `CELL_TEMP_FIXED` in host `flags` and assigns per-cell `shell_tw[k]`.
pub fn apply_shell_field_to_host(shell_cells: &[u32], shell_tw: &[f32], flags: &mut [u32], temp: &mut [f32]) {
    for (&j, &tw) in shell_cells.iter().zip(shell_tw.iter()) {
        let ju = j as usize;
        flags[ju] |= CELL_TEMP_FIXED;
        temp[ju] = tw;
    }
}

/// Clears `CELL_TEMP_FIXED` on `shell_cells` (`release_shell`, preserving `temp`).
pub fn clear_shell_on_host(shell_cells: &[u32], flags: &mut [u32]) {
    for &j in shell_cells {
        flags[j as usize] &= !CELL_TEMP_FIXED;
    }
}

/// Computes `HEAT` ($\sum (T - 1)$ over fluid / non-`CELL_SOLID`, non-`CELL_EQUIL` cells) and `TRANGE`
/// (`min(T)`, `max(T)` over all non-solid cells).
pub fn compute_heat_and_trange(
    flags: &[u32],
    temp: &[f32],
    want_heat: bool,
    want_trange: bool,
) -> (Option<f64>, Option<(f64, f64)>) {
    if !want_heat && !want_trange {
        return (None, None);
    }
    let mut th = 0.0_f64;
    let mut tmin = 1.0_f64;
    let mut tmax = 1.0_f64;
    let mut any_t = false;

    for (&fl, &t_val) in flags.iter().zip(temp.iter()) {
        let bo = fl & MASK_BOUNDARY;
        if bo == CELL_SOLID {
            continue;
        }
        let ti = t_val as f64;
        if ti.is_nan() {
            th = ti;
            tmin = ti;
            tmax = ti;
            any_t = true;
            break;
        }
        if !any_t {
            tmin = ti;
            tmax = ti;
            any_t = true;
        } else {
            if ti < tmin {
                tmin = ti;
            }
            if ti > tmax {
                tmax = ti;
            }
        }
        if bo != CELL_EQUIL {
            th += ti - 1.0;
        }
    }

    (want_heat.then_some(th), (want_trange && any_t).then_some((tmin, tmax)))
}

/// Computes the per-cell excess thermal pool settlement targets `eh` for `move_object` in thermal
/// mode, reconciling excess thermal pool (`\sum \tilde{g}_i`) across re-voxelization.
///
/// Covering or uncovering cells targets zero net excess heat change, while excess block moving-wall
/// heat `*hmv` is taken back so the block + move strictly conserve total excess thermal energy.
pub fn reconcile_moving_heat_errors(
    hmv: &mut f64,
    tb: &[f32],
    covered_mask: &[bool],
    refill_k: &[usize],
    refill_t: &[f32],
) -> Vec<f64> {
    let nb = tb.len();
    let mut eh = vec![0.0_f64; nb];
    let want = *hmv;
    let mut have = 0.0_f64;
    let mut nev = 0_u64;

    for k in 0..nb {
        if covered_mask[k] {
            let v = tb[k] as f64;
            eh[k] = v;
            have += v;
            nev += 1;
        }
    }
    for (&k, &t_ref) in refill_k.iter().zip(refill_t.iter()) {
        let v = (t_ref as f64) - 1.0;
        eh[k] = -v;
        have -= v;
        nev += 1;
    }

    if nev > 0 {
        let residual = (want - have) / (nev as f64);
        for k in 0..nb {
            if covered_mask[k] {
                eh[k] += residual;
            }
        }
        for &k in refill_k {
            eh[k] += residual;
        }
        *hmv = 0.0;
    }

    eh
}

/// Computes adjusted thermal pool `tp = sum(raw_tpool) - sum(o.hmv)` for `BUDGET`.
pub fn budget_thermal_pool_adjusted(raw_tpool: &[f32], thermal: &ThermalState) -> f64 {
    let sum: f64 = raw_tpool.iter().map(|&v| v as f64).sum();
    sum - thermal.total_hmv()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twall_parse_and_ramp_midpoint() {
        assert!(TwallCommand::parse(&["TWALL", "0", "1.5"], false).is_err());

        let off_v1 = TwallCommand::parse(&["TWALL", "2", "-1"], true).unwrap();
        assert!(!off_v1.enable);
        assert_eq!(off_v1.id, 2);

        let off_v2 = TwallCommand::parse(&["TWALL", "2", "off"], true).unwrap();
        assert!(!off_v2.enable);

        // Ramp with negative endpoint is active.
        let ramp = TwallCommand::parse(&["TWALL", "1", "-0.5", "2.5"], true).unwrap();
        assert!(ramp.enable);
        assert!((ramp.t_start - (-0.5)).abs() < 1e-6);
        assert!((ramp.t_end - 2.5).abs() < 1e-6);

        let t0 = shell_ramp_temperature(1.0, 3.0, 0, 4);
        let t3 = shell_ramp_temperature(1.0, 3.0, 3, 4);
        assert!((t0 - 1.25).abs() < 1e-6);
        assert!((t3 - 2.75).abs() < 1e-6);
    }

    #[test]
    fn kahan_fold_and_moving_heat_conservation() {
        let folded = kahan_fold_pairs(&[1.0_f32, -1e-7_f32, 2.0_f32, 1e-7_f32]);
        assert!((folded - 3.0).abs() < 1e-9);

        let mut hmv = 0.75_f64;
        let tb = [1.4_f32, 1.2_f32, 0.9_f32];
        let covered = [true, false, false];
        let refill_k = [2_usize];
        let refill_t = [1.1_f32];
        let eh = reconcile_moving_heat_errors(&mut hmv, &tb, &covered, &refill_k, &refill_t);
        // Net covered - refill = 1 - 1 = 0, plus original hmv = 0.75 => sum(eh) == 0.75.
        let sum_eh: f64 = eh.iter().sum();
        assert!((sum_eh - 0.75).abs() < 1e-12);
        assert_eq!(hmv, 0.0);
    }

    #[test]
    fn heat_and_trange_skip_solids_and_farfield_for_heat() {
        let flags = [0, CELL_SOLID, CELL_EQUIL | CELL_TEMP_FIXED, CELL_TEMP_FIXED];
        let temp = [1.5, 99.0, 2.5, 0.75];
        let (heat, trange) = compute_heat_and_trange(&flags, &temp, true, true);
        // HEAT excludes CELL_SOLID (idx 1) and CELL_EQUIL (idx 2): (1.5-1) + (0.75-1) = 0.25.
        assert!((heat.unwrap() - 0.25).abs() < 1e-12);
        // TRANGE excludes CELL_SOLID only: min 0.75, max 2.5.
        assert_eq!(trange, Some((0.75, 2.5)));
    }

    #[test]
    fn twall_field_interpolation_and_conservative_flux_binning() {
        let grid = TwallFieldGrid {
            nx: 2,
            ny: 1,
            nz: 1,
            origin: [0.0, 0.0, 0.0],
            dx: 2.0,
            values: vec![1.0, 2.0],
        };
        // Cell centers of bin 0 and bin 1 are at x = 1.0 and x = 3.0.
        assert!((grid.sample([1.0, 0.5, 0.5]) - 1.0).abs() < 1e-6);
        assert!((grid.sample([3.0, 0.5, 0.5]) - 2.0).abs() < 1e-6);
        assert!((grid.sample([2.0, 0.5, 0.5]) - 1.5).abs() < 1e-6);

        let shell_cells = [0_u32, 1, 2, 3]; // x = 0..4 at y = 0, z = 0
        let pairs = [0.2_f32, 0.0, 0.3, 0.0, 0.5, 0.0, 0.7, 0.0];
        let mut bins = vec![0.0_f64; 2];
        let tot = fold_shell_pairs_into_field(&pairs, &shell_cells, 4, 1, &grid, &mut bins);
        assert!((tot - 1.7).abs() < 1e-6);
        assert!((bins[0] - 0.5).abs() < 1e-6);
        assert!((bins[1] - 1.2).abs() < 1e-6);
        assert!(((bins[0] + bins[1]) - tot).abs() < 1e-12);
    }
}
