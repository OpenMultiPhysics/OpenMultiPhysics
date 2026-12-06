//! Host thermal orchestration (`TWALL`, `HEAT`, `TRANGE`, moving-wall thermal reconciliation,
//! and object shell discovery) matching `omp/cfd/omp_fluidx3d.cpp` and `docs/design/lbm_engine.md` §6.3.

use std::collections::{BTreeMap, BTreeSet};

use crate::flags::{TYPE_BO, TYPE_E, TYPE_S, TYPE_T, is_fluid_or_ms};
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
    /// Parses `TWALL id T [T1]` or `TWALL id off` (`omp/cfd/omp_fluidx3d.cpp:2386-2396`).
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
        let id_i = tokens[1]
            .parse::<i64>()
            .map_err(|_| format!("TWALL: bad object id {}", tokens[1]))?;
        if !(0..=255).contains(&id_i) {
            return Err("TWALL: id must be 0 ... 255".to_string());
        }

        let enable = if tokens[2] == "off" {
            false
        } else {
            let t0 = tokens[2]
                .parse::<f32>()
                .map_err(|_| format!("TWALL: bad temperature {}", tokens[2]))?;
            !(tokens.len() == 3 && t0 < 0.0)
        };

        let t_start = if enable {
            tokens[2]
                .parse::<f32>()
                .map_err(|_| format!("TWALL: bad temperature {}", tokens[2]))?
        } else {
            1.0
        };
        let t_end = if enable && tokens.len() == 4 {
            tokens[3]
                .parse::<f32>()
                .map_err(|_| format!("TWALL: bad temperature {}", tokens[3]))?
        } else {
            t_start
        };

        if !t_start.is_finite() || !t_end.is_finite() {
            return Err("TWALL: the temperatures must be finite".to_string());
        }

        Ok(Self {
            id: id_i as u16,
            enable,
            t_start,
            t_end,
        })
    }
}

/// Per-object thermal shell and moving-wall thermal reconciliation state.
#[derive(Clone, Debug)]
pub struct ObjectThermalState {
    pub tw_on: bool,
    pub twall: f32,
    pub twall1: f32,
    pub shell_cells: Vec<u32>,
    pub shell_dirty: bool,
    /// Heat accumulated by the shell during the current `STEP` call (lattice `T * cell_vol`).
    pub sq: f64,
    /// Excess heat injected by the moving-wall thermal bounce-back term beyond `T0 = 1`
    /// in the current re-voxelization block (`omp_moving_heat`, reconciled in `move_object`).
    pub hmv: f64,
    /// Mean heat flux per step emitted on `@@OMP F <id> ... <q>`.
    pub last_q: f32,
}

impl Default for ObjectThermalState {
    fn default() -> Self {
        Self {
            tw_on: false,
            twall: 1.0,
            twall1: 1.0,
            shell_cells: Vec::new(),
            shell_dirty: true,
            sq: 0.0,
            hmv: 0.0,
            last_q: 0.0,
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
        self.objects
            .iter()
            .filter_map(|(&id, st)| st.tw_on.then_some(id))
            .collect()
    }

    pub fn any_active_shell(&self) -> bool {
        self.objects
            .values()
            .any(|st| st.tw_on && !st.shell_cells.is_empty())
    }

    pub fn begin_step_call(&mut self) {
        for st in self.objects.values_mut() {
            st.sq = 0.0;
        }
    }

    pub fn finish_step_call(&mut self, n_steps: u64) {
        for st in self.objects.values_mut() {
            st.last_q = if n_steps > 0 {
                (st.sq / (n_steps as f64)) as f32
            } else {
                0.0
            };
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

/// Evaluates the midpoint-ramped `TWALL` shell temperature before LBM step `s` of a `STEP n` call
/// (`omp/cfd/omp_fluidx3d.cpp:711`): `T(s) = twall + (twall1 - twall) * (s + 0.5) / max(n, 1)`.
#[inline]
pub fn shell_ramp_temperature(twall: f32, twall1: f32, step_idx: u64, total_steps: u64) -> f32 {
    let denom = total_steps.max(1) as f64;
    let frac = ((step_idx as f64) + 0.5) / denom;
    (twall as f64 + ((twall1 as f64) - (twall as f64)) * frac) as f32
}

/// Folds the GPU per-cell `(sum, compensation)` Kahan accumulator buffer (`2 * ns` floats) into a
/// double-precision heat total (`omp/cfd/omp_fluidx3d.cpp:683`).
pub fn kahan_fold_pairs(acc_pairs: &[f32]) -> f64 {
    let mut total = 0.0_f64;
    for pair in acc_pairs.chunks_exact(2) {
        total += (pair[0] as f64) - (pair[1] as f64);
    }
    total
}

/// Finds all unique fluid cells in the 6-neighborhood of `obj_cells` (`is_fluid_or_ms` and not
/// already `TYPE_T`), wrapping across periodic boundaries (`omp/cfd/omp_fluidx3d.cpp:747-755`,
/// `1605-1622`). Used both for `TWALL` shells and `QWALL` adjacent heat cells.
pub fn find_object_shell_cells(
    faces: &[FaceConfig; 6],
    nx: u32,
    ny: u32,
    nz: u32,
    obj_cells: &[u32],
    flags: &[u32],
) -> Vec<u32> {
    let dim = if nz == 1 { 2 } else { 3 };
    const OFFSETS: [[i64; 3]; 6] = [
        [-1, 0, 0],
        [1, 0, 0],
        [0, -1, 0],
        [0, 1, 0],
        [0, 0, -1],
        [0, 0, 1],
    ];
    let mut seen = BTreeSet::new();
    for &n in obj_cells {
        let (x, y, z) = coords(n, nx, ny);
        for &[ox, oy, oz] in &OFFSETS[..2 * dim] {
            if let Some(nb) = cell_at(
                faces,
                nx,
                ny,
                nz,
                x as i64 + ox,
                y as i64 + oy,
                z as i64 + oz,
            ) {
                let f = flags[nb as usize];
                if is_fluid_or_ms(f) && (f & TYPE_T) == 0 {
                    seen.insert(nb);
                }
            }
        }
    }
    seen.into_iter().collect()
}

/// Marks `shell_cells` as `TYPE_T` in host `flags` and sets `temp[j] = twall` (`make_shell`).
pub fn apply_shell_to_host(shell_cells: &[u32], twall: f32, flags: &mut [u32], temp: &mut [f32]) {
    for &j in shell_cells {
        let ju = j as usize;
        flags[ju] |= TYPE_T;
        temp[ju] = twall;
    }
}

/// Clears `TYPE_T` on `shell_cells` (`release_shell`, preserving `temp`).
pub fn clear_shell_on_host(shell_cells: &[u32], flags: &mut [u32]) {
    for &j in shell_cells {
        flags[j as usize] &= !TYPE_T;
    }
}

/// Computes `HEAT` (`sum(T - 1)` over fluid / non-`TYPE_S`, non-`TYPE_E` cells) and `TRANGE`
/// (`min(T)`, `max(T)` over all non-solid cells) matching `omp/cfd/omp_fluidx3d.cpp:3061-3075`.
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
        let bo = fl & TYPE_BO;
        if bo == TYPE_S {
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
        if bo != TYPE_E {
            th += ti - 1.0;
        }
    }

    (
        want_heat.then_some(th),
        (want_trange && any_t).then_some((tmin, tmax)),
    )
}

/// Computes the per-cell thermal pool settlement targets `eh` for `move_object` in thermal mode
/// (`omp/cfd/omp_fluidx3d.cpp:1336-1346`).
///
/// Covered fluid cells (`covered_mask[k] == true`) target baseline heat `1.0`, newly uncovered
/// refilled cells target `-1.0`, and excess block moving-wall heat `*hmv` is taken back so the
/// block + move change the heat pool solely by the integer solid-cell difference (`T_ref = 1`).
pub fn reconcile_moving_heat_errors(
    hmv: &mut f64,
    tb: &[f32],
    covered_mask: &[bool],
    refill_k: &[usize],
    refill_t: &[f32],
) -> Vec<f64> {
    let nb = tb.len();
    let mut eh = vec![0.0_f64; nb];
    let mut want = *hmv;
    let mut have = 0.0_f64;
    let mut nev = 0_u64;

    for k in 0..nb {
        if covered_mask[k] {
            let v = tb[k] as f64;
            eh[k] = v;
            want += 1.0;
            have += v;
            nev += 1;
        }
    }
    for (&k, &t_ref) in refill_k.iter().zip(refill_t.iter()) {
        let v = t_ref as f64;
        eh[k] = -v;
        want -= 1.0;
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

/// Computes adjusted thermal pool `tp = sum(raw_tpool) - sum(o.hmv)` for `BUDGET`
/// (`omp/cfd/omp_fluidx3d.cpp:2293-2296`).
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

        // Ramp with negative endpoint is active (`omp_fluidx3d.cpp:2393`).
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
        let flags = [0, TYPE_S, TYPE_E | TYPE_T, TYPE_T];
        let temp = [1.5, 99.0, 2.5, 0.75];
        let (heat, trange) = compute_heat_and_trange(&flags, &temp, true, true);
        // HEAT excludes TYPE_S (idx 1) and TYPE_E (idx 2): (1.5-1) + (0.75-1) = 0.25.
        assert!((heat.unwrap() - 0.25).abs() < 1e-12);
        // TRANGE excludes TYPE_S only: min 0.75, max 2.5.
        assert_eq!(trange, Some((0.75, 2.5)));
    }
}
