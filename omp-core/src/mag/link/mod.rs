//! Glue between the OpenMultiPhysics model map and the magnetics solvers (`mag_*` components).
//!
//! Covers all three magnetics tiers and all study types:
//! * **Tier 0 (`ReluctanceNetwork`):** Connected 0D reluctance islands (`mag_ground`, `mag_mmf`,
//!   `mag_reluctance`, `mag_core`, `mag_pm`, `mag_flux_probe`) with implicit Thevenin companion
//!   coupling into electrical MNA (`Circuit`), mechanical air-gap modulation + virtual-work forces
//!   on Chrono rigid bodies / shafts, and Steinmetz/Bertotti/Jiles–Atherton core losses to `thermal_net`.
//! * **Tier 1 (`Fem2dModel`, `AxiModel`, `SlidingModel`):** 2D planar $A_z$ and 2D axisymmetric
//!   $u = r A_\phi$ FE domains (`Tri3`/`Tri6`) from bound `GeometryAsset` or inline `regions` JSON,
//!   stranded/solid `mag_winding`, uniform/radial/Halbach `mag_magnet`, circular/linear sliding-band
//!   mortar coupling, Arkkio/MST/virtual-work forces/torques + nodal FE loads (`omp_nodes_ext_force`),
//!   spatial `mag_field_probe` signals, and `MagViz` + harmonic `FieldResult` outputs.
//! * **Tier 2 (`fem3d_scalar`, `fem3d_edge`):** 3D multi-region `Tet4`/`Tet10` domains dispatching
//!   between scalar potential ($\phi_m / \phi_r$ + `BiotSavartField`) and $H(\text{curl})$ $\mathbf{A}$–$V$
//!   edge elements with tree-cotree gauge and solenoidal coil currents, exporting `Mag3dViz` and
//!   harmonic `FieldResult`.
//!
//! All quantities use SI units: $\mathbf{B}$ [T], $\mathbf{H}$ [A/m], $\Phi$ [Wb], $\Psi$ [Wb],
//! $\mathcal{F}$ [A·turns], $\mathcal{R}$ [1/H], $\sigma$ [S/m], energy [J], power [W], force [N],
//! torque [N·m], temperatures in K internally (converted to °C for magnetic material laws).

mod build;
mod lut_bake;
mod morph;
mod step;
mod summary;
mod validate;
mod viz;

pub use build::build;
pub use lut_bake::{BakedMotorLut, bake_sliding_motor_lut};
pub use summary::{
    MagCaseFieldSummary, MagDomainFieldSummary, MagMagnetSummary, MagMotionSummary, MagProbeSummary,
    MagRegionFieldStats, MagSpectrumPeak, MagWindingSummary, run_freq, summarize_case_result,
};
pub use validate::validate;

use super::axi::{AxiModel, AxiSolution};
use super::fem2d::{Fem2dModel, Fem2dSolution};
use super::fem3d_edge::{EdgeDirichletBc, EdgeGauge, EdgeRegionSpec, EdgeStaticCache, EdgeTransientSolver};
use super::fem3d_scalar::{ScalarDirichletBc, ScalarFormulation, ScalarRegionSpec, ScalarResult, ScalarStaticCache};
use super::force::EmLoad;
use super::gauge::EdgeMesh;
use super::materials::{MagMaterial, PmSpec};
use super::reluctance::{ReluctanceNetwork, ReluctanceSolution};
use super::sliding::{MultiSlidingModel2D, SlidingModel2D};
use super::viz::{CoreBhViz, Mag3dFrame, MagFrame, MagNetLayout, MagRegionKind, ReluctanceFrameViz};
use crate::fe::{Feature, Mesh};
use crate::model::FnSpec;
use crate::scene::NodeSet;
use std::collections::HashMap;
use std::sync::Arc;

const K0: f64 = 273.15;

/// Electrical circuit port created by `circuit::link::build` for each `mag_mmf` / `mag_winding`
/// wired to `Domain::Electric`.
///
/// Represents the Thevenin branch $V_p - V_n = R_{\text{th}}\, i + V_{\text{hist}}$ via a
/// series resistor `r_elem` (`p -> mid`) and voltage source `v_elem` (`mid -> n`).
#[derive(Clone, Debug)]
pub struct MagCircuitPort {
    pub comp_id: u32,
    pub comp_name: String,
    pub r_elem: usize,
    pub v_elem: usize,
    pub p: usize,
    pub n: usize,
}

/// Thermal energy accumulator and temperature feedback hook for `Domain::Heat` coupling.
///
/// Matches `omp/src/circuit/thermal.rs` / `thermal_net.rs`:
/// * Accumulates electromagnetic losses (`loss_j` [J]) over each step,
/// * Feeds mean power $P = \Delta E / \Delta t$ into the attached `thermal_net` external node
///   (with energy-debt bookkeeping so staggered exchanges conserve energy),
/// * Receives updated temperatures via [`MagHeatHook::set_temp_k`].
#[derive(Clone, Debug)]
pub struct MagHeatHook {
    pub comp_id: u32,
    pub comp_name: String,
    pub ext_idx: Option<usize>,
    /// Accumulated electromagnetic loss energy over the current step [J].
    pub loss_j: f64,
    /// Last instantaneous loss power [W].
    pub power_w: f64,
    /// Present temperature [K].
    pub temp_k: f64,
    /// Peak temperature observed [K].
    pub t_max_k: f64,
    /// Running energy debt settled against `thermal_net` [J].
    debt_j: f64,
    last_q_sent: f64,
    last_dt: f64,
}

impl MagHeatHook {
    pub fn new(comp_id: u32, comp_name: String, ext_idx: Option<usize>, t0_k: f64) -> Self {
        Self {
            comp_id,
            comp_name,
            ext_idx,
            loss_j: 0.0,
            power_w: 0.0,
            temp_k: t0_k,
            t_max_k: t0_k,
            debt_j: 0.0,
            last_q_sent: 0.0,
            last_dt: 0.0,
        }
    }

    pub fn add_loss_power(&mut self, power_w: f64, dt: f64) {
        self.power_w = power_w.max(0.0);
        if dt > 0.0 {
            self.loss_j += self.power_w * dt;
        }
    }

    pub fn take_loss_j(&mut self) -> f64 {
        std::mem::take(&mut self.loss_j)
    }

    pub fn set_temp_k(&mut self, t_k: f64) {
        if t_k.is_finite() && t_k > 0.0 {
            self.temp_k = t_k;
            self.t_max_k = self.t_max_k.max(t_k);
        }
    }

    pub fn temp_c(&self) -> f64 {
        self.temp_k - K0
    }
}

/// Inline JSON region specification for multi-region 2D/Axi/3D FE domains when no `GeometryAsset`
/// is bound (or to supply material overrides by region name/id).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MagInlineRegion {
    #[serde(default)]
    pub id: Option<u32>,
    pub name: String,
    #[serde(default = "default_air_name")]
    pub material: String,
    #[serde(default)]
    pub features: Vec<Feature>,
    #[serde(default)]
    pub sigma: Option<f64>,
    #[serde(default)]
    pub j_src: Option<f64>,
    #[serde(default)]
    pub pm_dir: Option<[f64; 3]>,
    #[serde(default)]
    pub bh_points: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    pub use_total_potential: Option<bool>,
}

fn default_air_name() -> String {
    "Air".into()
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
enum RegionsJsonInput {
    List(Vec<MagInlineRegion>),
    Obj { regions: Vec<MagInlineRegion> },
}

/// Exported flux-linkage, torque, and component-resolved loss look-up tables
/// $\Psi_d(i_d, i_q, \theta)$, $\Psi_q(i_d, i_q, \theta)$, $T_e(i_d, i_q, \theta)$, and
/// $(P_{\text{stator,core}}, P_{\text{rotor}}, P_{\text{winding,AC}})(i_d, i_q)$
/// for coupling Tier 1 FEA characterization into `el_pmsm` / `el_srm` / `el_bldc` drive simulations.
///
/// Units (SI):
/// * `angles_rad`: mechanical rotor angle $\theta_m$ [rad]
/// * `id_grid`, `iq_grid`: amplitude-invariant Park currents $(i_d, i_q)$ [A]
/// * `psi_d`, `psi_q`: amplitude-invariant flux linkages $(\psi_d, \psi_q)$ [Wb], indexed `[id][iq][theta]`
/// * `torque`: electromagnetic torque $T_e$ [N·m], indexed `[id][iq][theta]`
/// * `stator_core_loss_w`, `rotor_loss_w`, `winding_ac_loss_w`: component losses [W] at `loss_ref_speed_rad_s`, indexed `[id][iq]`
/// * `loss_ref_speed_rad_s`: reference mechanical speed $\omega_{\text{ref}}$ [rad/s] (0 = unscaled)
/// * `core_loss_speed_exp`: Steinmetz speed exponent $\alpha$ for stator core loss scaling $(|\omega_m|/\omega_{\text{ref}})^\alpha$ (default 1.6)
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MachineLut {
    #[serde(default)]
    pub domain: String,
    pub pole_pairs: i32,
    pub angles_rad: Vec<f64>,
    pub id_grid: Vec<f64>,
    pub iq_grid: Vec<f64>,
    pub psi_d: Vec<Vec<Vec<f64>>>,
    pub psi_q: Vec<Vec<Vec<f64>>>,
    pub torque: Vec<Vec<Vec<f64>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stator_core_loss_w: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rotor_loss_w: Vec<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub winding_ac_loss_w: Vec<Vec<f64>>,
    #[serde(default)]
    pub loss_ref_speed_rad_s: f64,
    #[serde(default = "default_core_loss_speed_exp")]
    pub core_loss_speed_exp: f64,
}

fn default_core_loss_speed_exp() -> f64 {
    1.6
}

/// Interpolated flux linkage, incremental inductance tensor, and torque from a [`MachineLut`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MachineLutSample {
    /// Flux linkage $[\psi_d, \psi_q]$ [Wb].
    pub psi: [f64; 2],
    /// Incremental inductance Jacobian $L_{\text{diff}} = \partial(\psi_d, \psi_q)/\partial(i_d, i_q)$ [H].
    pub l_diff: [[f64; 2]; 2],
    /// Electromagnetic torque $T_e$ [N·m].
    pub torque: f64,
}

/// Component-resolved non-DC losses [W] interpolated from a [`MachineLut`].
#[derive(Clone, Copy, Debug, Default)]
pub struct MachineLutLosses {
    pub stator_core_w: f64,
    pub rotor_w: f64,
    pub winding_ac_w: f64,
}

impl MachineLut {
    /// Parses a `MachineLut` from either an inline JSON payload or a JSON file path on disk,
    /// validating grid monotonicity and array dimensions.
    pub fn load_spec(inline_json: &str, file_path: &str) -> Result<Self, String> {
        let raw = if !inline_json.trim().is_empty() {
            inline_json.trim().to_string()
        } else if !file_path.trim().is_empty() {
            let p = file_path.trim();
            std::fs::read_to_string(p).map_err(|e| format!("failed to read MachineLut file '{p}': {e}"))?
        } else {
            return Err("empty MachineLut specification".into());
        };
        let lut: Self = serde_json::from_str(&raw).map_err(|e| format!("invalid MachineLut JSON: {e}"))?;
        lut.validate()?;
        Ok(lut)
    }

    /// Validates monotonicity and shape consistency of all look-up grids.
    pub fn validate(&self) -> Result<(), String> {
        if self.pole_pairs < 1 {
            return Err(format!("MachineLut pole_pairs must be >= 1 (got {})", self.pole_pairs));
        }
        let nd = self.id_grid.len();
        let nq = self.iq_grid.len();
        let nt = self.angles_rad.len();
        if nd < 2 || nq < 2 || nt < 1 {
            return Err(format!(
                "MachineLut requires id_grid.len() >= 2, iq_grid.len() >= 2, angles_rad.len() >= 1 (got {nd} × {nq} × {nt})"
            ));
        }
        for (name, g) in [("id_grid", &self.id_grid), ("iq_grid", &self.iq_grid), ("angles_rad", &self.angles_rad)] {
            if g.iter().any(|x| !x.is_finite()) {
                return Err(format!("MachineLut {name} contains non-finite values"));
            }
            for w in g.windows(2) {
                if w[1] <= w[0] {
                    return Err(format!("MachineLut {name} must be strictly increasing ({} >= {})", w[0], w[1]));
                }
            }
        }
        let check_3d = |name: &str, arr: &[Vec<Vec<f64>>]| -> Result<(), String> {
            if arr.len() != nd {
                return Err(format!("MachineLut {name} outer len {} != id_grid len {nd}", arr.len()));
            }
            for (i, row) in arr.iter().enumerate() {
                if row.len() != nq {
                    return Err(format!("MachineLut {name}[{i}] len {} != iq_grid len {nq}", row.len()));
                }
                for (j, col) in row.iter().enumerate() {
                    if col.len() != nt {
                        return Err(format!("MachineLut {name}[{i}][{j}] len {} != angles_rad len {nt}", col.len()));
                    }
                    if col.iter().any(|x| !x.is_finite()) {
                        return Err(format!("MachineLut {name}[{i}][{j}] contains non-finite values"));
                    }
                }
            }
            Ok(())
        };
        check_3d("psi_d", &self.psi_d)?;
        check_3d("psi_q", &self.psi_q)?;
        if !self.torque.is_empty() {
            check_3d("torque", &self.torque)?;
        }
        let check_2d = |name: &str, arr: &[Vec<f64>]| -> Result<(), String> {
            if arr.is_empty() {
                return Ok(());
            }
            if arr.len() != nd {
                return Err(format!("MachineLut {name} outer len {} != id_grid len {nd}", arr.len()));
            }
            for (i, row) in arr.iter().enumerate() {
                if row.len() != nq {
                    return Err(format!("MachineLut {name}[{i}] len {} != iq_grid len {nq}", row.len()));
                }
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(format!("MachineLut {name}[{i}] contains non-finite values"));
                }
            }
            Ok(())
        };
        check_2d("stator_core_loss_w", &self.stator_core_loss_w)?;
        check_2d("rotor_loss_w", &self.rotor_loss_w)?;
        check_2d("winding_ac_loss_w", &self.winding_ac_loss_w)?;
        Ok(())
    }

    /// True if the look-up table provides a non-empty, non-identically-zero torque map.
    pub fn has_torque_map(&self) -> bool {
        !self.torque.is_empty() && self.torque.iter().any(|r| r.iter().any(|c| c.iter().any(|&v| v.abs() > 1e-15)))
    }

    /// Locates the bracketing cell `(idx, frac)` on a strictly increasing 1D grid, clamped to bounds.
    fn bracket(grid: &[f64], x: f64) -> (usize, f64, f64) {
        let n = grid.len();
        if n <= 1 {
            return (0, 0.0, 1.0);
        }
        if x <= grid[0] {
            return (0, 0.0, (grid[1] - grid[0]).max(1e-18));
        }
        if x >= grid[n - 1] {
            return (n - 2, 1.0, (grid[n - 1] - grid[n - 2]).max(1e-18));
        }
        let pos = grid.partition_point(|&g| g <= x).saturating_sub(1).min(n - 2);
        let dx = (grid[pos + 1] - grid[pos]).max(1e-18);
        let u = ((x - grid[pos]) / dx).clamp(0.0, 1.0);
        (pos, u, dx)
    }

    /// Computes angle interpolation indices `(k0, k1, wt)` with periodic wrap across `angles_rad`.
    fn angle_weights(&self, theta_mech: f64) -> (usize, usize, f64) {
        let nt = self.angles_rad.len();
        if nt <= 1 {
            return (0, 0, 0.0);
        }
        let a0 = self.angles_rad[0];
        let span = self.angles_rad[nt - 1] - a0;
        if span <= 1e-15 {
            return (0, 0, 0.0);
        }
        let th_mod = a0 + (theta_mech - a0).rem_euclid(span);
        let (k0, wt, _) = Self::bracket(&self.angles_rad, th_mod);
        (k0, (k0 + 1).min(nt - 1), wt)
    }

    /// Interpolates a 3D table `[id][iq][theta]` bilinearly in `(id, iq)` and linearly in `theta`,
    /// returning `(value, d/d_id, d/d_iq)` at the clamped `(id*, iq*)`.
    fn interp_3d(
        &self,
        arr: &[Vec<Vec<f64>>],
        i0: usize,
        u: f64,
        di: f64,
        j0: usize,
        v: f64,
        dj: f64,
        k0: usize,
        k1: usize,
        wt: f64,
    ) -> (f64, f64, f64) {
        let at = |ii: usize, jj: usize| -> f64 {
            let a = arr[ii][jj][k0];
            if k0 == k1 { a } else { a + wt * (arr[ii][jj][k1] - a) }
        };
        let f00 = at(i0, j0);
        let f10 = at(i0 + 1, j0);
        let f01 = at(i0, j0 + 1);
        let f11 = at(i0 + 1, j0 + 1);
        let val = (1.0 - u) * (1.0 - v) * f00 + u * (1.0 - v) * f10 + (1.0 - u) * v * f01 + u * v * f11;
        let df_di = ((1.0 - v) * (f10 - f00) + v * (f11 - f01)) / di;
        let df_dj = ((1.0 - u) * (f01 - f00) + u * (f11 - f10)) / dj;
        (val, df_di, df_dj)
    }

    /// Bilinear interpolation of a 2D `[id][iq]` loss map (clamped to bounds, non-negative).
    fn interp_2d(&self, arr: &[Vec<f64>], id: f64, iq: f64) -> f64 {
        if arr.is_empty() {
            return 0.0;
        }
        let (i0, u, _) = Self::bracket(&self.id_grid, id);
        let (j0, v, _) = Self::bracket(&self.iq_grid, iq);
        let f00 = arr[i0][j0];
        let f10 = arr[i0 + 1][j0];
        let f01 = arr[i0][j0 + 1];
        let f11 = arr[i0 + 1][j0 + 1];
        ((1.0 - u) * (1.0 - v) * f00 + u * (1.0 - v) * f10 + (1.0 - u) * v * f01 + u * v * f11).max(0.0)
    }

    /// Evaluates flux linkages $(\psi_d, \psi_q)$, regularized incremental inductance Jacobian
    /// $L_{\text{diff}} = \partial\boldsymbol{\psi}/\partial\mathbf{i}$, and torque $T_e$ at
    /// $(i_d, i_q, \theta_m)$, using tangent linear extrapolation outside the table bounds so
    /// current inversion stays well-conditioned.
    pub fn eval(&self, id: f64, iq: f64, theta_mech: f64) -> MachineLutSample {
        let id_c = id.clamp(self.id_grid[0], *self.id_grid.last().unwrap());
        let iq_c = iq.clamp(self.iq_grid[0], *self.iq_grid.last().unwrap());
        let (i0, u, di) = Self::bracket(&self.id_grid, id_c);
        let (j0, v, dj) = Self::bracket(&self.iq_grid, iq_c);
        let (k0, k1, wt) = self.angle_weights(theta_mech);

        let (pd_c, mut ldd, mut ldq) = self.interp_3d(&self.psi_d, i0, u, di, j0, v, dj, k0, k1, wt);
        let (pq_c, mut lqd, mut lqq) = self.interp_3d(&self.psi_q, i0, u, di, j0, v, dj, k0, k1, wt);

        // Enforce positive-definite incremental inductance so flux inversion is monotone & invertible
        const L_MIN: f64 = 1e-7;
        ldd = ldd.max(L_MIN);
        lqq = lqq.max(L_MIN);
        let max_off = (0.95 * ldd * lqq).sqrt();
        if (ldq * lqd).abs() > max_off * max_off {
            let s = max_off / (ldq * lqd).abs().sqrt().max(1e-30);
            ldq *= s;
            lqd *= s;
        }
        let did = id - id_c;
        let diq = iq - iq_c;
        let psi_d = pd_c + ldd * did + ldq * diq;
        let psi_q = pq_c + lqd * did + lqq * diq;

        let pp = self.pole_pairs.max(1) as f64;
        let torque = if self.has_torque_map() {
            let (t_c, _, _) = self.interp_3d(&self.torque, i0, u, di, j0, v, dj, k0, k1, wt);
            if did == 0.0 && diq == 0.0 {
                t_c
            } else {
                // Smooth Maxwell-consistent extrapolation beyond table boundary
                t_c + 1.5 * pp * ((psi_d * iq - psi_q * id) - (pd_c * iq_c - pq_c * id_c))
            }
        } else {
            1.5 * pp * (psi_d * iq - psi_q * id)
        };

        MachineLutSample { psi: [psi_d, psi_q], l_diff: [[ldd, ldq], [lqd, lqq]], torque }
    }

    /// Inverts $\boldsymbol{\psi}(i_d, i_q, \theta_m) = \boldsymbol{\psi}_{\text{target}}$ via
    /// damped 2D Newton-Raphson, returning `(idq, L_diff)`.
    pub fn invert_flux(&self, psi_target: [f64; 2], theta_mech: f64, i_guess: [f64; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
        let mut cur = i_guess;
        let mut last_l = [[1e-3, 0.0], [0.0, 1e-3]];
        for _ in 0..16 {
            let s = self.eval(cur[0], cur[1], theta_mech);
            last_l = s.l_diff;
            let r0 = s.psi[0] - psi_target[0];
            let r1 = s.psi[1] - psi_target[1];
            let err = r0.hypot(r1);
            if err <= 1e-11 * (1.0 + psi_target[0].hypot(psi_target[1])) {
                break;
            }
            let [[a, b], [c, d]] = s.l_diff;
            let det = a * d - b * c;
            if det.abs() < 1e-30 {
                break;
            }
            let dd = -(d * r0 - b * r1) / det;
            let dq = -(-c * r0 + a * r1) / det;
            // Backtracking line search for robust convergence across sharp saturation knees
            let mut alpha = 1.0;
            for _ in 0..6 {
                let cand = [cur[0] + alpha * dd, cur[1] + alpha * dq];
                let sc = self.eval(cand[0], cand[1], theta_mech);
                let e_cand = (sc.psi[0] - psi_target[0]).hypot(sc.psi[1] - psi_target[1]);
                if e_cand <= err || alpha <= 0.0625 {
                    cur = cand;
                    last_l = sc.l_diff;
                    break;
                }
                alpha *= 0.5;
            }
        }
        (cur, last_l)
    }

    /// Evaluates component-resolved stator core, rotor eddy/iron, and AC winding losses [W]
    /// at operating point `(id, iq, omega_mech)`.
    pub fn eval_losses(&self, id: f64, iq: f64, omega_mech: f64) -> MachineLutLosses {
        let p_core0 = self.interp_2d(&self.stator_core_loss_w, id, iq);
        let p_rot0 = self.interp_2d(&self.rotor_loss_w, id, iq);
        let p_ac0 = self.interp_2d(&self.winding_ac_loss_w, id, iq);
        if self.loss_ref_speed_rad_s > 1e-9 {
            let ratio = omega_mech.abs() / self.loss_ref_speed_rad_s;
            let exp_c = if self.core_loss_speed_exp > 0.0 { self.core_loss_speed_exp } else { 1.6 };
            MachineLutLosses {
                stator_core_w: p_core0 * ratio.powf(exp_c),
                rotor_w: p_rot0 * ratio * ratio,
                winding_ac_w: p_ac0 * ratio * ratio,
            }
        } else {
            MachineLutLosses { stator_core_w: p_core0, rotor_w: p_rot0, winding_ac_w: p_ac0 }
        }
    }

    /// Zero-current nominal linear equivalent `(L_d0 [H], L_q0 [H], psi_f0 [Wb])` for
    /// controller gain sizing (`el_foc`) and initial flux-linkage setup.
    pub fn linear_equivalent(&self) -> (f64, f64, f64) {
        let s = self.eval(0.0, 0.0, 0.0);
        (s.l_diff[0][0].max(1e-6), s.l_diff[1][1].max(1e-6), s.psi[0])
    }
}

/// Read-only field summary returned by `MagRuntime::summary` (used by MCP `get_mag_field_summary`).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagFieldSummary {
    pub domains: Vec<MagDomainSummary>,
    pub total_stored_energy_j: f64,
    pub total_coenergy_j: f64,
    pub peak_b_t: f64,
    pub total_core_loss_w: f64,
    pub total_eddy_loss_w: f64,
    pub total_copper_loss_w: f64,
    pub min_demag_margin_pct: f64,
    pub demagnetized: bool,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagDomainSummary {
    pub comp: String,
    pub kind: String,
    pub stored_energy_j: f64,
    pub coenergy_j: f64,
    pub peak_b_t: f64,
    pub core_loss_w: f64,
    pub eddy_loss_w: f64,
    pub copper_loss_w: f64,
    pub forces_n: Vec<(String, [f64; 3])>,
    pub torques_nm: Vec<(String, [f64; 3])>,
    pub inductance_h: Vec<Vec<f64>>,
    pub min_demag_margin_pct: f64,
    pub demagnetized: bool,
}

// ===================================================================================================
// Internal Runtime State Structures
// ===================================================================================================

#[derive(Clone, Debug)]
enum MotionTarget {
    None,
    Shaft {
        sid: i32,
        item: i32,
        theta0: f64,
    },
    Body {
        bid: i32,
        pos0: [f64; 3],
        fns: [i32; 6],
    },
    #[allow(dead_code)]
    FePart {
        set: Arc<NodeSet>,
    },
}

#[derive(Clone, Debug)]
struct ReluctanceGapLink {
    branch_idx: usize,
    #[allow(dead_code)]
    comp_id: u32,
    comp_name: String,
    axis: [f64; 3],
    target: MotionTarget,
    /// Optional stator reaction target (`stator_body` or `stator_shaft`) receiving equal-and-opposite
    /// force/torque and supplying relative gap motion `(mover - stator)`.
    reaction: MotionTarget,
    last_disp: f64,
    last_force: f64,
    out_base: usize,
}

#[derive(Clone, Debug)]
struct MmfBinding {
    branch_idx: usize,
    #[allow(dead_code)]
    mmf_idx: usize,
    comp_id: u32,
    comp_name: String,
    imposed: bool,
    i_src: FnSpec,
    ac_mag: f64,
    ac_phase_deg: f64,
    elec_wired: bool,
    heat_idx: Option<usize>,
    out_base: usize,
}

#[derive(Clone, Debug)]
struct CoreBinding {
    branch_idx: usize,
    #[allow(dead_code)]
    comp_id: u32,
    comp_name: String,
    heat_idx: Option<usize>,
    viz_idx: usize,
    out_base: usize,
    t_hist: Vec<f64>,
    b_hist: Vec<f64>,
}

#[derive(Clone, Debug)]
struct PmBinding {
    branch_idx: usize,
    #[allow(dead_code)]
    comp_id: u32,
    comp_name: String,
    heat_idx: Option<usize>,
    out_base: usize,
}

#[derive(Clone, Debug)]
struct Probe0dBinding {
    branch_idx: usize,
    #[allow(dead_code)]
    comp_id: u32,
    comp_name: String,
    out_base: usize,
}

struct Island0D {
    name: String,
    net: ReluctanceNetwork,
    mmfs: Vec<MmfBinding>,
    gaps: Vec<ReluctanceGapLink>,
    cores: Vec<CoreBinding>,
    pms: Vec<PmBinding>,
    probes: Vec<Probe0dBinding>,
    last_sol: ReluctanceSolution,
    core_viz: Vec<CoreBhViz>,
    viz_frames: Vec<ReluctanceFrameViz>,
}

#[derive(Clone, Debug)]
struct FeWindingMeta {
    comp_id: u32,
    comp_name: String,
    winding_idx: usize,
    on_rotor: bool,
    /// Mover band index for `PlanarMultiSliding` (`None` = stator, `Some(k)` = mover `k`).
    band_idx: Option<usize>,
    turns: f64,
    polarity: f64,
    r_dc: f64,
    r_end: f64,
    l_end: f64,
    sigma: f64,
    alpha_r: f64,
    t_ref: f64,
    temp_c: f64,
    solid: bool,
    elec_wired: bool,
    i_src: FnSpec,
    ac_mag: f64,
    ac_phase_deg: f64,
    heat_idx: Option<usize>,
    regions: Vec<u32>,
    return_regions: Vec<u32>,
    coil_shape: String,
    center: [f64; 3],
    axis: [f64; 3],
    radius: f64,
    r_outer: f64,
    coil_len: f64,
    /// Unit-current solenoidal J_s [A/m² per A·turn] for 3D edge elements.
    edge_js_unit: Option<Vec<[f64; 3]>>,
    /// Precomputed static edge Galerkin load vector f_unit for 3D edge windings (length n_edges).
    edge_f_unit: Option<Vec<f64>>,
    /// Imposed current [A] of the last 3D (scalar or edge) solve.
    solve_i: f64,
    /// Flux linkage Ψ [Wb] of the last 3D edge solve: ∫ A·J_unit dV with the unit-current load of the winding.
    edge_psi: f64,
    /// Terminal voltage [V] of the last 3D edge solve (imposed in voltage-forced mode or recovered).
    edge_last_v: f64,
    /// Copper Joule loss R·I² [W] of the last 3D edge solve.
    edge_last_cu: f64,
    last_i: f64,
    prev_i: f64,
    last_psi: f64,
    prev_psi: f64,
    has_prev: bool,
    out_base: usize,
}

#[derive(Clone, Debug)]
struct FeMagnetMeta {
    #[allow(dead_code)]
    comp_id: u32,
    #[allow(dead_code)]
    comp_name: String,
    region_ids: Vec<u32>,
    #[allow(dead_code)]
    spec: PmSpec,
    dir_mode: String,
    dir: [f64; 3],
    pole_pairs: i32,
    origin: [f64; 3],
    heat_idx: Option<usize>,
    temp_c: f64,
    out_base: usize,
}

#[derive(Clone, Debug)]
struct FeMotionMeta {
    comp_name: String,
    region_ids: Vec<u32>,
    air_region_ids: Vec<u32>,
    rotational: bool,
    sliding_band: bool,
    on_rotor: bool,
    /// Mover band index when this link lives on a moving band (`Some(0)` in `PlanarSliding`, `Some(k)` in `PlanarMultiSliding`).
    band_idx: Option<usize>,
    axis: [f64; 3],
    origin: [f64; 3],
    sym_mult: f64,
    virtual_work: bool,
    map_fe_loads: bool,
    target_shaft: Option<(i32, i32, f64)>,
    target_body: Option<(i32, [f64; 3], [i32; 6])>,
    /// Initial attitude (quaternion, scalar first) of the wired body: the displacement of a rotation is measured from it.
    body_q0: [f64; 4],
    /// Stator shaft (shaft id, externally driven torque item to ground) that receives `-(T . axis)`.
    reaction_shaft: Option<(i32, i32)>,
    /// Stator body (body id, six world-frame load functions) that receives the wrench `(-F, -T)` about `origin`.
    reaction_body: Option<(i32, [i32; 6])>,
    /// Stator FE part (`stator_body` wired to `fe_solid`/`fe_shell`/`fe_line`) receiving a force- and moment-preserving
    /// nodal distribution of the equal-and-opposite reaction wrench `(-F, -T)` about `origin`.
    reaction_fe: Option<Arc<NodeSet>>,
    /// Stator single FE node (`stator_body` wired to `node`) with its reference position, receiving `-F` and `-T_at_node`.
    reaction_node: Option<(i32, [f64; 3])>,
    target_fe: Option<Arc<NodeSet>>,
    /// Precomputed mapping from magnetic node indices to structural FE target indices & weights.
    fe_node_map: Vec<(usize, Vec<(usize, f64)>)>,
    /// Precomputed displacement interpolation map from structural FE target nodes to magnetic nodes.
    deform_node_map: Vec<(usize, Vec<(usize, f64)>)>,
    /// Initial orientation quaternions `[w, x, y, z]` of rotational structural FE target nodes.
    fe_q0: Vec<[f64; 4]>,
    /// Latest live structural nodal displacements `[m]` for `target_fe`.
    fe_last_disp: Vec<[f64; 3]>,
    /// Latest live structural nodal orientation quaternions for `target_fe`.
    fe_last_q: Vec<[f64; 4]>,
    last_load: EmLoad,
    last_disp: f64,
    last_vel: f64,
    out_base: usize,
}

#[derive(Clone, Debug)]
struct FeProbeMeta {
    comp_name: String,
    pos: [f64; 3],
    component: String,
    #[allow(dead_code)]
    radius: f64,
    out_base: usize,
}

enum DomainSolver {
    Planar {
        model: Fem2dModel,
        last_sol: Fem2dSolution,
        frames: Vec<MagFrame>,
    },
    PlanarSliding {
        model: SlidingModel2D,
        last_stator: Fem2dSolution,
        last_rotor: Fem2dSolution,
        stator_frames: Vec<MagFrame>,
        rotor_frames: Vec<MagFrame>,
        stator_region_names: Vec<String>,
        stator_region_kinds: Vec<MagRegionKind>,
        rotor_region_names: Vec<String>,
        rotor_region_kinds: Vec<MagRegionKind>,
        shift: f64,
        /// Index into `FeDomain::motions` of the `mag_motion_link` driving this sliding band.
        sliding_motion_idx: usize,
    },
    PlanarMultiSliding {
        model: MultiSlidingModel2D,
        last_stator: Fem2dSolution,
        last_movers: Vec<Fem2dSolution>,
        stator_frames: Vec<MagFrame>,
        mover_frames: Vec<Vec<MagFrame>>,
        region_names: Vec<String>,
        region_kinds: Vec<MagRegionKind>,
        shifts: Vec<f64>,
        /// Index into `FeDomain::motions` for each moving band `k`.
        motion_indices: Vec<usize>,
    },
    Axi {
        model: AxiModel,
        last_sol: AxiSolution,
        frames: Vec<MagFrame>,
    },
    Scalar3D {
        mesh: Mesh,
        materials: Vec<MagMaterial>,
        region_specs: Vec<ScalarRegionSpec>,
        dirichlet: Vec<ScalarDirichletBc>,
        formulation: ScalarFormulation,
        static_cache: ScalarStaticCache,
        last_sol: ScalarResult,
        frames: Vec<Mag3dFrame>,
    },
    Edge3D {
        mesh: Mesh,
        edge_mesh: EdgeMesh,
        materials: Vec<MagMaterial>,
        region_specs: Vec<EdgeRegionSpec>,
        gauge: EdgeGauge,
        /// static Newton steps by CG + AMS (Regularized gauge only)
        ams_cg: bool,
        dirichlet_a: Vec<EdgeDirichletBc>,
        static_cache: EdgeStaticCache,
        transient: EdgeTransientSolver,
        last_b: Vec<[f64; 3]>,
        last_h: Vec<[f64; 3]>,
        last_je: Vec<[f64; 3]>,
        last_loss: Vec<f64>,
        last_energy: f64,
        last_coenergy: f64,
        last_eddy_loss: f64,
        last_max_b: f64,
        frames: Vec<Mag3dFrame>,
    },
}

struct FeDomain {
    #[allow(dead_code)]
    comp_id: u32,
    comp_name: String,
    kind: String,
    formulation: String,
    #[allow(dead_code)]
    harmonic_freq_hz: f64,
    rt_newton_tol: Option<f64>,
    region_names: Vec<String>,
    region_kinds: Vec<MagRegionKind>,
    #[allow(dead_code)]
    region_id_by_name: HashMap<String, u32>,
    solver: DomainSolver,
    windings: Vec<FeWindingMeta>,
    magnets: Vec<FeMagnetMeta>,
    motions: Vec<FeMotionMeta>,
    probes: Vec<FeProbeMeta>,
    heat_idx: Option<usize>,
    last_core_loss_w: f64,
    last_inductance: Vec<Vec<f64>>,
    out_base: usize,
    morph_caches: Vec<morph::MeshMorphCache>,
    morph_clamped_noted: bool,
    /// messages for the run log (drained by `MagRuntime::take_notes`)
    notes: Vec<String>,
    /// the CG + AMS fallback has been reported once
    ams_fallback_noted: bool,
}

/// Complete magnetics runtime attached to `Built::mag`.
pub struct MagRuntime {
    islands: Vec<Island0D>,
    domains: Vec<FeDomain>,
    heat_hooks: Vec<MagHeatHook>,
    circuit_ports: HashMap<u32, MagCircuitPort>,
    /// Shared output vector indexed by `Probe::Mag(idx)`.
    pub out: Vec<f64>,
    /// True when the model contains no Chrono mechanical/FE parts (`pure` magnetic + circuit + thermal).
    pub pure: bool,
    /// Map from `mag_field_probe` / `mag_flux_probe` component name to its signal channel index in `out`.
    pub signal_channels: HashMap<String, usize>,
    /// Model-map schematic layout for 0D magnetic reluctance networks.
    layout: Option<MagNetLayout>,
    last_t: f64,
}

impl MagRuntime {
    /// Samples magnetic flux density $\mathbf{B}(x, y, z)$ [T] at world position `pos` from the
    /// FE magnetics domain identified by `comp_id` (returns `None` if no matching FE domain exists).
    pub fn sample_b_at(&self, comp_id: u32, pos: [f64; 3]) -> Option<[f64; 3]> {
        let dom = self.domains.iter().find(|d| d.comp_id == comp_id)?;
        let pr = FeProbeMeta {
            comp_name: String::new(),
            pos,
            component: String::new(),
            radius: 0.0,
            out_base: 0,
        };
        let (b, _, _, _) = summary::sample_domain_probe(&dom.solver, &pr);
        Some(b)
    }

    /// True when any magnetic link is coupled to a deformable structural FE part (`fe_part`).
    pub fn has_fe_deformation(&self) -> bool {
        self.domains.iter().any(|d| d.motions.iter().any(|m| m.target_fe.is_some()))
            || self.islands.iter().any(|isl| {
                isl.gaps.iter().any(|g| {
                    matches!(g.target, MotionTarget::FePart { .. })
                        || matches!(g.reaction, MotionTarget::FePart { .. })
                })
            })
    }
}
