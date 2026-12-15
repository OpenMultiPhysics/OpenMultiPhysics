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

use super::axi::{AxiModel, AxiSolution, BcAxi, RegionPropAxi, WindingAxi};
use super::biotsavart::{
    BiotSavartField, BiotSavartSource, CircularLoop, CoaxialSolenoid, RectCoilLoop,
};
use super::fem2d::{
    Bc2D, Fem2dModel, Fem2dSolution, HarmonicExcitation, RegionProp2D, TransientExcitation,
    Winding2D,
};
use super::fem3d_edge::{
    EdgeDirichletBc, EdgeDirichletComplexBc, EdgeGauge, EdgeHarmonicConfig, EdgeRegionSpec,
    EdgeStaticConfig, EdgeTransientSolver, EdgeTransientStepConfig, edge_unit_load_dots,
    edge_unit_load_vector, force_mst_edge, force_virtual_work_edge, lorentz_force_and_torque,
    recover_node_b_tet4, solve_edge_harmonic, solve_edge_static,
};
use super::fem3d_scalar::{
    ScalarDirichletBc, ScalarFormulation, ScalarRegionSpec, ScalarResult, ScalarSolveConfig,
    force_mst_scalar, force_virtual_work_scalar, solve_scalar_3d,
};
use super::force::{
    EmLoad, arkkio_torque_2d, inductance_matrix_2d, inductance_matrix_axi, mst_circle_2d,
    nodal_forces_2d, nodal_forces_3d, nodal_forces_axi, virtual_work_2d, virtual_work_axi_fz,
};
use super::gauge::{EdgeMesh, solve_solenoidal_coil_cut, solve_solenoidal_coil_terminals};
use super::loss::{CoreLossModel, JilesAthertonParams, JilesAthertonState};
use super::materials::{BhCurve, MagMaterial, PmSpec};
use super::reluctance::{
    AcMmfExcitation, CoreBranch, FluxProbeBranch, FringingModel, MagBranch,
    MmfBranch, PmBranch, ReluctanceBranch, ReluctanceNetwork, ReluctanceSolution,
    TransientMmfExcitation,
};
use super::sliding::{MultiSlidingModel2D, SlidingGeometry, SlidingInterface, SlidingModel2D};
use super::viz::{
    CoreBhViz, Mag3dDomainViz, Mag3dFrame, Mag3dViz, MagCoil3dViz, MagDomainViz, MagFrame,
    MagIslandViz, MagNetLayout, MagProbe3dViz, MagProbeViz, MagRegionKind, MagViz,
    ReluctanceBranchViz, ReluctanceFrameViz, build_harmonic_field_result,
    build_harmonic_field_result_2d, build_mag_net_layout,
};
use super::wrench;
use super::{MU0, is_magnetic};
use crate::assemble::{Built, Ctx, NodeSet, Probe, P};
use crate::chrono::FrameRef;
use crate::circuit::engine::{Circuit, Coef, Kind};
use crate::circuit::waveform::Waveform;
use crate::fe::geom::{Region, Solid};
use crate::fe::mesh2d::mesh_multiregion_2d;
use crate::fe::mesh3d::mesh_multiregion_3d;
use crate::fe::{ElemShape, Feature, Mesh, MeshParams};
use crate::library::{self, Domain};
use crate::model::{FnSpec, Project, Study, StudyKind};
use crate::validate::Issue;
use crate::wbm_link::{FieldResult, Spectrum};
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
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
    Obj {
        regions: Vec<MagInlineRegion>,
    },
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
        !self.torque.is_empty()
            && self
                .torque
                .iter()
                .any(|r| r.iter().any(|c| c.iter().any(|&v| v.abs() > 1e-15)))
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
            if k0 == k1 {
                a
            } else {
                a + wt * (arr[ii][jj][k1] - a)
            }
        };
        let f00 = at(i0, j0);
        let f10 = at(i0 + 1, j0);
        let f01 = at(i0, j0 + 1);
        let f11 = at(i0 + 1, j0 + 1);
        let val = (1.0 - u) * (1.0 - v) * f00
            + u * (1.0 - v) * f10
            + (1.0 - u) * v * f01
            + u * v * f11;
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
        ((1.0 - u) * (1.0 - v) * f00
            + u * (1.0 - v) * f10
            + (1.0 - u) * v * f01
            + u * v * f11)
            .max(0.0)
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

        MachineLutSample {
            psi: [psi_d, psi_q],
            l_diff: [[ldd, ldq], [lqd, lqq]],
            torque,
        }
    }

    /// Inverts $\boldsymbol{\psi}(i_d, i_q, \theta_m) = \boldsymbol{\psi}_{\text{target}}$ via
    /// damped 2D Newton-Raphson, returning `(idq, L_diff)`.
    pub fn invert_flux(
        &self,
        psi_target: [f64; 2],
        theta_mech: f64,
        i_guess: [f64; 2],
    ) -> ([f64; 2], [[f64; 2]; 2]) {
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
            let exp_c = if self.core_loss_speed_exp > 0.0 {
                self.core_loss_speed_exp
            } else {
                1.6
            };
            MachineLutLosses {
                stator_core_w: p_core0 * ratio.powf(exp_c),
                rotor_w: p_rot0 * ratio * ratio,
                winding_ac_w: p_ac0 * ratio * ratio,
            }
        } else {
            MachineLutLosses {
                stator_core_w: p_core0,
                rotor_w: p_rot0,
                winding_ac_w: p_ac0,
            }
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
    Shaft { sid: i32, item: i32, theta0: f64 },
    Body { bid: i32, pos0: [f64; 3], fns: [i32; 6] },
    #[allow(dead_code)]
    FePart { set: Arc<NodeSet> },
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

// ===================================================================================================
// Utility & Parsing Helpers
// ===================================================================================================

fn norm3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn unit3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-18 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0, 0.0, 1.0]
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Whether the model has a connection on interface `iface` of component `comp`. The interface maps handed to
/// `build` hold the ground shaft for an open `shaft` interface, so a lookup alone cannot tell a wired interface.
fn iface_wired(project: &Project, comp: u32, iface: &str) -> bool {
    project.connections.iter().any(|x| (x.a.comp == comp && x.a.interface == iface) || (x.b.comp == comp && x.b.interface == iface))
}

fn parse_bh_fn(spec: &FnSpec) -> Result<BhCurve, String> {
    let pts = match spec {
        FnSpec::Table { pts } | FnSpec::File { pts, .. } => pts.clone(),
        _ => {
            return Err("custom B-H curve must be a Table or File of (H, B) points".into());
        }
    };
    BhCurve::from_table(pts)
}

fn parse_pm_spec(p: &P) -> Result<PmSpec, String> {
    let grade = p.choice("grade");
    let mut spec = if grade == "Custom" {
        PmSpec {
            br0: p.num("Br")?,
            mu_rec: p.num("mu_rec")?,
            hcj0: p.num("Hcj")?,
            alpha_br: p.num("alpha_Br")?,
            alpha_hcj: p.num("alpha_Hcj")?,
            t_ref: p.num("T_ref")?,
        }
    } else {
        let mut s = PmSpec::preset(&grade);
        if let Ok(abr) = p.num("alpha_Br") {
            s.alpha_br = abr;
        }
        if let Ok(ah) = p.num("alpha_Hcj") {
            s.alpha_hcj = ah;
        }
        if let Ok(tr) = p.num("T_ref") {
            s.t_ref = tr;
        }
        s
    };
    spec.mu_rec = spec.mu_rec.max(1e-3);
    Ok(spec)
}

fn parse_regions_json(comp: &crate::model::Component, p: &P) -> Result<Vec<MagInlineRegion>, String> {
    let raw = if let Some(s) = comp.mag_regions.as_deref()
        && !s.trim().is_empty()
    {
        s.to_string()
    } else {
        p.text("regions")
    };
    if raw.trim().is_empty() {
        return Ok(vec![]);
    }
    let parsed: RegionsJsonInput = serde_json::from_str(&raw)
        .map_err(|e| format!("{}: invalid regions JSON: {e}", comp.name))?;
    Ok(match parsed {
        RegionsJsonInput::List(v) => v,
        RegionsJsonInput::Obj { regions } => regions,
    })
}

fn classify_region_kind(mat: &MagMaterial, name: &str, has_winding: bool) -> MagRegionKind {
    if mat.pm.is_some() {
        return MagRegionKind::Magnet;
    }
    if has_winding {
        return MagRegionKind::Winding;
    }
    let l = name.to_ascii_lowercase();
    if !mat.bh.is_linear() || l.contains("core") || l.contains("iron") || l.contains("steel") || l.contains("rotor") || l.contains("stator") {
        if mat.bh.is_linear() && mat.sigma > 1e4 {
            return MagRegionKind::Conductor;
        }
        if !mat.bh.is_linear() {
            return MagRegionKind::Core;
        }
    }
    if mat.sigma > 1e3 {
        return MagRegionKind::Conductor;
    }
    MagRegionKind::Air
}

fn material_from_inline(r: &MagInlineRegion) -> Result<MagMaterial, String> {
    let mut mat = MagMaterial::preset(&r.material);
    if let Some(pts) = &r.bh_points {
        mat.bh = BhCurve::from_table(pts.clone())?;
        mat.name = r.name.clone();
    }
    if let Some(s) = r.sigma {
        mat.sigma = s.max(0.0);
    }
    Ok(mat)
}

fn resolve_region_list(spec_text: &str, by_name: &HashMap<String, u32>) -> Vec<u32> {
    let mut out = Vec::new();
    for tok in spec_text.split([',', ';']).map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(&rid) = by_name.get(&tok.to_ascii_lowercase()) {
            out.push(rid);
        } else if let Ok(id) = tok.parse::<u32>() {
            out.push(id);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn compute_pm_dir_2d(mode: &str, base: [f64; 3], pole_pairs: i32, origin: [f64; 3], centroid: [f64; 2]) -> [f64; 2] {
    match mode {
        "Radial" => {
            let rx = centroid[0] - origin[0];
            let ry = centroid[1] - origin[1];
            let r = rx.hypot(ry).max(1e-12);
            let theta = ry.atan2(rx);
            let sgn = if pole_pairs > 0 {
                let sector = (theta.rem_euclid(2.0 * PI) / (PI / pole_pairs as f64)).floor() as i32;
                if sector % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                1.0
            };
            [sgn * rx / r, sgn * ry / r]
        }
        "Halbach" => {
            let rx = centroid[0] - origin[0];
            let ry = centroid[1] - origin[1];
            let theta = ry.atan2(rx);
            let p = pole_pairs.max(1) as f64;
            let ang = (p + 1.0) * theta;
            [ang.cos(), ang.sin()]
        }
        _ => {
            let l = base[0].hypot(base[1]).max(1e-12);
            [base[0] / l, base[1] / l]
        }
    }
}

fn compute_pm_dir_3d(mode: &str, base: [f64; 3], pole_pairs: i32, origin: [f64; 3], centroid: [f64; 3]) -> [f64; 3] {
    match mode {
        "Radial" => {
            let d = sub3(centroid, origin);
            let r = d[0].hypot(d[1]).max(1e-12);
            let theta = d[1].atan2(d[0]);
            let sgn = if pole_pairs > 0 {
                let sector = (theta.rem_euclid(2.0 * PI) / (PI / pole_pairs as f64)).floor() as i32;
                if sector % 2 == 0 { 1.0 } else { -1.0 }
            } else {
                1.0
            };
            [sgn * d[0] / r, sgn * d[1] / r, 0.0]
        }
        "Halbach" => {
            let d = sub3(centroid, origin);
            let theta = d[1].atan2(d[0]);
            let p = pole_pairs.max(1) as f64;
            let ang = (p + 1.0) * theta;
            [ang.cos(), ang.sin(), 0.0]
        }
        _ => unit3(base),
    }
}

fn outer_boundary_edges_2d(mesh: &Mesh) -> Vec<[u32; 3]> {
    let is_tri6 = mesh.shape == ElemShape::Tri6;
    mesh.bfaces
        .iter()
        .map(|bf| {
            let n0 = bf.nodes[0];
            let n1 = bf.nodes[1];
            let mid = if is_tri6 && bf.nodes.len() >= 3 { bf.nodes[2] } else { u32::MAX };
            [n0, n1, mid]
        })
        .collect()
}

fn outer_boundary_nodes(mesh: &Mesh) -> Vec<u32> {
    mesh.boundary
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i as u32))
        .collect()
}

/// Splits a conforming multi-region 2D mesh into stator and rotor sub-meshes for sliding-band
/// mortar coupling, returning `(stator_mesh, rotor_mesh, stator_edges, rotor_edges, s_map, r_map)`.
#[allow(clippy::type_complexity)]
fn split_sliding_meshes(
    mesh: &Mesh,
    rotor_regions: &[u32],
) -> Result<(Mesh, Mesh, Vec<[u32; 3]>, Vec<[u32; 3]>, HashMap<u32, u32>, HashMap<u32, u32>), String> {
    let rotor_set: HashSet<u32> = rotor_regions.iter().copied().collect();
    let is_tri6 = mesh.shape == ElemShape::Tri6;

    // Group elements into rotor vs stator
    let mut stator_elems = Vec::new();
    let mut stator_regs = Vec::new();
    let mut rotor_elems = Vec::new();
    let mut rotor_regs = Vec::new();

    // Map sorted corner pair -> (side: 0=stator/1=rotor, edge nodes)
    let mut edge_sides: HashMap<[u32; 2], (bool, bool, [u32; 3])> = HashMap::new();
    let lin_edges = [[0usize, 1], [1, 2], [2, 0]];

    for (ei, elem) in mesh.elems.iter().enumerate() {
        let rid = mesh.elem_region_of(ei);
        let is_rot = rotor_set.contains(&rid);
        if is_rot {
            rotor_elems.push(elem.clone());
            rotor_regs.push(rid);
        } else {
            stator_elems.push(elem.clone());
            stator_regs.push(rid);
        }
        for (li, &[a, b]) in lin_edges.iter().enumerate() {
            let na = elem[a];
            let nb = elem[b];
            let mid = if is_tri6 { elem[3 + li] } else { u32::MAX };
            let key = if na < nb { [na, nb] } else { [nb, na] };
            let ent = edge_sides.entry(key).or_insert((false, false, [na, nb, mid]));
            if is_rot {
                ent.1 = true;
            } else {
                ent.0 = true;
            }
        }
    }
    if rotor_elems.is_empty() || stator_elems.is_empty() {
        return Err("sliding-band split requires both non-empty rotor and stator regions".into());
    }

    let build_sub = |elems: Vec<Vec<u32>>, regs: Vec<u32>| -> (Mesh, HashMap<u32, u32>) {
        let mut old_to_new: HashMap<u32, u32> = HashMap::new();
        let mut nodes = Vec::new();
        let mut mapped_elems = Vec::with_capacity(elems.len());
        for e in elems {
            let mut ne = Vec::with_capacity(e.len());
            for nd in e {
                let nid = *old_to_new.entry(nd).or_insert_with(|| {
                    let id = nodes.len() as u32;
                    nodes.push(mesh.nodes[nd as usize]);
                    id
                });
                ne.push(nid);
            }
            mapped_elems.push(ne);
        }
        let mut m = Mesh {
            nodes,
            elems: mapped_elems,
            shape: mesh.shape,
            elem_region: regs,
            ..Default::default()
        };
        m.finalize();
        (m, old_to_new)
    };

    let (stator_mesh, s_map) = build_sub(stator_elems, stator_regs);
    let (rotor_mesh, r_map) = build_sub(rotor_elems, rotor_regs);

    let mut stator_edges = Vec::new();
    let mut rotor_edges = Vec::new();
    for (_, (has_s, has_r, ed)) in edge_sides {
        if has_s && has_r {
            let mid_s = if ed[2] == u32::MAX { u32::MAX } else { s_map[&ed[2]] };
            let mid_r = if ed[2] == u32::MAX { u32::MAX } else { r_map[&ed[2]] };
            stator_edges.push([s_map[&ed[0]], s_map[&ed[1]], mid_s]);
            rotor_edges.push([r_map[&ed[0]], r_map[&ed[1]], mid_r]);
        }
    }
    if stator_edges.is_empty() {
        return Err("no shared air-gap interface edges found between stator and rotor regions".into());
    }
    Ok((stator_mesh, rotor_mesh, stator_edges, rotor_edges, s_map, r_map))
}

/// Splits a conforming multi-region 2D mesh into one stationary stator sub-mesh and `K` disjoint
/// moving sub-meshes for multi-band mortar coupling, returning
/// `(stator_mesh, mover_meshes, stator_edges_per_band, mover_edges_per_band, s_map, mover_maps)`.
#[allow(clippy::type_complexity)]
fn split_multi_sliding_meshes(
    mesh: &Mesh,
    band_regions: &[Vec<u32>],
) -> Result<
    (
        Mesh,
        Vec<Mesh>,
        Vec<Vec<[u32; 3]>>,
        Vec<Vec<[u32; 3]>>,
        HashMap<u32, u32>,
        Vec<HashMap<u32, u32>>,
    ),
    String,
> {
    let nb = band_regions.len();
    if nb == 0 {
        return Err("multi-band sliding split requires at least one moving band".into());
    }
    let mut reg_to_band: HashMap<u32, usize> = HashMap::new();
    for (k, regs) in band_regions.iter().enumerate() {
        for &rid in regs {
            if let Some(prev) = reg_to_band.insert(rid, k)
                && prev != k
            {
                return Err(format!(
                    "region id {rid} is assigned to multiple sliding bands ({prev} and {k})"
                ));
            }
        }
    }

    let is_tri6 = mesh.shape == ElemShape::Tri6;
    let mut stator_elems = Vec::new();
    let mut stator_regs = Vec::new();
    let mut mover_elems: Vec<Vec<Vec<u32>>> = vec![Vec::new(); nb];
    let mut mover_regs: Vec<Vec<u32>> = vec![Vec::new(); nb];

    // Map sorted corner pair -> (has_stator, mover bands incident, edge nodes)
    let mut edge_sides: HashMap<[u32; 2], (bool, Vec<usize>, [u32; 3])> = HashMap::new();
    let lin_edges = [[0usize, 1], [1, 2], [2, 0]];

    for (ei, elem) in mesh.elems.iter().enumerate() {
        let rid = mesh.elem_region_of(ei);
        let band = reg_to_band.get(&rid).copied();
        if let Some(k) = band {
            mover_elems[k].push(elem.clone());
            mover_regs[k].push(rid);
        } else {
            stator_elems.push(elem.clone());
            stator_regs.push(rid);
        }
        for (li, &[a, b]) in lin_edges.iter().enumerate() {
            let na = elem[a];
            let nb_node = elem[b];
            let mid = if is_tri6 { elem[3 + li] } else { u32::MAX };
            let key = if na < nb_node { [na, nb_node] } else { [nb_node, na] };
            let ent = edge_sides.entry(key).or_insert((false, Vec::new(), [na, nb_node, mid]));
            if let Some(k) = band {
                if !ent.1.contains(&k) {
                    ent.1.push(k);
                }
            } else {
                ent.0 = true;
            }
        }
    }
    if stator_elems.is_empty() {
        return Err("multi-band sliding split requires non-empty stator/air regions".into());
    }
    for (k, elems) in mover_elems.iter().enumerate() {
        if elems.is_empty() {
            return Err(format!("sliding band {k} has no mesh elements in its rotor/mover regions"));
        }
    }

    let build_sub = |elems: Vec<Vec<u32>>, regs: Vec<u32>| -> (Mesh, HashMap<u32, u32>) {
        let mut old_to_new: HashMap<u32, u32> = HashMap::new();
        let mut nodes = Vec::new();
        let mut mapped_elems = Vec::with_capacity(elems.len());
        for e in elems {
            let mut ne = Vec::with_capacity(e.len());
            for nd in e {
                let nid = *old_to_new.entry(nd).or_insert_with(|| {
                    let id = nodes.len() as u32;
                    nodes.push(mesh.nodes[nd as usize]);
                    id
                });
                ne.push(nid);
            }
            mapped_elems.push(ne);
        }
        let mut m = Mesh {
            nodes,
            elems: mapped_elems,
            shape: mesh.shape,
            elem_region: regs,
            ..Default::default()
        };
        m.finalize();
        (m, old_to_new)
    };

    let (stator_mesh, s_map) = build_sub(stator_elems, stator_regs);
    let mut mover_meshes = Vec::with_capacity(nb);
    let mut mover_maps = Vec::with_capacity(nb);
    for (elems, regs) in mover_elems.into_iter().zip(mover_regs.into_iter()) {
        let (m, mp) = build_sub(elems, regs);
        mover_meshes.push(m);
        mover_maps.push(mp);
    }

    let mut stator_edges: Vec<Vec<[u32; 3]>> = vec![Vec::new(); nb];
    let mut mover_edges: Vec<Vec<[u32; 3]>> = vec![Vec::new(); nb];
    for (_, (has_s, bands, ed)) in edge_sides {
        if bands.len() > 1 {
            return Err("multi-band sliding regions must be separated by stator air-gap elements".into());
        }
        if has_s && bands.len() == 1 {
            let k = bands[0];
            let m_map = &mover_maps[k];
            let mid_s = if ed[2] == u32::MAX { u32::MAX } else { s_map[&ed[2]] };
            let mid_m = if ed[2] == u32::MAX { u32::MAX } else { m_map[&ed[2]] };
            stator_edges[k].push([s_map[&ed[0]], s_map[&ed[1]], mid_s]);
            mover_edges[k].push([m_map[&ed[0]], m_map[&ed[1]], mid_m]);
        }
    }
    for (k, edges) in stator_edges.iter().enumerate() {
        if edges.is_empty() {
            return Err(format!("no shared air-gap interface edges found for sliding band {k}"));
        }
    }
    Ok((stator_mesh, mover_meshes, stator_edges, mover_edges, s_map, mover_maps))
}

/// Converts a motion link's signed displacement along `mot.axis` into the sliding-band mortar shift.
///
/// For circular interfaces (`atan2(y - cy, x - cx)` increases CCW about `+z`), a link with
/// `axis = (0, 0, -1)` rotates CW for positive `last_disp`, giving `shift = -last_disp`.
/// For linear interfaces, the sign follows `dot(mot.axis_xy, tangent)`.
fn sliding_shift_for_motion(geom: &SlidingGeometry, mot: &FeMotionMeta) -> f64 {
    match *geom {
        SlidingGeometry::Circular { .. } => {
            let sign = if mot.axis[2] < 0.0 { -1.0 } else { 1.0 };
            sign * mot.last_disp
        }
        SlidingGeometry::Linear { tangent, .. } => {
            let t_len = tangent[0].hypot(tangent[1]).max(1e-12);
            let proj = (mot.axis[0] * tangent[0] + mot.axis[1] * tangent[1]) / t_len;
            let sign = if proj < 0.0 { -1.0 } else { 1.0 };
            sign * mot.last_disp
        }
    }
}

/// Builds a magnetic-node -> structural-FE-node weight map for `map_fe_loads`.
///
/// For 2D magnetic meshes coupled onto extruded 3D structural FE parts, all structural nodes
/// sharing the nearest `(x, y)` axial column receive equal weights (`1 / count`) instead of
/// concentrating the entire 2D force onto whichever axial layer appears first.
fn build_fe_node_map(
    mesh: &Mesh,
    region_ids: &[u32],
    set: &NodeSet,
    is_3d: bool,
) -> Vec<(usize, Vec<(usize, f64)>)> {
    if set.nodes.is_empty() || set.pos.is_empty() {
        return Vec::new();
    }
    let reg_set: HashSet<u32> = region_ids.iter().copied().collect();
    let mut mag_nodes = HashSet::new();
    for (ei, e) in mesh.elems.iter().enumerate() {
        if reg_set.is_empty() || reg_set.contains(&mesh.elem_region_of(ei)) {
            for &nd in e {
                mag_nodes.insert(nd as usize);
            }
        }
    }
    let mut sorted_mag: Vec<usize> = mag_nodes.into_iter().collect();
    sorted_mag.sort_unstable();
    let mut map = Vec::with_capacity(sorted_mag.len());
    for m_idx in sorted_mag {
        let mp = mesh.nodes[m_idx];
        let mut best_d2 = f64::INFINITY;
        for sp in &set.pos {
            let d2 = if is_3d {
                (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2) + (mp[2] - sp[2]).powi(2)
            } else {
                (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2)
            };
            if d2 < best_d2 {
                best_d2 = d2;
            }
        }
        let d_min = best_d2.sqrt();
        let tol = if is_3d { d_min + 1e-9 } else { 1.05 * d_min + 1e-6 };
        let tol2 = tol * tol;
        let mut cols = Vec::new();
        for (j, sp) in set.pos.iter().enumerate() {
            let d2 = if is_3d {
                (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2) + (mp[2] - sp[2]).powi(2)
            } else {
                (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2)
            };
            if d2 <= tol2 {
                cols.push(j);
            }
        }
        if cols.is_empty() {
            continue;
        }
        let w = 1.0 / (cols.len() as f64);
        map.push((m_idx, cols.into_iter().map(|j| (j, w)).collect()));
    }
    map
}

/// Builds a 2D/Axi/3D multi-region mesh from either `Component::geom` (`GeometryAsset`) or
/// inline `regions` JSON.
#[allow(clippy::type_complexity)]
fn build_domain_mesh(
    comp: &crate::model::Component,
    p: &P,
    dim: u8,
    shape: ElemShape,
    size: f64,
    inline_regs: &[MagInlineRegion],
) -> Result<(Mesh, Vec<String>, Vec<MagMaterial>, Vec<bool>), String> {
    if let Some(gr) = &comp.geom {
        let asset = p
            .project
            .geometry(gr.asset_id)
            .ok_or_else(|| format!("{}: referenced GeometryAsset {} not found", comp.name, gr.asset_id))?;
        let env = crate::geom::eval::case_env(&p.project.cases, p.case);
        let mut spec = asset.mesh_spec.clone().unwrap_or_default();
        spec.enabled = true;
        spec.shape = shape;
        if size > 0.0 {
            spec.size = size;
            spec.min_size = (0.25 * size).min(spec.min_size.max(1e-7));
        }
        let mesh = crate::geom::mesh::mesh_asset_with_spec(
            asset,
            &spec,
            &env,
            Some(&p.project.geometries),
            None,
        )?;
        let mut names = Vec::new();
        let mut mats = Vec::new();
        let mut use_total = Vec::new();
        if asset.regions.is_empty() {
            names.push("air".into());
            mats.push(MagMaterial::air());
            use_total.push(false);
        } else {
            for (idx, tag) in asset.regions.iter().enumerate() {
                let rname = if tag.name.trim().is_empty() {
                    format!("region_{idx}")
                } else {
                    tag.name.clone()
                };
                if let Some(ov) = inline_regs
                    .iter()
                    .find(|ir| ir.id == Some(idx as u32) || ir.name.eq_ignore_ascii_case(&rname))
                {
                    let mat = material_from_inline(ov)?;
                    let tot = ov.use_total_potential.unwrap_or_else(|| !mat.bh.is_linear() || mat.pm.is_some());
                    names.push(rname);
                    mats.push(mat);
                    use_total.push(tot);
                } else {
                    let mat = MagMaterial::preset(&rname);
                    let tot = !mat.bh.is_linear() || mat.pm.is_some();
                    names.push(rname);
                    mats.push(mat);
                    use_total.push(tot);
                }
            }
        }
        return Ok(((*mesh).clone(), names, mats, use_total));
    }

    if inline_regs.is_empty() {
        return Err(format!(
            "{}: bind a GeometryAsset or provide inline 'regions' JSON",
            comp.name
        ));
    }

    let mp = MeshParams {
        shape,
        size: size.max(1e-5),
        min_size: (0.25 * size).max(1e-6),
        growth: 1.35,
    };
    let mut names = Vec::with_capacity(inline_regs.len());
    let mut mats = Vec::with_capacity(inline_regs.len());
    let mut use_total = Vec::with_capacity(inline_regs.len());

    if dim == 2 {
        let mut regs2 = Vec::with_capacity(inline_regs.len());
        for (idx, ir) in inline_regs.iter().enumerate() {
            let rid = ir.id.unwrap_or(idx as u32);
            let r = Region::new(&ir.features)
                .map_err(|e| format!("{}: region '{}': {e}", comp.name, ir.name))?;
            let mat = material_from_inline(ir)?;
            let tot = ir.use_total_potential.unwrap_or_else(|| !mat.bh.is_linear() || mat.pm.is_some());
            regs2.push((rid, r));
            names.push(ir.name.clone());
            mats.push(mat);
            use_total.push(tot);
        }
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for (_, r) in &regs2 {
            let (rlo, rhi) = r.bbox();
            lo[0] = lo[0].min(rlo[0]);
            lo[1] = lo[1].min(rlo[1]);
            hi[0] = hi[0].max(rhi[0]);
            hi[1] = hi[1].max(rhi[1]);
        }
        let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-6);
        // Tie the boundary-refinement transition width `d_trans` to the domain geometry rather than
        // `size`, so the target edge length `min(0.25*h + (growth - 1)*sd, h)` scales homogeneously
        // with `h` everywhere and Tri3 magnetic energy error converges at the full O(h^2) rate.
        let d_trans = (0.04 * span).max(1e-6);
        let mp2 = MeshParams {
            shape,
            size: mp.size,
            min_size: mp.min_size,
            growth: 1.0 + (0.75 * mp.size / d_trans).max(1e-4),
        };
        let mesh = mesh_multiregion_2d(&regs2, &mp2, None)?;
        Ok((mesh, names, mats, use_total))
    } else {
        let mut regs3 = Vec::with_capacity(inline_regs.len());
        for (idx, ir) in inline_regs.iter().enumerate() {
            let rid = ir.id.unwrap_or(idx as u32);
            let s = Solid::new(&ir.features)
                .map_err(|e| format!("{}: region '{}': {e}", comp.name, ir.name))?;
            let mat = material_from_inline(ir)?;
            let tot = ir.use_total_potential.unwrap_or_else(|| !mat.bh.is_linear() || mat.pm.is_some());
            regs3.push((rid, s));
            names.push(ir.name.clone());
            mats.push(mat);
            use_total.push(tot);
        }
        let mesh = mesh_multiregion_3d(&regs3, &mp, None)?;
        Ok((mesh, names, mats, use_total))
    }
}

/// Unit-current solenoidal current density of a Region / Mesh winding on the Tet4 edge mesh, `turns * polarity` times the
/// divergence-free flow of the cut-plane potential (or, if that solve fails, the open-terminal potential along `axis`) through
/// the coil elements. Returns an error naming why neither solve worked, so the caller can report it for the winding.
fn build_solenoidal_coil_for_3d_region(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    region_ids: &[u32],
    axis: [f64; 3],
    center: [f64; 3],
    turns: f64,
    polarity: f64,
) -> Result<Vec<[f64; 3]>, String> {
    let reg_set: HashSet<u32> = region_ids.iter().copied().collect();
    let coil_elems: Vec<usize> = (0..mesh.elems.len())
        .filter(|&ei| reg_set.contains(&mesh.elem_region_of(ei)))
        .collect();
    if coil_elems.is_empty() {
        return Err("no mesh element lies in the winding's region(s)".into());
    }
    let ax = unit3(axis);
    let hint = if ax[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = unit3(cross3(hint, ax));
    let v = cross3(ax, u);
    let gate = |cen: [f64; 3]| dot3(sub3(cen, center), u) > 0.0;
    let cut_err = match solve_solenoidal_coil_cut(
        mesh,
        edge_mesh,
        &coil_elems,
        1.0,
        center,
        v,
        Some(&gate),
        turns * polarity,
    ) {
        Ok(res) => return Ok(res.elem_js),
        Err(e) => e,
    };

    // Fallback: open-terminal Laplace solve along `ax` between extreme coil nodes
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut active_nodes = HashSet::new();
    for &ei in &coil_elems {
        for &nd in &mesh.elems[ei] {
            active_nodes.insert(nd);
            let s = dot3(sub3(mesh.nodes[nd as usize], center), ax);
            lo = lo.min(s);
            hi = hi.max(s);
        }
    }
    let span = (hi - lo).max(1e-9);
    let inlet: Vec<u32> = active_nodes
        .iter()
        .copied()
        .filter(|&nd| dot3(sub3(mesh.nodes[nd as usize], center), ax) <= lo + 0.05 * span)
        .collect();
    let outlet: Vec<u32> = active_nodes
        .iter()
        .copied()
        .filter(|&nd| dot3(sub3(mesh.nodes[nd as usize], center), ax) >= hi - 0.05 * span)
        .collect();
    if inlet.is_empty() || outlet.is_empty() {
        return Err(format!("the cut-plane solve failed ({cut_err}) and the coil has no terminal nodes along the axis"));
    }
    match solve_solenoidal_coil_terminals(mesh, edge_mesh, &coil_elems, 1.0, &inlet, &outlet, turns * polarity) {
        Ok(res) => Ok(res.elem_js),
        Err(e) => Err(format!("the cut-plane solve failed ({cut_err}) and so did the terminal solve ({e})")),
    }
}

// ===================================================================================================
// Build Phase (assemble)
// ===================================================================================================

fn find_uf(p: &mut [usize], mut i: usize) -> usize {
    while p[i] != i {
        p[i] = p[p[i]];
        i = p[i];
    }
    i
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    cx: &mut Ctx,
    project: &Project,
    case: usize,
    shaft_interfaces: &HashMap<(u32, String), i32>,
    mech_interfaces: &HashMap<(u32, String), FrameRef>,
    set_interfaces: &HashMap<(u32, String), Arc<NodeSet>>,
    thermal: &mut Option<crate::thermal_net::Runtime>,
    circuit: &Option<crate::circuit::link::Runtime>,
    circuit_ports_list: &[MagCircuitPort],
) -> Result<Option<MagRuntime>, String> {
    let mag_comps: Vec<&crate::model::Component> = project
        .components
        .iter()
        .filter(|c| is_magnetic(&c.kind))
        .collect();
    if mag_comps.is_empty() {
        return Ok(None);
    }

    let mut circuit_ports = HashMap::new();
    for port in circuit_ports_list {
        circuit_ports.insert(port.comp_id, port.clone());
    }

    let mut keys: Vec<(u32, String)> = Vec::new();
    for c in &mag_comps {
        for iface in library::interfaces_of(c) {
            if iface.domain == Domain::Magnetic {
                keys.push((c.id, iface.name.clone()));
            }
        }
    }
    let key_idx: HashMap<(u32, String), usize> =
        keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
    let mut parent: Vec<usize> = (0..keys.len()).collect();
    for con in &project.connections {
        if let (Some(&ia), Some(&ib)) = (
            key_idx.get(&(con.a.comp, con.a.interface.clone())),
            key_idx.get(&(con.b.comp, con.b.interface.clone())),
        ) {
            let ra = find_uf(&mut parent, ia);
            let rb = find_uf(&mut parent, ib);
            parent[ra] = rb;
        }
    }

    // Group magnetic nets and component-level connected islands
    let mut net_root: HashMap<usize, usize> = HashMap::new();
    let mut net_of: HashMap<(u32, String), usize> = HashMap::new();
    let mut net_members: Vec<Vec<(u32, String)>> = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        let r = find_uf(&mut parent, i);
        let nid = *net_root.entry(r).or_insert_with(|| {
            net_members.push(vec![]);
            net_members.len() - 1
        });
        net_members[nid].push(k.clone());
        net_of.insert(k.clone(), nid);
    }

    // Connected islands across 0D components (merging nodes connected by 2-pin 0D branches)
    let tier0_comps: Vec<&crate::model::Component> = mag_comps
        .iter()
        .copied()
        .filter(|c| {
            matches!(
                c.kind.as_str(),
                "mag_ground" | "mag_mmf" | "mag_reluctance" | "mag_core" | "mag_pm" | "mag_flux_probe"
            )
        })
        .collect();
    let mut net_parent: Vec<usize> = (0..net_members.len()).collect();
    for c in &tier0_comps {
        if c.kind == "mag_ground" {
            continue;
        }
        if let (Some(&na), Some(&nb)) = (
            net_of.get(&(c.id, "a".into())),
            net_of.get(&(c.id, "b".into())),
        ) {
            let ra = find_uf(&mut net_parent, na);
            let rb = find_uf(&mut net_parent, nb);
            net_parent[ra] = rb;
        }
    }

    let mut island_roots: HashMap<usize, usize> = HashMap::new();
    let mut island_nets: Vec<Vec<usize>> = Vec::new();
    for (nid, members) in net_members.iter().enumerate() {
        let is_tier0 = members.iter().any(|(cid, _)| {
            tier0_comps.iter().any(|c| c.id == *cid)
        });
        if !is_tier0 {
            continue;
        }
        let r = find_uf(&mut net_parent, nid);
        let ii = *island_roots.entry(r).or_insert_with(|| {
            island_nets.push(vec![]);
            island_nets.len() - 1
        });
        island_nets[ii].push(nid);
    }

    let mut out = Vec::<f64>::new();
    let mut heat_hooks = Vec::<MagHeatHook>::new();
    let mut signal_channels = HashMap::new();
    let t0_amb_k = project.study.circuit.t_amb + K0;

    let mut attach_heat = |comp: &crate::model::Component| -> Result<Option<(usize, f64)>, String> {
        let wired = project.connections.iter().any(|con| {
            (con.a.comp == comp.id && con.a.interface == "heat")
                || (con.b.comp == comp.id && con.b.interface == "heat")
        });
        if !wired {
            return Ok(None);
        }
        let ext_idx = if let Some(th) = thermal.as_mut() {
            th.ext_attach(comp.id, "heat")?
        } else {
            None
        };
        let t_k = if let (Some(th), Some(ei)) = (thermal.as_ref(), ext_idx) {
            th.ext_temp(ei)
        } else {
            t0_amb_k
        };
        let idx = heat_hooks.len();
        heat_hooks.push(MagHeatHook::new(comp.id, comp.name.clone(), ext_idx, t_k));
        Ok(Some((idx, t_k - K0)))
    };

    // ----------------------------------------------------------------- Build 0D Islands
    let mut islands = Vec::new();
    for (isl_idx, nets_in_isl) in island_nets.iter().enumerate() {
        let mut ground_nets = HashSet::new();
        let mut isl_comps = Vec::new();
        let mut seen_c = HashSet::new();
        for &nid in nets_in_isl {
            for (cid, _) in &net_members[nid] {
                if let Some(c) = tier0_comps.iter().copied().find(|x| x.id == *cid) {
                    if c.kind == "mag_ground" {
                        ground_nets.insert(nid);
                    }
                    if seen_c.insert(*cid) {
                        isl_comps.push(c);
                    }
                }
            }
        }
        if ground_nets.is_empty() {
            let names: Vec<String> = isl_comps.iter().map(|c| c.name.clone()).collect();
            return Err(format!(
                "magnetic reluctance island ({}) has no Magnetic Reference (mag_ground)",
                names.join(", ")
            ));
        }

        let mut node_map: HashMap<usize, usize> = HashMap::new();
        for &gn in &ground_nets {
            node_map.insert(gn, 0);
        }
        let mut next_node = 1usize;
        for &nid in nets_in_isl {
            node_map.entry(nid).or_insert_with(|| {
                let id = next_node;
                next_node += 1;
                id
            });
        }

        let mut net = ReluctanceNetwork::new(next_node);
        let mut mmfs = Vec::new();
        let mut gaps = Vec::new();
        let mut cores = Vec::new();
        let mut pms = Vec::new();
        let mut probes = Vec::new();
        let mut core_viz = Vec::new();

        for c in isl_comps {
            if c.kind == "mag_ground" {
                continue;
            }
            let p = P { comp: c, project, case };
            let ua = node_map[&net_of[&(c.id, "a".into())]];
            let ub = node_map[&net_of[&(c.id, "b".into())]];
            let (h_idx, temp_c) = match attach_heat(c)? {
                Some((i, tc)) => (Some(i), tc),
                None => (None, project.study.circuit.t_amb),
            };

            match c.kind.as_str() {
                "mag_reluctance" => {
                    let direct = p.choice("model") == "Direct reluctance";
                    let br = if direct {
                        ReluctanceBranch::new_direct(ua, ub, p.num("R_mag")?)
                    } else {
                        let fringing = if p.boolean("fringing") {
                            match p.choice("fringing_model").as_str() {
                                "McLyman" => FringingModel::McLyman { window_len: p.num("window_len")?.max(1e-6) },
                                "Carter" => FringingModel::Carter {
                                    slot_pitch: p.num("slot_pitch")?.max(1e-6),
                                    slot_opening: p.num("slot_opening")?.max(0.0),
                                },
                                _ => FringingModel::SquarePole,
                            }
                        } else {
                            FringingModel::None
                        };
                        let mut rb = ReluctanceBranch::new_geometry(
                            ua,
                            ub,
                            p.num("area")?,
                            p.num("gap")?,
                            fringing,
                        );
                        rb.stroke_scale = p.num("stroke_scale")?;
                        rb.gap_min = p.num("gap_min")?.max(1e-9);
                        rb
                    };
                    let axis = unit3(p.vec3("axis").unwrap_or([0.0, 0.0, 1.0]));
                    let mut target = MotionTarget::None;
                    if let Some(&sid) = shaft_interfaces.get(&(c.id, "shaft".into())).filter(|_| iface_wired(project, c.id, "shaft")) {
                        let gs = cx.ground_shaft()?;
                        let item = cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1)?;
                        let theta0 = cx.sim.shaft_get(sid)[0];
                        target = MotionTarget::Shaft { sid, item, theta0 };
                    } else if let Some(FrameRef::Body(bid)) = mech_interfaces.get(&(c.id, "mech".into())).copied() {
                        let s = cx.sim.body_get(bid);
                        let pos0 = [s[0], s[1], s[2]];
                        let mut fns = [-1i32; 6];
                        for k in 0..6 {
                            let fid = cx.sim.function(0, &[0.0])?;
                            let mut e = [0.0; 3];
                            e[k % 3] = 1.0;
                            // Gap force: world-frame direction applied at the body-fixed reference-frame origin
                            // (local_mode = 2 at [0, 0, 0]). Chrono transforms the application point from Ref to
                            // COM automatically, yielding the exact moment (p_ref - p_com) x F on mesh bodies
                            // with an offset COM, strictly work-conjugate to `body_get` ref-origin motion.
                            cx.sim.body_load_ex(bid, k >= 3, [0.0; 3], e, if k < 3 { 2 } else { 0 }, fid)?;
                            fns[k] = fid;
                        }
                        target = MotionTarget::Body { bid, pos0, fns };
                    }
                    let mut reaction = MotionTarget::None;
                    if let Some(&sid) = shaft_interfaces
                        .get(&(c.id, "stator_shaft".into()))
                        .filter(|_| iface_wired(project, c.id, "stator_shaft"))
                        && !matches!(target, MotionTarget::Shaft { sid: tsid, .. } if tsid == sid)
                    {
                        let gs = cx.ground_shaft()?;
                        let item = cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1)?;
                        let theta0 = cx.sim.shaft_get(sid)[0];
                        reaction = MotionTarget::Shaft { sid, item, theta0 };
                    } else if let Some(set) = set_interfaces.get(&(c.id, "stator_body".into())).cloned() {
                        reaction = MotionTarget::FePart { set };
                    } else if let Some(FrameRef::Body(bid)) = mech_interfaces.get(&(c.id, "stator_body".into())).copied()
                        && !matches!(target, MotionTarget::Body { bid: tbid, .. } if tbid == bid)
                    {
                        let s = cx.sim.body_get(bid);
                        let pos0 = [s[0], s[1], s[2]];
                        let mut fns = [-1i32; 6];
                        for k in 0..6 {
                            let fid = cx.sim.function(0, &[0.0])?;
                            let mut e = [0.0; 3];
                            e[k % 3] = 1.0;
                            cx.sim.body_load_ex(bid, k >= 3, [0.0; 3], e, if k < 3 { 2 } else { 0 }, fid)?;
                            fns[k] = fid;
                        }
                        reaction = MotionTarget::Body { bid, pos0, fns };
                    }
                    let branch_idx = net.add_branch(MagBranch::Reluctance(br));
                    let out_base = out.len();
                    for (lbl, unit) in [
                        ("flux", "Wb"),
                        ("flux density", "T"),
                        ("MMF drop", "A·turns"),
                        ("reluctance", "1/H"),
                        ("gap", "m"),
                        (if matches!(target, MotionTarget::Shaft { .. }) { "torque" } else { "force" },
                         if matches!(target, MotionTarget::Shaft { .. }) { "N·m" } else { "N" }),
                        ("energy", "J"),
                    ] {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    gaps.push(ReluctanceGapLink {
                        branch_idx,
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        axis,
                        target,
                        reaction,
                        last_disp: 0.0,
                        last_force: 0.0,
                        out_base,
                    });
                }
                "mag_core" => {
                    let bh = if p.choice("material") == "Custom" {
                        parse_bh_fn(&p.func("bh_curve"))?
                    } else {
                        BhCurve::preset(&p.choice("material"))
                    };
                    let mut cb = CoreBranch::new(
                        ua,
                        ub,
                        p.num("length")?,
                        p.num("area")?,
                        p.num("k_stack")?,
                        bh.clone(),
                    );
                    cb.temp_c = temp_c;
                    match p.choice("loss_model").as_str() {
                        "Steinmetz" => {
                            cb.loss_model = CoreLossModel::Steinmetz {
                                ks: p.num("ks")?,
                                alpha: p.num("alpha")?,
                                beta: p.num("beta")?,
                            };
                        }
                        "Bertotti" => {
                            cb.loss_model = CoreLossModel::Bertotti {
                                kh: p.num("kh")?,
                                kc: p.num("kc")?,
                                ke: p.num("ke")?,
                                alpha: p.num("alpha")?,
                            };
                        }
                        "Jiles-Atherton" => {
                            let ja = JilesAthertonParams {
                                ms: p.num("Ms")?,
                                a: p.num("a")?,
                                alpha: p.num("alpha_ja")?,
                                k: p.num("k_ja")?,
                                c: p.num("c_ja")?,
                            };
                            cb.ja = Some((ja, JilesAthertonState::new()));
                        }
                        _ => {}
                    }
                    let branch_idx = net.add_branch(MagBranch::Core(cb));
                    let viz_idx = core_viz.len();
                    core_viz.push(CoreBhViz::from_bh_curve(&c.name, &bh, 2e4, 121));
                    let out_base = out.len();
                    for (lbl, unit) in [
                        ("flux", "Wb"),
                        ("flux density", "T"),
                        ("field", "A/m"),
                        ("rel permeability", "-"),
                        ("core loss", "W"),
                        ("temperature", "K"),
                    ] {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    cores.push(CoreBinding {
                        branch_idx,
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        heat_idx: h_idx,
                        viz_idx,
                        out_base,
                        t_hist: Vec::new(),
                        b_hist: Vec::new(),
                    });
                }
                "mag_pm" => {
                    let spec = parse_pm_spec(&p)?;
                    let pb = PmBranch {
                        u: ua,
                        v: ub,
                        length: p.num("length")?.max(1e-6),
                        area: p.num("area")?.max(1e-12),
                        spec,
                        temp_c,
                    };
                    let branch_idx = net.add_branch(MagBranch::Pm(pb));
                    let out_base = out.len();
                    for (lbl, unit) in [
                        ("flux", "Wb"),
                        ("flux density", "T"),
                        ("field", "A/m"),
                        ("demagnetized", "-"),
                    ] {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    pms.push(PmBinding {
                        branch_idx,
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        heat_idx: h_idx,
                        out_base,
                    });
                }
                "mag_mmf" => {
                    let imposed = p.choice("mode") == "Imposed MMF";
                    let mmf_idx = net.mmf_branch_indices().len();
                    let mb = if imposed {
                        MmfBranch::new_imposed(ua, ub, p.func("mmf").eval(0.0))
                    } else {
                        let mut m = MmfBranch::new_winding(
                            ua,
                            ub,
                            p.num("N")?.max(1e-6),
                            p.num("r")?.max(0.0),
                            p.num("l_end")?.max(0.0),
                        );
                        m.alpha_r = p.num("alpha_r")?;
                        m.t_ref = p.num("T_ref")?;
                        m.temp_c = temp_c;
                        m
                    };
                    let branch_idx = net.add_branch(MagBranch::Mmf(mb));
                    let elec_wired = !imposed && circuit_ports.contains_key(&c.id);
                    let out_base = out.len();
                    for (lbl, unit) in [
                        ("flux", "Wb"),
                        ("MMF", "A·turns"),
                        ("current", "A"),
                        ("voltage", "V"),
                        ("back-EMF", "V"),
                        ("copper loss", "W"),
                    ] {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    mmfs.push(MmfBinding {
                        branch_idx,
                        mmf_idx,
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        imposed,
                        i_src: p.func("i_src"),
                        ac_mag: p.num("ac_mag").unwrap_or(1.0),
                        ac_phase_deg: p.num("ac_phase").unwrap_or(0.0),
                        elec_wired,
                        heat_idx: h_idx,
                        out_base,
                    });
                    if imposed {
                        // Also keep mmf FnSpec in i_src slot for time evaluation
                        mmfs.last_mut().unwrap().i_src = p.func("mmf");
                    }
                }
                "mag_flux_probe" => {
                    let area = p.num("area")?.max(1e-12);
                    let branch_idx = net.add_branch(MagBranch::Probe(FluxProbeBranch {
                        u: ua,
                        v: ub,
                        area,
                    }));
                    let out_base = out.len();
                    for (lbl, unit) in [("flux", "Wb"), ("flux density", "T"), ("dΦ/dt", "V")] {
                        let idx = out.len();
                        out.push(0.0);
                        cx.add_channel(&c.name, lbl, unit, Probe::Mag(idx));
                    }
                    signal_channels.insert(c.name.clone(), out_base);
                    probes.push(Probe0dBinding {
                        branch_idx,
                        comp_id: c.id,
                        comp_name: c.name.clone(),
                        out_base,
                    });
                }
                _ => {}
            }
        }

        islands.push(Island0D {
            name: format!("reluctance_island_{isl_idx}"),
            net,
            mmfs,
            gaps,
            cores,
            pms,
            probes,
            last_sol: ReluctanceSolution::default(),
            core_viz,
            viz_frames: Vec::new(),
        });
    }

    // ----------------------------------------------------------------- Build FE Domains (2D/Axi/3D)
    let mut domains = Vec::new();
    for dom_comp in mag_comps
        .iter()
        .copied()
        .filter(|c| matches!(c.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d"))
    {
        let p = P { comp: dom_comp, project, case };
        let dom_net = net_of
            .get(&(dom_comp.id, "domain".into()))
            .copied()
            .unwrap_or(usize::MAX);
        // Find all child components wired to this domain
        let mut child_ids = HashSet::new();
        if dom_net != usize::MAX {
            for (cid, _) in &net_members[dom_net] {
                if *cid != dom_comp.id {
                    child_ids.insert(*cid);
                }
            }
        }
        let children: Vec<&crate::model::Component> = mag_comps
            .iter()
            .copied()
            .filter(|c| child_ids.contains(&c.id))
            .collect();

        let inline_regs = parse_regions_json(dom_comp, &p)?;
        let is_3d = dom_comp.kind == "mag_domain_3d";
        let is_axi = dom_comp.kind == "mag_domain_axi";
        let elem_choice = p.choice("elem");
        let shape = if is_3d {
            if elem_choice == "Tet10" { ElemShape::Tet10 } else { ElemShape::Tet4 }
        } else if elem_choice == "Tri6" {
            ElemShape::Tri6
        } else {
            ElemShape::Tri3
        };
        let size = p.num("size")?.max(1e-5);
        let formulation = p.choice("formulation");
        let harmonic_freq_hz = p.num("freq").unwrap_or(50.0);

        let (mesh, region_names, mut materials, use_total_flags) = build_domain_mesh(
            dom_comp,
            &p,
            if is_3d { 3 } else { 2 },
            shape,
            size,
            &inline_regs,
        )?;
        let mut region_id_by_name: HashMap<String, u32> = HashMap::new();
        for (i, nm) in region_names.iter().enumerate() {
            region_id_by_name.insert(nm.to_ascii_lowercase(), i as u32);
        }

        // Attach domain-level heat if wired
        let dom_heat = attach_heat(dom_comp)?.map(|(hi, _)| hi);

        let mut windings = Vec::new();
        let mut magnets = Vec::new();
        let mut motions = Vec::new();
        let mut probes = Vec::new();
        let mut winding_region_ids = HashSet::new();

        // Parse child magnets first so materials know PmSpec
        for ch in children.iter().copied().filter(|c| c.kind == "mag_magnet") {
            let cp = P { comp: ch, project, case };
            let rids = resolve_region_list(&cp.text("region"), &region_id_by_name);
            let spec = parse_pm_spec(&cp)?;
            let dir_mode = cp.choice("dir_mode");
            let dir = cp.vec3("dir").unwrap_or([0.0, 1.0, 0.0]);
            let pole_pairs = cp.int("pole_pairs").unwrap_or(4);
            let origin = cp.vec3("origin").unwrap_or([0.0; 3]);
            let (h_idx, temp_c) = match attach_heat(ch)? {
                Some((i, tc)) => (Some(i), tc),
                None => (None, project.study.circuit.t_amb),
            };
            for &rid in &rids {
                if let Some(m) = materials.get_mut(rid as usize) {
                    m.bh = BhCurve::linear(spec.mu_rec);
                    m.pm = Some(spec.clone());
                }
            }
            let out_base = out.len();
            for (lbl, unit) in [
                ("mean B", "T"),
                ("min H_parallel", "A/m"),
                ("eddy loss", "W"),
                ("demag margin", "%"),
            ] {
                let idx = out.len();
                out.push(0.0);
                cx.add_channel(&ch.name, lbl, unit, Probe::Mag(idx));
            }
            magnets.push(FeMagnetMeta {
                comp_id: ch.id,
                comp_name: ch.name.clone(),
                region_ids: rids,
                spec,
                dir_mode,
                dir,
                pole_pairs,
                origin,
                heat_idx: h_idx,
                temp_c,
                out_base,
            });
        }

        for ch in children.iter().copied().filter(|c| c.kind == "mag_winding") {
            let cp = P { comp: ch, project, case };
            let rids = resolve_region_list(&cp.text("region"), &region_id_by_name);
            let ret_rids = resolve_region_list(&cp.text("return_region"), &region_id_by_name);
            for &rid in rids.iter().chain(ret_rids.iter()) {
                winding_region_ids.insert(rid);
            }
            let solid = cp.choice("type") == "Solid conductor";
            let turns = cp.num("turns")?.max(1.0);
            let polarity = if cp.int("polarity").unwrap_or(1) >= 0 { 1.0 } else { -1.0 };
            let r_dc = cp.num("r_dc")?.max(0.0);
            let r_end = cp.num("r_end")?.max(0.0);
            let l_end = cp.num("l_end")?.max(0.0);
            let sigma = cp.num("sigma")?.max(0.0);
            let alpha_r = cp.num("alpha_r")?;
            let t_ref = cp.num("T_ref")?;
            let (h_idx, temp_c) = match attach_heat(ch)? {
                Some((i, tc)) => (Some(i), tc),
                None => (None, project.study.circuit.t_amb),
            };
            let elec_wired = circuit_ports.contains_key(&ch.id);
            let out_base = out.len();
            for (lbl, unit) in [
                ("current", "A"),
                ("voltage", "V"),
                ("flux linkage Ψ", "Wb"),
                ("inductance L", "H"),
                ("back-EMF", "V"),
                ("copper loss", "W"),
                ("eddy loss", "W"),
            ] {
                let idx = out.len();
                out.push(0.0);
                cx.add_channel(&ch.name, lbl, unit, Probe::Mag(idx));
            }
            windings.push(FeWindingMeta {
                comp_id: ch.id,
                comp_name: ch.name.clone(),
                winding_idx: windings.len(),
                on_rotor: false,
                band_idx: None,
                turns,
                polarity,
                r_dc,
                r_end,
                l_end,
                sigma,
                alpha_r,
                t_ref,
                temp_c,
                solid,
                elec_wired,
                i_src: cp.func("i_src"),
                ac_mag: cp.num("ac_mag").unwrap_or(1.0),
                ac_phase_deg: cp.num("ac_phase").unwrap_or(0.0),
                heat_idx: h_idx,
                regions: rids,
                return_regions: ret_rids,
                coil_shape: cp.choice("coil_shape"),
                center: cp.vec3("center").unwrap_or([0.0; 3]),
                axis: cp.vec3("axis").unwrap_or([0.0, 0.0, 1.0]),
                radius: cp.num("radius").unwrap_or(0.05),
                r_outer: cp.num("r_outer").unwrap_or(0.06),
                coil_len: cp.num("coil_len").unwrap_or(0.02),
                edge_js_unit: None,
                edge_f_unit: None,
                solve_i: 0.0,
                edge_psi: 0.0,
                last_i: 0.0,
                prev_i: 0.0,
                last_psi: 0.0,
                prev_psi: 0.0,
                has_prev: false,
                out_base,
            });
        }

        let region_kinds: Vec<MagRegionKind> = region_names
            .iter()
            .enumerate()
            .map(|(i, nm)| classify_region_kind(&materials[i], nm, winding_region_ids.contains(&(i as u32))))
            .collect();

        // body, shaft, and FE part each motion link of this domain drives (to tell a stator that is loaded by its own link)
        let link_targets: Vec<(u32, Option<i32>, Option<i32>, Option<Vec<i32>>)> = children
            .iter()
            .filter(|c| c.kind == "mag_motion_link")
            .map(|c| {
                let b = match mech_interfaces.get(&(c.id, "body".into())) {
                    Some(FrameRef::Body(b)) => Some(*b),
                    _ => None,
                };
                let sh = shaft_interfaces
                    .get(&(c.id, "shaft".into()))
                    .copied()
                    .filter(|_| iface_wired(project, c.id, "shaft"));
                let fe = set_interfaces.get(&(c.id, "fe_part".into())).map(|s| s.nodes.clone());
                (c.id, b, sh, fe)
            })
            .collect();
        let mut motion_notes: Vec<String> = Vec::new();
        let mut motion_comp_ids: Vec<u32> = Vec::new();
        for ch in children.iter().copied().filter(|c| c.kind == "mag_motion_link") {
            let cp = P { comp: ch, project, case };
            let rids = resolve_region_list(&cp.text("region"), &region_id_by_name);
            let mut air_rids = resolve_region_list(&cp.text("air_regions"), &region_id_by_name);
            if air_rids.is_empty() {
                for (i, k) in region_kinds.iter().enumerate() {
                    if *k == MagRegionKind::Air {
                        air_rids.push(i as u32);
                    }
                }
            }
            let rotational = cp.choice("motion") == "Rotation";
            let sliding_band = cp.boolean("sliding_band");
            let axis = unit3(cp.vec3("axis").unwrap_or([0.0, 0.0, 1.0]));
            let origin = cp.vec3("origin").unwrap_or([0.0; 3]);
            let sym_mult = cp.num("sym_mult").unwrap_or(1.0).max(1.0);
            let virtual_work = cp.choice("force_method") == "Virtual work";
            let map_fe_loads = cp.boolean("map_fe_loads");

            let target_shaft = if let Some(&sid) = shaft_interfaces.get(&(ch.id, "shaft".into())).filter(|_| iface_wired(project, ch.id, "shaft")) {
                let gs = cx.ground_shaft()?;
                let item = cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1)?;
                // Sliding-band mortar shift is measured relative to the mesh's 0-rad reference pose so a
                // Static study or non-zero initial shaft `angle0` evaluates the field at that pose.
                let th0 = if sliding_band { 0.0 } else { cx.sim.shaft_get(sid)[0] };
                Some((sid, item, th0))
            } else {
                None
            };
            // Six world-frame loads of a wrench on `bid`: the force acts at the fixed world point `origin`, so the
            // mechanics evaluates the lever arm to the center of mass with the current pose; the torque is pure.
            let wrench_loads = |cx: &mut Ctx, bid: i32| -> Result<[i32; 6], String> {
                let mut fns = [-1i32; 6];
                for k in 0..6 {
                    let fid = cx.sim.function(0, &[0.0])?;
                    let mut e = [0.0; 3];
                    e[k % 3] = 1.0;
                    cx.sim.body_load(bid, k >= 3, if k < 3 { origin } else { [0.0; 3] }, e, false, fid)?;
                    fns[k] = fid;
                }
                Ok(fns)
            };
            let mut body_q0 = [1.0, 0.0, 0.0, 0.0];
            let target_body = if let Some(FrameRef::Body(bid)) = mech_interfaces.get(&(ch.id, "body".into())).copied() {
                let s = cx.sim.body_get(bid);
                // For a sliding-band link, reference pose is the mesh zero orientation/origin so an initial
                // rotor angle or linear offset on the wired body is honored in Static and Transient studies.
                let pos0 = if sliding_band && !rotational { origin } else { [s[0], s[1], s[2]] };
                body_q0 = if sliding_band && rotational { [1.0, 0.0, 0.0, 0.0] } else { [s[3], s[4], s[5], s[6]] };
                Some((bid, pos0, wrench_loads(cx, bid)?))
            } else {
                None
            };
            // Reaction on the stator. A part that another link of this domain already loads with its own field
            // wrench, or the moving part itself, is not loaded a second time.
            let loaded_by_other = |bid: Option<i32>, sid: Option<i32>, fe_nodes: Option<&[i32]>| {
                link_targets.iter().any(|(id, b, sh, fe)| {
                    *id != ch.id
                        && ((bid.is_some() && *b == bid)
                            || (sid.is_some() && *sh == sid)
                            || (fe_nodes.is_some() && fe.as_deref() == fe_nodes))
                })
            };
            let reaction_shaft = match shaft_interfaces.get(&(ch.id, "stator_shaft".into())).filter(|_| iface_wired(project, ch.id, "stator_shaft")) {
                Some(&sid) if target_shaft.is_some_and(|t| t.0 == sid) => {
                    motion_notes.push(format!("{}: stator_shaft is the moving shaft; no reaction applied (it would cancel the torque)", ch.name));
                    None
                }
                Some(&sid) if loaded_by_other(None, Some(sid), None) => {
                    motion_notes.push(format!("{}: stator_shaft is already driven by another motion link; no reaction applied (it would be counted twice)", ch.name));
                    None
                }
                Some(&sid) => {
                    let gs = cx.ground_shaft()?;
                    Some((sid, cx.sim.shaft_couple_add(12, sid, gs, -1, &[], -1, -1)?))
                }
                None => None,
            };
            let target_fe = set_interfaces.get(&(ch.id, "fe_part".into())).cloned();
            let reaction_fe = match set_interfaces.get(&(ch.id, "stator_body".into())).cloned() {
                Some(set) if target_fe.as_ref().is_some_and(|t| t.nodes == set.nodes) => {
                    motion_notes.push(format!("{}: stator_body is the moving FE part; no reaction applied (it would cancel the wrench)", ch.name));
                    None
                }
                Some(set) if loaded_by_other(None, None, Some(set.nodes.as_slice())) => {
                    motion_notes.push(format!("{}: stator_body FE part is already driven by another motion link; no reaction applied (it would be counted twice)", ch.name));
                    None
                }
                Some(set) if !set.nodes.is_empty() => Some(set),
                _ => None,
            };
            let mut reaction_node = None;
            let reaction_body = match mech_interfaces.get(&(ch.id, "stator_body".into())).copied() {
                Some(FrameRef::Body(bid)) if target_body.is_some_and(|t| t.0 == bid) => {
                    motion_notes.push(format!("{}: stator_body is the moving body; no reaction applied (it would cancel the wrench)", ch.name));
                    None
                }
                Some(FrameRef::Body(bid)) if loaded_by_other(Some(bid), None, None) => {
                    motion_notes.push(format!("{}: stator_body is already driven by another motion link; no reaction applied (it would be counted twice)", ch.name));
                    None
                }
                Some(FrameRef::Body(bid)) => Some((bid, wrench_loads(cx, bid)?)),
                Some(FrameRef::Node(nid)) => {
                    let s = cx.sim.node_get(nid);
                    reaction_node = Some((nid, [s[0], s[1], s[2]]));
                    None
                }
                _ => None,
            };
            let fe_node_map = if map_fe_loads && let Some(set) = &target_fe && !set.nodes.is_empty() {
                build_fe_node_map(&mesh, &rids, set, is_3d)
            } else {
                Vec::new()
            };

            let out_base = out.len();
            for (lbl, unit) in [
                ("force x", "N"),
                ("force y", "N"),
                ("force z", "N"),
                ("force |F|", "N"),
                ("torque x", "N·m"),
                ("torque y", "N·m"),
                ("torque z", "N·m"),
                ("displacement", if rotational { "rad" } else { "m" }),
                ("velocity", if rotational { "rad/s" } else { "m/s" }),
            ] {
                let idx = out.len();
                out.push(0.0);
                cx.add_channel(&ch.name, lbl, unit, Probe::Mag(idx));
            }
            motion_comp_ids.push(ch.id);
            motions.push(FeMotionMeta {
                comp_name: ch.name.clone(),
                region_ids: rids,
                air_region_ids: air_rids,
                rotational,
                sliding_band,
                on_rotor: false,
                band_idx: None,
                axis,
                origin,
                sym_mult,
                virtual_work,
                map_fe_loads,
                target_shaft,
                target_body,
                body_q0,
                reaction_shaft,
                reaction_body,
                reaction_fe,
                reaction_node,
                target_fe,
                fe_node_map,
                last_load: EmLoad::default(),
                last_disp: 0.0,
                last_vel: 0.0,
                out_base,
            });
        }

        for ch in children.iter().copied().filter(|c| c.kind == "mag_field_probe") {
            let cp = P { comp: ch, project, case };
            let out_base = out.len();
            for (lbl, unit) in [
                ("Bx", "T"),
                ("By", "T"),
                ("Bz", "T"),
                ("|B|", "T"),
                ("|H|", "A/m"),
                ("Jz", "A/m²"),
                // Planar: A_z [Wb/m]. Axisymmetric: flux function r·A_phi = Psi / (2 pi) [Wb] (see `sample_domain_probe`).
                ("Az", if is_axi { "Wb" } else { "Wb/m" }),
                ("signal", "-"),
            ] {
                let idx = out.len();
                out.push(0.0);
                cx.add_channel(&ch.name, lbl, unit, Probe::Mag(idx));
            }
            signal_channels.insert(ch.name.clone(), out_base + 7);
            probes.push(FeProbeMeta {
                comp_name: ch.name.clone(),
                pos: cp.vec3("pos").unwrap_or([0.0; 3]),
                component: cp.choice("component"),
                radius: cp.num("radius").unwrap_or(0.0).max(0.0),
                out_base,
            });
        }

        // Domain summary output channels
        let dom_out_base = out.len();
        for (lbl, unit) in [
            ("stored energy", "J"),
            ("co-energy", "J"),
            ("max |B|", "T"),
            ("total eddy loss", "W"),
            ("total core loss", "W"),
        ] {
            let idx = out.len();
            out.push(0.0);
            cx.add_channel(&dom_comp.name, lbl, unit, Probe::Mag(idx));
        }

        // Construct tier-specific solver
        let mut build_notes: Vec<String> = std::mem::take(&mut motion_notes);
        let solver = if is_axi {
            let mut axi = AxiModel::new(mesh.clone())?;
            for (i, mat) in materials.iter().enumerate() {
                let mut rp = RegionPropAxi {
                    mat: mat.clone(),
                    sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
                    temp_c: project.study.circuit.t_amb,
                    pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
                    j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
                };
                for m in &magnets {
                    if m.region_ids.contains(&(i as u32)) {
                        rp.temp_c = m.temp_c;
                    }
                }
                axi.set_region(i as u32, rp);
            }
            // Per-element PM directions for non-uniform patterns
            let mut elem_pm_dirs = vec![None; axi.elems.len()];
            for (ei, elem) in axi.elems.iter().enumerate() {
                let rid = axi.mesh.elem_region_of(ei);
                if let Some(pm) = magnets.iter().find(|m| m.region_ids.contains(&rid)) {
                    let cx_p = (axi.nodes[elem[0]][0] + axi.nodes[elem[1]][0] + axi.nodes[elem[2]][0]) / 3.0;
                    let cy_p = (axi.nodes[elem[0]][1] + axi.nodes[elem[1]][1] + axi.nodes[elem[2]][1]) / 3.0;
                    elem_pm_dirs[ei] = Some(compute_pm_dir_2d(
                        &pm.dir_mode,
                        pm.dir,
                        pm.pole_pairs,
                        pm.origin,
                        [cx_p, cy_p],
                    ));
                }
            }
            axi.set_elem_pm_dirs(elem_pm_dirs)?;

            // Outer boundary condition (skip axis r = 0 which AxiModel pins automatically)
            let edges: Vec<[u32; 3]> = outer_boundary_edges_2d(&axi.mesh)
                .into_iter()
                .filter(|&ed| {
                    let r0 = axi.nodes[ed[0] as usize][0];
                    let r1 = axi.nodes[ed[1] as usize][0];
                    r0 > 1e-9 || r1 > 1e-9
                })
                .collect();
            if p.choice("air_bc") == "Kelvin far-field" && !edges.is_empty() {
                axi.add_bc(BcAxi::KelvinRobin { edges, z_center: 0.0, radius: None });
            } else {
                let nodes: Vec<u32> = outer_boundary_nodes(&axi.mesh)
                    .into_iter()
                    .filter(|&n| axi.nodes[n as usize][0] > 1e-9)
                    .collect();
                let nlen = nodes.len();
                axi.add_bc(BcAxi::Dirichlet { nodes, values: vec![0.0; nlen] });
            }

            for (wi, w) in windings.iter_mut().enumerate() {
                let mut arms: Vec<(u32, f64)> = w.regions.iter().map(|&r| (r, w.polarity)).collect();
                arms.extend(w.return_regions.iter().map(|&r| (r, -w.polarity)));
                let wa = WindingAxi {
                    name: w.comp_name.clone(),
                    arms,
                    turns: w.turns,
                    solid: w.solid,
                    sigma: w.sigma,
                    r_dc: w.r_dc,
                    r_end: w.r_end,
                    l_end: w.l_end,
                    alpha_r: w.alpha_r,
                    t_ref: w.t_ref,
                    temp_c: w.temp_c,
                };
                w.winding_idx = axi.add_winding(wa);
                let _ = wi;
            }
            axi.prepare()?;
            DomainSolver::Axi {
                model: axi,
                last_sol: AxiSolution::default(),
                frames: Vec::new(),
            }
        } else if !is_3d {
            // 2D Planar (standard Fem2dModel, single SlidingModel2D, or MultiSlidingModel2D)
            let depth = p.num("depth")?.max(1e-6);
            let sliding_links: Vec<(usize, &crate::model::Component)> = motions
                .iter()
                .enumerate()
                .filter(|(_, m)| m.sliding_band)
                .filter_map(|(mi, _)| {
                    let cid = motion_comp_ids[mi];
                    children.iter().copied().find(|c| c.id == cid).map(|c| (mi, c))
                })
                .collect();

            if sliding_links.len() == 1 {
                let (sliding_motion_idx, sl_comp) = sliding_links[0];
                let sp = P { comp: sl_comp, project, case };
                let r_rids = {
                    let t = sp.text("rotor_region");
                    let v = resolve_region_list(&t, &region_id_by_name);
                    if v.is_empty() {
                        resolve_region_list(&sp.text("region"), &region_id_by_name)
                    } else {
                        v
                    }
                };
                let (stator_mesh, rotor_mesh, stator_edges, rotor_edges, s_map, r_map) =
                    split_sliding_meshes(&mesh, &r_rids)?;
                // Tag each motion link with rotor/stator ownership and remap `fe_node_map` into compacted sub-mesh indices.
                let r_set_map: HashSet<u32> = r_rids.iter().copied().collect();
                for (mi, mot) in motions.iter_mut().enumerate() {
                    let on_rotor = mi == sliding_motion_idx || mot.region_ids.iter().any(|rid| r_set_map.contains(rid));
                    mot.on_rotor = on_rotor;
                    mot.band_idx = on_rotor.then_some(0);
                    if mot.fe_node_map.is_empty() {
                        continue;
                    }
                    let nmap = if on_rotor { &r_map } else { &s_map };
                    mot.fe_node_map = std::mem::take(&mut mot.fe_node_map)
                        .into_iter()
                        .filter_map(|(old_idx, targets)| {
                            nmap.get(&(old_idx as u32)).map(|&ni| (ni as usize, targets))
                        })
                        .collect();
                }
                let mut stator = Fem2dModel::new(stator_mesh, depth)?;
                let mut rotor = Fem2dModel::new(rotor_mesh, depth)?;

                for (i, mat) in materials.iter().enumerate() {
                    let mut rp = RegionProp2D {
                        mat: mat.clone(),
                        sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
                        j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                    stator.set_region(i as u32, rp.clone());
                    rotor.set_region(i as u32, rp);
                }

                // Set element PM dirs on both sub-meshes
                let fill_pm_dirs = |m: &mut Fem2dModel| -> Result<(), String> {
                    let mut dirs = vec![None; m.elems.len()];
                    for (ei, elem) in m.elems.iter().enumerate() {
                        let rid = m.mesh.elem_region_of(ei);
                        if let Some(pm) = magnets.iter().find(|pm| pm.region_ids.contains(&rid)) {
                            let cx_p = (m.nodes[elem[0]][0] + m.nodes[elem[1]][0] + m.nodes[elem[2]][0]) / 3.0;
                            let cy_p = (m.nodes[elem[0]][1] + m.nodes[elem[1]][1] + m.nodes[elem[2]][1]) / 3.0;
                            dirs[ei] = Some(compute_pm_dir_2d(
                                &pm.dir_mode,
                                pm.dir,
                                pm.pole_pairs,
                                pm.origin,
                                [cx_p, cy_p],
                            ));
                        }
                    }
                    m.set_elem_pm_dirs(dirs)
                };
                fill_pm_dirs(&mut stator)?;
                fill_pm_dirs(&mut rotor)?;

                // Outer boundary on stator only (excluding shared sliding edges, including Tri6 mid-edge nodes)
                let shared_s_nodes: HashSet<u32> = stator_edges
                    .iter()
                    .flat_map(|e| e.iter().copied().filter(|&n| n != u32::MAX))
                    .collect();
                let outer_s_nodes: Vec<u32> = outer_boundary_nodes(&stator.mesh)
                    .into_iter()
                    .filter(|n| !shared_s_nodes.contains(n))
                    .collect();
                let nlen = outer_s_nodes.len();
                if nlen > 0 {
                    stator.add_bc(Bc2D::Dirichlet { nodes: outer_s_nodes, values: vec![0.0; nlen] });
                }

                // Assign windings to stator or rotor
                let r_set: HashSet<u32> = r_rids.iter().copied().collect();
                for w in windings.iter_mut() {
                    let on_rot = w.regions.iter().any(|r| r_set.contains(r));
                    w.on_rotor = on_rot;
                    w.band_idx = on_rot.then_some(0);
                    let mut arms: Vec<(u32, f64)> = w.regions.iter().map(|&r| (r, w.polarity)).collect();
                    arms.extend(w.return_regions.iter().map(|&r| (r, -w.polarity)));
                    let w2 = Winding2D {
                        name: w.comp_name.clone(),
                        arms,
                        turns: w.turns,
                        solid: w.solid,
                        sigma: w.sigma,
                        r_dc: w.r_dc,
                        r_end: w.r_end,
                        l_end: w.l_end,
                        alpha_r: w.alpha_r,
                        t_ref: w.t_ref,
                        temp_c: w.temp_c,
                    };
                    w.winding_idx = if on_rot { rotor.add_winding(w2) } else { stator.add_winding(w2) };
                }

                let origin = sp.vec3("origin").unwrap_or([0.0; 3]);
                let sym_mult = sp.num("sym_mult").unwrap_or(1.0).max(1.0);
                let geom = if sp.choice("motion") == "Rotation" {
                    SlidingGeometry::Circular {
                        center: [origin[0], origin[1]],
                        radius: sp.num("gap_radius")?.max(1e-6),
                        period_rad: 2.0 * PI / sym_mult,
                        anti_periodic: false,
                    }
                } else {
                    let ax = unit3(sp.vec3("axis").unwrap_or([1.0, 0.0, 0.0]));
                    SlidingGeometry::Linear {
                        origin: [origin[0], origin[1]],
                        tangent: [ax[0], ax[1]],
                        period_len: None,
                        anti_periodic: false,
                    }
                };
                let mut sm = SlidingModel2D::new(
                    stator,
                    rotor,
                    SlidingInterface { geom, stator_edges, rotor_edges },
                );
                sm.prepare()?;
                let s_reg_names: Vec<String> = region_names.clone();
                let s_reg_kinds: Vec<MagRegionKind> = region_kinds.clone();
                DomainSolver::PlanarSliding {
                    model: sm,
                    last_stator: Fem2dSolution::default(),
                    last_rotor: Fem2dSolution::default(),
                    stator_frames: Vec::new(),
                    rotor_frames: Vec::new(),
                    stator_region_names: s_reg_names.clone(),
                    stator_region_kinds: s_reg_kinds.clone(),
                    rotor_region_names: s_reg_names,
                    rotor_region_kinds: s_reg_kinds,
                    shift: 0.0,
                    sliding_motion_idx,
                }
            } else if sliding_links.len() >= 2 {
                let nb = sliding_links.len();
                let mut band_rids: Vec<Vec<u32>> = Vec::with_capacity(nb);
                let mut motion_indices: Vec<usize> = Vec::with_capacity(nb);
                for &(mi, sl_comp) in &sliding_links {
                    let sp = P { comp: sl_comp, project, case };
                    let r_rids = {
                        let t = sp.text("rotor_region");
                        let v = resolve_region_list(&t, &region_id_by_name);
                        if v.is_empty() {
                            resolve_region_list(&sp.text("region"), &region_id_by_name)
                        } else {
                            v
                        }
                    };
                    band_rids.push(r_rids);
                    motion_indices.push(mi);
                }
                let (stator_mesh, mover_meshes, stator_edges_all, mover_edges_all, s_map, mover_maps) =
                    split_multi_sliding_meshes(&mesh, &band_rids)?;
                let band_sets: Vec<HashSet<u32>> = band_rids.iter().map(|v| v.iter().copied().collect()).collect();
                for (mi, mot) in motions.iter_mut().enumerate() {
                    let b_idx = motion_indices
                        .iter()
                        .position(|&m_idx| m_idx == mi)
                        .or_else(|| {
                            band_sets
                                .iter()
                                .position(|bs| mot.region_ids.iter().any(|rid| bs.contains(rid)))
                        });
                    mot.on_rotor = b_idx.is_some();
                    mot.band_idx = b_idx;
                    if mot.fe_node_map.is_empty() {
                        continue;
                    }
                    let nmap = match b_idx {
                        Some(k) => &mover_maps[k],
                        None => &s_map,
                    };
                    mot.fe_node_map = std::mem::take(&mut mot.fe_node_map)
                        .into_iter()
                        .filter_map(|(old_idx, targets)| {
                            nmap.get(&(old_idx as u32)).map(|&ni| (ni as usize, targets))
                        })
                        .collect();
                }

                let mut stator = Fem2dModel::new(stator_mesh, depth)?;
                let mut movers: Vec<Fem2dModel> = Vec::with_capacity(nb);
                for mm in mover_meshes {
                    movers.push(Fem2dModel::new(mm, depth)?);
                }

                for (i, mat) in materials.iter().enumerate() {
                    let mut rp = RegionProp2D {
                        mat: mat.clone(),
                        sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
                        j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                    stator.set_region(i as u32, rp.clone());
                    for mv in &mut movers {
                        mv.set_region(i as u32, rp.clone());
                    }
                }

                let fill_pm_dirs = |m: &mut Fem2dModel| -> Result<(), String> {
                    let mut dirs = vec![None; m.elems.len()];
                    for (ei, elem) in m.elems.iter().enumerate() {
                        let rid = m.mesh.elem_region_of(ei);
                        if let Some(pm) = magnets.iter().find(|pm| pm.region_ids.contains(&rid)) {
                            let cx_p = (m.nodes[elem[0]][0] + m.nodes[elem[1]][0] + m.nodes[elem[2]][0]) / 3.0;
                            let cy_p = (m.nodes[elem[0]][1] + m.nodes[elem[1]][1] + m.nodes[elem[2]][1]) / 3.0;
                            dirs[ei] = Some(compute_pm_dir_2d(
                                &pm.dir_mode,
                                pm.dir,
                                pm.pole_pairs,
                                pm.origin,
                                [cx_p, cy_p],
                            ));
                        }
                    }
                    m.set_elem_pm_dirs(dirs)
                };
                fill_pm_dirs(&mut stator)?;
                for mv in &mut movers {
                    fill_pm_dirs(mv)?;
                }

                let shared_s_nodes: HashSet<u32> = stator_edges_all
                    .iter()
                    .flat_map(|edges| {
                        edges
                            .iter()
                            .flat_map(|e| e.iter().copied().filter(|&n| n != u32::MAX))
                    })
                    .collect();
                let outer_s_nodes: Vec<u32> = outer_boundary_nodes(&stator.mesh)
                    .into_iter()
                    .filter(|n| !shared_s_nodes.contains(n))
                    .collect();
                let nlen = outer_s_nodes.len();
                if nlen > 0 {
                    stator.add_bc(Bc2D::Dirichlet { nodes: outer_s_nodes, values: vec![0.0; nlen] });
                }

                for w in windings.iter_mut() {
                    let b_idx = band_sets
                        .iter()
                        .position(|bs| w.regions.iter().any(|r| bs.contains(r)));
                    w.on_rotor = b_idx.is_some();
                    w.band_idx = b_idx;
                    let mut arms: Vec<(u32, f64)> = w.regions.iter().map(|&r| (r, w.polarity)).collect();
                    arms.extend(w.return_regions.iter().map(|&r| (r, -w.polarity)));
                    let w2 = Winding2D {
                        name: w.comp_name.clone(),
                        arms,
                        turns: w.turns,
                        solid: w.solid,
                        sigma: w.sigma,
                        r_dc: w.r_dc,
                        r_end: w.r_end,
                        l_end: w.l_end,
                        alpha_r: w.alpha_r,
                        t_ref: w.t_ref,
                        temp_c: w.temp_c,
                    };
                    w.winding_idx = match b_idx {
                        Some(k) => movers[k].add_winding(w2),
                        None => stator.add_winding(w2),
                    };
                }

                let mut interfaces = Vec::with_capacity(nb);
                for (k, &(_, sl_comp)) in sliding_links.iter().enumerate() {
                    let sp = P { comp: sl_comp, project, case };
                    let origin = sp.vec3("origin").unwrap_or([0.0; 3]);
                    let sym_mult = sp.num("sym_mult").unwrap_or(1.0).max(1.0);
                    let geom = if sp.choice("motion") == "Rotation" {
                        SlidingGeometry::Circular {
                            center: [origin[0], origin[1]],
                            radius: sp.num("gap_radius")?.max(1e-6),
                            period_rad: 2.0 * PI / sym_mult,
                            anti_periodic: false,
                        }
                    } else {
                        let ax = unit3(sp.vec3("axis").unwrap_or([1.0, 0.0, 0.0]));
                        SlidingGeometry::Linear {
                            origin: [origin[0], origin[1]],
                            tangent: [ax[0], ax[1]],
                            period_len: None,
                            anti_periodic: false,
                        }
                    };
                    interfaces.push(SlidingInterface {
                        geom,
                        stator_edges: stator_edges_all[k].clone(),
                        rotor_edges: mover_edges_all[k].clone(),
                    });
                }
                let mut msm = MultiSlidingModel2D::new(stator, movers, interfaces);
                msm.prepare()?;
                DomainSolver::PlanarMultiSliding {
                    model: msm,
                    last_stator: Fem2dSolution::default(),
                    last_movers: vec![Fem2dSolution::default(); nb],
                    stator_frames: Vec::new(),
                    mover_frames: vec![Vec::new(); nb],
                    region_names: region_names.clone(),
                    region_kinds: region_kinds.clone(),
                    shifts: vec![0.0; nb],
                    motion_indices,
                }
            } else {
                let mut fem = Fem2dModel::new(mesh.clone(), depth)?;
                for (i, mat) in materials.iter().enumerate() {
                    let mut rp = RegionProp2D {
                        mat: mat.clone(),
                        sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
                        j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                    fem.set_region(i as u32, rp);
                }
                let mut elem_pm_dirs = vec![None; fem.elems.len()];
                for (ei, elem) in fem.elems.iter().enumerate() {
                    let rid = fem.mesh.elem_region_of(ei);
                    if let Some(pm) = magnets.iter().find(|m| m.region_ids.contains(&rid)) {
                        let cx_p = (fem.nodes[elem[0]][0] + fem.nodes[elem[1]][0] + fem.nodes[elem[2]][0]) / 3.0;
                        let cy_p = (fem.nodes[elem[0]][1] + fem.nodes[elem[1]][1] + fem.nodes[elem[2]][1]) / 3.0;
                        elem_pm_dirs[ei] = Some(compute_pm_dir_2d(
                            &pm.dir_mode,
                            pm.dir,
                            pm.pole_pairs,
                            pm.origin,
                            [cx_p, cy_p],
                        ));
                    }
                }
                fem.set_elem_pm_dirs(elem_pm_dirs)?;

                if p.choice("air_bc") == "Kelvin far-field" {
                    let edges = outer_boundary_edges_2d(&fem.mesh);
                    fem.add_bc(Bc2D::KelvinRobin { edges, center: [0.0, 0.0], radius: None });
                } else {
                    let nodes = outer_boundary_nodes(&fem.mesh);
                    let nlen = nodes.len();
                    fem.add_bc(Bc2D::Dirichlet { nodes, values: vec![0.0; nlen] });
                }
                for w in windings.iter_mut() {
                    let mut arms: Vec<(u32, f64)> = w.regions.iter().map(|&r| (r, w.polarity)).collect();
                    arms.extend(w.return_regions.iter().map(|&r| (r, -w.polarity)));
                    let w2 = Winding2D {
                        name: w.comp_name.clone(),
                        arms,
                        turns: w.turns,
                        solid: w.solid,
                        sigma: w.sigma,
                        r_dc: w.r_dc,
                        r_end: w.r_end,
                        l_end: w.l_end,
                        alpha_r: w.alpha_r,
                        t_ref: w.t_ref,
                        temp_c: w.temp_c,
                    };
                    w.winding_idx = fem.add_winding(w2);
                }
                fem.prepare()?;
                DomainSolver::Planar {
                    model: fem,
                    last_sol: Fem2dSolution::default(),
                    frames: Vec::new(),
                }
            }
        } else {
            // 3D Domain: Scalar potential (Tier 2a) vs Edge elements H(curl) (Tier 2b)
            let use_edge = p.choice("solver").starts_with("Edge");
            if !use_edge {
                let mut region_specs = Vec::with_capacity(materials.len());
                for (i, _mat) in materials.iter().enumerate() {
                    let mut spec = ScalarRegionSpec {
                        material_idx: i,
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).unwrap_or([0.0, 0.0, 1.0]),
                        use_total_potential: use_total_flags.get(i).copied().unwrap_or(false),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            spec.temp_c = m.temp_c;
                            spec.pm_dir = m.dir;
                            spec.use_total_potential = true;
                        }
                    }
                    region_specs.push(spec);
                }
                let has_iron_or_pm = region_specs.iter().any(|s| s.use_total_potential);
                let has_coils = !windings.is_empty();
                let formulation_3d = match (has_iron_or_pm, has_coils) {
                    (true, true) => ScalarFormulation::TwoPotential,
                    (false, true) => ScalarFormulation::ReducedPhiR,
                    _ => ScalarFormulation::TotalPhiM,
                };
                let dirichlet = if p.choice("air_bc").starts_with("Dirichlet") {
                    outer_boundary_nodes(&mesh)
                        .into_iter()
                        .map(|node| ScalarDirichletBc { node, value: 0.0 })
                        .collect()
                } else {
                    vec![]
                };
                DomainSolver::Scalar3D {
                    mesh,
                    materials,
                    region_specs,
                    dirichlet,
                    formulation: formulation_3d,
                    last_sol: ScalarResult {
                        phi: vec![],
                        interface_psi: vec![],
                        elem_h: vec![],
                        elem_b: vec![],
                        node_h: vec![],
                        node_b: vec![],
                        energy: 0.0,
                        coenergy: 0.0,
                        max_b: 0.0,
                        newton_iters: 0,
                        residual_norm: 0.0,
                        interface_loop_residual: 0.0,
                    },
                    frames: Vec::new(),
                }
            } else {
                if mesh.shape != ElemShape::Tet4 {
                    return Err(format!(
                        "{}: 3D H(curl) edge elements require Tet4 meshes (choose Tet4 in Element order)",
                        dom_comp.name
                    ));
                }
                let edge_mesh = EdgeMesh::from_tet4_mesh(&mesh)?;
                let mut region_specs = Vec::with_capacity(materials.len());
                for (i, _) in materials.iter().enumerate() {
                    let mut spec = EdgeRegionSpec {
                        material_idx: i,
                        temp_c: project.study.circuit.t_amb,
                        pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).unwrap_or([0.0, 0.0, 1.0]),
                    };
                    for m in &magnets {
                        if m.region_ids.contains(&(i as u32)) {
                            spec.temp_c = m.temp_c;
                            spec.pm_dir = m.dir;
                        }
                    }
                    region_specs.push(spec);
                }
                let gauge = match p.choice("gauge").as_str() {
                    "Regularized" => EdgeGauge::Regularized { eps_rel: 1e-6 },
                    "Tree-cotree + reg" => EdgeGauge::TreeCotreePlusReg { eps_rel: 1e-6 },
                    _ => EdgeGauge::TreeCotree,
                };
                let ams_cg = matches!(gauge, EdgeGauge::Regularized { .. }) && p.choice("edge_linear") == "CG + AMS";
                let dirichlet_a = if p.choice("air_bc").starts_with("Dirichlet") {
                    edge_mesh
                        .boundary_edges
                        .iter()
                        .enumerate()
                        .filter_map(|(ei, &is_b)| is_b.then_some(EdgeDirichletBc { edge: ei, value: 0.0 }))
                        .collect()
                } else {
                    vec![]
                };
                for w in windings.iter_mut() {
                    if w.coil_shape != "Region / Mesh" && !w.coil_shape.is_empty() {
                        build_notes.push(format!(
                            "{}: winding '{}' has the analytic coil shape '{}', a Biot-Savart source of the scalar potential solver; \
                             the edge solver drives only Region / Mesh windings, so this winding carries no current",
                            dom_comp.name, w.comp_name, w.coil_shape
                        ));
                        continue;
                    }
                    let mut all_r = w.regions.clone();
                    all_r.extend_from_slice(&w.return_regions);
                    match build_solenoidal_coil_for_3d_region(
                        &mesh,
                        &edge_mesh,
                        &all_r,
                        w.axis,
                        w.center,
                        w.turns,
                        w.polarity,
                    ) {
                        Ok(js) => {
                            w.edge_f_unit = edge_unit_load_vector(&mesh, &edge_mesh, &js).ok();
                            w.edge_js_unit = Some(js);
                        }
                        Err(e) => build_notes.push(format!(
                            "{}: winding '{}' has no current density, its field is zero: {e}",
                            dom_comp.name, w.comp_name
                        )),
                    }
                }
                let transient = EdgeTransientSolver::new(edge_mesh.n_edges(), mesh.nodes.len());
                DomainSolver::Edge3D {
                    mesh,
                    edge_mesh,
                    materials,
                    region_specs,
                    gauge,
                    ams_cg,
                    dirichlet_a,
                    transient,
                    last_b: vec![],
                    last_h: vec![],
                    last_je: vec![],
                    last_loss: vec![],
                    last_energy: 0.0,
                    last_coenergy: 0.0,
                    last_eddy_loss: 0.0,
                    last_max_b: 0.0,
                    frames: Vec::new(),
                }
            }
        };

        if matches!(solver, DomainSolver::Scalar3D { .. }) {
            for w in windings.iter().filter(|w| w.coil_shape == "Region / Mesh" || w.coil_shape.is_empty()) {
                build_notes.push(format!(
                    "{}: winding '{}' is a Region / Mesh winding, which needs the edge (vector potential) formulation in 3D; \
                     the scalar potential solver drives only Circular loop, Coaxial solenoid and Rect loop windings, so this winding carries no current",
                    dom_comp.name, w.comp_name
                ));
            }
        }

        domains.push(FeDomain {
            comp_id: dom_comp.id,
            comp_name: dom_comp.name.clone(),
            kind: dom_comp.kind.clone(),
            formulation,
            harmonic_freq_hz,
            region_names,
            region_kinds,
            region_id_by_name,
            solver,
            windings,
            magnets,
            motions,
            probes,
            heat_idx: dom_heat,
            last_core_loss_w: 0.0,
            last_inductance: vec![],
            out_base: dom_out_base,
            notes: build_notes,
            ams_fallback_noted: false,
        });
    }

    let pure = project.components.iter().all(|c| {
        is_magnetic(&c.kind)
            || crate::circuit::is_circuit(&c.kind)
            || crate::thermal_net::is_thermal(&c.kind)
            || crate::control::is_control(&c.kind)
    });

    cx.log.push(format!(
        "magnetics: {} 0D reluctance island(s), {} FE domain(s), {} output channel(s)",
        islands.len(),
        domains.len(),
        out.len()
    ));

    let mut rt = MagRuntime {
        islands,
        domains,
        heat_hooks,
        circuit_ports,
        out,
        pure,
        signal_channels,
        layout: build_mag_net_layout(project),
        last_t: 0.0,
    };

    // Solve initial t = 0 magnetostatic operating point using actual initial body/shaft poses
    // and circuit DC operating currents (ignoring `i_src` on electrically wired windings).
    if let Some(circ_rt) = circuit.as_ref() {
        rt.solve_static_with_circuit(&circ_rt.circuit, &mut cx.sim)?;
    } else {
        rt.sync_0d_motion(&mut cx.sim);
        rt.sync_fe_motion(&mut cx.sim);
        rt.solve_static(0.0)?;
        rt.push_forces_to_chrono(&mut cx.sim)?;
        rt.collect_channels();
    }

    Ok(Some(rt))
}

// ===================================================================================================
// Solving, Co-Simulation Stepping, Channels, Visualization, Metrics & LUT Extraction
// ===================================================================================================

impl MagRuntime {
    /// Reads displacement `disp` [m or rad] for each 0D `mag_reluctance` motion link from Chrono.
    /// When `stator_body` or `stator_shaft` is wired, computes the relative motion `(mover - stator)`.
    fn sync_0d_motion(&mut self, sim: &mut crate::chrono::Sim) {
        for isl in &mut self.islands {
            for g in &mut isl.gaps {
                let mover_disp = match &g.target {
                    MotionTarget::Shaft { sid, theta0, .. } => sim.shaft_get(*sid)[0] - *theta0,
                    MotionTarget::Body { bid, pos0, .. } => {
                        let b = sim.body_get(*bid);
                        let dx = [b[0] - pos0[0], b[1] - pos0[1], b[2] - pos0[2]];
                        dot3(dx, g.axis)
                    }
                    _ => continue,
                };
                let stator_disp = match &g.reaction {
                    MotionTarget::Shaft { sid, theta0, .. } => sim.shaft_get(*sid)[0] - *theta0,
                    MotionTarget::Body { bid, pos0, .. } => {
                        let b = sim.body_get(*bid);
                        let dx = [b[0] - pos0[0], b[1] - pos0[1], b[2] - pos0[2]];
                        dot3(dx, g.axis)
                    }
                    _ => 0.0,
                };
                g.last_disp = mover_disp - stator_disp;
            }
        }
    }

    /// Reads displacement & velocity for every FE `mag_motion_link` from Chrono and updates
    /// sliding-band shifts (respecting the sign of `axis` and matching each band to its link).
    fn sync_fe_motion(&mut self, sim: &mut crate::chrono::Sim) {
        for dom in &mut self.domains {
            for mot in &mut dom.motions {
                if let Some((sid, _, th0)) = mot.target_shaft {
                    let s = sim.shaft_get(sid);
                    let mut disp = s[0] - th0;
                    let mut vel = s[1];
                    if mot.sliding_band
                        && let Some((rsid, _)) = mot.reaction_shaft
                    {
                        let rs = sim.shaft_get(rsid);
                        disp -= rs[0];
                        vel -= rs[1];
                    }
                    mot.last_disp = disp;
                    mot.last_vel = vel;
                } else if let Some((bid, pos0, _)) = mot.target_body {
                    let b = sim.body_get(bid);
                    let dx = [b[0] - pos0[0], b[1] - pos0[1], b[2] - pos0[2]];
                    if mot.rotational {
                        // Angle about `axis` since `body_q0`, continuous over several turns
                        let q = [b[3], b[4], b[5], b[6]];
                        let mut ang = wrench::angle_about_axis(q, mot.body_q0, mot.axis);
                        let mut vel = dot3([b[10], b[11], b[12]], mot.axis);
                        if mot.sliding_band
                            && let Some((rbid, _)) = mot.reaction_body
                        {
                            let rb = sim.body_get(rbid);
                            let rq = [rb[3], rb[4], rb[5], rb[6]];
                            ang -= wrench::angle_about_axis(rq, [1.0, 0.0, 0.0, 0.0], mot.axis);
                            vel -= dot3([rb[10], rb[11], rb[12]], mot.axis);
                        }
                        mot.last_disp = wrench::unwrap_angle(ang, mot.last_disp);
                        mot.last_vel = vel;
                    } else {
                        let mut disp = dot3(dx, mot.axis);
                        let mut vel = dot3([b[7], b[8], b[9]], mot.axis);
                        if mot.sliding_band
                            && let Some((rbid, _)) = mot.reaction_body
                        {
                            let rb = sim.body_get(rbid);
                            let rdx = [rb[0] - mot.origin[0], rb[1] - mot.origin[1], rb[2] - mot.origin[2]];
                            disp -= dot3(rdx, mot.axis);
                            vel -= dot3([rb[7], rb[8], rb[9]], mot.axis);
                        }
                        mot.last_disp = disp;
                        mot.last_vel = vel;
                    }
                }
            }
            match &mut dom.solver {
                DomainSolver::PlanarSliding { model, shift, sliding_motion_idx, .. } => {
                    if let Some(mot) = dom.motions.get(*sliding_motion_idx) {
                        *shift = sliding_shift_for_motion(&model.interface.geom, mot);
                    }
                }
                DomainSolver::PlanarMultiSliding { model, shifts, motion_indices, .. } => {
                    for (k, &mi) in motion_indices.iter().enumerate() {
                        if let (Some(mot), Some(iface), Some(sh)) =
                            (dom.motions.get(mi), model.interfaces.get(k), shifts.get_mut(k))
                        {
                            *sh = sliding_shift_for_motion(&iface.geom, mot);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn branch_disps_for(isl: &Island0D) -> Vec<f64> {
        let mut disps = vec![0.0; isl.net.branches.len()];
        for g in &isl.gaps {
            disps[g.branch_idx] = g.last_disp;
        }
        disps
    }

    /// Reads winding port currents from the electrical `Circuit` (or falls back to `i_src(t)`).
    fn port_current(circuit: Option<&Circuit>, port: &MagCircuitPort) -> f64 {
        let Some(c) = circuit else { return 0.0 };
        let br = c.n_nodes - 1 + c.elems[port.v_elem].br;
        c.x.get(br).copied().unwrap_or(0.0)
    }

    fn port_voltage(circuit: Option<&Circuit>, port: &MagCircuitPort) -> f64 {
        let Some(c) = circuit else { return 0.0 };
        let vp = if port.p == 0 { 0.0 } else { c.x.get(port.p - 1).copied().unwrap_or(0.0) };
        let vn = if port.n == 0 { 0.0 } else { c.x.get(port.n - 1).copied().unwrap_or(0.0) };
        vp - vn
    }

    /// Stamps implicit Thevenin companion $(Z_{\text{th}}, V_{\text{hist}})$ into `circuit` before
    /// `circuit.advance(dt)` so switching power electronics and magnetic windings converge without
    /// algebraic-loop lag.
    pub fn prepare_circuit_ports(
        &mut self,
        t0: f64,
        dt: f64,
        circuit: &mut Circuit,
        sim: &mut crate::chrono::Sim,
    ) -> Result<(), String> {
        self.sync_0d_motion(sim);
        let cf = Coef::be(dt.max(1e-12));

        // Tier 0 islands: exact incremental companion port matrix
        for isl in &mut self.islands {
            let disps = Self::branch_disps_for(isl);
            let mut cur_all = Vec::with_capacity(isl.mmfs.len());
            let mut wired_ports = Vec::new();
            for m in &isl.mmfs {
                if m.imposed {
                    cur_all.push(0.0);
                } else if m.elec_wired && let Some(port) = self.circuit_ports.get(&m.comp_id) {
                    let i_val = Self::port_current(Some(circuit), port);
                    cur_all.push(i_val);
                    wired_ports.push((m.comp_id, i_val));
                } else {
                    cur_all.push(m.i_src.eval(t0));
                }
            }
            if wired_ports.is_empty() {
                continue;
            }
            let comp = isl.net.eval_companion_port(cf, dt, &disps, &cur_all)?;
            for (j, &(cid, _)) in wired_ports.iter().enumerate() {
                let port = &self.circuit_ports[&cid];
                let r_diag = comp.z_th[j][j].max(1e-6);
                let mut v_off = comp.v_hist[j];
                for (k, &(_, ik)) in wired_ports.iter().enumerate() {
                    if k != j {
                        v_off += comp.z_th[j][k] * ik;
                    }
                }
                if let Kind::R { r, r0, .. } = &mut circuit.elems[port.r_elem].kind {
                    *r = r_diag;
                    *r0 = r_diag;
                }
                if let Kind::V(src) = &mut circuit.elems[port.v_elem].kind {
                    src.wave = Waveform::Dc(v_off);
                    src.last = v_off;
                }
            }
        }

        // Tier 1/2 FE domains: L_diff companion + PM/motional back-EMF or R(T) + a0*L_end
        for dom in &mut self.domains {
            let lmat = &dom.last_inductance;
            let mut wired_indices = Vec::new();
            for (wi, w) in dom.windings.iter().enumerate() {
                if w.elec_wired && let Some(port) = self.circuit_ports.get(&w.comp_id) {
                    wired_indices.push((wi, w.comp_id, Self::port_current(Some(circuit), port)));
                }
            }
            for &(wi, cid, i_now) in &wired_indices {
                let w = &dom.windings[wi];
                let port = &self.circuit_ports[&cid];
                let r_base = if w.solid { w.r_end } else { w.r_dc + w.r_end };
                let r_t = (r_base * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05)).max(1e-6);
                let l_self = if w.on_rotor {
                    w.l_end
                } else {
                    lmat.get(w.winding_idx)
                        .and_then(|row| row.get(w.winding_idx))
                        .copied()
                        .unwrap_or(w.l_end)
                };
                let z_diag = r_t + cf.a0 * l_self;
                // Residual back-EMF from PM/motion/saturation beyond L_self * di/dt
                let v_emf_rem = if w.has_prev && dt > 0.0 {
                    (w.last_psi - w.prev_psi) / dt - l_self * (w.last_i - w.prev_i) / dt
                } else {
                    0.0
                };
                let mut v_hist = -cf.a0 * l_self * i_now + v_emf_rem;
                // Add mutual dPsi/dt back-EMF estimate from other windings
                if !w.on_rotor && let Some(row) = lmat.get(w.winding_idx) {
                    for &(wj, _, ij) in &wired_indices {
                        if wj != wi && !dom.windings[wj].on_rotor {
                            let l_mut = row.get(dom.windings[wj].winding_idx).copied().unwrap_or(0.0);
                            let i_prev = if dom.windings[wj].has_prev {
                                dom.windings[wj].prev_i
                            } else {
                                ij
                            };
                            v_hist += l_mut * (ij - i_prev) / dt.max(1e-12);
                        }
                    }
                }
                if let Kind::R { r, r0, .. } = &mut circuit.elems[port.r_elem].kind {
                    *r = z_diag;
                    *r0 = z_diag;
                }
                if let Kind::V(src) = &mut circuit.elems[port.v_elem].kind {
                    src.wave = Waveform::Dc(v_hist);
                    src.last = v_hist;
                }
            }
        }
        Ok(())
    }

    /// Solves magnetostatic equilibrium at time `t` (used at t = 0 and in `Built::do_static`).
    /// Messages of the FE domain solves for the run log since the last call (e.g. the CG + AMS fallback to the
    /// direct solver).
    pub fn take_notes(&mut self) -> Vec<String> {
        self.domains.iter_mut().flat_map(|d| std::mem::take(&mut d.notes)).collect()
    }

    pub fn solve_static(&mut self, t: f64) -> Result<(), String> {
        self.last_t = t;
        for isl in &mut self.islands {
            let disps = Self::branch_disps_for(isl);
            let mut currents = Vec::with_capacity(isl.mmfs.len());
            for m in &isl.mmfs {
                if m.imposed {
                    if let MagBranch::Mmf(mb) = &mut isl.net.branches[m.branch_idx] {
                        mb.imposed_mmf = Some(m.i_src.eval(t));
                    }
                    currents.push(0.0);
                } else if !m.elec_wired {
                    currents.push(m.i_src.eval(t));
                } else {
                    // Electrical pins `p`/`n` are wired: `i_src` is ignored and the circuit supplies the current.
                    currents.push(0.0);
                }
            }
            let sol = isl.net.solve_static(&disps, &currents)?;
            for g in &mut isl.gaps {
                g.last_force = sol.branches.get(g.branch_idx).map(|r| r.force).unwrap_or(0.0);
            }
            isl.last_sol = sol;
        }

        for dom in &mut self.domains {
            let mut w_cur = vec![0.0; dom.windings.len()];
            for (wi, w) in dom.windings.iter().enumerate() {
                if !w.elec_wired {
                    w_cur[wi] = w.i_src.eval(t);
                }
            }
            Self::solve_domain_static(dom, &w_cur)?;
        }
        Ok(())
    }

    /// Static solve reading current body/shaft poses from Chrono before solving and pushing loads back.
    pub fn solve_static_with_sim(&mut self, t: f64, sim: &mut crate::chrono::Sim) -> Result<(), String> {
        self.sync_0d_motion(sim);
        self.sync_fe_motion(sim);
        self.solve_static(t)?;
        self.push_forces_to_chrono(sim)?;
        self.collect_channels();
        Ok(())
    }

    /// Coupled static solve with electrical `Circuit` DC operating point currents.
    pub fn solve_static_with_circuit(&mut self, circuit: &Circuit, sim: &mut crate::chrono::Sim) -> Result<(), String> {
        self.sync_0d_motion(sim);
        self.sync_fe_motion(sim);
        for isl in &mut self.islands {
            let disps = Self::branch_disps_for(isl);
            let mut currents = Vec::with_capacity(isl.mmfs.len());
            for m in &isl.mmfs {
                if m.imposed {
                    if let MagBranch::Mmf(mb) = &mut isl.net.branches[m.branch_idx] {
                        mb.imposed_mmf = Some(m.i_src.eval(0.0));
                    }
                    currents.push(0.0);
                } else if m.elec_wired && let Some(port) = self.circuit_ports.get(&m.comp_id) {
                    currents.push(Self::port_current(Some(circuit), port));
                } else {
                    currents.push(m.i_src.eval(0.0));
                }
            }
            let sol = isl.net.solve_static(&disps, &currents)?;
            for g in &mut isl.gaps {
                g.last_force = sol.branches.get(g.branch_idx).map(|r| r.force).unwrap_or(0.0);
            }
            isl.last_sol = sol;
        }
        for dom in &mut self.domains {
            let mut w_cur = vec![0.0; dom.windings.len()];
            for (wi, w) in dom.windings.iter().enumerate() {
                if w.elec_wired && let Some(port) = self.circuit_ports.get(&w.comp_id) {
                    w_cur[wi] = Self::port_current(Some(circuit), port);
                } else {
                    w_cur[wi] = w.i_src.eval(0.0);
                }
            }
            Self::solve_domain_static(dom, &w_cur)?;
        }
        self.push_forces_to_chrono(sim)?;
        self.collect_channels();
        Ok(())
    }

    /// Pushes winding and permanent-magnet temperatures into the underlying FE solver models.
    fn sync_domain_temps(dom: &mut FeDomain) {
        for w in &dom.windings {
            match &mut dom.solver {
                DomainSolver::Planar { model, .. } => {
                    if let Some(mw) = model.windings.get_mut(w.winding_idx) {
                        mw.temp_c = w.temp_c;
                    }
                }
                DomainSolver::PlanarSliding { model, .. } => {
                    let mw = if w.on_rotor {
                        model.rotor.windings.get_mut(w.winding_idx)
                    } else {
                        model.stator.windings.get_mut(w.winding_idx)
                    };
                    if let Some(mw) = mw {
                        mw.temp_c = w.temp_c;
                    }
                }
                DomainSolver::PlanarMultiSliding { model, .. } => {
                    let mw = match w.band_idx {
                        Some(k) => model.movers.get_mut(k).and_then(|m| m.windings.get_mut(w.winding_idx)),
                        None => model.stator.windings.get_mut(w.winding_idx),
                    };
                    if let Some(mw) = mw {
                        mw.temp_c = w.temp_c;
                    }
                }
                DomainSolver::Axi { model, .. } => {
                    if let Some(mw) = model.windings.get_mut(w.winding_idx) {
                        mw.temp_c = w.temp_c;
                    }
                }
                _ => {}
            }
        }
        for m in &dom.magnets {
            match &mut dom.solver {
                DomainSolver::Planar { model, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rp) = model.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                }
                DomainSolver::PlanarSliding { model, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rp) = model.stator.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                        if let Some(rp) = model.rotor.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                }
                DomainSolver::PlanarMultiSliding { model, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rp) = model.stator.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                        for mv in &mut model.movers {
                            if let Some(rp) = mv.regions.get_mut(&rid) {
                                rp.temp_c = m.temp_c;
                            }
                        }
                    }
                }
                DomainSolver::Axi { model, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rp) = model.regions.get_mut(&rid) {
                            rp.temp_c = m.temp_c;
                        }
                    }
                }
                DomainSolver::Scalar3D { region_specs, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rs) = region_specs.get_mut(rid as usize) {
                            rs.temp_c = m.temp_c;
                        }
                    }
                }
                DomainSolver::Edge3D { region_specs, .. } => {
                    for &rid in &m.region_ids {
                        if let Some(rs) = region_specs.get_mut(rid as usize) {
                            rs.temp_c = m.temp_c;
                        }
                    }
                }
            }
        }
    }

    fn solve_domain_static(dom: &mut FeDomain, w_cur: &[f64]) -> Result<(), String> {
        Self::sync_domain_temps(dom);

        match &mut dom.solver {
            DomainSolver::Planar { model, last_sol, .. } => {
                let mut currents = vec![0.0; model.windings.len()];
                for (wi, w) in dom.windings.iter().enumerate() {
                    currents[w.winding_idx] = w_cur.get(wi).copied().unwrap_or(0.0);
                }
                let sol = model.solve_static(&currents)?;
                if let Ok(lmat) = inductance_matrix_2d(model, &sol, true) {
                    dom.last_inductance = lmat;
                }
                *last_sol = sol;
            }
            DomainSolver::PlanarSliding { model, last_stator, last_rotor, shift, .. } => {
                let mut sc = vec![0.0; model.stator.windings.len()];
                let mut rc = vec![0.0; model.rotor.windings.len()];
                for (wi, w) in dom.windings.iter().enumerate() {
                    let v = w_cur.get(wi).copied().unwrap_or(0.0);
                    if w.on_rotor {
                        rc[w.winding_idx] = v;
                    } else {
                        sc[w.winding_idx] = v;
                    }
                }
                let sol = model.solve_static(*shift, &sc, &rc)?;
                if !model.stator.windings.is_empty()
                    && let Ok(lmat) = inductance_matrix_2d(&mut model.stator, &sol.stator, true)
                {
                    dom.last_inductance = lmat;
                }
                *last_stator = sol.stator;
                *last_rotor = sol.rotor;
            }
            DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, shifts, .. } => {
                let mut sc = vec![0.0; model.stator.windings.len()];
                let mut mc: Vec<Vec<f64>> = model.movers.iter().map(|m| vec![0.0; m.windings.len()]).collect();
                for (wi, w) in dom.windings.iter().enumerate() {
                    let v = w_cur.get(wi).copied().unwrap_or(0.0);
                    match w.band_idx {
                        Some(k) => {
                            if let Some(row) = mc.get_mut(k)
                                && let Some(slot) = row.get_mut(w.winding_idx)
                            {
                                *slot = v;
                            }
                        }
                        None => {
                            if let Some(slot) = sc.get_mut(w.winding_idx) {
                                *slot = v;
                            }
                        }
                    }
                }
                let sol = model.solve_static(shifts, &sc, &mc)?;
                if !model.stator.windings.is_empty()
                    && let Ok(lmat) = inductance_matrix_2d(&mut model.stator, &sol.stator, true)
                {
                    dom.last_inductance = lmat;
                }
                *last_stator = sol.stator;
                *last_movers = sol.movers;
            }
            DomainSolver::Axi { model, last_sol, .. } => {
                let mut currents = vec![0.0; model.windings.len()];
                for (wi, w) in dom.windings.iter().enumerate() {
                    currents[w.winding_idx] = w_cur.get(wi).copied().unwrap_or(0.0);
                }
                let sol = model.solve_static(&currents)?;
                if let Ok(lmat) = inductance_matrix_axi(model, &sol, true) {
                    dom.last_inductance = lmat;
                }
                *last_sol = sol;
            }
            DomainSolver::Scalar3D { mesh, materials, region_specs, dirichlet, formulation, last_sol, .. } => {
                let mut bs = BiotSavartField::new();
                for (wi, w) in dom.windings.iter().enumerate() {
                    let cur = w_cur.get(wi).copied().unwrap_or(0.0);
                    match w.coil_shape.as_str() {
                        "Circular loop" => {
                            bs.push(BiotSavartSource::Loop(CircularLoop {
                                center: w.center,
                                axis: unit3(w.axis),
                                radius: w.radius.max(1e-6),
                                current: cur * w.turns * w.polarity,
                                core_radius: 1e-4,
                            }));
                        }
                        "Coaxial solenoid" => {
                            if let Ok(sol) = CoaxialSolenoid::thick(
                                w.center,
                                unit3(w.axis),
                                w.radius.max(1e-6),
                                w.r_outer.max(w.radius),
                                w.coil_len.max(1e-6),
                                w.turns,
                                cur * w.polarity,
                                2,
                                8,
                            ) {
                                bs.push(BiotSavartSource::Solenoid(sol));
                            }
                        }
                        "Rect loop" => {
                            let ax = unit3(w.axis);
                            let hint = if ax[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                            if let Ok(rl) = RectCoilLoop::new(
                                w.center,
                                ax,
                                hint,
                                2.0 * w.radius.max(1e-5),
                                2.0 * w.r_outer.max(1e-5),
                                w.coil_len.max(1e-4),
                                w.coil_len.max(1e-4),
                                cur * w.turns * w.polarity,
                                2,
                                2,
                            ) {
                                bs.push(BiotSavartSource::RectLoop(rl));
                            }
                        }
                        _ => {}
                    }
                }
                let mut cfg = ScalarSolveConfig::new(*formulation, region_specs);
                cfg.dirichlet = dirichlet;
                if !bs.is_empty() {
                    cfg.source = Some(&bs);
                }
                let magnets_clone = dom.magnets.clone();
                let pm_cb = |reg: u32, cen: [f64; 3]| -> [f64; 3] {
                    if let Some(m) = magnets_clone.iter().find(|m| m.region_ids.contains(&reg)) {
                        compute_pm_dir_3d(&m.dir_mode, m.dir, m.pole_pairs, m.origin, cen)
                    } else {
                        [0.0, 0.0, 1.0]
                    }
                };
                if !magnets_clone.is_empty() {
                    cfg.pm_dir_fn = Some(&pm_cb);
                }
                *last_sol = solve_scalar_3d(mesh, materials, &cfg)?;
                for (wi, w) in dom.windings.iter_mut().enumerate() {
                    w.solve_i = w_cur.get(wi).copied().unwrap_or(0.0);
                }
            }
            DomainSolver::Edge3D {
                mesh,
                edge_mesh,
                materials,
                region_specs,
                gauge,
                ams_cg,
                dirichlet_a,
                last_b,
                last_h,
                last_je,
                last_loss,
                last_energy,
                last_coenergy,
                last_max_b,
                ..
            } => {
                let mut elem_js = vec![[0.0; 3]; mesh.elems.len()];
                for (wi, w) in dom.windings.iter().enumerate() {
                    let cur = w_cur.get(wi).copied().unwrap_or(0.0);
                    if let Some(unit_js) = &w.edge_js_unit {
                        for (ei, j) in unit_js.iter().enumerate() {
                            elem_js[ei][0] += j[0] * cur;
                            elem_js[ei][1] += j[1] * cur;
                            elem_js[ei][2] += j[2] * cur;
                        }
                    }
                }
                let mut cfg = EdgeStaticConfig::new(region_specs);
                cfg.gauge = *gauge;
                cfg.ams_cg = *ams_cg;
                cfg.dirichlet_a = dirichlet_a;
                cfg.elem_js = Some(&elem_js);
                let res = solve_edge_static(mesh, edge_mesh, materials, &cfg)?;
                let all_have_f = dom
                    .windings
                    .iter()
                    .all(|w| w.edge_js_unit.is_none() || w.edge_f_unit.is_some());
                if all_have_f {
                    for (wi, w) in dom.windings.iter_mut().enumerate() {
                        w.solve_i = w_cur.get(wi).copied().unwrap_or(0.0);
                        w.edge_psi = w
                            .edge_f_unit
                            .as_ref()
                            .map_or(0.0, |fu| fu.iter().zip(&res.a_edge).map(|(f, a)| f * a).sum());
                    }
                } else {
                    let unit_js: Vec<Option<&[[f64; 3]]>> = dom.windings.iter().map(|w| w.edge_js_unit.as_deref()).collect();
                    let psi = edge_unit_load_dots(mesh, edge_mesh, materials, region_specs, &unit_js, &res.a_edge)?;
                    for (wi, w) in dom.windings.iter_mut().enumerate() {
                        w.solve_i = w_cur.get(wi).copied().unwrap_or(0.0);
                        w.edge_psi = psi[wi];
                    }
                }
                if let Some(n) = &res.linear_note
                    && !dom.ams_fallback_noted
                {
                    dom.ams_fallback_noted = true;
                    dom.notes.push(format!("{}: {n}", dom.comp_name));
                }
                *last_b = res.elem_b;
                *last_h = res.elem_h;
                *last_je = elem_js;
                *last_loss = vec![0.0; mesh.elems.len()];
                *last_energy = res.energy;
                *last_coenergy = res.coenergy;
                *last_max_b = res.max_b;
            }
        }
        Self::update_domain_motions(dom);
        Self::update_domain_winding_states(dom);
        Ok(())
    }

    fn update_domain_winding_states(dom: &mut FeDomain) {
        let mut cur_psi = Vec::with_capacity(dom.windings.len());
        for w in &dom.windings {
            let (cur, psi) = match &dom.solver {
                DomainSolver::Planar { last_sol, .. } => (
                    last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                    last_sol.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                ),
                DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                    let s = if w.on_rotor { last_rotor } else { last_stator };
                    (
                        s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                        s.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                    )
                }
                DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                    let s = match w.band_idx {
                        Some(k) => last_movers.get(k).unwrap_or(last_stator),
                        None => last_stator,
                    };
                    (
                        s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                        s.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                    )
                }
                DomainSolver::Axi { last_sol, .. } => (
                    last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                    last_sol.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                ),
                _ => (0.0, 0.0),
            };
            cur_psi.push((cur, psi));
        }
        for (w, (cur, psi)) in dom.windings.iter_mut().zip(cur_psi) {
            if w.has_prev {
                w.prev_i = w.last_i;
                w.prev_psi = w.last_psi;
            } else {
                w.prev_i = cur;
                w.prev_psi = psi;
                w.has_prev = true;
            }
            w.last_i = cur;
            w.last_psi = psi;
        }
    }

    fn update_domain_motions(dom: &mut FeDomain) {
        let mut computed = Vec::with_capacity(dom.motions.len());
        for mot in &dom.motions {
            let load = match &dom.solver {
                DomainSolver::Planar { model, last_sol, .. } => {
                    if mot.virtual_work && !mot.region_ids.is_empty() {
                        virtual_work_2d(model, last_sol, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                            .unwrap_or_default()
                    } else if mot.rotational {
                        let (r_in, r_out) = infer_airgap_radii(model, &mot.air_region_ids, [mot.origin[0], mot.origin[1]]);
                        let tz = arkkio_torque_2d(
                            model,
                            last_sol,
                            [mot.origin[0], mot.origin[1]],
                            r_in,
                            r_out,
                            (!mot.air_region_ids.is_empty()).then_some(mot.air_region_ids.as_slice()),
                            mot.sym_mult,
                        )
                        .unwrap_or(0.0);
                        EmLoad { force: [0.0; 3], torque: [0.0, 0.0, tz] }
                    } else if !mot.region_ids.is_empty() {
                        virtual_work_2d(model, last_sol, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                            .unwrap_or_default()
                    } else {
                        mst_circle_2d(model, last_sol, [mot.origin[0], mot.origin[1]], 0.05, 64).unwrap_or_default()
                    }
                }
                DomainSolver::PlanarSliding { model, last_stator, last_rotor, .. } => {
                    if mot.rotational && (mot.sliding_band || mot.on_rotor) {
                        if let SlidingGeometry::Circular { center, radius, .. } = &model.interface.geom {
                            let tz = sliding_circular_torque(
                                &model.stator,
                                &model.rotor,
                                last_stator,
                                last_rotor,
                                *center,
                                *radius,
                                &mot.air_region_ids,
                                mot.sym_mult,
                            );
                            EmLoad { force: [0.0; 3], torque: [0.0, 0.0, tz] }
                        } else if !mot.region_ids.is_empty() {
                            virtual_work_2d(&model.rotor, last_rotor, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                                .unwrap_or_default()
                        } else {
                            EmLoad::default()
                        }
                    } else if !mot.region_ids.is_empty() {
                        let (sub_m, sub_s) = if mot.on_rotor {
                            (&model.rotor, last_rotor)
                        } else {
                            (&model.stator, last_stator)
                        };
                        virtual_work_2d(sub_m, sub_s, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                            .unwrap_or_default()
                    } else {
                        EmLoad::default()
                    }
                }
                DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, .. } => {
                    if let Some(k) = mot.band_idx {
                        let mv = &model.movers[k];
                        let ms = &last_movers[k];
                        if mot.rotational
                            && let SlidingGeometry::Circular { center, radius, .. } = &model.interfaces[k].geom
                        {
                            let tz = sliding_circular_torque(
                                &model.stator,
                                mv,
                                last_stator,
                                ms,
                                *center,
                                *radius,
                                &mot.air_region_ids,
                                mot.sym_mult,
                            );
                            EmLoad { force: [0.0; 3], torque: [0.0, 0.0, tz] }
                        } else if !mot.region_ids.is_empty() {
                            virtual_work_2d(mv, ms, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                                .unwrap_or_default()
                        } else {
                            EmLoad::default()
                        }
                    } else if !mot.region_ids.is_empty() {
                        virtual_work_2d(&model.stator, last_stator, &mot.region_ids, [mot.origin[0], mot.origin[1]])
                            .unwrap_or_default()
                    } else {
                        EmLoad::default()
                    }
                }
                DomainSolver::Axi { model, last_sol, .. } => {
                    let fz = if !mot.region_ids.is_empty() {
                        virtual_work_axi_fz(model, last_sol, &mot.region_ids).unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    EmLoad { force: [0.0, 0.0, fz], torque: [0.0; 3] }
                }
                DomainSolver::Scalar3D { mesh, last_sol, .. } => {
                    let (f, t) = if mot.virtual_work {
                        force_virtual_work_scalar(mesh, last_sol, &mot.region_ids, &mot.air_region_ids, mot.origin)
                    } else {
                        force_mst_scalar(mesh, last_sol, &mot.region_ids, &mot.air_region_ids, mot.origin)
                    };
                    EmLoad { force: f, torque: t }
                }
                DomainSolver::Edge3D { mesh, last_b, last_je, .. } => {
                    let (f_mst, t_mst) = if mot.virtual_work {
                        force_virtual_work_edge(mesh, last_b, &mot.region_ids, &mot.air_region_ids, mot.origin)
                    } else {
                        force_mst_edge(mesh, last_b, &mot.region_ids, &mot.air_region_ids, mot.origin)
                    };
                    let (f_lor, t_lor) = lorentz_force_and_torque(mesh, last_je, last_b, &mot.region_ids, mot.origin);
                    EmLoad {
                        force: [f_mst[0] + f_lor[0], f_mst[1] + f_lor[1], f_mst[2] + f_lor[2]],
                        torque: [t_mst[0] + t_lor[0], t_mst[1] + t_lor[1], t_mst[2] + t_lor[2]],
                    }
                }
            };
            computed.push(load);
        }
        for (mot, load) in dom.motions.iter_mut().zip(computed) {
            mot.last_load = load;
        }
    }

    /// Advances one magnetics transient step over `[t0, t0 + dt]`.
    pub fn step_transient(
        &mut self,
        t0: f64,
        dt: f64,
        sim: &mut crate::chrono::Sim,
        circuit: Option<&Circuit>,
    ) -> Result<(), String> {
        let t1 = t0 + dt;
        self.last_t = t1;
        self.sync_0d_motion(sim);
        let cf = Coef::be(dt.max(1e-12));

        // 1. Sync FE motion link displacements & velocities from Chrono
        self.sync_fe_motion(sim);

        {
            let Self {
                islands,
                domains,
                heat_hooks,
                circuit_ports,
                ..
            } = self;

            // 2. Step 0D reluctance islands
            for isl in islands.iter_mut() {
                let disps = Self::branch_disps_for(isl);
                let mut exc = Vec::with_capacity(isl.mmfs.len());
                for m in &isl.mmfs {
                    if m.imposed {
                        exc.push(TransientMmfExcitation::ImposedMmf(m.i_src.eval(t1)));
                    } else if m.elec_wired && let Some(port) = circuit_ports.get(&m.comp_id) {
                        exc.push(TransientMmfExcitation::Voltage(Self::port_voltage(circuit, port)));
                    } else {
                        exc.push(TransientMmfExcitation::Current(m.i_src.eval(t1)));
                    }
                }
                let sol = isl.net.step_transient(cf, dt, &disps, &exc)?;
                for g in &mut isl.gaps {
                    g.last_force = sol.branches.get(g.branch_idx).map(|r| r.force).unwrap_or(0.0);
                }
                for cb in &mut isl.cores {
                    if let Some(br) = sol.branches.get(cb.branch_idx) {
                        cb.t_hist.push(t1);
                        cb.b_hist.push(br.b);
                        if let Some(hi) = cb.heat_idx {
                            heat_hooks[hi].add_loss_power(br.core_loss, dt);
                        }
                    }
                }
                for mb in &isl.mmfs {
                    if let Some(hi) = mb.heat_idx
                        && let Some(br) = sol.branches.get(mb.branch_idx)
                    {
                        heat_hooks[hi].add_loss_power(br.copper_loss, dt);
                    }
                }
                isl.last_sol = sol;
            }

            // 3. Step FE domains
            for dom in domains.iter_mut() {
                let is_stat = dom.formulation == "Magnetostatic";
                let mut w_cur = vec![0.0; dom.windings.len()];
                let mut w_exc = Vec::with_capacity(dom.windings.len());
                for (wi, w) in dom.windings.iter().enumerate() {
                    if w.elec_wired && let Some(port) = circuit_ports.get(&w.comp_id) {
                        w_cur[wi] = Self::port_current(circuit, port);
                        w_exc.push(TransientExcitation::Voltage(Self::port_voltage(circuit, port)));
                    } else {
                        let i_val = w.i_src.eval(t1);
                        w_cur[wi] = i_val;
                        w_exc.push(TransientExcitation::Current(i_val));
                    }
                }

                Self::sync_domain_temps(dom);
                if is_stat {
                    Self::solve_domain_static(dom, &w_cur)?;
                } else {
                    match &mut dom.solver {
                        DomainSolver::Planar { model, last_sol, .. } => {
                            let mut exc = vec![TransientExcitation::Current(0.0); model.windings.len()];
                            for (wi, w) in dom.windings.iter().enumerate() {
                                exc[w.winding_idx] = w_exc[wi];
                            }
                            *last_sol = model.step_transient(cf, &exc)?;
                        }
                        DomainSolver::PlanarSliding { model, last_stator, last_rotor, shift, .. } => {
                            let mut s_exc = vec![TransientExcitation::Current(0.0); model.stator.windings.len()];
                            let mut r_exc = vec![TransientExcitation::Current(0.0); model.rotor.windings.len()];
                            for (wi, w) in dom.windings.iter().enumerate() {
                                if w.on_rotor {
                                    r_exc[w.winding_idx] = w_exc[wi];
                                } else {
                                    s_exc[w.winding_idx] = w_exc[wi];
                                }
                            }
                            let sol = model.step_transient(cf, *shift, &s_exc, &r_exc)?;
                            *last_stator = sol.stator;
                            *last_rotor = sol.rotor;
                        }
                        DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, shifts, .. } => {
                            let mut s_exc = vec![TransientExcitation::Current(0.0); model.stator.windings.len()];
                            let mut m_excs: Vec<Vec<TransientExcitation>> = model
                                .movers
                                .iter()
                                .map(|m| vec![TransientExcitation::Current(0.0); m.windings.len()])
                                .collect();
                            for (wi, w) in dom.windings.iter().enumerate() {
                                match w.band_idx {
                                    Some(k) => {
                                        if let Some(row) = m_excs.get_mut(k)
                                            && let Some(slot) = row.get_mut(w.winding_idx)
                                        {
                                            *slot = w_exc[wi];
                                        }
                                    }
                                    None => {
                                        if let Some(slot) = s_exc.get_mut(w.winding_idx) {
                                            *slot = w_exc[wi];
                                        }
                                    }
                                }
                            }
                            let sol = model.step_transient(cf, shifts, &s_exc, &m_excs)?;
                            *last_stator = sol.stator;
                            *last_movers = sol.movers;
                        }
                        DomainSolver::Axi { model, last_sol, .. } => {
                            let mut exc = vec![TransientExcitation::Current(0.0); model.windings.len()];
                            for (wi, w) in dom.windings.iter().enumerate() {
                                exc[w.winding_idx] = w_exc[wi];
                            }
                            *last_sol = model.step_transient(cf, &exc)?;
                        }
                        DomainSolver::Scalar3D { .. } => {
                            Self::solve_domain_static(dom, &w_cur)?;
                        }
                        DomainSolver::Edge3D {
                            mesh,
                            edge_mesh,
                            materials,
                            region_specs,
                            gauge,
                            ams_cg,
                            dirichlet_a,
                            transient,
                            last_b,
                            last_h,
                            last_je,
                            last_loss,
                            last_energy,
                            last_max_b,
                            last_eddy_loss,
                            ..
                        } => {
                            let all_have_f = dom
                                .windings
                                .iter()
                                .all(|w| w.edge_js_unit.is_none() || w.edge_f_unit.is_some());
                            let mut f_j_buf = Vec::new();
                            let mut elem_js_buf = Vec::new();
                            let mut cfg = EdgeTransientStepConfig::new(dt, region_specs);
                            cfg.gauge = *gauge;
                            cfg.ams_cg = *ams_cg;
                            cfg.dirichlet_a = dirichlet_a;
                            if all_have_f {
                                f_j_buf.resize(edge_mesh.n_edges(), 0.0);
                                for (wi, w) in dom.windings.iter().enumerate() {
                                    let cur = w_cur[wi];
                                    if cur != 0.0
                                        && let Some(fu) = &w.edge_f_unit
                                    {
                                        for (e, &fv) in fu.iter().enumerate() {
                                            f_j_buf[e] += fv * cur;
                                        }
                                    }
                                }
                                cfg.precomputed_f_j = Some(&f_j_buf);
                            } else {
                                elem_js_buf.resize(mesh.elems.len(), [0.0; 3]);
                                for (wi, w) in dom.windings.iter().enumerate() {
                                    let cur = w_cur[wi];
                                    if let Some(unit_js) = &w.edge_js_unit {
                                        for (ei, j) in unit_js.iter().enumerate() {
                                            elem_js_buf[ei][0] += j[0] * cur;
                                            elem_js_buf[ei][1] += j[1] * cur;
                                            elem_js_buf[ei][2] += j[2] * cur;
                                        }
                                    }
                                }
                                cfg.elem_js = Some(&elem_js_buf);
                            }
                            let st = transient.step(mesh, edge_mesh, materials, &cfg)?;
                            if all_have_f {
                                for (wi, w) in dom.windings.iter_mut().enumerate() {
                                    w.solve_i = w_cur[wi];
                                    w.edge_psi = w
                                        .edge_f_unit
                                        .as_ref()
                                        .map_or(0.0, |fu| fu.iter().zip(&st.a_edge).map(|(f, a)| f * a).sum());
                                }
                            } else {
                                let unit_js: Vec<Option<&[[f64; 3]]>> = dom.windings.iter().map(|w| w.edge_js_unit.as_deref()).collect();
                                let psi = edge_unit_load_dots(mesh, edge_mesh, materials, region_specs, &unit_js, &st.a_edge)?;
                                for (wi, w) in dom.windings.iter_mut().enumerate() {
                                    w.solve_i = w_cur[wi];
                                    w.edge_psi = psi[wi];
                                }
                            }
                            *last_b = st.elem_b;
                            *last_h = st.elem_h;
                            *last_je = st.elem_je;
                            *last_loss = st.elem_loss_density;
                            *last_energy = st.energy;
                            *last_max_b = st.max_b;
                            *last_eddy_loss = st.total_eddy_loss;
                        }
                    }
                    Self::update_domain_motions(dom);
                    if dom.windings.iter().any(|w| w.elec_wired) {
                        match &mut dom.solver {
                            DomainSolver::Planar { model, last_sol, .. } if !model.windings.is_empty() => {
                                if let Ok(lmat) = inductance_matrix_2d(model, last_sol, true) {
                                    dom.last_inductance = lmat;
                                }
                            }
                            DomainSolver::PlanarSliding { model, last_stator, .. } if !model.stator.windings.is_empty() => {
                                if let Ok(lmat) = inductance_matrix_2d(&mut model.stator, last_stator, true) {
                                    dom.last_inductance = lmat;
                                }
                            }
                            DomainSolver::PlanarMultiSliding { model, last_stator, .. } if !model.stator.windings.is_empty() => {
                                if let Ok(lmat) = inductance_matrix_2d(&mut model.stator, last_stator, true) {
                                    dom.last_inductance = lmat;
                                }
                            }
                            DomainSolver::Axi { model, last_sol, .. } if !model.windings.is_empty() => {
                                if let Ok(lmat) = inductance_matrix_axi(model, last_sol, true) {
                                    dom.last_inductance = lmat;
                                }
                            }
                            _ => {}
                        }
                    }
                    Self::update_domain_winding_states(dom);
                }

                // Accumulate winding copper + eddy losses and domain-level losses to heat hooks
                if let Some(hi) = dom.heat_idx {
                    let dom_loss = dom.last_core_loss_w
                        + match &dom.solver {
                            DomainSolver::Planar { last_sol, .. } => last_sol.total_eddy_loss,
                            DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                                last_stator.total_eddy_loss + last_rotor.total_eddy_loss
                            }
                            DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                                last_stator.total_eddy_loss
                                    + last_movers.iter().map(|m| m.total_eddy_loss).sum::<f64>()
                            }
                            DomainSolver::Axi { last_sol, .. } => last_sol.total_eddy_loss,
                            DomainSolver::Edge3D { last_eddy_loss, .. } => *last_eddy_loss,
                            _ => 0.0,
                        };
                    heat_hooks[hi].add_loss_power(dom_loss, dt);
                }
                for w in &dom.windings {
                    if let Some(hi) = w.heat_idx {
                        let cu = match &dom.solver {
                            DomainSolver::Planar { last_sol, .. } => last_sol.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                            DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                                if w.on_rotor {
                                    last_rotor.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0)
                                } else {
                                    last_stator.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0)
                                }
                            }
                            DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                                let s = match w.band_idx {
                                    Some(k) => last_movers.get(k).unwrap_or(last_stator),
                                    None => last_stator,
                                };
                                s.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0)
                            }
                            DomainSolver::Axi { last_sol, .. } => last_sol.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                            _ => 0.0,
                        };
                        heat_hooks[hi].add_loss_power(cu, dt);
                    }
                }
            }
        }

        self.push_forces_to_chrono(sim)?;
        self.collect_channels();
        Ok(())
    }

    /// Commits accepted step history for `ReluctanceNetwork`, `Fem2dModel`, `AxiModel`, `SlidingModel`.
    pub fn commit_step(&mut self, dt: f64) {
        let cf = Coef::be(dt.max(1e-12));
        for isl in &mut self.islands {
            isl.net.commit_step(dt, cf);
        }
        for dom in &mut self.domains {
            match &mut dom.solver {
                DomainSolver::Planar { model, .. } => model.commit_step(cf),
                DomainSolver::PlanarSliding { model, .. } => model.commit_step(cf),
                DomainSolver::PlanarMultiSliding { model, .. } => model.commit_step(cf),
                DomainSolver::Axi { model, .. } => model.commit_step(cf),
                DomainSolver::Scalar3D { .. } | DomainSolver::Edge3D { .. } => {}
            }
        }
    }

    /// Pushes computed electromagnetic forces and torques to Chrono shafts, rigid bodies, and FE parts.
    ///
    /// Nodal loads on structural FE parts are accumulated (`+=`) across all acting links (including
    /// multiple `mag_motion_link`s on one FE part and stator reactions on FE parts/nodes) before a
    /// single `sim.nodes_ext_force` / `sim.nodes_ext_torque` update per step.
    pub fn push_forces_to_chrono(&self, sim: &mut crate::chrono::Sim) -> Result<(), String> {
        let mut fe_forces: HashMap<i32, [f64; 3]> = HashMap::new();
        let mut fe_torques: HashMap<i32, [f64; 3]> = HashMap::new();
        let add_vec = |map: &mut HashMap<i32, [f64; 3]>, nid: i32, v: [f64; 3]| {
            let e = map.entry(nid).or_insert([0.0; 3]);
            e[0] += v[0];
            e[1] += v[1];
            e[2] += v[2];
        };

        for isl in &self.islands {
            for g in &isl.gaps {
                match &g.target {
                    MotionTarget::Shaft { item, .. } => {
                        sim.shaft_torque_set(*item, g.last_force);
                    }
                    MotionTarget::Body { fns, .. } => {
                        for k in 0..3 {
                            sim.function_set_const(fns[k], g.last_force * g.axis[k]);
                            sim.function_set_const(fns[3 + k], 0.0);
                        }
                    }
                    _ => {}
                }
                match &g.reaction {
                    MotionTarget::Shaft { item, .. } => {
                        sim.shaft_torque_set(*item, -g.last_force);
                    }
                    MotionTarget::Body { fns, .. } => {
                        for k in 0..3 {
                            sim.function_set_const(fns[k], -g.last_force * g.axis[k]);
                            sim.function_set_const(fns[3 + k], 0.0);
                        }
                    }
                    MotionTarget::FePart { set } if !set.nodes.is_empty() => {
                        for &nid in &set.nodes {
                            fe_forces.entry(nid).or_insert([0.0; 3]);
                        }
                        let inv_n = 1.0 / (set.pos.len().max(1) as f64);
                        let mut cen = [0.0; 3];
                        for p in &set.pos {
                            cen[0] += p[0] * inv_n;
                            cen[1] += p[1] * inv_n;
                            cen[2] += p[2] * inv_n;
                        }
                        let w_react = EmLoad {
                            force: [
                                -g.last_force * g.axis[0],
                                -g.last_force * g.axis[1],
                                -g.last_force * g.axis[2],
                            ],
                            torque: [0.0; 3],
                        };
                        let (f_struct, _) = wrench::distribute_wrench_to_nodes(w_react, cen, &set.pos);
                        for (&nid, &fv) in set.nodes.iter().zip(&f_struct) {
                            add_vec(&mut fe_forces, nid, fv);
                        }
                    }
                    _ => {}
                }
            }
        }
        for dom in &self.domains {
            for mot in &dom.motions {
                let load = mot.last_load;
                if let Some((_, item, _)) = mot.target_shaft {
                    sim.shaft_torque_set(item, wrench::shaft_torque(load, mot.axis));
                }
                if let Some((_, item)) = mot.reaction_shaft {
                    sim.shaft_torque_set(item, wrench::shaft_torque(wrench::reaction(load), mot.axis));
                }
                if let Some((_, _, fns)) = mot.target_body {
                    for (f, v) in fns.iter().zip(wrench::body_load_values(load)) {
                        sim.function_set_const(*f, v);
                    }
                }
                if let Some((_, fns)) = mot.reaction_body {
                    for (f, v) in fns.iter().zip(wrench::body_load_values(wrench::reaction(load))) {
                        sim.function_set_const(*f, v);
                    }
                }
                if mot.map_fe_loads && let Some(set) = &mot.target_fe && !mot.fe_node_map.is_empty() {
                    for &nid in &set.nodes {
                        fe_forces.entry(nid).or_insert([0.0; 3]);
                    }
                    let nodal_src: Option<(Vec<[f64; 3]>, Vec<[f64; 3]>)> = match &dom.solver {
                        DomainSolver::Planar { model, last_sol, .. } => {
                            nodal_forces_2d(model, last_sol, &mot.region_ids).ok().map(|fm| {
                                let pos = model.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect();
                                (fm, pos)
                            })
                        }
                        DomainSolver::PlanarSliding { model, last_stator, last_rotor, .. } => {
                            let (sub_m, sub_s) = if mot.on_rotor {
                                (&model.rotor, last_rotor)
                            } else {
                                (&model.stator, last_stator)
                            };
                            nodal_forces_2d(sub_m, sub_s, &mot.region_ids).ok().map(|fm| {
                                let pos = sub_m.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect();
                                (fm, pos)
                            })
                        }
                        DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, .. } => {
                            let (sub_m, sub_s) = match mot.band_idx {
                                Some(k) => (&model.movers[k], &last_movers[k]),
                                None => (&model.stator, last_stator),
                            };
                            nodal_forces_2d(sub_m, sub_s, &mot.region_ids).ok().map(|fm| {
                                let pos = sub_m.nodes.iter().map(|p| [p[0], p[1], 0.0]).collect();
                                (fm, pos)
                            })
                        }
                        DomainSolver::Axi { model, last_sol, .. } => {
                            nodal_forces_axi(model, last_sol, &mot.region_ids).ok().map(|fm| {
                                let pos = model.nodes.iter().map(|p| [p[0], 0.0, p[1]]).collect();
                                (fm, pos)
                            })
                        }
                        DomainSolver::Scalar3D { mesh, last_sol, .. } => {
                            let fm = nodal_forces_3d(
                                mesh,
                                &last_sol.elem_b,
                                None,
                                &mot.region_ids,
                                &mot.air_region_ids,
                            );
                            Some((fm, mesh.nodes.clone()))
                        }
                        DomainSolver::Edge3D { mesh, last_b, last_je, .. } => {
                            let fm = nodal_forces_3d(
                                mesh,
                                last_b,
                                Some(last_je),
                                &mot.region_ids,
                                &mot.air_region_ids,
                            );
                            Some((fm, mesh.nodes.clone()))
                        }
                    };
                    if let Some((fm, src_pos)) = nodal_src {
                        let (f_struct, resid_t) =
                            wrench::map_nodal_conservative(&fm, &src_pos, &mot.fe_node_map, &set.pos);
                        for (&nid, &fv) in set.nodes.iter().zip(&f_struct) {
                            add_vec(&mut fe_forces, nid, fv);
                        }
                        if norm3(resid_t) > 1e-12 && !set.nodes.is_empty() {
                            let share = 1.0 / (set.nodes.len() as f64);
                            let tv = [resid_t[0] * share, resid_t[1] * share, resid_t[2] * share];
                            for &nid in &set.nodes {
                                add_vec(&mut fe_torques, nid, tv);
                            }
                        }
                    }
                }
                if let Some(set) = &mot.reaction_fe && !set.nodes.is_empty() {
                    for &nid in &set.nodes {
                        fe_forces.entry(nid).or_insert([0.0; 3]);
                    }
                    let w_react = wrench::reaction(load);
                    let (f_struct, resid_t) =
                        wrench::distribute_wrench_to_nodes(w_react, mot.origin, &set.pos);
                    for (&nid, &fv) in set.nodes.iter().zip(&f_struct) {
                        add_vec(&mut fe_forces, nid, fv);
                    }
                    if norm3(resid_t) > 1e-12 {
                        let share = 1.0 / (set.nodes.len() as f64);
                        let tv = [resid_t[0] * share, resid_t[1] * share, resid_t[2] * share];
                        for &nid in &set.nodes {
                            add_vec(&mut fe_torques, nid, tv);
                        }
                    }
                }
                if let Some((nid, r_node)) = mot.reaction_node {
                    let w_react = wrench::reaction(load);
                    let d = sub3(mot.origin, r_node);
                    let f = w_react.force;
                    let t_shift = [
                        d[1] * f[2] - d[2] * f[1],
                        d[2] * f[0] - d[0] * f[2],
                        d[0] * f[1] - d[1] * f[0],
                    ];
                    add_vec(&mut fe_forces, nid, f);
                    add_vec(
                        &mut fe_torques,
                        nid,
                        [
                            w_react.torque[0] + t_shift[0],
                            w_react.torque[1] + t_shift[1],
                            w_react.torque[2] + t_shift[2],
                        ],
                    );
                }
            }
        }
        if !fe_forces.is_empty() {
            let mut entries: Vec<(i32, [f64; 3])> = fe_forces.into_iter().collect();
            entries.sort_by_key(|&(id, _)| id);
            let ids: Vec<i32> = entries.iter().map(|&(id, _)| id).collect();
            let fs: Vec<[f64; 3]> = entries.iter().map(|&(_, f)| f).collect();
            sim.nodes_ext_force(&ids, &fs)?;
        }
        if !fe_torques.is_empty() {
            let mut entries: Vec<(i32, [f64; 3])> = fe_torques.into_iter().collect();
            entries.sort_by_key(|&(id, _)| id);
            let ids: Vec<i32> = entries.iter().map(|&(id, _)| id).collect();
            let ts: Vec<[f64; 3]> = entries.iter().map(|&(_, t)| t).collect();
            let _ = sim.nodes_ext_torque(&ids, &ts)?;
        }
        Ok(())
    }

    /// Pushes accumulated losses from the last step into `thermal_net` (before `thermal.before`).
    pub fn push_heat_to_thermal(&mut self, th: &mut crate::thermal_net::Runtime, dt: f64) {
        if dt <= 0.0 {
            return;
        }
        for hk in &mut self.heat_hooks {
            let Some(ei) = hk.ext_idx else { continue };
            let e_j = hk.take_loss_j();
            let p_mean = e_j / dt;
            let t_k = th.ext_temp(ei);
            // In thermal_net::Runtime, `e.q` is heat LEAVING the node, so `-p_mean` injects heat.
            let extra = hk.debt_j / dt;
            th.ext_set(ei, 0.0, t_k, -p_mean - extra);
            hk.last_q_sent = p_mean;
            hk.last_dt = dt;
        }
    }

    /// Pulls updated node temperatures from `thermal_net` (after `thermal.after`), pushes them
    /// into windings ($R(T), \sigma(T)$) and magnets ($B_r(T), H_{cJ}(T)$), and refreshes
    /// magnetostatic / algebraic states immediately so temperature steps take effect at the
    /// same exchange step without a 2-step lag.
    pub fn pull_temp_from_thermal(&mut self, th: &crate::thermal_net::Runtime) {
        for hk in &mut self.heat_hooks {
            let Some(ei) = hk.ext_idx else { continue };
            if hk.last_dt > 0.0 {
                // `ext_heat` is heat leaving the node -> `-ext_heat` entered the node
                let q_absorbed = -th.ext_heat(ei);
                hk.debt_j += (hk.last_q_sent - q_absorbed) * hk.last_dt;
                hk.last_dt = 0.0;
            }
            hk.set_temp_k(th.ext_temp(ei));
        }

        let mut any_changed = false;
        {
            let Self { islands, domains, heat_hooks, .. } = self;
            for isl in islands.iter_mut() {
                let mut pm_changed = false;
                let mut mmf_changed = false;
                for m in &isl.mmfs {
                    if let Some(hi) = m.heat_idx
                        && let MagBranch::Mmf(mb) = &mut isl.net.branches[m.branch_idx]
                    {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - mb.temp_c).abs() > 1e-12 {
                            mb.temp_c = tc;
                            mmf_changed = true;
                        }
                    }
                }
                for c in &isl.cores {
                    if let Some(hi) = c.heat_idx
                        && let MagBranch::Core(cb) = &mut isl.net.branches[c.branch_idx]
                    {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - cb.temp_c).abs() > 1e-12 {
                            cb.temp_c = tc;
                            any_changed = true;
                        }
                    }
                }
                for p in &isl.pms {
                    if let Some(hi) = p.heat_idx
                        && let MagBranch::Pm(pb) = &mut isl.net.branches[p.branch_idx]
                    {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - pb.temp_c).abs() > 1e-12 {
                            pb.temp_c = tc;
                            pm_changed = true;
                        }
                    }
                }
                if pm_changed || mmf_changed {
                    any_changed = true;
                }
                let has_ja = isl.net.branches.iter().any(|b| matches!(b, MagBranch::Core(c) if c.ja.is_some()));
                let has_wired_mmf = isl.mmfs.iter().any(|m| m.elec_wired);
                if pm_changed && !has_ja && !has_wired_mmf {
                    let disps = Self::branch_disps_for(isl);
                    let last_currents: Vec<f64> = isl
                        .mmfs
                        .iter()
                        .map(|m| {
                            if m.imposed {
                                0.0
                            } else {
                                isl.last_sol.branches.get(m.branch_idx).map(|r| r.current).unwrap_or(0.0)
                            }
                        })
                        .collect();
                    if let Ok(sol) = isl.net.refresh_algebraic_preserving_history(&disps, &last_currents) {
                        for g in &mut isl.gaps {
                            g.last_force = sol.branches.get(g.branch_idx).map(|r| r.force).unwrap_or(0.0);
                        }
                        isl.last_sol = sol;
                    }
                } else if mmf_changed {
                    let mut total_cu = 0.0;
                    for m in &isl.mmfs {
                        if !m.imposed
                            && let MagBranch::Mmf(mb) = &isl.net.branches[m.branch_idx]
                            && let Some(br) = isl.last_sol.branches.get_mut(m.branch_idx)
                        {
                            br.copper_loss = mb.r_at_temp() * br.current * br.current;
                            total_cu += br.copper_loss;
                        }
                    }
                    isl.last_sol.total_copper_loss = total_cu;
                }
            }
            for dom in domains.iter_mut() {
                let mut w_changed = false;
                let mut pm_changed = false;
                for w in &mut dom.windings {
                    if let Some(hi) = w.heat_idx {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - w.temp_c).abs() > 1e-12 {
                            w.temp_c = tc;
                            w_changed = true;
                        }
                    }
                }
                for m in &mut dom.magnets {
                    if let Some(hi) = m.heat_idx {
                        let tc = heat_hooks[hi].temp_c();
                        if (tc - m.temp_c).abs() > 1e-12 {
                            m.temp_c = tc;
                            pm_changed = true;
                        }
                    }
                }
                if !(w_changed || pm_changed) {
                    continue;
                }
                any_changed = true;
                Self::sync_domain_temps(dom);
                if pm_changed
                    && (dom.formulation == "Magnetostatic" || matches!(dom.solver, DomainSolver::Scalar3D { .. }))
                {
                    let is_3d_dom = matches!(dom.solver, DomainSolver::Scalar3D { .. } | DomainSolver::Edge3D { .. });
                    let last_w_cur: Vec<f64> = dom
                        .windings
                        .iter()
                        .map(|w| if is_3d_dom { w.solve_i } else { w.last_i })
                        .collect();
                    let _ = Self::solve_domain_static(dom, &last_w_cur);
                } else if w_changed {
                    // Refresh stranded winding copper loss P(T) = R(T) I^2 immediately without re-solving FE
                    for w in &dom.windings {
                        if w.solid {
                            continue;
                        }
                        let r_eff = ((w.r_dc + w.r_end) * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05)).max(1e-6);
                        match &mut dom.solver {
                            DomainSolver::Planar { last_sol, .. } => {
                                if let Some(cu) = last_sol.winding_copper_loss.get_mut(w.winding_idx) {
                                    let cur = last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0);
                                    *cu = r_eff * cur * cur;
                                }
                            }
                            DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                                let s = if w.on_rotor { last_rotor } else { last_stator };
                                if let Some(cu) = s.winding_copper_loss.get_mut(w.winding_idx) {
                                    let cur = s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0);
                                    *cu = r_eff * cur * cur;
                                }
                            }
                            DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                                let s = match w.band_idx {
                                    Some(k) => last_movers.get_mut(k).unwrap_or(last_stator),
                                    None => last_stator,
                                };
                                if let Some(cu) = s.winding_copper_loss.get_mut(w.winding_idx) {
                                    let cur = s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0);
                                    *cu = r_eff * cur * cur;
                                }
                            }
                            DomainSolver::Axi { last_sol, .. } => {
                                if let Some(cu) = last_sol.winding_copper_loss.get_mut(w.winding_idx) {
                                    let cur = last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0);
                                    *cu = r_eff * cur * cur;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        if any_changed {
            self.collect_channels();
        }
    }

    /// Updates all output channels in `self.out`.
    pub fn collect_channels(&mut self) {
        for isl in &self.islands {
            let sol = &isl.last_sol;
            for g in &isl.gaps {
                if let Some(r) = sol.branches.get(g.branch_idx) {
                    self.out[g.out_base] = r.flux;
                    self.out[g.out_base + 1] = r.b;
                    self.out[g.out_base + 2] = r.mmf_drop;
                    self.out[g.out_base + 3] = r.reluctance;
                    let gap_val = if let MagBranch::Reluctance(rb) = &isl.net.branches[g.branch_idx] {
                        rb.effective_gap(g.last_disp)
                    } else {
                        0.0
                    };
                    self.out[g.out_base + 4] = gap_val;
                    self.out[g.out_base + 5] = r.force;
                    self.out[g.out_base + 6] = r.energy;
                }
            }
            for c in &isl.cores {
                if let Some(r) = sol.branches.get(c.branch_idx) {
                    let mu_r = if r.h.abs() > 1e-12 { (r.b / (MU0 * r.h)).abs() } else { 1.0 };
                    let t_k = c.heat_idx.map(|i| self.heat_hooks[i].temp_k).unwrap_or(298.15);
                    self.out[c.out_base] = r.flux;
                    self.out[c.out_base + 1] = r.b;
                    self.out[c.out_base + 2] = r.h;
                    self.out[c.out_base + 3] = mu_r;
                    self.out[c.out_base + 4] = r.core_loss;
                    self.out[c.out_base + 5] = t_k;
                }
            }
            for p in &isl.pms {
                if let Some(r) = sol.branches.get(p.branch_idx) {
                    self.out[p.out_base] = r.flux;
                    self.out[p.out_base + 1] = r.b;
                    self.out[p.out_base + 2] = r.h;
                    self.out[p.out_base + 3] = if r.demagnetized { 1.0 } else { 0.0 };
                }
            }
            for m in &isl.mmfs {
                if let Some(r) = sol.branches.get(m.branch_idx) {
                    let mmf_val = if let MagBranch::Mmf(mb) = &isl.net.branches[m.branch_idx] {
                        mb.turns * r.current
                    } else {
                        r.mmf_drop
                    };
                    self.out[m.out_base] = r.flux;
                    self.out[m.out_base + 1] = mmf_val;
                    self.out[m.out_base + 2] = r.current;
                    self.out[m.out_base + 3] = r.voltage;
                    self.out[m.out_base + 4] = r.back_emf;
                    self.out[m.out_base + 5] = r.copper_loss;
                }
            }
            for pr in &isl.probes {
                if let Some(r) = sol.branches.get(pr.branch_idx) {
                    self.out[pr.out_base] = r.flux;
                    self.out[pr.out_base + 1] = r.b;
                    self.out[pr.out_base + 2] = r.dflux_dt;
                }
            }
        }

        for dom in &self.domains {
            let (e_st, ce_st, max_b, eddy_w) = match &dom.solver {
                DomainSolver::Planar { last_sol, .. } => (
                    last_sol.total_energy,
                    last_sol.total_coenergy,
                    last_sol.max_b,
                    last_sol.total_eddy_loss,
                ),
                DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => (
                    last_stator.total_energy + last_rotor.total_energy,
                    last_stator.total_coenergy + last_rotor.total_coenergy,
                    last_stator.max_b.max(last_rotor.max_b),
                    last_stator.total_eddy_loss + last_rotor.total_eddy_loss,
                ),
                DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => (
                    last_stator.total_energy + last_movers.iter().map(|m| m.total_energy).sum::<f64>(),
                    last_stator.total_coenergy + last_movers.iter().map(|m| m.total_coenergy).sum::<f64>(),
                    last_movers.iter().fold(last_stator.max_b, |a, m| a.max(m.max_b)),
                    last_stator.total_eddy_loss + last_movers.iter().map(|m| m.total_eddy_loss).sum::<f64>(),
                ),
                DomainSolver::Axi { last_sol, .. } => (
                    last_sol.total_energy,
                    last_sol.total_coenergy,
                    last_sol.max_b,
                    last_sol.total_eddy_loss,
                ),
                DomainSolver::Scalar3D { last_sol, .. } => (
                    last_sol.energy,
                    last_sol.coenergy,
                    last_sol.max_b,
                    0.0,
                ),
                DomainSolver::Edge3D { last_energy, last_coenergy, last_max_b, last_eddy_loss, .. } => (
                    *last_energy,
                    *last_coenergy,
                    *last_max_b,
                    *last_eddy_loss,
                ),
            };
            self.out[dom.out_base] = e_st;
            self.out[dom.out_base + 1] = ce_st;
            self.out[dom.out_base + 2] = max_b;
            self.out[dom.out_base + 3] = eddy_w;
            self.out[dom.out_base + 4] = dom.last_core_loss_w;

            let n_active_3d = dom.windings.iter().filter(|x| x.solve_i != 0.0).count();
            for w in &dom.windings {
                let (cur, volt, psi, cu) = match &dom.solver {
                    DomainSolver::Planar { last_sol, .. } => (
                        last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_voltages.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                    ),
                    DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                        let s = if w.on_rotor { last_rotor } else { last_stator };
                        (
                            s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_voltages.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                        )
                    }
                    DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                        let s = match w.band_idx {
                            Some(k) => last_movers.get(k).unwrap_or(last_stator),
                            None => last_stator,
                        };
                        (
                            s.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_voltages.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                            s.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                        )
                    }
                    DomainSolver::Axi { last_sol, .. } => (
                        last_sol.winding_currents.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_voltages.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_flux_linkage.get(w.winding_idx).copied().unwrap_or(0.0),
                        last_sol.winding_copper_loss.get(w.winding_idx).copied().unwrap_or(0.0),
                    ),
                    // 3D scalar potential: the imposed current; Ψ = 2W / I when this is the only current-carrying winding of a
                    // linear problem without magnets (W is the total field energy, so W = ½ L I² and Ψ = L I). Otherwise Ψ is
                    // not separable from the stored energy and reads 0.
                    DomainSolver::Scalar3D { materials, last_sol, .. } => {
                        let separable = n_active_3d == 1
                            && w.solve_i != 0.0
                            && dom.magnets.is_empty()
                            && materials.iter().all(|m| m.bh.is_linear());
                        let psi = if separable { 2.0 * last_sol.energy / w.solve_i } else { 0.0 };
                        (w.solve_i, 0.0, psi, 0.0)
                    }
                    // 3D edge elements: the imposed current and Ψ = ∫ A·J_unit dV from the edge solution
                    DomainSolver::Edge3D { .. } => (w.solve_i, 0.0, w.edge_psi, 0.0),
                };
                let l_3d = (matches!(dom.solver, DomainSolver::Scalar3D { .. } | DomainSolver::Edge3D { .. })
                    && n_active_3d == 1
                    && w.solve_i != 0.0
                    && psi != 0.0)
                    .then(|| psi / w.solve_i);
                let l_self = l_3d.unwrap_or_else(|| {
                    dom.last_inductance
                        .get(w.winding_idx)
                        .and_then(|r| r.get(w.winding_idx))
                        .copied()
                        .unwrap_or(w.l_end)
                });
                let r_base = if w.solid { w.r_end } else { w.r_dc + w.r_end };
                let r_eff = (r_base * (1.0 + w.alpha_r * (w.temp_c - w.t_ref)).max(0.05)).max(1e-6);
                self.out[w.out_base] = cur;
                self.out[w.out_base + 1] = volt;
                self.out[w.out_base + 2] = psi;
                self.out[w.out_base + 3] = l_self;
                self.out[w.out_base + 4] = volt - r_eff * cur;
                self.out[w.out_base + 5] = cu;
                self.out[w.out_base + 6] = 0.0;
            }

            for m in &dom.magnets {
                let r_set: HashSet<u32> = m.region_ids.iter().copied().collect();
                let mut sum_vol = 0.0;
                let mut sum_b_vol = 0.0;
                let mut sum_eddy = 0.0;
                let mut min_h_par = f64::INFINITY;
                let mut scan_2d = |mesh: &Mesh, sol: &Fem2dSolution, depth: f64| {
                    for (ei, e) in mesh.elems.iter().enumerate() {
                        if !r_set.contains(&mesh.elem_region_of(ei)) {
                            continue;
                        }
                        let p0 = mesh.nodes[e[0] as usize];
                        let p1 = mesh.nodes[e[1] as usize];
                        let p2 = mesh.nodes[e[2] as usize];
                        let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
                        let vol = area * depth;
                        let bv = sol.elem_b.get(ei).copied().unwrap_or([0.0, 0.0]);
                        let hv = sol.elem_h.get(ei).copied().unwrap_or([0.0, 0.0]);
                        let cx = (p0[0] + p1[0] + p2[0]) / 3.0;
                        let cy = (p0[1] + p1[1] + p2[1]) / 3.0;
                        let dir = compute_pm_dir_2d(&m.dir_mode, m.dir, m.pole_pairs, m.origin, [cx, cy]);
                        let h_par = hv[0] * dir[0] + hv[1] * dir[1];
                        sum_vol += vol;
                        sum_b_vol += vol * bv[0].hypot(bv[1]);
                        sum_eddy += vol * sol.elem_eddy_loss.get(ei).copied().unwrap_or(0.0);
                        min_h_par = min_h_par.min(h_par);
                    }
                };
                let (margin, _demag) = match &dom.solver {
                    DomainSolver::Planar { model, last_sol, .. } => {
                        scan_2d(&model.mesh, last_sol, model.depth);
                        (last_sol.pm_min_demag_margin_pct, last_sol.pm_demagnetized)
                    }
                    DomainSolver::PlanarSliding { model, last_stator, last_rotor, .. } => {
                        scan_2d(&model.stator.mesh, last_stator, model.stator.depth);
                        scan_2d(&model.rotor.mesh, last_rotor, model.rotor.depth);
                        (
                            last_stator.pm_min_demag_margin_pct.min(last_rotor.pm_min_demag_margin_pct),
                            last_stator.pm_demagnetized || last_rotor.pm_demagnetized,
                        )
                    }
                    DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, .. } => {
                        scan_2d(&model.stator.mesh, last_stator, model.stator.depth);
                        let mut m_min = last_stator.pm_min_demag_margin_pct;
                        let mut dem = last_stator.pm_demagnetized;
                        for (mv, ms) in model.movers.iter().zip(last_movers) {
                            scan_2d(&mv.mesh, ms, mv.depth);
                            m_min = m_min.min(ms.pm_min_demag_margin_pct);
                            dem |= ms.pm_demagnetized;
                        }
                        (m_min, dem)
                    }
                    DomainSolver::Axi { model, last_sol, .. } => {
                        for (ei, e) in model.elems.iter().enumerate() {
                            if !r_set.contains(&model.mesh.elem_region_of(ei)) {
                                continue;
                            }
                            let p0 = model.nodes[e[0]];
                            let p1 = model.nodes[e[1]];
                            let p2 = model.nodes[e[2]];
                            let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
                            let rc = ((p0[0] + p1[0] + p2[0]) / 3.0).max(0.0);
                            let vol = 2.0 * PI * rc * area;
                            let bv = last_sol.elem_b.get(ei).copied().unwrap_or([0.0, 0.0]);
                            let hv = last_sol.elem_h.get(ei).copied().unwrap_or([0.0, 0.0]);
                            let zc = (p0[1] + p1[1] + p2[1]) / 3.0;
                            let dir = compute_pm_dir_2d(&m.dir_mode, m.dir, m.pole_pairs, m.origin, [rc, zc]);
                            sum_vol += vol;
                            sum_b_vol += vol * bv[0].hypot(bv[1]);
                            sum_eddy += vol * last_sol.elem_eddy_loss.get(ei).copied().unwrap_or(0.0);
                            min_h_par = min_h_par.min(hv[0] * dir[0] + hv[1] * dir[1]);
                        }
                        (last_sol.pm_min_demag_margin_pct, last_sol.pm_demagnetized)
                    }
                    _ => (100.0, false),
                };
                self.out[m.out_base] = if sum_vol > 0.0 { sum_b_vol / sum_vol } else { max_b };
                self.out[m.out_base + 1] = if min_h_par.is_finite() { min_h_par } else { 0.0 };
                self.out[m.out_base + 2] = sum_eddy;
                self.out[m.out_base + 3] = margin;
            }

            for mot in &dom.motions {
                let f = mot.last_load.force;
                let tr = mot.last_load.torque;
                let fmag = norm3(f);
                self.out[mot.out_base] = f[0];
                self.out[mot.out_base + 1] = f[1];
                self.out[mot.out_base + 2] = f[2];
                self.out[mot.out_base + 3] = fmag;
                self.out[mot.out_base + 4] = tr[0];
                self.out[mot.out_base + 5] = tr[1];
                self.out[mot.out_base + 6] = tr[2];
                self.out[mot.out_base + 7] = mot.last_disp;
                self.out[mot.out_base + 8] = mot.last_vel;
            }

            for pr in &dom.probes {
                let (b, h_mag, jz, az) = sample_domain_probe(&dom.solver, pr);
                let b_mag = norm3(b);
                let sig_val = match pr.component.as_str() {
                    "Bx" => b[0],
                    "By" => b[1],
                    "Bz" => b[2],
                    "|H|" => h_mag,
                    "Jz" => jz,
                    "Az" => az,
                    _ => b_mag,
                };
                self.out[pr.out_base] = b[0];
                self.out[pr.out_base + 1] = b[1];
                self.out[pr.out_base + 2] = b[2];
                self.out[pr.out_base + 3] = b_mag;
                self.out[pr.out_base + 4] = h_mag;
                self.out[pr.out_base + 5] = jz;
                self.out[pr.out_base + 6] = az;
                self.out[pr.out_base + 7] = sig_val;
            }
        }
    }

    fn build_scalar3d_frame(t: f64, last_sol: &ScalarResult) -> Mag3dFrame {
        let phi: Vec<f32> = last_sol.phi.iter().map(|&v| v as f32).collect();
        let bx: Vec<f32> = last_sol.elem_b.iter().map(|b| b[0] as f32).collect();
        let by: Vec<f32> = last_sol.elem_b.iter().map(|b| b[1] as f32).collect();
        let bz: Vec<f32> = last_sol.elem_b.iter().map(|b| b[2] as f32).collect();
        let hx: Vec<f32> = last_sol.elem_h.iter().map(|h| h[0] as f32).collect();
        let hy: Vec<f32> = last_sol.elem_h.iter().map(|h| h[1] as f32).collect();
        let hz: Vec<f32> = last_sol.elem_h.iter().map(|h| h[2] as f32).collect();
        Mag3dFrame::from_slices(t, None, &phi, &bx, &by, &bz, &[], &[])
            .with_h_and_energy(&hx, &hy, &hz, &[])
    }

    fn build_edge3d_frame(
        t: f64,
        last_b: &[[f64; 3]],
        last_h: &[[f64; 3]],
        last_je: &[[f64; 3]],
        last_loss: &[f64],
    ) -> Mag3dFrame {
        let bx: Vec<f32> = last_b.iter().map(|b| b[0] as f32).collect();
        let by: Vec<f32> = last_b.iter().map(|b| b[1] as f32).collect();
        let bz: Vec<f32> = last_b.iter().map(|b| b[2] as f32).collect();
        let hx: Vec<f32> = last_h.iter().map(|h| h[0] as f32).collect();
        let hy: Vec<f32> = last_h.iter().map(|h| h[1] as f32).collect();
        let hz: Vec<f32> = last_h.iter().map(|h| h[2] as f32).collect();
        let jm: Vec<f32> = last_je.iter().map(|j| norm3(*j) as f32).collect();
        let ld: Vec<f32> = last_loss.iter().map(|&p| p as f32).collect();
        Mag3dFrame::from_slices(t, None, &[], &bx, &by, &bz, &jm, &ld)
            .with_h_and_energy(&hx, &hy, &hz, &[])
    }

    fn downsample_vec<T>(v: &mut Vec<T>, max_frames: usize) {
        if max_frames == 0 {
            v.clear();
            return;
        }
        if max_frames == 1 {
            if v.len() > 1 {
                let last = v.pop().unwrap();
                v.clear();
                v.push(last);
            }
            return;
        }
        while v.len() > max_frames {
            let last_idx = v.len() - 1;
            let mut idx = 0usize;
            v.retain(|_| {
                let keep = (idx % 2 == 0) || (idx == last_idx);
                idx += 1;
                keep
            });
        }
    }

    /// Captures one time frame for 0D (`MagIslandViz`/`CoreBhViz`), 2D (`MagViz`), and 3D (`Mag3dViz`) visualization viewers.
    pub fn collect_viz_frame(&mut self, t: f64) {
        for isl in &mut self.islands {
            for cb in &isl.cores {
                if let Some(br) = isl.last_sol.branches.get(cb.branch_idx)
                    && let Some(cv) = isl.core_viz.get_mut(cb.viz_idx)
                {
                    cv.push_sample(t, br.h, br.b);
                }
            }
            isl.viz_frames.push(Self::build_island_frame(isl, t, None, None));
        }
        for dom in &mut self.domains {
            let mot_disp = dom.motions.first().map(|m| m.last_disp).unwrap_or(0.0);
            let mot_rot = dom.motions.first().is_some_and(|m| m.rotational);
            match &mut dom.solver {
                DomainSolver::Planar { last_sol, frames, .. } => {
                    frames.push(MagFrame::from_fem2d(
                        t,
                        last_sol,
                        if mot_rot { mot_disp } else { 0.0 },
                        if !mot_rot { mot_disp } else { 0.0 },
                    ));
                }
                DomainSolver::PlanarSliding {
                    last_stator,
                    last_rotor,
                    stator_frames,
                    rotor_frames,
                    shift,
                    sliding_motion_idx,
                    ..
                } => {
                    let s_rot = dom.motions.get(*sliding_motion_idx).is_some_and(|m| m.rotational);
                    stator_frames.push(MagFrame::from_fem2d(t, last_stator, 0.0, 0.0));
                    rotor_frames.push(MagFrame::from_fem2d(
                        t,
                        last_rotor,
                        if s_rot { *shift } else { 0.0 },
                        if !s_rot { *shift } else { 0.0 },
                    ));
                }
                DomainSolver::PlanarMultiSliding {
                    last_stator,
                    last_movers,
                    stator_frames,
                    mover_frames,
                    shifts,
                    motion_indices,
                    ..
                } => {
                    stator_frames.push(MagFrame::from_fem2d(t, last_stator, 0.0, 0.0));
                    for (k, ms) in last_movers.iter().enumerate() {
                        let m_rot = motion_indices
                            .get(k)
                            .and_then(|&mi| dom.motions.get(mi))
                            .is_some_and(|m| m.rotational);
                        let sh = shifts.get(k).copied().unwrap_or(0.0);
                        mover_frames[k].push(MagFrame::from_fem2d(
                            t,
                            ms,
                            if m_rot { sh } else { 0.0 },
                            if !m_rot { sh } else { 0.0 },
                        ));
                    }
                }
                DomainSolver::Axi { last_sol, frames, .. } => {
                    frames.push(MagFrame::from_axi(t, last_sol));
                }
                DomainSolver::Scalar3D { last_sol, frames, .. } => {
                    frames.push(Self::build_scalar3d_frame(t, last_sol));
                }
                DomainSolver::Edge3D { last_b, last_h, last_je, last_loss, frames, .. } => {
                    frames.push(Self::build_edge3d_frame(t, last_b, last_h, last_je, last_loss));
                }
            }
        }
    }

    /// Builds a 0D reluctance visualization frame from `isl.last_sol` (or AC phasor `ac` when given).
    fn build_island_frame(
        isl: &Island0D,
        t: f64,
        freq: Option<f64>,
        ac: Option<&super::reluctance::ReluctanceAcSolution>,
    ) -> ReluctanceFrameViz {
        let sol = &isl.last_sol;
        let mut meta: Vec<(usize, &str, &str)> = Vec::new();
        for m in &isl.mmfs {
            meta.push((m.branch_idx, m.comp_name.as_str(), "mag_mmf"));
        }
        for c in &isl.cores {
            meta.push((c.branch_idx, c.comp_name.as_str(), "mag_core"));
        }
        for p in &isl.pms {
            meta.push((p.branch_idx, p.comp_name.as_str(), "mag_pm"));
        }
        for g in &isl.gaps {
            meta.push((g.branch_idx, g.comp_name.as_str(), "mag_reluctance"));
        }
        for pr in &isl.probes {
            meta.push((pr.branch_idx, pr.comp_name.as_str(), "mag_flux_probe"));
        }
        meta.sort_by_key(|x| x.0);

        let mut branches = Vec::with_capacity(meta.len());
        let mut peak_b = 0.0f64;
        let mut min_margin = 100.0f64;
        let mut demag = false;
        for (bi, comp, kind) in meta {
            let dc = sol.branches.get(bi);
            let (mut flux_wb, mut flux_im_wb, mut b_t, h_am, force_n, energy_j, margin, is_demag) = match dc {
                Some(r) => (
                    r.flux,
                    0.0,
                    r.b,
                    r.h,
                    r.force,
                    r.energy,
                    r.demag_margin_pct,
                    r.demagnetized,
                ),
                None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, false),
            };
            if let Some(ac_sol) = ac
                && let Some(&phi) = ac_sol.branch_flux.get(bi)
            {
                flux_wb = phi.re;
                flux_im_wb = phi.im;
                let area = match isl.net.branches.get(bi) {
                    Some(MagBranch::Core(c)) => c.effective_area(),
                    Some(MagBranch::Pm(p)) => p.area,
                    Some(MagBranch::Reluctance(r)) => r.area,
                    _ => 0.0,
                };
                if area > 1e-18 {
                    b_t = phi.norm() / area;
                }
            }
            peak_b = peak_b.max(b_t.abs());
            if is_demag {
                demag = true;
            }
            if kind == "mag_pm" {
                min_margin = min_margin.min(margin);
            }
            branches.push(ReluctanceBranchViz {
                comp: comp.to_string(),
                kind: kind.to_string(),
                flux_wb,
                flux_im_wb,
                b_t,
                h_am,
                force_n,
                energy_j,
                demag_margin_pct: margin,
                demagnetized: is_demag,
            });
        }
        ReluctanceFrameViz {
            t,
            freq,
            stored_energy_j: sol.total_energy,
            core_loss_w: ac.map(|a| a.total_core_loss).unwrap_or(sol.total_core_loss),
            copper_loss_w: sol.total_copper_loss,
            peak_b_t: peak_b,
            min_demag_margin_pct: min_margin,
            demagnetized: demag,
            branches,
        }
    }

    fn build_viz(&self, include_frames: bool) -> (Option<MagViz>, Option<Mag3dViz>) {
        let mut mv = MagViz {
            layout: self.layout.clone(),
            ..Default::default()
        };
        let mut mv3 = Mag3dViz::default();

        for isl in &self.islands {
            for c in &isl.core_viz {
                if include_frames {
                    if !c.history.is_empty() {
                        mv.cores.push(c.clone());
                    }
                } else {
                    mv.cores.push(CoreBhViz {
                        comp: c.comp.clone(),
                        curve: c.curve.clone(),
                        history: Vec::new(),
                    });
                }
            }
            if include_frames {
                if !isl.viz_frames.is_empty() {
                    mv.islands.push(MagIslandViz {
                        name: isl.name.clone(),
                        frames: isl.viz_frames.clone(),
                    });
                }
            } else {
                mv.islands.push(MagIslandViz {
                    name: isl.name.clone(),
                    frames: Vec::new(),
                });
            }
        }
        for dom in &self.domains {
            let probes_2d: Vec<MagProbeViz> = dom
                .probes
                .iter()
                .map(|p| MagProbeViz { name: p.comp_name.clone(), pos: [p.pos[0], p.pos[1]] })
                .collect();
            let (dom_axis, dom_origin, dom_motion_axis) = if let Some(m) = dom.motions.first() {
                let ax = if m.rotational { m.axis } else { [0.0, 0.0, 1.0] };
                let m_ax = if m.rotational { [0.0; 3] } else { m.axis };
                (ax, m.origin, m_ax)
            } else {
                ([0.0, 0.0, 1.0], [0.0; 3], [0.0; 3])
            };
            match &dom.solver {
                DomainSolver::Planar { model, frames, .. } => {
                    let mut dv = MagDomainViz::from_fem2d(
                        &dom.comp_name,
                        model,
                        dom.region_names.clone(),
                        dom.region_kinds.clone(),
                        probes_2d,
                    );
                    dv.axis = dom_axis;
                    dv.origin = dom_origin;
                    dv.motion_axis = dom_motion_axis;
                    if include_frames {
                        dv.frames = frames.clone();
                    }
                    mv.domains.push(dv);
                }
                DomainSolver::PlanarSliding {
                    model,
                    stator_frames,
                    rotor_frames,
                    stator_region_names,
                    stator_region_kinds,
                    rotor_region_names,
                    rotor_region_kinds,
                    ..
                } => {
                    let mut ds = MagDomainViz::from_fem2d(
                        format!("{} (stator)", dom.comp_name),
                        &model.stator,
                        stator_region_names.clone(),
                        stator_region_kinds.clone(),
                        probes_2d.clone(),
                    );
                    ds.axis = dom_axis;
                    ds.origin = dom_origin;
                    ds.motion_axis = dom_motion_axis;
                    if include_frames {
                        ds.frames = stator_frames.clone();
                    }
                    mv.domains.push(ds);
                    let mut dr = MagDomainViz::from_fem2d(
                        format!("{} (rotor)", dom.comp_name),
                        &model.rotor,
                        rotor_region_names.clone(),
                        rotor_region_kinds.clone(),
                        probes_2d,
                    );
                    dr.axis = dom_axis;
                    dr.origin = dom_origin;
                    dr.motion_axis = dom_motion_axis;
                    if include_frames {
                        dr.frames = rotor_frames.clone();
                    }
                    mv.domains.push(dr);
                }
                DomainSolver::PlanarMultiSliding {
                    model,
                    stator_frames,
                    mover_frames,
                    region_names,
                    region_kinds,
                    motion_indices,
                    ..
                } => {
                    let mut ds = MagDomainViz::from_fem2d(
                        format!("{} (stator)", dom.comp_name),
                        &model.stator,
                        region_names.clone(),
                        region_kinds.clone(),
                        probes_2d.clone(),
                    );
                    ds.axis = dom_axis;
                    ds.origin = dom_origin;
                    ds.motion_axis = dom_motion_axis;
                    if include_frames {
                        ds.frames = stator_frames.clone();
                    }
                    mv.domains.push(ds);
                    for (k, mv_mod) in model.movers.iter().enumerate() {
                        let (m_axis, m_origin, m_motion_axis) = motion_indices
                            .get(k)
                            .and_then(|&mi| dom.motions.get(mi))
                            .map(|m| {
                                let ax = if m.rotational { m.axis } else { [0.0, 0.0, 1.0] };
                                let max = if m.rotational { [0.0; 3] } else { m.axis };
                                (ax, m.origin, max)
                            })
                            .unwrap_or((dom_axis, dom_origin, dom_motion_axis));
                        let mut dr = MagDomainViz::from_fem2d(
                            format!("{} (mover {})", dom.comp_name, k + 1),
                            mv_mod,
                            region_names.clone(),
                            region_kinds.clone(),
                            probes_2d.clone(),
                        );
                        dr.axis = m_axis;
                        dr.origin = m_origin;
                        dr.motion_axis = m_motion_axis;
                        if include_frames {
                            dr.frames = mover_frames[k].clone();
                        }
                        mv.domains.push(dr);
                    }
                }
                DomainSolver::Axi { model, frames, .. } => {
                    let mut dv = MagDomainViz::from_axi(
                        &dom.comp_name,
                        model,
                        dom.region_names.clone(),
                        dom.region_kinds.clone(),
                        probes_2d,
                    );
                    dv.axis = dom_axis;
                    dv.origin = dom_origin;
                    dv.motion_axis = dom_motion_axis;
                    if include_frames {
                        dv.frames = frames.clone();
                    }
                    mv.domains.push(dv);
                }
                DomainSolver::Scalar3D { mesh, frames, .. } | DomainSolver::Edge3D { mesh, frames, .. } => {
                    let verts: Vec<[f32; 3]> = mesh.nodes.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
                    let tets: Vec<[u32; 4]> = mesh.elems.iter().map(|e| [e[0], e[1], e[2], e[3]]).collect();
                    let elem_region: Vec<u32> = (0..mesh.elems.len()).map(|ei| mesh.elem_region_of(ei)).collect();
                    let probes_3d: Vec<MagProbe3dViz> = dom
                        .probes
                        .iter()
                        .map(|p| MagProbe3dViz {
                            name: p.comp_name.clone(),
                            pos: p.pos,
                        })
                        .collect();
                    let coils_3d: Vec<MagCoil3dViz> = dom
                        .windings
                        .iter()
                        .filter(|w| w.coil_shape != "Region / Mesh" && !w.coil_shape.is_empty() && w.radius > 1e-9)
                        .map(|w| MagCoil3dViz {
                            name: w.comp_name.clone(),
                            shape: w.coil_shape.clone(),
                            center: w.center,
                            axis: unit3(w.axis),
                            radius: w.radius,
                            r_outer: w.r_outer,
                            length: w.coil_len,
                            turns: w.turns,
                        })
                        .collect();
                    mv3.domains.push(Mag3dDomainViz {
                        comp: dom.comp_name.clone(),
                        verts,
                        surf_tris: mesh.tris.clone(),
                        tets,
                        elem_region,
                        region_names: dom.region_names.clone(),
                        probes: probes_3d,
                        coils: coils_3d,
                        frames: if include_frames { frames.clone() } else { Vec::new() },
                    });
                }
            }
        }
        (
            (!mv.is_empty()).then_some(mv),
            (!mv3.domains.is_empty()).then_some(mv3),
        )
    }

    /// Exports 0D/2D (`MagViz`) and 3D (`Mag3dViz`) visualization payloads at the end of a run.
    pub fn finish_viz(&self) -> (Option<MagViz>, Option<Mag3dViz>) {
        self.build_viz(true)
    }

    /// Returns true if the runtime contains at least one 2D planar, sliding-band, or axisymmetric FE domain.
    pub fn has_2d_or_axi_domains(&self) -> bool {
        self.domains.iter().any(|d| {
            matches!(
                d.solver,
                DomainSolver::Planar { .. }
                    | DomainSolver::PlanarSliding { .. }
                    | DomainSolver::PlanarMultiSliding { .. }
                    | DomainSolver::Axi { .. }
            )
        })
    }

    /// Returns true if the runtime contains at least one 3D scalar or edge-element FE domain.
    pub fn has_3d_domains(&self) -> bool {
        self.domains.iter().any(|d| {
            matches!(
                d.solver,
                DomainSolver::Scalar3D { .. } | DomainSolver::Edge3D { .. }
            )
        })
    }

    /// Returns true if the runtime contains at least one 0D magnetic reluctance island.
    pub fn has_islands(&self) -> bool {
        !self.islands.is_empty()
    }

    /// Builds static visualization geometry/metadata templates with empty `frames` / `history`
    /// (preserving meshes, regions, probes, coils, 0D layout, and core reference B-H curves)
    /// for one-time `RtInit` transmission to `RealtimeView`.
    pub fn viz_static_templates(&self) -> (Option<MagViz>, Option<Mag3dViz>) {
        self.build_viz(false)
    }

    /// Captures one live frame per 2D/axi/sliding domain member (matching the exact order of
    /// [`Self::viz_static_templates`]) and per 3D domain without mutating `self`, together with
    /// summary telemetry `[peak_b_t, stored_energy_j, core_loss_w, eddy_loss_w, copper_loss_w, max_em_force_or_torque]`.
    pub fn capture_live_frames(&self, t: f64) -> (Vec<MagFrame>, Vec<Mag3dFrame>, [f64; 6]) {
        let mut frames_2d = Vec::new();
        let mut frames_3d = Vec::new();
        for dom in &self.domains {
            let mot_disp = dom.motions.first().map(|m| m.last_disp).unwrap_or(0.0);
            let mot_rot = dom.motions.first().is_some_and(|m| m.rotational);
            match &dom.solver {
                DomainSolver::Planar { last_sol, .. } => {
                    frames_2d.push(MagFrame::from_fem2d(
                        t,
                        last_sol,
                        if mot_rot { mot_disp } else { 0.0 },
                        if !mot_rot { mot_disp } else { 0.0 },
                    ));
                }
                DomainSolver::PlanarSliding {
                    last_stator,
                    last_rotor,
                    shift,
                    sliding_motion_idx,
                    ..
                } => {
                    let s_rot = dom.motions.get(*sliding_motion_idx).is_some_and(|m| m.rotational);
                    frames_2d.push(MagFrame::from_fem2d(t, last_stator, 0.0, 0.0));
                    frames_2d.push(MagFrame::from_fem2d(
                        t,
                        last_rotor,
                        if s_rot { *shift } else { 0.0 },
                        if !s_rot { *shift } else { 0.0 },
                    ));
                }
                DomainSolver::PlanarMultiSliding {
                    last_stator,
                    last_movers,
                    shifts,
                    motion_indices,
                    ..
                } => {
                    frames_2d.push(MagFrame::from_fem2d(t, last_stator, 0.0, 0.0));
                    for (k, ms) in last_movers.iter().enumerate() {
                        let m_rot = motion_indices
                            .get(k)
                            .and_then(|&mi| dom.motions.get(mi))
                            .is_some_and(|m| m.rotational);
                        let sh = shifts.get(k).copied().unwrap_or(0.0);
                        frames_2d.push(MagFrame::from_fem2d(
                            t,
                            ms,
                            if m_rot { sh } else { 0.0 },
                            if !m_rot { sh } else { 0.0 },
                        ));
                    }
                }
                DomainSolver::Axi { last_sol, .. } => {
                    frames_2d.push(MagFrame::from_axi(t, last_sol));
                }
                DomainSolver::Scalar3D { last_sol, .. } => {
                    frames_3d.push(Self::build_scalar3d_frame(t, last_sol));
                }
                DomainSolver::Edge3D { last_b, last_h, last_je, last_loss, .. } => {
                    frames_3d.push(Self::build_edge3d_frame(t, last_b, last_h, last_je, last_loss));
                }
            }
        }
        let s = self.summary();
        let mut max_em = 0.0f64;
        for isl in &self.islands {
            for g in &isl.gaps {
                max_em = max_em.max(g.last_force.abs());
            }
        }
        for dom in &self.domains {
            for m in &dom.motions {
                max_em = max_em
                    .max(norm3(m.last_load.force))
                    .max(norm3(m.last_load.torque));
            }
        }
        (
            frames_2d,
            frames_3d,
            [
                s.peak_b_t,
                s.total_stored_energy_j,
                s.total_core_loss_w,
                s.total_eddy_loss_w,
                s.total_copper_loss_w,
                max_em,
            ],
        )
    }

    /// Halves any stored domain/island/core visualization history exceeding `max_frames` by keeping
    /// even indices plus the final frame so realtime memory stays bounded.
    pub fn downsample_viz_frames(&mut self, max_frames: usize) {
        for isl in &mut self.islands {
            Self::downsample_vec(&mut isl.viz_frames, max_frames);
            for c in &mut isl.core_viz {
                Self::downsample_vec(&mut c.history, max_frames);
            }
        }
        for dom in &mut self.domains {
            match &mut dom.solver {
                DomainSolver::Planar { frames, .. }
                | DomainSolver::Axi { frames, .. } => {
                    Self::downsample_vec(frames, max_frames);
                }
                DomainSolver::PlanarSliding {
                    stator_frames,
                    rotor_frames,
                    ..
                } => {
                    Self::downsample_vec(stator_frames, max_frames);
                    Self::downsample_vec(rotor_frames, max_frames);
                }
                DomainSolver::PlanarMultiSliding {
                    stator_frames,
                    mover_frames,
                    ..
                } => {
                    Self::downsample_vec(stator_frames, max_frames);
                    for mf in mover_frames {
                        Self::downsample_vec(mf, max_frames);
                    }
                }
                DomainSolver::Scalar3D { frames, .. }
                | DomainSolver::Edge3D { frames, .. } => {
                    Self::downsample_vec(frames, max_frames);
                }
            }
        }
    }

    /// Clears all stored 0D/2D/3D visualization frames and core B-H operating-point histories.
    pub fn clear_viz_frames(&mut self) {
        for isl in &mut self.islands {
            isl.viz_frames.clear();
            for c in &mut isl.core_viz {
                c.history.clear();
            }
        }
        for dom in &mut self.domains {
            match &mut dom.solver {
                DomainSolver::Planar { frames, .. }
                | DomainSolver::Axi { frames, .. } => frames.clear(),
                DomainSolver::PlanarSliding {
                    stator_frames,
                    rotor_frames,
                    ..
                } => {
                    stator_frames.clear();
                    rotor_frames.clear();
                }
                DomainSolver::PlanarMultiSliding {
                    stator_frames,
                    mover_frames,
                    ..
                } => {
                    stator_frames.clear();
                    for mf in mover_frames {
                        mf.clear();
                    }
                }
                DomainSolver::Scalar3D { frames, .. }
                | DomainSolver::Edge3D { frames, .. } => frames.clear(),
            }
        }
    }

    /// Frequency-domain MQS & 0D AC small-signal sweep over `freqs` [Hz].
    ///
    /// Returns `(fields_for_3d_viewer, spectra)` for `CaseResult::fields` and `CaseResult::spectra`.
    pub fn solve_frequency(&mut self, freqs: &[f64]) -> Result<(Vec<FieldResult>, Vec<Spectrum>), String> {
        let mut fields = Vec::new();
        let mut spectra = Vec::new();
        if freqs.is_empty() {
            return Ok((fields, spectra));
        }

        // Ensure DC operating point exists for 0D reluctance small-signal linearization
        self.solve_static(0.0)?;

        for isl in &mut self.islands {
            isl.viz_frames.clear();
            for c in &mut isl.core_viz {
                c.history.clear();
            }
            let disps = Self::branch_disps_for(isl);
            let mut flux_amps: Vec<Vec<f64>> = vec![Vec::with_capacity(freqs.len()); isl.mmfs.len()];
            let mut z_mags: Vec<Vec<f64>> = vec![Vec::with_capacity(freqs.len()); isl.mmfs.len()];
            let mut closs: Vec<f64> = Vec::with_capacity(freqs.len());

            for &f in freqs {
                let omega = 2.0 * PI * f;
                let mut ac_exc = Vec::with_capacity(isl.mmfs.len());
                for m in &isl.mmfs {
                    let ph = C64::from_polar(m.ac_mag, m.ac_phase_deg.to_radians());
                    if m.imposed {
                        ac_exc.push(AcMmfExcitation::ImposedMmf(ph));
                    } else {
                        ac_exc.push(AcMmfExcitation::Current(ph));
                    }
                }
                let ac = isl.net.solve_ac(omega, &isl.last_sol, &disps, &ac_exc)?;
                closs.push(ac.total_core_loss);
                for (wi, m) in isl.mmfs.iter().enumerate() {
                    flux_amps[wi].push(ac.branch_flux[m.branch_idx].norm());
                    let i_c = ac.winding_currents[wi];
                    let v_c = ac.winding_voltages[wi];
                    z_mags[wi].push(if i_c.norm() > 1e-18 { (v_c / i_c).norm() } else { 0.0 });
                }
                for cb in &isl.cores {
                    if let Some(dc) = isl.last_sol.branches.get(cb.branch_idx)
                        && let Some(cv) = isl.core_viz.get_mut(cb.viz_idx)
                    {
                        cv.push_sample(0.0, dc.h, dc.b);
                    }
                }
                isl.viz_frames.push(Self::build_island_frame(isl, 0.0, Some(f), Some(&ac)));
            }
            for (wi, m) in isl.mmfs.iter().enumerate() {
                spectra.push(Spectrum {
                    comp: m.comp_name.clone(),
                    name: "flux amplitude".into(),
                    unit: "Wb".into(),
                    freq: freqs.to_vec(),
                    data: flux_amps[wi].clone(),
                });
                if !m.imposed {
                    spectra.push(Spectrum {
                        comp: m.comp_name.clone(),
                        name: "|Z|".into(),
                        unit: "Ω".into(),
                        freq: freqs.to_vec(),
                        data: z_mags[wi].clone(),
                    });
                }
            }
            for c in &isl.cores {
                spectra.push(Spectrum {
                    comp: c.comp_name.clone(),
                    name: "core loss".into(),
                    unit: "W".into(),
                    freq: freqs.to_vec(),
                    data: closs.clone(),
                });
            }
        }

        for dom in &mut self.domains {
            let probes_2d: Vec<[f64; 2]> = dom.probes.iter().map(|p| [p.pos[0], p.pos[1]]).collect();
            let exc: Vec<HarmonicExcitation> = dom
                .windings
                .iter()
                .map(|w| HarmonicExcitation::Current(C64::from_polar(w.ac_mag, w.ac_phase_deg.to_radians())))
                .collect();

            match &mut dom.solver {
                DomainSolver::Planar { model, frames, .. } => {
                    let mut sols = Vec::with_capacity(freqs.len());
                    let mut eddy_loss = Vec::with_capacity(freqs.len());
                    let mut max_b = Vec::with_capacity(freqs.len());
                    for &f in freqs {
                        let mut m_exc = vec![HarmonicExcitation::Current(C64::new(0.0, 0.0)); model.windings.len()];
                        for (wi, w) in dom.windings.iter().enumerate() {
                            m_exc[w.winding_idx] = exc[wi];
                        }
                        let s = model.solve_harmonic(2.0 * PI * f, &m_exc, 6)?;
                        eddy_loss.push(s.total_eddy_loss);
                        max_b.push(s.max_b);
                        frames.push(MagFrame::from_fem2d_harmonic(f, &s));
                        sols.push(s);
                    }
                    fields.push(build_harmonic_field_result_2d(
                        &dom.comp_name,
                        model,
                        freqs,
                        &sols,
                        &probes_2d,
                    ));
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "eddy loss".into(),
                        unit: "W".into(),
                        freq: freqs.to_vec(),
                        data: eddy_loss,
                    });
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "max |B|".into(),
                        unit: "T".into(),
                        freq: freqs.to_vec(),
                        data: max_b,
                    });
                }
                DomainSolver::PlanarSliding { model, stator_frames, rotor_frames, shift, .. } => {
                    let mut eddy_loss = Vec::with_capacity(freqs.len());
                    let mut max_b = Vec::with_capacity(freqs.len());
                    for &f in freqs {
                        let mut s_exc = vec![HarmonicExcitation::Current(C64::new(0.0, 0.0)); model.stator.windings.len()];
                        let mut r_exc = vec![HarmonicExcitation::Current(C64::new(0.0, 0.0)); model.rotor.windings.len()];
                        for (wi, w) in dom.windings.iter().enumerate() {
                            if w.on_rotor {
                                r_exc[w.winding_idx] = exc[wi];
                            } else {
                                s_exc[w.winding_idx] = exc[wi];
                            }
                        }
                        let s = model.solve_harmonic(2.0 * PI * f, *shift, &s_exc, &r_exc)?;
                        eddy_loss.push(s.stator.total_eddy_loss + s.rotor.total_eddy_loss);
                        max_b.push(s.stator.max_b.max(s.rotor.max_b));
                        stator_frames.push(MagFrame::from_fem2d_harmonic(f, &s.stator));
                        rotor_frames.push(MagFrame::from_fem2d_harmonic(f, &s.rotor));
                    }
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "eddy loss".into(),
                        unit: "W".into(),
                        freq: freqs.to_vec(),
                        data: eddy_loss,
                    });
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "max |B|".into(),
                        unit: "T".into(),
                        freq: freqs.to_vec(),
                        data: max_b,
                    });
                }
                DomainSolver::Axi { model, frames, .. } => {
                    let mut eddy_loss = Vec::with_capacity(freqs.len());
                    let mut max_b = Vec::with_capacity(freqs.len());
                    let mut values = Vec::with_capacity(freqs.len());
                    for &f in freqs {
                        let mut m_exc = vec![HarmonicExcitation::Current(C64::new(0.0, 0.0)); model.windings.len()];
                        for (wi, w) in dom.windings.iter().enumerate() {
                            m_exc[w.winding_idx] = exc[wi];
                        }
                        let s = model.solve_harmonic(2.0 * PI * f, &m_exc, 6)?;
                        eddy_loss.push(s.total_eddy_loss);
                        max_b.push(s.max_b);
                        values.push(s.u.iter().map(|v| [v.re as f32, v.im as f32]).collect());
                        frames.push(MagFrame::from_axi_harmonic(f, &s));
                    }
                    let verts: Vec<[f32; 3]> = model.nodes.iter().map(|p| [p[0] as f32, p[1] as f32, 0.0]).collect();
                    let tris: Vec<[u32; 3]> = model.elems.iter().map(|e| [e[0] as u32, e[1] as u32, e[2] as u32]).collect();
                    let kinds = vec![0u8; tris.len()];
                    fields.push(build_harmonic_field_result(
                        &dom.comp_name,
                        "Modified flux r*A_phi",
                        "Wb",
                        freqs.to_vec(),
                        verts,
                        tris,
                        kinds,
                        vec![],
                        probes_2d.iter().map(|p| [p[0] as f32, p[1] as f32, 0.0]).collect(),
                        values,
                    ));
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "eddy loss".into(),
                        unit: "W".into(),
                        freq: freqs.to_vec(),
                        data: eddy_loss,
                    });
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "max |B|".into(),
                        unit: "T".into(),
                        freq: freqs.to_vec(),
                        data: max_b,
                    });
                }
                DomainSolver::Edge3D {
                    mesh,
                    edge_mesh,
                    materials,
                    region_specs,
                    gauge,
                    frames,
                    ..
                } => {
                    let mut eddy_loss = Vec::with_capacity(freqs.len());
                    let mut max_b = Vec::with_capacity(freqs.len());
                    let mut values = Vec::with_capacity(freqs.len());
                    let dirichlet_a: Vec<EdgeDirichletComplexBc> = if true {
                        edge_mesh
                            .boundary_edges
                            .iter()
                            .enumerate()
                            .filter_map(|(ei, &b)| b.then_some(EdgeDirichletComplexBc { edge: ei, value: C64::new(0.0, 0.0) }))
                            .collect()
                    } else {
                        vec![]
                    };
                    for &f in freqs {
                        let mut elem_js = vec![[C64::new(0.0, 0.0); 3]; mesh.elems.len()];
                        for w in &dom.windings {
                            let i_ac = C64::from_polar(w.ac_mag, w.ac_phase_deg.to_radians());
                            if let Some(unit_js) = &w.edge_js_unit {
                                for (ei, j) in unit_js.iter().enumerate() {
                                    elem_js[ei][0] += i_ac * j[0];
                                    elem_js[ei][1] += i_ac * j[1];
                                    elem_js[ei][2] += i_ac * j[2];
                                }
                            }
                        }
                        let mut cfg = EdgeHarmonicConfig::new(f, region_specs);
                        cfg.gauge = *gauge;
                        cfg.dirichlet_a = &dirichlet_a;
                        cfg.elem_js = Some(&elem_js);
                        let res = solve_edge_harmonic(mesh, edge_mesh, materials, &cfg)?;
                        eddy_loss.push(res.total_eddy_loss);
                        max_b.push(res.max_b);
                        let b_re: Vec<[f64; 3]> = res.elem_b.iter().map(|b| [b[0].re, b[1].re, b[2].re]).collect();
                        let b_im: Vec<[f64; 3]> = res.elem_b.iter().map(|b| [b[0].im, b[1].im, b[2].im]).collect();
                        let nb_re = recover_node_b_tet4(mesh, &b_re);
                        let nb_im = recover_node_b_tet4(mesh, &b_im);
                        values.push(
                            nb_re
                                .iter()
                                .zip(&nb_im)
                                .map(|(r, i)| [(norm3(*r)) as f32, (norm3(*i)) as f32])
                                .collect(),
                        );
                        let bx_re: Vec<f32> = res.elem_b.iter().map(|b| b[0].re as f32).collect();
                        let by_re: Vec<f32> = res.elem_b.iter().map(|b| b[1].re as f32).collect();
                        let bz_re: Vec<f32> = res.elem_b.iter().map(|b| b[2].re as f32).collect();
                        let bx_im: Vec<f32> = res.elem_b.iter().map(|b| b[0].im as f32).collect();
                        let by_im: Vec<f32> = res.elem_b.iter().map(|b| b[1].im as f32).collect();
                        let bz_im: Vec<f32> = res.elem_b.iter().map(|b| b[2].im as f32).collect();
                        let hx_re: Vec<f32> = res.elem_h.iter().map(|h| h[0].re as f32).collect();
                        let hy_re: Vec<f32> = res.elem_h.iter().map(|h| h[1].re as f32).collect();
                        let hz_re: Vec<f32> = res.elem_h.iter().map(|h| h[2].re as f32).collect();
                        let h_mag: Vec<f32> = res
                            .elem_h
                            .iter()
                            .map(|h| (h[0].norm_sqr() + h[1].norm_sqr() + h[2].norm_sqr()).sqrt() as f32)
                            .collect();
                        // Time-averaged magnetic energy density for peak phasors: w_m = 0.25 * Re(B · H*) [J/m³].
                        let wm: Vec<f32> = res
                            .elem_b
                            .iter()
                            .zip(&res.elem_h)
                            .map(|(b, h)| {
                                let bh = (b[0] * h[0].conj() + b[1] * h[1].conj() + b[2] * h[2].conj()).re;
                                (0.25 * bh).max(0.0) as f32
                            })
                            .collect();
                        let jm: Vec<f32> = res.elem_je.iter().map(|j| (j[0].norm_sqr() + j[1].norm_sqr() + j[2].norm_sqr()).sqrt() as f32).collect();
                        let ld: Vec<f32> = res.elem_loss_density.iter().map(|&p| p as f32).collect();
                        let mut frame = Mag3dFrame::from_harmonic_slices(
                            0.0,
                            Some(f),
                            &[],
                            &bx_re,
                            &by_re,
                            &bz_re,
                            &bx_im,
                            &by_im,
                            &bz_im,
                            &jm,
                            &ld,
                        )
                        .with_h_and_energy(&hx_re, &hy_re, &hz_re, &wm);
                        if !h_mag.is_empty() {
                            frame.h_mag = crate::cfd::viz::QField::new(&h_mag);
                        }
                        frames.push(frame);
                    }
                    let verts: Vec<[f32; 3]> = mesh.nodes.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect();
                    let tris = mesh.tris.clone();
                    let kinds = vec![0u8; tris.len()];
                    fields.push(build_harmonic_field_result(
                        &dom.comp_name,
                        "|B| (3D MQS)",
                        "T",
                        freqs.to_vec(),
                        verts,
                        tris,
                        kinds,
                        vec![],
                        dom.probes.iter().map(|p| [p.pos[0] as f32, p.pos[1] as f32, p.pos[2] as f32]).collect(),
                        values,
                    ));
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "eddy loss".into(),
                        unit: "W".into(),
                        freq: freqs.to_vec(),
                        data: eddy_loss,
                    });
                    spectra.push(Spectrum {
                        comp: dom.comp_name.clone(),
                        name: "max |B|".into(),
                        unit: "T".into(),
                        freq: freqs.to_vec(),
                        data: max_b,
                    });
                }
                DomainSolver::Scalar3D { .. } | DomainSolver::PlanarMultiSliding { .. } => {}
            }
        }
        Ok((fields, spectra))
    }

    /// Exports flux-linkage $\Psi_d(i_d, i_q, \theta), \Psi_q(i_d, i_q, \theta)$ and torque $T(i_d, i_q, \theta)$
    /// lookup tables from a 2D planar or sliding-band machine domain (`mag_domain_2d`).
    pub fn extract_machine_lut(
        &mut self,
        domain_name: Option<&str>,
        pole_pairs: i32,
        angles_rad: &[f64],
        id_grid: &[f64],
        iq_grid: &[f64],
    ) -> Result<MachineLut, String> {
        let dom = match domain_name {
            Some(nm) => self.domains.iter_mut().find(|d| d.comp_name == nm),
            None => self.domains.first_mut(),
        }
        .ok_or_else(|| "no matching 2D magnetic domain found for LUT extraction".to_string())?;

        let pp = pole_pairs.max(1) as f64;
        let n_w = dom.windings.len();
        if n_w == 0 {
            return Err(format!("{}: domain has no mag_winding children for LUT extraction", dom.comp_name));
        }

        let mut psi_d = vec![vec![vec![0.0; angles_rad.len()]; iq_grid.len()]; id_grid.len()];
        let mut psi_q = vec![vec![vec![0.0; angles_rad.len()]; iq_grid.len()]; id_grid.len()];
        let mut torque = vec![vec![vec![0.0; angles_rad.len()]; iq_grid.len()]; id_grid.len()];
        let mut stator_core_loss_w = vec![vec![0.0; iq_grid.len()]; id_grid.len()];
        let mut rotor_loss_w = vec![vec![0.0; iq_grid.len()]; id_grid.len()];
        let mut winding_ac_loss_w = vec![vec![0.0; iq_grid.len()]; id_grid.len()];
        let inv_nt = 1.0 / (angles_rad.len().max(1) as f64);

        for (ii, &id) in id_grid.iter().enumerate() {
            for (jj, &iq) in iq_grid.iter().enumerate() {
                let mut core_acc = 0.0;
                let mut rotor_acc = 0.0;
                let mut w_ac_acc = 0.0;
                for (kk, &th_mech) in angles_rad.iter().enumerate() {
                    let th_e = pp * th_mech;
                    let (s, c) = th_e.sin_cos();
                    // Amplitude-invariant Park -> phase currents (1, 2, or 3+ phases)
                    let mut w_cur = vec![0.0; n_w];
                    if n_w == 1 {
                        w_cur[0] = id * c - iq * s;
                    } else if n_w == 2 {
                        w_cur[0] = id * c - iq * s;
                        w_cur[1] = id * s + iq * c;
                    } else {
                        for m in 0..3 {
                            let ang = th_e - (m as f64) * (2.0 * PI / 3.0);
                            w_cur[m] = id * ang.cos() - iq * ang.sin();
                        }
                    }
                    if let DomainSolver::PlanarSliding { shift, .. } = &mut dom.solver {
                        *shift = th_mech;
                    } else if let DomainSolver::PlanarMultiSliding { shifts, .. } = &mut dom.solver
                        && let Some(first_sh) = shifts.first_mut()
                    {
                        *first_sh = th_mech;
                    }
                    Self::solve_domain_static(dom, &w_cur)?;

                    let psi_vec: Vec<f64> = match &dom.solver {
                        DomainSolver::Planar { last_sol, .. } => last_sol.winding_flux_linkage.clone(),
                        DomainSolver::PlanarSliding { last_stator, .. }
                        | DomainSolver::PlanarMultiSliding { last_stator, .. } => {
                            last_stator.winding_flux_linkage.clone()
                        }
                        _ => vec![0.0; n_w],
                    };
                    let (pd, pq) = if n_w >= 3 {
                        let pa = psi_vec.first().copied().unwrap_or(0.0);
                        let pb = psi_vec.get(1).copied().unwrap_or(0.0);
                        let pc = psi_vec.get(2).copied().unwrap_or(0.0);
                        let alpha = (2.0 / 3.0) * (pa - 0.5 * pb - 0.5 * pc);
                        let beta = (2.0 / 3.0) * (0.5 * 3.0f64.sqrt() * (pb - pc));
                        (alpha * c + beta * s, -alpha * s + beta * c)
                    } else if n_w == 2 {
                        let pa = psi_vec[0];
                        let pb = psi_vec[1];
                        (pa * c + pb * s, -pa * s + pb * c)
                    } else {
                        (psi_vec.first().copied().unwrap_or(0.0), 0.0)
                    };
                    psi_d[ii][jj][kk] = pd;
                    psi_q[ii][jj][kk] = pq;
                    torque[ii][jj][kk] = dom.motions.first().map(|m| m.last_load.torque[2]).unwrap_or(0.0);
                    core_acc += dom.last_core_loss_w;
                    match &dom.solver {
                        DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => {
                            rotor_acc += last_rotor.total_eddy_loss;
                            w_ac_acc += last_stator.total_eddy_loss;
                        }
                        DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => {
                            rotor_acc += last_movers.iter().map(|m| m.total_eddy_loss).sum::<f64>();
                            w_ac_acc += last_stator.total_eddy_loss;
                        }
                        DomainSolver::Planar { last_sol, .. } => {
                            w_ac_acc += last_sol.total_eddy_loss;
                        }
                        _ => {}
                    }
                }
                stator_core_loss_w[ii][jj] = core_acc * inv_nt;
                rotor_loss_w[ii][jj] = rotor_acc * inv_nt;
                winding_ac_loss_w[ii][jj] = w_ac_acc * inv_nt;
            }
        }

        let has_core = stator_core_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));
        let has_rotor = rotor_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));
        let has_ac = winding_ac_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));

        Ok(MachineLut {
            domain: dom.comp_name.clone(),
            pole_pairs,
            angles_rad: angles_rad.to_vec(),
            id_grid: id_grid.to_vec(),
            iq_grid: iq_grid.to_vec(),
            psi_d,
            psi_q,
            torque,
            stator_core_loss_w: if has_core { stator_core_loss_w } else { Vec::new() },
            rotor_loss_w: if has_rotor { rotor_loss_w } else { Vec::new() },
            winding_ac_loss_w: if has_ac { winding_ac_loss_w } else { Vec::new() },
            loss_ref_speed_rad_s: 0.0,
            core_loss_speed_exp: default_core_loss_speed_exp(),
        })
    }

    /// Structured summary for MCP `get_mag_field_summary`.
    pub fn summary(&self) -> MagFieldSummary {
        let mut out = MagFieldSummary {
            min_demag_margin_pct: 100.0,
            ..Default::default()
        };
        for isl in &self.islands {
            let sol = &isl.last_sol;
            let mut max_b = 0.0f64;
            let mut min_margin = 100.0f64;
            let mut demag = false;
            for r in &sol.branches {
                max_b = max_b.max(r.b.abs());
                if r.demagnetized {
                    demag = true;
                }
                if r.demag_margin_pct != 0.0 {
                    min_margin = min_margin.min(r.demag_margin_pct);
                }
            }
            out.total_stored_energy_j += sol.total_energy;
            out.peak_b_t = out.peak_b_t.max(max_b);
            out.total_core_loss_w += sol.total_core_loss;
            out.total_copper_loss_w += sol.total_copper_loss;
            out.min_demag_margin_pct = out.min_demag_margin_pct.min(min_margin);
            out.demagnetized |= demag;
            out.domains.push(MagDomainSummary {
                comp: isl.name.clone(),
                kind: "0D reluctance network".into(),
                stored_energy_j: sol.total_energy,
                coenergy_j: sol.total_energy,
                peak_b_t: max_b,
                core_loss_w: sol.total_core_loss,
                eddy_loss_w: 0.0,
                copper_loss_w: sol.total_copper_loss,
                forces_n: isl.gaps.iter().map(|g| (g.comp_name.clone(), [g.last_force, 0.0, 0.0])).collect(),
                torques_nm: vec![],
                inductance_h: vec![],
                min_demag_margin_pct: min_margin,
                demagnetized: demag,
            });
        }
        for dom in &self.domains {
            let (w, wp, max_b, eddy, cu, min_m, demag) = match &dom.solver {
                DomainSolver::Planar { last_sol, .. } => (
                    last_sol.total_energy,
                    last_sol.total_coenergy,
                    last_sol.max_b,
                    last_sol.total_eddy_loss,
                    last_sol.winding_copper_loss.iter().sum(),
                    last_sol.pm_min_demag_margin_pct,
                    last_sol.pm_demagnetized,
                ),
                DomainSolver::PlanarSliding { last_stator, last_rotor, .. } => (
                    last_stator.total_energy + last_rotor.total_energy,
                    last_stator.total_coenergy + last_rotor.total_coenergy,
                    last_stator.max_b.max(last_rotor.max_b),
                    last_stator.total_eddy_loss + last_rotor.total_eddy_loss,
                    last_stator.winding_copper_loss.iter().sum::<f64>()
                        + last_rotor.winding_copper_loss.iter().sum::<f64>(),
                    last_stator.pm_min_demag_margin_pct.min(last_rotor.pm_min_demag_margin_pct),
                    last_stator.pm_demagnetized || last_rotor.pm_demagnetized,
                ),
                DomainSolver::PlanarMultiSliding { last_stator, last_movers, .. } => (
                    last_stator.total_energy + last_movers.iter().map(|m| m.total_energy).sum::<f64>(),
                    last_stator.total_coenergy + last_movers.iter().map(|m| m.total_coenergy).sum::<f64>(),
                    last_movers.iter().fold(last_stator.max_b, |a, m| a.max(m.max_b)),
                    last_stator.total_eddy_loss + last_movers.iter().map(|m| m.total_eddy_loss).sum::<f64>(),
                    last_stator.winding_copper_loss.iter().sum::<f64>()
                        + last_movers.iter().flat_map(|m| m.winding_copper_loss.iter()).sum::<f64>(),
                    last_movers
                        .iter()
                        .fold(last_stator.pm_min_demag_margin_pct, |a, m| a.min(m.pm_min_demag_margin_pct)),
                    last_stator.pm_demagnetized || last_movers.iter().any(|m| m.pm_demagnetized),
                ),
                DomainSolver::Axi { last_sol, .. } => (
                    last_sol.total_energy,
                    last_sol.total_coenergy,
                    last_sol.max_b,
                    last_sol.total_eddy_loss,
                    last_sol.winding_copper_loss.iter().sum(),
                    last_sol.pm_min_demag_margin_pct,
                    last_sol.pm_demagnetized,
                ),
                DomainSolver::Scalar3D { last_sol, .. } => (
                    last_sol.energy,
                    last_sol.coenergy,
                    last_sol.max_b,
                    0.0,
                    0.0,
                    100.0,
                    false,
                ),
                DomainSolver::Edge3D { last_energy, last_coenergy, last_max_b, last_eddy_loss, .. } => (
                    *last_energy,
                    *last_coenergy,
                    *last_max_b,
                    *last_eddy_loss,
                    0.0,
                    100.0,
                    false,
                ),
            };
            out.total_stored_energy_j += w;
            out.total_coenergy_j += wp;
            out.peak_b_t = out.peak_b_t.max(max_b);
            out.total_core_loss_w += dom.last_core_loss_w;
            out.total_eddy_loss_w += eddy;
            out.total_copper_loss_w += cu;
            out.min_demag_margin_pct = out.min_demag_margin_pct.min(min_m);
            out.demagnetized |= demag;
            out.domains.push(MagDomainSummary {
                comp: dom.comp_name.clone(),
                kind: dom.kind.clone(),
                stored_energy_j: w,
                coenergy_j: wp,
                peak_b_t: max_b,
                core_loss_w: dom.last_core_loss_w,
                eddy_loss_w: eddy,
                copper_loss_w: cu,
                forces_n: dom.motions.iter().map(|m| (m.comp_name.clone(), m.last_load.force)).collect(),
                torques_nm: dom.motions.iter().map(|m| (m.comp_name.clone(), m.last_load.torque)).collect(),
                inductance_h: dom.last_inductance.clone(),
                min_demag_margin_pct: min_m,
                demagnetized: demag,
            });
        }
        out
    }

    pub fn summary_text(&self) -> String {
        let s = self.summary();
        format!(
            "magnetics: {} island(s), {} FE domain(s), peak |B| {:.3} T, stored energy {:.4e} J, core/eddy/copper loss {:.3}/{:.3}/{:.3} W{}",
            self.islands.len(),
            self.domains.len(),
            s.peak_b_t,
            s.total_stored_energy_j,
            s.total_core_loss_w,
            s.total_eddy_loss_w,
            s.total_copper_loss_w,
            if s.demagnetized { " [DEMAGNETIZED]" } else { "" }
        )
    }

    /// Emits scalar metrics into `CaseResult::metrics`.
    pub fn metrics(&self, out: &mut Vec<(String, String, f64, String)>) {
        let s = self.summary();
        let mut has_pm: Vec<bool> = self.islands.iter().map(|isl| !isl.pms.is_empty()).collect();
        has_pm.extend(self.domains.iter().map(|dom| !dom.magnets.is_empty()));
        for (di, d) in s.domains.iter().enumerate() {
            out.push((d.comp.clone(), "peak |B|".into(), d.peak_b_t, "T".into()));
            out.push((d.comp.clone(), "stored energy".into(), d.stored_energy_j, "J".into()));
            if d.eddy_loss_w > 0.0 {
                out.push((d.comp.clone(), "eddy loss".into(), d.eddy_loss_w, "W".into()));
            }
            if d.core_loss_w > 0.0 {
                out.push((d.comp.clone(), "core loss".into(), d.core_loss_w, "W".into()));
            }
            if d.copper_loss_w > 0.0 {
                out.push((d.comp.clone(), "copper loss".into(), d.copper_loss_w, "W".into()));
            }
            for (i, row) in d.inductance_h.iter().enumerate() {
                for (j, &val) in row.iter().enumerate().skip(i) {
                    if !val.is_finite() {
                        continue;
                    }
                    let lbl = if i == j {
                        if i < 9 {
                            format!("inductance L_{}{}", i + 1, i + 1)
                        } else {
                            format!("inductance L_{}_{}", i + 1, i + 1)
                        }
                    } else if i < 9 && j < 9 {
                        format!("mutual inductance M_{}{}", i + 1, j + 1)
                    } else {
                        format!("mutual inductance M_{}_{}", i + 1, j + 1)
                    };
                    out.push((d.comp.clone(), lbl, val, "H".into()));
                }
            }
            if (has_pm.get(di).copied().unwrap_or(false) || d.demagnetized || d.min_demag_margin_pct < 100.0)
                && d.min_demag_margin_pct.is_finite()
            {
                out.push((d.comp.clone(), "min demag margin".into(), d.min_demag_margin_pct, "%".into()));
            }
            for (mn, f) in &d.forces_n {
                let fm = norm3(*f);
                if fm > 0.0 {
                    out.push((mn.clone(), "electromagnetic force |F|".into(), fm, "N".into()));
                }
            }
            for (mn, tr) in &d.torques_nm {
                let tm = norm3(*tr);
                if tm > 0.0 {
                    out.push((mn.clone(), "electromagnetic torque |T|".into(), tm, "N·m".into()));
                }
            }
        }
    }

    /// Drives an external input (`i_src` or `mmf`) from a `ctl_pid` controller.
    pub fn set_input(&mut self, comp: &str, key: &str, val: f64) -> bool {
        if !matches!(key, "i_src" | "mmf") {
            return false;
        }
        let mut hit = false;
        for isl in &mut self.islands {
            for m in &mut isl.mmfs {
                if m.comp_name == comp && !m.elec_wired {
                    if (m.imposed && key == "mmf") || (!m.imposed && key == "i_src") {
                        m.i_src = FnSpec::Const { v: val };
                        hit = true;
                    }
                }
            }
        }
        for dom in &mut self.domains {
            for w in &mut dom.windings {
                if w.comp_name == comp && !w.elec_wired && key == "i_src" {
                    w.i_src = FnSpec::Const { v: val };
                    hit = true;
                }
            }
        }
        hit
    }
}

/// Per-region spatial field statistics computed from a 2D/axisymmetric or 3D magnetic frame.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagRegionFieldStats {
    pub region: String,
    pub elem_count: usize,
    /// Cross-sectional area [m²] (2D planar/meridional) or volume [m³] (3D / axisymmetric).
    pub volume_m3: f64,
    pub peak_b_t: f64,
    pub mean_b_t: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_h_am: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_j_am2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loss_w: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stored_energy_j: Option<f64>,
}

/// Summary of one 0D reluctance island, 2D/axisymmetric FE domain, or 3D FE domain at one frame.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagDomainFieldSummary {
    pub comp: String,
    pub kind: String,
    pub frame_index: usize,
    pub n_frames: usize,
    pub t_s: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub freq_hz: Option<f64>,
    pub peak_b_t: f64,
    pub stored_energy_j: f64,
    pub coenergy_j: f64,
    pub core_loss_w: f64,
    pub eddy_loss_w: f64,
    pub copper_loss_w: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_demag_margin_pct: Option<f64>,
    pub demagnetized: bool,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub inductances_h: std::collections::BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<MagRegionFieldStats>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branches: Vec<ReluctanceBranchViz>,
}

/// Summary of one magnetic winding (`mag_winding` or `mag_mmf`) from result channels.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagWindingSummary {
    pub comp: String,
    pub current_a: f64,
    pub peak_current_a: f64,
    pub voltage_v: f64,
    pub flux_linkage_wb: f64,
    pub peak_flux_linkage_wb: f64,
    pub inductance_h: f64,
    pub back_emf_v: f64,
    pub copper_loss_w: f64,
    pub eddy_loss_w: f64,
}

/// Summary of electromagnetic force and torque on a `mag_motion_link` or `mag_reluctance` gap.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagMotionSummary {
    pub comp: String,
    pub force_n: [f64; 3],
    pub force_mag_n: f64,
    pub peak_force_mag_n: f64,
    pub torque_nm: [f64; 3],
    pub torque_mag_nm: f64,
    pub peak_torque_mag_nm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub displacement: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub velocity: Option<f64>,
}

/// Summary of a spatial `mag_field_probe`.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagProbeSummary {
    pub comp: String,
    pub b_t: [f64; 3],
    pub b_mag_t: f64,
    pub peak_b_mag_t: f64,
    pub h_mag_am: f64,
    pub jz_am2: f64,
    /// Potential channel 'Az': A_z [Wb/m] in a planar domain, r·A_phi [Wb] in an axisymmetric one (0 in 3D domains).
    #[serde(default)]
    pub az: f64,
}

/// Summary of a permanent-magnet region (`mag_magnet` or 0D `mag_pm`).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagMagnetSummary {
    pub comp: String,
    pub mean_b_t: f64,
    pub min_h_parallel_am: f64,
    pub eddy_loss_w: f64,
    pub demag_margin_pct: f64,
    pub demagnetized: bool,
}

/// Peak frequency response of a harmonic MQS spectrum.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagSpectrumPeak {
    pub comp: String,
    pub name: String,
    pub unit: String,
    pub peak_value: f64,
    pub peak_freq_hz: f64,
}

/// Complete structured magnetics summary of one [`crate::run::CaseResult`], used by MCP `get_mag_field_summary`.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct MagCaseFieldSummary {
    pub case: usize,
    pub case_name: String,
    pub t_end_s: f64,
    pub peak_b_t: f64,
    pub total_stored_energy_j: f64,
    pub total_coenergy_j: f64,
    pub total_core_loss_w: f64,
    pub total_eddy_loss_w: f64,
    pub total_copper_loss_w: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_demag_margin_pct: Option<f64>,
    pub demagnetized: bool,
    pub domains: Vec<MagDomainFieldSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub windings: Vec<MagWindingSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub motions: Vec<MagMotionSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub probes: Vec<MagProbeSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub magnets: Vec<MagMagnetSummary>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spectra_peaks: Vec<MagSpectrumPeak>,
}

/// Builds a structured [`MagCaseFieldSummary`] from a completed [`crate::run::CaseResult`]
/// (covering 0D reluctance islands, 2D/axisymmetric FEA, 3D FEA, windings, forces/torques,
/// inductances, losses, probes, magnets, and harmonic MQS spectra).
///
/// Returns `None` if the case contains no magnetics data.
pub fn summarize_case_result(
    res: &crate::run::CaseResult,
    domain_filter: Option<&str>,
    frame: Option<usize>,
) -> Option<MagCaseFieldSummary> {
    use std::collections::BTreeMap;

    let flt = domain_filter.map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty());
    let matches_flt = |name: &str| -> bool {
        match &flt {
            Some(f) => name.to_ascii_lowercase().contains(f),
            None => true,
        }
    };

    // Index channels by component name -> channel name -> (last, max_abs)
    let mut ch_map: BTreeMap<String, BTreeMap<String, (f64, f64, String)>> = BTreeMap::new();
    for (ci, ch) in res.channels.iter().enumerate() {
        let Some(series) = res.data.get(ci) else { continue };
        if series.is_empty() {
            continue;
        }
        let last = series.last().copied().unwrap_or(0.0);
        let max_abs = series.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        ch_map
            .entry(ch.comp.clone())
            .or_default()
            .insert(ch.name.clone(), (last, max_abs, ch.unit.clone()));
    }

    // Index metrics by component name -> metric name -> value
    let mut met_map: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();
    for (comp, name, val, _) in &res.metrics {
        met_map
            .entry(comp.clone())
            .or_default()
            .insert(name.clone(), *val);
    }

    let mut out = MagCaseFieldSummary {
        case: res.case,
        case_name: res.case_name.clone(),
        t_end_s: res.time.last().copied().unwrap_or(0.0),
        ..Default::default()
    };
    let mut any_mag = false;
    let mut min_margin_opt: Option<f64> = None;

    // 1. 0D reluctance islands
    if let Some(mv) = &res.mag {
        for isl in &mv.islands {
            if isl.frames.is_empty() {
                continue;
            }
            any_mag = true;
            if !matches_flt(&isl.name) {
                continue;
            }
            let fi = frame.map(|k| k.min(isl.frames.len() - 1)).unwrap_or(isl.frames.len() - 1);
            let fr = &isl.frames[fi];
            let has_pm = fr.branches.iter().any(|b| b.kind == "mag_pm");
            let margin = if has_pm || fr.demagnetized || fr.min_demag_margin_pct < 100.0 {
                min_margin_opt = Some(min_margin_opt.map_or(fr.min_demag_margin_pct, |m| m.min(fr.min_demag_margin_pct)));
                Some(fr.min_demag_margin_pct)
            } else {
                None
            };
            out.peak_b_t = out.peak_b_t.max(fr.peak_b_t);
            out.total_stored_energy_j += fr.stored_energy_j;
            out.total_coenergy_j += fr.stored_energy_j;
            out.total_core_loss_w += fr.core_loss_w;
            out.total_copper_loss_w += fr.copper_loss_w;
            out.demagnetized |= fr.demagnetized;
            out.domains.push(MagDomainFieldSummary {
                comp: isl.name.clone(),
                kind: "0D reluctance network".into(),
                frame_index: fi,
                n_frames: isl.frames.len(),
                t_s: fr.t,
                freq_hz: fr.freq,
                peak_b_t: fr.peak_b_t,
                stored_energy_j: fr.stored_energy_j,
                coenergy_j: fr.stored_energy_j,
                core_loss_w: fr.core_loss_w,
                eddy_loss_w: 0.0,
                copper_loss_w: fr.copper_loss_w,
                min_demag_margin_pct: margin,
                demagnetized: fr.demagnetized,
                inductances_h: BTreeMap::new(),
                regions: Vec::new(),
                branches: fr.branches.clone(),
            });
        }

        // 2. 2D planar & axisymmetric FE domains
        for dom in &mv.domains {
            if dom.frames.is_empty() {
                continue;
            }
            any_mag = true;
            if !matches_flt(&dom.comp) {
                continue;
            }
            let fi = frame.map(|k| k.min(dom.frames.len() - 1)).unwrap_or(dom.frames.len() - 1);
            let fr = &dom.frames[fi];
            let base_comp = dom
                .comp
                .strip_suffix(" (stator)")
                .or_else(|| dom.comp.strip_suffix(" (rotor)"))
                .unwrap_or(&dom.comp);
            let is_rotor_part = dom.comp.ends_with(" (rotor)");

            let n_reg = dom.region_names.len().max(1);
            let mut reg_stats: Vec<MagRegionFieldStats> = (0..n_reg)
                .map(|r| MagRegionFieldStats {
                    region: dom
                        .region_names
                        .get(r)
                        .cloned()
                        .unwrap_or_else(|| format!("region_{r}")),
                    ..Default::default()
                })
                .collect();
            let mut b_wsum = vec![0.0f64; n_reg];
            let mut h_wsum = vec![0.0f64; n_reg];
            let mut has_h = vec![false; n_reg];
            let mut has_j = vec![false; n_reg];
            let mut peak_j = vec![0.0f64; n_reg];
            let mut loss_acc = vec![0.0f64; n_reg];
            let mut has_loss = vec![false; n_reg];
            let mut en_acc = vec![0.0f64; n_reg];
            let mut has_en = vec![false; n_reg];

            let mut dom_peak_b = 0.0f64;
            let mut dom_en = 0.0f64;
            let mut dom_eddy = 0.0f64;

            for (ei, tri) in dom.tris.iter().enumerate() {
                let p0 = dom.nodes.get(tri[0] as usize).copied().unwrap_or([0.0, 0.0]);
                let p1 = dom.nodes.get(tri[1] as usize).copied().unwrap_or([0.0, 0.0]);
                let p2 = dom.nodes.get(tri[2] as usize).copied().unwrap_or([0.0, 0.0]);
                let area = 0.5
                    * (((p1[0] - p0[0]) as f64) * ((p2[1] - p0[1]) as f64)
                        - ((p2[0] - p0[0]) as f64) * ((p1[1] - p0[1]) as f64))
                        .abs();
                let vol = if dom.axisymmetric {
                    let rc = ((p0[0] + p1[0] + p2[0]) as f64 / 3.0).abs();
                    2.0 * PI * rc * area
                } else {
                    area * dom.depth.max(1e-12)
                };
                let bm = if let Some(&v) = fr.b_mag.get(ei) {
                    v as f64
                } else {
                    let bx = fr.bx.get(ei).copied().unwrap_or(0.0) as f64;
                    let by = fr.by.get(ei).copied().unwrap_or(0.0) as f64;
                    bx.hypot(by)
                };
                dom_peak_b = dom_peak_b.max(bm);

                let rid = (dom.elem_region.get(ei).copied().unwrap_or(0) as usize).min(n_reg - 1);
                let rs = &mut reg_stats[rid];
                rs.elem_count += 1;
                rs.volume_m3 += vol;
                rs.peak_b_t = rs.peak_b_t.max(bm);
                b_wsum[rid] += bm * vol;

                if ei < fr.hx.len() && ei < fr.hy.len() {
                    let hm = (fr.hx[ei] as f64).hypot(fr.hy[ei] as f64);
                    h_wsum[rid] += hm * vol;
                    has_h[rid] = true;
                }
                if let Some(&jm) = fr.j_mag.get(ei) {
                    peak_j[rid] = peak_j[rid].max((jm as f64).abs());
                    has_j[rid] = true;
                }
                if let Some(&ld) = fr.loss_density.get(ei) {
                    let lw = (ld as f64).max(0.0) * vol;
                    loss_acc[rid] += lw;
                    dom_eddy += lw;
                    has_loss[rid] = true;
                }
                if let Some(&ed) = fr.energy_density.get(ei) {
                    let ej = (ed as f64).max(0.0) * vol;
                    en_acc[rid] += ej;
                    dom_en += ej;
                    has_en[rid] = true;
                }
            }
            for r in 0..n_reg {
                let v = reg_stats[r].volume_m3;
                if v > 1e-30 {
                    reg_stats[r].mean_b_t = b_wsum[r] / v;
                    if has_h[r] {
                        reg_stats[r].mean_h_am = Some(h_wsum[r] / v);
                    }
                }
                if has_j[r] && peak_j[r] > 0.0 {
                    reg_stats[r].peak_j_am2 = Some(peak_j[r]);
                }
                if has_loss[r] && loss_acc[r] > 0.0 {
                    reg_stats[r].loss_w = Some(loss_acc[r]);
                }
                if has_en[r] {
                    reg_stats[r].stored_energy_j = Some(en_acc[r]);
                }
            }
            reg_stats.retain(|r| r.elem_count > 0);

            // Overlay authoritative domain metrics/channels when present (avoid double-counting rotor half)
            let mets = if is_rotor_part { None } else { met_map.get(base_comp) };
            let chs = if is_rotor_part { None } else { ch_map.get(base_comp) };
            let stored_e = mets
                .and_then(|m| m.get("stored energy").copied())
                .or_else(|| chs.and_then(|c| c.get("stored energy").map(|x| x.0)))
                .unwrap_or(dom_en);
            let coenergy = chs
                .and_then(|c| c.get("co-energy").map(|x| x.0))
                .unwrap_or(stored_e);
            let core_loss = mets
                .and_then(|m| m.get("core loss").copied())
                .or_else(|| chs.and_then(|c| c.get("total core loss").map(|x| x.0)))
                .unwrap_or(0.0);
            let eddy_loss = mets
                .and_then(|m| m.get("eddy loss").copied())
                .or_else(|| chs.and_then(|c| c.get("total eddy loss").map(|x| x.0)))
                .unwrap_or(dom_eddy);
            let copper_loss = mets
                .and_then(|m| m.get("copper loss").copied())
                .unwrap_or(0.0);
            let min_demag = mets.and_then(|m| m.get("min demag margin").copied());
            let demag = min_demag.is_some_and(|m| m <= 0.0);
            if let Some(m) = min_demag {
                min_margin_opt = Some(min_margin_opt.map_or(m, |cur| cur.min(m)));
            }
            let mut inductances = BTreeMap::new();
            if let Some(m) = mets {
                for (k, &v) in m {
                    if k.starts_with("inductance ") || k.starts_with("mutual inductance ") {
                        inductances.insert(k.clone(), v);
                    }
                }
            }
            out.peak_b_t = out.peak_b_t.max(dom_peak_b);
            if !is_rotor_part {
                out.total_stored_energy_j += stored_e;
                out.total_coenergy_j += coenergy;
                out.total_core_loss_w += core_loss;
                out.total_eddy_loss_w += eddy_loss;
                out.total_copper_loss_w += copper_loss;
                out.demagnetized |= demag;
            }
            out.domains.push(MagDomainFieldSummary {
                comp: dom.comp.clone(),
                kind: if dom.axisymmetric { "2D axisymmetric".into() } else { "2D planar".into() },
                frame_index: fi,
                n_frames: dom.frames.len(),
                t_s: fr.t,
                freq_hz: fr.freq,
                peak_b_t: dom_peak_b,
                stored_energy_j: stored_e,
                coenergy_j: coenergy,
                core_loss_w: core_loss,
                eddy_loss_w: eddy_loss,
                copper_loss_w: copper_loss,
                min_demag_margin_pct: min_demag,
                demagnetized: demag,
                inductances_h: inductances,
                regions: reg_stats,
                branches: Vec::new(),
            });
        }
    }

    // 3. 3D FE domains
    if let Some(m3d) = &res.mag_3d {
        for dom in &m3d.domains {
            if dom.frames.is_empty() {
                continue;
            }
            any_mag = true;
            if !matches_flt(&dom.comp) {
                continue;
            }
            let fi = frame.map(|k| k.min(dom.frames.len() - 1)).unwrap_or(dom.frames.len() - 1);
            let fr = &dom.frames[fi];
            let b_mag = if !fr.b_mag.is_empty() { fr.b_mag.decode() } else { Vec::new() };
            let j_mag = if !fr.j_mag.is_empty() { fr.j_mag.decode() } else { Vec::new() };
            let loss_d = if !fr.loss_density.is_empty() { fr.loss_density.decode() } else { Vec::new() };

            let n_reg = dom.region_names.len().max(1);
            let mut reg_stats: Vec<MagRegionFieldStats> = (0..n_reg)
                .map(|r| MagRegionFieldStats {
                    region: dom
                        .region_names
                        .get(r)
                        .cloned()
                        .unwrap_or_else(|| format!("region_{r}")),
                    ..Default::default()
                })
                .collect();
            let mut b_wsum = vec![0.0f64; n_reg];
            let mut peak_j = vec![0.0f64; n_reg];
            let mut has_j = vec![false; n_reg];
            let mut loss_acc = vec![0.0f64; n_reg];
            let mut has_loss = vec![false; n_reg];
            let mut dom_peak_b = 0.0f64;
            let mut dom_eddy = 0.0f64;

            for (ei, tet) in dom.tets.iter().enumerate() {
                let p0 = dom.verts.get(tet[0] as usize).copied().unwrap_or([0.0; 3]);
                let p1 = dom.verts.get(tet[1] as usize).copied().unwrap_or([0.0; 3]);
                let p2 = dom.verts.get(tet[2] as usize).copied().unwrap_or([0.0; 3]);
                let p3 = dom.verts.get(tet[3] as usize).copied().unwrap_or([0.0; 3]);
                let a = [(p1[0] - p0[0]) as f64, (p1[1] - p0[1]) as f64, (p1[2] - p0[2]) as f64];
                let b = [(p2[0] - p0[0]) as f64, (p2[1] - p0[1]) as f64, (p2[2] - p0[2]) as f64];
                let c = [(p3[0] - p0[0]) as f64, (p3[1] - p0[1]) as f64, (p3[2] - p0[2]) as f64];
                let cx = b[1] * c[2] - b[2] * c[1];
                let cy = b[2] * c[0] - b[0] * c[2];
                let cz = b[0] * c[1] - b[1] * c[0];
                let vol = (a[0] * cx + a[1] * cy + a[2] * cz).abs() / 6.0;

                let bm = b_mag.get(ei).copied().unwrap_or(0.0) as f64;
                dom_peak_b = dom_peak_b.max(bm);
                let rid = (dom.elem_region.get(ei).copied().unwrap_or(0) as usize).min(n_reg - 1);
                let rs = &mut reg_stats[rid];
                rs.elem_count += 1;
                rs.volume_m3 += vol;
                rs.peak_b_t = rs.peak_b_t.max(bm);
                b_wsum[rid] += bm * vol;

                if let Some(&jm) = j_mag.get(ei) {
                    peak_j[rid] = peak_j[rid].max((jm as f64).abs());
                    has_j[rid] = true;
                }
                if let Some(&ld) = loss_d.get(ei) {
                    let lw = (ld as f64).max(0.0) * vol;
                    loss_acc[rid] += lw;
                    dom_eddy += lw;
                    has_loss[rid] = true;
                }
            }
            for r in 0..n_reg {
                let v = reg_stats[r].volume_m3;
                if v > 1e-30 {
                    reg_stats[r].mean_b_t = b_wsum[r] / v;
                }
                if has_j[r] && peak_j[r] > 0.0 {
                    reg_stats[r].peak_j_am2 = Some(peak_j[r]);
                }
                if has_loss[r] && loss_acc[r] > 0.0 {
                    reg_stats[r].loss_w = Some(loss_acc[r]);
                }
            }
            reg_stats.retain(|r| r.elem_count > 0);

            let mets = met_map.get(&dom.comp);
            let chs = ch_map.get(&dom.comp);
            let stored_e = mets
                .and_then(|m| m.get("stored energy").copied())
                .or_else(|| chs.and_then(|c| c.get("stored energy").map(|x| x.0)))
                .unwrap_or(0.0);
            let coenergy = chs
                .and_then(|c| c.get("co-energy").map(|x| x.0))
                .unwrap_or(stored_e);
            let core_loss = mets
                .and_then(|m| m.get("core loss").copied())
                .or_else(|| chs.and_then(|c| c.get("total core loss").map(|x| x.0)))
                .unwrap_or(0.0);
            let eddy_loss = mets
                .and_then(|m| m.get("eddy loss").copied())
                .or_else(|| chs.and_then(|c| c.get("total eddy loss").map(|x| x.0)))
                .unwrap_or(dom_eddy);
            let copper_loss = mets
                .and_then(|m| m.get("copper loss").copied())
                .unwrap_or(0.0);
            let mut inductances = BTreeMap::new();
            if let Some(m) = mets {
                for (k, &v) in m {
                    if k.starts_with("inductance ") || k.starts_with("mutual inductance ") {
                        inductances.insert(k.clone(), v);
                    }
                }
            }
            out.peak_b_t = out.peak_b_t.max(dom_peak_b);
            out.total_stored_energy_j += stored_e;
            out.total_coenergy_j += coenergy;
            out.total_core_loss_w += core_loss;
            out.total_eddy_loss_w += eddy_loss;
            out.total_copper_loss_w += copper_loss;
            out.domains.push(MagDomainFieldSummary {
                comp: dom.comp.clone(),
                kind: "3D".into(),
                frame_index: fi,
                n_frames: dom.frames.len(),
                t_s: fr.t,
                freq_hz: fr.freq,
                peak_b_t: dom_peak_b,
                stored_energy_j: stored_e,
                coenergy_j: coenergy,
                core_loss_w: core_loss,
                eddy_loss_w: eddy_loss,
                copper_loss_w: copper_loss,
                min_demag_margin_pct: None,
                demagnetized: false,
                inductances_h: inductances,
                regions: reg_stats,
                branches: Vec::new(),
            });
        }
    }

    // 4. Component-level magnetics channels (windings, motions, probes, magnets)
    for (comp, chs) in &ch_map {
        let is_winding = chs.contains_key("flux linkage Ψ") || chs.contains_key("inductance L");
        let is_motion = chs.contains_key("force |F|") && chs.contains_key("torque z");
        let is_probe = chs.contains_key("Bx") && chs.contains_key("|B|");
        let is_magnet = chs.contains_key("min H_parallel") && chs.contains_key("demag margin");

        if is_winding {
            any_mag = true;
            if matches_flt(comp) {
                let get = |k: &str| chs.get(k).map(|x| x.0).unwrap_or(0.0);
                let pk = |k: &str| chs.get(k).map(|x| x.1).unwrap_or(0.0);
                out.windings.push(MagWindingSummary {
                    comp: comp.clone(),
                    current_a: get("current"),
                    peak_current_a: pk("current"),
                    voltage_v: get("voltage"),
                    flux_linkage_wb: get("flux linkage Ψ"),
                    peak_flux_linkage_wb: pk("flux linkage Ψ"),
                    inductance_h: get("inductance L"),
                    back_emf_v: get("back-EMF"),
                    copper_loss_w: get("copper loss"),
                    eddy_loss_w: get("eddy loss"),
                });
            }
        }
        if is_motion {
            any_mag = true;
            if matches_flt(comp) {
                let get = |k: &str| chs.get(k).map(|x| x.0).unwrap_or(0.0);
                let pk = |k: &str| chs.get(k).map(|x| x.1).unwrap_or(0.0);
                let f = [get("force x"), get("force y"), get("force z")];
                let tr = [get("torque x"), get("torque y"), get("torque z")];
                let t_mag = norm3(tr);
                let pk_t = pk("torque x").hypot(pk("torque y")).hypot(pk("torque z"));
                out.motions.push(MagMotionSummary {
                    comp: comp.clone(),
                    force_n: f,
                    force_mag_n: get("force |F|"),
                    peak_force_mag_n: pk("force |F|"),
                    torque_nm: tr,
                    torque_mag_nm: t_mag,
                    peak_torque_mag_nm: pk_t,
                    displacement: chs.get("displacement").map(|x| x.0),
                    velocity: chs.get("velocity").map(|x| x.0),
                });
            }
        }
        if is_probe {
            any_mag = true;
            if matches_flt(comp) {
                let get = |k: &str| chs.get(k).map(|x| x.0).unwrap_or(0.0);
                let pk = |k: &str| chs.get(k).map(|x| x.1).unwrap_or(0.0);
                out.probes.push(MagProbeSummary {
                    comp: comp.clone(),
                    b_t: [get("Bx"), get("By"), get("Bz")],
                    b_mag_t: get("|B|"),
                    peak_b_mag_t: pk("|B|"),
                    h_mag_am: get("|H|"),
                    jz_am2: get("Jz"),
                    az: get("Az"),
                });
            }
        }
        if is_magnet {
            any_mag = true;
            if matches_flt(comp) {
                let get = |k: &str| chs.get(k).map(|x| x.0).unwrap_or(0.0);
                let margin = get("demag margin");
                let demag = margin <= 0.0;
                min_margin_opt = Some(min_margin_opt.map_or(margin, |cur| cur.min(margin)));
                out.demagnetized |= demag;
                out.magnets.push(MagMagnetSummary {
                    comp: comp.clone(),
                    mean_b_t: get("mean B"),
                    min_h_parallel_am: get("min H_parallel"),
                    eddy_loss_w: get("eddy loss"),
                    demag_margin_pct: margin,
                    demagnetized: demag,
                });
            }
        }
    }

    // 5. Harmonic MQS spectra peaks (if present)
    for sp in &res.spectra {
        let is_mag_spec = matches!(
            sp.name.as_str(),
            "eddy loss" | "core loss" | "max |B|" | "flux amplitude" | "impedance |Z|"
        ) && (out.domains.iter().any(|d| d.comp == sp.comp) || ch_map.contains_key(&sp.comp) || met_map.contains_key(&sp.comp));
        if !is_mag_spec || sp.data.is_empty() || sp.freq.is_empty() {
            continue;
        }
        any_mag = true;
        if !matches_flt(&sp.comp) {
            continue;
        }
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &v) in sp.data.iter().enumerate() {
            if v.is_finite() && v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if best_v.is_finite() {
            out.spectra_peaks.push(MagSpectrumPeak {
                comp: sp.comp.clone(),
                name: sp.name.clone(),
                unit: sp.unit.clone(),
                peak_value: best_v,
                peak_freq_hz: sp.freq.get(best_i).copied().unwrap_or(0.0),
            });
        }
    }

    out.min_demag_margin_pct = min_margin_opt;
    any_mag.then_some(out)
}

fn infer_airgap_radii(model: &Fem2dModel, air_rids: &[u32], center: [f64; 2]) -> (f64, f64) {
    let reg_set: HashSet<u32> = air_rids.iter().copied().collect();
    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0f64;
    for (ei, e) in model.elems.iter().enumerate() {
        if !reg_set.is_empty() && !reg_set.contains(&model.mesh.elem_region_of(ei)) {
            continue;
        }
        for &n in &e[..3] {
            let r = (model.nodes[n][0] - center[0]).hypot(model.nodes[n][1] - center[1]);
            r_min = r_min.min(r);
            r_max = r_max.max(r);
        }
    }
    if r_min.is_finite() && r_max > r_min + 1e-9 {
        (r_min, r_max)
    } else {
        (0.01, 0.05)
    }
}

/// Samples `(B [T], |H| [A/m], J_out_of_plane [A/m²], potential)` at the probe point.
///
/// The potential is interpolated with the element shape functions of the solution field:
/// * planar domains: out-of-plane vector potential A_z [Wb/m] (B = curl(A_z e_z) = (dA_z/dy, -dA_z/dx));
/// * axisymmetric domains: flux function r·A_phi [Wb] = Psi(r, z) / (2 pi), the nodal unknown of the solver
///   (B_r = -(1/r) d(rA_phi)/dz, B_z = (1/r) d(rA_phi)/dr); its contours are the flux lines and the difference of two
///   values times 2 pi is the flux through the annulus between them;
/// * 3D domains: not defined (gauge-dependent edge circulations), 0.0 here; the model check rejects an 'Az' probe there.
fn sample_domain_probe(solver: &DomainSolver, pr: &FeProbeMeta) -> ([f64; 3], f64, f64, f64) {
    match solver {
        DomainSolver::Planar { model, last_sol, .. } => {
            if let Some(s) = model.eval_field_at(last_sol, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::PlanarSliding { model, last_stator, last_rotor, .. } => {
            if let Some(s) = model.stator.eval_field_at(last_stator, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az)
            } else if let Some(s) = model.rotor.eval_field_at(last_rotor, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::PlanarMultiSliding { model, last_stator, last_movers, .. } => {
            if let Some(s) = model.stator.eval_field_at(last_stator, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az)
            } else {
                for (mv, ms) in model.movers.iter().zip(last_movers) {
                    if let Some(s) = mv.eval_field_at(ms, [pr.pos[0], pr.pos[1]]) {
                        return ([s.b[0], s.b[1], 0.0], s.h[0].hypot(s.h[1]), s.jz, s.az);
                    }
                }
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::Axi { model, last_sol, .. } => {
            if let Some(s) = model.eval_field_at(last_sol, [pr.pos[0], pr.pos[1]]) {
                ([s.b[0], 0.0, s.b[1]], s.h[0].hypot(s.h[1]), s.j_phi, s.u)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::Scalar3D { mesh, last_sol, .. } => {
            let mut best_ei = None;
            let mut best_d2 = f64::INFINITY;
            for (ei, e) in mesh.elems.iter().enumerate() {
                let mut cen = [0.0; 3];
                for &nd in &e[..4] {
                    let p = mesh.nodes[nd as usize];
                    cen[0] += 0.25 * p[0];
                    cen[1] += 0.25 * p[1];
                    cen[2] += 0.25 * p[2];
                }
                let d2 = (cen[0] - pr.pos[0]).powi(2) + (cen[1] - pr.pos[1]).powi(2) + (cen[2] - pr.pos[2]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_ei = Some(ei);
                }
            }
            if let Some(ei) = best_ei {
                let b = last_sol.elem_b.get(ei).copied().unwrap_or([0.0; 3]);
                let h = last_sol.elem_h.get(ei).copied().unwrap_or([0.0; 3]);
                (b, norm3(h), 0.0, 0.0)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
        DomainSolver::Edge3D { mesh, last_b, last_h, last_je, .. } => {
            let mut best_ei = None;
            let mut best_d2 = f64::INFINITY;
            for (ei, e) in mesh.elems.iter().enumerate() {
                let mut cen = [0.0; 3];
                for &nd in &e[..4] {
                    let p = mesh.nodes[nd as usize];
                    cen[0] += 0.25 * p[0];
                    cen[1] += 0.25 * p[1];
                    cen[2] += 0.25 * p[2];
                }
                let d2 = (cen[0] - pr.pos[0]).powi(2) + (cen[1] - pr.pos[1]).powi(2) + (cen[2] - pr.pos[2]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_ei = Some(ei);
                }
            }
            if let Some(ei) = best_ei {
                let b = last_b.get(ei).copied().unwrap_or([0.0; 3]);
                let h = last_h.get(ei).copied().unwrap_or([0.0; 3]);
                let j = last_je.get(ei).copied().unwrap_or([0.0; 3]);
                (b, norm3(h), j[2], 0.0)
            } else {
                ([0.0; 3], 0.0, 0.0, 0.0)
            }
        }
    }
}

// ===================================================================================================
// Standalone Frequency-Domain Helper (for Built::run_freq in run.rs)
// ===================================================================================================

pub fn run_freq(
    b: &mut Built,
    st: &Study,
    res: &mut crate::run::CaseResult,
    say: &mut dyn FnMut(String),
) -> Result<bool, String> {
    let Some(mag) = b.mag.as_mut() else { return Ok(false) };
    let freqs = crate::model::sweep_freqs(st.f_min, st.f_max, st.n_freq, st.freq_log);
    say(format!(
        "magnetics frequency sweep: {} frequencies {}–{} Hz",
        freqs.len(),
        crate::model::fmt_num(freqs[0]),
        crate::model::fmt_num(*freqs.last().unwrap())
    ));
    let (fields, specs) = mag.solve_frequency(&freqs)?;
    res.fields.extend(fields);
    res.spectra.extend(specs);
    let (mv, mv3) = mag.finish_viz();
    res.mag = mv;
    res.mag_3d = mv3;
    Ok(mag.pure)
}

// ===================================================================================================
// Validation Checks (called from validate.rs)
// ===================================================================================================

pub fn validate(p: &Project, out: &mut Vec<Issue>) {
    let comps: Vec<&crate::model::Component> = p.components.iter().filter(|c| is_magnetic(&c.kind)).collect();
    if comps.is_empty() {
        return;
    }
    let err = |out: &mut Vec<Issue>, c: Option<u32>, msg: String| {
        out.push(Issue { error: true, comp: c, conn: None, msg });
    };
    let warn = |out: &mut Vec<Issue>, c: Option<u32>, msg: String| {
        out.push(Issue { error: false, comp: c, conn: None, msg });
    };

    // Build magnetic net connectivity
    let mut keys = Vec::new();
    for c in &comps {
        for iface in library::interfaces_of(c) {
            if iface.domain == Domain::Magnetic {
                keys.push((c.id, iface.name.clone()));
            }
        }
    }
    let idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
    let mut parent: Vec<usize> = (0..keys.len()).collect();
    for con in &p.connections {
        if let (Some(&ia), Some(&ib)) = (
            idx.get(&(con.a.comp, con.a.interface.clone())),
            idx.get(&(con.b.comp, con.b.interface.clone())),
        ) {
            let ra = find_uf(&mut parent, ia);
            let rb = find_uf(&mut parent, ib);
            parent[ra] = rb;
        }
    }
    let mut net_members: HashMap<usize, Vec<(u32, String)>> = HashMap::new();
    let mut net_of: HashMap<(u32, String), usize> = HashMap::new();
    for (i, k) in keys.iter().enumerate() {
        let r = find_uf(&mut parent, i);
        net_members.entry(r).or_default().push(k.clone());
        net_of.insert(k.clone(), r);
    }

    // Disallow mixing 0D reluctance components and FE domain pins on the same magnetic node
    for members in net_members.values() {
        let has_fe_dom = members.iter().any(|(cid, _)| {
            p.comp(*cid).is_some_and(|c| matches!(c.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d" | "mag_winding" | "mag_magnet" | "mag_motion_link" | "mag_field_probe"))
        });
        let has_0d = members.iter().any(|(cid, _)| {
            p.comp(*cid).is_some_and(|c| matches!(c.kind.as_str(), "mag_ground" | "mag_mmf" | "mag_reluctance" | "mag_core" | "mag_pm" | "mag_flux_probe"))
        });
        if has_fe_dom && has_0d {
            err(
                out,
                Some(members[0].0),
                "cannot mix 0D reluctance network pins and 2D/3D FE domain pins on the same Magnetic node".into(),
            );
        }
    }

    // Check every 0D island has at least one mag_ground
    let tier0: Vec<&crate::model::Component> = comps
        .iter()
        .copied()
        .filter(|c| matches!(c.kind.as_str(), "mag_ground" | "mag_mmf" | "mag_reluctance" | "mag_core" | "mag_pm" | "mag_flux_probe"))
        .collect();
    if !tier0.is_empty() {
        let mut net_ids: Vec<usize> = net_members.keys().copied().collect();
        net_ids.sort_unstable();
        let net_pos: HashMap<usize, usize> = net_ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let mut isl_p: Vec<usize> = (0..net_ids.len()).collect();
        for c in &tier0 {
            if c.kind != "mag_ground"
                && let (Some(&na), Some(&nb)) = (net_of.get(&(c.id, "a".into())), net_of.get(&(c.id, "b".into())))
            {
                let ra = find_uf(&mut isl_p, net_pos[&na]);
                let rb = find_uf(&mut isl_p, net_pos[&nb]);
                isl_p[ra] = rb;
            }
        }
        let mut has_ground: HashMap<usize, bool> = HashMap::new();
        let mut rep_comp: HashMap<usize, u32> = HashMap::new();
        for c in &tier0 {
            let iface = if c.kind == "mag_ground" { "m" } else { "a" };
            if let Some(&nid) = net_of.get(&(c.id, iface.into())) {
                let r = find_uf(&mut isl_p, net_pos[&nid]);
                rep_comp.entry(r).or_insert(c.id);
                if c.kind == "mag_ground" {
                    has_ground.insert(r, true);
                }
            }
        }
        for (r, cid) in rep_comp {
            if !has_ground.get(&r).copied().unwrap_or(false) {
                err(
                    out,
                    Some(cid),
                    "0D reluctance island has no Magnetic Reference (mag_ground)".into(),
                );
            }
        }
    }

    // Domain -> connected child components (windings, motion links, probes)
    let mut dom_children: HashMap<u32, Vec<&crate::model::Component>> = HashMap::new();
    for c in &comps {
        if matches!(c.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d")
            && let Some(&nid) = net_of.get(&(c.id, "domain".into()))
            && let Some(members) = net_members.get(&nid)
        {
            let kids = members
                .iter()
                .filter(|(cid, _)| *cid != c.id)
                .filter_map(|(cid, _)| p.comp(*cid))
                .collect();
            dom_children.insert(c.id, kids);
        }
    }

    // Per-component physical parameter and numerical-artifact checks
    let any_wired = |cid: u32, iface: &str| {
        p.connections.iter().any(|x| (x.a.comp == cid && x.a.interface == iface) || (x.b.comp == cid && x.b.interface == iface))
    };
    for c in &comps {
        if matches!(c.kind.as_str(), "mag_winding" | "mag_magnet" | "mag_motion_link" | "mag_field_probe")
            && let Some(&nid) = net_of.get(&(c.id, "domain".into()))
            && let Some(members) = net_members.get(&nid)
        {
            let doms: HashSet<u32> = members
                .iter()
                .filter_map(|(cid, _)| {
                    p.comp(*cid)
                        .filter(|x| matches!(x.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d"))
                        .map(|x| x.id)
                })
                .collect();
            if doms.len() > 1 {
                err(out, Some(c.id), "is wired to more than one magnetic FE domain".into());
            }
        }
        if c.kind == "mag_motion_link" {
            let q = P { comp: c, project: p, case: 0 };
            let links_in_domain = net_of
                .get(&(c.id, "domain".into()))
                .and_then(|nid| net_members.get(nid))
                .map_or(1, |m| m.iter().filter(|(cid, _)| p.comp(*cid).is_some_and(|x| x.kind == "mag_motion_link")).count());
            // The reaction goes to ground unless a stator is wired. Warn when the rotor body hangs on a joint or
            // connector whose other side is a movable body (a candidate free housing); a rotor whose bearing
            // goes to ground or to a fixed body is the normal case and stays quiet.
            let peers = |comp: u32, iface: &str| -> Vec<u32> {
                p.connections
                    .iter()
                    .filter_map(|x| {
                        if x.a.comp == comp && x.a.interface == iface {
                            Some(x.b.comp)
                        } else if x.b.comp == comp && x.b.interface == iface {
                            Some(x.a.comp)
                        } else {
                            None
                        }
                    })
                    .collect()
            };
            let movable_body = |id: u32| {
                p.comp(id).is_some_and(|x| x.kind == "body" && !(P { comp: x, project: p, case: 0 }.boolean("fixed")))
            };
            let free_housing_candidate = peers(c.id, "body").into_iter().filter(|r| p.comp(*r).is_some_and(|x| x.kind == "body")).any(|rotor| {
                p.connections.iter().any(|x| {
                    let other = if x.a.comp == rotor { &x.b } else if x.b.comp == rotor { &x.a } else { return false };
                    // `other` is an interface of a joint-like connector (interfaces A and B): look at its far side
                    let far = match other.interface.as_str() {
                        "A" => "B",
                        "B" => "A",
                        _ => return false,
                    };
                    p.comp(other.comp).is_some_and(|j| library::def(&j.kind).is_some_and(|d| d.cat == library::Cat::Connection))
                        && peers(other.comp, far).into_iter().any(|h| h != rotor && movable_body(h))
                })
            });
            if q.choice("motion") == "Rotation"
                && free_housing_candidate
                && !any_wired(c.id, "stator_body")
                && !any_wired(c.id, "stator_shaft")
                && links_in_domain <= 1
            {
                warn(
                    out,
                    Some(c.id),
                    "applies the field torque to the rotor body only and the reaction goes to ground: a free housing receives no opposite torque. Wire the stator body to 'stator_body' (or the stator shaft to 'stator_shaft'), or wire 'stator_body' to a ground to confirm a fixed stator".into(),
                );
            }
        }
        let q = P { comp: c, project: p, case: 0 };
        match c.kind.as_str() {
            "mag_core" => {
                if q.num("length").unwrap_or(0.0) <= 0.0 || q.num("area").unwrap_or(0.0) <= 0.0 {
                    err(out, Some(c.id), "core length and area must be positive".into());
                }
                if let Ok(ks) = q.num("k_stack") && (ks <= 0.0 || ks > 1.0) {
                    err(out, Some(c.id), "stacking factor k_stack must lie in (0, 1]".into());
                }
                if q.choice("material") == "Custom" {
                    let bh_spec = q.func("bh_curve");
                    if let Err(e) = parse_bh_fn(&bh_spec) {
                        err(out, Some(c.id), format!("invalid B-H curve: {e}"));
                    } else if let FnSpec::Table { pts } | FnSpec::File { pts, .. } = &bh_spec {
                        let mut spts: Vec<[f64; 2]> = pts
                            .iter()
                            .copied()
                            .filter(|[h, b]| h.is_finite() && b.is_finite() && *h >= 0.0 && *b >= 0.0)
                            .collect();
                        spts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
                        if spts.len() >= 2 {
                            let [h0, b0] = spts[spts.len() - 2];
                            let [h1, b1] = spts[spts.len() - 1];
                            if h1 > h0 {
                                let mu_r_end = ((b1 - b0) / (h1 - h0)) / MU0;
                                if mu_r_end > 50.0 {
                                    warn(
                                        out,
                                        Some(c.id),
                                        format!(
                                            "custom B-H table ends at H = {} A/m, B = {} T while still unsaturated (end slope μ_r ≈ {:.0}): a linear vacuum tail (slope μ₀) is appended above H_max, creating an artificial saturation knee; extend the table into saturation (e.g. H ≥ 50–100 kA/m)",
                                            crate::model::fmt_num(h1),
                                            crate::model::fmt_num(b1),
                                            mu_r_end
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
                if q.choice("loss_model") == "Jiles-Atherton" {
                    let ms = q.num("Ms").unwrap_or(0.0);
                    let a = q.num("a").unwrap_or(0.0);
                    let alpha_ja = q.num("alpha_ja").unwrap_or(0.0);
                    let c_ja = q.num("c_ja").unwrap_or(0.2);
                    if ms > 0.0 && a > 0.0 && alpha_ja > 0.0 {
                        let crit = alpha_ja * ms / (3.0 * a);
                        if crit >= 0.95 {
                            warn(
                                out,
                                Some(c.id),
                                format!(
                                    "Jiles–Atherton mean-field ratio α·M_s/(3a) = {:.2} ≥ 0.95 approaches or exceeds the singularity limit 1, making the anhysteretic curve multi-valued and causing clamped dM/dH jumps or solver divergence; lower α or M_s, or increase a",
                                    crit
                                ),
                            );
                        }
                    }
                    if !(0.0..1.0).contains(&c_ja) {
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "Jiles–Atherton reversibility c = {} is outside [0, 1) (clamped internally to [0, 0.9999]), distorting the reversible/irreversible magnetization split",
                                crate::model::fmt_num(c_ja)
                            ),
                        );
                    }
                }
            }
            "mag_reluctance" => {
                if any_wired(c.id, "shaft") && any_wired(c.id, "mech") {
                    err(
                        out,
                        Some(c.id),
                        "wire either 'shaft' or 'mech', not both (when both are wired, 'mech' is ignored)".into(),
                    );
                }
                if any_wired(c.id, "stator_shaft") && any_wired(c.id, "stator_body") {
                    err(
                        out,
                        Some(c.id),
                        "wire either 'stator_shaft' or 'stator_body', not both".into(),
                    );
                }
                if q.choice("model") == "Direct reluctance" {
                    if q.num("R_mag").unwrap_or(0.0) <= 0.0 {
                        err(out, Some(c.id), "reluctance R_mag must be positive".into());
                    }
                } else if q.num("gap").unwrap_or(0.0) <= 0.0 || q.num("area").unwrap_or(0.0) <= 0.0 {
                    err(out, Some(c.id), "air gap and pole area must be positive".into());
                }
            }
            "mag_winding" => {
                if q.num("turns").unwrap_or(0.0) <= 0.0 {
                    err(out, Some(c.id), "winding turns must be positive".into());
                }
                if q.choice("type") == "Solid conductor" && q.num("sigma").unwrap_or(0.0) <= 0.0 {
                    err(out, Some(c.id), "solid conductor winding requires positive conductivity σ > 0".into());
                }
            }
            "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d" => {
                let kids = dom_children.get(&c.id).map(Vec::as_slice).unwrap_or(&[]);
                let inline_regs = parse_regions_json(c, &q).ok();
                if c.kind == "mag_domain_axi"
                    && let Some(regs) = &inline_regs
                {
                    for ir in regs {
                        if let Ok(reg) = Region::new(&ir.features) {
                            let (lo, _) = reg.bbox();
                            if lo[0] < -1e-9 {
                                err(
                                    out,
                                    Some(c.id),
                                    format!("axisymmetric region '{}' has coordinates r = {:.4e} < 0", ir.name, lo[0]),
                                );
                            }
                        }
                    }
                }
                let solver_choice = q.choice("solver");
                let elem = q.choice("elem");
                let formulation = q.choice("formulation");
                if c.kind == "mag_domain_3d" {
                    if solver_choice.starts_with("Edge") && elem == "Tet10" {
                        err(
                            out,
                            Some(c.id),
                            "3D H(curl) edge elements currently require Tet4 elements (Tet10 is supported by Scalar potential)".into(),
                        );
                    }
                    // The two 3D solvers drive different winding shapes; the other shape would carry no current at all.
                    for k in kids.iter().filter(|k| k.kind == "mag_winding") {
                        let shape = P { comp: k, project: p, case: 0 }.choice("coil_shape");
                        let region_winding = shape == "Region / Mesh" || shape.is_empty();
                        if !solver_choice.starts_with("Edge") && region_winding {
                            err(
                                out,
                                Some(k.id),
                                format!(
                                    "winding '{}' is a Region / Mesh winding; Region / Mesh windings need the edge (vector potential) formulation in 3D \
                                     (set '3D solver' of '{}' to 'Edge elements (H(curl) A-V)', or use a Circular loop / Coaxial solenoid / Rect loop shape)",
                                    k.name, c.name
                                ),
                            );
                        } else if solver_choice.starts_with("Edge") && !region_winding {
                            err(
                                out,
                                Some(k.id),
                                format!(
                                    "winding '{}' has the analytic coil shape '{shape}', a Biot-Savart source of the scalar potential solver; \
                                     the edge solver drives only Region / Mesh windings (set the shape to 'Region / Mesh')",
                                    k.name
                                ),
                            );
                        }
                    }
                    if p.study.kind == StudyKind::Frequency && !solver_choice.starts_with("Edge") {
                        warn(
                            out,
                            Some(c.id),
                            "3D time-harmonic MQS requires solver \"Edge (A-V, H(curl))\"; Scalar potential domains are skipped in Frequency studies".into(),
                        );
                    }
                    if !solver_choice.starts_with("Edge")
                        && (p.study.kind == StudyKind::Transient || formulation == "Transient (MQS)")
                    {
                        let has_conductor = inline_regs.as_ref().is_some_and(|regs| {
                            regs.iter().any(|ir| {
                                let mat = MagMaterial::preset(&ir.material);
                                ir.sigma.unwrap_or(mat.sigma) > 1.0
                            })
                        }) || kids.iter().any(|k| {
                            k.kind == "mag_winding" && P { comp: k, project: p, case: 0 }.choice("type") == "Solid conductor"
                        });
                        if has_conductor {
                            warn(
                                out,
                                Some(c.id),
                                "3D Scalar potential (φ_m/φ_r) is magnetostatic and omits σ·∂A/∂t eddy currents in conducting regions during Transient MQS; switch '3D solver' to 'Edge elements (H(curl) A-V)'".into(),
                            );
                        }
                    }
                    if solver_choice.starts_with("Edge")
                        && q.choice("gauge") == "Regularized"
                        && (p.study.kind == StudyKind::Static || formulation == "Magnetostatic")
                    {
                        warn(
                            out,
                            Some(c.id),
                            "pure 'Regularized' edge gauge without tree-cotree elimination adds an artificial Lorentz mass penalty ε_reg·ν₀·h⁻²·A that slightly perturbs static fields and worsens matrix conditioning; prefer 'Tree-cotree' (or 'Tree-cotree + reg' for disconnected non-conducting islands)".into(),
                        );
                    }
                }

                // Electromagnetic skin-depth resolution check (2D planar, 2D axi, 3D edge)
                let f_check = if p.study.kind == StudyKind::Frequency {
                    (c.kind != "mag_domain_3d" || solver_choice.starts_with("Edge"))
                        .then_some(p.study.f_max)
                        .filter(|f| *f > 0.0)
                } else if formulation == "Time-harmonic (MQS)" {
                    q.num("freq").ok().filter(|f| *f > 0.0)
                } else if p.study.kind == StudyKind::Transient && formulation == "Transient (MQS)" {
                    kids.iter()
                        .filter(|k| {
                            k.kind == "mag_winding"
                                && !any_wired(k.id, "p")
                                && !any_wired(k.id, "n")
                        })
                        .filter_map(|k| match (P { comp: k, project: p, case: 0 }).func("i_src") {
                            FnSpec::Sine { freq, amp, .. } if freq > 0.0 && amp.abs() > 0.0 => Some(freq),
                            _ => None,
                        })
                        .fold(None, |a: Option<f64>, f| Some(a.map_or(f, |x| x.max(f))))
                } else {
                    None
                };
                if let (Some(freq), Ok(h)) = (f_check, q.num("size"))
                    && h > 0.0
                {
                    let is_quad = matches!(elem.as_str(), "Tri6" | "Tet10");
                    let factor_lim = if is_quad { 1.5 } else { 1.0 };
                    let mut worst: Option<(f64, String, f64, f64, f64)> = None;
                    let mut check_reg = |rname: String, sigma: f64, mu_r: f64| {
                        if sigma <= 1.0 || mu_r <= 0.0 {
                            return;
                        }
                        let delta = (1.0 / (std::f64::consts::PI * freq * MU0 * mu_r * sigma)).sqrt();
                        if h > factor_lim * delta {
                            let ratio = h / delta;
                            if worst.as_ref().is_none_or(|w| ratio > w.0) {
                                worst = Some((ratio, rname, delta, sigma, mu_r));
                            }
                        }
                    };
                    if let Some(regs) = &inline_regs {
                        for ir in regs {
                            let mat = MagMaterial::preset(&ir.material);
                            let sigma = ir.sigma.unwrap_or(mat.sigma);
                            let mu_r = mat.bh.mu_r_init().max(1.0);
                            check_reg(ir.name.clone(), sigma, mu_r);
                        }
                    }
                    for k in kids.iter().filter(|k| k.kind == "mag_winding") {
                        let wq = P { comp: k, project: p, case: 0 };
                        if wq.choice("type") == "Solid conductor"
                            && let Ok(sigma) = wq.num("sigma")
                        {
                            check_reg(k.name.clone(), sigma, 1.0);
                        }
                    }
                    if let Some((_, rname, delta, sigma, mu_r)) = worst {
                        let quad_hint = if !is_quad && c.kind != "mag_domain_3d" {
                            ", or switch to quadratic 'Tri6' elements"
                        } else {
                            ""
                        };
                        warn(
                            out,
                            Some(c.id),
                            format!(
                                "electromagnetic skin depth in '{}' is δ ≈ {} m at {} Hz (σ = {} S/m, μ_r ≈ {:.0}), smaller than target element size {} m ({elem}): under-resolved eddy-current skin layers cause spatial oscillations and biased eddy-loss / AC impedance results. Reduce 'Target element size' to ≤ {} m (≥ 2 elements per skin depth){quad_hint}",
                                rname,
                                crate::model::fmt_sci(delta),
                                crate::model::fmt_num(freq),
                                crate::model::fmt_sci(sigma),
                                mu_r,
                                crate::model::fmt_num(h),
                                crate::model::fmt_sci(0.5 * delta)
                            ),
                        );
                    }
                }

                // Potential probe: A_z is defined only in 2D planar and axisymmetric domains
                if c.kind == "mag_domain_3d" {
                    for k in kids.iter().filter(|k| k.kind == "mag_field_probe") {
                        let pq = P { comp: k, project: p, case: 0 };
                        if pq.choice("component") == "Az" {
                            err(
                                out,
                                Some(k.id),
                                "probe component 'Az' (vector potential) is defined only in 2D planar and axisymmetric magnetic domains: the 3D formulations have no unique A_z (the scalar-potential solver has no A, the edge solver's A depends on the gauge). Use Bx / By / Bz / |B| / |H| here".into(),
                            );
                        }
                    }
                }

                // 2D axisymmetric Tri3 on-axis probe accuracy
                if c.kind == "mag_domain_axi" && elem == "Tri3" && let Ok(h) = q.num("size") && h > 0.0 {
                    for k in kids.iter().filter(|k| k.kind == "mag_field_probe") {
                        let pq = P { comp: k, project: p, case: 0 };
                        if let Ok(pos) = pq.vec3("pos") && pos[0].abs() < h {
                            warn(
                                out,
                                Some(k.id),
                                "probe lies on or within one element of the symmetry axis r = 0 on a linear Tri3 axisymmetric domain: linear Tri3 cannot evaluate L'Hôpital's rule ∂²u/∂r²|_{r=0} and falls back to extrapolation for on-axis B_z. Switch the axisymmetric domain to quadratic 'Tri6' (or refine 'Target element size')".into(),
                            );
                        }
                    }
                }

                // 2D sliding-band circumferential resolution and disjoint mover-region check
                if c.kind == "mag_domain_2d" {
                    let mut seen_sliding_regs: HashMap<String, String> = HashMap::new();
                    for k in kids.iter().filter(|k| k.kind == "mag_motion_link") {
                        let mq = P { comp: k, project: p, case: 0 };
                        if !mq.boolean("sliding_band") {
                            continue;
                        }
                        let raw_r = {
                            let t = mq.text("rotor_region");
                            if t.trim().is_empty() { mq.text("region") } else { t }
                        };
                        for tok in raw_r.split(|ch: char| ch == ',' || ch == ';' || ch.is_whitespace()) {
                            let key = tok.trim().to_ascii_lowercase();
                            if key.is_empty() {
                                continue;
                            }
                            if let Some(prev) = seen_sliding_regs.insert(key.clone(), k.name.clone())
                                && prev != k.name
                            {
                                err(
                                    out,
                                    Some(k.id),
                                    format!(
                                        "sliding-band region '{}' is shared with '{}'; multiple sliding bands on one domain must have disjoint moving regions",
                                        key, prev
                                    ),
                                );
                            }
                        }
                        if let Ok(h) = q.num("size")
                            && h > 0.0
                            && let Ok(r_gap) = mq.num("gap_radius")
                            && r_gap > 0.0
                        {
                            let n_circ = std::f64::consts::TAU * r_gap / h;
                            if n_circ < 36.0 {
                                let dtheta = 360.0 / n_circ;
                                warn(
                                    out,
                                    Some(k.id),
                                    format!(
                                        "sliding-band mortar interface has only ~{:.0} elements around the air-gap circumference (2π·r_gap / size, angular step {:.1}°), causing artificial cogging-torque ripple and mortar interpolation error; reduce the domain 'Target element size' to ≤ {} m (≥ 60 elements around the gap) or use 'Tri6'",
                                        n_circ,
                                        dtheta,
                                        crate::model::fmt_sci(std::f64::consts::TAU * r_gap / 60.0)
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if p.study.kind == StudyKind::Modal {
        warn(
            out,
            None,
            "Modal study skips magnetics solves (except pre-stressed static Maxwell loads when pre-load is enabled)".into(),
        );
    }
}

fn sliding_circular_torque(
    stator: &Fem2dModel,
    rotor: &Fem2dModel,
    last_stator: &Fem2dSolution,
    last_rotor: &Fem2dSolution,
    center: [f64; 2],
    radius: f64,
    air_region_ids: &[u32],
    sym_mult: f64,
) -> f64 {
    let r_mid = radius;
    let air_set: HashSet<u32> = air_region_ids.iter().copied().collect();
    let elem_c_r = |m: &Fem2dModel, ei: usize| {
        let e = &m.elems[ei];
        let cx = (m.nodes[e[0]][0] + m.nodes[e[1]][0] + m.nodes[e[2]][0]) / 3.0;
        let cy = (m.nodes[e[0]][1] + m.nodes[e[1]][1] + m.nodes[e[2]][1]) / 3.0;
        (cx - center[0]).hypot(cy - center[1])
    };
    let is_air = |m: &Fem2dModel, rid: u32| -> bool {
        if !air_set.is_empty() {
            air_set.contains(&rid)
        } else {
            m.regions.get(&rid).is_some_and(|rp| {
                rp.mat.pm.is_none()
                    && rp.j_src == 0.0
                    && rp.mat.name.eq_ignore_ascii_case("Air")
            })
        }
    };
    let mut r_in = 0.0f64;
    for ei in 0..rotor.elems.len() {
        let rid = rotor.mesh.elem_region_of(ei);
        if !is_air(rotor, rid) {
            let e = &rotor.elems[ei];
            for &ni in &e[..3] {
                let rv = (rotor.nodes[ni][0] - center[0]).hypot(rotor.nodes[ni][1] - center[1]);
                if rv < r_mid - 1e-6 {
                    r_in = r_in.max(rv);
                }
            }
        }
    }
    if r_in <= 0.0 || r_in >= r_mid - 1e-5 {
        r_in = 0.95 * r_mid;
    }
    let mut r_out = f64::INFINITY;
    for ei in 0..stator.elems.len() {
        let rid = stator.mesh.elem_region_of(ei);
        if !is_air(stator, rid) {
            let e = &stator.elems[ei];
            for &ni in &e[..3] {
                let rv = (stator.nodes[ni][0] - center[0]).hypot(stator.nodes[ni][1] - center[1]);
                if rv > r_mid + 1e-6 {
                    r_out = r_out.min(rv);
                }
            }
        }
    }
    if !r_out.is_finite() || r_out <= r_mid + 1e-5 {
        r_out = 1.05 * r_mid;
    }
    let has_air = |m: &Fem2dModel, lo: f64, hi: f64| -> bool {
        (0..m.elems.len()).any(|ei| {
            let rid = m.mesh.elem_region_of(ei);
            if !is_air(m, rid) {
                return false;
            }
            let rc = elem_c_r(m, ei);
            rc > lo && rc < hi
        })
    };
    let air_opt = (!air_region_ids.is_empty()).then_some(air_region_ids);
    let mut wsum = 0.0;
    let mut tsum = 0.0;
    let dr_r = r_mid - r_in;
    if dr_r > 1e-6
        && has_air(rotor, r_in, r_mid)
        && let Ok(tr) = arkkio_torque_2d(
            rotor,
            last_rotor,
            center,
            r_in,
            r_mid,
            air_opt,
            sym_mult,
        )
    {
        wsum += dr_r;
        tsum += tr * dr_r;
    }
    let dr_s = r_out - r_mid;
    if dr_s > 1e-6
        && has_air(stator, r_mid, r_out)
        && let Ok(ts) = arkkio_torque_2d(
            stator,
            last_stator,
            center,
            r_mid,
            r_out,
            air_opt,
            sym_mult,
        )
    {
        wsum += dr_s;
        tsum += ts * dr_s;
    }
    if wsum > 0.0 {
        tsum / wsum
    } else {
        mst_circle_2d(stator, last_stator, center, r_mid * 1.005, 96)
            .map(|l| l.torque[2])
            .unwrap_or(0.0)
    }
}

/// Result of baking a 2D sliding-band rotating electric machine into a [`MachineLut`].
#[derive(Clone, Debug)]
pub struct BakedMotorLut {
    pub lut: MachineLut,
    pub pole_pairs: i32,
    pub r_phase_ohm: f64,
    pub ld0_h: f64,
    pub lq0_h: f64,
    pub psif0_wb: f64,
    pub theta_d0_rad: f64,
    pub max_rel_error: f64,
    pub rms_rel_error: f64,
    pub check_points: usize,
}

fn clarke_dq_forward(psi_vec: &[f64], n_w: usize, th_e: f64, seq_sign: f64) -> (f64, f64) {
    let (s, c) = th_e.sin_cos();
    let (alpha, beta) = if n_w >= 3 {
        let pa = psi_vec.first().copied().unwrap_or(0.0);
        let pb = psi_vec.get(1).copied().unwrap_or(0.0);
        let pc = psi_vec.get(2).copied().unwrap_or(0.0);
        ((2.0 / 3.0) * (pa - 0.5 * pb - 0.5 * pc), (2.0 / 3.0) * (0.5 * 3.0f64.sqrt() * (pb - pc)))
    } else if n_w == 2 {
        (psi_vec[0], psi_vec[1])
    } else {
        (psi_vec.first().copied().unwrap_or(0.0), 0.0)
    };
    let pd = alpha * c + beta * s;
    let pq = seq_sign * (-alpha * s + beta * c);
    (pd, pq)
}

fn dq_to_phase_currents(id: f64, iq: f64, n_w: usize, th_e: f64, seq_sign: f64) -> Vec<f64> {
    let iq_s = seq_sign * iq;
    let (s, c) = th_e.sin_cos();
    let mut w_cur = vec![0.0; n_w];
    if n_w == 1 {
        w_cur[0] = id * c - iq_s * s;
    } else if n_w == 2 {
        w_cur[0] = id * c - iq_s * s;
        w_cur[1] = id * s + iq_s * c;
    } else {
        for (m, w) in w_cur.iter_mut().enumerate().take(3) {
            let ang = th_e - (m as f64) * (2.0 * PI / 3.0);
            *w = id * ang.cos() - iq_s * ang.sin();
        }
    }
    w_cur
}

fn magnetic_domain_children(project: &Project, domain_id: u32) -> Vec<&crate::model::Component> {
    let mag_comps: Vec<&crate::model::Component> = project
        .components
        .iter()
        .filter(|c| is_magnetic(&c.kind))
        .collect();
    let mut keys: Vec<(u32, String)> = Vec::new();
    for c in &mag_comps {
        for iface in library::interfaces_of(c) {
            if iface.domain == Domain::Magnetic {
                keys.push((c.id, iface.name.clone()));
            }
        }
    }
    let key_idx: HashMap<(u32, String), usize> = keys.iter().cloned().enumerate().map(|(i, k)| (k, i)).collect();
    let mut parent: Vec<usize> = (0..keys.len()).collect();
    for con in &project.connections {
        if let (Some(&ia), Some(&ib)) = (
            key_idx.get(&(con.a.comp, con.a.interface.clone())),
            key_idx.get(&(con.b.comp, con.b.interface.clone())),
        ) {
            let ra = find_uf(&mut parent, ia);
            let rb = find_uf(&mut parent, ib);
            parent[ra] = rb;
        }
    }
    let Some(&dom_idx) = key_idx.get(&(domain_id, "domain".to_string())) else {
        return Vec::new();
    };
    let dom_root = find_uf(&mut parent, dom_idx);
    let mut child_ids = HashSet::new();
    for (i, (cid, _)) in keys.iter().enumerate() {
        if *cid != domain_id && find_uf(&mut parent, i) == dom_root {
            child_ids.insert(*cid);
        }
    }
    mag_comps.into_iter().filter(|c| child_ids.contains(&c.id)).collect()
}

/// Pure-Rust parallel `(i_d, i_q, theta_mech)` FEA sweep of a `mag_domain_2d` sliding-band motor
/// into a validated [`MachineLut`], executed under [`crate::run::run_with_budget`].
pub fn bake_sliding_motor_lut(
    project: &Project,
    domain_id: u32,
    case: usize,
    id_points: usize,
    iq_points: usize,
    theta_points: usize,
    i_max_override: Option<f64>,
) -> Result<BakedMotorLut, String> {
    let dom_comp = project
        .comp(domain_id)
        .filter(|c| c.kind == "mag_domain_2d")
        .ok_or_else(|| format!("component {domain_id} is not a mag_domain_2d"))?;
    let p = P { comp: dom_comp, project, case };
    let children = magnetic_domain_children(project, domain_id);
    let sl_comp = children
        .iter()
        .copied()
        .find(|c| {
            c.kind == "mag_motion_link" && {
                let sp = P { comp: c, project, case };
                sp.boolean("sliding_band") && sp.choice("motion") == "Rotation"
            }
        })
        .ok_or_else(|| format!("{}: no rotating sliding-band mag_motion_link found", dom_comp.name))?;

    let inline_regs = parse_regions_json(dom_comp, &p)?;
    let shape = if p.choice("elem") == "Tri6" { ElemShape::Tri6 } else { ElemShape::Tri3 };
    let size = p.num("size")?.max(1e-5);
    let depth = p.num("depth")?.max(1e-6);
    let (mesh, region_names, mut materials, _) = build_domain_mesh(dom_comp, &p, 2, shape, size, &inline_regs)?;
    let mut region_id_by_name: HashMap<String, u32> = HashMap::new();
    for (i, nm) in region_names.iter().enumerate() {
        region_id_by_name.insert(nm.to_ascii_lowercase(), i as u32);
    }

    let mut magnets = Vec::new();
    for ch in children.iter().copied().filter(|c| c.kind == "mag_magnet") {
        let cp = P { comp: ch, project, case };
        let rids = resolve_region_list(&cp.text("region"), &region_id_by_name);
        let spec = parse_pm_spec(&cp)?;
        for &rid in &rids {
            if let Some(m) = materials.get_mut(rid as usize) {
                m.bh = BhCurve::linear(spec.mu_rec);
                m.pm = Some(spec.clone());
            }
        }
        magnets.push((
            rids,
            cp.choice("dir_mode"),
            cp.vec3("dir").unwrap_or([0.0, 1.0, 0.0]),
            cp.int("pole_pairs").unwrap_or(4),
            cp.vec3("origin").unwrap_or([0.0; 3]),
            project.study.circuit.t_amb,
        ));
    }

    let sp = P { comp: sl_comp, project, case };
    let r_rids = {
        let t = sp.text("rotor_region");
        let v = resolve_region_list(&t, &region_id_by_name);
        if v.is_empty() {
            resolve_region_list(&sp.text("region"), &region_id_by_name)
        } else {
            v
        }
    };
    let mut air_rids = resolve_region_list(&sp.text("air_regions"), &region_id_by_name);
    if air_rids.is_empty() {
        for (i, mat) in materials.iter().enumerate() {
            if mat.pm.is_none() && mat.bh.is_linear() && region_names[i].to_ascii_lowercase().contains("air") {
                air_rids.push(i as u32);
            }
        }
    }
    let (stator_mesh, rotor_mesh, stator_edges, rotor_edges, _, _) = split_sliding_meshes(&mesh, &r_rids)?;
    let mut stator = Fem2dModel::new(stator_mesh, depth)?;
    let mut rotor = Fem2dModel::new(rotor_mesh, depth)?;

    for (i, mat) in materials.iter().enumerate() {
        let mut rp = RegionProp2D {
            mat: mat.clone(),
            sigma_override: inline_regs.get(i).and_then(|ir| ir.sigma),
            temp_c: project.study.circuit.t_amb,
            pm_dir: inline_regs.get(i).and_then(|ir| ir.pm_dir).map(|d| [d[0], d[1]]),
            j_src: inline_regs.get(i).and_then(|ir| ir.j_src).unwrap_or(0.0),
        };
        for m in &magnets {
            if m.0.contains(&(i as u32)) {
                rp.temp_c = m.5;
            }
        }
        stator.set_region(i as u32, rp.clone());
        rotor.set_region(i as u32, rp);
    }

    let fill_pm_dirs = |m: &mut Fem2dModel| -> Result<(), String> {
        let mut dirs = vec![None; m.elems.len()];
        for (ei, elem) in m.elems.iter().enumerate() {
            let rid = m.mesh.elem_region_of(ei);
            if let Some(pm) = magnets.iter().find(|pm| pm.0.contains(&rid)) {
                let cx_p = (m.nodes[elem[0]][0] + m.nodes[elem[1]][0] + m.nodes[elem[2]][0]) / 3.0;
                let cy_p = (m.nodes[elem[0]][1] + m.nodes[elem[1]][1] + m.nodes[elem[2]][1]) / 3.0;
                dirs[ei] = Some(compute_pm_dir_2d(&pm.1, pm.2, pm.3, pm.4, [cx_p, cy_p]));
            }
        }
        m.set_elem_pm_dirs(dirs)
    };
    fill_pm_dirs(&mut stator)?;
    fill_pm_dirs(&mut rotor)?;

    let shared_s_nodes: HashSet<u32> = stator_edges.iter().flat_map(|e| [e[0], e[1]]).collect();
    let outer_s_nodes: Vec<u32> = outer_boundary_nodes(&stator.mesh)
        .into_iter()
        .filter(|n| !shared_s_nodes.contains(n))
        .collect();
    if !outer_s_nodes.is_empty() {
        stator.add_bc(Bc2D::Dirichlet { nodes: outer_s_nodes.clone(), values: vec![0.0; outer_s_nodes.len()] });
    }

    let r_set: HashSet<u32> = r_rids.iter().copied().collect();
    let mut stator_winding_count = 0usize;
    let mut rotor_winding_count = 0usize;
    let mut r_sum = 0.0_f64;
    let mut r_cnt = 0usize;
    let mut i_peak_est = 0.0_f64;

    for ch in children.iter().copied().filter(|c| c.kind == "mag_winding") {
        let cp = P { comp: ch, project, case };
        let rids = resolve_region_list(&cp.text("region"), &region_id_by_name);
        let ret_rids = resolve_region_list(&cp.text("return_region"), &region_id_by_name);
        let on_rot = rids.iter().any(|r| r_set.contains(r));
        let polarity = if cp.int("polarity").unwrap_or(1) >= 0 { 1.0 } else { -1.0 };
        let mut arms: Vec<(u32, f64)> = rids.iter().map(|&r| (r, polarity)).collect();
        arms.extend(ret_rids.iter().map(|&r| (r, -polarity)));
        let r_dc = cp.num("r_dc")?.max(0.0);
        let r_end = cp.num("r_end")?.max(0.0);
        let turns = cp.num("turns")?.max(1.0);
        let sigma = cp.num("sigma")?.max(0.0);
        let fill = cp.num("fill").unwrap_or(0.5).clamp(0.05, 1.0);
        if !on_rot {
            let mut r_w = r_dc + r_end;
            if r_w <= 0.0 && sigma > 0.0 {
                let mut coil_area = 0.0;
                let reg_set: HashSet<u32> = arms.iter().map(|(r, _)| *r).collect();
                for (ei, elem) in stator.elems.iter().enumerate() {
                    if reg_set.contains(&stator.mesh.elem_region_of(ei)) {
                        let p0 = stator.nodes[elem[0]];
                        let p1 = stator.nodes[elem[1]];
                        let p2 = stator.nodes[elem[2]];
                        coil_area += 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
                    }
                }
                if coil_area > 1e-12 {
                    let n_arms = arms.len().max(1) as f64;
                    r_w = n_arms * turns * turns * depth / (sigma * (coil_area / n_arms) * fill);
                }
            }
            if r_w > 0.0 {
                r_sum += r_w;
                r_cnt += 1;
            }
            let i_est = match cp.func("i_src") {
                FnSpec::Const { v } => v.abs(),
                FnSpec::Sine { amp, offset, .. } => amp.abs() + offset.abs(),
                FnSpec::Ramp { y0, slope } => y0.abs() + slope.abs(),
                FnSpec::Step { y0, y1, .. } => y0.abs().max(y1.abs()),
                FnSpec::Pulse { value, .. } => value.abs(),
                FnSpec::Table { pts } | FnSpec::File { pts, .. } => pts.iter().map(|q| q[1].abs()).fold(0.0, f64::max),
                FnSpec::Poly { c } => c.first().copied().unwrap_or(0.0).abs(),
            };
            i_peak_est = i_peak_est.max(i_est);
        }
        let w2 = Winding2D {
            name: ch.name.clone(),
            arms,
            turns,
            solid: cp.choice("type") == "Solid conductor",
            sigma,
            r_dc,
            r_end,
            l_end: cp.num("l_end")?.max(0.0),
            alpha_r: cp.num("alpha_r")?,
            t_ref: cp.num("T_ref")?,
            temp_c: project.study.circuit.t_amb,
        };
        if on_rot {
            rotor.add_winding(w2);
            rotor_winding_count += 1;
        } else {
            stator.add_winding(w2);
            stator_winding_count += 1;
        }
    }
    if stator_winding_count == 0 {
        return Err(format!("{}: no stator mag_winding children found for LUT extraction", dom_comp.name));
    }

    let origin = sp.vec3("origin").unwrap_or([0.0; 3]);
    let center = [origin[0], origin[1]];
    let gap_radius = sp.num("gap_radius")?.max(1e-6);
    let sym_mult = sp.num("sym_mult").unwrap_or(1.0).max(1.0);
    let geom = SlidingGeometry::Circular {
        center,
        radius: gap_radius,
        period_rad: 2.0 * PI / sym_mult,
        anti_periodic: false,
    };
    let mut base_model = SlidingModel2D::new(
        stator,
        rotor,
        SlidingInterface { geom, stator_edges, rotor_edges },
    );
    base_model.prepare()?;

    let pole_pairs = magnets
        .iter()
        .find(|m| m.1 == "Radial" || m.1 == "Halbach")
        .or_else(|| magnets.first())
        .map(|m| m.3.max(1))
        .unwrap_or_else(|| (sym_mult.round() as i32).max(1));
    let pp = pole_pairs as f64;
    let r_phase_ohm = if r_cnt > 0 { (r_sum / r_cnt as f64).max(1e-4) } else { 0.5 };
    let foc_imax = project
        .components
        .iter()
        .filter(|c| c.kind == "el_foc")
        .filter_map(|c| P { comp: c, project, case }.num("i_max").ok())
        .fold(0.0_f64, f64::max);
    let i_max = i_max_override
        .unwrap_or_else(|| (1.25 * i_peak_est.max(foc_imax)).max(10.0))
        .max(1.0);

    // Probe zero-current PM flux alignment and electrical rotation direction.
    let rc_zero = vec![0.0; rotor_winding_count];
    let sc_zero = vec![0.0; stator_winding_count];
    let sol0 = base_model.solve_static(0.0, &sc_zero, &rc_zero)?;
    let (pa0, pb0) = clarke_dq_forward(&sol0.stator.winding_flux_linkage, stator_winding_count, 0.0, 1.0);
    let theta_d0_rad = pb0.atan2(pa0);
    let dth_probe = (0.05 / pp).min(0.25 * std::f64::consts::TAU / pp);
    let sol1 = base_model.solve_static(dth_probe, &sc_zero, &rc_zero)?;
    let (pa1, pb1) = clarke_dq_forward(&sol1.stator.winding_flux_linkage, stator_winding_count, 0.0, 1.0);
    let ang1 = pb1.atan2(pa1);
    let d_ang = (ang1 - theta_d0_rad + PI).rem_euclid(2.0 * PI) - PI;
    let seq_sign = if d_ang >= 0.0 { 1.0 } else { -1.0 };

    let nd = id_points.max(3);
    let nq = iq_points.max(3);
    let nt = theta_points.max(2);
    let id_grid: Vec<f64> = (0..nd).map(|i| -i_max + 2.0 * i_max * i as f64 / (nd - 1) as f64).collect();
    let iq_grid: Vec<f64> = (0..nq).map(|j| -i_max + 2.0 * i_max * j as f64 / (nq - 1) as f64).collect();
    let angles_rad: Vec<f64> = (0..nt)
        .map(|k| (2.0 * PI / pp) * k as f64 / (nt - 1) as f64)
        .collect();

    // Identify stator iron elements for Bertotti waveform core loss calculation.
    let stator_iron_elems: Vec<(usize, f64, f64)> = (0..base_model.stator.elems.len())
        .filter_map(|ei| {
            let rid = base_model.stator.mesh.elem_region_of(ei);
            let rp = base_model.stator.regions.get(&rid)?;
            if !rp.mat.bh.is_linear() && rp.mat.pm.is_none() {
                let e = &base_model.stator.elems[ei];
                let p0 = base_model.stator.nodes[e[0]];
                let p1 = base_model.stator.nodes[e[1]];
                let p2 = base_model.stator.nodes[e[2]];
                let area = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs();
                let vol = area * base_model.stator.depth * rp.mat.k_stack;
                let kc = super::loss::lamination_kc(rp.mat.sigma.max(1e5), 0.35e-3);
                Some((ei, vol, kc))
            } else {
                None
            }
        })
        .collect();
    let fe_ref = 50.0_f64;
    let omega_ref = 2.0 * PI * fe_ref / pp;
    let t_wave: Vec<f64> = (0..nt)
        .map(|k| (1.0 / fe_ref) * k as f64 / (nt - 1) as f64)
        .collect();

    let jobs: Vec<(usize, usize)> = (0..nd).flat_map(|i| (0..nq).map(move |j| (i, j))).collect();
    struct GridCol {
        ii: usize,
        jj: usize,
        pd: Vec<f64>,
        pq: Vec<f64>,
        tq: Vec<f64>,
        core_w: f64,
        rotor_w: f64,
        ac_w: f64,
    }

    let results: Vec<Result<GridCol, String>> = crate::run::run_with_budget(|| {
        jobs.par_iter()
            .map_init(
                || base_model.clone(),
                |model, &(ii, jj)| {
                    let id = id_grid[ii];
                    let iq = iq_grid[jj];
                    let mut pd_col = Vec::with_capacity(nt);
                    let mut pq_col = Vec::with_capacity(nt);
                    let mut tq_col = Vec::with_capacity(nt);
                    let mut rot_acc = 0.0;
                    let mut ac_acc = 0.0;
                    let mut bx_hist = vec![vec![0.0; nt]; stator_iron_elems.len()];
                    let mut by_hist = vec![vec![0.0; nt]; stator_iron_elems.len()];

                    for (kk, &th_mech) in angles_rad.iter().enumerate() {
                        let th_e = theta_d0_rad + seq_sign * pp * th_mech;
                        let sc = dq_to_phase_currents(id, iq, stator_winding_count, th_e, seq_sign);
                        let sol = model.solve_static(th_mech, &sc, &rc_zero)?;
                        let (pd, pq) = clarke_dq_forward(
                            &sol.stator.winding_flux_linkage,
                            stator_winding_count,
                            th_e,
                            seq_sign,
                        );
                        let tz = sliding_circular_torque(
                            &model.stator,
                            &model.rotor,
                            &sol.stator,
                            &sol.rotor,
                            center,
                            gap_radius,
                            &air_rids,
                            sym_mult,
                        );
                        pd_col.push(pd);
                        pq_col.push(pq);
                        tq_col.push(tz);
                        rot_acc += sol.rotor.total_eddy_loss;
                        ac_acc += sol.stator.total_eddy_loss;
                        for (idx, &(ei, _, _)) in stator_iron_elems.iter().enumerate() {
                            if let Some(b) = sol.stator.elem_b.get(ei) {
                                bx_hist[idx][kk] = b[0];
                                by_hist[idx][kk] = b[1];
                            }
                        }
                    }

                    let mut core_w = 0.0;
                    if nt >= 3 && !stator_iron_elems.is_empty() {
                        for (idx, &(_, vol, kc)) in stator_iron_elems.iter().enumerate() {
                            let (phx, pcx, pex) = super::loss::bertotti_waveform_power_density(
                                120.0, kc, 0.8, 1.8, &t_wave, &bx_hist[idx],
                            );
                            let (phy, pcy, pey) = super::loss::bertotti_waveform_power_density(
                                120.0, kc, 0.8, 1.8, &t_wave, &by_hist[idx],
                            );
                            core_w += (phx + pcx + pex + phy + pcy + pey) * vol;
                        }
                    }

                    Ok(GridCol {
                        ii,
                        jj,
                        pd: pd_col,
                        pq: pq_col,
                        tq: tq_col,
                        core_w,
                        rotor_w: rot_acc / nt as f64,
                        ac_w: ac_acc / nt as f64,
                    })
                },
            )
            .collect()
    });

    let mut psi_d = vec![vec![vec![0.0; nt]; nq]; nd];
    let mut psi_q = vec![vec![vec![0.0; nt]; nq]; nd];
    let mut torque = vec![vec![vec![0.0; nt]; nq]; nd];
    let mut stator_core_loss_w = vec![vec![0.0; nq]; nd];
    let mut rotor_loss_w = vec![vec![0.0; nq]; nd];
    let mut winding_ac_loss_w = vec![vec![0.0; nq]; nd];

    for item in results {
        let c = item?;
        psi_d[c.ii][c.jj] = c.pd;
        psi_q[c.ii][c.jj] = c.pq;
        torque[c.ii][c.jj] = c.tq;
        stator_core_loss_w[c.ii][c.jj] = c.core_w;
        rotor_loss_w[c.ii][c.jj] = c.rotor_w;
        winding_ac_loss_w[c.ii][c.jj] = c.ac_w;
    }

    let has_core = stator_core_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));
    let has_rotor = rotor_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));
    let has_ac = winding_ac_loss_w.iter().any(|r| r.iter().any(|&v| v > 0.0));

    let lut = MachineLut {
        domain: dom_comp.name.clone(),
        pole_pairs,
        angles_rad: angles_rad.clone(),
        id_grid: id_grid.clone(),
        iq_grid: iq_grid.clone(),
        psi_d,
        psi_q,
        torque,
        stator_core_loss_w: if has_core { stator_core_loss_w } else { Vec::new() },
        rotor_loss_w: if has_rotor { rotor_loss_w } else { Vec::new() },
        winding_ac_loss_w: if has_ac { winding_ac_loss_w } else { Vec::new() },
        loss_ref_speed_rad_s: if has_core || has_rotor || has_ac { omega_ref } else { 0.0 },
        core_loss_speed_exp: default_core_loss_speed_exp(),
    };
    lut.validate()?;
    let (ld0_h, lq0_h, psif0_wb) = lut.linear_equivalent();

    // Validate against held-out FOM cell midpoints in parallel.
    let mut val_pts = Vec::new();
    let i_pick = [nd / 4, nd / 2, (3 * nd / 4).min(nd - 2)];
    let j_pick = [nq / 4, nq / 2, (3 * nq / 4).min(nq - 2)];
    for &ii in &i_pick {
        let i0 = ii.min(nd - 2);
        for &jj in &j_pick {
            let j0 = jj.min(nq - 2);
            let k0 = ((ii + jj) % (nt - 1)).min(nt - 2);
            val_pts.push((
                0.5 * (id_grid[i0] + id_grid[i0 + 1]),
                0.5 * (iq_grid[j0] + iq_grid[j0 + 1]),
                0.5 * (angles_rad[k0] + angles_rad[k0 + 1]),
            ));
        }
    }
    let val_res: Vec<Result<(f64, f64, f64, f64, f64, f64), String>> = crate::run::run_with_budget(|| {
        val_pts
            .par_iter()
            .map_init(
                || base_model.clone(),
                |model, &(id, iq, th_mech)| {
                    let th_e = theta_d0_rad + seq_sign * pp * th_mech;
                    let sc = dq_to_phase_currents(id, iq, stator_winding_count, th_e, seq_sign);
                    let sol = model.solve_static(th_mech, &sc, &rc_zero)?;
                    let (pd_fom, pq_fom) = clarke_dq_forward(
                        &sol.stator.winding_flux_linkage,
                        stator_winding_count,
                        th_e,
                        seq_sign,
                    );
                    let tq_fom = sliding_circular_torque(
                        &model.stator,
                        &model.rotor,
                        &sol.stator,
                        &sol.rotor,
                        center,
                        gap_radius,
                        &air_rids,
                        sym_mult,
                    );
                    let sample = lut.eval(id, iq, th_mech);
                    Ok((pd_fom, pq_fom, tq_fom, sample.psi[0], sample.psi[1], sample.torque))
                },
            )
            .collect()
    });

    let mut psi_scale = psif0_wb.abs().max(1e-6);
    let mut tq_scale = 1e-6_f64;
    let mut pairs = Vec::with_capacity(val_res.len());
    for r in val_res {
        let tup = r?;
        psi_scale = psi_scale.max(tup.0.abs()).max(tup.1.abs());
        tq_scale = tq_scale.max(tup.2.abs());
        pairs.push(tup);
    }
    let mut max_rel_error = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut count = 0usize;
    for (pd_f, pq_f, tq_f, pd_l, pq_l, tq_l) in &pairs {
        let ed = (pd_l - pd_f).abs() / psi_scale;
        let eq = (pq_l - pq_f).abs() / psi_scale;
        let et = (tq_l - tq_f).abs() / tq_scale;
        max_rel_error = max_rel_error.max(ed).max(eq).max(et);
        sq_sum += ed * ed + eq * eq + et * et;
        count += 3;
    }
    let rms_rel_error = (sq_sum / count.max(1) as f64).sqrt();

    Ok(BakedMotorLut {
        lut,
        pole_pairs,
        r_phase_ohm,
        ld0_h,
        lq0_h,
        psif0_wb,
        theta_d0_rad,
        max_rel_error,
        rms_rel_error,
        check_points: pairs.len(),
    })
}
