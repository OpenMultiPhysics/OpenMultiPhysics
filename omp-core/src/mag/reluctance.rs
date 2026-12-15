//! Tier 0 Modified Magnetic Nodal Analysis (MMNA) solver for 0D magnetic reluctance networks.
//!
//! Supports:
//! * `mag_ground` (potential reference $\mathcal{U}_0 = 0$)
//! * `mag_reluctance` (linear / variable air-gap with McLyman / Carter / square-pole fringing & virtual-work force)
//! * `mag_core` (nonlinear $H(B)$ PCHIP core with stacking factor, Steinmetz/Bertotti loss, or scalar Jiles–Atherton)
//! * `mag_pm` (temperature-dependent permanent magnet Norton branch + demagnetization check)
//! * `mag_mmf` (winding gyrator with electrical companion port $(R(T), L_{\text{end}}, N d\Phi/dt)$ or imposed MMF)
//! * `mag_flux_probe` (zero-MMF-drop flux / $B$ / $d\Phi/dt$ sensor)
//!
//! Solves static DC equilibrium, AC small-signal complex linearizations around DC, and implicit transient
//! steps (`Coef`: Backward Euler, Trapezoidal, BDF2, TR-BDF2), plus companion multi-port extraction for MNA.

use super::linalg::{SparseComplexCache, SparseRealCache};
use super::loss::{CoreLossModel, IgseLoopTracker, JilesAthertonParams, JilesAthertonState};
use super::materials::{BhCurve, PmSpec};
use super::{MU0, NU0};
use crate::circuit::engine::Coef;
use faer::Mat;
use num_complex::Complex64 as C64;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Magnetic node index (`0` is `mag_ground` with $\mathcal{U}_0 = 0$ A·turns).
pub type MagNode = usize;

/// Air-gap fringing correction model.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, Default)]
pub enum FringingModel {
    #[default]
    None,
    /// Rectangular/square pole flux-tube expansion $A_{\text{eff}} = (\sqrt{A} + g)^2$.
    SquarePole,
    /// McLyman fringing factor $k_f = 1 + \frac{g}{\sqrt{A}}\ln\left(\frac{2 G}{g}\right)$ for window length $G$.
    McLyman { window_len: f64 },
    /// Carter's slotted air-gap coefficient $g_{\text{eff}} = k_c(g)\, g$.
    Carter { slot_pitch: f64, slot_opening: f64 },
}

/// Linear or mechanically variable air-gap reluctance branch (`mag_reluctance`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReluctanceBranch {
    pub u: MagNode,
    pub v: MagNode,
    /// Nominal pole area $A$ [m²].
    pub area: f64,
    /// Nominal gap $g_0$ [m].
    pub gap0: f64,
    /// If `Some(r)`, uses direct reluctance $\mathcal{R}_0$ [1/H] (ignoring geometry).
    pub direct_r: Option<f64>,
    pub fringing: FringingModel,
    /// Sensitivity $dg / dx$ [m/m or m/rad] to mechanical displacement/angle $x$.
    pub stroke_scale: f64,
    /// Minimum physical residual gap clamp [m] (prevents zero-gap singularity on stop contact).
    pub gap_min: f64,
}

impl ReluctanceBranch {
    pub fn new_geometry(u: MagNode, v: MagNode, area: f64, gap0: f64, fringing: FringingModel) -> Self {
        Self {
            u,
            v,
            area: area.max(1e-18),
            gap0: gap0.max(1e-12),
            direct_r: None,
            fringing,
            stroke_scale: 1.0,
            gap_min: 1e-9,
        }
    }

    pub fn new_direct(u: MagNode, v: MagNode, r_mag: f64) -> Self {
        Self {
            u,
            v,
            area: 1e-4,
            gap0: 1e-3,
            direct_r: Some(r_mag.max(1e-12)),
            fringing: FringingModel::None,
            stroke_scale: 0.0,
            gap_min: 1e-9,
        }
    }

    #[inline]
    pub fn effective_gap(&self, disp: f64) -> f64 {
        (self.gap0 + self.stroke_scale * disp).max(self.gap_min.max(1e-12))
    }

    /// Reluctance $\mathcal{R}(x)$ [1/H] and derivative $\frac{d\mathcal{R}}{dg}$ [1/(H·m)].
    pub fn reluctance_and_dr_dg(&self, disp: f64) -> (f64, f64) {
        if let Some(r) = self.direct_r {
            return (r.max(1e-12), 0.0);
        }
        let g = self.effective_gap(disp);
        let area = self.area.max(1e-18);
        match self.fringing {
            FringingModel::None => (g / (MU0 * area), 1.0 / (MU0 * area)),
            FringingModel::SquarePole => {
                let s = area.sqrt();
                let w = s + g;
                let r = g / (MU0 * w * w);
                let dr = (s - g) / (MU0 * w * w * w);
                (r, dr)
            }
            FringingModel::McLyman { window_len } => {
                let s = area.sqrt();
                if window_len > 0.5 * g {
                    let ratio = (2.0 * window_len / g).max(1.0);
                    let ln_r = ratio.ln();
                    let kf = 1.0 + (g / s) * ln_r;
                    let dkf_dg = (ln_r - 1.0) / s;
                    let r = g / (MU0 * area * kf);
                    let dr = (kf - g * dkf_dg) / (MU0 * area * kf * kf);
                    (r, dr)
                } else {
                    (g / (MU0 * area), 1.0 / (MU0 * area))
                }
            }
            FringingModel::Carter {
                slot_pitch,
                slot_opening,
            } => {
                if slot_pitch <= 0.0 || slot_opening <= 0.0 {
                    return (g / (MU0 * area), 1.0 / (MU0 * area));
                }
                let u = slot_opening / (2.0 * g);
                let gamma = (4.0 / PI) * (u * u.atan() - 0.5 * (1.0 + u * u).ln());
                let denom = (slot_pitch - gamma * g).max(0.05 * slot_pitch);
                let r = (g * slot_pitch) / (MU0 * area * denom);
                let d_denom_dg = (2.0 / PI) * (1.0 + u * u).ln();
                let dr = (slot_pitch / (MU0 * area)) * (denom - g * d_denom_dg) / (denom * denom);
                (r, dr)
            }
        }
    }

    pub fn reluctance(&self, disp: f64) -> f64 {
        self.reluctance_and_dr_dg(disp).0
    }

    /// Generalized virtual-work force $F = -\frac{1}{2} \Phi^2 \frac{d\mathcal{R}}{dg} \frac{dg}{dx}$ [N or N·m].
    pub fn force(&self, phi: f64, disp: f64) -> f64 {
        if self.direct_r.is_some() {
            return 0.0;
        }
        let g_raw = self.gap0 + self.stroke_scale * disp;
        if g_raw < self.gap_min {
            return 0.0;
        }
        let (_, dr_dg) = self.reluctance_and_dr_dg(disp);
        -0.5 * phi * phi * dr_dg * self.stroke_scale
    }

    /// Stored magnetic energy $W = \frac{1}{2} \mathcal{R} \Phi^2$ [J].
    pub fn energy(&self, phi: f64, disp: f64) -> f64 {
        0.5 * self.reluctance(disp) * phi * phi
    }
}

/// Nonlinear saturable magnetic core branch (`mag_core`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoreBranch {
    pub u: MagNode,
    pub v: MagNode,
    /// Mean magnetic path length $\ell_c$ [m].
    pub length: f64,
    /// Gross cross-sectional area $A_c$ [m²].
    pub area: f64,
    /// Stacking factor $k_{\text{stack}} \in (0, 1]$ [-].
    pub k_stack: f64,
    pub bh: BhCurve,
    pub loss_model: CoreLossModel,
    /// Causal rainflow turning-point tracker for instantaneous transient Steinmetz / Bertotti hysteresis loss.
    #[serde(default)]
    pub loss_tracker: IgseLoopTracker,
    /// Optional scalar Jiles–Atherton hysteresis model (overrides single-valued `bh` during transient).
    pub ja: Option<(JilesAthertonParams, JilesAthertonState)>,
    pub temp_c: f64,
}

impl CoreBranch {
    pub fn new(
        u: MagNode,
        v: MagNode,
        length: f64,
        area: f64,
        k_stack: f64,
        bh: BhCurve,
    ) -> Self {
        Self {
            u,
            v,
            length: length.max(1e-12),
            area: area.max(1e-18),
            k_stack: k_stack.clamp(1e-3, 1.0),
            bh,
            loss_model: CoreLossModel::None,
            loss_tracker: IgseLoopTracker::new(),
            ja: None,
            temp_c: 25.0,
        }
    }

    #[inline]
    pub fn effective_area(&self) -> f64 {
        self.k_stack * self.area
    }

    #[inline]
    pub fn volume(&self) -> f64 {
        self.k_stack * self.area * self.length
    }
}

/// Permanent magnet branch (`mag_pm`) modeled as Norton/Thevenin recoil source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PmBranch {
    pub u: MagNode,
    pub v: MagNode,
    pub length: f64,
    pub area: f64,
    pub spec: PmSpec,
    pub temp_c: f64,
}

impl PmBranch {
    pub fn reluctance(&self) -> f64 {
        let mu_rec = self.spec.mu_rec.max(1e-6);
        self.length.max(1e-12) / (MU0 * mu_rec * self.area.max(1e-18))
    }

    /// Equivalent open-circuit MMF $\mathcal{F}_{\text{pm}} = \frac{B_r(T)}{\mu_0 \mu_{\text{rec}}}\ell_m$ [A·turns].
    pub fn mmf(&self) -> f64 {
        self.spec.magnetization(self.temp_c) * self.length.max(1e-12)
    }

    /// Operating flux density $B_m = \Phi / A_m$, field $H_m = (B_m - B_r(T))/(\mu_0 \mu_{\text{rec}})$,
    /// and demagnetization check `(margin_pct, demagnetized)`.
    pub fn operating_point(&self, phi: f64) -> (f64, f64, f64, bool) {
        let bm = phi / self.area.max(1e-18);
        let br = self.spec.br(self.temp_c);
        let hm = (bm - br) / (MU0 * self.spec.mu_rec.max(1e-6));
        let (margin, demag) = self.spec.demag_margin(hm, self.temp_c);
        (bm, hm, margin, demag)
    }
}

/// Winding / MMF source branch (`mag_mmf`).
///
/// Sign convention: $\mathcal{U}_u - \mathcal{U}_v + \mathcal{F} = 0$, so positive $\mathcal{F} = N i$
/// drives positive flux $\Phi_b$ out of `v` through external reluctance back to `u`.
/// Electrical terminal law: $v_{\text{elec}} = R(T)\, i + L_{\text{end}}\frac{di}{dt} + N \frac{d\Phi_b}{dt}$.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MmfBranch {
    pub u: MagNode,
    pub v: MagNode,
    pub turns: f64,
    pub r_ref: f64,
    pub alpha_r: f64,
    pub t_ref: f64,
    pub l_end: f64,
    pub temp_c: f64,
    /// When `Some(f)`, acts as an imposed-MMF source $\mathcal{F}$ [A·turns] (ignoring electrical winding).
    pub imposed_mmf: Option<f64>,
}

impl MmfBranch {
    pub fn new_winding(u: MagNode, v: MagNode, turns: f64, r_ref: f64, l_end: f64) -> Self {
        Self {
            u,
            v,
            turns,
            r_ref: r_ref.max(0.0),
            alpha_r: 0.00393,
            t_ref: 25.0,
            l_end: l_end.max(0.0),
            temp_c: 25.0,
            imposed_mmf: None,
        }
    }

    pub fn new_imposed(u: MagNode, v: MagNode, mmf: f64) -> Self {
        Self {
            u,
            v,
            turns: 1.0,
            r_ref: 0.0,
            alpha_r: 0.0,
            t_ref: 25.0,
            l_end: 0.0,
            temp_c: 25.0,
            imposed_mmf: Some(mmf),
        }
    }

    pub fn r_at_temp(&self) -> f64 {
        let factor = (1.0 + self.alpha_r * (self.temp_c - self.t_ref)).max(0.05);
        self.r_ref * factor
    }
}

/// Ideal flux / $d\Phi/dt$ probe branch (`mag_flux_probe`): zero MMF drop $\mathcal{U}_u - \mathcal{U}_v = 0$.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FluxProbeBranch {
    pub u: MagNode,
    pub v: MagNode,
    pub area: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MagBranch {
    Reluctance(ReluctanceBranch),
    Core(CoreBranch),
    Pm(PmBranch),
    Mmf(MmfBranch),
    Probe(FluxProbeBranch),
}

/// Excitation specification for one `MmfBranch` in transient stepping.
#[derive(Clone, Copy, Debug)]
pub enum TransientMmfExcitation {
    Current(f64),
    Voltage(f64),
    ImposedMmf(f64),
}

/// AC small-signal phasor excitation for one `MmfBranch`.
#[derive(Clone, Copy, Debug)]
pub enum AcMmfExcitation {
    Current(C64),
    Voltage(C64),
    ImposedMmf(C64),
}

/// Per-branch solved output of a static or transient step.
#[derive(Clone, Debug, Default)]
pub struct BranchResult {
    pub flux: f64,
    pub dflux_dt: f64,
    pub b: f64,
    pub h: f64,
    pub mmf_drop: f64,
    pub reluctance: f64,
    pub force: f64,
    pub energy: f64,
    pub core_loss: f64,
    pub copper_loss: f64,
    pub current: f64,
    pub voltage: f64,
    pub back_emf: f64,
    pub demag_margin_pct: f64,
    pub demagnetized: bool,
}

/// Full DC / transient network solution.
#[derive(Clone, Debug, Default)]
pub struct ReluctanceSolution {
    pub node_mmf: Vec<f64>,
    pub branches: Vec<BranchResult>,
    pub total_energy: f64,
    pub total_core_loss: f64,
    pub total_copper_loss: f64,
    pub newton_iters: usize,
}

/// AC small-signal phasor solution.
#[derive(Clone, Debug, Default)]
pub struct ReluctanceAcSolution {
    pub omega: f64,
    pub node_mmf: Vec<C64>,
    pub branch_flux: Vec<C64>,
    pub winding_currents: Vec<C64>,
    pub winding_voltages: Vec<C64>,
    pub core_loss_avg: Vec<f64>,
    pub total_core_loss: f64,
}

/// Multi-port Norton/Thevenin companion interface for implicit coupling into circuit MNA.
///
/// Terminal convention at integration stage `cf`:
/// $$\mathbf{v}_{\text{elec}} = \mathbf{Z}_{\text{th}}\,\mathbf{i} + \mathbf{v}_{\text{hist}},$$
/// where $\mathbf{Z}_{\text{th}} = \text{diag}(R_k(T) + a_0 L_{\text{end},k}) + a_0 \mathbf{L}_{\text{inc}}$.
#[derive(Clone, Debug, Default)]
pub struct WindingPortCompanion {
    pub n_ports: usize,
    /// Flux linkages $\Psi_k = N_k \Phi_k$ [Wb] at current `winding_currents`.
    pub psi: Vec<f64>,
    /// Incremental inductance matrix $L_{\text{inc}, jk} = N_j \frac{\partial \Phi_j}{\partial i_k}$ [H].
    pub l_inc: Vec<Vec<f64>>,
    /// Thevenin companion matrix $\mathbf{Z}_{\text{th}}$ [$\Omega$].
    pub z_th: Vec<Vec<f64>>,
    /// Open-circuit Thevenin history/offset voltage $\mathbf{v}_{\text{hist}}$ [V].
    pub v_hist: Vec<f64>,
}

/// Tier 0 Modified Magnetic Nodal Analysis (MMNA) solver.
#[derive(Clone, Debug)]
pub struct ReluctanceNetwork {
    pub num_nodes: usize,
    pub branches: Vec<MagBranch>,
    // History states (per branch / winding)
    u_curr: Vec<f64>,
    phi_curr: Vec<f64>,
    phi_prev: Vec<f64>,
    phi_prev2: Vec<f64>,
    dphi_dt_prev: Vec<f64>,
    i_curr: Vec<f64>,
    i_prev: Vec<f64>,
    i_prev2: Vec<f64>,
    di_dt_prev: Vec<f64>,
    cache_real: SparseRealCache,
    cache_cplx: SparseComplexCache,
    epoch: u64,
}

impl ReluctanceNetwork {
    pub fn new(num_nodes: usize) -> Self {
        Self {
            num_nodes: num_nodes.max(1),
            branches: Vec::new(),
            u_curr: vec![0.0; num_nodes.max(1)],
            phi_curr: Vec::new(),
            phi_prev: Vec::new(),
            phi_prev2: Vec::new(),
            dphi_dt_prev: Vec::new(),
            i_curr: Vec::new(),
            i_prev: Vec::new(),
            i_prev2: Vec::new(),
            di_dt_prev: Vec::new(),
            cache_real: SparseRealCache::default(),
            cache_cplx: SparseComplexCache::default(),
            epoch: 1,
        }
    }

    pub fn add_branch(&mut self, branch: MagBranch) -> usize {
        let u = match &branch {
            MagBranch::Reluctance(b) => b.u,
            MagBranch::Core(b) => b.u,
            MagBranch::Pm(b) => b.u,
            MagBranch::Mmf(b) => b.u,
            MagBranch::Probe(b) => b.u,
        };
        let v = match &branch {
            MagBranch::Reluctance(b) => b.v,
            MagBranch::Core(b) => b.v,
            MagBranch::Pm(b) => b.v,
            MagBranch::Mmf(b) => b.v,
            MagBranch::Probe(b) => b.v,
        };
        let max_n = u.max(v) + 1;
        if max_n > self.num_nodes {
            self.num_nodes = max_n;
            self.u_curr.resize(max_n, 0.0);
        }
        self.branches.push(branch);
        self.phi_curr.push(0.0);
        self.phi_prev.push(0.0);
        self.phi_prev2.push(0.0);
        self.dphi_dt_prev.push(0.0);
        self.i_curr.push(0.0);
        self.i_prev.push(0.0);
        self.i_prev2.push(0.0);
        self.di_dt_prev.push(0.0);
        self.epoch += 1;
        self.branches.len() - 1
    }

    pub fn mmf_branch_indices(&self) -> Vec<usize> {
        self.branches
            .iter()
            .enumerate()
            .filter_map(|(i, b)| matches!(b, MagBranch::Mmf(_)).then_some(i))
            .collect()
    }

    /// Commits current state vectors and any Jiles–Atherton hysteresis states after an accepted time step.
    pub fn commit_step(&mut self, dt: f64, cf: Coef) {
        for b in 0..self.branches.len() {
            let dphi = cf.a0 * self.phi_curr[b]
                + cf.a1 * self.phi_prev[b]
                + cf.a2 * self.phi_prev2[b]
                + cf.b1 * self.dphi_dt_prev[b];
            self.phi_prev2[b] = self.phi_prev[b];
            self.phi_prev[b] = self.phi_curr[b];
            self.dphi_dt_prev[b] = dphi;

            let di = cf.a0 * self.i_curr[b]
                + cf.a1 * self.i_prev[b]
                + cf.a2 * self.i_prev2[b]
                + cf.b1 * self.di_dt_prev[b];
            self.i_prev2[b] = self.i_prev[b];
            self.i_prev[b] = self.i_curr[b];
            self.di_dt_prev[b] = di;

            if let MagBranch::Core(c) = &mut self.branches[b] {
                let b_val = self.phi_curr[b] / c.effective_area();
                c.loss_tracker.commit(b_val);
                if let Some((params, state)) = &mut c.ja {
                    state.step_b(params, b_val, dt);
                }
            }
        }
    }

    fn disp_for(&self, branch_disp: &[f64], b: usize) -> f64 {
        branch_disp.get(b).copied().unwrap_or(0.0)
    }

    /// Evaluates MMNA residual & Jacobian for a fixed set of winding excitations.
    ///
    /// Unknown layout:
    /// * `0 .. n_free_nodes`: node MMFs $\mathcal{U}_k$ for nodes $k \ge 1$
    /// * `n_free_nodes .. +n_flux_vars`: branch fluxes $\Phi_b$ for `Core`, `Mmf`, `Probe`
    /// * `+ .. +n_volt_vars`: currents $i_b$ for voltage-driven `Mmf` branches
    fn assemble_mmna(
        &self,
        x: &[f64],
        branch_disp: &[f64],
        mmf_mode: &[TransientMmfExcitation],
        cf: Option<Coef>,
        dt: f64,
    ) -> (Vec<f64>, Vec<(usize, usize, f64)>, Vec<usize>, Vec<Option<usize>>) {
        let n_u = self.num_nodes.saturating_sub(1);
        let mut flux_var_of: Vec<Option<usize>> = vec![None; self.branches.len()];
        let mut volt_var_of: Vec<Option<usize>> = vec![None; self.branches.len()];
        let mut flux_branches = Vec::new();
        for (b, br) in self.branches.iter().enumerate() {
            match br {
                MagBranch::Core(_) | MagBranch::Mmf(_) | MagBranch::Probe(_) => {
                    flux_var_of[b] = Some(n_u + flux_branches.len());
                    flux_branches.push(b);
                }
                _ => {}
            }
        }
        let mut n_volt = 0usize;
        let mut mmf_counter = 0usize;
        for (b, br) in self.branches.iter().enumerate() {
            if let MagBranch::Mmf(_) = br {
                if matches!(mmf_mode.get(mmf_counter), Some(TransientMmfExcitation::Voltage(_))) {
                    volt_var_of[b] = Some(n_u + flux_branches.len() + n_volt);
                    n_volt += 1;
                }
                mmf_counter += 1;
            }
        }
        let n_tot = n_u + flux_branches.len() + n_volt;
        let mut res = vec![0.0; n_tot];
        let mut trips: Vec<(usize, usize, f64)> = Vec::with_capacity(self.branches.len() * 8);

        let u_val = |node: MagNode| -> f64 {
            if node == 0 { 0.0 } else { x[node - 1] }
        };
        let row_of = |node: MagNode| -> Option<usize> {
            if node == 0 { None } else { Some(node - 1) }
        };

        let mut add_jac = |r: Option<usize>, c: Option<usize>, val: f64| {
            if let (Some(ri), Some(ci)) = (r, c) {
                trips.push((ri, ci, val));
            }
        };

        let mut mmf_idx = 0usize;
        for (b, br) in self.branches.iter().enumerate() {
            match br {
                MagBranch::Reluctance(rb) => {
                    let perm = 1.0 / rb.reluctance(self.disp_for(branch_disp, b));
                    let du = u_val(rb.u) - u_val(rb.v);
                    let phi = perm * du;
                    if let Some(ru) = row_of(rb.u) {
                        res[ru] += phi;
                    }
                    if let Some(rv) = row_of(rb.v) {
                        res[rv] -= phi;
                    }
                    add_jac(row_of(rb.u), row_of(rb.u), perm);
                    add_jac(row_of(rb.u), row_of(rb.v), -perm);
                    add_jac(row_of(rb.v), row_of(rb.u), -perm);
                    add_jac(row_of(rb.v), row_of(rb.v), perm);
                }
                MagBranch::Pm(pm) => {
                    let perm = 1.0 / pm.reluctance();
                    let f_pm = pm.mmf();
                    let du = u_val(pm.u) - u_val(pm.v);
                    let phi = perm * (du + f_pm);
                    if let Some(ru) = row_of(pm.u) {
                        res[ru] += phi;
                    }
                    if let Some(rv) = row_of(pm.v) {
                        res[rv] -= phi;
                    }
                    add_jac(row_of(pm.u), row_of(pm.u), perm);
                    add_jac(row_of(pm.u), row_of(pm.v), -perm);
                    add_jac(row_of(pm.v), row_of(pm.u), -perm);
                    add_jac(row_of(pm.v), row_of(pm.v), perm);
                }
                MagBranch::Core(cb) => {
                    let fv = flux_var_of[b].unwrap();
                    let phi = x[fv];
                    if let Some(ru) = row_of(cb.u) {
                        res[ru] += phi;
                        add_jac(Some(ru), Some(fv), 1.0);
                    }
                    if let Some(rv) = row_of(cb.v) {
                        res[rv] -= phi;
                        add_jac(Some(rv), Some(fv), -1.0);
                    }
                    let a_eff = cb.effective_area();
                    let b_val = phi / a_eff;
                    let (h_val, dh_db) = if let Some((params, state)) = &cb.ja {
                        let (_, hv, dh) = state.trial_b(params, b_val, dt);
                        (hv, dh)
                    } else {
                        (cb.bh.h_of_b(b_val), cb.bh.dh_db(b_val))
                    };
                    let du = u_val(cb.u) - u_val(cb.v);
                    res[fv] = du - cb.length * h_val;
                    add_jac(Some(fv), row_of(cb.u), 1.0);
                    add_jac(Some(fv), row_of(cb.v), -1.0);
                    add_jac(Some(fv), Some(fv), -cb.length * dh_db / a_eff);
                }
                MagBranch::Probe(pb) => {
                    let fv = flux_var_of[b].unwrap();
                    let phi = x[fv];
                    if let Some(ru) = row_of(pb.u) {
                        res[ru] += phi;
                        add_jac(Some(ru), Some(fv), 1.0);
                    }
                    if let Some(rv) = row_of(pb.v) {
                        res[rv] -= phi;
                        add_jac(Some(rv), Some(fv), -1.0);
                    }
                    let du = u_val(pb.u) - u_val(pb.v);
                    res[fv] = du;
                    add_jac(Some(fv), row_of(pb.u), 1.0);
                    add_jac(Some(fv), row_of(pb.v), -1.0);
                }
                MagBranch::Mmf(mb) => {
                    let fv = flux_var_of[b].unwrap();
                    let phi = x[fv];
                    if let Some(ru) = row_of(mb.u) {
                        res[ru] += phi;
                        add_jac(Some(ru), Some(fv), 1.0);
                    }
                    if let Some(rv) = row_of(mb.v) {
                        res[rv] -= phi;
                        add_jac(Some(rv), Some(fv), -1.0);
                    }
                    let du = u_val(mb.u) - u_val(mb.v);
                    let exc = mmf_mode.get(mmf_idx).copied().unwrap_or_else(|| {
                        if let Some(f0) = mb.imposed_mmf {
                            TransientMmfExcitation::ImposedMmf(f0)
                        } else {
                            TransientMmfExcitation::Current(0.0)
                        }
                    });
                    mmf_idx += 1;
                    match exc {
                        TransientMmfExcitation::ImposedMmf(f_val) => {
                            res[fv] = du + f_val;
                            add_jac(Some(fv), row_of(mb.u), 1.0);
                            add_jac(Some(fv), row_of(mb.v), -1.0);
                        }
                        TransientMmfExcitation::Current(i_val) => {
                            res[fv] = du + mb.turns * i_val;
                            add_jac(Some(fv), row_of(mb.u), 1.0);
                            add_jac(Some(fv), row_of(mb.v), -1.0);
                        }
                        TransientMmfExcitation::Voltage(v_val) => {
                            let vv = volt_var_of[b].unwrap();
                            let i_val = x[vv];
                            res[fv] = du + mb.turns * i_val;
                            add_jac(Some(fv), row_of(mb.u), 1.0);
                            add_jac(Some(fv), row_of(mb.v), -1.0);
                            add_jac(Some(fv), Some(vv), mb.turns);

                            let coef = cf.unwrap_or_else(|| Coef::be(1.0));
                            let r_t = mb.r_at_temp();
                            let dphi_dt = coef.a0 * phi
                                + coef.a1 * self.phi_prev[b]
                                + coef.a2 * self.phi_prev2[b]
                                + coef.b1 * self.dphi_dt_prev[b];
                            let di_dt = coef.a0 * i_val
                                + coef.a1 * self.i_prev[b]
                                + coef.a2 * self.i_prev2[b]
                                + coef.b1 * self.di_dt_prev[b];
                            res[vv] = r_t * i_val + mb.l_end * di_dt + mb.turns * dphi_dt - v_val;
                            add_jac(Some(vv), Some(vv), r_t + coef.a0 * mb.l_end);
                            add_jac(Some(vv), Some(fv), coef.a0 * mb.turns);
                        }
                    }
                }
            }
        }
        (res, trips, flux_branches, volt_var_of)
    }

    /// Solves nonlinear MMNA with damped Newton-Raphson + Armijo backtracking on $\|\mathbf{r}\|_2^2$.
    fn solve_mmna_newton(
        &mut self,
        branch_disp: &[f64],
        mmf_mode: &[TransientMmfExcitation],
        cf: Option<Coef>,
        dt: f64,
    ) -> Result<(Vec<f64>, Vec<usize>, Vec<Option<usize>>, usize), String> {
        let n_u = self.num_nodes.saturating_sub(1);
        let n_flux = self
            .branches
            .iter()
            .filter(|b| matches!(b, MagBranch::Core(_) | MagBranch::Mmf(_) | MagBranch::Probe(_)))
            .count();
        let n_volt = mmf_mode
            .iter()
            .filter(|e| matches!(e, TransientMmfExcitation::Voltage(_)))
            .count();
        let n_tot = n_u + n_flux + n_volt;
        if n_tot == 0 {
            return Ok((vec![], vec![], vec![], 0));
        }

        let mut x = vec![0.0; n_tot];
        for i in 0..n_u {
            x[i] = self.u_curr[i + 1];
        }
        let mut f_idx = 0usize;
        for (b, br) in self.branches.iter().enumerate() {
            if matches!(br, MagBranch::Core(_) | MagBranch::Mmf(_) | MagBranch::Probe(_)) {
                x[n_u + f_idx] = self.phi_curr[b];
                f_idx += 1;
            }
        }
        let mut v_idx = 0usize;
        let mut m_idx = 0usize;
        for (b, br) in self.branches.iter().enumerate() {
            if let MagBranch::Mmf(_) = br {
                if matches!(mmf_mode.get(m_idx), Some(TransientMmfExcitation::Voltage(_))) {
                    x[n_u + n_flux + v_idx] = self.i_curr[b];
                    v_idx += 1;
                }
                m_idx += 1;
            }
        }

        let mut iters = 0usize;
        let mut last_flux_branches = vec![];
        let mut last_volt_vars = vec![];
        let epoch = self.epoch + (n_volt as u64) * 1000;

        for it in 0..50 {
            iters = it + 1;
            let (res, trips, flux_branches, volt_vars) =
                self.assemble_mmna(&x, branch_disp, mmf_mode, cf, dt);
            last_flux_branches = flux_branches;
            last_volt_vars = volt_vars;

            let r_norm2: f64 = res.iter().map(|v| v * v).sum();
            let r_norm = r_norm2.sqrt();
            if r_norm <= 1e-12 {
                break;
            }

            let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
            let dx = self
                .cache_real
                .solve(n_tot, epoch, &trips, &neg_res)
                .map_err(|e| format!("reluctance network solve failed (check mag_ground / connectivity): {e}"))?;

            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..16 {
                let mut x_try = x.clone();
                for k in 0..n_tot {
                    x_try[k] += alpha * dx[k];
                }
                let (res_try, _, _, _) =
                    self.assemble_mmna(&x_try, branch_disp, mmf_mode, cf, dt);
                let r_try2: f64 = res_try.iter().map(|v| v * v).sum();
                if r_try2 < (1.0 - 1e-4 * alpha) * r_norm2 || r_try2.sqrt() <= 1e-12 {
                    x = x_try;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                for k in 0..n_tot {
                    x[k] += alpha * dx[k];
                }
            }
            let step_norm: f64 = dx.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
            if step_norm <= 1e-13 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                && r_norm <= 1e-9
            {
                break;
            }
        }

        let (final_res, _, _, _) = self.assemble_mmna(&x, branch_disp, mmf_mode, cf, dt);
        let final_norm = final_res.iter().map(|v| v * v).sum::<f64>().sqrt();
        if final_norm > 1e-6 {
            return Err(format!(
                "reluctance Newton-Raphson did not converge (residual {final_norm:.3e})"
            ));
        }
        Ok((x, last_flux_branches, last_volt_vars, iters))
    }

    fn build_solution(
        &mut self,
        x: &[f64],
        flux_branches: &[usize],
        volt_vars: &[Option<usize>],
        branch_disp: &[f64],
        mmf_mode: &[TransientMmfExcitation],
        cf: Option<Coef>,
        dt: f64,
        iters: usize,
    ) -> ReluctanceSolution {
        let mut node_mmf = vec![0.0; self.num_nodes];
        for i in 1..self.num_nodes {
            node_mmf[i] = x[i - 1];
        }
        self.u_curr = node_mmf.clone();

        let n_u = self.num_nodes.saturating_sub(1);
        let mut branch_flux = vec![0.0; self.branches.len()];
        for (k, &b) in flux_branches.iter().enumerate() {
            branch_flux[b] = x[n_u + k];
        }

        let mut results = Vec::with_capacity(self.branches.len());
        let mut total_energy = 0.0;
        let mut total_core_loss = 0.0;
        let mut total_copper_loss = 0.0;

        let disp_of = |idx: usize| branch_disp.get(idx).copied().unwrap_or(0.0);
        let mut mmf_idx = 0usize;
        for (b, br) in self.branches.iter().enumerate() {
            let disp = disp_of(b);
            let mut out = BranchResult::default();
            match br {
                MagBranch::Reluctance(rb) => {
                    let r = rb.reluctance(disp);
                    let du = node_mmf[rb.u] - node_mmf[rb.v];
                    let phi = du / r;
                    let g = rb.effective_gap(disp);
                    let f = rb.force(phi, disp);
                    let e = rb.energy(phi, disp);
                    self.phi_curr[b] = phi;
                    out.flux = phi;
                    out.mmf_drop = du;
                    out.reluctance = r;
                    out.b = phi / rb.area.max(1e-18);
                    out.h = out.b * NU0;
                    out.force = f;
                    out.energy = e;
                    let _ = g;
                    total_energy += e;
                }
                MagBranch::Pm(pm) => {
                    let r = pm.reluctance();
                    let f_pm = pm.mmf();
                    let du = node_mmf[pm.u] - node_mmf[pm.v];
                    let phi = (du + f_pm) / r;
                    let (bm, hm, margin, demag) = pm.operating_point(phi);
                    // Recoil energy above remanence zero: 0.5 * L * A * mu0*mu_rec * H^2
                    let e = 0.5 * pm.length * pm.area * MU0 * pm.spec.mu_rec * hm * hm;
                    self.phi_curr[b] = phi;
                    out.flux = phi;
                    out.mmf_drop = du;
                    out.reluctance = r;
                    out.b = bm;
                    out.h = hm;
                    out.energy = e;
                    out.demag_margin_pct = margin;
                    out.demagnetized = demag;
                    total_energy += e;
                }
                MagBranch::Core(cb) => {
                    let phi = branch_flux[b];
                    self.phi_curr[b] = phi;
                    let du = node_mmf[cb.u] - node_mmf[cb.v];
                    let a_eff = cb.effective_area();
                    let b_val = phi / a_eff;
                    let (h_val, w_dens, loss_dens) = if let Some((params, state)) = &cb.ja {
                        let (next, hv, _) = state.trial_b(params, b_val, dt);
                        // Instantaneous stored + hysteresis energy approximation: 0.5*B*H_an or coenergy
                        (hv, cb.bh.energy_density(b_val), next.inst_power_density)
                    } else {
                        let hv = cb.bh.h_of_b(b_val);
                        let wd = cb.bh.energy_density(b_val);
                        let p_fe = if dt > 0.0 {
                            let dphi_dt = if let Some(coef) = cf {
                                coef.a0 * phi
                                    + coef.a1 * self.phi_prev[b]
                                    + coef.a2 * self.phi_prev2[b]
                                    + coef.b1 * self.dphi_dt_prev[b]
                            } else {
                                (phi - self.phi_prev[b]) / dt
                            };
                            let db_dt = dphi_dt / a_eff;
                            let delta_b = cb.loss_tracker.trial_delta_b(b_val);
                            match cb.loss_model {
                                CoreLossModel::Steinmetz { ks, alpha, beta } => {
                                    super::loss::igse_instantaneous(ks, alpha, beta, db_dt, delta_b)
                                }
                                CoreLossModel::Bertotti { kh, kc, ke, alpha } => {
                                    super::loss::igse_instantaneous(kh, 1.0, alpha, db_dt, delta_b)
                                        + super::loss::bertotti_instantaneous_eddy_excess(kc, ke, db_dt)
                                }
                                CoreLossModel::None => 0.0,
                            }
                        } else {
                            0.0
                        };
                        (hv, wd, p_fe)
                    };
                    let vol = cb.volume();
                    let e = w_dens * vol;
                    let cl = loss_dens * vol;
                    out.flux = phi;
                    out.mmf_drop = du;
                    out.b = b_val;
                    out.h = h_val;
                    out.reluctance = if phi.abs() > 1e-18 {
                        du.abs() / phi.abs()
                    } else {
                        cb.length * cb.bh.dh_db(0.0) / a_eff
                    };
                    out.energy = e;
                    out.core_loss = cl;
                    total_energy += e;
                    total_core_loss += cl;
                }
                MagBranch::Probe(pb) => {
                    let phi = branch_flux[b];
                    self.phi_curr[b] = phi;
                    out.flux = phi;
                    out.b = phi / pb.area.max(1e-18);
                }
                MagBranch::Mmf(mb) => {
                    let phi = branch_flux[b];
                    self.phi_curr[b] = phi;
                    let du = node_mmf[mb.u] - node_mmf[mb.v];
                    let exc = mmf_mode.get(mmf_idx).copied().unwrap_or_else(|| {
                        if let Some(f0) = mb.imposed_mmf {
                            TransientMmfExcitation::ImposedMmf(f0)
                        } else {
                            TransientMmfExcitation::Current(0.0)
                        }
                    });
                    mmf_idx += 1;
                    let i_val = match exc {
                        TransientMmfExcitation::ImposedMmf(f0) => f0 / mb.turns.max(1e-12),
                        TransientMmfExcitation::Current(iv) => iv,
                        TransientMmfExcitation::Voltage(_) => x[volt_vars[b].unwrap()],
                    };
                    self.i_curr[b] = i_val;
                    let r_t = mb.r_at_temp();
                    let dphi_dt = if let Some(coef) = cf {
                        coef.a0 * phi
                            + coef.a1 * self.phi_prev[b]
                            + coef.a2 * self.phi_prev2[b]
                            + coef.b1 * self.dphi_dt_prev[b]
                    } else {
                        0.0
                    };
                    let di_dt = if let Some(coef) = cf {
                        coef.a0 * i_val
                            + coef.a1 * self.i_prev[b]
                            + coef.a2 * self.i_prev2[b]
                            + coef.b1 * self.di_dt_prev[b]
                    } else {
                        0.0
                    };
                    let emf = mb.turns * dphi_dt;
                    let v_term = match exc {
                        TransientMmfExcitation::Voltage(vt) => vt,
                        TransientMmfExcitation::Current(_) => r_t * i_val + mb.l_end * di_dt + emf,
                        TransientMmfExcitation::ImposedMmf(_) => 0.0,
                    };
                    let cu = if matches!(exc, TransientMmfExcitation::ImposedMmf(_)) {
                        0.0
                    } else {
                        r_t * i_val * i_val
                    };
                    let e_end = 0.5 * mb.l_end * i_val * i_val;
                    out.flux = phi;
                    out.mmf_drop = du;
                    out.current = i_val;
                    out.voltage = v_term;
                    out.back_emf = emf;
                    out.copper_loss = cu;
                    out.energy = e_end;
                    total_energy += e_end;
                    total_copper_loss += cu;
                }
            }
            if let Some(coef) = cf {
                out.dflux_dt = coef.a0 * out.flux
                    + coef.a1 * self.phi_prev[b]
                    + coef.a2 * self.phi_prev2[b]
                    + coef.b1 * self.dphi_dt_prev[b];
            }
            results.push(out);
        }

        ReluctanceSolution {
            node_mmf,
            branches: results,
            total_energy,
            total_core_loss,
            total_copper_loss,
            newton_iters: iters,
        }
    }

    /// Solves DC magnetic equilibrium for given branch displacements and MMF branch currents/imposed MMFs.
    pub fn solve_static(
        &mut self,
        branch_disp: &[f64],
        winding_currents: &[f64],
    ) -> Result<ReluctanceSolution, String> {
        let mut mmf_mode = Vec::new();
        let mut w_idx = 0usize;
        for br in &self.branches {
            if let MagBranch::Mmf(mb) = br {
                if let Some(f0) = mb.imposed_mmf {
                    mmf_mode.push(TransientMmfExcitation::ImposedMmf(f0));
                } else {
                    let i_val = winding_currents.get(w_idx).copied().unwrap_or(0.0);
                    mmf_mode.push(TransientMmfExcitation::Current(i_val));
                }
                w_idx += 1;
            }
        }
        let (x, fb, vv, iters) = self.solve_mmna_newton(branch_disp, &mmf_mode, None, 0.0)?;
        let sol = self.build_solution(&x, &fb, &vv, branch_disp, &mmf_mode, None, 0.0, iters);
        // Initialize history to static solution so subsequent transient starts smoothly
        self.phi_prev = self.phi_curr.clone();
        self.phi_prev2 = self.phi_curr.clone();
        self.dphi_dt_prev.fill(0.0);
        self.i_prev = self.i_curr.clone();
        self.i_prev2 = self.i_curr.clone();
        self.di_dt_prev.fill(0.0);
        for (b, br) in self.branches.iter_mut().enumerate() {
            if let MagBranch::Core(c) = br {
                let b_val = self.phi_curr[b] / c.effective_area();
                c.loss_tracker.reset(b_val);
            }
        }
        Ok(sol)
    }

    /// Re-evaluates the instantaneous algebraic operating point (e.g. after a temperature update to
    /// permanent magnets) without overwriting transient time-stepping history (`phi_prev`, `i_prev`,
    /// or core loss trackers).
    pub fn refresh_algebraic_preserving_history(
        &mut self,
        branch_disp: &[f64],
        winding_currents: &[f64],
    ) -> Result<ReluctanceSolution, String> {
        let mut mmf_mode = Vec::new();
        let mut w_idx = 0usize;
        for br in &self.branches {
            if let MagBranch::Mmf(mb) = br {
                if let Some(f0) = mb.imposed_mmf {
                    mmf_mode.push(TransientMmfExcitation::ImposedMmf(f0));
                } else {
                    let i_val = winding_currents.get(w_idx).copied().unwrap_or(0.0);
                    mmf_mode.push(TransientMmfExcitation::Current(i_val));
                }
                w_idx += 1;
            }
        }
        let (x, fb, vv, iters) = self.solve_mmna_newton(branch_disp, &mmf_mode, None, 0.0)?;
        Ok(self.build_solution(&x, &fb, &vv, branch_disp, &mmf_mode, None, 0.0, iters))
    }

    /// Evaluates one transient stage (TR-BDF2 / Backward Euler / BDF2) without yet committing history.
    /// Call [`ReluctanceNetwork::commit_step`] once the coupled circuit/Chrono step is accepted.
    pub fn step_transient(
        &mut self,
        cf: Coef,
        dt: f64,
        branch_disp: &[f64],
        excitations: &[TransientMmfExcitation],
    ) -> Result<ReluctanceSolution, String> {
        let (x, fb, vv, iters) = self.solve_mmna_newton(branch_disp, excitations, Some(cf), dt)?;
        Ok(self.build_solution(&x, &fb, &vv, branch_disp, excitations, Some(cf), dt, iters))
    }

    /// Evaluates the multi-port Thevenin companion matrix for implicit coupling into electrical MNA.
    ///
    /// Given trial winding currents `winding_currents`, solves the magnetic circuit at the current
    /// operating point and computes the exact incremental inductance matrix $L_{\text{inc}, jk} = N_j \frac{\partial \Phi_j}{\partial i_k}$
    /// by reusing the factored MMNA Jacobian across all ports.
    pub fn eval_companion_port(
        &mut self,
        cf: Coef,
        dt: f64,
        branch_disp: &[f64],
        winding_currents: &[f64],
    ) -> Result<WindingPortCompanion, String> {
        let mmf_branches = self.mmf_branch_indices();
        let mut mmf_mode = Vec::with_capacity(mmf_branches.len());
        let mut port_indices = Vec::new();
        for (idx, &b) in mmf_branches.iter().enumerate() {
            if let MagBranch::Mmf(mb) = &self.branches[b] {
                if let Some(f0) = mb.imposed_mmf {
                    mmf_mode.push(TransientMmfExcitation::ImposedMmf(f0));
                } else {
                    let i_val = winding_currents.get(idx).copied().unwrap_or(0.0);
                    mmf_mode.push(TransientMmfExcitation::Current(i_val));
                    port_indices.push((idx, b));
                }
            }
        }

        let (x, flux_branches, _, _) =
            self.solve_mmna_newton(branch_disp, &mmf_mode, Some(cf), dt)?;
        let n_u = self.num_nodes.saturating_sub(1);
        let (_, trips, _, _) = self.assemble_mmna(&x, branch_disp, &mmf_mode, Some(cf), dt);
        let n_tot = x.len();
        let n_ports = port_indices.len();
        if n_ports == 0 {
            return Ok(WindingPortCompanion::default());
        }

        let mut flux_row_of = vec![0usize; self.branches.len()];
        for (k, &b) in flux_branches.iter().enumerate() {
            flux_row_of[b] = n_u + k;
        }

        // Solve J * d x / d i_k = - [d res / d i_k], where d res / d i_k has +N_k at row flux_row_of[b_k]
        let rhs = Mat::<f64>::from_fn(n_tot, n_ports, |r, c| {
            let b_k = port_indices[c].1;
            let turns = match &self.branches[b_k] {
                MagBranch::Mmf(m) => m.turns,
                _ => 0.0,
            };
            if r == flux_row_of[b_k] { -turns } else { 0.0 }
        });

        let dx_di = self
            .cache_real
            .solve_multi(n_tot, self.epoch, &trips, &rhs)?;

        let mut psi = vec![0.0; n_ports];
        let mut l_inc = vec![vec![0.0; n_ports]; n_ports];
        let mut z_th = vec![vec![0.0; n_ports]; n_ports];
        let mut v_hist = vec![0.0; n_ports];

        for (j, &(idx_j, b_j)) in port_indices.iter().enumerate() {
            let mb = match &self.branches[b_j] {
                MagBranch::Mmf(m) => m,
                _ => unreachable!(),
            };
            let phi_j = x[flux_row_of[b_j]];
            self.phi_curr[b_j] = phi_j;
            let i_j = winding_currents.get(idx_j).copied().unwrap_or(0.0);
            self.i_curr[b_j] = i_j;
            psi[j] = mb.turns * phi_j;

            for (k, _) in port_indices.iter().enumerate() {
                let dphi_di = dx_di[(flux_row_of[b_j], k)];
                l_inc[j][k] = mb.turns * dphi_di;
                z_th[j][k] = cf.a0 * l_inc[j][k];
            }
            let r_t = mb.r_at_temp();
            z_th[j][j] += r_t + cf.a0 * mb.l_end;

            // Exact voltage at current i: v_op = R i + a0 L_end i + L_end h_i + N (a0 phi + h_phi)
            // Linearize around i_op: v = Z_th * i_next + (v_op - Z_th * i_op)
            let h_phi = cf.a1 * self.phi_prev[b_j]
                + cf.a2 * self.phi_prev2[b_j]
                + cf.b1 * self.dphi_dt_prev[b_j];
            let h_i = cf.a1 * self.i_prev[b_j]
                + cf.a2 * self.i_prev2[b_j]
                + cf.b1 * self.di_dt_prev[b_j];
            let v_op = r_t * i_j + mb.l_end * (cf.a0 * i_j + h_i) + mb.turns * (cf.a0 * phi_j + h_phi);
            let mut z_i = 0.0;
            for (k, &(idx_k, _)) in port_indices.iter().enumerate() {
                z_i += z_th[j][k] * winding_currents.get(idx_k).copied().unwrap_or(0.0);
            }
            v_hist[j] = v_op - z_i;
        }

        // Update node MMFs and non-flux branch fluxes so commit_step stays consistent
        self.u_curr[0] = 0.0;
        for i in 1..self.num_nodes {
            self.u_curr[i] = x[i - 1];
        }
        for (k, &b) in flux_branches.iter().enumerate() {
            self.phi_curr[b] = x[n_u + k];
        }
        for (b, br) in self.branches.iter().enumerate() {
            match br {
                MagBranch::Reluctance(rb) => {
                    let r = rb.reluctance(branch_disp.get(b).copied().unwrap_or(0.0));
                    self.phi_curr[b] = (self.u_curr[rb.u] - self.u_curr[rb.v]) / r;
                }
                MagBranch::Pm(pm) => {
                    let r = pm.reluctance();
                    self.phi_curr[b] = (self.u_curr[pm.u] - self.u_curr[pm.v] + pm.mmf()) / r;
                }
                _ => {}
            }
        }

        Ok(WindingPortCompanion {
            n_ports,
            psi,
            l_inc,
            z_th,
            v_hist,
        })
    }

    /// Computes incremental inductance matrix $L_{jk}$ [H] at DC operating point `dc_op`.
    pub fn inductance_matrix(
        &mut self,
        dc_op: &ReluctanceSolution,
        branch_disp: &[f64],
    ) -> Result<Vec<Vec<f64>>, String> {
        let mut node_mmf = dc_op.node_mmf.clone();
        if node_mmf.len() != self.num_nodes {
            node_mmf.resize(self.num_nodes, 0.0);
        }
        let mut x = vec![0.0; self.num_nodes.saturating_sub(1)];
        for i in 1..self.num_nodes {
            x[i - 1] = node_mmf[i];
        }
        let mut mmf_branches = Vec::new();
        let mut mmf_mode = Vec::new();
        for (b, br) in self.branches.iter().enumerate() {
            if matches!(br, MagBranch::Core(_) | MagBranch::Mmf(_) | MagBranch::Probe(_)) {
                x.push(dc_op.branches.get(b).map(|r| r.flux).unwrap_or(0.0));
            }
            if let MagBranch::Mmf(mb) = br {
                mmf_branches.push(b);
                if mb.imposed_mmf.is_some() {
                    mmf_mode.push(TransientMmfExcitation::ImposedMmf(0.0));
                } else {
                    mmf_mode.push(TransientMmfExcitation::Current(0.0));
                }
            }
        }
        let (_, trips, flux_branches, _) =
            self.assemble_mmna(&x, branch_disp, &mmf_mode, None, 0.0);
        let n_u = self.num_nodes.saturating_sub(1);
        let mut flux_row = vec![0usize; self.branches.len()];
        for (k, &b) in flux_branches.iter().enumerate() {
            flux_row[b] = n_u + k;
        }
        let n_tot = x.len();
        let nw = mmf_branches.len();
        if nw == 0 {
            return Ok(vec![]);
        }
        let rhs = Mat::<f64>::from_fn(n_tot, nw, |r, c| {
            let b_k = mmf_branches[c];
            let turns = match &self.branches[b_k] {
                MagBranch::Mmf(m) => m.turns,
                _ => 0.0,
            };
            if r == flux_row[b_k] { -turns } else { 0.0 }
        });
        let sol = self
            .cache_real
            .solve_multi(n_tot, self.epoch, &trips, &rhs)?;
        let mut lmat = vec![vec![0.0; nw]; nw];
        for (i, &bi) in mmf_branches.iter().enumerate() {
            let (ni, l_end) = match &self.branches[bi] {
                MagBranch::Mmf(m) => (m.turns, m.l_end),
                _ => (0.0, 0.0),
            };
            for j in 0..nw {
                lmat[i][j] = ni * sol[(flux_row[bi], j)] + if i == j { l_end } else { 0.0 };
            }
        }
        Ok(lmat)
    }

    /// Complex AC small-signal solve linearized around a DC operating point `dc_op` at angular
    /// frequency `omega` [rad/s].
    pub fn solve_ac(
        &mut self,
        omega: f64,
        dc_op: &ReluctanceSolution,
        branch_disp: &[f64],
        ac_excitations: &[AcMmfExcitation],
    ) -> Result<ReluctanceAcSolution, String> {
        let n_u = self.num_nodes.saturating_sub(1);
        let mut flux_var_of = vec![None; self.branches.len()];
        let mut volt_var_of = vec![None; self.branches.len()];
        let mut flux_branches = Vec::new();
        for (b, br) in self.branches.iter().enumerate() {
            if matches!(br, MagBranch::Core(_) | MagBranch::Mmf(_) | MagBranch::Probe(_)) {
                flux_var_of[b] = Some(n_u + flux_branches.len());
                flux_branches.push(b);
            }
        }
        let mut mmf_list = Vec::new();
        let mut n_volt = 0usize;
        let mut m_idx = 0usize;
        for (b, br) in self.branches.iter().enumerate() {
            if let MagBranch::Mmf(_) = br {
                mmf_list.push(b);
                if matches!(ac_excitations.get(m_idx), Some(AcMmfExcitation::Voltage(_))) {
                    volt_var_of[b] = Some(n_u + flux_branches.len() + n_volt);
                    n_volt += 1;
                }
                m_idx += 1;
            }
        }
        let n_tot = n_u + flux_branches.len() + n_volt;
        let row_of = |node: MagNode| -> Option<usize> {
            if node == 0 { None } else { Some(node - 1) }
        };
        let mut trips: Vec<(usize, usize, C64)> = Vec::new();
        let mut rhs = vec![C64::new(0.0, 0.0); n_tot];
        let mut add_c = |r: Option<usize>, c: Option<usize>, v: C64| {
            if let (Some(ri), Some(ci)) = (r, c) {
                trips.push((ri, ci, v));
            }
        };

        let mut mmf_i = 0usize;
        for (b, br) in self.branches.iter().enumerate() {
            match br {
                MagBranch::Reluctance(rb) => {
                    let perm = C64::new(1.0 / rb.reluctance(self.disp_for(branch_disp, b)), 0.0);
                    add_c(row_of(rb.u), row_of(rb.u), perm);
                    add_c(row_of(rb.u), row_of(rb.v), -perm);
                    add_c(row_of(rb.v), row_of(rb.u), -perm);
                    add_c(row_of(rb.v), row_of(rb.v), perm);
                }
                MagBranch::Pm(pm) => {
                    // PM Br is constant DC => zero AC source, linear recoil reluctance
                    let perm = C64::new(1.0 / pm.reluctance(), 0.0);
                    add_c(row_of(pm.u), row_of(pm.u), perm);
                    add_c(row_of(pm.u), row_of(pm.v), -perm);
                    add_c(row_of(pm.v), row_of(pm.u), -perm);
                    add_c(row_of(pm.v), row_of(pm.v), perm);
                }
                MagBranch::Core(cb) => {
                    let fv = flux_var_of[b].unwrap();
                    add_c(row_of(cb.u), Some(fv), C64::new(1.0, 0.0));
                    add_c(row_of(cb.v), Some(fv), C64::new(-1.0, 0.0));
                    let a_eff = cb.effective_area();
                    let b_dc = dc_op.branches.get(b).map(|r| r.b).unwrap_or(0.0);
                    let r_inc = cb.length * cb.bh.dh_db(b_dc) / a_eff;
                    add_c(Some(fv), row_of(cb.u), C64::new(1.0, 0.0));
                    add_c(Some(fv), row_of(cb.v), C64::new(-1.0, 0.0));
                    add_c(Some(fv), Some(fv), C64::new(-r_inc, 0.0));
                }
                MagBranch::Probe(pb) => {
                    let fv = flux_var_of[b].unwrap();
                    add_c(row_of(pb.u), Some(fv), C64::new(1.0, 0.0));
                    add_c(row_of(pb.v), Some(fv), C64::new(-1.0, 0.0));
                    add_c(Some(fv), row_of(pb.u), C64::new(1.0, 0.0));
                    add_c(Some(fv), row_of(pb.v), C64::new(-1.0, 0.0));
                }
                MagBranch::Mmf(mb) => {
                    let fv = flux_var_of[b].unwrap();
                    add_c(row_of(mb.u), Some(fv), C64::new(1.0, 0.0));
                    add_c(row_of(mb.v), Some(fv), C64::new(-1.0, 0.0));
                    add_c(Some(fv), row_of(mb.u), C64::new(1.0, 0.0));
                    add_c(Some(fv), row_of(mb.v), C64::new(-1.0, 0.0));
                    let exc = ac_excitations
                        .get(mmf_i)
                        .copied()
                        .unwrap_or(AcMmfExcitation::Current(C64::new(0.0, 0.0)));
                    mmf_i += 1;
                    match exc {
                        AcMmfExcitation::ImposedMmf(f_ac) => {
                            rhs[fv] = -f_ac;
                        }
                        AcMmfExcitation::Current(i_ac) => {
                            rhs[fv] = -i_ac * mb.turns;
                        }
                        AcMmfExcitation::Voltage(v_ac) => {
                            let vv = volt_var_of[b].unwrap();
                            add_c(Some(fv), Some(vv), C64::new(mb.turns, 0.0));
                            add_c(Some(vv), Some(vv), C64::new(mb.r_at_temp(), omega * mb.l_end));
                            add_c(Some(vv), Some(fv), C64::new(0.0, omega * mb.turns));
                            rhs[vv] = v_ac;
                        }
                    }
                }
            }
        }

        let sol = self
            .cache_cplx
            .solve(n_tot, self.epoch + (n_volt as u64) * 1000, &trips, &rhs)?;
        let mut node_mmf = vec![C64::new(0.0, 0.0); self.num_nodes];
        for i in 1..self.num_nodes {
            node_mmf[i] = sol[i - 1];
        }
        let mut branch_flux = vec![C64::new(0.0, 0.0); self.branches.len()];
        for (k, &b) in flux_branches.iter().enumerate() {
            branch_flux[b] = sol[n_u + k];
        }
        let freq_hz = omega / (2.0 * PI);
        let mut core_loss_avg = vec![0.0; self.branches.len()];
        let mut total_core_loss = 0.0;
        for (b, br) in self.branches.iter().enumerate() {
            if let MagBranch::Core(cb) = br {
                let b_pk = branch_flux[b].norm() / cb.effective_area();
                let p = cb.loss_model.eval_sinusoidal(freq_hz, b_pk) * cb.volume();
                core_loss_avg[b] = p;
                total_core_loss += p;
            }
        }
        let mut winding_currents = Vec::with_capacity(mmf_list.len());
        let mut winding_voltages = Vec::with_capacity(mmf_list.len());
        for (idx, &b) in mmf_list.iter().enumerate() {
            let mb = match &self.branches[b] {
                MagBranch::Mmf(m) => m,
                _ => unreachable!(),
            };
            let phi = branch_flux[b];
            match ac_excitations.get(idx).copied() {
                Some(AcMmfExcitation::Voltage(v_ac)) => {
                    winding_currents.push(sol[volt_var_of[b].unwrap()]);
                    winding_voltages.push(v_ac);
                }
                Some(AcMmfExcitation::Current(i_ac)) => {
                    let v = i_ac * C64::new(mb.r_at_temp(), omega * mb.l_end)
                        + C64::new(0.0, omega * mb.turns) * phi;
                    winding_currents.push(i_ac);
                    winding_voltages.push(v);
                }
                Some(AcMmfExcitation::ImposedMmf(f_ac)) => {
                    winding_currents.push(f_ac / mb.turns.max(1e-12));
                    winding_voltages.push(C64::new(0.0, omega * mb.turns) * phi);
                }
                None => {
                    winding_currents.push(C64::new(0.0, 0.0));
                    winding_voltages.push(C64::new(0.0, 0.0));
                }
            }
        }

        Ok(ReluctanceAcSolution {
            omega,
            node_mmf,
            branch_flux,
            winding_currents,
            winding_voltages,
            core_loss_avg,
            total_core_loss,
        })
    }
}
