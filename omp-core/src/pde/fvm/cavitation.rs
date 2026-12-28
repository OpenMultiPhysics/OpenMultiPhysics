//! Cavitation mass transfer for homogeneous-mixture (VOF-type) and two-fluid formulations, 2D and
//! 3D: the Schnerr–Sauer and Zwart–Gerber–Belamri models, and the vapour-fraction transport of a
//! liquid–vapour mixture on a finite-volume mesh.
//!
//! # Mixture equations
//!
//! Vapour volume fraction α, phases incompressible, mixture density ρ = α ρ_v + (1 − α) ρ_l,
//! net evaporation rate ṁ [kg/(m³·s)] (the phase mass balances, as in Schnerr & Sauer 2001; Zwart, Gerber &
//! Belamri 2004):
//!
//! ```text
//!   ∂(α ρ_v)/∂t + ∇·(α ρ_v u) = ṁ           ∇·u = ṁ (1/ρ_v − 1/ρ_l)
//! ```
//!
//! so that along a material path Dα/Dt = ṁ ρ / (ρ_l ρ_v). This module transports α in that
//! (non-conservative-in-dilatation) form, ∂α/∂t + ∇·(α u) − α ∇·u = ṁ ρ/(ρ_l ρ_v), which is exact
//! for any velocity field: with a divergence-free (one-way coupled, incompressible) flow it is the
//! conservative ∂α/∂t + ∇·(α u) = ṁ ρ/(ρ_l ρ_v); a two-way coupled pressure solver adds
//! [`MixtureCavitation::continuity_source`] to its continuity equation and uses the mixture density.
//!
//! # Mass-transfer models
//!
//! Schnerr & Sauer (2001, 4th Int. Conf. Multiphase Flow, New Orleans):
//! n_b bubbles per unit volume of liquid, α = n_b (4/3)πR³ / (1 + n_b (4/3)πR³), Rayleigh growth
//! dR/dt = √(2/3 |p_v − p| / ρ_l):
//!
//! ```text
//!   ṁ = ± C (ρ_v ρ_l / ρ) α (1 − α) (3/R) √(2/3 |p_v − p| / ρ_l),   C = C_e (p < p_v), C_c (p > p_v)
//! ```
//!
//! With this ṁ the material derivative is Dα/Dt = 3 α (1 − α) Ṙ/R exactly, the volume fraction of a
//! bubble cloud of constant n_b whose radii grow at the Rayleigh rate (the verification case).
//! Evaporation from pure liquid starts from the nucleus fraction α_nuc of radius `r_nuc`.
//!
//! Zwart, Gerber & Belamri (2004, 5th Int. Conf. Multiphase Flow, Yokohama), with the values of that
//! paper R_B = 1 μm, α_nuc = 5·10⁻⁴, F_vap = 50, F_cond = 0.01:
//!
//! ```text
//!   p ≤ p_v:  ṁ =  F_vap 3 α_nuc (1 − α) ρ_v / R_B · √(2/3 (p_v − p)/ρ_l)
//!   p > p_v:  ṁ = −F_cond 3 α ρ_v / R_B · √(2/3 (p − p_v)/ρ_l)
//! ```
//!
//! The source is linearised with a non-positive implicit part (Patankar 1980, §7.2) so that the
//! implicit transport keeps 0 ≤ α ≤ 1.

use super::linalg::{LduMatrix, LinearSolver, PBiCgStab, SolverControl};
use super::mesh::{Mesh, V3};
use super::ops::{self, Bc, ConvScheme, GradScheme, TimeScheme, Transport};

/// Liquid / vapour properties.
#[derive(Clone, Copy, Debug)]
pub struct CavFluid {
    /// liquid density [kg/m³]
    pub rho_l: f64,
    /// vapour density [kg/m³]
    pub rho_v: f64,
    /// saturation (vapour) pressure [Pa]
    pub p_v: f64,
}

/// Cavitation model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CavModel {
    /// bubble number density per liquid volume n_b [1/m³] (10¹³ in Schnerr & Sauer 2001), nucleus radius [m],
    /// evaporation and condensation coefficients (1 in the original model; a condensation coefficient below 1
    /// damps the collapse rate, an empirical choice of this implementation, default 0.2)
    SchnerrSauer { n_b: f64, r_nuc: f64, c_evap: f64, c_cond: f64 },
    /// bubble radius R_B [m], nucleation site fraction, F_vap, F_cond
    ZwartGerberBelamri { r_b: f64, alpha_nuc: f64, f_vap: f64, f_cond: f64 },
}

impl CavModel {
    pub fn schnerr_sauer() -> Self {
        CavModel::SchnerrSauer { n_b: 1e13, r_nuc: 1e-6, c_evap: 1.0, c_cond: 0.2 }
    }
    pub fn zwart_gerber_belamri() -> Self {
        CavModel::ZwartGerberBelamri { r_b: 1e-6, alpha_nuc: 5e-4, f_vap: 50.0, f_cond: 0.01 }
    }

    /// Net evaporation rate ṁ [kg/(m³·s)] at vapour fraction α and pressure p [Pa].
    pub fn rate(&self, fl: &CavFluid, alpha: f64, p: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        let dp = fl.p_v - p;
        let rdot = (2.0 / 3.0 * dp.abs() / fl.rho_l).sqrt();
        match *self {
            CavModel::SchnerrSauer { n_b, r_nuc, c_evap, c_cond } => {
                let bubble = |a: f64| {
                    if a <= 0.0 || a >= 1.0 {
                        return 0.0;
                    }
                    let r = (3.0 * a / (4.0 * std::f64::consts::PI * n_b * (1.0 - a))).cbrt();
                    let rho = a * fl.rho_v + (1.0 - a) * fl.rho_l;
                    fl.rho_v * fl.rho_l / rho * a * (1.0 - a) * 3.0 / r * rdot
                };
                if dp > 0.0 {
                    let vn = 4.0 / 3.0 * std::f64::consts::PI * r_nuc.powi(3) * n_b;
                    let a_nuc = vn / (1.0 + vn);
                    c_evap * bubble(a.max(a_nuc).min(1.0 - 1e-12))
                } else {
                    -c_cond * bubble(a)
                }
            }
            CavModel::ZwartGerberBelamri { r_b, alpha_nuc, f_vap, f_cond } => {
                if dp > 0.0 {
                    f_vap * 3.0 * alpha_nuc * (1.0 - a) * fl.rho_v / r_b * rdot
                } else {
                    -f_cond * 3.0 * a * fl.rho_v / r_b * rdot
                }
            }
        }
    }

    /// Material rate of the vapour fraction Dα/Dt = ṁ ρ/(ρ_l ρ_v) [1/s].
    pub fn alpha_rate(&self, fl: &CavFluid, alpha: f64, p: f64) -> f64 {
        let a = alpha.clamp(0.0, 1.0);
        let rho = a * fl.rho_v + (1.0 - a) * fl.rho_l;
        self.rate(fl, a, p) * rho / (fl.rho_l * fl.rho_v)
    }

    /// Linearised α source S(α) ≈ S_u + S_p α with S_p ≤ 0 about α₀ [1/s].
    pub fn linearised(&self, fl: &CavFluid, alpha0: f64, p: f64) -> (f64, f64) {
        let a0 = alpha0.clamp(0.0, 1.0);
        let s0 = self.alpha_rate(fl, a0, p);
        let h = 1e-7 + 1e-6 * a0;
        let (lo, hi) = ((a0 - h).max(0.0), (a0 + h).min(1.0));
        let ds = if hi > lo { (self.alpha_rate(fl, hi, p) - self.alpha_rate(fl, lo, p)) / (hi - lo) } else { 0.0 };
        let sp = ds.min(0.0);
        (s0 - sp * a0, sp)
    }
}

/// Vapour fraction of a cloud of n_b bubbles per liquid volume of radius R [m].
pub fn schnerr_sauer_alpha(n_b: f64, r: f64) -> f64 {
    let v = n_b * 4.0 / 3.0 * std::f64::consts::PI * r.powi(3);
    v / (1.0 + v)
}

/// Cavitation number σ = (p_ref − p_v) / (½ ρ_l U²).
pub fn cavitation_number(p_ref: f64, p_v: f64, rho_l: f64, u: f64) -> f64 {
    (p_ref - p_v) / (0.5 * rho_l * u * u).max(1e-300)
}

/// Settings for homogeneous mixture cavitation (one-way post-processing or full two-way coupled
/// variable-density/viscosity flow with dilatation and linearized barotropic compressibility).
#[derive(Clone, Debug)]
pub struct CavitationSettings {
    pub model: CavModel,
    pub fluid: CavFluid,
    /// Vapour dynamic viscosity μ_v [Pa·s] (water vapour at 20 °C: 9.7 × 10⁻⁶ Pa·s).
    pub mu_v: f64,
    /// Reference (ambient) absolute pressure added to the solver's relative static pressure [Pa].
    pub p_ref: f64,
    /// Enable full two-way coupling (mixture ρ_m, μ_m, dilatation S_m, linearized compressibility).
    /// Defaults to `false` so existing one-way workflows remain unchanged.
    pub two_way: bool,
    /// Under-relaxation factor for the vapour volume fraction update in `(0, 1]`.
    pub alpha_relax: f64,
    /// Enable implicit linearized dilatation compressibility `−∂S_m/∂p ≥ 0` in the pressure matrix.
    pub barotropic: bool,
}

impl Default for CavitationSettings {
    fn default() -> Self {
        Self {
            model: CavModel::schnerr_sauer(),
            fluid: CavFluid { rho_l: 998.0, rho_v: 0.0173, p_v: 2339.0 },
            mu_v: 9.7e-6,
            p_ref: 101_325.0,
            two_way: false,
            alpha_relax: 0.3,
            barotropic: true,
        }
    }
}

/// Vapour-fraction transport of a homogeneous liquid–vapour mixture.
pub struct MixtureCavitation {
    pub model: CavModel,
    pub fluid: CavFluid,
    /// vapour volume fraction per cell
    pub alpha: Vec<f64>,
    /// enable full two-way mixture density/viscosity/dilatation coupling in `FlowSolver`
    pub two_way: bool,
    /// vapour dynamic viscosity μ_v [Pa·s] used when `two_way` is enabled
    pub mu_v: f64,
    /// under-relaxation factor applied to α updates in `(0, 1]`
    pub alpha_relax: f64,
    /// enable implicit linearized dilatation compressibility `−∂S_m/∂p ≥ 0` in the pressure matrix
    pub barotropic: bool,
    pub scheme: ConvScheme,
    pub solver: Box<dyn LinearSolver>,
    pub ctrl: SolverControl,
}

impl MixtureCavitation {
    pub fn new(mesh: &Mesh, model: CavModel, fluid: CavFluid, alpha0: f64) -> Result<Self, String> {
        if fluid.rho_l <= 0.0 || fluid.rho_v <= 0.0 || fluid.rho_v >= fluid.rho_l {
            return Err("cavitation: need 0 < ρ_v < ρ_l".into());
        }
        Ok(MixtureCavitation {
            model,
            fluid,
            alpha: vec![alpha0.clamp(0.0, 1.0); mesh.n_cells()],
            two_way: false,
            mu_v: 9.7e-6,
            alpha_relax: 1.0,
            barotropic: false,
            scheme: ConvScheme::Upwind,
            solver: Box::new(PBiCgStab),
            ctrl: SolverControl { tol: 1e-14, rel_tol: 0.0, max_iter: 500 },
        })
    }

    /// Constructs a mixture cavitation transport model from [`CavitationSettings`].
    pub fn from_settings(mesh: &Mesh, set: &CavitationSettings, alpha0: f64) -> Result<Self, String> {
        if !(set.mu_v > 0.0) {
            return Err("cavitation: vapour viscosity mu_v must be positive".into());
        }
        if !(set.alpha_relax > 0.0 && set.alpha_relax <= 1.0) {
            return Err("cavitation: alpha_relax must be in (0, 1]".into());
        }
        let mut m = Self::new(mesh, set.model, set.fluid, alpha0)?;
        m.two_way = set.two_way;
        m.mu_v = set.mu_v;
        m.alpha_relax = set.alpha_relax;
        m.barotropic = set.barotropic;
        Ok(m)
    }

    /// One implicit Euler step Δt [s] of the α equation with the volume fluxes `flux` [m³/s] (all
    /// faces, out of the owner), cell pressures `p` [Pa] (absolute) and the α boundary conditions
    /// `bc` (one per boundary face). Returns the largest change of α.
    pub fn step(&mut self, mesh: &Mesh, flux: &[f64], p: &[f64], bc: &[Bc], dt: f64) -> Result<f64, String> {
        let nc = mesh.n_cells();
        let ni = mesh.n_internal;
        if flux.len() != mesh.n_faces() || p.len() != nc || bc.len() != mesh.n_boundary() {
            return Err("cavitation: field sizes do not match the mesh".into());
        }
        if flux.iter().any(|v| !v.is_finite()) || p.iter().any(|v| !v.is_finite()) {
            return Err("cavitation: non-finite flow fields supplied".into());
        }
        let old = self.alpha.clone();
        let (_, grad) = ops::grad_and_bvals(mesh, &old, bc, GradScheme::LeastSquares);
        let gv: Vec<V3> = grad;
        let mut a = LduMatrix::zeros(nc, ni);
        let mut b = vec![vec![0.0; nc]];
        let t = Transport { flux: Some(flux), gamma: None, scheme: self.scheme, bounded: true, nonorth: false };
        ops::assemble_transport(mesh, &t, &[&old], &[&gv], &[bc], &mut a, &mut b);
        ops::add_ddt(mesh, dt, TimeScheme::Euler, &[&old], None, &mut a, &mut b);
        for c in 0..nc {
            let (su, sp) = self.model.linearised(&self.fluid, old[c], p[c]);
            let v = mesh.cell_volume[c];
            a.diag[c] -= sp * v;
            b[0][c] += su * v;
        }
        let mut next = old.clone();
        self.solver.solve(&a, &mesh.owner[..ni], &mesh.neighbour, &b[0], &mut next, &self.ctrl);
        if next.iter().any(|v| !v.is_finite()) {
            return Err("cavitation: vapour fraction is not finite".into());
        }
        let mut dmax = 0.0f64;
        let relax = self.alpha_relax.clamp(1e-3, 1.0);
        for c in 0..nc {
            let target = next[c].clamp(0.0, 1.0);
            let updated = if relax < 1.0 { (old[c] + relax * (target - old[c])).clamp(0.0, 1.0) } else { target };
            dmax = dmax.max((target - old[c]).abs());
            next[c] = updated;
        }
        self.alpha = next;
        Ok(dmax)
    }

    /// Mixture density per cell [kg/m³].
    pub fn mixture_density(&self) -> Vec<f64> {
        self.alpha.iter().map(|a| a * self.fluid.rho_v + (1.0 - a) * self.fluid.rho_l).collect()
    }

    /// Mixture dynamic viscosity per cell `μ_m = (1 − α) μ_l + α μ_v` [Pa·s].
    pub fn mixture_viscosity(&self, mu_l: f64) -> Vec<f64> {
        self.alpha.iter().map(|a| a * self.mu_v + (1.0 - a) * mu_l).collect()
    }

    /// Net evaporation rate per cell [kg/(m³·s)].
    pub fn mass_rate(&self, p: &[f64]) -> Vec<f64> {
        self.alpha
            .iter()
            .zip(p)
            .map(|(a, pc)| if a.is_finite() && pc.is_finite() { self.model.rate(&self.fluid, *a, *pc) } else { 0.0 })
            .collect()
    }

    /// Dilatation ∇·u = ṁ (1/ρ_v − 1/ρ_l) per cell [1/s] for the continuity equation of a two-way
    /// coupled mixture solver (multiply by V for the volume source [m³/s]).
    pub fn continuity_source(&self, p: &[f64]) -> Vec<f64> {
        let k = 1.0 / self.fluid.rho_v - 1.0 / self.fluid.rho_l;
        self.mass_rate(p).iter().map(|m| m * k).collect()
    }

    /// Linearized dilatation `(S_m, −∂S_m/∂p)` per cell with `S_m` in [1/s] and
    /// `−∂S_m/∂p ≥ 0` in [1/(Pa·s)] for implicit pressure-correction stabilization
    /// (prevents stiff oscillation across `p_v` and enables choked cavitation plateaus).
    pub fn continuity_source_linearized(&self, p: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let k = 1.0 / self.fluid.rho_v - 1.0 / self.fluid.rho_l;
        let n = self.alpha.len().min(p.len());
        let mut s0 = vec![0.0; n];
        let mut neg_dsdp = vec![0.0; n];
        for c in 0..n {
            let a = self.alpha[c];
            let pc = p[c];
            if !a.is_finite() || !pc.is_finite() {
                continue;
            }
            s0[c] = self.model.rate(&self.fluid, a, pc) * k;
            let h = (1e-3 * (self.fluid.p_v - pc).abs()).max(10.0);
            let s_hi = self.model.rate(&self.fluid, a, pc + h) * k;
            let s_lo = self.model.rate(&self.fluid, a, pc - h) * k;
            neg_dsdp[c] = (-(s_hi - s_lo) / (2.0 * h)).max(0.0);
        }
        (s0, neg_dsdp)
    }

    /// Vapour volume Σ α V [m³].
    pub fn vapour_volume(&self, mesh: &Mesh) -> f64 {
        self.alpha.iter().zip(&mesh.cell_volume).map(|(a, v)| a * v).sum()
    }
}

// ------------------------------------------------------------------------------------------------
// fvm_flow_2d option: one-way cavitation on the flow solution
// ------------------------------------------------------------------------------------------------

/// Cavitation models selectable on `fvm_flow_2d`.
pub const FLOW2D_MODELS: &[&str] = &["None", "Schnerr-Sauer", "Zwart-Gerber-Belamri"];
const CAV_ON: &[&str] = &["Schnerr-Sauer", "Zwart-Gerber-Belamri"];
const CAV_SS: &[&str] = &["Schnerr-Sauer"];

/// Attributes of the cavitation option of `fvm_flow_2d` (group `g`).
pub fn flow2d_params(g: &'static str) -> Vec<crate::library::ParamDef> {
    use crate::library::{boolean, choice, int, num};
    vec![
        choice("cavitation", "Cavitation (mixture model)", g, FLOW2D_MODELS, "None").help(
            "Vapour volume fraction of a homogeneous liquid-vapour mixture transported with the flow field, with the Schnerr-Sauer or \
             Zwart-Gerber-Belamri mass transfer driven by the local absolute pressure (reference pressure + flow pressure) against the vapour \
             pressure. One-way by default (post-hoc transport); enable 'Two-way cavitation dilatation' to feed ∇·u = ṁ(1/ρ_v − 1/ρ_l) back \
             into the pressure-correction continuity equation.",
        ),
        boolean("cav_feedback", "Two-way coupled cavitation (ρ_m, μ_m, dilatation)", g, false)
            .when("cavitation", CAV_ON)
            .help("Couples mixture density ρ_m, mixture viscosity μ_m, mass-transfer dilatation ∇·u = ṁ(1/ρ_v − 1/ρ_l), and linearized cavitation compressibility back into momentum and pressure correction (captures Venturi/orifice choking with pressure boundaries)."),
        num("p_ref_abs", "Reference (ambient) pressure", g, "Pa", 101_325.0).when("cavitation", CAV_ON).help("Added to the flow pressure (which is relative to the outlet pressure attribute) to give the absolute pressure."),
        num("p_vap", "Vapour pressure p_v", g, "Pa", 2339.0).when("cavitation", CAV_ON).help("Water at 20 °C: 2339 Pa."),
        num("rho_vap", "Vapour density ρ_v", g, "kg/m³", 0.0173).when("cavitation", CAV_ON),
        num("mu_vap", "Vapour dynamic viscosity μ_v", g, "Pa·s", 9.7e-6).when("cavitation", CAV_ON).help("Water vapour at 20 °C: 9.7e-6 Pa·s. Used in mixture viscosity when two-way coupling is enabled."),
        num("cav_alpha_relax", "Vapour fraction under-relaxation", g, "-", 0.3).when("cavitation", CAV_ON).help("Under-relaxation factor in (0, 1] for two-way coupled cavitation α updates."),
        num("cav_nb", "Bubble number density n_b", g, "1/m³", 1e13).when("cavitation", CAV_SS).help("Bubbles per unit liquid volume (Schnerr-Sauer default 10¹³)."),
        num("cav_rb", "Nucleus / bubble radius", g, "m", 1e-6).when("cavitation", CAV_ON),
        int("cav_steps", "Vapour transport steps", g, 400).when("cavitation", CAV_ON).help(
            "Implicit pseudo-time steps of the vapour transport over four flow-through times of the domain (more steps: smaller time step).",
        ),
    ]
}

fn flow2d_model(p: &crate::assemble::P) -> Result<Option<(CavModel, CavFluid)>, String> {
    let m = p.choice("cavitation");
    let ix = FLOW2D_MODELS.iter().position(|x| *x == m.as_str()).unwrap_or(0);
    if ix == 0 {
        return Ok(None);
    }
    let rb = p.num("cav_rb")?;
    let model = if ix == 1 {
        CavModel::SchnerrSauer { n_b: p.num("cav_nb")?, r_nuc: rb, c_evap: 1.0, c_cond: 0.2 }
    } else {
        CavModel::ZwartGerberBelamri { r_b: rb, alpha_nuc: 5e-4, f_vap: 50.0, f_cond: 0.01 }
    };
    Ok(Some((model, CavFluid { rho_l: p.num("rho")?, rho_v: p.num("rho_vap")?, p_v: p.num("p_vap")? })))
}

/// Model checks of the cavitation option.
pub fn flow2d_validate(p: &crate::assemble::P, c: &crate::model::Component, out: &mut Vec<crate::validate::Issue>) {
    let err = |out: &mut Vec<crate::validate::Issue>, msg: String| {
        out.push(crate::validate::Issue { error: true, comp: Some(c.id), conn: None, msg })
    };
    match flow2d_model(p) {
        Ok(None) => {}
        Ok(Some((m, fl))) => {
            if !(fl.rho_v > 0.0 && fl.rho_v < fl.rho_l) {
                err(out, "cavitation: the vapour density must be positive and below the liquid density".into());
            }
            if !(fl.p_v > 0.0) {
                err(out, "cavitation: the vapour pressure must be positive".into());
            }
            let ok = match m {
                CavModel::SchnerrSauer { n_b, r_nuc, .. } => n_b > 0.0 && r_nuc > 0.0,
                CavModel::ZwartGerberBelamri { r_b, .. } => r_b > 0.0,
            };
            if !ok {
                err(out, "cavitation: the bubble number density and radius must be positive".into());
            }
            if p.int("cav_steps").unwrap_or(0) < 1 {
                err(out, "cavitation: at least one vapour transport step".into());
            }
            if !(p.num("mu_vap").unwrap_or(9.7e-6) > 0.0) {
                err(out, "cavitation: the vapour viscosity must be positive".into());
            }
            let rel = p.num("cav_alpha_relax").unwrap_or(0.3);
            if !(rel > 0.0 && rel <= 1.0) {
                err(out, "cavitation: the vapour fraction under-relaxation must be in (0, 1]".into());
            }
        }
        Err(e) => err(out, e),
    }
}

/// Attaches two-way cavitation mixture transport (`ρ_m`, `μ_m`, dilatation, and linearized
/// compressibility) onto `sv` when `cavitation != None` and `cav_feedback == true`.
pub fn flow2d_init(p: &crate::assemble::P, sv: &mut super::solver::FlowSolver) -> Result<(), String> {
    if !p.boolean("cav_feedback") {
        return Ok(());
    }
    let Some((model, fl)) = flow2d_model(p)? else {
        return Ok(());
    };
    let set = CavitationSettings {
        model,
        fluid: fl,
        mu_v: p.num("mu_vap").unwrap_or(9.7e-6),
        p_ref: p.num("p_ref_abs")?,
        two_way: true,
        alpha_relax: p.num("cav_alpha_relax").unwrap_or(0.3),
        barotropic: true,
    };
    sv.enable_cavitation_two_way(&set)?;
    Ok(())
}

/// Cavitation post-processing (or two-way live metrics) of `fvm_flow_2d`. Does nothing when off.
pub fn flow2d_post(
    p: &crate::assemble::P,
    sv: &super::solver::FlowSolver,
    res: &mut crate::run::CaseResult,
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let Some((model, fl)) = flow2d_model(p)? else {
        return Ok(());
    };
    let name = p.comp.name.clone();
    let mesh = &sv.mesh;
    let ni = mesh.n_internal;
    let p_ref = p.num("p_ref_abs")?;
    let p_abs: Vec<f64> = sv.pressure().iter().map(|v| v + p_ref).collect();
    let (vol, amax, change, two_way) = if let Some((cav, _)) = sv.cavitation.as_ref() {
        (cav.vapour_volume(mesh), cav.alpha.iter().copied().fold(0.0, f64::max), 0.0, true)
    } else {
        // inflow faces carry pure liquid, others zero gradient
        let bc: Vec<Bc> = (0..mesh.n_boundary())
            .map(|i| if sv.f.phi[ni + i] < 0.0 { Bc::Value(0.0) } else { Bc::Gradient(0.0) })
            .collect();
        // flow-through time: domain size / largest cell speed
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for x in &mesh.points {
            for k in 0..2 {
                lo[k] = lo[k].min(x[k]);
                hi[k] = hi[k].max(x[k]);
            }
        }
        let size = (hi[0] - lo[0]).max(hi[1] - lo[1]);
        let umax = sv.speed().iter().copied().fold(0.0, f64::max).max(1e-12);
        let steps = p.int("cav_steps")?.max(1) as usize;
        let dt = 4.0 * size / umax / steps as f64;
        let mut m = MixtureCavitation::new(mesh, model, fl, 0.0)?;
        let mut change = 0.0;
        for _ in 0..steps {
            change = m.step(mesh, &sv.f.phi, &p_abs, &bc, dt)?;
        }
        (m.vapour_volume(mesh), m.alpha.iter().copied().fold(0.0, f64::max), change, false)
    };
    let pmin = p_abs.iter().copied().fold(f64::INFINITY, f64::min);
    let u_in: f64 = p.num("u_in").unwrap_or(0.0).abs();
    let push = |res: &mut crate::run::CaseResult, n: &str, v: f64, u: &str| {
        res.metrics.push((name.clone(), n.to_string(), v, u.to_string()))
    };
    push(res, "vapour volume (cavitation)", vol, "m³");
    push(res, "max vapour fraction (cavitation)", amax, "-");
    push(res, "minimum absolute pressure", pmin, "Pa");
    if two_way
        && let Some((cav, _)) = sv.cavitation.as_ref()
    {
        let rho_min = cav.mixture_density().into_iter().fold(f64::INFINITY, f64::min);
        push(res, "minimum mixture density (cavitation)", rho_min, "kg/m³");
    }
    if u_in > 0.0 {
        let sigma = (p_ref + p.num("p_out").unwrap_or(0.0) - fl.p_v) / (0.5 * fl.rho_l * u_in * u_in);
        push(res, "cavitation number σ (outlet, inlet velocity)", sigma, "-");
    }
    log(format!(
        "{name}: cavitation ({}, {}) — vapour volume {vol:.4e} m³, max α_v {amax:.4}, p_min {pmin:.1} Pa (p_v {} Pa){}",
        p.choice("cavitation"),
        if two_way { "two-way (ρ_m, μ_m, dilatation)" } else { "one-way" },
        fl.p_v,
        if two_way { String::new() } else { format!(", last change of α {change:.1e}") }
    ));
    if !two_way && amax > 0.1 {
        log(format!(
            "{name}: warning: vapour fraction above 0.1 — enable 'Two-way cavitation dilatation' so vapour expansion feeds back into the flow"
        ));
    }
    Ok(())
}
