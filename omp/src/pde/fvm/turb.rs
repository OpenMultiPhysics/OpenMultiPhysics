//! Turbulence models beyond the baseline k-ω SST of [`super::sst`]: model options, the per-cell closure
//! functions, and the transport-equation solvers that [`super::solver`] dispatches to.
//!
//! * **GEKO** (generalised k-ω; Menter & Matyushenko 2025, "Generalized k−ω (GEKO) two-equation
//!   turbulence model", AIAA J. 63(11):4590–4606; Menter, Matyushenko & Lechner 2020, NNFM 142).
//!   k and ω equations with the free coefficients C_SEP (separation), C_NW (near-wall, non-equilibrium),
//!   C_MIX (free shear layers) and C_JET (jets), realisability limiter ν_t = k / max(ω, S/C_Realize),
//!   wall blending F_blend = tanh[(C_Fb ℓ_T / y)⁴], σ_ω = σ̃_ω [1 + (C_SEP − 1) F_blend],
//!   C_ω1 = (C_ω2 − κ² √C_μ / σ_ω)/C_μ (log-layer consistency for any C_SEP).
//! * **SSG/LRR-ω** Reynolds-stress model (Eisfeld & Brodersen 2005; Cécora, Radespiel, Eisfeld & Probst
//!   2015, AIAA J. 53(3):739–755; NASA Turbulence Modeling Resource "SSG/LRR-RSM-w2012-SD"): six stress
//!   equations with the SSG pressure–strain model away from walls blended by Menter's F1 into the LRR
//!   model near walls, ε = C_μ k ω, simple gradient diffusion (μ + D/C_μ μ_t), Menter's ω equation.
//! * **γ transition** (Menter, Smirnov, Liu & Avancha 2015, "A one-equation local correlation-based
//!   transition model", Flow Turb. Combust. 95:583–619): intermittency γ with onset from the local
//!   correlation Re_θc(Tu_L, λ_θL); couples to the k equation by γ P_k, max(γ, 0.1) D_k and the onset
//!   production limiter P_k^lim, and to SST's F1 by F1 = max(F1, F3).
//! * **DDES-shielded stress blending** (the stress-blending form of Menter 2018, "Stress-blended eddy
//!   simulation (SBES) — a new paradigm in hybrid RANS-LES modeling", NNFM 137:27–37) for transient
//!   (PISO) runs: ν_t = f_s ν_t,RANS + (1 − f_s) ν_t,LES with the shielding function f_s of DDES (Spalart et al. 2006,
//!   Theor. Comput. Fluid Dyn. 20:181; k-ω form and constants C_d1 = 20, C_d2 = 3 of Gritskevich, Garbaruk,
//!   Schütze & Menter 2012, Flow Turb. Combust. 88:431), and the DDES length scale in the k destruction
//!   blended by 1 − f_s, so the RANS k decays in the LES region. LES subgrid models WALE (Nicoud &
//!   Ducros 1999, Flow Turb. Combust. 62:183, C_w = 0.325) or Smagorinsky (1963, C_s = 0.1).

use super::linalg::{residual_parts, LduMatrix, LinearSolver};
use super::mesh::{dot, norm, scale, sub, Mesh, V3};
use super::ops::{self, Bc, Transport};
use super::solver::{Aux, Ddt, Fields, Levels, Settings, Turbulence, WallTreatment};
use super::sst;

// ------------------------------------------------------------------------------------------------
// options
// ------------------------------------------------------------------------------------------------

/// Free coefficients of GEKO (Menter & Matyushenko 2025). The defaults are C_SEP 1.75, C_NW 0.5, C_JET 0.9;
/// C_MIX 0.3, the C_SEP-coupled default at C_SEP = 1.75 rounded to a fixed value (see below).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GekoCoeffs {
    /// separation: larger values give earlier separation in adverse pressure gradients (0.7 … 2.5)
    pub c_sep: f64,
    /// near-wall / non-equilibrium: larger values raise wall shear and heat transfer (−2 … 2)
    pub c_nw: f64,
    /// free shear layer spreading (−0.5 … 1). Default 0.3, the value the C_SEP-coupled default takes at
    /// C_SEP = 1.75; it is held fixed here, so raise it together with C_SEP to keep the mixing-layer spreading.
    pub c_mix: f64,
    /// jet sub-model of C_MIX (0 … 1): larger values reduce jet spreading, mixing layers unchanged
    pub c_jet: f64,
}

impl Default for GekoCoeffs {
    fn default() -> Self {
        GekoCoeffs { c_sep: 1.75, c_nw: 0.5, c_mix: 0.3, c_jet: 0.9 }
    }
}


/// Laminar–turbulent transition model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transition {
    /// fully turbulent
    None,
    /// one-equation γ model (Menter et al. 2015)
    Gamma,
}

/// Hybrid RANS–LES formulation (transient runs only; steady runs are always RANS).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hybrid {
    Rans,
    /// stress blending of the RANS and subgrid viscosities with DDES shielding
    Ddes,
}

/// Subgrid-scale model of the LES region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sgs {
    Wale,
    Smagorinsky,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TurbOptions {
    pub geko: GekoCoeffs,
    pub transition: Transition,
    pub hybrid: Hybrid,
    pub sgs: Sgs,
    /// WALE constant C_w
    pub c_wale: f64,
    /// Smagorinsky constant C_s
    pub c_smag: f64,
}

impl Default for TurbOptions {
    fn default() -> Self {
        TurbOptions { geko: GekoCoeffs::default(), transition: Transition::None, hybrid: Hybrid::Rans, sgs: Sgs::Wale, c_wale: 0.325, c_smag: 0.1 }
    }
}

// ------------------------------------------------------------------------------------------------
// GEKO closure
// ------------------------------------------------------------------------------------------------

/// Closure constants of GEKO (see the module documentation for the source).
pub mod geko {
    pub const C_MU: f64 = 0.09;
    pub const C_W2: f64 = 0.083;
    pub const SIGMA_K: f64 = 1.0;
    pub const SIGMA_W: f64 = 1.17;
    pub const C_REALIZE: f64 = 0.577_350_269_189_625_8;
    pub const KAPPA: f64 = 0.41;
    pub const C_FB_TURB: f64 = 2.0;
    pub const C_FB_LAM: f64 = 1.0;
    pub const A_PLUS: f64 = 15.0;
    pub const C_C1: f64 = 1.7;
    pub const C_C2: f64 = 1.4;
    pub const C_PK_LIM: f64 = 10.0;
}

/// GEKO coefficients of one cell.
#[derive(Clone, Copy, Debug)]
pub struct GekoCell {
    /// eddy viscosity k / max(ω, S/C_Realize) [m²/s]
    pub nut: f64,
    /// 1/σ_k, 1/σ_ω (multipliers of ν_t in the diffusivities)
    pub inv_sig_k: f64,
    pub inv_sig_w: f64,
    /// C_ω1 (ω production per unit S²-equivalent G/ν_t)
    pub c_w1: f64,
    /// ω destruction coefficient C_ω2 F_MIX
    pub beta: f64,
    /// near-wall function multiplying the cross-diffusion term
    pub f_nw: f64,
    /// cross diffusion CD = (2/σ_ω) ∇k·∇ω / ω [1/s²]
    pub cd: f64,
    /// wall blending F_blend
    pub f_blend: f64,
}

/// GEKO functions of one cell: `kdw` = ∇k·∇ω, `s` and `om` the strain-rate and vorticity magnitudes.
#[allow(clippy::too_many_arguments)]
pub fn geko_cell(c: &GekoCoeffs, k: f64, w: f64, y: f64, nu: f64, s: f64, om: f64, kdw: f64) -> GekoCell {
    use geko::*;
    let k = k.max(0.0);
    let w = w.max(1e-300);
    let kt = k.max(C_FB_LAM * nu * w);
    let lt = kt.sqrt() / (C_MU * w);
    let f_blend = if y.is_finite() && y > 0.0 { (C_FB_TURB * lt / y).powi(4).tanh() } else { 0.0 };
    let csep = c.c_sep;
    let sig_k = (SIGMA_K * (1.0 + 0.25 * (csep - 1.0) * f_blend)).max(1e-6);
    let sig_w = (SIGMA_W * (1.0 + (csep - 1.0) * f_blend)).max(1e-6);
    let c_w1 = (C_W2 - KAPPA * KAPPA * C_MU.sqrt() / sig_w) / C_MU;
    let y_tilde = (k / w) / nu / KAPPA;
    let f_d = 1.0 / (1.0 + (y_tilde / A_PLUS).powi(2));
    let psi = 0.2454 * csep.powf(-0.803) * (csep - 1.0) * f_blend;
    let f_sep = 1.0 + f_d * psi;
    let soo = s.min(om).min(w) / (0.3 * w);
    let x_jet = 4.0 * ((soo - 0.9) / 0.15 - 0.5);
    let f_jet = 0.5 * (1.0 + x_jet.tanh());
    let f_mix = f_sep + (c.c_mix + 0.13 * c.c_jet * (f_jet - 1.0)) * (1.0 - f_blend);
    let cd = 2.0 / sig_w * kdw / w;
    // near-wall function of the cross-diffusion term: 1 where CD > 0, C_NW − (C_c1 + C_c2 C_NW) f_D otherwise
    let f_nw = if cd > 0.0 { 1.0 } else { c.c_nw - (C_C1 + C_C2 * c.c_nw) * f_d };
    GekoCell { nut: k / w.max(s / C_REALIZE), inv_sig_k: 1.0 / sig_k, inv_sig_w: 1.0 / sig_w, c_w1, beta: C_W2 * f_mix, f_nw, cd, f_blend }
}

/// ω destruction coefficient of GEKO at the wall (F_blend = 1, f_D = 1): C_ω2 (1 + ψ).
pub fn geko_beta_wall(c: &GekoCoeffs) -> f64 {
    geko::C_W2 * (1.0 + 0.2454 * c.c_sep.powf(-0.803) * (c.c_sep - 1.0))
}

// ------------------------------------------------------------------------------------------------
// γ transition closure
// ------------------------------------------------------------------------------------------------

pub mod gamma {
    pub const F_LENGTH: f64 = 100.0;
    pub const C_A2: f64 = 0.06;
    pub const C_E2: f64 = 50.0;
    pub const SIGMA: f64 = 1.0;
    pub const C_TU1: f64 = 100.0;
    pub const C_TU2: f64 = 1000.0;
    pub const C_TU3: f64 = 1.0;
    pub const C_PG1: f64 = 14.68;
    pub const C_PG1_LIM: f64 = 1.5;
    pub const C_PG2: f64 = -7.34;
    pub const C_PG3: f64 = 0.0;
    pub const C_PG2_LIM: f64 = 3.0;
    pub const RE_THC_LIM: f64 = 1100.0;
    pub const C_K: f64 = 1.0;
    pub const C_SEP: f64 = 1.0;
}

/// Pressure-gradient function F_PG(λ_θL) of the onset correlation.
pub fn gamma_fpg(lam: f64) -> f64 {
    use gamma::*;
    let f = if lam >= 0.0 { (1.0 + C_PG1 * lam).min(C_PG1_LIM) } else { (1.0 + C_PG2 * lam + C_PG3 * (lam + 0.0681).min(0.0)).min(C_PG2_LIM) };
    f.max(0.0)
}

/// Critical momentum-thickness Reynolds number Re_θc = C_TU1 + C_TU2 exp(−C_TU3 Tu_L F_PG).
pub fn gamma_re_theta_c(tu_l: f64, lam: f64) -> f64 {
    use gamma::*;
    C_TU1 + C_TU2 * (-C_TU3 * tu_l * gamma_fpg(lam)).exp()
}

/// Local onset quantities of one cell.
#[derive(Clone, Copy, Debug)]
pub struct GammaCell {
    pub f_onset: f64,
    pub f_turb: f64,
    /// production limiter onset function F_on^lim
    pub f_on_lim: f64,
}

/// Onset functions: wall distance `y` [m], strain-rate magnitude `s` [1/s], `dvdy` the wall-normal
/// derivative of the wall-normal velocity [1/s] (pressure-gradient indicator λ_θL).
pub fn gamma_cell(k: f64, w: f64, y: f64, nu: f64, s: f64, dvdy: f64) -> GammaCell {
    let k = k.max(0.0);
    let w = w.max(1e-300);
    if !y.is_finite() {
        return GammaCell { f_onset: 0.0, f_turb: 0.0, f_on_lim: 0.0 };
    }
    let re_v = y * y * s / nu;
    let r_t = k / (nu * w);
    let tu_l = (100.0 * (2.0 * k / 3.0).sqrt() / (w * y)).min(100.0);
    let lam = (-7.57e-3 * dvdy * y * y / nu + 0.0128).clamp(-1.0, 1.0);
    let re_thc = gamma_re_theta_c(tu_l, lam);
    let f1 = re_v / (2.2 * re_thc);
    let f2 = f1.min(2.0);
    let f3 = (1.0 - (r_t / 3.5).powi(3)).max(0.0);
    let f_onset = (f2 - f3).max(0.0);
    let f_turb = (-(r_t / 2.0).powi(4)).exp();
    let f_on_lim = (re_v / (2.2 * gamma::RE_THC_LIM) - 1.0).clamp(0.0, 3.0);
    GammaCell { f_onset, f_turb, f_on_lim }
}

// ------------------------------------------------------------------------------------------------
// DDES shielding and subgrid models
// ------------------------------------------------------------------------------------------------

/// DDES shielding of the RANS boundary layer, f_s = 1 − f_d = tanh[(C_d1 r_d)^C_d2] with
/// r_d = (ν_t + ν) / (κ² y² √((S² + Ω²)/2)): 1 in attached boundary layers (RANS), 0 away from walls (LES).
pub fn ddes_shield(nut: f64, nu: f64, y: f64, s2: f64, om2: f64) -> f64 {
    if !y.is_finite() {
        return 0.0;
    }
    let den = sst::KAPPA * sst::KAPPA * y * y * (0.5 * (s2 + om2)).sqrt().max(1e-10);
    let rd = (nut.max(0.0) + nu) / den.max(1e-300);
    (20.0 * rd).powi(3).tanh()
}

/// WALE subgrid viscosity (Nicoud & Ducros 1999) from the velocity gradient g[i][j] = ∂u_i/∂x_j.
pub fn wale_nut(g: &[[f64; 3]; 3], delta: f64, cw: f64) -> f64 {
    let mut g2 = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            g2[i][j] = (0..3).map(|k| g[i][k] * g[k][j]).sum::<f64>();
        }
    }
    let tr = g2[0][0] + g2[1][1] + g2[2][2];
    let (mut sdsd, mut ss) = (0.0, 0.0);
    for i in 0..3 {
        for j in 0..3 {
            let sd = 0.5 * (g2[i][j] + g2[j][i]) - if i == j { tr / 3.0 } else { 0.0 };
            sdsd += sd * sd;
            let s = 0.5 * (g[i][j] + g[j][i]);
            ss += s * s;
        }
    }
    let den = ss.powf(2.5) + sdsd.powf(1.25);
    if den <= 1e-300 { 0.0 } else { (cw * delta).powi(2) * sdsd.powf(1.5) / den }
}

/// Smagorinsky subgrid viscosity (C_s Δ)² √(2 S_ij S_ij).
pub fn smagorinsky_nut(s2: f64, delta: f64, cs: f64) -> f64 {
    (cs * delta).powi(2) * s2.max(0.0).sqrt()
}

/// Cell sizes for the hybrid model: (Δ_max = largest bounding-box extent, Δ_vol = V^(1/3) in 3D,
/// √A in 2D) [m].
pub fn cell_deltas(mesh: &Mesh) -> (Vec<f64>, Vec<f64>) {
    let nc = mesh.n_cells();
    let mut dmax = vec![0.0; nc];
    let mut dvol = vec![0.0; nc];
    for c in 0..nc {
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        for &n in &mesh.cell_nodes[c] {
            for a in 0..3 {
                lo[a] = lo[a].min(mesh.points[n][a]);
                hi[a] = hi[a].max(mesh.points[n][a]);
            }
        }
        dmax[c] = (0..mesh.dim).map(|a| hi[a] - lo[a]).fold(0.0, f64::max);
        dvol[c] = if mesh.dim == 2 { (mesh.cell_volume[c] / mesh.depth.max(1e-300)).sqrt() } else { mesh.cell_volume[c].cbrt() };
    }
    (dmax, dvol)
}

// ------------------------------------------------------------------------------------------------
// SSG/LRR-ω closure
// ------------------------------------------------------------------------------------------------

/// Stress component order: xx, yy, zz, xy, xz, yz.
pub const RIJ: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

/// Coefficients of SSG/LRR-ω (NASA TMR, C2_LRR = 0.52).
#[derive(Clone, Copy, Debug)]
pub struct RsmCoeffs {
    pub alpha_w: f64,
    pub beta_w: f64,
    pub sigma_w: f64,
    pub sigma_d: f64,
    pub c1: f64,
    pub c1s: f64,
    pub c2: f64,
    pub c3: f64,
    pub c3s: f64,
    pub c4: f64,
    pub c5: f64,
    pub d: f64,
}

const RSM_C2_LRR: f64 = 0.52;
pub const RSM_CMU: f64 = 0.09;
const RSM_INNER: RsmCoeffs = RsmCoeffs {
    alpha_w: 0.5556,
    beta_w: 0.075,
    sigma_w: 0.5,
    sigma_d: 0.0,
    c1: 1.8,
    c1s: 0.0,
    c2: 0.0,
    c3: 0.8,
    c3s: 0.0,
    c4: 0.5 * (18.0 * RSM_C2_LRR + 12.0) / 11.0,
    c5: 0.5 * (-14.0 * RSM_C2_LRR + 20.0) / 11.0,
    d: 0.75 * RSM_CMU,
};
const RSM_OUTER: RsmCoeffs =
    RsmCoeffs { alpha_w: 0.44, beta_w: 0.0828, sigma_w: 0.856, sigma_d: 1.712, c1: 1.7, c1s: 0.9, c2: 1.05, c3: 0.8, c3s: 0.65, c4: 0.625, c5: 0.2, d: 0.22 };

/// Coefficients blended with F1 (1: LRR / Wilcox near walls, 0: SSG / ε-based).
pub fn rsm_coeffs(f1: f64) -> RsmCoeffs {
    let b = |a: f64, o: f64| f1 * a + (1.0 - f1) * o;
    let (i, o) = (RSM_INNER, RSM_OUTER);
    RsmCoeffs {
        alpha_w: b(i.alpha_w, o.alpha_w),
        beta_w: b(i.beta_w, o.beta_w),
        sigma_w: b(i.sigma_w, o.sigma_w),
        sigma_d: b(i.sigma_d, o.sigma_d),
        c1: b(i.c1, o.c1),
        c1s: b(i.c1s, o.c1s),
        c2: b(i.c2, o.c2),
        c3: b(i.c3, o.c3),
        c3s: b(i.c3s, o.c3s),
        c4: b(i.c4, o.c4),
        c5: b(i.c5, o.c5),
        d: b(i.d, o.d),
    }
}

/// F1 of SSG/LRR-ω: tanh(ζ⁴), ζ = min[max(√k/(C_μ ω d), 500ν/(ω d²)), 4 σ_ω^ε k / (CD d²)],
/// CD = σ_d^ε max(∇k·∇ω, 0)/ω.
pub fn rsm_f1(k: f64, w: f64, y: f64, nu: f64, kdw: f64) -> f64 {
    if !y.is_finite() {
        return 0.0;
    }
    let k = k.max(0.0);
    let w = w.max(1e-300);
    let y2 = (y * y).max(1e-300);
    let cd = (RSM_OUTER.sigma_d * kdw.max(0.0) / w).max(1e-20);
    let z = (k.sqrt() / (RSM_CMU * w * y)).max(500.0 * nu / (w * y2)).min(4.0 * RSM_OUTER.sigma_w * k / (cd * y2)).min(10.0);
    z.powi(4).tanh()
}

/// Full symmetric tensor of the stress components.
#[inline]
pub fn rij_tensor(r: &[f64; 6]) -> [[f64; 3]; 3] {
    [[r[0], r[3], r[4]], [r[3], r[1], r[5]], [r[4], r[5], r[2]]]
}

/// Production P_ij = −(R_ik ∂u_j/∂x_k + R_jk ∂u_i/∂x_k) and pressure–strain Π_ij of one cell
/// (`g[i][j]` = ∂u_i/∂x_j, ε = C_μ k ω). Returns (P, Π) in component order [`RIJ`].
pub fn rsm_sources(r: &[f64; 6], g: &[[f64; 3]; 3], k: f64, eps: f64, c: &RsmCoeffs) -> ([f64; 6], [f64; 6]) {
    let rt = rij_tensor(r);
    let k = k.max(1e-300);
    let mut p = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for m in 0..3 {
                s += rt[i][m] * g[j][m] + rt[j][m] * g[i][m];
            }
            p[i][j] = -s;
        }
    }
    let pkk = p[0][0] + p[1][1] + p[2][2];
    let mut a = [[0.0; 3]; 3];
    let mut sij = [[0.0; 3]; 3];
    let mut wij = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a[i][j] = rt[i][j] / k - if i == j { 2.0 / 3.0 } else { 0.0 };
            sij[i][j] = 0.5 * (g[i][j] + g[j][i]);
            wij[i][j] = 0.5 * (g[i][j] - g[j][i]);
        }
    }
    let skk = sij[0][0] + sij[1][1] + sij[2][2];
    let (mut aa, mut as_) = (0.0, 0.0);
    for i in 0..3 {
        for j in 0..3 {
            aa += a[i][j] * a[i][j];
            as_ += a[i][j] * sij[i][j];
        }
    }
    let saa = aa.sqrt();
    let mut out_p = [0.0; 6];
    let mut out_pi = [0.0; 6];
    for (n, &(i, j)) in RIJ.iter().enumerate() {
        let d = if i == j { 1.0 } else { 0.0 };
        let (mut aik_akj, mut a_s, mut a_w) = (0.0, 0.0, 0.0);
        for m in 0..3 {
            aik_akj += a[i][m] * a[m][j];
            a_s += a[i][m] * sij[j][m] + a[j][m] * sij[i][m];
            a_w += a[i][m] * wij[j][m] + a[j][m] * wij[i][m];
        }
        let s_star = sij[i][j] - skk / 3.0 * d;
        out_pi[n] = -(c.c1 * eps + 0.5 * c.c1s * pkk) * a[i][j] + c.c2 * eps * (aik_akj - aa / 3.0 * d) + (c.c3 - c.c3s * saa) * k * s_star + c.c4 * k * (a_s - 2.0 / 3.0 * as_ * d) + c.c5 * k * a_w;
        out_p[n] = p[i][j];
    }
    (out_p, out_pi)
}

/// Clips the stresses of one cell to realisable values: R_ii ≥ floor, |R_ij| ≤ √(R_ii R_jj).
pub fn realize(r: &mut [f64; 6], floor: f64) {
    for v in r.iter_mut().take(3) {
        if !v.is_finite() || *v < floor {
            *v = floor;
        }
    }
    for (n, &(i, j)) in RIJ.iter().enumerate().skip(3) {
        let lim = (r[i] * r[j]).sqrt();
        r[n] = if r[n].is_finite() { r[n].clamp(-lim, lim) } else { 0.0 };
    }
}

// ------------------------------------------------------------------------------------------------
// shared helpers
// ------------------------------------------------------------------------------------------------

/// Face diffusivities ν + w_f (c ν_t)_f with cell multipliers `c` [m²/s].
fn face_diffusivity(mesh: &Mesh, nu: f64, nut: &[f64], c: &[f64], out: &mut [f64]) {
    let ni = mesh.n_internal;
    for fi in 0..ni {
        let p = mesh.owner[fi];
        let n = mesh.neighbour[fi];
        let w = mesh.weight[fi];
        out[fi] = nu + w * c[p] * nut[p] + (1.0 - w) * c[n] * nut[n];
    }
    for i in 0..mesh.n_boundary() {
        let p = mesh.owner[ni + i];
        out[ni + i] = nu + c[p] * nut[p];
    }
}

/// Velocity gradient tensor g[i][j] = ∂u_i/∂x_j of cell `c`.
#[inline]
pub(super) fn grad_tensor(gu: &[Vec<V3>; 3], c: usize) -> [[f64; 3]; 3] {
    [gu[0][c], gu[1][c], gu[2][c]]
}

/// Strain-rate and vorticity invariants S² = 2 S_ij S_ij and Ω² = 2 W_ij W_ij of every cell.
fn invariants(gu: &[Vec<V3>; 3], nc: usize) -> (Vec<f64>, Vec<f64>) {
    let mut s2 = vec![0.0; nc];
    let mut o2 = vec![0.0; nc];
    for c in 0..nc {
        let g = grad_tensor(gu, c);
        let (mut s, mut o) = (0.0, 0.0);
        for a in 0..3 {
            for b in 0..3 {
                let sij = 0.5 * (g[a][b] + g[b][a]);
                let wij = 0.5 * (g[a][b] - g[b][a]);
                s += sij * sij;
                o += wij * wij;
            }
        }
        s2[c] = 2.0 * s;
        o2[c] = 2.0 * o;
    }
    (s2, o2)
}

/// Fixed ω of the near-wall cells and the log-law production weighting (as the baseline SST):
/// returns (ω of every wall cell, (1 − φ̄, G_log) of the wall cells with log-law production).
fn wall_cells(mesh: &Mesh, set: &Settings, f: &Fields, aux: &Aux, beta_wall: &dyn Fn(usize) -> f64) -> (Vec<Option<f64>>, Vec<Option<(f64, f64)>>) {
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let nu = set.nu();
    let c25 = sst::cmu25();
    let mut w_fix: Vec<Option<f64>> = vec![None; nc];
    let mut g_fix: Vec<Option<(f64, f64)>> = vec![None; nc];
    for c in 0..nc {
        let wf = &aux.wall_faces_of[c];
        if wf.is_empty() {
            continue;
        }
        let (mut wsum, mut gsum, mut phisum) = (0.0, 0.0, 0.0);
        for &fi in wf {
            let i = fi - ni;
            let y = mesh.wall_normal_distance(fi);
            let kk = f.k[c].max(0.0);
            let w_vis = 6.0 * nu / (beta_wall(c) * y * y);
            let w_log = kk.sqrt() / (c25 * sst::KAPPA * y);
            let w = match set.wall {
                WallTreatment::LowRe => w_vis,
                WallTreatment::Automatic => (w_vis * w_vis + w_log * w_log).sqrt(),
            };
            wsum += w;
            if set.wall == WallTreatment::Automatic {
                let yp = c25 * kk.sqrt() * y / nu;
                let phi = sst::log_weight(yp);
                let n = mesh.normal(fi);
                let uw = [0, 1, 2].map(|k| aux.ubc[k][i].value(f.u[k][c], 0.0));
                let du = sub([f.u[0][c], f.u[1][c], f.u[2][c]], uw);
                let dut = norm(sub(du, scale(n, dot(du, n))));
                gsum += phi * (nu + f.nut_wall[i]) * dut / y * c25 * kk.sqrt() / (sst::KAPPA * y);
                phisum += phi;
            }
        }
        let nw = wf.len() as f64;
        w_fix[c] = Some(wsum / nw);
        if phisum > 0.0 {
            g_fix[c] = Some((1.0 - phisum / nw, gsum / nw));
        }
    }
    (w_fix, g_fix)
}

/// Assembles and solves one scalar transport equation with cell sources: implicit sink `sp` [1/s],
/// explicit source `su` [unit/s]; returns the normalised initial residual.
#[allow(clippy::too_many_arguments)]
fn solve_scalar(
    mesh: &Mesh,
    set: &Settings,
    phi_flux: &[f64],
    gam: &[f64],
    field: &mut [f64],
    bc: &[Bc],
    old: OldLevels<'_>,
    sp: &[f64],
    su: &[f64],
    fixed: Option<&[Option<f64>]>,
    solver: &mut dyn LinearSolver,
) -> f64 {
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let l = &mesh.owner[..ni];
    let uaddr = &mesh.neighbour[..];
    let steady = old.is_none();
    let (_, g) = ops::grad_and_bvals(mesh, &*field, bc, set.grad);
    let mut a = LduMatrix::zeros(nc, ni);
    let mut b = vec![vec![0.0; nc]];
    {
        let t = Transport { flux: Some(phi_flux), gamma: Some(gam), scheme: set.turb_scheme, bounded: steady, nonorth: true };
        ops::assemble_transport(mesh, &t, &[&*field], &[&g], &[bc], &mut a, &mut b);
        if let Some((d, o1, o2)) = old {
            let cur: Vec<f64>;
            let o1: &[f64] = match o1 {
                Some(v) => v,
                None => {
                    cur = field.to_vec();
                    cur.as_slice()
                }
            };
            let o2v: Option<Vec<&[f64]>> = o2.map(|o| vec![o]);
            ops::add_ddt(mesh, d.dt, d.scheme, &[o1], o2v.as_deref(), &mut a, &mut b);
        }
    }
    for i in 0..nc {
        let v = mesh.cell_volume[i];
        a.diag[i] += sp[i] * v;
        b[0][i] += su[i] * v;
    }
    if steady {
        ops::relax(mesh, set.alpha_turb, &[&*field], &mut a, &mut b);
    }
    if let Some(fx) = fixed {
        ops::fix_cells(mesh, fx, &mut a, &mut b[0]);
    }
    let (rn, rd) = residual_parts(&a, l, uaddr, &b[0], &*field);
    solver.solve(&a, l, uaddr, &b[0], field, &set.s_ctrl);
    rn / rd
}

/// Old time levels of one field; None in steady runs or when a level does not hold the field (a
/// model switched on during a transient run starts with an implicit-Euler step from the current value).
fn old_of<'a>(ddt: Option<&'a Ddt<'a>>, nc: usize, which: Pick) -> OldLevels<'a> {
    let d = ddt?;
    let o1 = Some(pick(d.old, which)).filter(|v| v.len() == nc);
    let o2 = if o1.is_some() { d.old2.map(|o| pick(o, which)).filter(|v| v.len() == nc) } else { None };
    Some((d, o1, o2))
}

/// Field of a stored time level.
#[derive(Clone, Copy)]
enum Pick {
    K,
    Omega,
    Gamma,
    R(usize),
}

fn pick(lv: &Levels, which: Pick) -> &[f64] {
    match which {
        Pick::K => &lv.k,
        Pick::Omega => &lv.omega,
        Pick::Gamma => &lv.gamma,
        Pick::R(n) => &lv.r[n],
    }
}

/// Time levels of one field: (time step, previous level (None: start from the current value),
/// level before it).
type OldLevels<'a> = Option<(&'a Ddt<'a>, Option<&'a [f64]>, Option<&'a [f64]>)>;

// ------------------------------------------------------------------------------------------------
// two-equation models: SST (+ γ, DDES shielding) and GEKO (+ γ, DDES shielding)
// ------------------------------------------------------------------------------------------------

/// Solves the k-ω equations of SST or GEKO with the optional γ transition equation and DDES-shielded blending.
/// Returns the initial residuals (k, ω).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_two_eq(mesh: &Mesh, set: &Settings, f: &mut Fields, aux: &Aux, gu: &[Vec<V3>; 3], ddt: Option<&Ddt>, solver: &mut dyn LinearSolver) -> (f64, f64) {
    let nc = mesh.n_cells();
    let nu = set.nu();
    let is_geko = set.turbulence == Turbulence::Geko;
    let gc = set.turb.geko;
    let trans = set.turb.transition == Transition::Gamma;
    let hybrid = set.turb.hybrid == Hybrid::Ddes && ddt.is_some();
    let (s2, o2) = invariants(gu, nc);
    let (_, gk) = ops::grad_and_bvals(mesh, &f.k, &aux.kbc, set.grad);
    let (_, gw) = ops::grad_and_bvals(mesh, &f.omega, &aux.wbc, set.grad);
    // per-cell closure: SST F1 / F2 (also the C_DES blending of the hybrid model), GEKO functions
    let mut f1 = vec![0.0; nc];
    let mut f2 = vec![0.0; nc];
    let mut cd_sst = vec![0.0; nc];
    let mut gcell: Vec<Option<GekoCell>> = vec![None; nc];
    let mut nut_r = vec![0.0; nc];
    for i in 0..nc {
        let kdw = dot(gk[i], gw[i]);
        cd_sst[i] = 2.0 * sst::ALPHA_W2 * kdw / f.omega[i].max(1e-300);
        let (a, b) = sst::f1_f2(f.k[i], f.omega[i], aux.y[i], nu, cd_sst[i]);
        f1[i] = a;
        f2[i] = b;
        if trans && !is_geko {
            // F3 keeps F1 = 1 in laminar boundary layers (Menter et al. 2015, eq. 20)
            let ry = aux.y[i] * f.k[i].max(0.0).sqrt() / nu;
            if ry.is_finite() {
                f1[i] = f1[i].max((-(ry / 120.0).powi(8)).exp());
            }
        }
        if is_geko {
            let g = geko_cell(&gc, f.k[i], f.omega[i], aux.y[i], nu, s2[i].sqrt(), o2[i].sqrt(), kdw);
            nut_r[i] = g.nut;
            gcell[i] = Some(g);
        } else {
            nut_r[i] = sst::nut(f.k[i], f.omega[i], f2[i], s2[i].sqrt());
        }
    }
    // ---- γ equation (lagged k, ω)
    if trans {
        let mut sp = vec![0.0; nc];
        let mut su = vec![0.0; nc];
        for i in 0..nc {
            let n = aux.wall_n[i];
            let g = grad_tensor(gu, i);
            let mut dvdy = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    dvdy += n[a] * g[a][b] * n[b];
                }
            }
            let c = gamma_cell(f.k[i], f.omega[i], aux.y[i], nu, s2[i].sqrt(), dvdy);
            let gm = f.gamma[i].clamp(0.0, 1.0);
            let pg = gamma::F_LENGTH * s2[i].sqrt() * c.f_onset;
            let eg = gamma::C_A2 * o2[i].sqrt() * c.f_turb;
            // P = pg γ (1 − γ): +pg γ explicit, −pg γ² implicit; −E = eg γ − eg c_e2 γ²
            su[i] = pg * gm + eg * gm;
            sp[i] = pg * gm + eg * gamma::C_E2 * gm;
        }
        let ones = vec![1.0 / gamma::SIGMA; nc];
        let mut gam = vec![0.0; mesh.n_faces()];
        face_diffusivity(mesh, nu, &nut_r, &ones, &mut gam);
        let old = old_of(ddt, nc, Pick::Gamma);
        solve_scalar(mesh, set, &f.phi, &gam, &mut f.gamma, &aux.gbc, old, &sp, &su, None, solver);
        for v in f.gamma.iter_mut() {
            *v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 1.0 };
        }
    }
    // ---- production with the log-law value in wall cells
    let mut g: Vec<f64> = (0..nc).map(|i| nut_r[i] * s2[i]).collect();
    let beta_w_geko = geko_beta_wall(&gc);
    let (w_fix, g_fix) = wall_cells(mesh, set, f, aux, &|_| if is_geko { beta_w_geko } else { sst::BETA1 });
    for c in 0..nc {
        if let Some((keep, glog)) = g_fix[c] {
            g[c] = keep * g[c] + glog;
        }
    }
    // ---- DDES shielding, subgrid viscosity, DDES destruction factor
    let mut f_des = vec![1.0; nc];
    let mut nut_les = vec![0.0; nc];
    if hybrid {
        for i in 0..nc {
            let fs = ddes_shield(nut_r[i], nu, aux.y[i], s2[i], o2[i]);
            f.fs[i] = fs;
            let gt = grad_tensor(gu, i);
            nut_les[i] = match set.turb.sgs {
                Sgs::Wale => wale_nut(&gt, aux.delta_vol[i], set.turb.c_wale),
                Sgs::Smagorinsky => smagorinsky_nut(s2[i], aux.delta_vol[i], set.turb.c_smag),
            };
            let l_rans = f.k[i].max(0.0).sqrt() / (sst::BETA_STAR * f.omega[i].max(1e-300));
            let c_des = sst::blend(f1[i], 0.78, 0.61);
            let l_les = c_des * aux.delta_max[i];
            let l_hyb = l_rans - (1.0 - fs) * (l_rans - l_les).max(0.0);
            if l_hyb > 0.0 && l_rans > 0.0 {
                f_des[i] = (l_rans / l_hyb).max(1.0);
            }
        }
    } else {
        for v in f.fs.iter_mut() {
            *v = 1.0;
        }
    }
    let mut gam = vec![0.0; mesh.n_faces()];
    // ---- ω equation
    let mut sigw = vec![0.0; nc];
    let mut sp = vec![0.0; nc];
    let mut su = vec![0.0; nc];
    for i in 0..nc {
        let w = f.omega[i].max(1e-300);
        if let Some(gg) = gcell[i] {
            sigw[i] = gg.inv_sig_w;
            let pk = g[i].min(geko::C_PK_LIM * geko::C_MU * f.k[i].max(0.0) * w);
            su[i] = gg.c_w1 * pk / (nut_r[i] + 1e-3 * nu);
            sp[i] = gg.beta * w;
            let nw = gg.f_nw * gg.cd;
            if nw >= 0.0 {
                su[i] += nw;
            } else {
                sp[i] += -nw / w;
            }
        } else {
            sigw[i] = sst::blend(f1[i], sst::ALPHA_W1, sst::ALPHA_W2);
            let gam_w = sst::blend(f1[i], sst::GAMMA1, sst::GAMMA2);
            let beta = sst::blend(f1[i], sst::BETA1, sst::BETA2);
            let gbynu = s2[i].min((sst::C1 / sst::A1) * sst::BETA_STAR * w * (sst::A1 * w).max(sst::B1 * f2[i] * s2[i].sqrt()));
            su[i] = gam_w * gbynu;
            sp[i] = beta * w;
            let cdt = (1.0 - f1[i]) * cd_sst[i];
            if cdt >= 0.0 {
                su[i] += cdt;
            } else {
                sp[i] += -cdt / w;
            }
        }
    }
    face_diffusivity(mesh, nu, &nut_r, &sigw, &mut gam);
    let old = old_of(ddt, nc, Pick::Omega);
    let res_w = solve_scalar(mesh, set, &f.phi, &gam, &mut f.omega, &aux.wbc, old, &sp, &su, Some(w_fix.as_slice()), solver);
    for v in f.omega.iter_mut() {
        if !(v.is_finite()) || *v < 1e-10 {
            *v = 1e-10;
        }
    }
    // ---- k equation
    let mut sigk = vec![0.0; nc];
    for i in 0..nc {
        let kk = f.k[i].max(0.0);
        let w = f.omega[i];
        let mut pk = g[i].min(sst::C1 * sst::BETA_STAR * kk * w);
        let mut dk = sst::BETA_STAR * w * f_des[i];
        sigk[i] = match gcell[i] {
            Some(gg) => gg.inv_sig_k,
            None => sst::blend(f1[i], sst::ALPHA_K1, sst::ALPHA_K2),
        };
        let mut extra = 0.0;
        if trans {
            let gm = f.gamma[i].clamp(0.0, 1.0);
            pk *= gm;
            dk *= gm.max(0.1);
            let s = s2[i].sqrt();
            let c = gamma_cell(f.k[i], f.omega[i], aux.y[i], nu, s, 0.0);
            extra = 5.0 * gamma::C_K * (gm - 0.2).max(0.0) * (1.0 - gm) * c.f_on_lim * (3.0 * gamma::C_SEP * nu - nut_r[i]).max(0.0) * s * o2[i].sqrt();
        }
        su[i] = pk + extra;
        sp[i] = dk;
    }
    face_diffusivity(mesh, nu, &nut_r, &sigk, &mut gam);
    let old = old_of(ddt, nc, Pick::K);
    let res_k = solve_scalar(mesh, set, &f.phi, &gam, &mut f.k, &aux.kbc, old, &sp, &su, None, solver);
    for v in f.k.iter_mut() {
        if !(v.is_finite()) || *v < 1e-14 {
            *v = 1e-14;
        }
    }
    // ---- eddy viscosity with the updated k, ω (blended with the subgrid viscosity in hybrid runs)
    for i in 0..nc {
        let nr = if is_geko {
            f.k[i] / f.omega[i].max(s2[i].sqrt() / geko::C_REALIZE)
        } else {
            let kdw = dot(gk[i], gw[i]);
            let cdi = 2.0 * sst::ALPHA_W2 * kdw / f.omega[i].max(1e-300);
            let (_, f2n) = sst::f1_f2(f.k[i], f.omega[i], aux.y[i], nu, cdi);
            sst::nut(f.k[i], f.omega[i], f2n, s2[i].sqrt())
        };
        f.nut[i] = if hybrid { f.fs[i] * nr + (1.0 - f.fs[i]) * nut_les[i] } else { nr };
    }
    (res_k, res_w)
}

// ------------------------------------------------------------------------------------------------
// SSG/LRR-ω Reynolds-stress model
// ------------------------------------------------------------------------------------------------

/// Blends the wall-normal derivative of the tangential velocity in the gradient tensor `g`
/// (g[i][j] = ∂u_i/∂x_j) of a wall cell towards the log-law value with the weight
/// φ(y*) = [`sst::log_weight`], u* = C_μ^¼ √k, y* = u* y/ν. For each of the n_w wall faces of the cell
///
/// g_ij += (φ/n_w) (G_i − [(I − n nᵀ) g n]_i) n_j,   G = u*/(κ y) · u_t / √(|u_t|² + u*²),
///
/// with n the unit normal into the fluid and u_t the tangential velocity of the cell relative to the
/// wall. In a log-layer cell |u_t| ≈ u* u⁺ ≫ u*, so |G| is the log-law gradient u*/(κ y) to within a
/// fraction of a percent; the factor u_t/√(|u_t|² + u*²) turns G smoothly through zero where the
/// near-wall flow reverses (separation, reattachment, corners) instead of flipping its sign. The
/// least-squares cell gradient includes the no-slip wall value and overestimates ∂u_t/∂n in a
/// log-layer cell several-fold; the correction is continuous, needs no division by the production and
/// keeps production and pressure–strain consistent. In equilibrium the production of k in a log-layer
/// cell is then the log-law production of the SST model.
fn wall_log_gradient(mesh: &Mesh, set: &Settings, f: &Fields, aux: &Aux, c: usize, g: &mut [[f64; 3]; 3]) {
    let wf = &aux.wall_faces_of[c];
    if wf.is_empty() {
        return;
    }
    let ni = mesh.n_internal;
    let nu = set.nu();
    let ustar = sst::cmu25() * f.k[c].max(0.0).sqrt();
    if ustar <= 1e-300 {
        return;
    }
    let nw = wf.len() as f64;
    for &fi in wf {
        let i = fi - ni;
        let y = mesh.wall_normal_distance(fi);
        let phi = sst::log_weight(ustar * y / nu);
        if phi <= 0.0 {
            continue;
        }
        let n_in = scale(mesh.normal(fi), -1.0);
        let uw = [0, 1, 2].map(|k| aux.ubc[k][i].value(f.u[k][c], 0.0));
        let du = sub([f.u[0][c], f.u[1][c], f.u[2][c]], uw);
        let ut = sub(du, scale(n_in, dot(du, n_in)));
        let target = scale(ut, ustar / (sst::KAPPA * y * (dot(ut, ut) + ustar * ustar).sqrt()));
        // tangential part of the cell's derivative along n
        let gn: V3 = [0, 1, 2].map(|a| g[a][0] * n_in[0] + g[a][1] * n_in[1] + g[a][2] * n_in[2]);
        let d = sub(target, sub(gn, scale(n_in, dot(gn, n_in))));
        for a in 0..3 {
            for b in 0..3 {
                g[a][b] += phi / nw * d[a] * n_in[b];
            }
        }
    }
}

/// Solves ω and the Reynolds stresses (six components in 3D, xx, yy, zz, xy in 2D), then sets
/// k = R_ii/2 and the stabilising eddy viscosity ν_t = k/ω. Returns the initial residuals
/// (largest stress component, ω).
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_rsm(mesh: &Mesh, set: &Settings, f: &mut Fields, aux: &Aux, gu: &[Vec<V3>; 3], ddt: Option<&Ddt>, solver: &mut dyn LinearSolver) -> (f64, f64) {
    let nc = mesh.n_cells();
    let nu = set.nu();
    let ncomp = if mesh.dim == 2 { 4 } else { 6 };
    for i in 0..nc {
        f.k[i] = (0.5 * (f.r[0][i] + f.r[1][i] + f.r[2][i])).max(1e-14);
    }
    let (_, gk) = ops::grad_and_bvals(mesh, &f.k, &aux.kbc, set.grad);
    let (_, gw) = ops::grad_and_bvals(mesh, &f.omega, &aux.wbc, set.grad);
    let mut coef: Vec<RsmCoeffs> = Vec::with_capacity(nc);
    let mut prod: Vec<[f64; 6]> = vec![[0.0; 6]; nc];
    let mut pstr: Vec<[f64; 6]> = vec![[0.0; 6]; nc];
    let mut half_pkk = vec![0.0; nc];
    // near-wall cells: fixed ω; automatic treatment replaces the wall-normal derivative of the tangential
    // velocity in the production and pressure–strain by the log-law one (see `wall_log_gradient`)
    let (w_fix, _) = wall_cells(mesh, set, f, aux, &|_| RSM_INNER.beta_w);
    for i in 0..nc {
        let kdw = dot(gk[i], gw[i]);
        let c = rsm_coeffs(rsm_f1(f.k[i], f.omega[i], aux.y[i], nu, kdw));
        let r = [0, 1, 2, 3, 4, 5].map(|n| f.r[n][i]);
        let eps = RSM_CMU * f.k[i] * f.omega[i];
        let mut g = grad_tensor(gu, i);
        if set.wall == WallTreatment::Automatic {
            wall_log_gradient(mesh, set, f, aux, i, &mut g);
        }
        let (p, pi) = rsm_sources(&r, &g, f.k[i], eps, &c);
        half_pkk[i] = 0.5 * (p[0] + p[1] + p[2]);
        prod[i] = p;
        pstr[i] = pi;
        coef.push(c);
    }
    let mut gam = vec![0.0; mesh.n_faces()];
    // ---- ω equation: α_ω ω/k P_kk/2 − β_ω ω² + σ_d/ω max(∇k·∇ω, 0)
    let mut sp = vec![0.0; nc];
    let mut su = vec![0.0; nc];
    let mut sigw = vec![0.0; nc];
    for i in 0..nc {
        let c = &coef[i];
        let w = f.omega[i].max(1e-300);
        let pw = c.alpha_w * w / f.k[i].max(1e-300) * half_pkk[i];
        su[i] = pw.max(0.0) + c.sigma_d * dot(gk[i], gw[i]).max(0.0) / w;
        sp[i] = c.beta_w * w + (-pw).max(0.0) / w;
        sigw[i] = c.sigma_w;
    }
    face_diffusivity(mesh, nu, &f.nut, &sigw, &mut gam);
    let old = old_of(ddt, nc, Pick::Omega);
    let res_w = solve_scalar(mesh, set, &f.phi, &gam, &mut f.omega, &aux.wbc, old, &sp, &su, Some(w_fix.as_slice()), solver);
    for v in f.omega.iter_mut() {
        if !(v.is_finite()) || *v < 1e-10 {
            *v = 1e-10;
        }
    }
    // ---- stress equations (simple diffusion: ν + D/C_μ ν_t)
    let dcoef: Vec<f64> = coef.iter().map(|c| c.d / RSM_CMU).collect();
    face_diffusivity(mesh, nu, &f.nut, &dcoef, &mut gam);
    let mut res_r: f64 = 0.0;
    for n in 0..ncomp {
        let (ia, ib) = RIJ[n];
        for i in 0..nc {
            let c = &coef[i];
            let k = f.k[i].max(1e-300);
            let eps = RSM_CMU * k * f.omega[i];
            let rv = f.r[n][i];
            let mut tot = prod[i][n] + pstr[i][n];
            let mut imp = 0.0;
            // slow pressure–strain −(C1 ε + ½ C1* P_kk) R_ij/k implicit where its coefficient is positive
            let slow = c.c1 * eps + c.c1s * half_pkk[i];
            if slow > 0.0 {
                imp += slow / k;
                tot += slow / k * rv;
            }
            if ia == ib {
                tot -= 2.0 / 3.0 * eps;
                let di = 2.0 / 3.0 * eps / rv.max(1e-3 * k);
                imp += di;
                tot += di * rv;
            }
            su[i] = tot;
            sp[i] = imp;
        }
        let old = old_of(ddt, nc, Pick::R(n));
        let rr = solve_scalar(mesh, set, &f.phi, &gam, &mut f.r[n], &aux.rbc[n], old, &sp, &su, None, solver);
        if rr.is_finite() {
            res_r = res_r.max(rr);
        } else {
            res_r = f64::NAN;
        }
    }
    // realisability, k and the stabilising eddy viscosity
    for i in 0..nc {
        let mut r = [0, 1, 2, 3, 4, 5].map(|n| f.r[n][i]);
        if mesh.dim == 2 {
            r[4] = 0.0;
            r[5] = 0.0;
        }
        realize(&mut r, 1e-14);
        for n in 0..6 {
            f.r[n][i] = r[n];
        }
        f.k[i] = (0.5 * (r[0] + r[1] + r[2])).max(1e-14);
        f.nut[i] = f.k[i] / f.omega[i].max(1e-300);
    }
    (res_r, res_w)
}

/// Explicit Reynolds-stress force in the momentum equation: the implicit ν_t(∇u) and explicit
/// ν_t(∇u)ᵀ of the eddy-viscosity assembly are replaced by −R, adding Σ_f −(R_f·S_f + F_f + ν_t,f ḡ_fᵀ·S_f)
/// to every cell, where F_f is the ν_t part of the implicit diffusion operator of
/// [`ops::assemble_transport`] evaluated with the current fields (interior faces
/// ν_t,f [d_f (u_N − u_P) + ḡ_f·T_f], boundary faces ν_t [d_f (u_b − u_P) + g_P·T_f] for fixed values and
/// ν_t (∂u/∂n) |S_f| for fixed gradients). Because F_f is the same operator as the implicit one, the
/// stabilising ν_t terms cancel exactly at convergence (deferred correction). Wall faces keep the
/// wall-function shear stress and take the wall-normal component of R·S; at symmetry faces only the
/// normal component of R·S is kept.
pub(super) fn rsm_momentum(mesh: &Mesh, f: &Fields, aux: &Aux, sym_face: &[bool], gu: &[Vec<V3>; 3], b: &mut [Vec<f64>]) {
    let ni = mesh.n_internal;
    let dim = mesh.dim;
    for fi in 0..mesh.n_faces() {
        let p = mesh.owner[fi];
        let s = mesh.sf[fi];
        let mut t = [0.0; 3];
        // −R·S
        let rs = |r: [f64; 6]| -> V3 {
            let rt = rij_tensor(&r);
            let mut v = [0.0; 3];
            for c in 0..3 {
                for j in 0..3 {
                    v[c] -= rt[c][j] * s[j];
                }
            }
            v
        };
        if fi < ni {
            let n = mesh.neighbour[fi];
            let w = mesh.weight[fi];
            let r = [0, 1, 2, 3, 4, 5].map(|m| w * f.r[m][p] + (1.0 - w) * f.r[m][n]);
            let nut = w * f.nut[p] + (1.0 - w) * f.nut[n];
            let gp = grad_tensor(gu, p);
            let gn = grad_tensor(gu, n);
            let mut g = [[0.0; 3]; 3];
            for a in 0..3 {
                for c in 0..3 {
                    g[a][c] = w * gp[a][c] + (1.0 - w) * gn[a][c];
                }
            }
            let tv = mesh.tvec[fi];
            let d = mesh.dcoef[fi];
            let rv = rs(r);
            for c in 0..dim {
                let flux = nut * (d * (f.u[c][n] - f.u[c][p]) + dot(g[c], tv));
                let gts = g[0][c] * s[0] + g[1][c] * s[1] + g[2][c] * s[2];
                t[c] = rv[c] - flux - nut * gts;
            }
        } else {
            let i = fi - ni;
            let r = [0, 1, 2, 3, 4, 5].map(|m| match aux.rbc[m][i] {
                Bc::Value(v) => v,
                Bc::Gradient(_) => f.r[m][p],
            });
            let mut rv = rs(r);
            if aux.wall_faces_of[p].contains(&fi) {
                // walls: the tangential traction is the wall-function stress of the eddy-viscosity
                // assembly; the wall-normal stress R_nn of the boundary value acts here, as it does on the
                // interior faces. Without it the wall cell carries an unbalanced force R_nn |S| that the
                // zero-gradient wall pressure cannot take up, and drives a spurious wall-normal velocity.
                let nn = mesh.normal(fi);
                let tn = scale(nn, dot(rv, nn));
                for c in 0..dim {
                    b[c][p] += tn[c];
                }
                continue;
            }
            if sym_face[i] {
                let nn = mesh.normal(fi);
                rv = scale(nn, dot(rv, nn));
            }
            let nut = f.nut[p];
            let g = grad_tensor(gu, p);
            let fixed = aux.ubc[0][i].is_fixed();
            for c in 0..dim {
                let flux = match aux.ubc[c][i] {
                    Bc::Value(v) if fixed => nut * (mesh.dcoef[fi] * (v - f.u[c][p]) + dot(g[c], mesh.tvec[fi])),
                    Bc::Gradient(gr) if !fixed => nut * gr * mesh.mag_sf[fi],
                    _ => 0.0,
                };
                let gts = g[0][c] * s[0] + g[1][c] * s[1] + g[2][c] * s[2];
                t[c] = rv[c] - flux - nut * gts;
            }
        }
        for c in 0..dim {
            b[c][p] += t[c];
            if fi < ni {
                b[c][mesh.neighbour[fi]] -= t[c];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geko_log_layer_consistency() {
        // in the log layer (F_blend = 1, f_D → 0) C_ω1 satisfies C_ω1 = C_ω2/C_μ − κ²/(σ_ω √C_μ)
        let c = GekoCoeffs::default();
        let g = geko_cell(&c, 1.0, 10.0, 1e-3, 1e-6, 30.0, 30.0, 0.0);
        assert!((g.f_blend - 1.0).abs() < 1e-9);
        let sw = 1.0 / g.inv_sig_w;
        let expect = geko::C_W2 / geko::C_MU - geko::KAPPA * geko::KAPPA / (sw * geko::C_MU.sqrt());
        assert!((g.c_w1 - expect).abs() < 1e-12);
        assert!((sw - 1.17 * 1.75).abs() < 1e-12);
    }

    #[test]
    fn rsm_isotropic_equilibrium() {
        // isotropic stresses without mean strain: zero production and zero pressure–strain
        let k = 1.5;
        let r = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let (p, pi) = rsm_sources(&r, &[[0.0; 3]; 3], k, 0.3, &rsm_coeffs(0.5));
        assert!(p.iter().chain(pi.iter()).all(|v| v.abs() < 1e-12));
        // pressure–strain is traceless for any state
        let g = [[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let r = [1.2, 0.5, 0.8, -0.4, 0.0, 0.0];
        let (_, pi) = rsm_sources(&r, &g, 1.25, 0.4, &rsm_coeffs(0.3));
        assert!((pi[0] + pi[1] + pi[2]).abs() < 1e-12);
    }

    #[test]
    fn wale_vanishes_in_pure_shear() {
        let g = [[0.0, 5.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        assert!(wale_nut(&g, 0.1, 0.325).abs() < 1e-12);
        assert!(smagorinsky_nut(25.0, 0.1, 0.1) > 0.0);
    }

    #[test]
    fn gamma_onset_correlation_limits() {
        // F_PG = 1 at zero pressure gradient (λ = 0); Re_θc → 100 at high Tu, 1100 at Tu → 0
        assert!((gamma_fpg(0.0) - 1.0).abs() < 1e-12);
        assert!((gamma_re_theta_c(0.0, 0.0) - 1100.0).abs() < 1e-9);
        assert!((gamma_re_theta_c(20.0, 0.0) - 100.0).abs() < 1e-3);
    }
}
