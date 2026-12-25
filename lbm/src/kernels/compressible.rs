//! Compressible ideal-gas Navier–Stokes–Fourier GPU solver (`comp=1`) for
//! `D2Q9`, `D3Q19`, and `D3Q27` lattices.
//!
//! Governing system (lattice units `dx = dt = 1`, `R = 1`, `p = rho * theta`,
//! `theta = T_tilde * theta0`, `c_0^2 = gamma * theta0`):
//! - Mass and momentum: hybrid factorized variable-temperature LBM using
//!   Esoteric Pull streaming in `FP32` with HRR-filtered 2nd-order projection
//!   and minmod-limited 3rd-order diagonal defect cancellation.
//! - Total energy: conservative finite-volume update
//!   `E = rho * theta / (gamma - 1) + 0.5 * rho * |u|^2`,
//!   `H = gamma * theta / (gamma - 1) + 0.5 * |u|^2`,
//!   `dE/dt + div(m_dot * H - d_E * grad(E_int) - kappa * grad(theta) - tau . u) = 0`,
//!   with `kappa = (gamma / (gamma - 1)) * mu_eff / Pr`,
//!   `mu_eff = rho * theta * (tau_eff - 0.5)`, and optional Sutherland viscosity law.
//! - Shock stabilization: Jameson/Ducros pressure-compression sensor `s in [0, 1]`,
//!   density-only shortfall flux `dF_rho = -d_short * (rho_R - rho_L)` gated in smooth
//!   subsonic flow (`|u_f|/sqrt(theta_f) < 0.80` with `s == 0`), full vector momentum
//!   carrier `dF_j = dF_rho * 0.5 * (u0 + u1)` (never adding Rusanov diffusion to velocity),
//!   and per-cell positivity scaling `alpha_pos in [0, 1]` conserving mass and momentum.
//!

// CubeCL `#[cube]` kernels require initialized `let mut` bindings before branching.
#![allow(unused_assignments)]
//! Bulk-viscosity note:
//! - Standard single-relaxation-time collision on `D2Q9`/`D3Q19`/`D3Q27` yields a fixed
//!   Stokes-like bulk viscosity (`mu_b` determined by `gamma` and the trace of `Pi^{neq}`,
//!   whereas a monatomic ideal gas has `mu_b = 0` and a calorically perfect gas with
//!   `gamma != 5/3` corresponds to `mu_b = (5/3 - gamma) * mu` under equilibrium relaxation
//!   of the vibrational/rotational modes). Adding an independent trace relaxation rate is
//!   deferred; users comparing exact acoustic attenuation for polyatomic gases should note
//!   this limitation.
//!
//! Storage buffers per kernel (every kernel stays at <= 9 bindings):
//! - `comp_seed_equil_kernel`: 5
//! - `comp_apply_boundary_equil_kernel`: 6
//! - `comp_refill_kernel`: 8
//! - `comp_shock_sensor_kernel`: 5
//! - `comp_pull_macro_kernel`: 9
//! - `comp_boundary_refresh_kernel`: 6
//! - `comp_flux_energy_kernel`: 9
//! - `comp_collide_store_kernel`: 9
//! - `comp_extrema_kernel`: 5
//!
//! - Low-temperature / high-Mach mode (`theta0 <= 0.08`): 2nd-order Van Leer MUSCL-HLLC
//!   finite-volume flux with HLLE carbuncle blending, half-cell solid-wall Riemann pressure
//!   and Sutherland viscous stress, and matching solid-link traction scatter for `force_cells`.
//!   Higher-temperature runs (`theta0 > 0.08`) retain the hybrid factorized LBM + HRR + defect
//!   cancellation path unchanged.
//!
//! References:
//! - I. V. Karlin, P. Asinari, "Factorization symmetry in the lattice Boltzmann method,"
//!   Physica A 389, 1530–1548, 2010.
//! - N. Frapolli, S. S. Chikatamarla, I. V. Karlin, "Entropic lattice Boltzmann model
//!   for compressible flows," Phys. Rev. E 92, 061301(R), 2015.
//! - J. Jacob, O. Malaspinas, P. Sagaut, "A new hybrid recursive regularised Bhatnagar–
//!   Gross–Krook collision model for lattice Boltzmann method-based large eddy simulation,"
//!   J. Turbul. 19, 1051–1076, 2018.
//! - M. H. Saadat, F. Bösch, I. V. Karlin, "Lattice Boltzmann model for compressible flows
//!   on standard lattices: Variable Prandtl number and adiabatic exponent,"
//!   Phys. Rev. E 99, 013306, 2019; Phys. Rev. E 103, 043308, 2021.
//! - Y. Feng, P. Boivin, J. Jacob, P. Sagaut, "Hybrid recursive regularized thermal lattice
//!   Boltzmann model for high subsonic compressible flows," J. Comput. Phys. 394, 82–99, 2019.
//! - F. Renard, Y. Feng, J.-F. Boussuge, P. Sagaut, "Improved compressible hybrid lattice
//!   Boltzmann method on standard lattice for subsonic and supersonic flows,"
//!   Comput. Fluids 219, 104867, 2021.
//! - A. Jameson, W. Schmidt, E. Turkel, "Numerical solution of the Euler equations by
//!   finite volume methods using Runge Kutta time stepping schemes," AIAA Paper 81-1259, 1981.
//! - F. Ducros, V. Ferrand, F. Nicoud, C. Weber, D. Darracq, C. Gacherieu, T. Poinsot,
//!   "Large-eddy simulation of the shock/turbulence interaction,"
//!   J. Comput. Phys. 152, 517–549, 1999.
//! - V. V. Rusanov, "The calculation of the interaction of non-stationary shock waves and
//!   obstacles," USSR Comput. Math. Math. Phys. 1, 304–320, 1961.
//! - B. van Leer, "Towards the ultimate conservative difference scheme. II,"
//!   J. Comput. Phys. 14, 361–370, 1974.
//! - B. Einfeldt, "On Godunov-type methods for gas dynamics,"
//!   SIAM J. Numer. Anal. 25, 294–318, 1988.
//! - E. F. Toro, M. Spruce, W. Speares, "Restoration of the contact surface in the
//!   HLL-Riemann solver," Shock Waves 4, 25–34, 1994.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{
    CELL_EQUIL, CELL_FLUID, CELL_MOVING, CELL_SOLID, CELL_TEMP_FIXED, EQUIL_FACE_MASK, EQUIL_FACE_SHIFT,
    EQUIL_FARFIELD, EQUIL_MODE_MASK, EQUIL_PRESS_OUTLET, EQUIL_SUPERSONIC_OUTFLOW, EQUIL_VEL_INLET, MASK_BOUNDARY,
    POROUS_MASK, POROUS_SHIFT,
};
use crate::host::engine::FaceConfig;
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, LATTICE_D2Q9, LATTICE_D3Q19, MhdCfg, TRANGE_NAN_SENTINEL, box_dispatch,
    cell_dispatch, decode_temp_minmax_bits, esoteric_slot, lattice_cx, lattice_cy, lattice_cz,
    lattice_neighbor_indices, lattice_neighbor_indices_linear, lattice_q, lattice_w, load_neighbor_idx,
    solve_mhd_guo, solve_porous_mhd_guo, store_neighbor_idx,
};
use crate::lattice::opposite;

/// Number of `f32` entries per face in `face_bc` (`[rho, ux, uy, uz, t_tilde]` for faces `0..6`).
pub const COMP_FACE_BC_STRIDE: usize = 5;
/// Total `f32` count in the GPU `face_bc` table (`6 * 5 = 30`).
pub const COMP_FACE_BC_LEN: usize = 6 * COMP_FACE_BC_STRIDE;

/// Per-cell compressible buffer footprint (`t_buf`, `comp_e`, `comp_ss`, `comp_rho_tmp`,
/// `comp_u_tmp` (3 floats), `comp_t_tmp`, `comp_e_tmp`) in bytes/cell.
pub const COMP_BYTES_PER_CELL: u64 = 36;

/// Compressible ideal-gas Navier–Stokes–Fourier configuration (`INIT comp=1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressibleCfg {
    pub enabled: bool,
    /// Heat-capacity ratio `gamma = c_p / c_v` (`[1.02, 1.67]`, default `1.4`).
    pub gamma: f32,
    /// Prandtl number `Pr = mu * c_p / k` (`> 0`, default `0.71`).
    pub pr: f32,
    /// Lattice reference temperature `theta0 = c_{0,lat}^2 / gamma` (`(0, 0.35]`, default `1/3`).
    pub theta0: f32,
    /// Normalized Sutherland constant `S / T0` (`0.0` disables Sutherland law).
    pub suth: f32,
}

impl Default for CompressibleCfg {
    fn default() -> Self {
        Self { enabled: false, gamma: 1.4, pr: 0.71, theta0: 1.0 / 3.0, suth: 0.0 }
    }
}

impl CompressibleCfg {
    /// Selects the 2nd-order Van Leer MUSCL-HLLC/HLLE FVM mode for cold supersonic/hypersonic
    /// regimes (`theta0 <= 0.08`), keeping the hybrid LBM + HRR path for `theta0 > 0.08`.
    #[inline]
    pub fn use_hllc(&self) -> bool {
        self.enabled && self.theta0 <= 0.08_f32
    }

    /// Reference dynamic viscosity `mu0` at `(rho = 1, T_tilde = 1)` matching `tau0`.
    #[inline]
    pub fn mu0(self, tau0: f32) -> f32 {
        (tau0 - 0.5_f32).max(0.0_f32) * self.theta0
    }

    /// Lower lattice temperature bound `0.05 * theta0`.
    #[inline]
    pub fn theta_min(self) -> f32 {
        0.05_f32 * self.theta0
    }

    /// Upper lattice temperature bound `min(0.42, 60.0 * theta0)`.
    #[inline]
    pub fn theta_max(self) -> f32 {
        (60.0_f32 * self.theta0).min(0.42_f32)
    }

    /// Packs `(rho, ux, uy, uz, temp)` from the 6 domain faces into the 30-float GPU buffer.
    pub fn pack_face_bc(faces: &[FaceConfig; 6]) -> [f32; COMP_FACE_BC_LEN] {
        let mut out = [0.0_f32; COMP_FACE_BC_LEN];
        for (f, fc) in faces.iter().enumerate() {
            let b = f * COMP_FACE_BC_STRIDE;
            out[b] = fc.rho.max(0.02_f32);
            out[b + 1] = fc.ux;
            out[b + 2] = fc.uy;
            out[b + 3] = fc.uz;
            out[b + 4] = fc.temp.max(0.05_f32);
        }
        out
    }

    /// Initializes total energy buffer `comp_e` on host from `(rho, u, t_buf)`.
    pub fn init_energy_host(self, rho: &[f32], u: &[f32], t_buf: &[f32]) -> Vec<f32> {
        let n = rho.len();
        let inv_gm1 = 1.0_f32 / (self.gamma - 1.0_f32);
        let th_min = self.theta_min();
        let th_max = self.theta_max();
        let mut e = Vec::with_capacity(n);
        for i in 0..n {
            let r = rho[i].max(0.02_f32);
            let ux = u[i];
            let uy = u[n + i];
            let uz = u[2 * n + i];
            let th = (t_buf[i] * self.theta0).clamp(th_min, th_max);
            e.push(r * (th * inv_gm1 + 0.5_f32 * (ux * ux + uy * uy + uz * uz)));
        }
        e
    }
}

/// Packs 6 face boundary states into the 30-float `face_bc` buffer.
#[inline]
pub fn build_comp_face_bc(faces: &[FaceConfig; 6]) -> [f32; COMP_FACE_BC_LEN] {
    CompressibleCfg::pack_face_bc(faces)
}

// ============================================================================
// Shared host/device algebraic helpers
// ============================================================================

/// Rest weight `w_i(theta)` for `D2Q9`, `D3Q19` (folded), and `D3Q27` on host.
#[inline]
pub fn comp_w_theta_host(lattice: u32, i: usize, theta: f32) -> f32 {
    let om = 1.0_f32 - theta;
    let cx = lattice_cx(lattice, i).abs();
    let cy = lattice_cy(lattice, i).abs();
    let cz = lattice_cz(lattice, i).abs();
    let speed2 = cx + cy + cz;
    if lattice == LATTICE_D2Q9 {
        match speed2 {
            0 => om * om,
            1 => 0.5_f32 * theta * om,
            _ => 0.25_f32 * theta * theta,
        }
    } else if lattice == LATTICE_D3Q19 {
        let th2 = theta * theta;
        let th3 = th2 * theta;
        match speed2 {
            0 => om * om * om + th3,
            1 => 0.5_f32 * theta * om * om - 0.5_f32 * th3,
            _ => 0.25_f32 * th2,
        }
    } else {
        match speed2 {
            0 => om * om * om,
            1 => 0.5_f32 * theta * om * om,
            2 => 0.25_f32 * theta * theta * om,
            _ => 0.125_f32 * theta * theta * theta,
        }
    }
}

/// Returns L1 speed shell `|cx| + |cy| + |cz|` (`0..=3`) for direction `i`.
#[inline]
pub const fn comp_speed2(lattice: u32, i: usize) -> i32 {
    lattice_cx(lattice, i).abs() + lattice_cy(lattice, i).abs() + lattice_cz(lattice, i).abs()
}

/// Device rest weight `w_i(theta)` matching `D2Q9`, folded `D3Q19`, and `D3Q27`.
#[cube]
pub fn comp_w_theta(#[comptime] lattice: u32, #[comptime] speed2: i32, theta: f32) -> f32 {
    let om = 1.0_f32 - theta;
    if comptime!(lattice == LATTICE_D2Q9) {
        if comptime!(speed2 == 0) {
            om * om
        } else if comptime!(speed2 == 1) {
            0.5_f32 * theta * om
        } else {
            0.25_f32 * theta * theta
        }
    } else if comptime!(lattice == LATTICE_D3Q19) {
        let th2 = theta * theta;
        let th3 = th2 * theta;
        if comptime!(speed2 == 0) {
            om * om * om + th3
        } else if comptime!(speed2 == 1) {
            0.5_f32 * theta * om * om - 0.5_f32 * th3
        } else {
            0.25_f32 * th2
        }
    } else if comptime!(speed2 == 0) {
        om * om * om
    } else if comptime!(speed2 == 1) {
        0.5_f32 * theta * om * om
    } else if comptime!(speed2 == 2) {
        0.25_f32 * theta * theta * om
    } else {
        0.125_f32 * theta * theta * theta
    }
}

#[cube]
fn comp_phi_1d(u: f32, th: f32, #[comptime] c: i32) -> f32 {
    let base = u * u + th;
    if comptime!(c == 0) {
        1.0_f32 - base
    } else if comptime!(c == 1) {
        0.5_f32 * (u + base)
    } else {
        0.5_f32 * (-u + base)
    }
}

const fn comp_psi_const(c: i32) -> f32 {
    if c == 0 { -1.0_f32 } else { 0.5_f32 }
}

const fn comp_eta_const(c: i32) -> f32 {
    if c == 0 {
        0.0_f32
    } else if c == 1 {
        0.5_f32
    } else {
        -0.5_f32
    }
}

/// Folds the 8 corner entries `(|sx|=|sy|=|sz|=1)` of a 27-velocity factorized moment
/// into the 19-velocity `D3Q19` distribution using `(a0, a1, a2) = (+1, -1, +1)`
/// (preserves 0th, 1st, all 6 2nd, and all 9 non-corner 3rd moments identically).
#[cube]
fn comp_fold_d3q19(
    out: &mut Array<f32>,
    ppx: f32,
    pmx: f32,
    ppy: f32,
    pmy: f32,
    ppz: f32,
    pmz: f32,
    scale: f32,
) {
    // 8 corners `(sx, sy, sz)` in `{-1, +1}^3`
    let q_ppp = scale * ppx * ppy * ppz;
    let q_mmm = scale * pmx * pmy * pmz;
    let q_ppm = scale * ppx * ppy * pmz;
    let q_mmp = scale * pmx * pmy * ppz;
    let q_pmp = scale * ppx * pmy * ppz;
    let q_mpm = scale * pmx * ppy * pmz;
    let q_mpp = scale * pmx * ppy * ppz;
    let q_pmm = scale * ppx * pmy * pmz;

    // Rest `(0, 0, 0)` -> index 0
    out[0usize] += q_ppp + q_mmm + q_ppm + q_mmp + q_pmp + q_mpm + q_mpp + q_pmm;
    // Axes `(±1, 0, 0)` -> 1, 2
    out[1usize] -= q_ppp + q_ppm + q_pmp + q_pmm;
    out[2usize] -= q_mmm + q_mmp + q_mpm + q_mpp;
    // Axes `(0, ±1, 0)` -> 3, 4
    out[3usize] -= q_ppp + q_ppm + q_mpm + q_mpp;
    out[4usize] -= q_mmm + q_mmp + q_pmp + q_pmm;
    // Axes `(0, 0, ±1)` -> 5, 6
    out[5usize] -= q_ppp + q_mmp + q_pmp + q_mpp;
    out[6usize] -= q_mmm + q_ppm + q_mpm + q_pmm;
    // XY edges: (+1,+1)->7, (-1,-1)->8, (+1,-1)->9, (-1,+1)->10
    out[7usize] += q_ppp + q_ppm;
    out[8usize] += q_mmm + q_mmp;
    out[9usize] += q_pmp + q_pmm;
    out[10usize] += q_mpm + q_mpp;
    // XZ edges: (+1,+1)->11, (-1,-1)->12, (+1,-1)->13, (-1,+1)->14
    out[11usize] += q_ppp + q_pmp;
    out[12usize] += q_mmm + q_mpm;
    out[13usize] += q_ppm + q_pmm;
    out[14usize] += q_mmp + q_mpp;
    // YZ edges: (+1,+1)->15, (-1,-1)->16, (+1,-1)->17, (-1,+1)->18
    out[15usize] += q_ppp + q_mpp;
    out[16usize] += q_mmm + q_pmm;
    out[17usize] += q_ppm + q_mpm;
    out[18usize] += q_mmp + q_pmp;
}

/// Computes the shifted factorized variable-temperature equilibrium `f_eq - w_i`
/// for all `Q` directions into `out` (`D2Q9`, folded `D3Q19`, or `D3Q27`).
#[cube]
pub fn calc_feq_comp_shifted(
    out: &mut Array<f32>,
    rho: f32,
    ux: f32,
    uy: f32,
    uz: f32,
    th: f32,
    #[comptime] lattice: u32,
) {
    let q = comptime!(lattice_q(lattice));
    let p0x = comp_phi_1d(ux, th, 0);
    let ppx = comp_phi_1d(ux, th, 1);
    let pmx = comp_phi_1d(ux, th, -1);
    let p0y = comp_phi_1d(uy, th, 0);
    let ppy = comp_phi_1d(uy, th, 1);
    let pmy = comp_phi_1d(uy, th, -1);
    let p0z = comp_phi_1d(uz, th, 0);
    let ppz = comp_phi_1d(uz, th, 1);
    let pmz = comp_phi_1d(uz, th, -1);

    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i));
        let cy = comptime!(lattice_cy(lattice, i));
        let cz = comptime!(lattice_cz(lattice, i));
        let px = if comptime!(cx == 0) {
            p0x
        } else if comptime!(cx == 1) {
            ppx
        } else {
            pmx
        };
        let py = if comptime!(cy == 0) {
            p0y
        } else if comptime!(cy == 1) {
            ppy
        } else {
            pmy
        };
        let val = if comptime!(lattice == LATTICE_D2Q9) {
            rho * px * py
        } else {
            let pz = if comptime!(cz == 0) {
                p0z
            } else if comptime!(cz == 1) {
                ppz
            } else {
                pmz
            };
            rho * px * py * pz
        };
        out[i] = val;
    }

    if comptime!(lattice == LATTICE_D3Q19) {
        comp_fold_d3q19(out, ppx, pmx, ppy, pmy, ppz, pmz, rho);
    }

    #[unroll]
    for i in 0usize..q {
        let w = comptime!(lattice_w(lattice, i));
        out[i] -= w;
    }
}

/// Projects symmetric non-equilibrium stress tensor `P = (pxx, pyy, pzz, pxy, pxz, pyz)`
/// onto discrete populations using the factorized `(psi, eta, phi)` basis with zero
/// division by `theta` or `theta^2`, folding corners identically for `D3Q19`.
#[cube]
pub fn comp_project_pi_2nd(
    out: &mut Array<f32>,
    ux: f32,
    uy: f32,
    uz: f32,
    th: f32,
    pxx: f32,
    pyy: f32,
    pzz: f32,
    pxy: f32,
    pxz: f32,
    pyz: f32,
    #[comptime] lattice: u32,
) {
    let q = comptime!(lattice_q(lattice));
    let _ = ux;
    let _ = uy;
    let _ = uz;
    // Zero-velocity positive transverse weights preserve zero 0th/1st moments and exact 2nd
    // moment `Pi^(1)` across D2Q9, D3Q27, and corner-folded D3Q19 without negative supersonic weights.
    let p0 = 1.0_f32 - th;
    let pp = 0.5_f32 * th;
    let pm = pp;
    let p0x = p0;
    let ppx = pp;
    let pmx = pm;
    let p0y = p0;
    let ppy = pp;
    let pmy = pm;
    let p0z = p0;
    let ppz = pp;
    let pmz = pm;

    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i));
        let cy = comptime!(lattice_cy(lattice, i));
        let cz = comptime!(lattice_cz(lattice, i));
        let px = if comptime!(cx == 0) {
            p0x
        } else if comptime!(cx == 1) {
            ppx
        } else {
            pmx
        };
        let py = if comptime!(cy == 0) {
            p0y
        } else if comptime!(cy == 1) {
            ppy
        } else {
            pmy
        };
        let sx = comptime!(comp_psi_const(cx));
        let sy = comptime!(comp_psi_const(cy));
        let ex = comptime!(comp_eta_const(cx));
        let ey = comptime!(comp_eta_const(cy));
        if comptime!(lattice == LATTICE_D2Q9) {
            out[i] = pxx * sx * py + pyy * px * sy + pxy * ex * ey;
        } else {
            let pz = if comptime!(cz == 0) {
                p0z
            } else if comptime!(cz == 1) {
                ppz
            } else {
                pmz
            };
            let sz = comptime!(comp_psi_const(cz));
            let ez = comptime!(comp_eta_const(cz));
            out[i] = pxx * sx * py * pz
                + pyy * px * sy * pz
                + pzz * px * py * sz
                + pxy * ex * ey * pz
                + pxz * ex * py * ez
                + pyz * px * ey * ez;
        }
    }

    if comptime!(lattice == LATTICE_D3Q19) {
        // On corners `(|sx|=|sy|=|sz|=1)`, `psi_c = 0.5` and `eta_c = 0.5 * c`.
        comp_fold_d3q19(out, 0.5_f32, 0.5_f32, ppy, pmy, ppz, pmz, pxx);
        comp_fold_d3q19(out, ppx, pmx, 0.5_f32, 0.5_f32, ppz, pmz, pyy);
        comp_fold_d3q19(out, ppx, pmx, ppy, pmy, 0.5_f32, 0.5_f32, pzz);
        comp_fold_d3q19(out, 0.5_f32, -0.5_f32, 0.5_f32, -0.5_f32, ppz, pmz, pxy);
        comp_fold_d3q19(out, 0.5_f32, -0.5_f32, ppy, pmy, 0.5_f32, -0.5_f32, pxz);
        comp_fold_d3q19(out, ppx, pmx, 0.5_f32, -0.5_f32, 0.5_f32, -0.5_f32, pyz);
    }
}

#[cube]
fn comp_mu_sutherland(mu0: f32, t_tilde: f32, suth: f32) -> f32 {
    if suth > 0.0_f32 {
        let tt = t_tilde.max(1.0e-4_f32);
        mu0 * tt * tt.sqrt() * (1.0_f32 + suth) / (tt + suth)
    } else {
        mu0
    }
}

#[cube]
fn comp_tau_eff(mu0: f32, rho: f32, th: f32, theta0: f32, suth: f32, s_shock: f32) -> f32 {
    let t_tilde = (th / theta0.max(1.0e-6_f32)).max(1.0e-4_f32);
    let mu_lat = comp_mu_sutherland(mu0, t_tilde, suth);
    let tau_mol = (0.5_f32 + mu_lat / (rho * th).max(1.0e-6_f32)).clamp(0.5001_f32, 5.0_f32);
    let boost = (0.90_f32 - tau_mol).max(0.0_f32);
    tau_mol + s_shock * boost
}

#[cube]
fn comp_total_energy(rho: f32, ux: f32, uy: f32, uz: f32, th: f32, inv_gm1: f32) -> f32 {
    rho * (th * inv_gm1 + 0.5_f32 * (ux * ux + uy * uy + uz * uz))
}

#[cube]
fn comp_theta_from_e(rho: f32, ux: f32, uy: f32, uz: f32, e_tot: f32, gm1: f32, th_min: f32, th_max: f32) -> f32 {
    let e_spec = e_tot / rho.max(1.0e-6_f32);
    let ke_spec = 0.5_f32 * (ux * ux + uy * uy + uz * uz);
    (gm1 * (e_spec - ke_spec)).clamp(th_min, th_max)
}

#[cube]
fn comp_neighbor_theta(
    idx: usize,
    r_i: f32,
    uxi: f32,
    uyi: f32,
    uzi: f32,
    th_fallback: f32,
    flags: &[u32],
    t_buf: &[f32],
    comp_e_tmp: &[f32],
    gm1: f32,
    theta0: f32,
    th_min: f32,
    th_max: f32,
) -> f32 {
    let b_i = flags[idx] & comptime!(MASK_BOUNDARY);
    if b_i == comptime!(CELL_EQUIL) {
        (t_buf[idx] * theta0).clamp(th_min, th_max)
    } else if b_i == comptime!(CELL_SOLID) {
        if (flags[idx] & comptime!(CELL_TEMP_FIXED)) != 0u32 {
            (t_buf[idx] * theta0).clamp(th_min, th_max)
        } else {
            th_fallback
        }
    } else {
        comp_theta_from_e(r_i, uxi, uyi, uzi, comp_e_tmp[idx], gm1, th_min, th_max)
    }
}

#[cube]
fn comp_is_fluid_or_moving(flag: u32) -> bool {
    let bo = flag & comptime!(MASK_BOUNDARY);
    bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING)
}

#[cube]
fn comp_minmod(a: f32, b: f32) -> f32 {
    if a * b <= 0.0_f32 {
        0.0_f32
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

/// Van Leer (1974) slope limiter applied to consecutive differences `(dm, dp)`.
#[cube]
fn comp_van_leer_slope(dm: f32, dp: f32) -> f32 {
    let prod = dm * dp;
    if prod <= 0.0_f32 {
        0.0_f32
    } else {
        let s = dm + dp;
        if s.abs() < 1.0e-18_f32 { 0.0_f32 } else { 2.0_f32 * prod / s }
    }
}

/// Periodic index helper along `axis` (`0=X, 1=Y, 2=Z`) with `delta_code`
/// (`0 = -2, 1 = -1, 2 = +1, 3 = +2`).
#[cube]
fn comp_axis_index(
    x: u32,
    y: u32,
    z: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] axis: u32,
    #[comptime] delta_code: u32,
) -> usize {
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    if comptime!(axis == 0u32) {
        let xx = if comptime!(delta_code == 2u32) {
            if x + 1u32 >= nx { 0u32 } else { x + 1u32 }
        } else if comptime!(delta_code == 1u32) {
            if x == 0u32 { nx - 1u32 } else { x - 1u32 }
        } else if comptime!(delta_code == 3u32) {
            if x + 2u32 >= nx { x + 2u32 - nx } else { x + 2u32 }
        } else if x < 2u32 {
            x + nx - 2u32
        } else {
            x - 2u32
        };
        (z as usize * ny_u + y as usize) * nx_u + xx as usize
    } else if comptime!(axis == 1u32) {
        let yy = if comptime!(delta_code == 2u32) {
            if y + 1u32 >= ny { 0u32 } else { y + 1u32 }
        } else if comptime!(delta_code == 1u32) {
            if y == 0u32 { ny - 1u32 } else { y - 1u32 }
        } else if comptime!(delta_code == 3u32) {
            if y + 2u32 >= ny { y + 2u32 - ny } else { y + 2u32 }
        } else if y < 2u32 {
            y + ny - 2u32
        } else {
            y - 2u32
        };
        (z as usize * ny_u + yy as usize) * nx_u + x as usize
    } else {
        let zz = if comptime!(delta_code == 2u32) {
            if z + 1u32 >= nz { 0u32 } else { z + 1u32 }
        } else if comptime!(delta_code == 1u32) {
            if z == 0u32 { nz - 1u32 } else { z - 1u32 }
        } else if comptime!(delta_code == 3u32) {
            if z + 2u32 >= nz { z + 2u32 - nz } else { z + 2u32 }
        } else if z < 2u32 {
            z + nz - 2u32
        } else {
            z - 2u32
        };
        (zz as usize * ny_u + y as usize) * nx_u + x as usize
    }
}

/// Evaluates viscous stress row `(tau_{ax, x}, tau_{ax, y}, tau_{ax, z})` and viscous work
/// `tau_{ax} . u_f` at face between `m0` and `m1`.
#[cube]
fn comp_face_viscous_row(
    x: u32,
    y: u32,
    z: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    m0: usize,
    m1: usize,
    u_src: &[f32],
    n_cells: usize,
    mu_f: f32,
    #[comptime] axis: u32,
    #[comptime] is_3d: bool,
) -> (f32, f32, f32, f32) {
    // Normal velocity gradient along `axis` (exact centered difference at the face).
    let dux_dn = u_src[m1] - u_src[m0];
    let duy_dn = u_src[n_cells + m1] - u_src[n_cells + m0];
    let mut duz_dn = 0.0_f32;
    if comptime!(is_3d) {
        duz_dn = u_src[2usize * n_cells + m1] - u_src[2usize * n_cells + m0];
    }

    let mut dux_dx = 0.0_f32;
    let mut duy_dx = 0.0_f32;
    let mut duz_dx = 0.0_f32;
    let mut dux_dy = 0.0_f32;
    let mut duy_dy = 0.0_f32;
    let mut duz_dy = 0.0_f32;
    let mut dux_dz = 0.0_f32;
    let mut duy_dz = 0.0_f32;
    let mut duz_dz = 0.0_f32;

    if comptime!(axis == 0u32) {
        dux_dx = dux_dn;
        duy_dx = duy_dn;
        duz_dx = duz_dn;
        let x1 = if x + 1u32 >= nx { 0u32 } else { x + 1u32 };
        let m0p = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 2u32);
        let m0m = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 1u32);
        let m1p = comp_axis_index(x1, y, z, nx, ny, nz, 1u32, 2u32);
        let m1m = comp_axis_index(x1, y, z, nx, ny, nz, 1u32, 1u32);
        dux_dy = 0.25_f32 * ((u_src[m0p] - u_src[m0m]) + (u_src[m1p] - u_src[m1m]));
        duy_dy = 0.25_f32
            * ((u_src[n_cells + m0p] - u_src[n_cells + m0m]) + (u_src[n_cells + m1p] - u_src[n_cells + m1m]));
        if comptime!(is_3d) {
            let m0zp = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 2u32);
            let m0zm = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 1u32);
            let m1zp = comp_axis_index(x1, y, z, nx, ny, nz, 2u32, 2u32);
            let m1zm = comp_axis_index(x1, y, z, nx, ny, nz, 2u32, 1u32);
            dux_dz = 0.25_f32 * ((u_src[m0zp] - u_src[m0zm]) + (u_src[m1zp] - u_src[m1zm]));
            duz_dz = 0.25_f32
                * ((u_src[2usize * n_cells + m0zp] - u_src[2usize * n_cells + m0zm])
                    + (u_src[2usize * n_cells + m1zp] - u_src[2usize * n_cells + m1zm]));
        }
    } else if comptime!(axis == 1u32) {
        dux_dy = dux_dn;
        duy_dy = duy_dn;
        duz_dy = duz_dn;
        let y1 = if y + 1u32 >= ny { 0u32 } else { y + 1u32 };
        let m0p = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 2u32);
        let m0m = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 1u32);
        let m1p = comp_axis_index(x, y1, z, nx, ny, nz, 0u32, 2u32);
        let m1m = comp_axis_index(x, y1, z, nx, ny, nz, 0u32, 1u32);
        dux_dx = 0.25_f32 * ((u_src[m0p] - u_src[m0m]) + (u_src[m1p] - u_src[m1m]));
        duy_dx = 0.25_f32
            * ((u_src[n_cells + m0p] - u_src[n_cells + m0m]) + (u_src[n_cells + m1p] - u_src[n_cells + m1m]));
        if comptime!(is_3d) {
            let m0zp = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 2u32);
            let m0zm = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 1u32);
            let m1zp = comp_axis_index(x, y1, z, nx, ny, nz, 2u32, 2u32);
            let m1zm = comp_axis_index(x, y1, z, nx, ny, nz, 2u32, 1u32);
            duy_dz = 0.25_f32
                * ((u_src[n_cells + m0zp] - u_src[n_cells + m0zm])
                    + (u_src[n_cells + m1zp] - u_src[n_cells + m1zm]));
            duz_dz = 0.25_f32
                * ((u_src[2usize * n_cells + m0zp] - u_src[2usize * n_cells + m0zm])
                    + (u_src[2usize * n_cells + m1zp] - u_src[2usize * n_cells + m1zm]));
        }
    } else {
        dux_dz = dux_dn;
        duy_dz = duy_dn;
        duz_dz = duz_dn;
        let z1 = if z + 1u32 >= nz { 0u32 } else { z + 1u32 };
        let m0xp = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 2u32);
        let m0xm = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 1u32);
        let m1xp = comp_axis_index(x, y, z1, nx, ny, nz, 0u32, 2u32);
        let m1xm = comp_axis_index(x, y, z1, nx, ny, nz, 0u32, 1u32);
        dux_dx = 0.25_f32 * ((u_src[m0xp] - u_src[m0xm]) + (u_src[m1xp] - u_src[m1xm]));
        duz_dx = 0.25_f32
            * ((u_src[2usize * n_cells + m0xp] - u_src[2usize * n_cells + m0xm])
                + (u_src[2usize * n_cells + m1xp] - u_src[2usize * n_cells + m1xm]));
        let m0yp = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 2u32);
        let m0ym = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 1u32);
        let m1yp = comp_axis_index(x, y, z1, nx, ny, nz, 1u32, 2u32);
        let m1ym = comp_axis_index(x, y, z1, nx, ny, nz, 1u32, 1u32);
        duy_dy = 0.25_f32
            * ((u_src[n_cells + m0yp] - u_src[n_cells + m0ym]) + (u_src[n_cells + m1yp] - u_src[n_cells + m1ym]));
        duz_dy = 0.25_f32
            * ((u_src[2usize * n_cells + m0yp] - u_src[2usize * n_cells + m0ym])
                + (u_src[2usize * n_cells + m1yp] - u_src[2usize * n_cells + m1ym]));
    }

    let div_u = dux_dx + duy_dy + duz_dz;
    let two_thirds = 0.6666667_f32;
    let ufx = 0.5_f32 * (u_src[m0] + u_src[m1]);
    let ufy = 0.5_f32 * (u_src[n_cells + m0] + u_src[n_cells + m1]);
    let mut ufz = 0.0_f32;
    if comptime!(is_3d) {
        ufz = 0.5_f32 * (u_src[2usize * n_cells + m0] + u_src[2usize * n_cells + m1]);
    }

    if comptime!(axis == 0u32) {
        let txx = mu_f * (2.0_f32 * dux_dx - two_thirds * div_u);
        let txy = mu_f * (dux_dy + duy_dx);
        let txz = mu_f * (dux_dz + duz_dx);
        (txx, txy, txz, txx * ufx + txy * ufy + txz * ufz)
    } else if comptime!(axis == 1u32) {
        let tyx = mu_f * (duy_dx + dux_dy);
        let tyy = mu_f * (2.0_f32 * duy_dy - two_thirds * div_u);
        let tyz = mu_f * (duy_dz + duz_dy);
        (tyx, tyy, tyz, tyx * ufx + tyy * ufy + tyz * ufz)
    } else {
        let tzx = mu_f * (duz_dx + dux_dz);
        let tzy = mu_f * (duz_dy + duy_dz);
        let tzz = mu_f * (2.0_f32 * duz_dz - two_thirds * div_u);
        (tzx, tzy, tzz, tzx * ufx + tzy * ufy + tzz * ufz)
    }
}

/// 1D HLLC approximate Riemann solver (Toro, Spruce & Speares 1994) returning
/// `(f_rho, f_mn, f_mt1, f_mt2, f_e)` for ideal gas with `p = rho * theta`.
#[cube]
fn comp_hllc_1d(
    rl: f32,
    unl: f32,
    ut1l: f32,
    ut2l: f32,
    thl: f32,
    rr: f32,
    unr: f32,
    ut1r: f32,
    ut2r: f32,
    thr: f32,
    gamma: f32,
    inv_gm1: f32,
) -> (f32, f32, f32, f32, f32) {
    let pl = rl * thl;
    let pr = rr * thr;
    let cl = (gamma * thl).max(1.0e-12_f32).sqrt();
    let cr = (gamma * thr).max(1.0e-12_f32).sqrt();
    let el = rl * (thl * inv_gm1 + 0.5_f32 * (unl * unl + ut1l * ut1l + ut2l * ut2l));
    let er = rr * (thr * inv_gm1 + 0.5_f32 * (unr * unr + ut1r * ut1r + ut2r * ut2r));
    let sl = (unl - cl).min(unr - cr);
    let sr = (unl + cl).max(unr + cr);

    if sl >= 0.0_f32 {
        (rl * unl, rl * unl * unl + pl, rl * unl * ut1l, rl * unl * ut2l, unl * (el + pl))
    } else if sr <= 0.0_f32 {
        (rr * unr, rr * unr * unr + pr, rr * unr * ut1r, rr * unr * ut2r, unr * (er + pr))
    } else {
        let denom = rl * (sl - unl) - rr * (sr - unr);
        let s_star_raw = if denom.abs() < 1.0e-12_f32 {
            0.5_f32 * (unl + unr)
        } else {
            (pr - pl + rl * unl * (sl - unl) - rr * unr * (sr - unr)) / denom
        };
        let span = (sr - sl).max(1.0e-12_f32);
        let s_star = s_star_raw.clamp(sl + 1.0e-4_f32 * span, sr - 1.0e-4_f32 * span);
        if s_star >= 0.0_f32 {
            let dl = (sl - unl).min(-1.0e-6_f32);
            let dls = (sl - s_star).min(-1.0e-6_f32);
            let fac = rl * dl / dls;
            let e_star = fac * (el / rl + (s_star - unl) * (s_star + pl / (rl * dl)));
            (
                rl * unl + sl * (fac - rl),
                rl * unl * unl + pl + sl * (fac * s_star - rl * unl),
                rl * unl * ut1l + sl * (fac * ut1l - rl * ut1l),
                rl * unl * ut2l + sl * (fac * ut2l - rl * ut2l),
                unl * (el + pl) + sl * (e_star - el),
            )
        } else {
            let dr_w = (sr - unr).max(1.0e-6_f32);
            let drs = (sr - s_star).max(1.0e-6_f32);
            let fac = rr * dr_w / drs;
            let e_star = fac * (er / rr + (s_star - unr) * (s_star + pr / (rr * dr_w)));
            (
                rr * unr + sr * (fac - rr),
                rr * unr * unr + pr + sr * (fac * s_star - rr * unr),
                rr * unr * ut1r + sr * (fac * ut1r - rr * ut1r),
                rr * unr * ut2r + sr * (fac * ut2r - rr * ut2r),
                unr * (er + pr) + sr * (e_star - er),
            )
        }
    }
}

/// Evaluates one positive face `(m0, m1)` along `axis` with 2nd-order Van Leer MUSCL-HLLC
/// flux, HLLE shock carbuncle blending (Einfeldt 1988), molecular Sutherland viscous stress,
/// Fourier heat conduction, and exact solid-wall Riemann pressure / half-cell viscous traction.
/// Returns full conservative flux `(f_rho, f_jx, f_jy, f_jz, f_e)`.
#[cube]
fn comp_face_flux_hllc(
    x: u32,
    y: u32,
    z: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    m_prev: usize,
    m0: usize,
    m1: usize,
    m_next: usize,
    flags: &[u32],
    rho_tmp: &[f32],
    u_tmp: &[f32],
    t_buf: &[f32],
    ss_buf: &[f32],
    mu0: f32,
    gamma: f32,
    pr: f32,
    theta0: f32,
    suth: f32,
    th_min: f32,
    th_max: f32,
    #[comptime] axis: u32,
    #[comptime] is_3d: bool,
) -> (f32, f32, f32, f32, f32) {
    let n_cells = flags.len();
    let f0 = flags[m0];
    let f1 = flags[m1];
    let bo0 = f0 & comptime!(MASK_BOUNDARY);
    let bo1 = f1 & comptime!(MASK_BOUNDARY);
    let is_solid0 = bo0 == comptime!(CELL_SOLID);
    let is_solid1 = bo1 == comptime!(CELL_SOLID);
    let gm1 = gamma - 1.0_f32;
    let inv_gm1 = 1.0_f32 / gm1;
    let k_cap_c = if comptime!(is_3d) { 0.14_f32 } else { 0.22_f32 };
    let inv_th0 = 1.0_f32 / theta0.max(1.0e-6_f32);

    if is_solid0 || is_solid1 {
        if is_solid0 && is_solid1 {
            (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32)
        } else {
            let mi = if is_solid1 { m0 } else { m1 };
            let ms = if is_solid1 { m1 } else { m0 };
            let ri = rho_tmp[mi].max(0.02_f32);
            let uxi = u_tmp[mi];
            let uyi = u_tmp[n_cells + mi];
            let mut uzi = 0.0_f32;
            if comptime!(is_3d) {
                uzi = u_tmp[2usize * n_cells + mi];
            }
            let thi = (t_buf[mi] * theta0).clamp(th_min, th_max);

            let uwx = u_tmp[ms];
            let uwy = u_tmp[n_cells + ms];
            let mut uwz = 0.0_f32;
            if comptime!(is_3d) {
                uwz = u_tmp[2usize * n_cells + ms];
            }

            let uni = if comptime!(axis == 0u32) {
                uxi
            } else if comptime!(axis == 1u32) {
                uyi
            } else {
                uzi
            };
            let ut1i = if comptime!(axis == 0u32) { uyi } else { uxi };
            let ut2i = if comptime!(axis == 2u32) { uyi } else { uzi };
            let uwn = if comptime!(axis == 0u32) {
                uwx
            } else if comptime!(axis == 1u32) {
                uwy
            } else {
                uwz
            };
            let uwt1 = if comptime!(axis == 0u32) { uwy } else { uwx };
            let uwt2 = if comptime!(axis == 2u32) { uwy } else { uwz };

            let un_rel = uni - uwn;
            let p_star = if is_solid1 {
                let (_, ps, _, _, _) =
                    comp_hllc_1d(ri, un_rel, 0.0_f32, 0.0_f32, thi, ri, -un_rel, 0.0_f32, 0.0_f32, thi, gamma, inv_gm1);
                ps
            } else {
                let (_, ps, _, _, _) =
                    comp_hllc_1d(ri, -un_rel, 0.0_f32, 0.0_f32, thi, ri, un_rel, 0.0_f32, 0.0_f32, thi, gamma, inv_gm1);
                ps
            };

            let mu_w = comp_mu_sutherland(mu0, thi * inv_th0, suth).min(0.12_f32 * ri);
            let du_n = if is_solid1 { 2.0_f32 * (uwn - uni) } else { 2.0_f32 * (uni - uwn) };
            let du_t1 = if is_solid1 { 2.0_f32 * (uwt1 - ut1i) } else { 2.0_f32 * (ut1i - uwt1) };
            let du_t2 = if is_solid1 { 2.0_f32 * (uwt2 - ut2i) } else { 2.0_f32 * (ut2i - uwt2) };
            let tau_nn = mu_w * 1.3333334_f32 * du_n;
            let tau_nt1 = mu_w * du_t1;
            let tau_nt2 = mu_w * du_t2;
            let f_mn = p_star - tau_nn;
            let f_mt1 = -tau_nt1;
            let f_mt2 = -tau_nt2;

            let mut fe_cond = 0.0_f32;
            if is_solid1 && (f1 & comptime!(CELL_TEMP_FIXED)) != 0u32 {
                let thw = (t_buf[m1] * theta0).clamp(th_min, th_max);
                let k_raw = (gamma * inv_gm1) * mu_w / pr;
                let k_lim = k_raw.min(0.5_f32 * k_cap_c * ri * inv_gm1);
                fe_cond = -2.0_f32 * k_lim * (thw - thi);
            } else if is_solid0 && (f0 & comptime!(CELL_TEMP_FIXED)) != 0u32 {
                let thw = (t_buf[m0] * theta0).clamp(th_min, th_max);
                let k_raw = (gamma * inv_gm1) * mu_w / pr;
                let k_lim = k_raw.min(0.5_f32 * k_cap_c * ri * inv_gm1);
                fe_cond = 2.0_f32 * k_lim * (thw - thi);
            }
            let f_e = p_star * uwn - (tau_nn * uwn + tau_nt1 * uwt1 + tau_nt2 * uwt2) + fe_cond;

            if comptime!(axis == 0u32) {
                (0.0_f32, f_mn, f_mt1, f_mt2, f_e)
            } else if comptime!(axis == 1u32) {
                (0.0_f32, f_mt1, f_mn, f_mt2, f_e)
            } else {
                (0.0_f32, f_mt1, f_mt2, f_mn, f_e)
            }
        }
    } else {
        let r0 = rho_tmp[m0].max(0.02_f32);
        let r1 = rho_tmp[m1].max(0.02_f32);
        let ux0 = u_tmp[m0];
        let uy0 = u_tmp[n_cells + m0];
        let mut uz0 = 0.0_f32;
        if comptime!(is_3d) {
            uz0 = u_tmp[2usize * n_cells + m0];
        }
        let ux1 = u_tmp[m1];
        let uy1 = u_tmp[n_cells + m1];
        let mut uz1 = 0.0_f32;
        if comptime!(is_3d) {
            uz1 = u_tmp[2usize * n_cells + m1];
        }
        let th0 = (t_buf[m0] * theta0).clamp(th_min, th_max);
        let th1 = (t_buf[m1] * theta0).clamp(th_min, th_max);

        let un0 = if comptime!(axis == 0u32) {
            ux0
        } else if comptime!(axis == 1u32) {
            uy0
        } else {
            uz0
        };
        let ut1_0 = if comptime!(axis == 0u32) { uy0 } else { ux0 };
        let ut2_0 = if comptime!(axis == 2u32) { uy0 } else { uz0 };
        let un1 = if comptime!(axis == 0u32) {
            ux1
        } else if comptime!(axis == 1u32) {
            uy1
        } else {
            uz1
        };
        let ut1_1 = if comptime!(axis == 0u32) { uy1 } else { ux1 };
        let ut2_1 = if comptime!(axis == 2u32) { uy1 } else { uz1 };

        let sf = ss_buf[m0].max(ss_buf[m1]);
        let muscl_w = 1.0_f32 - sf;
        let ok_prev = comp_is_fluid_or_moving(flags[m_prev]) && bo0 != comptime!(CELL_EQUIL);
        let ok_next = comp_is_fluid_or_moving(flags[m_next]) && bo1 != comptime!(CELL_EQUIL);

        let mut rl = r0;
        let mut unl = un0;
        let mut ut1l = ut1_0;
        let mut ut2l = ut2_0;
        let mut thl = th0;
        if ok_prev && muscl_w > 0.0_f32 {
            let rp = rho_tmp[m_prev].max(0.02_f32);
            let uxp = u_tmp[m_prev];
            let uyp = u_tmp[n_cells + m_prev];
            let mut uzp = 0.0_f32;
            if comptime!(is_3d) {
                uzp = u_tmp[2usize * n_cells + m_prev];
            }
            let unp = if comptime!(axis == 0u32) {
                uxp
            } else if comptime!(axis == 1u32) {
                uyp
            } else {
                uzp
            };
            let ut1_p = if comptime!(axis == 0u32) { uyp } else { uxp };
            let ut2_p = if comptime!(axis == 2u32) { uyp } else { uzp };
            let thp = (t_buf[m_prev] * theta0).clamp(th_min, th_max);
            rl = (r0 + 0.5_f32 * muscl_w * comp_van_leer_slope(r0 - rp, r1 - r0)).max(0.02_f32);
            unl = un0 + 0.5_f32 * muscl_w * comp_van_leer_slope(un0 - unp, un1 - un0);
            ut1l = ut1_0 + 0.5_f32 * muscl_w * comp_van_leer_slope(ut1_0 - ut1_p, ut1_1 - ut1_0);
            ut2l = ut2_0 + 0.5_f32 * muscl_w * comp_van_leer_slope(ut2_0 - ut2_p, ut2_1 - ut2_0);
            thl = (th0 + 0.5_f32 * muscl_w * comp_van_leer_slope(th0 - thp, th1 - th0)).clamp(th_min, th_max);
        }

        let mut rr = r1;
        let mut unr = un1;
        let mut ut1r = ut1_1;
        let mut ut2r = ut2_1;
        let mut thr = th1;
        if ok_next && muscl_w > 0.0_f32 {
            let rn = rho_tmp[m_next].max(0.02_f32);
            let uxn = u_tmp[m_next];
            let uyn = u_tmp[n_cells + m_next];
            let mut uzn = 0.0_f32;
            if comptime!(is_3d) {
                uzn = u_tmp[2usize * n_cells + m_next];
            }
            let unn = if comptime!(axis == 0u32) {
                uxn
            } else if comptime!(axis == 1u32) {
                uyn
            } else {
                uzn
            };
            let ut1_n = if comptime!(axis == 0u32) { uyn } else { uxn };
            let ut2_n = if comptime!(axis == 2u32) { uyn } else { uzn };
            let thn = (t_buf[m_next] * theta0).clamp(th_min, th_max);
            rr = (r1 - 0.5_f32 * muscl_w * comp_van_leer_slope(r1 - r0, rn - r1)).max(0.02_f32);
            unr = un1 - 0.5_f32 * muscl_w * comp_van_leer_slope(un1 - un0, unn - un1);
            ut1r = ut1_1 - 0.5_f32 * muscl_w * comp_van_leer_slope(ut1_1 - ut1_0, ut1_n - ut1_1);
            ut2r = ut2_1 - 0.5_f32 * muscl_w * comp_van_leer_slope(ut2_1 - ut2_0, ut2_n - ut2_1);
            thr = (th1 - 0.5_f32 * muscl_w * comp_van_leer_slope(th1 - th0, thn - th1)).clamp(th_min, th_max);
        }

        let (mut f_r, mut f_mn, mut f_mt1, mut f_mt2, mut f_e) =
            comp_hllc_1d(rl, unl, ut1l, ut2l, thl, rr, unr, ut1r, ut2r, thr, gamma, inv_gm1);

        // HLLE carbuncle fix blended across strong shocks (`sf > 0.15`).
        if sf > 0.15_f32 {
            let cl = (gamma * thl).max(1.0e-12_f32).sqrt();
            let cr = (gamma * thr).max(1.0e-12_f32).sqrt();
            let sl0 = (unl - cl).min(unr - cr).min(0.0_f32);
            let sr0 = (unl + cl).max(unr + cr).max(0.0_f32);
            let span0 = sr0 - sl0;
            if span0 > 1.0e-12_f32 {
                let inv_span = 1.0_f32 / span0;
                let pl = rl * thl;
                let pr_v = rr * thr;
                let el = rl * (thl * inv_gm1 + 0.5_f32 * (unl * unl + ut1l * ut1l + ut2l * ut2l));
                let er = rr * (thr * inv_gm1 + 0.5_f32 * (unr * unr + ut1r * ut1r + ut2r * ut2r));
                let sl_sr = sl0 * sr0;
                let h_r = (sr0 * (rl * unl) - sl0 * (rr * unr) + sl_sr * (rr - rl)) * inv_span;
                let h_mn =
                    (sr0 * (rl * unl * unl + pl) - sl0 * (rr * unr * unr + pr_v) + sl_sr * (rr * unr - rl * unl))
                        * inv_span;
                let h_mt1 =
                    (sr0 * (rl * unl * ut1l) - sl0 * (rr * unr * ut1r) + sl_sr * (rr * ut1r - rl * ut1l)) * inv_span;
                let h_mt2 =
                    (sr0 * (rl * unl * ut2l) - sl0 * (rr * unr * ut2r) + sl_sr * (rr * ut2r - rl * ut2l)) * inv_span;
                let h_e =
                    (sr0 * (unl * (el + pl)) - sl0 * (unr * (er + pr_v)) + sl_sr * (er - el)) * inv_span;
                let b = (0.7_f32 * sf).min(1.0_f32);
                let omb = 1.0_f32 - b;
                f_r = omb * f_r + b * h_r;
                f_mn = omb * f_mn + b * h_mn;
                f_mt1 = omb * f_mt1 + b * h_mt1;
                f_mt2 = omb * f_mt2 + b * h_mt2;
                f_e = omb * f_e + b * h_e;
            }
        }

        let mut f_jx = 0.0_f32;
        let mut f_jy = 0.0_f32;
        let mut f_jz = 0.0_f32;
        if comptime!(axis == 0u32) {
            f_jx = f_mn;
            f_jy = f_mt1;
            f_jz = f_mt2;
        } else if comptime!(axis == 1u32) {
            f_jx = f_mt1;
            f_jy = f_mn;
            f_jz = f_mt2;
        } else {
            f_jx = f_mt1;
            f_jy = f_mt2;
            f_jz = f_mn;
        }

        let mu0_m = comp_mu_sutherland(mu0, th0 * inv_th0, suth);
        let mu1_m = comp_mu_sutherland(mu0, th1 * inv_th0, suth);
        let mu_f = (0.5_f32 * (mu0_m + mu1_m)).min(0.12_f32 * r0.min(r1));
        let (tx, ty, tz, vw) =
            comp_face_viscous_row(x, y, z, nx, ny, nz, m0, m1, u_tmp, n_cells, mu_f, axis, is_3d);
        f_jx -= tx;
        f_jy -= ty;
        f_jz -= tz;
        f_e -= vw;

        let k_f = ((gamma * inv_gm1) * mu_f / pr).min(0.14_f32 * r0.min(r1) * inv_gm1);
        f_e -= k_f * (th1 - th0);
        (f_r, f_jx, f_jy, f_jz, f_e)
    }
}

/// Evaluates one positive face `(m0, m1)` along `axis` returning
/// `(dF_rho, dF_jx, dF_jy, dF_jz, F_E)`.
/// `m_prev` is `m0 - 1`, `m_next` is `m1 + 1` along `axis` for 2nd-order MUSCL reconstruction.
#[cube]
fn comp_face_flux(
    x: u32,
    y: u32,
    z: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    m_prev: usize,
    m0: usize,
    m1: usize,
    m_next: usize,
    flags: &[u32],
    rho_tmp: &[f32],
    u_tmp: &[f32],
    t_buf: &[f32],
    ss_buf: &[f32],
    mu0: f32,
    gamma: f32,
    pr: f32,
    theta0: f32,
    suth: f32,
    th_min: f32,
    th_max: f32,
    #[comptime] axis: u32,
    #[comptime] is_3d: bool,
) -> (f32, f32, f32, f32, f32) {
    let n_cells = flags.len();
    let f0 = flags[m0];
    let f1 = flags[m1];
    let bo0 = f0 & comptime!(MASK_BOUNDARY);
    let bo1 = f1 & comptime!(MASK_BOUNDARY);
    let is_solid0 = bo0 == comptime!(CELL_SOLID);
    let is_solid1 = bo1 == comptime!(CELL_SOLID);

    let gm1 = gamma - 1.0_f32;
    let inv_gm1 = 1.0_f32 / gm1;
    let d_cap = if comptime!(is_3d) { 0.145_f32 } else { 0.22_f32 };
    let k_cap_c = if comptime!(is_3d) { 0.14_f32 } else { 0.22_f32 };

    // Handle solid wall boundaries: zero mass/momentum flux; adiabatic or fixed-T heat conduction.
    // Half-cell Dirichlet flux multiplies `k_lim` by 2, so cap `k_lim` at `0.5 * k_cap_c * ...`.
    if is_solid0 || is_solid1 {
        let mut fe = 0.0_f32;
        if is_solid1 && !is_solid0 && (f1 & comptime!(CELL_TEMP_FIXED)) != 0u32 {
            let ri = rho_tmp[m0].max(0.02_f32);
            let thi = (t_buf[m0] * theta0).clamp(th_min, th_max);
            let thw = (t_buf[m1] * theta0).clamp(th_min, th_max);
            let tau_i = comp_tau_eff(mu0, ri, thi, theta0, suth, ss_buf[m0]);
            let mu_i = ri * thi * (tau_i - 0.5_f32).max(0.0_f32);
            let k_raw = (gamma * inv_gm1) * mu_i / pr;
            let k_lim = k_raw.min(0.5_f32 * k_cap_c * ri * inv_gm1);
            fe = -2.0_f32 * k_lim * (thw - thi);
        } else if is_solid0 && !is_solid1 && (f0 & comptime!(CELL_TEMP_FIXED)) != 0u32 {
            let ri = rho_tmp[m1].max(0.02_f32);
            let thi = (t_buf[m1] * theta0).clamp(th_min, th_max);
            let thw = (t_buf[m0] * theta0).clamp(th_min, th_max);
            let tau_i = comp_tau_eff(mu0, ri, thi, theta0, suth, ss_buf[m1]);
            let mu_i = ri * thi * (tau_i - 0.5_f32).max(0.0_f32);
            let k_raw = (gamma * inv_gm1) * mu_i / pr;
            let k_lim = k_raw.min(0.5_f32 * k_cap_c * ri * inv_gm1);
            fe = 2.0_f32 * k_lim * (thw - thi);
        }
        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, fe)
    } else {
        let r0 = rho_tmp[m0].max(0.02_f32);
        let r1 = rho_tmp[m1].max(0.02_f32);
        let ux0 = u_tmp[m0];
        let uy0 = u_tmp[n_cells + m0];
        let mut uz0 = 0.0_f32;
        if comptime!(is_3d) {
            uz0 = u_tmp[2usize * n_cells + m0];
        }
        let ux1 = u_tmp[m1];
        let uy1 = u_tmp[n_cells + m1];
        let mut uz1 = 0.0_f32;
        if comptime!(is_3d) {
            uz1 = u_tmp[2usize * n_cells + m1];
        }
        let th0 = (t_buf[m0] * theta0).clamp(th_min, th_max);
        let th1 = (t_buf[m1] * theta0).clamp(th_min, th_max);
        let un0 = if comptime!(axis == 0) {
            ux0
        } else if comptime!(axis == 1) {
            uy0
        } else {
            uz0
        };
        let un1 = if comptime!(axis == 0) {
            ux1
        } else if comptime!(axis == 1) {
            uy1
        } else {
            uz1
        };
        let s0 = ss_buf[m0];
        let s1 = ss_buf[m1];
        let sf = s0.max(s1);
        let ufx = 0.5_f32 * (ux0 + ux1);
        let ufy = 0.5_f32 * (uy0 + uy1);
        let mut ufz = 0.0_f32;
        if comptime!(is_3d) {
            ufz = 0.5_f32 * (uz0 + uz1);
        }
        let umag_f = (ufx * ufx + ufy * ufy + ufz * ufz).sqrt();
        let thf0 = 0.5_f32 * (th0 + th1);
        let sub_gate = ((umag_f / thf0.max(1.0e-6_f32).sqrt() - 0.80_f32) / 0.25_f32).clamp(0.0_f32, 1.0_f32);
        let w_stab = sf.max(sub_gate);
        // Attenuate MUSCL slopes smoothly across shock sensors, high Mach, or non-fluid neighbors.
        let muscl_w = (1.0_f32 - sf) * (1.0_f32 - 0.5_f32 * sub_gate);
        let ok_prev = comp_is_fluid_or_moving(flags[m_prev]) && bo0 != comptime!(CELL_EQUIL);
        let ok_next = comp_is_fluid_or_moving(flags[m_next]) && bo1 != comptime!(CELL_EQUIL);

        let mut rl = r0;
        let mut unl = un0;
        let mut thl = th0;
        let mut ke_l = 0.5_f32 * (ux0 * ux0 + uy0 * uy0 + uz0 * uz0);
        if ok_prev && muscl_w > 0.0_f32 {
            let rp = rho_tmp[m_prev].max(0.02_f32);
            let uxp = u_tmp[m_prev];
            let uyp = u_tmp[n_cells + m_prev];
            let mut uzp = 0.0_f32;
            if comptime!(is_3d) {
                uzp = u_tmp[2usize * n_cells + m_prev];
            }
            let unp = if comptime!(axis == 0) {
                uxp
            } else if comptime!(axis == 1) {
                uyp
            } else {
                uzp
            };
            let thp = (t_buf[m_prev] * theta0).clamp(th_min, th_max);
            let ke_p = 0.5_f32 * (uxp * uxp + uyp * uyp + uzp * uzp);
            let ke_1 = 0.5_f32 * (ux1 * ux1 + uy1 * uy1 + uz1 * uz1);
            rl = (r0 + 0.5_f32 * muscl_w * comp_van_leer_slope(r0 - rp, r1 - r0)).max(0.02_f32);
            unl = un0 + 0.5_f32 * muscl_w * comp_van_leer_slope(un0 - unp, un1 - un0);
            thl = (th0 + 0.5_f32 * muscl_w * comp_van_leer_slope(th0 - thp, th1 - th0)).clamp(th_min, th_max);
            ke_l = (ke_l + 0.5_f32 * muscl_w * comp_van_leer_slope(ke_l - ke_p, ke_1 - ke_l)).max(0.0_f32);
        }

        let mut rr = r1;
        let mut unr = un1;
        let mut thr = th1;
        let mut ke_r = 0.5_f32 * (ux1 * ux1 + uy1 * uy1 + uz1 * uz1);
        if ok_next && muscl_w > 0.0_f32 {
            let rn = rho_tmp[m_next].max(0.02_f32);
            let uxn = u_tmp[m_next];
            let uyn = u_tmp[n_cells + m_next];
            let mut uzn = 0.0_f32;
            if comptime!(is_3d) {
                uzn = u_tmp[2usize * n_cells + m_next];
            }
            let unn = if comptime!(axis == 0) {
                uxn
            } else if comptime!(axis == 1) {
                uyn
            } else {
                uzn
            };
            let thn = (t_buf[m_next] * theta0).clamp(th_min, th_max);
            let ke_n = 0.5_f32 * (uxn * uxn + uyn * uyn + uzn * uzn);
            let ke_0 = 0.5_f32 * (ux0 * ux0 + uy0 * uy0 + uz0 * uz0);
            rr = (r1 - 0.5_f32 * muscl_w * comp_van_leer_slope(r1 - r0, rn - r1)).max(0.02_f32);
            unr = un1 - 0.5_f32 * muscl_w * comp_van_leer_slope(un1 - un0, unn - un1);
            thr = (th1 - 0.5_f32 * muscl_w * comp_van_leer_slope(th1 - th0, thn - th1)).clamp(th_min, th_max);
            ke_r = (ke_r - 0.5_f32 * muscl_w * comp_van_leer_slope(ke_r - ke_0, ke_n - ke_r)).max(0.0_f32);
        }

        // Convex-invariant-domain hybrid stabilizer gated by total vector Mach and shock sensor:
        // zero extra dissipation in smooth subsonic flow (`w_stab == 0`), shortfall density +
        // shock-gated momentum diffusion and Rusanov total-energy blending when `w_stab > 0`.
        let cl = (gamma * thl).sqrt();
        let cr = (gamma * thr).sqrt();
        let a_max = (unl.abs() + cl).max(unr.abs() + cr);
        let uf = 0.5_f32 * (unl + unr);
        let thf = 0.5_f32 * (thl + thr);
        let d_lbm = 0.5_f32 * (thf + uf * uf);
        let d_short_raw = (0.5_f32 * a_max - d_lbm).max(0.0_f32).min(d_cap);
        let d_short = d_short_raw * w_stab;
        let df_rho = -d_short * (rr - rl);
        let d_mom = sf * d_short_raw * 0.5_f32 * (r0 + r1);
        let df_jx = df_rho * ufx - d_mom * (ux1 - ux0);
        let df_jy = df_rho * ufy - d_mom * (uy1 - uy0);
        let mut df_jz = 0.0_f32;
        if comptime!(is_3d) {
            df_jz = df_rho * ufz - d_mom * (uz1 - uz0);
        }

        // Total energy FVM flux blending smooth LBM-mass-consistent upwind enthalpy (`w_stab == 0`)
        // with convex Rusanov total-energy flux (`w_stab > 0`), sharing one explicit parabolic
        // energy diffusion budget `d_e_budget` across `d_rus_e`, `d_pi_cap * gamma * thf0`, and `k_f`.
        let pi0 = r0 * (un0 * un0 + th0);
        let pi1 = r1 * (un1 * un1 + th1);
        let d_pi_cap = (0.5_f32 * d_cap / (gamma * thf0.max(1.0e-5_f32))).min(0.5_f32);
        let m_dot = 0.5_f32 * (rl * unl + rr * unr) - d_pi_cap * (pi1 - pi0) + df_rho;
        let hl = gamma * thl * inv_gm1 + ke_l;
        let hr = gamma * thr * inv_gm1 + ke_r;
        let h_upw = if m_dot >= 0.0_f32 { hl } else { hr };
        let fe_upw = m_dot * h_upw;

        let e0 = r0 * (th0 * inv_gm1 + 0.5_f32 * (ux0 * ux0 + uy0 * uy0 + uz0 * uz0));
        let e1 = r1 * (th1 * inv_gm1 + 0.5_f32 * (ux1 * ux1 + uy1 * uy1 + uz1 * uz1));
        let f0_e = un0 * (e0 + r0 * th0);
        let f1_e = un1 * (e1 + r1 * th1);
        let d_rus_e = (0.5_f32 * a_max).min(d_cap);
        let fe_rus = 0.5_f32 * (f0_e + f1_e) - d_rus_e * (e1 - e0);

        let tau0_e = comp_tau_eff(mu0, r0, th0, theta0, suth, s0);
        let tau1_e = comp_tau_eff(mu0, r1, th1, theta0, suth, s1);
        let mu0_e = r0 * th0 * (tau0_e - 0.5_f32).max(0.0_f32);
        let mu1_e = r1 * th1 * (tau1_e - 0.5_f32).max(0.0_f32);
        let mu_f = 0.5_f32 * (mu0_e + mu1_e);
        let k_raw = (gamma * inv_gm1) * mu_f / pr;
        let d_e_budget = if comptime!(is_3d) { 0.145_f32 } else { 0.22_f32 };
        let d_adv_diff = w_stab * d_rus_e + (1.0_f32 - w_stab) * (d_pi_cap * gamma * thf0);
        let d_k_cap = (d_e_budget - d_adv_diff).max(0.0_f32);
        let k_f = k_raw.min(d_k_cap * r0.min(r1) * inv_gm1);

        let (_, _, _, visc_work) =
            comp_face_viscous_row(x, y, z, nx, ny, nz, m0, m1, u_tmp, n_cells, mu_f, axis, is_3d);
        let fe = (1.0_f32 - w_stab) * fe_upw + w_stab * fe_rus - k_f * (th1 - th0) - visc_work;
        (df_rho, df_jx, df_jy, df_jz, fe)
    }
}

// ============================================================================
// GPU Kernels (each <= 9 storage buffer bindings)
// ============================================================================

/// Seeds shifted factorized variable-temperature equilibrium DDFs at `t = 0` and
/// initializes total energy `comp_e` (5 storage buffers).
#[cube(launch_unchecked)]
pub fn comp_seed_equil_kernel(
    fi: &mut [f32],
    rho: &[f32],
    u: &[f32],
    t_buf: &[f32],
    comp_e: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    gamma: f32,
    theta0: f32,
    th_min: f32,
    th_max: f32,
    #[comptime] lattice: u32,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    let z = ABSOLUTE_POS_Z;
    if x >= nx || y >= ny || z >= nz {
        terminate!();
    }
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let r = rho[n].max(0.02_f32);
    let ux = u[n];
    let uy = u[n_cells + n];
    let mut uz = 0.0_f32;
    if comptime!(lattice != LATTICE_D2Q9) {
        uz = u[2usize * n_cells + n];
    }
    let th = (t_buf[n] * theta0).clamp(th_min, th_max);
    let inv_gm1 = 1.0_f32 / (gamma - 1.0_f32);
    comp_e[n] = comp_total_energy(r, ux, uy, uz, th, inv_gm1);

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let mut feq = Array::<f32>::new(27usize);
    calc_feq_comp_shifted(&mut feq, r, ux, uy, uz, th, lattice);
    #[unroll]
    for i in 0usize..q {
        let dst = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, false));
        fi[dst + slot * n_cells] = feq[i];
    }
}

/// Refreshes shifted compressible equilibrium DDFs and total energy on `CELL_EQUIL` cells
/// at parity `t & 1` (6 storage buffers).
#[cube(launch_unchecked)]
pub fn comp_apply_boundary_equil_kernel(
    fi: &mut [f32],
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    t_buf: &[f32],
    comp_e: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    gamma: f32,
    theta0: f32,
    th_min: f32,
    th_max: f32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    let z = ABSOLUTE_POS_Z;
    if x >= nx || y >= ny || z >= nz {
        terminate!();
    }
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;
    if (flags[n] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_EQUIL) {
        terminate!();
    }

    let r = rho[n].max(0.02_f32);
    let ux = u[n];
    let uy = u[n_cells + n];
    let mut uz = 0.0_f32;
    if comptime!(lattice != LATTICE_D2Q9) {
        uz = u[2usize * n_cells + n];
    }
    let th = (t_buf[n] * theta0).clamp(th_min, th_max);
    let inv_gm1 = 1.0_f32 / (gamma - 1.0_f32);
    comp_e[n] = comp_total_energy(r, ux, uy, uz, th, inv_gm1);

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let mut feq = Array::<f32>::new(27usize);
    calc_feq_comp_shifted(&mut feq, r, ux, uy, uz, th, lattice);
    #[unroll]
    for i in 0usize..q {
        let dst = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity));
        fi[dst + slot * n_cells] = feq[i];
    }
}

/// Pass 1a: Jameson (1981) pressure-curvature sensor gated by Ducros (1999)
/// dilatation/vorticity compression factor into `comp_ss in [0, 1]` (5 storage buffers).
#[cube(launch_unchecked)]
pub fn comp_shock_sensor_kernel(
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    t_buf: &[f32],
    comp_ss: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    gamma: f32,
    theta0: f32,
    #[comptime] is_3d: bool,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let lz = ABSOLUTE_POS_Z;
    if lx >= inx || ly >= iny || lz >= inz {
        terminate!();
    }
    let x = hx + lx;
    let y = hy + ly;
    let z = hz + lz;
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    if !comp_is_fluid_or_moving(flags[n]) {
        comp_ss[n] = 0.0_f32;
        terminate!();
    }

    let t0c = t_buf[n].max(0.05_f32);
    let p0 = rho[n].max(0.02_f32) * t0c * theta0;

    let xm = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 1u32);
    let xp = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 2u32);
    let ym = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 1u32);
    let yp = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 2u32);

    let s_xm = (flags[xm] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID);
    let s_xp = (flags[xp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID);
    let s_ym = (flags[ym] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID);
    let s_yp = (flags[yp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID);
    let mut adj_solid = s_xm || s_xp || s_ym || s_yp;

    let txm = if s_xm { t0c } else { t_buf[xm].max(0.05_f32) };
    let txp = if s_xp { t0c } else { t_buf[xp].max(0.05_f32) };
    let tym = if s_ym { t0c } else { t_buf[ym].max(0.05_f32) };
    let typ = if s_yp { t0c } else { t_buf[yp].max(0.05_f32) };

    let pxm = if s_xm { p0 } else { rho[xm].max(0.02_f32) * txm * theta0 };
    let pxp = if s_xp { p0 } else { rho[xp].max(0.02_f32) * txp * theta0 };
    let pym = if s_ym { p0 } else { rho[ym].max(0.02_f32) * tym * theta0 };
    let pyp = if s_yp { p0 } else { rho[yp].max(0.02_f32) * typ * theta0 };

    let chi_x = (pxp - 2.0_f32 * p0 + pxm).abs() / (pxp + 2.0_f32 * p0 + pxm + 1.0e-12_f32);
    let chi_y = (pyp - 2.0_f32 * p0 + pym).abs() / (pyp + 2.0_f32 * p0 + pym + 1.0e-12_f32);
    let mut chi_p = chi_x.max(chi_y);
    let chi_tx = (txp - 2.0_f32 * t0c + txm).abs() / (txp + 2.0_f32 * t0c + txm + 1.0e-12_f32);
    let chi_ty = (typ - 2.0_f32 * t0c + tym).abs() / (typ + 2.0_f32 * t0c + tym + 1.0e-12_f32);
    let mut chi_t = chi_tx.max(chi_ty);

    let dux_dx = 0.5_f32 * (u[xp] - u[xm]);
    let duy_dx = 0.5_f32 * (u[n_cells + xp] - u[n_cells + xm]);
    let dux_dy = 0.5_f32 * (u[yp] - u[ym]);
    let duy_dy = 0.5_f32 * (u[n_cells + yp] - u[n_cells + ym]);
    let mut div_u = dux_dx + duy_dy;
    let oz = duy_dx - dux_dy;
    let mut curl_sq = oz * oz;

    if comptime!(is_3d) {
        let zm = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 1u32);
        let zp = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 2u32);
        let s_zm = (flags[zm] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID);
        let s_zp = (flags[zp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID);
        if s_zm || s_zp {
            adj_solid = true;
        }
        let tzm = if s_zm { t0c } else { t_buf[zm].max(0.05_f32) };
        let tzp = if s_zp { t0c } else { t_buf[zp].max(0.05_f32) };
        let pzm = if s_zm { p0 } else { rho[zm].max(0.02_f32) * tzm * theta0 };
        let pzp = if s_zp { p0 } else { rho[zp].max(0.02_f32) * tzp * theta0 };
        let chi_z = (pzp - 2.0_f32 * p0 + pzm).abs() / (pzp + 2.0_f32 * p0 + pzm + 1.0e-12_f32);
        chi_p = chi_p.max(chi_z);
        let chi_tz = (tzp - 2.0_f32 * t0c + tzm).abs() / (tzp + 2.0_f32 * t0c + tzm + 1.0e-12_f32);
        chi_t = chi_t.max(chi_tz);

        let duz_dx = 0.5_f32 * (u[2usize * n_cells + xp] - u[2usize * n_cells + xm]);
        let duz_dy = 0.5_f32 * (u[2usize * n_cells + yp] - u[2usize * n_cells + ym]);
        let dux_dz = 0.5_f32 * (u[zp] - u[zm]);
        let duy_dz = 0.5_f32 * (u[n_cells + zp] - u[n_cells + zm]);
        let duz_dz = 0.5_f32 * (u[2usize * n_cells + zp] - u[2usize * n_cells + zm]);
        div_u += duz_dz;
        let ox = duz_dy - duy_dz;
        let oy = dux_dz - duz_dx;
        curl_sq += ox * ox + oy * oy;
    }

    let comp = (-div_u).max(0.0_f32);
    let th0 = t0c * theta0;
    let c_loc = (gamma * th0).sqrt();
    let chi_comp = comp / (comp + curl_sq.sqrt() + 0.02_f32 * c_loc + 1.0e-12_f32);
    let s_p = 6.0_f32 * chi_p * chi_comp;
    let s_t = 4.0_f32 * chi_t;
    let mut uz_c = 0.0_f32;
    if comptime!(is_3d) {
        uz_c = u[2usize * n_cells + n];
    }
    let u_mag_c = (u[n] * u[n] + u[n_cells + n] * u[n_cells + n] + uz_c * uz_c).sqrt();
    let ma_gate_c = ((u_mag_c / c_loc.max(1.0e-6_f32) - 0.55_f32) / 0.30_f32).clamp(0.0_f32, 1.0_f32);
    let w_wall = if adj_solid {
        (0.5_f32 * ma_gate_c).max(3.0_f32 * chi_p).max(3.0_f32 * chi_t).min(0.5_f32)
    } else {
        0.0_f32
    };
    comp_ss[n] = s_p.max(s_t).max(w_wall).clamp(0.0_f32, 1.0_f32);
}

/// Pass 1b: Esoteric Pull read with variable-temperature moving bounce-back and optional
/// Guo forcing (body force, porous/fan, MHD) into raw `(comp_rho_tmp, comp_u_tmp)` (9 storage buffers).
#[cube(launch_unchecked)]
pub fn comp_pull_macro_kernel(
    fi: &[f32],
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    t_buf: &[f32],
    f_field: &[f32],
    porous_tab: &[f32],
    comp_rho_tmp: &mut [f32],
    comp_u_tmp: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    bx: f32,
    by: f32,
    bz: f32,
    sigma_mhd: f32,
    ex: f32,
    ey: f32,
    ez: f32,
    theta0: f32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
    #[comptime] has_f_field: bool,
    #[comptime] has_porous: bool,
    #[comptime] has_mhd: bool,
    #[comptime] use_hllc: bool,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let lz = ABSOLUTE_POS_Z;
    if lx >= inx || ly >= iny || lz >= inz {
        terminate!();
    }
    let x = hx + lx;
    let y = hy + ly;
    let z = hz + lz;
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let flag = flags[n];
    let bo = flag & comptime!(MASK_BOUNDARY);
    if bo == comptime!(CELL_SOLID) {
        comp_rho_tmp[n] = 1.0_f32;
        comp_u_tmp[n] = u[n];
        comp_u_tmp[n_cells + n] = u[n_cells + n];
        let mut uz_s = 0.0_f32;
        if comptime!(lattice != LATTICE_D2Q9) {
            uz_s = u[2usize * n_cells + n];
        }
        comp_u_tmp[2usize * n_cells + n] = uz_s;
        terminate!();
    }
    if bo == comptime!(CELL_EQUIL) {
        comp_rho_tmp[n] = rho[n];
        comp_u_tmp[n] = u[n];
        comp_u_tmp[n_cells + n] = u[n_cells + n];
        let mut uz_e = 0.0_f32;
        if comptime!(lattice != LATTICE_D2Q9) {
            uz_e = u[2usize * n_cells + n];
        }
        comp_u_tmp[2usize * n_cells + n] = uz_e;
        terminate!();
    }

    let mut r_raw = 1.0_f32;
    let mut jx_star = 0.0_f32;
    let mut jy_star = 0.0_f32;
    let mut jz_star = 0.0_f32;
    if comptime!(use_hllc) {
        r_raw = rho[n].max(0.02_f32);
        jx_star = r_raw * u[n];
        jy_star = r_raw * u[n_cells + n];
        if comptime!(lattice != LATTICE_D2Q9) {
            jz_star = r_raw * u[2usize * n_cells + n];
        }
    } else {
        let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
        let q = comptime!(lattice_q(lattice));
        let rho_prev = rho[n].max(0.02_f32);
        let th_prev = (t_buf[n].max(0.05_f32) * theta0).max(1.0e-5_f32);
        let inv_th_prev = 1.0_f32 / th_prev;

        let mut sum_f = 0.0_f32;
        #[unroll]
        for i in 0usize..q {
            let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            let mut f_val = fi[src_cell + slot * n_cells];
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            if comptime!(i > 0) {
                if bo == comptime!(CELL_MOVING) {
                    let nb_opp = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                    if (flags[nb_opp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                        let uwx = u[nb_opp];
                        let uwy = u[n_cells + nb_opp];
                        let mut uwz = 0.0_f32;
                        if comptime!(lattice != LATTICE_D2Q9) {
                            uwz = u[2usize * n_cells + nb_opp];
                        }
                        let sp2 = comptime!(comp_speed2(lattice, i));
                        let w_th = comp_w_theta(lattice, sp2, th_prev);
                        f_val += 2.0_f32 * rho_prev * (w_th * inv_th_prev) * (cx * uwx + cy * uwy + cz * uwz);
                    }
                }
            }
            sum_f += f_val;
            jx_star += cx * f_val;
            jy_star += cy * f_val;
            jz_star += cz * f_val;
        }
        r_raw = (1.0_f32 + sum_f).max(0.02_f32);
    }

    let mut fx0 = fx_vol;
    let mut fy0 = fy_vol;
    let mut fz0 = fz_vol;
    if comptime!(has_f_field) {
        fx0 += f_field[n];
        fy0 += f_field[n_cells + n];
        fz0 += f_field[2usize * n_cells + n];
    }
    let mut f_mult = 1.0_f32;
    if comptime!(use_hllc) {
        f_mult = 2.0_f32;
    }

    let mut ux = 0.0_f32;
    let mut uy = 0.0_f32;
    let mut uz = 0.0_f32;
    let pid = (flag & comptime!(POROUS_MASK)) >> comptime!(POROUS_SHIFT);
    if comptime!(has_porous) && pid != 0u32 {
        let (pu, pv, pw, _, _, _) = solve_porous_mhd_guo(
            flag,
            r_raw,
            jx_star,
            jy_star,
            jz_star,
            f_mult * fx0,
            f_mult * fy0,
            f_mult * fz0,
            porous_tab,
            bx,
            by,
            bz,
            sigma_mhd,
            ex,
            ey,
            ez,
            comptime!(has_mhd),
            comptime!(lattice == LATTICE_D2Q9),
        );
        ux = pu;
        uy = pv;
        uz = pw;
    } else if comptime!(has_mhd) {
        let (mu, mv, mw, _, _, _) = solve_mhd_guo(
            r_raw,
            jx_star,
            jy_star,
            jz_star,
            f_mult * fx0,
            f_mult * fy0,
            f_mult * fz0,
            bx,
            by,
            bz,
            sigma_mhd,
            ex,
            ey,
            ez,
            comptime!(lattice == LATTICE_D2Q9),
        );
        ux = mu;
        uy = mv;
        uz = mw;
    } else {
        let inv_r = 1.0_f32 / r_raw;
        ux = (jx_star + 0.5_f32 * f_mult * fx0) * inv_r;
        uy = (jy_star + 0.5_f32 * f_mult * fy0) * inv_r;
        if comptime!(lattice != LATTICE_D2Q9) {
            uz = (jz_star + 0.5_f32 * f_mult * fz0) * inv_r;
        }
    }

    comp_rho_tmp[n] = r_raw;
    comp_u_tmp[n] = ux;
    comp_u_tmp[n_cells + n] = uy;
    comp_u_tmp[2usize * n_cells + n] = uz;
}

/// Pass 2 (post-Pass-3 causal refresh): Updates `CELL_EQUIL` cells (`EQUIL_FARFIELD` 1D
/// Riemann invariants with supersonic lateral extrapolation, `EQUIL_SUPERSONIC_OUTFLOW`
/// extrapolation with subsonic total-speed pressure relaxation, `EQUIL_VEL_INLET`,
/// `EQUIL_PRESS_OUTLET`) from post-Pass-3 interior `(rho, u, comp_e_tmp)` (6 storage buffers).
#[cube(launch_unchecked)]
pub fn comp_boundary_refresh_kernel(
    flags: &[u32],
    face_bc: &[f32],
    rho: &mut [f32],
    u: &mut [f32],
    t_buf: &mut [f32],
    comp_e_tmp: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    gamma: f32,
    theta0: f32,
    th_min: f32,
    th_max: f32,
    #[comptime] is_3d: bool,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let lz = ABSOLUTE_POS_Z;
    if lx >= inx || ly >= iny || lz >= inz {
        terminate!();
    }
    let x = hx + lx;
    let y = hy + ly;
    let z = hz + lz;
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let flag = flags[n];
    if (flag & comptime!(MASK_BOUNDARY)) != comptime!(CELL_EQUIL) {
        terminate!();
    }

    let mode = flag & comptime!(EQUIL_MODE_MASK);
    let fidx = ((flag & comptime!(EQUIL_FACE_MASK)) >> comptime!(EQUIL_FACE_SHIFT)) as usize;
    let fb = (if fidx < 6usize { fidx } else { 0usize }) * comptime!(COMP_FACE_BC_STRIDE);

    let r_inf = face_bc[fb].max(0.02_f32);
    let ux_inf = face_bc[fb + 1usize];
    let uy_inf = face_bc[fb + 2usize];
    let mut uz_inf = 0.0_f32;
    if comptime!(is_3d) {
        uz_inf = face_bc[fb + 3usize];
    }
    let t_inf = face_bc[fb + 4usize].max(0.05_f32);
    let th_inf = (t_inf * theta0).clamp(th_min, th_max);

    // Outward normal unit vector `(ox, oy, oz)` for face index `0..6` = `(x0, x1, y0, y1, z0, z1)`.
    let mut ox = 0.0_f32;
    let mut oy = 0.0_f32;
    let mut oz = 0.0_f32;
    let mut nb = n;
    let mut has_nb = false;
    if fidx == 0usize {
        ox = -1.0_f32;
        if x + 1u32 < nx {
            nb = n + 1usize;
            has_nb = true;
        }
    } else if fidx == 1usize {
        ox = 1.0_f32;
        if x > 0u32 {
            nb = n - 1usize;
            has_nb = true;
        }
    } else if fidx == 2usize {
        oy = -1.0_f32;
        if y + 1u32 < ny {
            nb = n + nx_u;
            has_nb = true;
        }
    } else if fidx == 3usize {
        oy = 1.0_f32;
        if y > 0u32 {
            nb = n - nx_u;
            has_nb = true;
        }
    } else if fidx == 4usize && comptime!(is_3d) {
        oz = -1.0_f32;
        if z + 1u32 < nz {
            nb = n + nx_u * ny_u;
            has_nb = true;
        }
    } else if fidx == 5usize && comptime!(is_3d) {
        oz = 1.0_f32;
        if z > 0u32 {
            nb = n - nx_u * ny_u;
            has_nb = true;
        }
    }

    let valid_nb = has_nb && comp_is_fluid_or_moving(flags[nb]);
    let gm1 = gamma - 1.0_f32;
    let inv_gm1 = 1.0_f32 / gm1;

    let mut r_b = r_inf;
    let mut ux_b = ux_inf;
    let mut uy_b = uy_inf;
    let mut uz_b = uz_inf;
    let mut th_b = th_inf;

    if mode == comptime!(EQUIL_SUPERSONIC_OUTFLOW) {
        if valid_nb {
            let r_in = rho[nb].max(0.02_f32);
            let ux_in = u[nb];
            let uy_in = u[n_cells + nb];
            let mut uz_in = 0.0_f32;
            if comptime!(is_3d) {
                uz_in = u[2usize * n_cells + nb];
            }
            let th_in = comp_theta_from_e(r_in, ux_in, uy_in, uz_in, comp_e_tmp[nb], gm1, th_min, th_max);
            let u_mag_in = (ux_in * ux_in + uy_in * uy_in + uz_in * uz_in).sqrt();
            let c_in = (gamma * th_in).sqrt();
            ux_b = ux_in;
            uy_b = uy_in;
            uz_b = uz_in;
            th_b = th_in;
            r_b = if u_mag_in < c_in { ((r_inf * th_inf) / th_in).max(0.02_f32) } else { r_in };
        }
    } else if mode == comptime!(EQUIL_FARFIELD) {
        if valid_nb {
            let r_in = rho[nb].max(0.02_f32);
            let ux_in = u[nb];
            let uy_in = u[n_cells + nb];
            let mut uz_in = 0.0_f32;
            if comptime!(is_3d) {
                uz_in = u[2usize * n_cells + nb];
            }
            let th_in = comp_theta_from_e(r_in, ux_in, uy_in, uz_in, comp_e_tmp[nb], gm1, th_min, th_max);
            let c_in = (gamma * th_in).sqrt();
            let c_inf = (gamma * th_inf).sqrt();
            let un_in_out = ox * ux_in + oy * uy_in + oz * uz_in;
            let un_inf_out = ox * ux_inf + oy * uy_inf + oz * uz_inf;
            let u_mag_inf = (ux_inf * ux_inf + uy_inf * uy_inf + uz_inf * uz_inf).sqrt();

            if u_mag_inf >= 1.05_f32 * c_inf && un_inf_out >= -0.01_f32 * c_inf {
                // Supersonic lateral/outflow far field: extrapolate interior state directly so
                // oblique bow shocks exit cleanly without 1D Riemann corner reflections.
                r_b = r_in;
                ux_b = ux_in;
                uy_b = uy_in;
                uz_b = uz_in;
                th_b = th_in;
            } else if un_inf_out <= -c_inf {
                // Supersonic inflow: prescribe free-stream state.
                r_b = r_inf;
                ux_b = ux_inf;
                uy_b = uy_inf;
                uz_b = uz_inf;
                th_b = th_inf;
            } else if un_in_out >= c_in {
                // Supersonic outflow: extrapolate interior state.
                r_b = r_in;
                ux_b = ux_in;
                uy_b = uy_in;
                uz_b = uz_in;
                th_b = th_in;
            } else {
                // Subsonic 1D Riemann invariants along outward normal.
                let two_inv_gm1 = 2.0_f32 * inv_gm1;
                let rp = un_in_out + two_inv_gm1 * c_in;
                let rm = un_inf_out - two_inv_gm1 * c_inf;
                let un_b = 0.5_f32 * (rp + rm);
                let c_b = (0.25_f32 * gm1 * (rp - rm)).max((gamma * th_min).sqrt());
                let th_riem = ((c_b * c_b) / gamma).clamp(th_min, th_max);
                let is_outflow = un_b >= 0.0_f32;
                let s_ent = if is_outflow {
                    let p_in = r_in * th_in;
                    p_in / r_in.powf(gamma)
                } else {
                    let p_inf = r_inf * th_inf;
                    p_inf / r_inf.powf(gamma)
                };
                r_b = (th_riem / s_ent.max(1.0e-12_f32)).powf(inv_gm1).max(0.02_f32);
                th_b = th_riem;
                if is_outflow {
                    let utx = ux_in - un_in_out * ox;
                    let uty = uy_in - un_in_out * oy;
                    let utz = uz_in - un_in_out * oz;
                    ux_b = utx + un_b * ox;
                    uy_b = uty + un_b * oy;
                    uz_b = utz + un_b * oz;
                } else {
                    let utx = ux_inf - un_inf_out * ox;
                    let uty = uy_inf - un_inf_out * oy;
                    let utz = uz_inf - un_inf_out * oz;
                    ux_b = utx + un_b * ox;
                    uy_b = uty + un_b * oy;
                    uz_b = utz + un_b * oz;
                }
            }
        }
    } else if mode == comptime!(EQUIL_VEL_INLET) {
        ux_b = u[n];
        uy_b = u[n_cells + n];
        uz_b = 0.0_f32;
        if comptime!(is_3d) {
            uz_b = u[2usize * n_cells + n];
        }
        r_b = if valid_nb { rho[nb].max(0.02_f32) } else { r_inf };
        th_b = th_inf;
    } else if mode == comptime!(EQUIL_PRESS_OUTLET) {
        r_b = r_inf;
        if valid_nb {
            ux_b = u[nb];
            uy_b = u[n_cells + nb];
            uz_b = 0.0_f32;
            if comptime!(is_3d) {
                uz_b = u[2usize * n_cells + nb];
            }
            th_b = comp_theta_from_e(rho[nb].max(0.02_f32), ux_b, uy_b, uz_b, comp_e_tmp[nb], gm1, th_min, th_max);
        }
    }

    // Clamp emergency speed bound.
    let umag2 = ux_b * ux_b + uy_b * uy_b + uz_b * uz_b;
    if umag2 > 0.7225_f32 {
        let sc = 0.85_f32 / umag2.sqrt();
        ux_b *= sc;
        uy_b *= sc;
        uz_b *= sc;
    }

    rho[n] = r_b;
    u[n] = ux_b;
    u[n_cells + n] = uy_b;
    u[2usize * n_cells + n] = uz_b;
    t_buf[n] = th_b / theta0;
    comp_e_tmp[n] = comp_total_energy(r_b, ux_b, uy_b, uz_b, th_b, inv_gm1);
}

/// Pass 3: Density-only MUSCL shortfall stabilizer + conservative total-energy FVM update
/// reading `(comp_rho_tmp, comp_u_tmp, t_buf, comp_e, comp_ss)` and writing `(rho, u, comp_e_tmp)`
/// (9 storage buffers).
#[cube(launch_unchecked)]
pub fn comp_flux_energy_kernel(
    flags: &[u32],
    comp_rho_tmp: &[f32],
    comp_u_tmp: &[f32],
    t_buf: &[f32],
    comp_e: &[f32],
    comp_ss: &[f32],
    rho: &mut [f32],
    u: &mut [f32],
    comp_e_tmp: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    mu0: f32,
    gamma: f32,
    pr: f32,
    theta0: f32,
    suth: f32,
    th_min: f32,
    th_max: f32,
    #[comptime] is_3d: bool,
    #[comptime] use_hllc: bool,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let lz = ABSOLUTE_POS_Z;
    if lx >= inx || ly >= iny || lz >= inz {
        terminate!();
    }
    let x = hx + lx;
    let y = hy + ly;
    let z = hz + lz;
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let bo = flags[n] & comptime!(MASK_BOUNDARY);
    if bo == comptime!(CELL_SOLID) || bo == comptime!(CELL_EQUIL) {
        rho[n] = comp_rho_tmp[n];
        u[n] = comp_u_tmp[n];
        u[n_cells + n] = comp_u_tmp[n_cells + n];
        let mut uz_s = 0.0_f32;
        if comptime!(is_3d) {
            uz_s = comp_u_tmp[2usize * n_cells + n];
        }
        u[2usize * n_cells + n] = uz_s;
        comp_e_tmp[n] = comp_e[n];
        terminate!();
    }

    let r_raw = comp_rho_tmp[n].max(0.02_f32);
    let ux_raw = comp_u_tmp[n];
    let uy_raw = comp_u_tmp[n_cells + n];
    let mut uz_raw = 0.0_f32;
    if comptime!(is_3d) {
        uz_raw = comp_u_tmp[2usize * n_cells + n];
    }

    let mut d_rho = 0.0_f32;
    let mut d_jx = 0.0_f32;
    let mut d_jy = 0.0_f32;
    let mut d_jz = 0.0_f32;
    let mut d_e = 0.0_f32;

    // X faces: -face at `(x-1, x)`, +face at `(x, x+1)`.
    let xm1 = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 1u32);
    let xm2 = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 0u32);
    let xp1 = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 2u32);
    let xp2 = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 3u32);
    let x_m_coord = if x == 0u32 { nx - 1u32 } else { x - 1u32 };
    let (fxm_r, fxm_jx, fxm_jy, fxm_jz, fxm_e) = if comptime!(use_hllc) {
        comp_face_flux_hllc(
            x_m_coord, y, z, nx, ny, nz, xm2, xm1, n, xp1, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0,
            gamma, pr, theta0, suth, th_min, th_max, 0u32, is_3d,
        )
    } else {
        comp_face_flux(
            x_m_coord, y, z, nx, ny, nz, xm2, xm1, n, xp1, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0,
            gamma, pr, theta0, suth, th_min, th_max, 0u32, is_3d,
        )
    };
    let (fxp_r, fxp_jx, fxp_jy, fxp_jz, fxp_e) = if comptime!(use_hllc) {
        comp_face_flux_hllc(
            x, y, z, nx, ny, nz, xm1, n, xp1, xp2, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0, gamma,
            pr, theta0, suth, th_min, th_max, 0u32, is_3d,
        )
    } else {
        comp_face_flux(
            x, y, z, nx, ny, nz, xm1, n, xp1, xp2, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0, gamma,
            pr, theta0, suth, th_min, th_max, 0u32, is_3d,
        )
    };
    d_rho -= fxp_r - fxm_r;
    d_jx -= fxp_jx - fxm_jx;
    d_jy -= fxp_jy - fxm_jy;
    d_jz -= fxp_jz - fxm_jz;
    d_e -= fxp_e - fxm_e;

    // Y faces.
    let ym1 = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 1u32);
    let ym2 = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 0u32);
    let yp1 = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 2u32);
    let yp2 = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 3u32);
    let y_m_coord = if y == 0u32 { ny - 1u32 } else { y - 1u32 };
    let (fym_r, fym_jx, fym_jy, fym_jz, fym_e) = if comptime!(use_hllc) {
        comp_face_flux_hllc(
            x, y_m_coord, z, nx, ny, nz, ym2, ym1, n, yp1, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0,
            gamma, pr, theta0, suth, th_min, th_max, 1u32, is_3d,
        )
    } else {
        comp_face_flux(
            x, y_m_coord, z, nx, ny, nz, ym2, ym1, n, yp1, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0,
            gamma, pr, theta0, suth, th_min, th_max, 1u32, is_3d,
        )
    };
    let (fyp_r, fyp_jx, fyp_jy, fyp_jz, fyp_e) = if comptime!(use_hllc) {
        comp_face_flux_hllc(
            x, y, z, nx, ny, nz, ym1, n, yp1, yp2, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0, gamma,
            pr, theta0, suth, th_min, th_max, 1u32, is_3d,
        )
    } else {
        comp_face_flux(
            x, y, z, nx, ny, nz, ym1, n, yp1, yp2, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0, gamma,
            pr, theta0, suth, th_min, th_max, 1u32, is_3d,
        )
    };
    d_rho -= fyp_r - fym_r;
    d_jx -= fyp_jx - fym_jx;
    d_jy -= fyp_jy - fym_jy;
    d_jz -= fyp_jz - fym_jz;
    d_e -= fyp_e - fym_e;

    // Z faces (3D only).
    if comptime!(is_3d) {
        let zm1 = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 1u32);
        let zm2 = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 0u32);
        let zp1 = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 2u32);
        let zp2 = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 3u32);
        let z_m_coord = if z == 0u32 { nz - 1u32 } else { z - 1u32 };
        let (fzm_r, fzm_jx, fzm_jy, fzm_jz, fzm_e) = if comptime!(use_hllc) {
            comp_face_flux_hllc(
                x, y, z_m_coord, nx, ny, nz, zm2, zm1, n, zp1, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss,
                mu0, gamma, pr, theta0, suth, th_min, th_max, 2u32, true,
            )
        } else {
            comp_face_flux(
                x, y, z_m_coord, nx, ny, nz, zm2, zm1, n, zp1, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss,
                mu0, gamma, pr, theta0, suth, th_min, th_max, 2u32, true,
            )
        };
        let (fzp_r, fzp_jx, fzp_jy, fzp_jz, fzp_e) = if comptime!(use_hllc) {
            comp_face_flux_hllc(
                x, y, z, nx, ny, nz, zm1, n, zp1, zp2, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0,
                gamma, pr, theta0, suth, th_min, th_max, 2u32, true,
            )
        } else {
            comp_face_flux(
                x, y, z, nx, ny, nz, zm1, n, zp1, zp2, flags, comp_rho_tmp, comp_u_tmp, t_buf, comp_ss, mu0,
                gamma, pr, theta0, suth, th_min, th_max, 2u32, true,
            )
        };
        d_rho -= fzp_r - fzm_r;
        d_jx -= fzp_jx - fzm_jx;
        d_jy -= fzp_jy - fzm_jy;
        d_jz -= fzp_jz - fzm_jz;
        d_e -= fzp_e - fzm_e;
    }

    let r_new = (r_raw + d_rho).max(0.02_f32);
    let inv_r = 1.0_f32 / r_new;
    let mut ux_new = (r_raw * ux_raw + d_jx) * inv_r;
    let mut uy_new = (r_raw * uy_raw + d_jy) * inv_r;
    let mut uz_new = 0.0_f32;
    if comptime!(is_3d) {
        uz_new = (r_raw * uz_raw + d_jz) * inv_r;
    }

    // Emergency velocity magnitude clamp (`|u| <= 0.85`).
    let u2 = ux_new * ux_new + uy_new * uy_new + uz_new * uz_new;
    if u2 > 0.7225_f32 {
        let sc = 0.85_f32 / u2.sqrt();
        ux_new *= sc;
        uy_new *= sc;
        uz_new *= sc;
    }

    let gm1 = gamma - 1.0_f32;
    let inv_gm1 = 1.0_f32 / gm1;
    let mut e_base = comp_e[n];
    if comptime!(use_hllc) {
        let th_old_n = (t_buf[n] * theta0).clamp(th_min, th_max);
        e_base = r_raw * (th_old_n * inv_gm1 + 0.5_f32 * (ux_raw * ux_raw + uy_raw * uy_raw + uz_raw * uz_raw));
    }
    let e_raw = e_base + d_e;
    let ke_new = 0.5_f32 * (ux_new * ux_new + uy_new * uy_new + uz_new * uz_new);
    let th_unc = gm1 * (e_raw * inv_r - ke_new);
    let th_cl = th_unc.clamp(th_min, th_max);
    let e_new = r_new * (th_cl * inv_gm1 + ke_new);

    rho[n] = r_new;
    u[n] = ux_new;
    u[n_cells + n] = uy_new;
    u[2usize * n_cells + n] = uz_new;
    comp_e_tmp[n] = e_new;
}

/// Pass 4: HRR-filtered collision with Sutherland viscosity, optional Smagorinsky LES,
/// minmod-limited 3rd-order diagonal defect cancellation, factorized 2nd-order projection,
/// mass/momentum-conserving positivity limiter `alpha_pos`, Esoteric Pull store at `t + 1`,
/// and normalized temperature write into `comp_t_tmp` (9 storage buffers).
#[cube(launch_unchecked)]
pub fn comp_collide_store_kernel(
    fi: &mut [f32],
    flags: &[u32],
    t_buf: &[f32],
    comp_ss: &[f32],
    rho: &[f32],
    u: &[f32],
    comp_e_tmp: &[f32],
    comp_t_tmp: &mut [f32],
    comp_u_tmp: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    mu0: f32,
    gamma: f32,
    theta0: f32,
    suth: f32,
    th_min: f32,
    th_max: f32,
    c_smag_sq: f32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
    #[comptime] les: bool,
    #[comptime] has_forcing: bool,
    #[comptime] use_hllc: bool,
) {
    let lx = ABSOLUTE_POS_X;
    let ly = ABSOLUTE_POS_Y;
    let lz = ABSOLUTE_POS_Z;
    if lx >= inx || ly >= iny || lz >= inz {
        terminate!();
    }
    let x = hx + lx;
    let y = hy + ly;
    let z = hz + lz;
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;
    let is_3d = comptime!(lattice != LATTICE_D2Q9);

    let flag = flags[n];
    let bo = flag & comptime!(MASK_BOUNDARY);
    if bo == comptime!(CELL_SOLID) {
        comp_t_tmp[n] = t_buf[n];
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let next_parity = comptime!(!parity);

    if bo == comptime!(CELL_EQUIL) {
        let r_b = rho[n].max(0.02_f32);
        let ux_b = u[n];
        let uy_b = u[n_cells + n];
        let mut uz_b = 0.0_f32;
        if comptime!(is_3d) {
            uz_b = u[2usize * n_cells + n];
        }
        let th_b = (t_buf[n] * theta0).clamp(th_min, th_max);
        let mut feq = Array::<f32>::new(27usize);
        calc_feq_comp_shifted(&mut feq, r_b, ux_b, uy_b, uz_b, th_b, lattice);
        #[unroll]
        for i in 0usize..q {
            let dst = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, next_parity));
            fi[dst + slot * n_cells] = feq[i];
        }
        comp_t_tmp[n] = t_buf[n];
        terminate!();
    }

    let gm1 = gamma - 1.0_f32;
    let r_new = rho[n].max(0.02_f32);
    let ux_new = u[n];
    let uy_new = u[n_cells + n];
    let mut uz_new = 0.0_f32;
    if comptime!(is_3d) {
        uz_new = u[2usize * n_cells + n];
    }
    let th_new = comp_theta_from_e(r_new, ux_new, uy_new, uz_new, comp_e_tmp[n], gm1, th_min, th_max);

    let mut feq = Array::<f32>::new(27usize);
    calc_feq_comp_shifted(&mut feq, r_new, ux_new, uy_new, uz_new, th_new, lattice);
    let mut df = Array::<f32>::new(27usize);

    if comptime!(use_hllc) {
        // MUSCL-HLLC mode: skip pulling `fi`, `Pi^{neq}`, and `delta_Phi`; project only the
        // viscous stress `-mu_tot * S` onto `df` so `force_cells` recovers wall pressure + shear.
        let xm = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 1u32);
        let xp = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 2u32);
        let ym = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 1u32);
        let yp = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 2u32);
        let dux_dx = 0.5_f32 * (u[xp] - u[xm]);
        let duy_dx = 0.5_f32 * (u[n_cells + xp] - u[n_cells + xm]);
        let dux_dy = 0.5_f32 * (u[yp] - u[ym]);
        let duy_dy = 0.5_f32 * (u[n_cells + yp] - u[n_cells + ym]);
        let mut duz_dx = 0.0_f32;
        let mut duz_dy = 0.0_f32;
        let mut dux_dz = 0.0_f32;
        let mut duy_dz = 0.0_f32;
        let mut duz_dz = 0.0_f32;
        if comptime!(is_3d) {
            let zm = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 1u32);
            let zp = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 2u32);
            duz_dx = 0.5_f32 * (u[2usize * n_cells + xp] - u[2usize * n_cells + xm]);
            duz_dy = 0.5_f32 * (u[2usize * n_cells + yp] - u[2usize * n_cells + ym]);
            dux_dz = 0.5_f32 * (u[zp] - u[zm]);
            duy_dz = 0.5_f32 * (u[n_cells + zp] - u[n_cells + zm]);
            duz_dz = 0.5_f32 * (u[2usize * n_cells + zp] - u[2usize * n_cells + zm]);
        }
        let div_u = dux_dx + duy_dy + duz_dz;
        let two_thirds = 0.6666667_f32;
        let sxx = 2.0_f32 * dux_dx - two_thirds * div_u;
        let syy = 2.0_f32 * duy_dy - two_thirds * div_u;
        let szz = 2.0_f32 * duz_dz - two_thirds * div_u;
        let sxy = dux_dy + duy_dx;
        let sxz = dux_dz + duz_dx;
        let syz = duy_dz + duz_dy;

        let mut mu_tot = comp_mu_sutherland(mu0, th_new / theta0.max(1.0e-6_f32), suth);
        if comptime!(les) {
            let s_mag_sq = 0.5_f32 * (sxx * sxx + syy * syy + szz * szz) + (sxy * sxy + sxz * sxz + syz * syz);
            let nu_t = c_smag_sq * s_mag_sq.sqrt();
            mu_tot += r_new * nu_t;
        }
        mu_tot = mu_tot.min(0.25_f32 * r_new * th_new);
        let pxx = -mu_tot * sxx;
        let pyy = -mu_tot * syy;
        let pxy = -mu_tot * sxy;
        let mut pzz = 0.0_f32;
        let mut pxz = 0.0_f32;
        let mut pyz = 0.0_f32;
        if comptime!(is_3d) {
            pzz = -mu_tot * szz;
            pxz = -mu_tot * sxz;
            pyz = -mu_tot * syz;
        }
        comp_project_pi_2nd(&mut df, ux_new, uy_new, uz_new, th_new, pxx, pyy, pzz, pxy, pxz, pyz, lattice);
    } else {
        let th_old = (t_buf[n] * theta0).clamp(th_min, th_max);
        let inv_th_old = 1.0_f32 / th_old.max(1.0e-5_f32);

        // Pull incoming shifted populations and accumulate raw moments + 2nd-order moments.
        let mut sum_f = 0.0_f32;
        let mut jx_star = 0.0_f32;
        let mut jy_star = 0.0_f32;
        let mut jz_star = 0.0_f32;
        let mut mxx = 0.0_f32;
        let mut myy = 0.0_f32;
        let mut mzz = 0.0_f32;
        let mut mxy = 0.0_f32;
        let mut mxz = 0.0_f32;
        let mut myz = 0.0_f32;

        #[unroll]
        for i in 0usize..q {
            let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            let mut f_val = fi[src_cell + slot * n_cells];
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            if comptime!(i > 0) {
                if bo == comptime!(CELL_MOVING) {
                    let nb_opp = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                    if (flags[nb_opp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                        let uwx = u[nb_opp];
                        let uwy = u[n_cells + nb_opp];
                        let mut uwz = 0.0_f32;
                        if comptime!(is_3d) {
                            uwz = u[2usize * n_cells + nb_opp];
                        }
                        let sp2 = comptime!(comp_speed2(lattice, i));
                        let w_th = comp_w_theta(lattice, sp2, th_old);
                        f_val += 2.0_f32 * r_new * (w_th * inv_th_old) * (cx * uwx + cy * uwy + cz * uwz);
                    }
                }
            }
            sum_f += f_val;
            jx_star += cx * f_val;
            jy_star += cy * f_val;
            jz_star += cz * f_val;
            mxx += cx * cx * f_val;
            myy += cy * cy * f_val;
            mxy += cx * cy * f_val;
            if comptime!(is_3d) {
                mzz += cz * cz * f_val;
                mxz += cx * cz * f_val;
                myz += cy * cz * f_val;
            }
        }

        let r_raw = (1.0_f32 + sum_f).max(0.02_f32);
        let inv_rr = 1.0_f32 / r_raw;
        let mut ux_raw = jx_star * inv_rr;
        let mut uy_raw = jy_star * inv_rr;
        let mut uz_raw = 0.0_f32;
        if comptime!(is_3d) {
            uz_raw = jz_star * inv_rr;
        }
        if comptime!(has_forcing) {
            ux_raw = comp_u_tmp[n];
            uy_raw = comp_u_tmp[n_cells + n];
            if comptime!(is_3d) {
                uz_raw = comp_u_tmp[2usize * n_cells + n];
            }
        }

        // Non-equilibrium stress tensor against `f_eq(rho_raw, u_raw, theta_old)`.
        let third_m_rt = (1.0_f32 / 3.0_f32) - r_raw * th_old;
        let pxx_neq = mxx + third_m_rt - r_raw * ux_raw * ux_raw;
        let pyy_neq = myy + third_m_rt - r_raw * uy_raw * uy_raw;
        let pxy_neq = mxy - r_raw * ux_raw * uy_raw;
        let mut pzz_neq = 0.0_f32;
        let mut pxz_neq = 0.0_f32;
        let mut pyz_neq = 0.0_f32;
        if comptime!(is_3d) {
            pzz_neq = mzz + third_m_rt - r_raw * uz_raw * uz_raw;
            pxz_neq = mxz - r_raw * ux_raw * uz_raw;
            pyz_neq = myz - r_raw * uy_raw * uz_raw;
        }

        // Finite-difference strain rate & minmod-limited 3rd-order diagonal defect `delta_Phi_alpha`.
        let xm = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 1u32);
        let xp = comp_axis_index(x, y, z, nx, ny, nz, 0u32, 2u32);
        let ym = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 1u32);
        let yp = comp_axis_index(x, y, z, nx, ny, nz, 1u32, 2u32);

        let dux_dx = 0.5_f32 * (u[xp] - u[xm]);
        let duy_dx = 0.5_f32 * (u[n_cells + xp] - u[n_cells + xm]);
        let dux_dy = 0.5_f32 * (u[yp] - u[ym]);
        let duy_dy = 0.5_f32 * (u[n_cells + yp] - u[n_cells + ym]);

        let mut duz_dx = 0.0_f32;
        let mut duz_dy = 0.0_f32;
        let mut dux_dz = 0.0_f32;
        let mut duy_dz = 0.0_f32;
        let mut duz_dz = 0.0_f32;

        let rxm = rho[xm].max(0.02_f32);
        let rxp = rho[xp].max(0.02_f32);
        let rym = rho[ym].max(0.02_f32);
        let ryp = rho[yp].max(0.02_f32);
        let uxxm = u[xm];
        let uxxp = u[xp];
        let uyym = u[n_cells + ym];
        let uyyp = u[n_cells + yp];
        let mut uzxm = 0.0_f32;
        let mut uzxp = 0.0_f32;
        let mut uzym = 0.0_f32;
        let mut uzyp = 0.0_f32;
        if comptime!(is_3d) {
            uzxm = u[2usize * n_cells + xm];
            uzxp = u[2usize * n_cells + xp];
            uzym = u[2usize * n_cells + ym];
            uzyp = u[2usize * n_cells + yp];
        }
        let txm = comp_neighbor_theta(
            xm, rxm, uxxm, u[n_cells + xm], uzxm, th_new, flags, t_buf, comp_e_tmp, gm1, theta0, th_min, th_max,
        );
        let txp = comp_neighbor_theta(
            xp, rxp, uxxp, u[n_cells + xp], uzxp, th_new, flags, t_buf, comp_e_tmp, gm1, theta0, th_min, th_max,
        );
        let tym = comp_neighbor_theta(
            ym, rym, u[ym], uyym, uzym, th_new, flags, t_buf, comp_e_tmp, gm1, theta0, th_min, th_max,
        );
        let typ = comp_neighbor_theta(
            yp, ryp, u[yp], uyyp, uzyp, th_new, flags, t_buf, comp_e_tmp, gm1, theta0, th_min, th_max,
        );

        let mut dphi_x = 0.0_f32;
        if (flags[xm] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID)
            && (flags[xp] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID)
        {
            let phi_x0 = r_new * ux_new * (ux_new * ux_new + 3.0_f32 * th_new - 1.0_f32);
            let phi_xm = rxm * uxxm * (uxxm * uxxm + 3.0_f32 * txm - 1.0_f32);
            let phi_xp = rxp * uxxp * (uxxp * uxxp + 3.0_f32 * txp - 1.0_f32);
            dphi_x = comp_minmod(phi_xp - phi_x0, phi_x0 - phi_xm);
        }

        let mut dphi_y = 0.0_f32;
        if (flags[ym] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID)
            && (flags[yp] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID)
        {
            let phi_y0 = r_new * uy_new * (uy_new * uy_new + 3.0_f32 * th_new - 1.0_f32);
            let phi_ym = rym * uyym * (uyym * uyym + 3.0_f32 * tym - 1.0_f32);
            let phi_yp = ryp * uyyp * (uyyp * uyyp + 3.0_f32 * typ - 1.0_f32);
            dphi_y = comp_minmod(phi_yp - phi_y0, phi_y0 - phi_ym);
        }

        let mut dphi_z = 0.0_f32;
        if comptime!(is_3d) {
            let zm = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 1u32);
            let zp = comp_axis_index(x, y, z, nx, ny, nz, 2u32, 2u32);
            duz_dx = 0.5_f32 * (u[2usize * n_cells + xp] - u[2usize * n_cells + xm]);
            duz_dy = 0.5_f32 * (u[2usize * n_cells + yp] - u[2usize * n_cells + ym]);
            dux_dz = 0.5_f32 * (u[zp] - u[zm]);
            duy_dz = 0.5_f32 * (u[n_cells + zp] - u[n_cells + zm]);
            duz_dz = 0.5_f32 * (u[2usize * n_cells + zp] - u[2usize * n_cells + zm]);
            if (flags[zm] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID)
                && (flags[zp] & comptime!(MASK_BOUNDARY)) != comptime!(CELL_SOLID)
            {
                let rzm = rho[zm].max(0.02_f32);
                let rzp = rho[zp].max(0.02_f32);
                let uzzm = u[2usize * n_cells + zm];
                let uzzp = u[2usize * n_cells + zp];
                let tzm = comp_neighbor_theta(
                    zm, rzm, u[zm], u[n_cells + zm], uzzm, th_new, flags, t_buf, comp_e_tmp, gm1, theta0, th_min,
                    th_max,
                );
                let tzp = comp_neighbor_theta(
                    zp, rzp, u[zp], u[n_cells + zp], uzzp, th_new, flags, t_buf, comp_e_tmp, gm1, theta0, th_min,
                    th_max,
                );
                let phi_z0 = r_new * uz_new * (uz_new * uz_new + 3.0_f32 * th_new - 1.0_f32);
                let phi_zm = rzm * uzzm * (uzzm * uzzm + 3.0_f32 * tzm - 1.0_f32);
                let phi_zp = rzp * uzzp * (uzzp * uzzp + 3.0_f32 * tzp - 1.0_f32);
                dphi_z = comp_minmod(phi_zp - phi_z0, phi_z0 - phi_zm);
            }
        }

        let div_u = dux_dx + duy_dy + duz_dz;
        let two_thirds = 0.6666667_f32;
        let sxx = 2.0_f32 * dux_dx - two_thirds * div_u;
        let syy = 2.0_f32 * duy_dy - two_thirds * div_u;
        let szz = 2.0_f32 * duz_dz - two_thirds * div_u;
        let sxy = dux_dy + duy_dx;
        let sxz = dux_dz + duz_dx;
        let syz = duy_dz + duz_dy;

        let s_shock = comp_ss[n];
        let mut tau_eff = comp_tau_eff(mu0, r_new, th_new, theta0, suth, s_shock);
        if comptime!(les) {
            let s_mag_sq = 0.5_f32 * (sxx * sxx + syy * syy + szz * szz) + (sxy * sxy + sxz * sxz + syz * syz);
            let nu_t = c_smag_sq * s_mag_sq.sqrt();
            tau_eff = (tau_eff + nu_t / th_new.max(1.0e-5_f32)).min(5.0_f32);
        }

        let sig_th = ((th_new - 0.08_f32) / 0.18_f32).clamp(0.0_f32, 1.0_f32);
        let sigma = (0.05_f32 + 0.90_f32 * sig_th) * (1.0_f32 - s_shock);
        let one_m_sigma = 1.0_f32 - sigma;
        let tr_coeff = -tau_eff * r_new * th_new;

        let pxx_hrr = sigma * pxx_neq + one_m_sigma * (tr_coeff * sxx);
        let pyy_hrr = sigma * pyy_neq + one_m_sigma * (tr_coeff * syy);
        let pxy_hrr = sigma * pxy_neq + one_m_sigma * (tr_coeff * sxy);
        let mut pzz_hrr = 0.0_f32;
        let mut pxz_hrr = 0.0_f32;
        let mut pyz_hrr = 0.0_f32;
        if comptime!(is_3d) {
            pzz_hrr = sigma * pzz_neq + one_m_sigma * (tr_coeff * szz);
            pxz_hrr = sigma * pxz_neq + one_m_sigma * (tr_coeff * sxz);
            pyz_hrr = sigma * pyz_neq + one_m_sigma * (tr_coeff * syz);
        }

        let mut f1 = Array::<f32>::new(27usize);
        comp_project_pi_2nd(
            &mut f1, ux_new, uy_new, uz_new, th_new, pxx_hrr, pyy_hrr, pzz_hrr, pxy_hrr, pxz_hrr, pyz_hrr, lattice,
        );

        // Project 3rd-order diagonal defect separately and add outside `relax_f1` using the exact
        // discrete Chapman–Enskog cancellation coefficient for all `tau_eff > 0.5` and `sigma in [0, 1]`,
        // tapered smoothly to 0 for low temperatures (`th <= 0.08`) via `sig_th`:
        //   a_hrr = (1 - 1/tau_eff) * sigma,  c_def = -0.5 * (1 + a_hrr) * (1 - s_shock) * sig_th.
        let mut f_def = Array::<f32>::new(27usize);
        let mut dz_def = 0.0_f32;
        if comptime!(is_3d) {
            dz_def = dphi_z;
        }
        comp_project_pi_2nd(
            &mut f_def, ux_new, uy_new, uz_new, th_new, dphi_x, dphi_y, dz_def, 0.0_f32, 0.0_f32, 0.0_f32, lattice,
        );

        // Optional Guo forcing source projection when body/porous/MHD forces are active.
        let relax_f1 = 1.0_f32 - 1.0_f32 / tau_eff;
        let a_hrr = relax_f1 * sigma;
        let c_def = -0.5_f32 * (1.0_f32 + a_hrr) * (1.0_f32 - s_shock) * sig_th;
        if comptime!(has_forcing) {
            let fx_tot = 2.0_f32 * (r_raw * ux_raw - jx_star);
            let fy_tot = 2.0_f32 * (r_raw * uy_raw - jy_star);
            let mut fz_tot = 0.0_f32;
            if comptime!(is_3d) {
                fz_tot = 2.0_f32 * (r_raw * uz_raw - jz_star);
            }
            let guo_scale = 1.0_f32 - 0.5_f32 / tau_eff;
            let inv_th = 1.0_f32 / th_new.max(1.0e-5_f32);
            let inv_th2 = inv_th * inv_th;
            #[unroll]
            for i in 0usize..q {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let sp2 = comptime!(comp_speed2(lattice, i));
                let w_th = comp_w_theta(lattice, sp2, th_new);
                let cu = cx * ux_new + cy * uy_new + cz * uz_new;
                let force_i = guo_scale
                    * w_th
                    * (((cx - ux_new) * inv_th + cu * cx * inv_th2) * fx_tot
                        + ((cy - uy_new) * inv_th + cu * cy * inv_th2) * fy_tot
                        + ((cz - uz_new) * inv_th + cu * cz * inv_th2) * fz_tot);
                df[i] = relax_f1 * f1[i] + c_def * f_def[i] + force_i;
            }
        } else {
            #[unroll]
            for i in 0usize..q {
                df[i] = relax_f1 * f1[i] + c_def * f_def[i];
            }
        }
    }

    // Per-cell positivity limiter `alpha_pos in [0, 1]` conserving mass and momentum identically.
    // Directions with `feq_abs <= 1e-12` (which occur naturally in supersonic free streams on
    // standard lattices) are exempt from collapsing `alpha_pos` to 0, while non-finite `df` values
    // still safely zero `alpha_pos`.
    let mut alpha_pos = 1.0_f32;
    #[unroll]
    for i in 0usize..q {
        let w = comptime!(lattice_w(lattice, i));
        let feq_abs = feq[i] + w;
        let dfi = df[i];
        let pos_bound = if feq_abs > 1.0e-4_f32 * r_new * w {
            feq_abs
        } else {
            0.25_f32 * r_new * w
        };
        if !(dfi == dfi && dfi > -1.0e30_f32 && dfi < 1.0e30_f32) {
            alpha_pos = 0.0_f32;
        } else if dfi < 0.0_f32 {
            let lim = (0.95_f32 * pos_bound) / (-dfi);
            if lim < alpha_pos {
                alpha_pos = lim;
            }
        }
    }
    alpha_pos = if alpha_pos >= 0.0_f32 && alpha_pos <= 1.0_f32 { alpha_pos } else { 0.0_f32 };

    #[unroll]
    for i in 0usize..q {
        let dst = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, next_parity));
        let mut f_out = feq[i] + alpha_pos * df[i];
        if comptime!(use_hllc && i > 0) {
            let nb_fwd = *Sequence::<usize>::index(&j, comptime!(i));
            if (flags[nb_fwd] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let uwx = u[nb_fwd];
                let uwy = u[n_cells + nb_fwd];
                let mut uwz = 0.0_f32;
                if comptime!(is_3d) {
                    uwz = u[2usize * n_cells + nb_fwd];
                }
                let sp2 = comptime!(comp_speed2(lattice, i));
                let w = comptime!(lattice_w(lattice, i));
                let w_th = comp_w_theta(lattice, sp2, th_new);
                let cu_w = cx * uwx + cy * uwy + cz * uwz;
                let feq_solid_i = r_new * w_th * (1.0_f32 + cu_w / th_new.max(1.0e-5_f32)) - w;
                f_out = feq_solid_i + alpha_pos * df[i];
            }
        }
        fi[dst + slot * n_cells] = f_out;
    }

    comp_t_tmp[n] = th_new / theta0;
}

// ============================================================================
// Launchers
// ============================================================================

#[inline]
fn has_vol_force(cfg: CoreLaunchCfg) -> bool {
    cfg.f_vol[0] != 0.0 || cfg.f_vol[1] != 0.0 || cfg.f_vol[2] != 0.0
}

pub fn launch_comp_seed_equil(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    comp_e: &Handle,
) {
    let n = cfg.cells();
    if n == 0 {
        return;
    }
    let (cube_count, cube_dim) = cell_dispatch(cfg);
    unsafe {
        comp_seed_equil_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(fi.clone(), cfg.q() * n),
            BufferArg::from_raw_parts(rho.clone(), n),
            BufferArg::from_raw_parts(u.clone(), 3 * n),
            BufferArg::from_raw_parts(t_buf.clone(), n),
            BufferArg::from_raw_parts(comp_e.clone(), n),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            comp.gamma,
            comp.theta0,
            comp.theta_min(),
            comp.theta_max(),
            cfg.lattice_code(),
        );
    }
}

pub fn launch_comp_apply_boundary_equil(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    comp_e: &Handle,
) {
    let n = cfg.cells();
    if n == 0 {
        return;
    }
    let (cube_count, cube_dim) = cell_dispatch(cfg);
    unsafe {
        comp_apply_boundary_equil_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(fi.clone(), cfg.q() * n),
            BufferArg::from_raw_parts(flags.clone(), n),
            BufferArg::from_raw_parts(rho.clone(), n),
            BufferArg::from_raw_parts(u.clone(), 3 * n),
            BufferArg::from_raw_parts(t_buf.clone(), n),
            BufferArg::from_raw_parts(comp_e.clone(), n),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            comp.gamma,
            comp.theta0,
            comp.theta_min(),
            comp.theta_max(),
            cfg.lattice_code(),
            (t & 1) != 0,
        );
    }
}

pub fn launch_comp_shock_sensor_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    comp_ss: &Handle,
    ibox: InteriorBox,
) {
    let n = cfg.cells();
    if n == 0 || ibox.cells() == 0 {
        return;
    }
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        comp_shock_sensor_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n),
            BufferArg::from_raw_parts(rho.clone(), n),
            BufferArg::from_raw_parts(u.clone(), 3 * n),
            BufferArg::from_raw_parts(t_buf.clone(), n),
            BufferArg::from_raw_parts(comp_ss.clone(), n),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            comp.gamma,
            comp.theta0,
            cfg.nz > 1,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_comp_pull_macro_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    f_field: Option<&Handle>,
    dummy_f32: &Handle,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
    comp_rho_tmp: &Handle,
    comp_u_tmp: &Handle,
    ibox: InteriorBox,
) {
    let n = cfg.cells();
    if n == 0 || ibox.cells() == 0 {
        return;
    }
    let (ff_h, ff_len, has_ff) = match f_field {
        Some(h) => (h, 3 * n, true),
        None => (dummy_f32, 1, false),
    };
    let (pt_h, pt_len, has_porous) = match porous {
        Some((h, len)) if len > 0 => (h, len, true),
        _ => (dummy_f32, 1, false),
    };
    let e_eff = mhd.effective_e();
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        comp_pull_macro_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(fi.clone(), cfg.q() * n),
            BufferArg::from_raw_parts(flags.clone(), n),
            BufferArg::from_raw_parts(rho.clone(), n),
            BufferArg::from_raw_parts(u.clone(), 3 * n),
            BufferArg::from_raw_parts(t_buf.clone(), n),
            BufferArg::from_raw_parts(ff_h.clone(), ff_len),
            BufferArg::from_raw_parts(pt_h.clone(), pt_len),
            BufferArg::from_raw_parts(comp_rho_tmp.clone(), n),
            BufferArg::from_raw_parts(comp_u_tmp.clone(), 3 * n),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            cfg.f_vol[0],
            cfg.f_vol[1],
            cfg.f_vol[2],
            mhd.b[0],
            mhd.b[1],
            mhd.b[2],
            mhd.sigma,
            e_eff[0],
            e_eff[1],
            e_eff[2],
            comp.theta0,
            cfg.lattice_code(),
            (t & 1) != 0,
            has_ff,
            has_porous,
            mhd.enabled,
            comp.use_hllc(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_comp_boundary_refresh_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    flags: &Handle,
    face_bc: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    comp_e_tmp: &Handle,
    ibox: InteriorBox,
) {
    let n = cfg.cells();
    if n == 0 || ibox.cells() == 0 {
        return;
    }
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        comp_boundary_refresh_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n),
            BufferArg::from_raw_parts(face_bc.clone(), COMP_FACE_BC_LEN),
            BufferArg::from_raw_parts(rho.clone(), n),
            BufferArg::from_raw_parts(u.clone(), 3 * n),
            BufferArg::from_raw_parts(t_buf.clone(), n),
            BufferArg::from_raw_parts(comp_e_tmp.clone(), n),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            comp.gamma,
            comp.theta0,
            comp.theta_min(),
            comp.theta_max(),
            cfg.nz > 1,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_comp_flux_energy_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    flags: &Handle,
    comp_rho_tmp: &Handle,
    comp_u_tmp: &Handle,
    t_buf: &Handle,
    comp_e: &Handle,
    comp_ss: &Handle,
    rho: &Handle,
    u: &Handle,
    comp_e_tmp: &Handle,
    ibox: InteriorBox,
) {
    let n = cfg.cells();
    if n == 0 || ibox.cells() == 0 {
        return;
    }
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        comp_flux_energy_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n),
            BufferArg::from_raw_parts(comp_rho_tmp.clone(), n),
            BufferArg::from_raw_parts(comp_u_tmp.clone(), 3 * n),
            BufferArg::from_raw_parts(t_buf.clone(), n),
            BufferArg::from_raw_parts(comp_e.clone(), n),
            BufferArg::from_raw_parts(comp_ss.clone(), n),
            BufferArg::from_raw_parts(rho.clone(), n),
            BufferArg::from_raw_parts(u.clone(), 3 * n),
            BufferArg::from_raw_parts(comp_e_tmp.clone(), n),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            comp.mu0(cfg.tau0),
            comp.gamma,
            comp.pr,
            comp.theta0,
            comp.suth,
            comp.theta_min(),
            comp.theta_max(),
            cfg.nz > 1,
            comp.use_hllc(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn launch_comp_collide_store_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    comp_ss: &Handle,
    rho: &Handle,
    u: &Handle,
    comp_e_tmp: &Handle,
    comp_t_tmp: &Handle,
    comp_u_tmp: &Handle,
    has_forcing: bool,
    ibox: InteriorBox,
) {
    let n = cfg.cells();
    if n == 0 || ibox.cells() == 0 {
        return;
    }
    let c_smag_sq = if cfg.les { 0.16_f32 * 0.16_f32 } else { 0.0_f32 };
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        comp_collide_store_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(fi.clone(), cfg.q() * n),
            BufferArg::from_raw_parts(flags.clone(), n),
            BufferArg::from_raw_parts(t_buf.clone(), n),
            BufferArg::from_raw_parts(comp_ss.clone(), n),
            BufferArg::from_raw_parts(rho.clone(), n),
            BufferArg::from_raw_parts(u.clone(), 3 * n),
            BufferArg::from_raw_parts(comp_e_tmp.clone(), n),
            BufferArg::from_raw_parts(comp_t_tmp.clone(), n),
            BufferArg::from_raw_parts(comp_u_tmp.clone(), 3 * n),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            comp.mu0(cfg.tau0),
            comp.gamma,
            comp.theta0,
            comp.suth,
            comp.theta_min(),
            comp.theta_max(),
            c_smag_sq,
            cfg.lattice_code(),
            (t & 1) != 0,
            cfg.les,
            has_forcing || has_vol_force(cfg),
            comp.use_hllc(),
        );
    }
}

const COMP_REFILL_WORKGROUP: u32 = 128;
const COMP_REFILL_MAX_GROUPS: u32 = 32768;

/// Compressible equilibrium refill kernel for newly uncovered moving-solid cells (8 storage
/// buffers): packs per-cell state as `[rho, ux, uy, uz, t_tilde]` (stride 5) in `refill_state`,
/// seeds shifted factorized equilibrium DDFs at parity `t & 1` (outgoing slots plus incoming
/// slots from still-solid `CELL_SOLID` neighbors), and updates `rho`, `u`, `t_buf`, and `comp_e`.
#[cube(launch_unchecked)]
pub fn comp_refill_kernel(
    fi: &mut [f32],
    flags: &[u32],
    rho: &mut [f32],
    u: &mut [f32],
    t_buf: &mut [f32],
    comp_e: &mut [f32],
    cells: &[u32],
    refill_state: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    gamma: f32,
    theta0: f32,
    th_min: f32,
    th_max: f32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(COMP_REFILL_WORKGROUP as usize);
    let q = comptime!(lattice_q(lattice));
    let inv_gm1 = 1.0_f32 / (gamma - 1.0_f32);
    let is_3d = comptime!(lattice != LATTICE_D2Q9);

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let sb = k * 5usize;
        let r_bar = refill_state[sb].max(0.02_f32);
        let uox = refill_state[sb + 1usize];
        let uoy = refill_state[sb + 2usize];
        let mut uoz = 0.0_f32;
        if comptime!(is_3d) {
            uoz = refill_state[sb + 3usize];
        }
        let t_bar = refill_state[sb + 4usize].max(0.05_f32);
        let th_bar = (t_bar * theta0).clamp(th_min, th_max);

        rho[cn] = r_bar;
        u[cn] = uox;
        u[n_cells_tot + cn] = uoy;
        u[2usize * n_cells_tot + cn] = uoz;
        t_buf[cn] = th_bar / theta0;
        comp_e[cn] = comp_total_energy(r_bar, uox, uoy, uoz, th_bar, inv_gm1);

        let j = lattice_neighbor_indices_linear(cn, nx, ny, nz, lattice);
        let mut feq = Array::<f32>::new(27usize);
        calc_feq_comp_shifted(&mut feq, r_bar, uox, uoy, uoz, th_bar, lattice);
        #[unroll]
        for i in 0usize..q {
            let slot = comptime!(esoteric_slot(i, parity));
            let val = feq[i];
            let dst_out = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            fi[dst_out + slot * n_cells_tot] = val;
            if comptime!(i > 0) {
                let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                if (flags[s] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                    let dst_in = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    fi[dst_in + slot * n_cells_tot] = val;
                }
            }
        }

        k += stride;
    }
}

/// Refills newly uncovered fluid cells in `comp=1` mode using stride-5 `refill_state`
/// (`[rho, ux, uy, uz, t_tilde]`).
#[allow(clippy::too_many_arguments)]
pub fn launch_comp_refill(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    comp_e: &Handle,
    cells: &Handle,
    refill_state: &Handle,
    n_cells: u32,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let listed = n_cells as usize;
    let n_groups = n_cells.div_ceil(COMP_REFILL_WORKGROUP).clamp(1, COMP_REFILL_MAX_GROUPS);
    let cube_count = CubeCount::Static(n_groups, 1, 1);
    let cube_dim = CubeDim::new_1d(COMP_REFILL_WORKGROUP);
    let parity = (t & 1) != 0;
    unsafe {
        comp_refill_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(fi.clone(), q * n_tot),
            BufferArg::from_raw_parts(flags.clone(), n_tot),
            BufferArg::from_raw_parts(rho.clone(), n_tot),
            BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
            BufferArg::from_raw_parts(t_buf.clone(), n_tot),
            BufferArg::from_raw_parts(comp_e.clone(), n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(refill_state.clone(), 5 * listed),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            comp.gamma,
            comp.theta0,
            comp.theta_min(),
            comp.theta_max(),
            cfg.lattice_code(),
            parity,
        );
    }
}

const COMP_EXTREMA_WORKGROUP: u32 = 256;
const COMP_EXTREMA_MAX_GROUPS: u32 = 1024;

/// Portable ordered-`u32` reduction computing `(rho_min, rho_max, ma_max)` over interior
/// `CELL_FLUID` / `CELL_MOVING` cells inside `ibox` (5 storage buffers).
/// `out_bits` holds 3 `u32` words `[rho_min_inv, rho_max_key, ma_sq_max_key]`, zero-initialized
/// before launch.
#[cube(launch_unchecked)]
pub fn comp_extrema_kernel(
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    t_buf: &[f32],
    out_bits: &[Atomic<u32>],
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    gamma: f32,
    theta0: f32,
    #[comptime] subgrid: bool,
    #[comptime] is_3d: bool,
) {
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let n_cells = nx_u * ny_u * (nz as usize);
    let hx_u = hx as usize;
    let hy_u = hy as usize;
    let hz_u = hz as usize;
    let inx_u = inx as usize;
    let iny_u = iny as usize;
    let n_sub = inx_u * iny_u * (inz as usize);
    let total_threads = CUBE_COUNT * (comptime!(COMP_EXTREMA_WORKGROUP as usize));
    let mut local_rmin_inv = 0u32;
    let mut local_rmax = 0u32;
    let mut local_mamax = 0u32;
    let mut tid = ABSOLUTE_POS;

    while tid < n_sub {
        let idx = if comptime!(subgrid) {
            let lx = tid % inx_u;
            let rem = tid / inx_u;
            let ly = rem % iny_u;
            let lz = rem / iny_u;
            let x = hx_u + lx;
            let y = hy_u + ly;
            let z = hz_u + lz;
            (z * ny_u + y) * nx_u + x
        } else {
            tid
        };
        if comp_is_fluid_or_moving(flags[idx]) {
            let r_val = rho[idx];
            let r_bits = u32::reinterpret(r_val);
            let r_nan = (r_bits & 0x7FFF_FFFF_u32) > 0x7F80_0000_u32;
            let mut r_min_inv = 0u32;
            let mut r_max_k = 0u32;
            if r_nan {
                r_min_inv = comptime!(TRANGE_NAN_SENTINEL);
                r_max_k = comptime!(TRANGE_NAN_SENTINEL);
            } else if r_val == 0.0_f32 {
                r_min_inv = 0x7FFF_FFFF_u32;
                r_max_k = 0x8000_0000_u32;
            } else if (r_bits & 0x8000_0000_u32) != 0u32 {
                r_min_inv = r_bits;
                r_max_k = 0xFFFF_FFFF_u32 - r_bits;
            } else {
                let ordered = r_bits | 0x8000_0000_u32;
                r_min_inv = 0xFFFF_FFFF_u32 - ordered;
                r_max_k = ordered;
            }
            if r_min_inv > local_rmin_inv {
                local_rmin_inv = r_min_inv;
            }
            if r_max_k > local_rmax {
                local_rmax = r_max_k;
            }

            let ux = u[idx];
            let uy = u[n_cells + idx];
            let mut uz = 0.0_f32;
            if comptime!(is_3d) {
                uz = u[2usize * n_cells + idx];
            }
            let ma_sq = (ux * ux + uy * uy + uz * uz) / (gamma * (t_buf[idx] * theta0).max(1.0e-6_f32));
            let m_bits = u32::reinterpret(ma_sq);
            let m_nan = (m_bits & 0x7FFF_FFFF_u32) > 0x7F80_0000_u32;
            let mut m_max_k = 0u32;
            if m_nan {
                m_max_k = comptime!(TRANGE_NAN_SENTINEL);
            } else if ma_sq == 0.0_f32 {
                m_max_k = 0x8000_0000_u32;
            } else if (m_bits & 0x8000_0000_u32) != 0u32 {
                m_max_k = 0xFFFF_FFFF_u32 - m_bits;
            } else {
                m_max_k = m_bits | 0x8000_0000_u32;
            }
            if m_max_k > local_mamax {
                local_mamax = m_max_k;
            }
        }
        tid += total_threads;
    }

    comptime!(assert_eq!(COMP_EXTREMA_WORKGROUP, 256));
    let mut s_rmin = Shared::<[u32]>::new_slice(256usize);
    let mut s_rmax = Shared::<[u32]>::new_slice(256usize);
    let mut s_mamax = Shared::<[u32]>::new_slice(256usize);
    let upos = UNIT_POS as usize;
    s_rmin[upos] = local_rmin_inv;
    s_rmax[upos] = local_rmax;
    s_mamax[upos] = local_mamax;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            let o_rmin = s_rmin[upos + stride];
            if o_rmin > s_rmin[upos] {
                s_rmin[upos] = o_rmin;
            }
            let o_rmax = s_rmax[upos + stride];
            if o_rmax > s_rmax[upos] {
                s_rmax[upos] = o_rmax;
            }
            let o_ma = s_mamax[upos + stride];
            if o_ma > s_mamax[upos] {
                s_mamax[upos] = o_ma;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        out_bits[0usize].fetch_max(s_rmin[0usize]);
        out_bits[1usize].fetch_max(s_rmax[0usize]);
        out_bits[2usize].fetch_max(s_mamax[0usize]);
    }
}

/// Enqueues `comp_extrema_kernel` over interior box `ibox` into a zero-initialized 3-`u32` buffer.
pub fn enqueue_comp_extrema_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    out_bits: &Handle,
    ibox: InteriorBox,
) {
    let n_tot = cfg.cells();
    let n_sub = ibox.cells();
    if n_tot == 0 || n_sub == 0 {
        return;
    }
    let n_groups = (n_sub as u32).div_ceil(COMP_EXTREMA_WORKGROUP).clamp(1, COMP_EXTREMA_MAX_GROUPS);
    let cube_count = CubeCount::Static(n_groups, 1, 1);
    let cube_dim = CubeDim::new_1d(COMP_EXTREMA_WORKGROUP);
    let subgrid = ibox.hx != 0
        || ibox.hy != 0
        || ibox.hz != 0
        || ibox.inx != cfg.nx
        || ibox.iny != cfg.ny
        || ibox.inz != cfg.nz;
    unsafe {
        comp_extrema_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_tot),
            BufferArg::from_raw_parts(rho.clone(), n_tot),
            BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
            BufferArg::from_raw_parts(t_buf.clone(), n_tot),
            BufferArg::from_raw_parts(out_bits.clone(), 3),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            comp.gamma,
            comp.theta0,
            subgrid,
            cfg.nz > 1,
        );
    }
}

/// Decodes raw `[rho_min_inv, rho_max_key, ma_sq_max_key]` from `comp_extrema_kernel` into
/// `(rho_min, rho_max, ma_max)`, returning `None` if no fluid/moving cells were visited.
#[inline]
pub fn decode_comp_extrema_bits(rho_min_inv: u32, rho_max_k: u32, ma_sq_max_k: u32) -> Option<(f64, f64, f64)> {
    if rho_min_inv == 0 && rho_max_k == 0 && ma_sq_max_k == 0 {
        return None;
    }
    let (r_min, r_max) = decode_temp_minmax_bits(rho_min_inv, rho_max_k)?;
    let ma_max = if ma_sq_max_k == 0 {
        0.0
    } else if ma_sq_max_k == TRANGE_NAN_SENTINEL {
        f64::NAN
    } else {
        decode_temp_minmax_bits(0xFFFF_FFFF_u32 - ma_sq_max_k, ma_sq_max_k)
            .map_or(f64::NAN, |(_, ma_sq)| if ma_sq.is_finite() && ma_sq >= 0.0 { ma_sq.sqrt() } else { f64::NAN })
    };
    Some((r_min, r_max, ma_max))
}

/// Convenience full-grid compressible step (Pass 1a -> 1b -> 3 -> 2 -> 4). Caller swaps
/// `(t_buf <-> comp_t_tmp)` and `(comp_e <-> comp_e_tmp)` after this returns.
#[allow(clippy::too_many_arguments)]
pub fn launch_comp_step_full(
    client: &Client,
    cfg: CoreLaunchCfg,
    comp: CompressibleCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    comp_e: &Handle,
    comp_ss: &Handle,
    comp_rho_tmp: &Handle,
    comp_u_tmp: &Handle,
    comp_t_tmp: &Handle,
    comp_e_tmp: &Handle,
    face_bc: &Handle,
    f_field: Option<&Handle>,
    dummy_f32: &Handle,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
) {
    let ibox = InteriorBox::full(cfg.nx, cfg.ny, cfg.nz);
    launch_comp_shock_sensor_sub(client, cfg, comp, flags, rho, u, t_buf, comp_ss, ibox);
    launch_comp_pull_macro_sub(
        client,
        cfg,
        comp,
        t,
        fi,
        flags,
        rho,
        u,
        t_buf,
        f_field,
        dummy_f32,
        porous,
        mhd,
        comp_rho_tmp,
        comp_u_tmp,
        ibox,
    );
    launch_comp_flux_energy_sub(
        client,
        cfg,
        comp,
        flags,
        comp_rho_tmp,
        comp_u_tmp,
        t_buf,
        comp_e,
        comp_ss,
        rho,
        u,
        comp_e_tmp,
        ibox,
    );
    launch_comp_boundary_refresh_sub(client, cfg, comp, flags, face_bc, rho, u, t_buf, comp_e_tmp, ibox);
    let has_forcing = f_field.is_some() || porous.is_some_and(|(_, l)| l > 0) || mhd.enabled;
    launch_comp_collide_store_sub(
        client,
        cfg,
        comp,
        t,
        fi,
        flags,
        t_buf,
        comp_ss,
        rho,
        u,
        comp_e_tmp,
        comp_t_tmp,
        comp_u_tmp,
        has_forcing,
        ibox,
    );
}

// ============================================================================
// Host unit tests (equilibria, D3Q19 folding, projection, positivity limiter)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::core::{LATTICE_D3Q27, lattice_from_code};

    fn phi_h(u: f64, th: f64, c: i32) -> f64 {
        let base = u * u + th;
        match c {
            0 => 1.0 - base,
            1 => 0.5 * (u + base),
            _ => 0.5 * (-u + base),
        }
    }

    fn psi_h(c: i32) -> f64 {
        if c == 0 { -1.0 } else { 0.5 }
    }

    fn eta_h(c: i32) -> f64 {
        match c {
            0 => 0.0,
            1 => 0.5,
            _ => -0.5,
        }
    }

    fn fold_d3q19_h(out: &mut [f64; 19], fx: [f64; 3], fy: [f64; 3], fz: [f64; 3], scale: f64) {
        for (ix, &sx) in [1_i32, -1].iter().enumerate() {
            let xval = fx[if ix == 0 { 1 } else { 2 }];
            for (iy, &sy) in [1_i32, -1].iter().enumerate() {
                let yval = fy[if iy == 0 { 1 } else { 2 }];
                for (iz, &sz) in [1_i32, -1].iter().enumerate() {
                    let zval = fz[if iz == 0 { 1 } else { 2 }];
                    let q = scale * xval * yval * zval;
                    out[0] += q;
                    out[if sx == 1 { 1 } else { 2 }] -= q;
                    out[if sy == 1 { 3 } else { 4 }] -= q;
                    out[if sz == 1 { 5 } else { 6 }] -= q;
                    let xy = match (sx, sy) {
                        (1, 1) => 7,
                        (-1, -1) => 8,
                        (1, -1) => 9,
                        _ => 10,
                    };
                    let xz = match (sx, sz) {
                        (1, 1) => 11,
                        (-1, -1) => 12,
                        (1, -1) => 13,
                        _ => 14,
                    };
                    let yz = match (sy, sz) {
                        (1, 1) => 15,
                        (-1, -1) => 16,
                        (1, -1) => 17,
                        _ => 18,
                    };
                    out[xy] += q;
                    out[xz] += q;
                    out[yz] += q;
                }
            }
        }
    }

    fn feq_abs_host(lattice: u32, rho: f64, u: [f64; 3], th: f64) -> Vec<f64> {
        let q = lattice_q(lattice);
        let mut out = vec![0.0_f64; q];
        let fx = [phi_h(u[0], th, 0), phi_h(u[0], th, 1), phi_h(u[0], th, -1)];
        let fy = [phi_h(u[1], th, 0), phi_h(u[1], th, 1), phi_h(u[1], th, -1)];
        let fz = [phi_h(u[2], th, 0), phi_h(u[2], th, 1), phi_h(u[2], th, -1)];
        let idx = |c: i32| match c {
            0 => 0,
            1 => 1,
            _ => 2,
        };
        for i in 0..q {
            let cx = lattice_cx(lattice, i);
            let cy = lattice_cy(lattice, i);
            let cz = lattice_cz(lattice, i);
            out[i] = if lattice == LATTICE_D2Q9 {
                rho * fx[idx(cx)] * fy[idx(cy)]
            } else {
                rho * fx[idx(cx)] * fy[idx(cy)] * fz[idx(cz)]
            };
        }
        if lattice == LATTICE_D3Q19 {
            let mut arr = [0.0_f64; 19];
            arr.copy_from_slice(&out);
            fold_d3q19_h(&mut arr, fx, fy, fz, rho);
            out.copy_from_slice(&arr);
        }
        out
    }

    #[test]
    fn factorized_equilibrium_matches_moments_and_rest_weights() {
        let rho = 1.7;
        let u = [0.19, -0.11, 0.07];
        let th = 0.08;
        for lattice in [LATTICE_D2Q9, LATTICE_D3Q19, LATTICE_D3Q27] {
            let kind = lattice_from_code(lattice);
            let f = feq_abs_host(lattice, rho, u, th);
            let rest = feq_abs_host(lattice, 1.0, [0.0; 3], th);
            for i in 0..f.len() {
                assert!((rest[i] - comp_w_theta_host(lattice, i, th as f32) as f64).abs() < 1e-6);
            }
            let c = kind.velocities();
            let d = kind.dim();
            let m0: f64 = f.iter().sum();
            assert!((m0 - rho).abs() < 1e-12);
            for a in 0..d {
                let m1: f64 = f.iter().enumerate().map(|(i, &fi)| fi * c[i][a] as f64).sum();
                assert!((m1 - rho * u[a]).abs() < 1e-12);
                for b in 0..d {
                    let m2: f64 = f.iter().enumerate().map(|(i, &fi)| fi * (c[i][a] * c[i][b]) as f64).sum();
                    let exp = rho * (u[a] * u[b] + if a == b { th } else { 0.0 });
                    assert!((m2 - exp).abs() < 1e-12);
                    for g in 0..d {
                        if lattice == LATTICE_D3Q19 && a != b && b != g && a != g {
                            continue;
                        }
                        let m3: f64 =
                            f.iter().enumerate().map(|(i, &fi)| fi * (c[i][a] * c[i][b] * c[i][g]) as f64).sum();
                        let exp3 = if a == b && b == g {
                            rho * u[a]
                        } else {
                            let dab = if a == b { th } else { 0.0 };
                            let dag = if a == g { th } else { 0.0 };
                            let dbg = if b == g { th } else { 0.0 };
                            rho * (u[a] * u[b] * u[g] + u[a] * dbg + u[b] * dag + u[g] * dab)
                        };
                        assert!((m3 - exp3).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn factorized_2nd_projection_preserves_zero_mass_momentum_and_exact_stress() {
        let th = 0.06;
        let p = [0.03, -0.02, 0.01, 0.015, -0.008, 0.006];
        let fx = [phi_h(0.0, th, 0), phi_h(0.0, th, 1), phi_h(0.0, th, -1)];
        let fy = [phi_h(0.0, th, 0), phi_h(0.0, th, 1), phi_h(0.0, th, -1)];
        let fz = [phi_h(0.0, th, 0), phi_h(0.0, th, 1), phi_h(0.0, th, -1)];
        let sx = [psi_h(0), psi_h(1), psi_h(-1)];
        let sy = sx;
        let sz = sx;
        let ex = [eta_h(0), eta_h(1), eta_h(-1)];
        let ey = ex;
        let ez = ex;
        let idx = |c: i32| match c {
            0 => 0,
            1 => 1,
            _ => 2,
        };
        for lattice in [LATTICE_D2Q9, LATTICE_D3Q19, LATTICE_D3Q27] {
            let kind = lattice_from_code(lattice);
            let q = kind.q();
            let c = kind.velocities();
            let d = kind.dim();
            let mut f1 = vec![0.0_f64; q];
            for i in 0..q {
                let (ix, iy, iz) = (idx(c[i][0]), idx(c[i][1]), idx(c[i][2]));
                f1[i] = if lattice == LATTICE_D2Q9 {
                    p[0] * sx[ix] * fy[iy] + p[1] * fx[ix] * sy[iy] + p[3] * ex[ix] * ey[iy]
                } else {
                    p[0] * sx[ix] * fy[iy] * fz[iz]
                        + p[1] * fx[ix] * sy[iy] * fz[iz]
                        + p[2] * fx[ix] * fy[iy] * sz[iz]
                        + p[3] * ex[ix] * ey[iy] * fz[iz]
                        + p[4] * ex[ix] * fy[iy] * ez[iz]
                        + p[5] * fx[ix] * ey[iy] * ez[iz]
                };
            }
            if lattice == LATTICE_D3Q19 {
                let mut arr = [0.0_f64; 19];
                arr.copy_from_slice(&f1);
                fold_d3q19_h(&mut arr, sx, fy, fz, p[0]);
                fold_d3q19_h(&mut arr, fx, sy, fz, p[1]);
                fold_d3q19_h(&mut arr, fx, fy, sz, p[2]);
                fold_d3q19_h(&mut arr, ex, ey, fz, p[3]);
                fold_d3q19_h(&mut arr, ex, fy, ez, p[4]);
                fold_d3q19_h(&mut arr, fx, ey, ez, p[5]);
                f1.copy_from_slice(&arr);
            }
            let m0: f64 = f1.iter().sum();
            assert!(m0.abs() < 1e-12);
            for a in 0..d {
                let m1: f64 = f1.iter().enumerate().map(|(i, &v)| v * c[i][a] as f64).sum();
                assert!(m1.abs() < 1e-12);
            }
            let p_mat = [[p[0], p[3], p[4]], [p[3], p[1], p[5]], [p[4], p[5], p[2]]];
            for a in 0..d {
                for b in 0..d {
                    let m2: f64 = f1.iter().enumerate().map(|(i, &v)| v * (c[i][a] * c[i][b]) as f64).sum();
                    assert!((m2 - p_mat[a][b]).abs() < 1e-12);
                }
            }
        }
    }
}
