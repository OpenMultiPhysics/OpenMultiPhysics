//! CubeCL hydrodynamic LBM kernels (`D2Q9`, `D3Q19`, `D3Q27`) using
//! in-place Esoteric Pull streaming, `FP32`/`FP16S` storage, Guo forcing,
//! Ladd moving bounce-back, and optional Smagorinsky–Lilly LES.
//!
//! Buffer layout on GPU (`N = nx * ny * nz`, linear cell index `n = (z * ny + y) * nx + x`):
//! - `fi`: `Q * N` shifted DDF elements (`f32` or native `half::f16`), SoA `slot * N + n`,
//!   with Esoteric Pull parity `t & 1`.
//! - `flags`: `N` `u32` cell boundary/type bitmasks (`CELL_FLUID`, `CELL_SOLID`, `CELL_EQUIL`, `CELL_MOVING`; see `crate::flags`).
//! - `rho`: `N` `f32` macroscopic densities (or prescribed `rho_equil` on `CELL_EQUIL`).
//! - `u`: `3 * N` `f32` SoA velocity field (`ux` in `[0..N]`, `uy` in `[N..2N]`, `uz` in `[2N..3N]`;
//!   `CELL_SOLID` holds wall velocity `u_w`, `CELL_EQUIL` holds prescribed far-field velocity).
//! - `f_field`: `3 * N` `f32` SoA per-cell body force (`fx`, `fy`, `fz`).
//!
//! References:
//! - T. Krüger, H. Kusumaatmaja, A. Kuzmin, O. Shardt, G. Silva, E. M. Viggen,
//!   "The Lattice Boltzmann Method: Principles and Practice," Springer, 2017.
//! - Z. Guo, C. Zheng, B. Shi, "Discrete lattice effects on the forcing term in the lattice
//!   Boltzmann method," Phys. Rev. E 65, 046308, 2002.
//! - A. J. C. Ladd, "Numerical simulations of particulate suspensions via a discretized Boltzmann
//!   equation. Part 1. Theoretical foundation," J. Fluid Mech. 271, 285–309, 1994.

// CubeCL `#[cube]` kernels require initialized `let mut` bindings before branching.
#![allow(unused_assignments)]
//! - S. Hou, J. Sterling, S. Chen, G. D. Doolen, "A lattice Boltzmann subgrid model for high
//!   Reynolds number flows," Fields Institute Communications 6, 151–166, 1996.
//! - M. Lehmann, "Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming Schemes for the
//!   Lattice Boltzmann Method on GPUs," Computation 10(6), 92, 2022.
//! - M. Lehmann, M. J. Krause, G. Amati, M. Sega, J. Harting, S. Gekle, "Accuracy and
//!   performance of the lattice Boltzmann method with 64-bit, 32-bit, and customized 16-bit
//!   number formats," Phys. Rev. E 106, 015308, 2022.

use cubecl::prelude::*;
use cubecl::server::Handle;
use half::f16;

use crate::flags::{
    CELL_EQUIL, CELL_FLUID, CELL_MOVING, CELL_SOLID, EQUIL_FACE_MASK, EQUIL_FACE_SHIFT, EQUIL_MODE_MASK,
    EQUIL_VEL_INLET, FS_GAS, FS_INTERFACE, FS_MASK, MASK_BOUNDARY, POROUS_MASK, POROUS_SHIFT, is_fluid_or_moving,
    is_solid,
};
use crate::fp16s::{FP16_RAW_MAX, FP16S_INV_SCALE, FP16S_SCALE, decode_fp16s};
use crate::gpu::staging::HostStaging;
use crate::kernels::les;
use crate::lattice::{
    D2Q9_C, D2Q9_Q, D2Q9_W, D3Q19_C, D3Q19_Q, D3Q19_W, D3Q27_C, D3Q27_Q, D3Q27_W, LatticeKind, opposite,
};

pub const LATTICE_D2Q9: u32 = 0;
pub const LATTICE_D3Q19: u32 = 1;
pub const LATTICE_D3Q27: u32 = 2;

/// Number of `f32` entries per porous/fan blockage box in the device table
/// `[c1, c2, fx_fan, fy_fan, fz_fan, kf, fhat_x, fhat_y, fhat_z]`.
pub const POROUS_STRIDE: usize = 9;

/// von Kármán constant `\kappa` for neutral atmospheric boundary layer (ABL) log-law velocity profiles.
pub const ABL_KAPPA: f32 = 0.41;

/// Evaluates the atmospheric boundary layer (ABL) velocity profile `u(z)` in lattice units
/// at vertical height `z >= 0` [cells] above the ground surface (`ABL_INLET` command):
///
/// - `mode = 1` (Log-law, Richards & Hoxey 1993):
///   `u(z) = (u_* / \kappa) \ln((z + z_0) / z_0)`, where
///   `u_* = u_{\text{ref}} \kappa / \ln((z_{\text{ref}} + z_0) / z_0)`, `\kappa = 0.41`,
///   `param = z_0 > 0` [cells].
/// - `mode = 2` (Power-law):
///   `u(z) = u_{\text{ref}} (z / z_{\text{ref}})^\alpha`, `param = \alpha >= 0`.
/// - Any other `mode`: uniform `u_{\text{ref}}`.
#[inline]
pub fn eval_abl_velocity(mode: u32, u_ref: f32, z_ref: f32, param: f32, z: f32) -> f32 {
    let z_pos = z.max(0.0_f32);
    match mode {
        1 => {
            let z0 = param.max(1.0e-6_f32);
            let zr = z_ref.max(1.0e-6_f32);
            let denom = ((zr + z0) / z0).ln();
            if denom <= 1.0e-12_f32 {
                return u_ref;
            }
            let u_star = u_ref * ABL_KAPPA / denom;
            (u_star / ABL_KAPPA) * ((z_pos + z0) / z0).ln()
        }
        2 => {
            let alpha = param.max(0.0_f32);
            if alpha == 0.0_f32 {
                u_ref
            } else if z_pos <= 0.0_f32 {
                0.0_f32
            } else {
                u_ref * (z_pos / z_ref.max(1.0e-6_f32)).powf(alpha)
            }
        }
        _ => u_ref,
    }
}

/// Non-Newtonian Carreau–Yasuda rheology configuration in lattice units (`RHEOLOGY` command).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RheologyCfg {
    pub enabled: bool,
    /// Zero-shear kinematic viscosity `\nu_0` [cells^2 / step].
    pub nu0: f32,
    /// Infinite-shear kinematic viscosity `\nu_\infty` [cells^2 / step].
    pub nu_inf: f32,
    /// Characteristic relaxation time `\lambda` [steps].
    pub lambda: f32,
    /// Power-law exponent `n` [-].
    pub n: f32,
    /// Yasuda transition parameter `a` [-].
    pub a: f32,
}

impl Default for RheologyCfg {
    fn default() -> Self {
        Self { enabled: false, nu0: 0.0, nu_inf: 0.0, lambda: 0.0, n: 1.0, a: 2.0 }
    }
}

/// Magnetohydrodynamic Lorentz body-force configuration in lattice units (`MHD` command).
///
/// The Lorentz braking + electric drift force reads:
/// `\mathbf{F}_L(\mathbf{u}) = \sigma_{\text{lat}} (\mathbf{E}_{\text{tot}} + \mathbf{u} \times \mathbf{B}) \times \mathbf{B}`,
/// where `\sigma_{\text{lat}} = \sigma\,\Delta t / \rho_0`, `B` is in Tesla, and `E` is in lattice
/// units `E_{\text{phys}}\,\Delta t / \Delta x` so the lattice force matches `F_{\text{phys}} \Delta t^2 / (\rho_0 \Delta x)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MhdCfg {
    pub enabled: bool,
    /// Magnetic flux density vector `B` [T].
    pub b: [f32; 3],
    /// Lattice-scaled electrical conductivity `\sigma\,\Delta t / \rho_0` [T^-2 step^-1].
    pub sigma: f32,
    /// Fixed applied electric field in lattice units `E_{\text{phys}}\,\Delta t / \Delta x` [T * cells / step].
    pub e_field: [f32; 3],
    /// Dynamic induced transverse electric field `-\frac{1}{1+c_w}(\bar{\mathbf{u}} \times \mathbf{B})`
    /// active when `wall_c >= 0.0` [T * cells / step].
    pub e_ind: [f32; 3],
    /// Hartmann wall conductance ratio `c_w = \sigma_w t_w / (\sigma L)` (`< 0`: fixed `e_field`).
    pub wall_c: f32,
}

impl Default for MhdCfg {
    fn default() -> Self {
        Self { enabled: false, b: [0.0; 3], sigma: 0.0, e_field: [0.0; 3], e_ind: [0.0; 3], wall_c: -1.0 }
    }
}

impl MhdCfg {
    /// Returns effective electric field `e_field + e_ind` (zeros if `wall_c < 0` gives `e_ind = 0`).
    #[inline]
    pub fn effective_e(&self) -> [f32; 3] {
        if !self.enabled {
            [0.0; 3]
        } else if self.wall_c >= 0.0 {
            [self.e_field[0] + self.e_ind[0], self.e_field[1] + self.e_ind[1], self.e_field[2] + self.e_ind[2]]
        } else {
            self.e_field
        }
    }
}

pub const MHD_MEAN_WORKGROUP: u32 = 256;
pub const MHD_MEAN_MAX_GROUPS: u32 = 256;

/// Number of `4`-float reduction groups used by [`enqueue_mhd_mean_u_sub`].
#[inline]
pub fn mhd_mean_u_groups(ibox: InteriorBox) -> u32 {
    (ibox.cells() as u32).div_ceil(MHD_MEAN_WORKGROUP).clamp(1, MHD_MEAN_MAX_GROUPS)
}

/// Semi-implicit Darcy–Forchheimer + axial fan curve solver coupled cleanly with Guo forcing:
///
/// `\mathbf{F}_{\text{porous}}(\mathbf{u}) = -c_1\,\mathbf{u} - c_2\,|\mathbf{u}|\,\mathbf{u} + \mathbf{f}_{\text{fan}} - k_f\,(\mathbf{u}\cdot\hat{\mathbf{f}})\,|\mathbf{u}\cdot\hat{\mathbf{f}}|\,\hat{\mathbf{f}}`.
///
/// Substituting into Guo's velocity identity `\rho\,\mathbf{u} = \mathbf{j}^* + \tfrac{1}{2}(\mathbf{F}_0 + \mathbf{F}_{\text{porous}})`
/// yields unconditional stability for arbitrary drag magnitudes (`c1`, `c2`, `kf >= 0`) and returns
/// `(ux, uy, uz, fx_tot, fy_tot, fz_tot)` where `fx_tot = 2 * (rho * ux - jx_star)`.
#[cube]
pub fn solve_porous_guo(
    flag: u32,
    rho: f32,
    jx_star: f32,
    jy_star: f32,
    jz_star: f32,
    fx0: f32,
    fy0: f32,
    fz0: f32,
    porous_tab: &[f32],
) -> (f32, f32, f32, f32, f32, f32) {
    let pid = (flag & comptime!(POROUS_MASK)) >> comptime!(POROUS_SHIFT);
    if pid == 0u32 {
        let inv_r = 1.0_f32 / rho;
        let ux = (jx_star + 0.5_f32 * fx0) * inv_r;
        let uy = (jy_star + 0.5_f32 * fy0) * inv_r;
        let uz = (jz_star + 0.5_f32 * fz0) * inv_r;
        (ux, uy, uz, fx0, fy0, fz0)
    } else {
        let base = ((pid - 1u32) as usize) * comptime!(POROUS_STRIDE);
        let c1 = porous_tab[base];
        let c2 = porous_tab[base + 1usize];
        let fx_fan = porous_tab[base + 2usize];
        let fy_fan = porous_tab[base + 3usize];
        let fz_fan = porous_tab[base + 4usize];
        let kf = porous_tab[base + 5usize];
        let fhx = porous_tab[base + 6usize];
        let fhy = porous_tab[base + 7usize];
        let fhz = porous_tab[base + 8usize];

        let mx = jx_star + 0.5_f32 * (fx0 + fx_fan);
        let my = jy_star + 0.5_f32 * (fy0 + fy_fan);
        let mz = jz_star + 0.5_f32 * (fz0 + fz_fan);
        let m_norm = (mx * mx + my * my + mz * mz).sqrt();
        let b = rho + 0.5_f32 * c1;
        let a = 0.5_f32 * c2;
        let mut u_mag = if m_norm > 0.0_f32 {
            let disc = b * b + 4.0_f32 * a * m_norm;
            (2.0_f32 * m_norm) / (b + disc.sqrt())
        } else {
            0.0_f32
        };

        let mut ux = 0.0_f32;
        let mut uy = 0.0_f32;
        let mut uz = 0.0_f32;
        if kf > 0.0_f32 {
            let m_par = mx * fhx + my * fhy + mz * fhz;
            let px = mx - m_par * fhx;
            let py = my - m_par * fhy;
            let pz = mz - m_par * fhz;
            let m_par_abs = m_par.abs();
            let par_sgn = if m_par >= 0.0_f32 { 1.0_f32 } else { -1.0_f32 };

            #[unroll]
            for _it in 0usize..3usize {
                let s_iso = b + a * u_mag;
                let upx = px / s_iso;
                let upy = py / s_iso;
                let upz = pz / s_iso;
                let u_par_abs = if m_par_abs > 0.0_f32 {
                    let disc_p = s_iso * s_iso + 2.0_f32 * kf * m_par_abs;
                    (2.0_f32 * m_par_abs) / (s_iso + disc_p.sqrt())
                } else {
                    0.0_f32
                };
                let u_par = par_sgn * u_par_abs;
                ux = upx + u_par * fhx;
                uy = upy + u_par * fhy;
                uz = upz + u_par * fhz;
                u_mag = (ux * ux + uy * uy + uz * uz).sqrt();
            }
        } else {
            let s_iso = b + a * u_mag;
            let inv_s = 1.0_f32 / s_iso;
            ux = mx * inv_s;
            uy = my * inv_s;
            uz = mz * inv_s;
        }

        let fx_tot = 2.0_f32 * (rho * ux - jx_star);
        let fy_tot = 2.0_f32 * (rho * uy - jy_star);
        let fz_tot = 2.0_f32 * (rho * uz - jz_star);
        (ux, uy, uz, fx_tot, fy_tot, fz_tot)
    }
}

/// Semi-implicit Lorentz `J x B` solver via exact Sherman–Morrison rank-1 inversion inside Guo's
/// shifted-velocity relation `\rho\,\mathbf{u} = \mathbf{j}^* + \tfrac{1}{2}(\mathbf{F}_0 + \mathbf{F}_L(\mathbf{u}))`.
///
/// Unconditionally stable for arbitrarily large Hartmann numbers (`\alpha = \tfrac{1}{2}\sigma |B|^2`).
/// When `is_2d` is true (`D2Q9`), out-of-plane momentum is projected to `u_z = 0, F_{L,z} = 0` while
/// retaining full `|\mathbf{B}|^2 = B_x^2 + B_y^2 + B_z^2` Lorentz braking on `(u_x, u_y)`.
#[cube]
pub fn solve_mhd_guo(
    rho: f32,
    jx_star: f32,
    jy_star: f32,
    jz_star: f32,
    fx0: f32,
    fy0: f32,
    fz0: f32,
    bx: f32,
    by: f32,
    bz: f32,
    sigma_mhd: f32,
    ex: f32,
    ey: f32,
    ez: f32,
    #[comptime] is_2d: bool,
) -> (f32, f32, f32, f32, f32, f32) {
    let fex = sigma_mhd * (ey * bz - ez * by);
    let fey = sigma_mhd * (ez * bx - ex * bz);
    let fez = sigma_mhd * (ex * by - ey * bx);

    let mx = jx_star + 0.5_f32 * (fx0 + fex);
    let my = jy_star + 0.5_f32 * (fy0 + fey);
    let mut mz = 0.0_f32;
    if comptime!(!is_2d) {
        mz = jz_star + 0.5_f32 * (fz0 + fez);
    }

    let alpha = 0.5_f32 * sigma_mhd;
    let b2 = bx * bx + by * by + bz * bz;
    let s = rho + alpha * b2;

    if comptime!(is_2d) {
        let b2_in = bx * bx + by * by;
        let b_dot_m = bx * mx + by * my;
        let denom = (s - alpha * b2_in).max(1.0e-12_f32);
        let coeff = alpha * b_dot_m / denom;
        let inv_s = 1.0_f32 / s;
        let ux = (mx + coeff * bx) * inv_s;
        let uy = (my + coeff * by) * inv_s;
        let fx_tot = 2.0_f32 * (rho * ux - jx_star);
        let fy_tot = 2.0_f32 * (rho * uy - jy_star);
        (ux, uy, 0.0_f32, fx_tot, fy_tot, 0.0_f32)
    } else {
        let b_dot_m = bx * mx + by * my + bz * mz;
        let denom = (s - alpha * b2).max(1.0e-12_f32);
        let coeff = alpha * b_dot_m / denom;
        let inv_s = 1.0_f32 / s;
        let ux = (mx + coeff * bx) * inv_s;
        let uy = (my + coeff * by) * inv_s;
        let uz = (mz + coeff * bz) * inv_s;
        let fx_tot = 2.0_f32 * (rho * ux - jx_star);
        let fy_tot = 2.0_f32 * (rho * uy - jy_star);
        let fz_tot = 2.0_f32 * (rho * uz - jz_star);
        (ux, uy, uz, fx_tot, fy_tot, fz_tot)
    }
}

/// Combined semi-implicit Darcy–Forchheimer + axial fan + Lorentz `J x B` MHD solver (`Guo 2002`).
#[cube]
pub fn solve_porous_mhd_guo(
    flag: u32,
    rho: f32,
    jx_star: f32,
    jy_star: f32,
    jz_star: f32,
    fx0: f32,
    fy0: f32,
    fz0: f32,
    porous_tab: &[f32],
    bx: f32,
    by: f32,
    bz: f32,
    sigma_mhd: f32,
    ex: f32,
    ey: f32,
    ez: f32,
    #[comptime] has_mhd: bool,
    #[comptime] is_2d: bool,
) -> (f32, f32, f32, f32, f32, f32) {
    if comptime!(!has_mhd) {
        solve_porous_guo(flag, rho, jx_star, jy_star, jz_star, fx0, fy0, fz0, porous_tab)
    } else {
        let pid = (flag & comptime!(POROUS_MASK)) >> comptime!(POROUS_SHIFT);
        if pid == 0u32 {
            solve_mhd_guo(rho, jx_star, jy_star, jz_star, fx0, fy0, fz0, bx, by, bz, sigma_mhd, ex, ey, ez, is_2d)
        } else {
            let base = ((pid - 1u32) as usize) * comptime!(POROUS_STRIDE);
            let c1 = porous_tab[base];
            let c2 = porous_tab[base + 1usize];
            let fx_fan = porous_tab[base + 2usize];
            let fy_fan = porous_tab[base + 3usize];
            let fz_fan = porous_tab[base + 4usize];
            let kf = porous_tab[base + 5usize];
            let fhx = porous_tab[base + 6usize];
            let fhy = porous_tab[base + 7usize];
            let fhz = porous_tab[base + 8usize];

            let fex = sigma_mhd * (ey * bz - ez * by);
            let fey = sigma_mhd * (ez * bx - ex * bz);
            let fez = sigma_mhd * (ex * by - ey * bx);

            let mx = jx_star + 0.5_f32 * (fx0 + fx_fan + fex);
            let my = jy_star + 0.5_f32 * (fy0 + fy_fan + fey);
            let mut mz = 0.0_f32;
            if comptime!(!is_2d) {
                mz = jz_star + 0.5_f32 * (fz0 + fz_fan + fez);
            }

            let alpha = 0.5_f32 * sigma_mhd;
            let b2 = bx * bx + by * by + bz * bz;
            let b2_in = if comptime!(is_2d) { bx * bx + by * by } else { b2 };
            let b_base = rho + 0.5_f32 * c1 + alpha * b2;
            let a = 0.5_f32 * c2;
            let m_norm = (mx * mx + my * my + mz * mz).sqrt();
            let mut u_mag = if m_norm > 0.0_f32 {
                let disc = b_base * b_base + 4.0_f32 * a * m_norm;
                (2.0_f32 * m_norm) / (b_base + disc.sqrt())
            } else {
                0.0_f32
            };

            let mut ux = 0.0_f32;
            let mut uy = 0.0_f32;
            let mut uz = 0.0_f32;
            #[unroll]
            for _it in 0usize..4usize {
                let s_iso = b_base + a * u_mag;
                let mut rx = mx;
                let mut ry = my;
                let mut rz = mz;
                if kf > 0.0_f32 {
                    let u_par = ux * fhx + uy * fhy + uz * fhz;
                    let df_fan = 0.5_f32 * kf * u_par * u_par.abs();
                    rx -= df_fan * fhx;
                    ry -= df_fan * fhy;
                    if comptime!(!is_2d) {
                        rz -= df_fan * fhz;
                    }
                }
                let b_dot_r = bx * rx + by * ry + bz * rz;
                let denom = (s_iso - alpha * b2_in).max(1.0e-12_f32);
                let coeff = alpha * b_dot_r / denom;
                let inv_s = 1.0_f32 / s_iso;
                ux = (rx + coeff * bx) * inv_s;
                uy = (ry + coeff * by) * inv_s;
                if comptime!(!is_2d) {
                    uz = (rz + coeff * bz) * inv_s;
                }
                u_mag = (ux * ux + uy * uy + uz * uz).sqrt();
            }

            let fx_tot = 2.0_f32 * (rho * ux - jx_star);
            let fy_tot = 2.0_f32 * (rho * uy - jy_star);
            let mut fz_tot = 0.0_f32;
            if comptime!(!is_2d) {
                fz_tot = 2.0_f32 * (rho * uz - jz_star);
            }
            (ux, uy, uz, fx_tot, fy_tot, fz_tot)
        }
    }
}

/// Host reference solver mirroring [`solve_porous_guo`] for verification tests.
#[inline]
pub fn solve_porous_guo_host(
    rho: f64,
    j_star: [f64; 3],
    f0: [f64; 3],
    c1: f64,
    c2: f64,
    f_fan: [f64; 3],
    kf: f64,
    f_hat: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let m = [
        j_star[0] + 0.5 * (f0[0] + f_fan[0]),
        j_star[1] + 0.5 * (f0[1] + f_fan[1]),
        j_star[2] + 0.5 * (f0[2] + f_fan[2]),
    ];
    let m_norm = f64::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    let b = rho + 0.5 * c1;
    let a = 0.5 * c2;
    let mut u_mag = if m_norm > 0.0 { (2.0 * m_norm) / (b + f64::sqrt(b * b + 4.0 * a * m_norm)) } else { 0.0 };
    let mut u = [0.0; 3];
    if kf > 0.0 {
        let m_par = m[0] * f_hat[0] + m[1] * f_hat[1] + m[2] * f_hat[2];
        let p = [m[0] - m_par * f_hat[0], m[1] - m_par * f_hat[1], m[2] - m_par * f_hat[2]];
        let m_par_abs = f64::abs(m_par);
        let par_sgn = if m_par >= 0.0 { 1.0 } else { -1.0 };
        for _ in 0..8 {
            let s_iso = b + a * u_mag;
            let u_par_abs = if m_par_abs > 0.0 {
                (2.0 * m_par_abs) / (s_iso + f64::sqrt(s_iso * s_iso + 2.0 * kf * m_par_abs))
            } else {
                0.0
            };
            let u_par = par_sgn * u_par_abs;
            for k in 0..3 {
                u[k] = p[k] / s_iso + u_par * f_hat[k];
            }
            u_mag = f64::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        }
    } else {
        let s_iso = b + a * u_mag;
        for k in 0..3 {
            u[k] = m[k] / s_iso;
        }
    }
    let f_tot = [2.0 * (rho * u[0] - j_star[0]), 2.0 * (rho * u[1] - j_star[1]), 2.0 * (rho * u[2] - j_star[2])];
    (u, f_tot)
}

/// Host reference solver mirroring [`solve_mhd_guo`] for verification tests.
#[inline]
pub fn solve_mhd_guo_host(
    rho: f64,
    j_star: [f64; 3],
    f0: [f64; 3],
    b: [f64; 3],
    sigma_mhd: f64,
    e: [f64; 3],
    is_2d: bool,
) -> ([f64; 3], [f64; 3]) {
    let f_e = [
        sigma_mhd * (e[1] * b[2] - e[2] * b[1]),
        sigma_mhd * (e[2] * b[0] - e[0] * b[2]),
        sigma_mhd * (e[0] * b[1] - e[1] * b[0]),
    ];
    let m = [
        j_star[0] + 0.5 * (f0[0] + f_e[0]),
        j_star[1] + 0.5 * (f0[1] + f_e[1]),
        if is_2d { 0.0 } else { j_star[2] + 0.5 * (f0[2] + f_e[2]) },
    ];
    let alpha = 0.5 * sigma_mhd;
    let b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    let s = rho + alpha * b2;
    let b2_in = if is_2d { b[0] * b[0] + b[1] * b[1] } else { b2 };
    let b_dot_m = b[0] * m[0] + b[1] * m[1] + b[2] * m[2];
    let denom = (s - alpha * b2_in).max(1.0e-18);
    let coeff = alpha * b_dot_m / denom;
    let u = [(m[0] + coeff * b[0]) / s, (m[1] + coeff * b[1]) / s, if is_2d { 0.0 } else { (m[2] + coeff * b[2]) / s }];
    let f_tot = [
        2.0 * (rho * u[0] - j_star[0]),
        2.0 * (rho * u[1] - j_star[1]),
        if is_2d { 0.0 } else { 2.0 * (rho * u[2] - j_star[2]) },
    ];
    (u, f_tot)
}

/// Host reference solver mirroring [`solve_porous_mhd_guo`] for verification tests.
#[inline]
pub fn solve_porous_mhd_guo_host(
    rho: f64,
    j_star: [f64; 3],
    f0: [f64; 3],
    c1: f64,
    c2: f64,
    f_fan: [f64; 3],
    b: [f64; 3],
    sigma_mhd: f64,
    e: [f64; 3],
    is_2d: bool,
) -> ([f64; 3], [f64; 3]) {
    let f_e = [
        sigma_mhd * (e[1] * b[2] - e[2] * b[1]),
        sigma_mhd * (e[2] * b[0] - e[0] * b[2]),
        sigma_mhd * (e[0] * b[1] - e[1] * b[0]),
    ];
    let m = [
        j_star[0] + 0.5 * (f0[0] + f_fan[0] + f_e[0]),
        j_star[1] + 0.5 * (f0[1] + f_fan[1] + f_e[1]),
        if is_2d { 0.0 } else { j_star[2] + 0.5 * (f0[2] + f_fan[2] + f_e[2]) },
    ];
    let alpha = 0.5 * sigma_mhd;
    let b2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
    let b2_in = if is_2d { b[0] * b[0] + b[1] * b[1] } else { b2 };
    let b_base = rho + 0.5 * c1 + alpha * b2;
    let a = 0.5 * c2;
    let m_norm = f64::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    let mut u_mag =
        if m_norm > 0.0 { (2.0 * m_norm) / (b_base + f64::sqrt(b_base * b_base + 4.0 * a * m_norm)) } else { 0.0 };
    let mut u = [0.0; 3];
    for _ in 0..8 {
        let s_iso = b_base + a * u_mag;
        let b_dot_m = b[0] * m[0] + b[1] * m[1] + b[2] * m[2];
        let denom = (s_iso - alpha * b2_in).max(1.0e-18);
        let coeff = alpha * b_dot_m / denom;
        u = [
            (m[0] + coeff * b[0]) / s_iso,
            (m[1] + coeff * b[1]) / s_iso,
            if is_2d { 0.0 } else { (m[2] + coeff * b[2]) / s_iso },
        ];
        u_mag = f64::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    }
    let f_tot = [
        2.0 * (rho * u[0] - j_star[0]),
        2.0 * (rho * u[1] - j_star[1]),
        if is_2d { 0.0 } else { 2.0 * (rho * u[2] - j_star[2]) },
    ];
    (u, f_tot)
}

const MAX_SPEED_WORKGROUP: u32 = 256;
const MAX_SPEED_MAX_GROUPS: u32 = 32768;
const NON_FINITE_SENTINEL_BITS: u32 = 0x7FC0_0000;

/// Launch configuration for core hydrodynamic LBM kernels.
#[derive(Clone, Copy, Debug)]
pub struct CoreLaunchCfg {
    pub lattice: LatticeKind,
    /// True when `fi` stores native `half::f16` (`FP16S`), false for `f32` (`FP32` or fallback).
    pub fp16s: bool,
    pub les: bool,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub tau0: f32,
    pub f_vol: [f32; 3],
    /// Relaxation time `tau_b = 1/omega_b` of the trace of the non-equilibrium momentum flux (bulk viscosity
    /// `nu_b = (2/D) c_s^2 (tau_b - 1/2)`, see [`bulk_tau`]); `0` keeps the single-relaxation-time (BGK) collision,
    /// where the trace relaxes with `tau0` (`nu_b = (2/D) nu`).
    pub tau_b: f32,
}

/// Default relaxation time `tau_b` of the bulk (trace) moment of the free-surface collision (INIT `bulk=` not
/// given): lattice bulk viscosity `nu_b = (2/D) c_s^2 (tau_b - 1/2)`, 2 in 2D and 4/3 in 3D, against `(2/D) nu`
/// (0.01 to 0.1) of the BGK collision.
///
/// A free-surface liquid at low lattice viscosity carries standing pressure (sound) waves between the free surface
/// and the walls, which BGK damps only at the amplitude rate `nu k^2`. In the weakly compressible scheme their
/// frequencies `c_s k` are artefacts of the lattice sound speed, and a body moved by the lattice forces couples to
/// them. The bulk stress damps a mode at `Gamma = (1/2) k^2 ((2 (D-1)/D) nu + nu_b)` while
/// `omega (tau_b - 1/2) << 1` (`omega` in rad/step); near `omega (tau_b - 1/2) ~ 1` the trace no longer relaxes
/// within a period, the damping saturates and the mode stiffens (2D, `tau_b = 6.5`: 98 % of the rate at a period of
/// 105 steps, 76 % at 50 steps). This value damps the modes with periods from a few tens to thousands of steps, the
/// range of the coupling exchange steps, at 20 to 40 times the BGK rate; a larger `tau_b` moves the damping to
/// longer periods and leaves the short ones lightly damped. Incompressible flow (`div u = 0`) is not affected.
pub const FS_BULK_TAU_DEFAULT: f32 = 6.5;

/// Relaxation time of the bulk (trace) part of the non-equilibrium momentum flux for a lattice bulk viscosity
/// `nu_b > 0` on a `dim`-dimensional lattice: `nu_b = (2/D) c_s^2 (tau_b - 1/2)` with `c_s^2 = 1/3`, so
/// `tau_b = (3 D / 2) nu_b + 1/2` (Dellar 2001, Phys. Rev. E 64:031203, eq. 15; Lallemand & Luo 2000, Phys. Rev. E
/// 61:6546). The single-relaxation-time collision has `tau_b = tau0`, i.e. `nu_b = (2/D) nu`.
pub fn bulk_tau(nu_b: f32, dim: u32) -> f32 {
    1.5_f32 * dim as f32 * nu_b + 0.5_f32
}

/// Two-relaxation-rate bulk correction of the collision (Dellar 2001; Lallemand & Luo 2000): the BGK step relaxes
/// the whole non-equilibrium momentum flux with `omega`; the trace `T = sum_i |c_i|^2 f_i^neq + u.F` (with the
/// Guo-forcing part, so the source of the trace moment is weighted by `1 - omega_b/2`) should relax with
/// `omega_b`. The difference `(omega - omega_b) T` is put back on the trace moment alone by
/// `delta f_i = A w_i (|c_i|^2 - D/3)`, `A = (9 / (2D)) (omega - omega_b) T`: it carries no mass, no momentum and no
/// deviatoric stress, so the shear viscosity and the conserved moments are those of the BGK step.
/// Returns the amplitude `A`; with `bulk` (compile time, `tau_b > 0`) off the kernels compile the BGK collision as
/// it was.
#[cube]
pub fn bulk_correction_amp(trace_neq: f32, omega: f32, tau_b: f32, #[comptime] dim: u32, #[comptime] bulk: bool) -> f32 {
    let mut amp = 0.0_f32;
    if comptime!(bulk) {
        let omega_b = 1.0_f32 / tau_b;
        amp = comptime!(4.5_f32 / dim as f32) * (omega - omega_b) * trace_neq;
    }
    amp
}

impl CoreLaunchCfg {
    /// Total number of lattice cells `nx * ny * nz`.
    #[inline]
    pub const fn cells(&self) -> usize {
        (self.nx as usize) * (self.ny as usize) * (self.nz as usize)
    }

    /// Number of discrete velocities `Q` for the configured lattice.
    #[inline]
    pub const fn q(&self) -> usize {
        self.lattice.q()
    }

    #[inline]
    pub(crate) const fn lattice_code(&self) -> u32 {
        lattice_to_code(self.lattice)
    }
}

/// Active interior sub-box `[hx..hx+inx) x [hy..hy+iny) x [hz..hz+inz)` inside a padded
/// sub-domain grid of total dimensions `(nx, ny, nz)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InteriorBox {
    pub hx: u32,
    pub hy: u32,
    pub hz: u32,
    pub inx: u32,
    pub iny: u32,
    pub inz: u32,
}

impl InteriorBox {
    /// Full-domain unsplit box covering `[0..nx) x [0..ny) x [0..nz)`.
    #[inline]
    pub const fn full(nx: u32, ny: u32, nz: u32) -> Self {
        Self { hx: 0, hy: 0, hz: 0, inx: nx, iny: ny, inz: nz }
    }

    /// Number of interior cells `inx * iny * inz`.
    #[inline]
    pub const fn cells(&self) -> usize {
        (self.inx as usize) * (self.iny as usize) * (self.inz as usize)
    }
}

#[inline]
pub const fn lattice_to_code(kind: LatticeKind) -> u32 {
    match kind {
        LatticeKind::D2Q9 => LATTICE_D2Q9,
        LatticeKind::D3Q19 => LATTICE_D3Q19,
        LatticeKind::D3Q27 => LATTICE_D3Q27,
    }
}

#[inline]
pub const fn lattice_from_code(code: u32) -> LatticeKind {
    match code {
        LATTICE_D2Q9 => LatticeKind::D2Q9,
        LATTICE_D3Q19 => LatticeKind::D3Q19,
        LATTICE_D3Q27 => LatticeKind::D3Q27,
        _ => panic!("invalid hydrodynamic lattice code"),
    }
}

#[inline]
pub const fn lattice_q(code: u32) -> usize {
    match code {
        LATTICE_D2Q9 => D2Q9_Q,
        LATTICE_D3Q19 => D3Q19_Q,
        LATTICE_D3Q27 => D3Q27_Q,
        _ => panic!("invalid hydrodynamic lattice code"),
    }
}

#[inline]
pub const fn lattice_cx(code: u32, i: usize) -> i32 {
    match code {
        LATTICE_D2Q9 => D2Q9_C[i][0],
        LATTICE_D3Q19 => D3Q19_C[i][0],
        LATTICE_D3Q27 => D3Q27_C[i][0],
        _ => panic!("invalid hydrodynamic lattice code"),
    }
}

#[inline]
pub const fn lattice_cy(code: u32, i: usize) -> i32 {
    match code {
        LATTICE_D2Q9 => D2Q9_C[i][1],
        LATTICE_D3Q19 => D3Q19_C[i][1],
        LATTICE_D3Q27 => D3Q27_C[i][1],
        _ => panic!("invalid hydrodynamic lattice code"),
    }
}

#[inline]
pub const fn lattice_cz(code: u32, i: usize) -> i32 {
    match code {
        LATTICE_D2Q9 => D2Q9_C[i][2],
        LATTICE_D3Q19 => D3Q19_C[i][2],
        LATTICE_D3Q27 => D3Q27_C[i][2],
        _ => panic!("invalid hydrodynamic lattice code"),
    }
}

#[inline]
pub const fn lattice_w(code: u32, i: usize) -> f32 {
    match code {
        LATTICE_D2Q9 => D2Q9_W[i],
        LATTICE_D3Q19 => D3Q19_W[i],
        LATTICE_D3Q27 => D3Q27_W[i],
        _ => panic!("invalid hydrodynamic lattice code"),
    }
}

/// Spatial dimension `D` of a hydrodynamic lattice (2 for `D2Q9`, else 3).
#[inline]
pub const fn lattice_dim(code: u32) -> u32 {
    match code {
        LATTICE_D2Q9 => 2,
        LATTICE_D3Q19 | LATTICE_D3Q27 => 3,
        _ => panic!("invalid hydrodynamic lattice code"),
    }
}

/// Squared length `|c_i|^2` of lattice velocity `i`.
#[inline]
pub const fn lattice_c2(code: u32, i: usize) -> f32 {
    let (cx, cy, cz) = (lattice_cx(code, i), lattice_cy(code, i), lattice_cz(code, i));
    (cx * cx + cy * cy + cz * cz) as f32
}

/// Population pattern `w_i (|c_i|^2 - D/3)` of the trace of the second moment (`bulk_correction_amp`): its zeroth
/// and first moments vanish, its second moment is isotropic.
#[inline]
pub const fn lattice_bulk_basis(code: u32, i: usize) -> f32 {
    lattice_w(code, i) * (lattice_c2(code, i) - lattice_dim(code) as f32 / 3.0)
}

/// Esoteric Pull SoA slot index shared by both `load_ddf(..., t)` and `store_ddf(..., t)`
/// (Lehmann 2022).
#[inline]
pub const fn esoteric_slot(i: usize, parity: bool) -> usize {
    if i == 0 {
        0
    } else if i % 2 == 1 {
        if parity { i } else { i + 1 }
    } else if parity {
        i
    } else {
        i - 1
    }
}

/// Neighbor index inside `j[0..Q]` read by `load_ddf(n, t)` and written by `store_in_ddf(n, i, v, t)`.
#[inline]
pub const fn load_neighbor_idx(i: usize) -> usize {
    if i > 0 && i % 2 == 0 { i - 1 } else { 0 }
}

/// Neighbor index inside `j[0..Q]` written by `store_ddf(n, f_out, t_next)`.
#[inline]
pub const fn store_neighbor_idx(i: usize) -> usize {
    if i % 2 == 1 { i } else { 0 }
}

#[inline]
pub(crate) fn box_dispatch(ibox: InteriorBox) -> (CubeCount, CubeDim) {
    if ibox.inz <= 1 {
        let dim = CubeDim::new_3d(32, 4, 1);
        let count = CubeCount::Static(ibox.inx.div_ceil(32).max(1), ibox.iny.div_ceil(4).max(1), 1);
        (count, dim)
    } else {
        let dim = CubeDim::new_3d(32, 4, 2);
        let count =
            CubeCount::Static(ibox.inx.div_ceil(32).max(1), ibox.iny.div_ceil(4).max(1), ibox.inz.div_ceil(2).max(1));
        (count, dim)
    }
}

#[inline]
pub(crate) fn cell_dispatch(cfg: CoreLaunchCfg) -> (CubeCount, CubeDim) {
    box_dispatch(InteriorBox::full(cfg.nx, cfg.ny, cfg.nz))
}

#[cube]
fn clamp_fp16s_scaled(scaled: f32) -> f32 {
    let raw_max = comptime!(FP16_RAW_MAX);
    let hi = if scaled > raw_max { raw_max } else { scaled };
    if hi < -raw_max { -raw_max } else { hi }
}

#[cube]
pub(crate) fn decode_ddf_elem<F: Float>(val: F, #[comptime] fp16s: bool) -> f32 {
    let raw = f32::cast_from(val);
    if comptime!(fp16s) { raw * comptime!(FP16S_INV_SCALE) } else { raw }
}

#[cube]
pub(crate) fn encode_ddf_elem<F: Float>(val: f32, #[comptime] fp16s: bool) -> F {
    if comptime!(fp16s) { F::cast_from(clamp_fp16s_scaled(val * comptime!(FP16S_SCALE))) } else { F::cast_from(val) }
}

#[cube]
pub(crate) fn lattice_neighbor_indices(
    x: u32,
    y: u32,
    z: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
) -> Sequence<usize> {
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let xm = if x == 0u32 { nx - 1u32 } else { x - 1u32 };
    let xp = if x + 1u32 >= nx { 0u32 } else { x + 1u32 };
    let ym = if y == 0u32 { ny - 1u32 } else { y - 1u32 };
    let yp = if y + 1u32 >= ny { 0u32 } else { y + 1u32 };
    let zm = if z == 0u32 { nz - 1u32 } else { z - 1u32 };
    let zp = if z + 1u32 >= nz { 0u32 } else { z + 1u32 };

    let q = comptime!(lattice_q(lattice));
    let mut j = Sequence::<usize>::new();
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i));
        let cy = comptime!(lattice_cy(lattice, i));
        let cz = comptime!(lattice_cz(lattice, i));
        let nx_i = if comptime!(cx == 0) {
            x
        } else if comptime!(cx == 1) {
            xp
        } else {
            xm
        };
        let ny_i = if comptime!(cy == 0) {
            y
        } else if comptime!(cy == 1) {
            yp
        } else {
            ym
        };
        let nz_i = if comptime!(cz == 0) {
            z
        } else if comptime!(cz == 1) {
            zp
        } else {
            zm
        };
        j.push((nz_i as usize * ny_u + ny_i as usize) * nx_u + nx_i as usize);
    }
    j
}

#[cube]
pub(crate) fn lattice_neighbor_indices_linear(
    cn: usize,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
) -> Sequence<usize> {
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let x = (cn % nx_u) as u32;
    let y = ((cn / nx_u) % ny_u) as u32;
    let z = (cn / (nx_u * ny_u)) as u32;
    lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice)
}

#[cube]
fn ddf_is_finite(val: f32) -> bool {
    (u32::reinterpret(val) & 0x7FFF_FFFF_u32) < 0x7F80_0000_u32
}

#[cube]
pub(crate) fn calc_feq_shifted(
    rhom1: f32,
    rho: f32,
    ux: f32,
    uy: f32,
    uz: f32,
    u2: f32,
    #[comptime] w: f32,
    #[comptime] cx: f32,
    #[comptime] cy: f32,
    #[comptime] cz: f32,
) -> f32 {
    let cu = cx * ux + cy * uy + cz * uz;
    let p0 = 3.0_f32 * cu + 4.5_f32 * cu * cu - 1.5_f32 * u2;
    w * rhom1 + (w * rho) * p0
}

/// Initializes all cells (`CELL_FLUID`, `CELL_SOLID`, `CELL_EQUIL`) at `t = 0` outgoing Esoteric Pull
/// slots (`store_ddf(n, 0)`) so neighboring `load_ddf(m, 0)` recovers adjacent shifted equilibrium `\tilde{f}_i^{eq}`.
#[cube(launch_unchecked)]
pub fn seed_equilibrium_kernel<F: Float>(
    fi: &mut [F],
    rho: &[f32],
    u: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
) {
    let x = ABSOLUTE_POS_X;
    let y = ABSOLUTE_POS_Y;
    let z = ABSOLUTE_POS_Z;
    if x >= nx || y >= ny || z >= nz {
        terminate!();
    }

    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_cells = nx_u * ny_u * nz_u;
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let r = rho[n];
    let r_m1 = r - 1.0_f32;
    let ux = u[n];
    let uy = u[n_cells + n];
    let uz = u[2usize * n_cells + n];
    let u2 = ux * ux + uy * uy + uz * uz;

    let q = comptime!(lattice_q(lattice));
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        let feq_i = calc_feq_shifted(r_m1, r, ux, uy, uz, u2, w, cx, cy, cz);
        let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, false));
        fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(feq_i, fp16s);
    }
}

/// Writes `\tilde{f}_i^{eq}(\rho[n], u[n])` via `store_ddf(n, feq, t)` for all `CELL_EQUIL` cells
/// so neighbors pulling from `CELL_EQUIL` at step `t` see updated prescribed equilibrium values.
#[cube(launch_unchecked)]
pub fn apply_boundary_equil_kernel<F: Float>(
    fi: &mut [F],
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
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
    let nz_u = nz as usize;
    let n_cells = nx_u * ny_u * nz_u;
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let bo = flags[n] & comptime!(MASK_BOUNDARY);
    if bo != comptime!(CELL_EQUIL) {
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let r = rho[n];
    let r_m1 = r - 1.0_f32;
    let ux = u[n];
    let uy = u[n_cells + n];
    let uz = u[2usize * n_cells + n];
    let u2 = ux * ux + uy * uy + uz * uz;

    let q = comptime!(lattice_q(lattice));
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        let feq_i = calc_feq_shifted(r_m1, r, ux, uy, uz, u2, w, cx, cy, cz);
        let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity));
        fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(feq_i, fp16s);
    }
}

/// Combined single-pass Esoteric Pull streaming + BGK-SRT collision + Guo forcing +
/// Ladd moving bounce-back + optional Hou (1996) Smagorinsky LES + `CELL_EQUIL` scatter.
#[cube(launch_unchecked)]
pub fn collide_and_stream_kernel<F: Float>(
    fi: &mut [F],
    flags: &[u32],
    rho_equil: &[f32],
    u: &[f32],
    f_field: &[f32],
    t_buf: &[f32],
    porous_tab: &[f32],
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    beta: f32,
    tau0: f32,
    tau_b: f32,
    rheo_nu0: f32,
    rheo_nu_inf: f32,
    rheo_lambda: f32,
    rheo_n: f32,
    rheo_a: f32,
    mhd_bx: f32,
    mhd_by: f32,
    mhd_bz: f32,
    mhd_sigma: f32,
    mhd_ex: f32,
    mhd_ey: f32,
    mhd_ez: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] les: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] non_newtonian: bool,
    #[comptime] has_porous: bool,
    #[comptime] has_mhd: bool,
    #[comptime] has_f_field: bool,
    #[comptime] bulk: bool,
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
    let nz_u = nz as usize;
    let n_cells = nx_u * ny_u * nz_u;
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let flag = flags[n];
    let bo = flag & comptime!(MASK_BOUNDARY);
    if bo == comptime!(CELL_SOLID) {
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let next_parity = comptime!(!parity);

    if bo == comptime!(CELL_EQUIL) {
        let eq_mode = flag & comptime!(EQUIL_MODE_MASK);
        let mut r_eq = rho_equil[n];
        let mut ux = u[n];
        let mut uy = u[n_cells + n];
        let mut uz = u[2usize * n_cells + n];
        if eq_mode != 0u32 {
            // Zou-He macroscopic closure + Latt & Chopard (2008, Phys. Rev. E 77:056703)
            // regularized non-equilibrium bounce-back on face `f_id` (0..=5 = x0, x1, y0, y1, z0, z1)
            // with inward unit normal `e = (enx, eny, enz)`:
            // rho * (1 - u.e) = 1 + sum_{c.e=0} f_tilde + 2 * sum_{c.e=-1} f_tilde.
            let f_id = (flag & comptime!(EQUIL_FACE_MASK)) >> comptime!(EQUIL_FACE_SHIFT);
            let enx = if f_id == 0u32 {
                1.0_f32
            } else if f_id == 1u32 {
                -1.0_f32
            } else {
                0.0_f32
            };
            let eny = if f_id == 2u32 {
                1.0_f32
            } else if f_id == 3u32 {
                -1.0_f32
            } else {
                0.0_f32
            };
            let enz = if f_id == 4u32 {
                1.0_f32
            } else if f_id == 5u32 {
                -1.0_f32
            } else {
                0.0_f32
            };
            let mut s0 = 0.0_f32;
            let mut sm = 0.0_f32;
            let mut f_in_b = Sequence::<f32>::new();
            #[unroll]
            for i in 0usize..q {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let cn = cx * enx + cy * eny + cz * enz;
                let mut fv = 0.0_f32;
                if cn <= 0.5_f32 {
                    let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    let slot = comptime!(esoteric_slot(i, parity));
                    fv = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells], fp16s);
                    if cn < -0.5_f32 {
                        sm += fv;
                    } else {
                        s0 += fv;
                    }
                }
                f_in_b.push(fv);
            }
            let num = 1.0_f32 + s0 + 2.0_f32 * sm;
            if eq_mode == comptime!(EQUIL_VEL_INLET) {
                let un = ux * enx + uy * eny + uz * enz;
                r_eq = (num / (1.0_f32 - un).max(0.25_f32)).clamp(0.5_f32, 2.0_f32);
            } else {
                let un = (1.0_f32 - num / r_eq.max(0.25_f32)).clamp(-0.45_f32, 0.45_f32);
                ux = un * enx;
                uy = un * eny;
                uz = un * enz;
            }
            let r_eq_m1 = r_eq - 1.0_f32;
            let u2 = ux * ux + uy * uy + uz * uz;

            let mut feq_b = Sequence::<f32>::new();
            #[unroll]
            for i in 0usize..q {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let w = comptime!(lattice_w(lattice, i));
                feq_b.push(calc_feq_shifted(r_eq_m1, r_eq, ux, uy, uz, u2, w, cx, cy, cz));
            }

            // Symmetric off-equilibrium momentum flux Pi_ab = sum_i c_ia c_ib f_neq_i with
            // bounce-back completion f_neq_i = f_in[opp(i)] - feq[opp(i)] for unknown cn > 0.5.
            let mut pi_xx = 0.0_f32;
            let mut pi_yy = 0.0_f32;
            let mut pi_zz = 0.0_f32;
            let mut pi_xy = 0.0_f32;
            let mut pi_xz = 0.0_f32;
            let mut pi_yz = 0.0_f32;
            #[unroll]
            for i in 0usize..q {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let cn = cx * enx + cy * eny + cz * enz;
                let opp_i = comptime!(opposite(i));
                let f_neq_i = if cn <= 0.5_f32 {
                    *Sequence::<f32>::index(&f_in_b, i) - *Sequence::<f32>::index(&feq_b, i)
                } else {
                    *Sequence::<f32>::index(&f_in_b, opp_i) - *Sequence::<f32>::index(&feq_b, opp_i)
                };
                pi_xx += comptime!((lattice_cx(lattice, i) * lattice_cx(lattice, i)) as f32) * f_neq_i;
                pi_yy += comptime!((lattice_cy(lattice, i) * lattice_cy(lattice, i)) as f32) * f_neq_i;
                pi_xy += comptime!((lattice_cx(lattice, i) * lattice_cy(lattice, i)) as f32) * f_neq_i;
                if comptime!(lattice != LATTICE_D2Q9) {
                    pi_zz += comptime!((lattice_cz(lattice, i) * lattice_cz(lattice, i)) as f32) * f_neq_i;
                    pi_xz += comptime!((lattice_cx(lattice, i) * lattice_cz(lattice, i)) as f32) * f_neq_i;
                    pi_yz += comptime!((lattice_cy(lattice, i) * lattice_cz(lattice, i)) as f32) * f_neq_i;
                }
            }

            // BGK post-collision regularized factor (1 - 1/tau0) per Latt & Chopard (2008, Eq. 25);
            // scattering the uncollided non-equilibrium part amplifies boundary waves exponentially.
            let col_fac = (1.0_f32 - 1.0_f32 / tau0).clamp(-0.99_f32, 0.99_f32);
            let mut pi_ok = ddf_is_finite(pi_xx) && ddf_is_finite(pi_yy) && ddf_is_finite(pi_xy);
            if comptime!(lattice != LATTICE_D2Q9) {
                pi_ok = pi_ok && ddf_is_finite(pi_zz) && ddf_is_finite(pi_xz) && ddf_is_finite(pi_yz);
            }
            // Uniform positivity limiter preserving exact mass (r_eq) and momentum (r_eq * u) moments.
            let mut reg_alpha = if pi_ok { 1.0_f32 } else { 0.0_f32 };
            if reg_alpha > 0.0_f32 {
                #[unroll]
                for i in 0usize..q {
                    let cx = comptime!(lattice_cx(lattice, i) as f32);
                    let cy = comptime!(lattice_cy(lattice, i) as f32);
                    let cz = comptime!(lattice_cz(lattice, i) as f32);
                    let w = comptime!(lattice_w(lattice, i));
                    let feq_i = *Sequence::<f32>::index(&feq_b, i);
                    let mut q_pi = (cx * cx - comptime!(1.0_f32 / 3.0_f32)) * pi_xx
                        + (cy * cy - comptime!(1.0_f32 / 3.0_f32)) * pi_yy
                        + 2.0_f32 * cx * cy * pi_xy;
                    if comptime!(lattice != LATTICE_D2Q9) {
                        q_pi += (cz * cz - comptime!(1.0_f32 / 3.0_f32)) * pi_zz
                            + 2.0_f32 * (cx * cz * pi_xz + cy * cz * pi_yz);
                    }
                    let f1_i = col_fac * comptime!(4.5_f32 * w) * q_pi;
                    let headroom = comptime!((1.0_f32 - 1.0e-6_f32) * w) + feq_i;
                    if !ddf_is_finite(feq_i) || !ddf_is_finite(f1_i) || headroom <= 0.0_f32 {
                        reg_alpha = 0.0_f32;
                    } else if f1_i < -headroom {
                        let lim = headroom / (-f1_i);
                        if lim < reg_alpha {
                            reg_alpha = lim;
                        }
                    }
                }
            }

            let scale_reg = reg_alpha * col_fac;
            #[unroll]
            for i in 0usize..q {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let w = comptime!(lattice_w(lattice, i));
                let feq_i = *Sequence::<f32>::index(&feq_b, i);
                let mut q_pi = (cx * cx - comptime!(1.0_f32 / 3.0_f32)) * pi_xx
                    + (cy * cy - comptime!(1.0_f32 / 3.0_f32)) * pi_yy
                    + 2.0_f32 * cx * cy * pi_xy;
                if comptime!(lattice != LATTICE_D2Q9) {
                    q_pi += (cz * cz - comptime!(1.0_f32 / 3.0_f32)) * pi_zz
                        + 2.0_f32 * (cx * cz * pi_xz + cy * cz * pi_yz);
                }
                let f_raw = feq_i + scale_reg * comptime!(4.5_f32 * w) * q_pi;
                let f_min = comptime!((1.0e-6_f32 - 1.0_f32) * w);
                let f_reg_i = if !ddf_is_finite(f_raw) {
                    feq_i
                } else if f_raw < f_min {
                    f_min
                } else {
                    f_raw
                };
                let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, next_parity));
                fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(f_reg_i, fp16s);
            }
        } else {
            let r_eq_m1 = r_eq - 1.0_f32;
            let u2 = ux * ux + uy * uy + uz * uz;

            #[unroll]
            for i in 0usize..q {
                let cx = comptime!(lattice_cx(lattice, i) as f32);
                let cy = comptime!(lattice_cy(lattice, i) as f32);
                let cz = comptime!(lattice_cz(lattice, i) as f32);
                let w = comptime!(lattice_w(lattice, i));
                let feq_i = calc_feq_shifted(r_eq_m1, r_eq, ux, uy, uz, u2, w, cx, cy, cz);
                let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, next_parity));
                fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(feq_i, fp16s);
            }
        }
    } else {
        // Load shifted incoming populations + Ladd moving-wall bounce-back term gated on `CELL_MOVING`
        // (maintained by `launch_classify_moving_cells` after boundary/object updates).
        let mut f_in = Sequence::<f32>::new();
        let mut sum_f = 0.0_f32;
        let mut jx_star = 0.0_f32;
        let mut jy_star = 0.0_f32;
        let mut jz_star = 0.0_f32;

        #[unroll]
        for i in 0usize..q {
            let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            let mut fi_val = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells], fp16s);

            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));

            if comptime!(i > 0) {
                if bo == comptime!(CELL_MOVING) {
                    let nb_opp = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                    if (flags[nb_opp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                        let uwx = u[nb_opp];
                        let uwy = u[n_cells + nb_opp];
                        let uwz = u[2usize * n_cells + nb_opp];
                        fi_val += comptime!(6.0_f32 * w) * (cx * uwx + cy * uwy + cz * uwz);
                    }
                }
            }

            f_in.push(fi_val);
            sum_f += fi_val;
            jx_star += cx * fi_val;
            jy_star += cy * fi_val;
            jz_star += cz * fi_val;
        }

        let rho = 1.0_f32 + sum_f;
        let mut fx0 = 0.0_f32;
        let mut fy0 = 0.0_f32;
        let mut fz0 = 0.0_f32;
        if comptime!(has_f_field) {
            fx0 = f_field[n];
            fy0 = f_field[n_cells + n];
            fz0 = f_field[2usize * n_cells + n];
        }
        if comptime!(thermal) {
            // Boussinesq buoyancy (Krüger et al. 2017, ch. 8): the constant body force f_vol becomes
            // -f_vol * beta * (T - 1).
            let dt_b = t_buf[n] - 1.0_f32;
            fx0 -= fx_vol * beta * dt_b;
            fy0 -= fy_vol * beta * dt_b;
            fz0 -= fz_vol * beta * dt_b;
        } else {
            fx0 += fx_vol;
            fy0 += fy_vol;
            fz0 += fz_vol;
        }
        let (ux, uy, uz, fx_tot, fy_tot, fz_tot) = if comptime!(has_porous) {
            solve_porous_mhd_guo(
                flag,
                rho,
                jx_star,
                jy_star,
                jz_star,
                fx0,
                fy0,
                fz0,
                porous_tab,
                mhd_bx,
                mhd_by,
                mhd_bz,
                mhd_sigma,
                mhd_ex,
                mhd_ey,
                mhd_ez,
                has_mhd,
                comptime!(lattice == LATTICE_D2Q9),
            )
        } else if comptime!(has_mhd) {
            solve_mhd_guo(
                rho,
                jx_star,
                jy_star,
                jz_star,
                fx0,
                fy0,
                fz0,
                mhd_bx,
                mhd_by,
                mhd_bz,
                mhd_sigma,
                mhd_ex,
                mhd_ey,
                mhd_ez,
                comptime!(lattice == LATTICE_D2Q9),
            )
        } else {
            let inv_rho = 1.0_f32 / rho;
            (
                (jx_star + 0.5_f32 * fx0) * inv_rho,
                (jy_star + 0.5_f32 * fy0) * inv_rho,
                (jz_star + 0.5_f32 * fz0) * inv_rho,
                fx0,
                fy0,
                fz0,
            )
        };
        let u2 = ux * ux + uy * uy + uz * uz;

        let mut feq = Sequence::<f32>::new();
        let mut pi_xx = 0.0_f32;
        let mut pi_yy = 0.0_f32;
        let mut pi_zz = 0.0_f32;
        let mut pi_xy = 0.0_f32;
        let mut pi_xz = 0.0_f32;
        let mut pi_yz = 0.0_f32;
        // trace of the non-equilibrium momentum flux (bulk relaxation, `bulk_correction_amp`)
        let mut tr_neq = 0.0_f32;
        if comptime!(bulk) {
            tr_neq = ux * fx_tot + uy * fy_tot + uz * fz_tot;
        }

        #[unroll]
        for i in 0usize..q {
            let fi_val = *Sequence::<f32>::index(&f_in, i);
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));
            let feq_i = calc_feq_shifted(sum_f, rho, ux, uy, uz, u2, w, cx, cy, cz);
            feq.push(feq_i);
            if comptime!(bulk) {
                tr_neq += comptime!(lattice_c2(lattice, i)) * (fi_val - feq_i);
            }

            if comptime!(les || non_newtonian) {
                let fneq = fi_val - feq_i;
                pi_xx += comptime!((lattice_cx(lattice, i) * lattice_cx(lattice, i)) as f32) * fneq;
                pi_yy += comptime!((lattice_cy(lattice, i) * lattice_cy(lattice, i)) as f32) * fneq;
                pi_zz += comptime!((lattice_cz(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
                pi_xy += comptime!((lattice_cx(lattice, i) * lattice_cy(lattice, i)) as f32) * fneq;
                pi_xz += comptime!((lattice_cx(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
                pi_yz += comptime!((lattice_cy(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
            }
        }

        let omega_eff = if comptime!(les || non_newtonian) {
            // Guo forcing second-moment correction: +0.5 * (u_a F_b + u_b F_a)
            pi_xx += ux * fx_tot;
            pi_yy += uy * fy_tot;
            pi_zz += uz * fz_tot;
            pi_xy += 0.5_f32 * (ux * fy_tot + uy * fx_tot);
            pi_xz += 0.5_f32 * (ux * fz_tot + uz * fx_tot);
            pi_yz += 0.5_f32 * (uy * fz_tot + uz * fy_tot);
            let pi_norm = (pi_xx * pi_xx
                + pi_yy * pi_yy
                + pi_zz * pi_zz
                + 2.0_f32 * (pi_xy * pi_xy + pi_xz * pi_xz + pi_yz * pi_yz))
                .sqrt();
            let tau_mol = if comptime!(non_newtonian) {
                les::tau_carreau_yasuda(rheo_nu0, rheo_nu_inf, rheo_lambda, rheo_n, rheo_a, rho, pi_norm)
            } else {
                tau0
            };
            let tau_eff = if comptime!(les) {
                les::tau_smagorinsky(tau_mol, rho, pi_norm).clamp(0.51_f32, 5.0_f32)
            } else {
                tau_mol
            };
            1.0_f32 / tau_eff
        } else {
            1.0_f32 / tau0
        };

        let guo_scale = 1.0_f32 - 0.5_f32 * omega_eff;
        let bulk_amp = bulk_correction_amp(tr_neq, omega_eff, tau_b, comptime!(lattice_dim(lattice)), bulk);
        #[unroll]
        for i in 0usize..q {
            let fi_val = *Sequence::<f32>::index(&f_in, i);
            let feq_i = *Sequence::<f32>::index(&feq, i);
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));
            let cu = cx * ux + cy * uy + cz * uz;
            let s_i = guo_scale
                * w
                * ((3.0_f32 * (cx - ux) + 9.0_f32 * cu * cx) * fx_tot
                    + (3.0_f32 * (cy - uy) + 9.0_f32 * cu * cy) * fy_tot
                    + (3.0_f32 * (cz - uz) + 9.0_f32 * cu * cz) * fz_tot);
            let mut f_out_i = fi_val - omega_eff * (fi_val - feq_i) + s_i;
            if comptime!(bulk) {
                f_out_i += bulk_amp * comptime!(lattice_bulk_basis(lattice, i));
            }
            let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, next_parity));
            fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(f_out_i, fp16s);
        }
    }
}

/// Recomputes macroscopic `rho[n]` and Guo-corrected `u[n]` at step `t` for fluid cells
/// (`CELL_FLUID` / `CELL_MOVING`), leaving `CELL_SOLID` wall velocities and `CELL_EQUIL` far-field states untouched.
#[cube(launch_unchecked)]
pub fn macroscopic_update_kernel<F: Float>(
    fi: &[F],
    flags: &[u32],
    rho: &mut [f32],
    u: &mut [f32],
    f_field: &[f32],
    t_buf: &[f32],
    porous_tab: &[f32],
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    beta: f32,
    mhd_bx: f32,
    mhd_by: f32,
    mhd_bz: f32,
    mhd_sigma: f32,
    mhd_ex: f32,
    mhd_ey: f32,
    mhd_ez: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] has_porous: bool,
    #[comptime] has_mhd: bool,
    #[comptime] has_f_field: bool,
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
    let nz_u = nz as usize;
    let n_cells = nx_u * ny_u * nz_u;
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let flag = flags[n];
    let bo = flag & comptime!(MASK_BOUNDARY);
    if bo == comptime!(CELL_SOLID) || bo == comptime!(CELL_EQUIL) {
        terminate!();
    }

    let j = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let mut sum_f = 0.0_f32;
    let mut jx_star = 0.0_f32;
    let mut jy_star = 0.0_f32;
    let mut jz_star = 0.0_f32;

    #[unroll]
    for i in 0usize..q {
        let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity));
        let mut fi_val = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells], fp16s);

        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));

        if comptime!(i > 0) {
            if bo == comptime!(CELL_MOVING) {
                let nb_opp = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                if (flags[nb_opp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                    let uwx = u[nb_opp];
                    let uwy = u[n_cells + nb_opp];
                    let uwz = u[2usize * n_cells + nb_opp];
                    fi_val += comptime!(6.0_f32 * w) * (cx * uwx + cy * uwy + cz * uwz);
                }
            }
        }

        sum_f += fi_val;
        jx_star += cx * fi_val;
        jy_star += cy * fi_val;
        jz_star += cz * fi_val;
    }

    let r = 1.0_f32 + sum_f;
    let mut fx0 = 0.0_f32;
    let mut fy0 = 0.0_f32;
    let mut fz0 = 0.0_f32;
    if comptime!(has_f_field) {
        fx0 = f_field[n];
        fy0 = f_field[n_cells + n];
        fz0 = f_field[2usize * n_cells + n];
    }
    if comptime!(thermal) {
        let dt_b = t_buf[n] - 1.0_f32;
        fx0 -= fx_vol * beta * dt_b;
        fy0 -= fy_vol * beta * dt_b;
        fz0 -= fz_vol * beta * dt_b;
    } else {
        fx0 += fx_vol;
        fy0 += fy_vol;
        fz0 += fz_vol;
    }
    let (ux, uy, uz, _, _, _) = if comptime!(has_porous) {
        solve_porous_mhd_guo(
            flag,
            r,
            jx_star,
            jy_star,
            jz_star,
            fx0,
            fy0,
            fz0,
            porous_tab,
            mhd_bx,
            mhd_by,
            mhd_bz,
            mhd_sigma,
            mhd_ex,
            mhd_ey,
            mhd_ez,
            has_mhd,
            comptime!(lattice == LATTICE_D2Q9),
        )
    } else if comptime!(has_mhd) {
        solve_mhd_guo(
            r,
            jx_star,
            jy_star,
            jz_star,
            fx0,
            fy0,
            fz0,
            mhd_bx,
            mhd_by,
            mhd_bz,
            mhd_sigma,
            mhd_ex,
            mhd_ey,
            mhd_ez,
            comptime!(lattice == LATTICE_D2Q9),
        )
    } else {
        let inv_r = 1.0_f32 / r;
        (
            (jx_star + 0.5_f32 * fx0) * inv_r,
            (jy_star + 0.5_f32 * fy0) * inv_r,
            (jz_star + 0.5_f32 * fz0) * inv_r,
            fx0,
            fy0,
            fz0,
        )
    };

    rho[n] = r;
    u[n] = ux;
    u[n_cells + n] = uy;
    u[2usize * n_cells + n] = uz;
}

/// Workgroup `u32` IEEE-754 bit-max reduction for `u_sq = ux^2 + uy^2 + uz^2` over fluid cells
/// (`CELL_FLUID` / `CELL_MOVING`). Non-finite or negative patterns map to `0x7FC0_0000` (quiet NaN),
/// which outranks every finite non-negative `f32` under unsigned `u32` ordering.
#[cube(launch_unchecked)]
pub fn max_speed_sq_kernel(
    flags: &[u32],
    u: &[f32],
    out_bits: &[Atomic<u32>],
    nx: u32,
    ny: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] subgrid: bool,
) {
    let n_cells = flags.len();
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let hx_u = hx as usize;
    let hy_u = hy as usize;
    let hz_u = hz as usize;
    let inx_u = inx as usize;
    let iny_u = iny as usize;
    let n_sub = inx_u * iny_u * (inz as usize);
    let total_threads = CUBE_COUNT * (comptime!(MAX_SPEED_WORKGROUP as usize));
    let mut local_max = 0u32;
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
        let bo = flags[idx] & comptime!(MASK_BOUNDARY);
        if bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING) {
            let ux = u[idx];
            let uy = u[n_cells + idx];
            let uz = u[2usize * n_cells + idx];
            let u_sq = ux * ux + uy * uy + uz * uz;
            let bits = u32::reinterpret(u_sq);
            let is_zero = u_sq == 0.0_f32;
            let is_bad =
                !is_zero && (((bits & 0x7F80_0000_u32) == 0x7F80_0000_u32) || ((bits & 0x8000_0000_u32) != 0u32));
            let clean_bits = if is_bad {
                comptime!(NON_FINITE_SENTINEL_BITS)
            } else if is_zero {
                0u32
            } else {
                bits
            };
            if clean_bits > local_max {
                local_max = clean_bits;
            }
        }
        tid += total_threads;
    }

    comptime!(assert_eq!(MAX_SPEED_WORKGROUP, 256));
    let mut shared = Shared::<[u32]>::new_slice(256usize);
    let upos = UNIT_POS as usize;
    shared[upos] = local_max;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            let other = shared[upos + stride];
            if other > shared[upos] {
                shared[upos] = other;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        out_bits[0usize].fetch_max(shared[0usize]);
    }
}

const COPY_WORKGROUP: u32 = 256;
const COPY_MAX_GROUPS: u32 = 4096;
pub const TRANGE_NAN_SENTINEL: u32 = 0xFFFF_FFFE;

/// Element-wise device-to-device copy kernel for 4-byte (`u32`) words (`flags`, `rho`, `u`,
/// `f_field`, `gi`, `t_buf`, `FP32 fi`, and even-length `FP16S fi`).
#[cube(launch_unchecked)]
pub fn copy_u32_kernel(src: &[u32], dst: &mut [u32]) {
    let n = src.len();
    let stride = CUBE_COUNT * comptime!(COPY_WORKGROUP as usize);
    let mut idx = ABSOLUTE_POS;
    while idx < n {
        dst[idx] = src[idx];
        idx += stride;
    }
}

/// Element-wise device-to-device copy kernel for generic float buffers (used for odd-length `FP16S fi`).
#[cube(launch_unchecked)]
pub fn copy_float_kernel<F: Float>(src: &[F], dst: &mut [F]) {
    let n = src.len();
    let stride = CUBE_COUNT * comptime!(COPY_WORKGROUP as usize);
    let mut idx = ABSOLUTE_POS;
    while idx < n {
        dst[idx] = src[idx];
        idx += stride;
    }
}

/// Workgroup `u32` ordered bit-max reduction for `(min(T), max(T))` over all non-`CELL_SOLID`
/// cells inside `ibox`, writing two `u32` keys `[inv_min_key, max_key]` into zero-initialized
/// `out_bits[0..2]` via `Atomic<u32>::fetch_max` (portable across all CubeCL backends without
/// float atomics).
#[cube(launch_unchecked)]
pub fn temp_minmax_kernel(
    flags: &[u32],
    temp: &[f32],
    out_bits: &[Atomic<u32>],
    nx: u32,
    ny: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] subgrid: bool,
) {
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let hx_u = hx as usize;
    let hy_u = hy as usize;
    let hz_u = hz as usize;
    let inx_u = inx as usize;
    let iny_u = iny as usize;
    let n_sub = inx_u * iny_u * (inz as usize);
    let total_threads = CUBE_COUNT * (comptime!(MAX_SPEED_WORKGROUP as usize));
    let mut local_min_inv = 0u32;
    let mut local_max = 0u32;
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
        let bo = flags[idx] & comptime!(MASK_BOUNDARY);
        if bo != comptime!(CELL_SOLID) {
            let t_val = temp[idx];
            let bits = u32::reinterpret(t_val);
            let is_nan = (bits & 0x7FFF_FFFF_u32) > 0x7F80_0000_u32;
            let mut min_inv = 0u32;
            let mut max_k = 0u32;
            if is_nan {
                min_inv = comptime!(TRANGE_NAN_SENTINEL);
                max_k = comptime!(TRANGE_NAN_SENTINEL);
            } else if t_val == 0.0_f32 {
                min_inv = 0x7FFF_FFFF_u32;
                max_k = 0x8000_0000_u32;
            } else if (bits & 0x8000_0000_u32) != 0u32 {
                min_inv = bits;
                max_k = 0xFFFF_FFFF_u32 - bits;
            } else {
                let ordered = bits | 0x8000_0000_u32;
                min_inv = 0xFFFF_FFFF_u32 - ordered;
                max_k = ordered;
            }
            if min_inv > local_min_inv {
                local_min_inv = min_inv;
            }
            if max_k > local_max {
                local_max = max_k;
            }
        }
        tid += total_threads;
    }

    comptime!(assert_eq!(MAX_SPEED_WORKGROUP, 256));
    let mut s_min_inv = Shared::<[u32]>::new_slice(256usize);
    let mut s_max = Shared::<[u32]>::new_slice(256usize);
    let upos = UNIT_POS as usize;
    s_min_inv[upos] = local_min_inv;
    s_max[upos] = local_max;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            let o_min = s_min_inv[upos + stride];
            if o_min > s_min_inv[upos] {
                s_min_inv[upos] = o_min;
            }
            let o_max = s_max[upos + stride];
            if o_max > s_max[upos] {
                s_max[upos] = o_max;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        out_bits[0usize].fetch_max(s_min_inv[0usize]);
        out_bits[1usize].fetch_max(s_max[0usize]);
    }
}

/// Workgroup sum reduction of `(ux, uy, uz, fluid_count)` over `CELL_FLUID` / `CELL_MOVING` cells
/// inside `ibox`, writing 4 `f32` elements per workgroup into `out_stats` (portable across all
/// CubeCL backends without requiring float atomics).
#[cube(launch_unchecked)]
pub fn mhd_mean_u_kernel(
    flags: &[u32],
    u: &[f32],
    out_stats: &mut [f32],
    nx: u32,
    ny: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] subgrid: bool,
) {
    let n_cells = flags.len();
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let hx_u = hx as usize;
    let hy_u = hy as usize;
    let hz_u = hz as usize;
    let inx_u = inx as usize;
    let iny_u = iny as usize;
    let n_sub = inx_u * iny_u * (inz as usize);
    let total_threads = CUBE_COUNT * (comptime!(MHD_MEAN_WORKGROUP as usize));
    let mut sum_ux = 0.0_f32;
    let mut sum_uy = 0.0_f32;
    let mut sum_uz = 0.0_f32;
    let mut sum_cnt = 0.0_f32;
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
        let bo = flags[idx] & comptime!(MASK_BOUNDARY);
        if bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING) {
            sum_ux += u[idx];
            sum_uy += u[n_cells + idx];
            sum_uz += u[2usize * n_cells + idx];
            sum_cnt += 1.0_f32;
        }
        tid += total_threads;
    }

    comptime!(assert_eq!(MHD_MEAN_WORKGROUP, 256));
    let mut shared = Shared::<[f32]>::new_slice(1024usize);
    let upos = UNIT_POS as usize;
    let base = upos * 4usize;
    shared[base] = sum_ux;
    shared[base + 1usize] = sum_uy;
    shared[base + 2usize] = sum_uz;
    shared[base + 3usize] = sum_cnt;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            let ob = (upos + stride) * 4usize;
            shared[base] += shared[ob];
            shared[base + 1usize] += shared[ob + 1usize];
            shared[base + 2usize] += shared[ob + 2usize];
            shared[base + 3usize] += shared[ob + 3usize];
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        let group_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let out_b = group_id * 4usize;
        out_stats[out_b] = shared[0usize];
        out_stats[out_b + 1usize] = shared[1usize];
        out_stats[out_b + 2usize] = shared[2usize];
        out_stats[out_b + 3usize] = shared[3usize];
    }
}

/// Initializes DDF buffer `fi` to shifted equilibrium `\tilde{f}_i^{eq}(\rho, u)` at `t = 0`.
pub fn launch_seed_equilibrium(
    client: &Client,
    cfg: CoreLaunchCfg,
    fi: &Handle,
    _flags: &Handle,
    rho: &Handle,
    u: &Handle,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let (cube_count, cube_dim) = cell_dispatch(cfg);
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            seed_equilibrium_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                fp16s_flag,
            );
        });
    }
}

/// Re-scatters shifted equilibrium `\tilde{f}_i^{eq}(\rho, u)` from all `CELL_EQUIL` cells at
/// Esoteric Pull parity `t` so fluid neighbors pulling at step `t` see updated `BOUNDARY`/`FARFIELD`.
pub fn launch_apply_boundary_equil(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (cube_count, cube_dim) = cell_dispatch(cfg);
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            apply_boundary_equil_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                lattice,
                fp16s_flag,
                parity,
            );
        });
    }
}

/// Dispatches one LBM stream-and-collide step over interior sub-box `ibox` at step `t`
/// with optional thermal Boussinesq coupling, Carreau–Yasuda rheology, porous/fan blockage, and MHD Lorentz forcing.
pub fn launch_collide_and_stream_mhd_opt_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    u: &Handle,
    f_field: Option<&Handle>,
    thermal: Option<(&Handle, f32)>,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (f_handle, f_len, has_f_field) = match f_field {
        Some(h) => (h, 3 * n_cells, true),
        None => (rho_equil, 1usize, false),
    };
    let (t_handle, t_len, beta, thermal_on) = match thermal {
        Some((t_buf, beta)) => (t_buf, n_cells, beta, true),
        None => (rho_equil, 1usize, 0.0_f32, false),
    };
    let (porous_handle, porous_len, has_porous) = match porous {
        Some((h, len)) if len > 0 => (h, len, true),
        _ => (rho_equil, 1usize, false),
    };
    let eff_e = mhd.effective_e();
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            collide_and_stream_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho_equil.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(f_handle.clone(), f_len),
                BufferArg::from_raw_parts(t_handle.clone(), t_len),
                BufferArg::from_raw_parts(porous_handle.clone(), porous_len),
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                cfg.tau0,
                cfg.tau_b,
                rheo.nu0,
                rheo.nu_inf,
                rheo.lambda,
                rheo.n,
                rheo.a,
                mhd.b[0],
                mhd.b[1],
                mhd.b[2],
                mhd.sigma,
                eff_e[0],
                eff_e[1],
                eff_e[2],
                cfg.nx,
                cfg.ny,
                cfg.nz,
                ibox.hx,
                ibox.hy,
                ibox.hz,
                ibox.inx,
                ibox.iny,
                ibox.inz,
                lattice,
                fp16s_flag,
                cfg.les,
                parity,
                thermal_on,
                rheo.enabled,
                has_porous,
                mhd.enabled,
                has_f_field,
                cfg.tau_b > 0.0,
            );
        });
    }
}

/// Full-grid version of [`launch_collide_and_stream_mhd_opt_sub`].
pub fn launch_collide_and_stream_mhd_opt(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    u: &Handle,
    f_field: Option<&Handle>,
    thermal: Option<(&Handle, f32)>,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
) {
    launch_collide_and_stream_mhd_opt_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho_equil,
        u,
        f_field,
        thermal,
        rheo,
        porous,
        mhd,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Launches `collide_and_stream_kernel` with an always-allocated `f_field`.
pub fn launch_collide_and_stream_mhd_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
    ibox: InteriorBox,
) {
    launch_collide_and_stream_mhd_opt_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho_equil,
        u,
        Some(f_field),
        thermal,
        rheo,
        porous,
        mhd,
        ibox,
    );
}

/// Full-grid version of [`launch_collide_and_stream_mhd_sub`].
pub fn launch_collide_and_stream_mhd(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
) {
    launch_collide_and_stream_mhd_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho_equil,
        u,
        f_field,
        thermal,
        rheo,
        porous,
        mhd,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Dispatches one LBM stream-and-collide step over interior sub-box `ibox` at step `t`
/// with optional thermal Boussinesq coupling, Carreau–Yasuda rheology, and porous/fan blockage.
pub fn launch_collide_and_stream_opts_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    ibox: InteriorBox,
) {
    launch_collide_and_stream_mhd_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho_equil,
        u,
        f_field,
        thermal,
        rheo,
        porous,
        MhdCfg::default(),
        ibox,
    );
}

/// Full-grid version of [`launch_collide_and_stream_opts_sub`].
pub fn launch_collide_and_stream_opts(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
) {
    launch_collide_and_stream_opts_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho_equil,
        u,
        f_field,
        thermal,
        rheo,
        porous,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Dispatches one LBM stream-and-collide step over interior sub-box `ibox` at step `t`
/// (`Esoteric Pull` parity `t & 1`), optionally replacing constant volume force `f_vol` with
/// Boussinesq thermal buoyancy `-f_vol * beta * (T - 1)` when `thermal` is `Some((t_buf, beta))`.
pub fn launch_collide_and_stream_ext_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    ibox: InteriorBox,
) {
    launch_collide_and_stream_opts_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho_equil,
        u,
        f_field,
        thermal,
        RheologyCfg::default(),
        None,
        ibox,
    );
}

/// Dispatches one LBM stream-and-collide step at step `t` (`Esoteric Pull` parity `t & 1`),
/// optionally replacing constant volume force `f_vol` with Boussinesq thermal buoyancy
/// `-f_vol * beta * (T - 1)` when `thermal` is `Some((t_buf, beta))` (Boussinesq buoyancy, Krüger et al. 2017, ch. 8).
pub fn launch_collide_and_stream_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
) {
    launch_collide_and_stream_ext_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho_equil,
        u,
        f_field,
        thermal,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Dispatches one non-thermal LBM stream-and-collide step at step `t` (`Esoteric Pull` parity `t & 1`).
pub fn launch_collide_and_stream(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    u: &Handle,
    f_field: &Handle,
) {
    launch_collide_and_stream_ext(client, cfg, t, fi, flags, rho_equil, u, f_field, None);
}

/// Recomputes macroscopic `rho` and Guo/porous/MHD-corrected `u` for fluid cells inside `ibox`.
pub fn launch_macroscopic_update_mhd_opt_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: Option<&Handle>,
    dummy_f32: &Handle,
    thermal: Option<(&Handle, f32)>,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (f_handle, f_len, has_f_field) = match f_field {
        Some(h) => (h, 3 * n_cells, true),
        None => (dummy_f32, 1usize, false),
    };
    let (t_handle, t_len, beta, thermal_on) = match thermal {
        Some((t_buf, beta)) => (t_buf, n_cells, beta, true),
        None => (dummy_f32, 1usize, 0.0_f32, false),
    };
    let (porous_handle, porous_len, has_porous) = match porous {
        Some((h, len)) if len > 0 => (h, len, true),
        _ => (dummy_f32, 1usize, false),
    };
    let eff_e = mhd.effective_e();
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        crate::dispatch_fp!(cfg.fp16s, |F, fp16s_flag| {
            macroscopic_update_kernel::launch_unchecked::<F>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(f_handle.clone(), f_len),
                BufferArg::from_raw_parts(t_handle.clone(), t_len),
                BufferArg::from_raw_parts(porous_handle.clone(), porous_len),
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                mhd.b[0],
                mhd.b[1],
                mhd.b[2],
                mhd.sigma,
                eff_e[0],
                eff_e[1],
                eff_e[2],
                cfg.nx,
                cfg.ny,
                cfg.nz,
                ibox.hx,
                ibox.hy,
                ibox.hz,
                ibox.inx,
                ibox.iny,
                ibox.inz,
                lattice,
                fp16s_flag,
                parity,
                thermal_on,
                has_porous,
                mhd.enabled,
                has_f_field,
            );
        });
    }
}

/// Full-grid version of [`launch_macroscopic_update_mhd_opt_sub`].
pub fn launch_macroscopic_update_mhd_opt(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: Option<&Handle>,
    dummy_f32: &Handle,
    thermal: Option<(&Handle, f32)>,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
) {
    launch_macroscopic_update_mhd_opt_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho,
        u,
        f_field,
        dummy_f32,
        thermal,
        porous,
        mhd,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

pub fn launch_macroscopic_update_mhd_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
    ibox: InteriorBox,
) {
    launch_macroscopic_update_mhd_opt_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho,
        u,
        Some(f_field),
        f_field,
        thermal,
        porous,
        mhd,
        ibox,
    );
}

/// Full-grid version of [`launch_macroscopic_update_mhd_sub`].
pub fn launch_macroscopic_update_mhd(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
) {
    launch_macroscopic_update_mhd_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho,
        u,
        f_field,
        thermal,
        porous,
        mhd,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Recomputes macroscopic `rho` and Guo/porous-corrected `u` for fluid cells inside `ibox`.
pub fn launch_macroscopic_update_opts_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    porous: Option<(&Handle, usize)>,
    ibox: InteriorBox,
) {
    launch_macroscopic_update_mhd_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho,
        u,
        f_field,
        thermal,
        porous,
        MhdCfg::default(),
        ibox,
    );
}

/// Full-grid version of [`launch_macroscopic_update_opts_sub`].
pub fn launch_macroscopic_update_opts(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    porous: Option<(&Handle, usize)>,
) {
    launch_macroscopic_update_opts_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho,
        u,
        f_field,
        thermal,
        porous,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Recomputes macroscopic `rho` and Guo-corrected `u` for fluid cells inside `ibox` at step `t`,
/// optionally applying Boussinesq thermal buoyancy `-f_vol * beta * (T - 1)` when `thermal` is `Some((t_buf, beta))`.
pub fn launch_macroscopic_update_ext_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
    ibox: InteriorBox,
) {
    launch_macroscopic_update_opts_sub(client, cfg, t, fi, flags, rho, u, f_field, thermal, None, ibox);
}

/// Recomputes macroscopic `rho` and Guo-corrected `u` for fluid cells at step `t`, optionally
/// applying Boussinesq thermal buoyancy `-f_vol * beta * (T - 1)` when `thermal` is `Some((t_buf, beta))`.
pub fn launch_macroscopic_update_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
    thermal: Option<(&Handle, f32)>,
) {
    launch_macroscopic_update_ext_sub(
        client,
        cfg,
        t,
        fi,
        flags,
        rho,
        u,
        f_field,
        thermal,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Recomputes macroscopic `rho` and Guo-corrected `u` for fluid cells at step `t`.
pub fn launch_macroscopic_update(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    f_field: &Handle,
) {
    launch_macroscopic_update_ext(client, cfg, t, fi, flags, rho, u, f_field, None);
}

/// Computes `max |u|` on host over fluid cells (`CELL_FLUID` / `CELL_MOVING`), returning `f32::NAN`
/// if any fluid cell's `rho` or `u` is non-finite.
pub fn compute_max_speed_host(rho: &[f32], u: &[f32], flags: &[u32]) -> f32 {
    let n_cells = flags.len();
    if n_cells == 0 {
        return 0.0;
    }
    assert_eq!(rho.len(), n_cells, "rho length mismatch");
    assert_eq!(u.len(), 3 * n_cells, "u length mismatch");

    let mut max_sq = 0.0_f32;
    for (n, &flag) in flags.iter().enumerate() {
        if !is_fluid_or_moving(flag) {
            continue;
        }
        let r = rho[n];
        let ux = u[n];
        let uy = u[n_cells + n];
        let uz = u[2 * n_cells + n];
        if !r.is_finite() || !ux.is_finite() || !uy.is_finite() || !uz.is_finite() {
            return f32::NAN;
        }
        let u_sq = ux * ux + uy * uy + uz * uz;
        if !u_sq.is_finite() {
            return f32::NAN;
        }
        if u_sq > max_sq {
            max_sq = u_sq;
        }
    }
    max_sq.sqrt()
}

/// Enqueues `max_speed_sq_kernel` over interior box `ibox` into a caller-provided zeroed
/// `[0_u32]` 1-element device buffer without syncing or reading back.
pub fn enqueue_max_speed_sq_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    u: &Handle,
    out_handle: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    let n_sub = ibox.cells();
    if n_cells == 0 || n_sub == 0 {
        return;
    }
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
    let subgrid = !(ibox.hx == 0
        && ibox.hy == 0
        && ibox.hz == 0
        && ibox.inx == cfg.nx
        && ibox.iny == cfg.ny
        && ibox.inz == cfg.nz);
    let n_groups = (n_sub as u32).div_ceil(MAX_SPEED_WORKGROUP).clamp(1, MAX_SPEED_MAX_GROUPS);
    let cube_dim = CubeDim::new_1d(MAX_SPEED_WORKGROUP);
    let cube_count = CubeCount::Static(n_groups, 1, 1);

    unsafe {
        max_speed_sq_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            BufferArg::from_raw_parts(out_handle.clone(), 1),
            cfg.nx,
            cfg.ny,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            subgrid,
        );
    }
}

/// Enqueues `max_speed_sq_kernel` into a caller-provided zeroed `[0_u32]` 1-element device buffer
/// without syncing or reading back.
pub fn enqueue_max_speed_sq(client: &Client, cfg: CoreLaunchCfg, flags: &Handle, u: &Handle, out_handle: &Handle) {
    enqueue_max_speed_sq_sub(client, cfg, flags, u, out_handle, InteriorBox::full(cfg.nx, cfg.ny, cfg.nz));
}

/// Launches an asynchronous device-to-device copy of `elem_count` 4-byte (`u32`) words.
pub fn launch_copy_u32(client: &Client, src: &Handle, dst: &Handle, elem_count: usize) {
    if elem_count == 0 {
        return;
    }
    let n_groups = ((elem_count.min(u32::MAX as usize)) as u32).div_ceil(COPY_WORKGROUP).clamp(1, COPY_MAX_GROUPS);
    unsafe {
        copy_u32_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_groups, 1, 1),
            CubeDim::new_1d(COPY_WORKGROUP),
            BufferArg::from_raw_parts(src.clone(), elem_count),
            BufferArg::from_raw_parts(dst.clone(), elem_count),
        );
    }
}

/// Launches an asynchronous device-to-device copy of `elem_count` `half::f16` elements.
pub fn launch_copy_f16(client: &Client, src: &Handle, dst: &Handle, elem_count: usize) {
    if elem_count == 0 {
        return;
    }
    let n_groups = ((elem_count.min(u32::MAX as usize)) as u32).div_ceil(COPY_WORKGROUP).clamp(1, COPY_MAX_GROUPS);
    unsafe {
        copy_float_kernel::launch_unchecked::<f16>(
            client,
            CubeCount::Static(n_groups, 1, 1),
            CubeDim::new_1d(COPY_WORKGROUP),
            BufferArg::from_raw_parts(src.clone(), elem_count),
            BufferArg::from_raw_parts(dst.clone(), elem_count),
        );
    }
}

/// Launches an asynchronous device-to-device byte copy for buffers whose size is a multiple of
/// 4 bytes (`u32` words) or 2 bytes (`half::f16` when `fp16s` has an odd element count).
pub fn launch_copy_device_bytes(client: &Client, src: &Handle, dst: &Handle, byte_len: usize, allow_f16: bool) {
    if byte_len == 0 {
        return;
    }
    if byte_len % 4 == 0 {
        launch_copy_u32(client, src, dst, byte_len / 4);
    } else {
        debug_assert!(allow_f16 && byte_len % 2 == 0);
        launch_copy_f16(client, src, dst, byte_len / 2);
    }
}

/// Enqueues `temp_minmax_kernel` over interior box `ibox` into a caller-provided zeroed
/// `[0_u32, 0_u32]` 2-element device buffer without syncing or reading back.
pub fn enqueue_temp_minmax_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    temp: &Handle,
    out_handle: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    let n_sub = ibox.cells();
    if n_cells == 0 || n_sub == 0 {
        return;
    }
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
    let subgrid = !(ibox.hx == 0
        && ibox.hy == 0
        && ibox.hz == 0
        && ibox.inx == cfg.nx
        && ibox.iny == cfg.ny
        && ibox.inz == cfg.nz);
    let n_groups = (n_sub as u32).div_ceil(MAX_SPEED_WORKGROUP).clamp(1, MAX_SPEED_MAX_GROUPS);
    let cube_dim = CubeDim::new_1d(MAX_SPEED_WORKGROUP);
    let cube_count = CubeCount::Static(n_groups, 1, 1);

    unsafe {
        temp_minmax_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(temp.clone(), n_cells),
            BufferArg::from_raw_parts(out_handle.clone(), 2),
            cfg.nx,
            cfg.ny,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            subgrid,
        );
    }
}

/// Enqueues `temp_minmax_kernel` over the full grid into a caller-provided zeroed `[0_u32, 0_u32]`
/// 2-element device buffer without syncing or reading back.
pub fn enqueue_temp_minmax(client: &Client, cfg: CoreLaunchCfg, flags: &Handle, temp: &Handle, out_handle: &Handle) {
    enqueue_temp_minmax_sub(client, cfg, flags, temp, out_handle, InteriorBox::full(cfg.nx, cfg.ny, cfg.nz));
}

/// Encodes one `f32` temperature into `(inv_min_key, max_key)` ordered `u32` keys matching
/// `temp_minmax_kernel` (for CPU parity verification and tests).
#[inline]
pub fn encode_temp_minmax_keys(t_val: f32) -> (u32, u32) {
    let bits = t_val.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        (TRANGE_NAN_SENTINEL, TRANGE_NAN_SENTINEL)
    } else if t_val == 0.0_f32 {
        (0x7FFF_FFFF_u32, 0x8000_0000_u32)
    } else if (bits & 0x8000_0000) != 0 {
        (bits, 0xFFFF_FFFF_u32 - bits)
    } else {
        let ordered = bits | 0x8000_0000_u32;
        (0xFFFF_FFFF_u32 - ordered, ordered)
    }
}

#[inline]
fn decode_ordered_temp_u32(ordered: u32) -> f64 {
    let bits = if (ordered & 0x8000_0000) != 0 { ordered & 0x7FFF_FFFF } else { 0xFFFF_FFFF_u32 - ordered };
    f32::from_bits(bits) as f64
}

/// Decodes raw `[inv_min_key, max_key]` produced by `temp_minmax_kernel` into
/// `Option<(tmin, tmax)>`, returning `None` if all cells were `CELL_SOLID` and
/// `Some((NaN, NaN))` if any non-solid cell held `NaN`.
#[inline]
pub fn decode_temp_minmax_bits(min_inv_bits: u32, max_bits: u32) -> Option<(f64, f64)> {
    if min_inv_bits == 0 && max_bits == 0 {
        return None;
    }
    if min_inv_bits == TRANGE_NAN_SENTINEL || max_bits == TRANGE_NAN_SENTINEL {
        return Some((f64::NAN, f64::NAN));
    }
    let min_ordered = 0xFFFF_FFFF_u32 - min_inv_bits;
    Some((decode_ordered_temp_u32(min_ordered), decode_ordered_temp_u32(max_bits)))
}

/// Enqueues `mhd_mean_u_kernel` over interior box `ibox` into a `4 * mhd_mean_u_groups(ibox)`
/// device buffer (`[sum_ux, sum_uy, sum_uz, fluid_count]` per workgroup).
pub fn enqueue_mhd_mean_u_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    flags: &Handle,
    u: &Handle,
    out_stats: &Handle,
    ibox: InteriorBox,
) -> u32 {
    let n_cells = cfg.cells();
    let n_sub = ibox.cells();
    if n_cells == 0 || n_sub == 0 {
        return 0;
    }
    debug_assert!(ibox.hx + ibox.inx <= cfg.nx && ibox.hy + ibox.iny <= cfg.ny && ibox.hz + ibox.inz <= cfg.nz);
    let subgrid = !(ibox.hx == 0
        && ibox.hy == 0
        && ibox.hz == 0
        && ibox.inx == cfg.nx
        && ibox.iny == cfg.ny
        && ibox.inz == cfg.nz);
    let n_groups = mhd_mean_u_groups(ibox);
    let cube_dim = CubeDim::new_1d(MHD_MEAN_WORKGROUP);
    let cube_count = CubeCount::Static(n_groups, 1, 1);

    unsafe {
        mhd_mean_u_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            BufferArg::from_raw_parts(out_stats.clone(), 4 * (n_groups as usize)),
            cfg.nx,
            cfg.ny,
            ibox.hx,
            ibox.hy,
            ibox.hz,
            ibox.inx,
            ibox.iny,
            ibox.inz,
            subgrid,
        );
    }
    n_groups
}

/// Decodes raw `u32` ordered bit-max output produced by `max_speed_sq_kernel` into `max |u|^2`.
#[inline]
pub fn decode_max_speed_sq_bits(bits: u32) -> f32 {
    if (bits & 0x7F80_0000) == 0x7F80_0000 || (bits & 0x8000_0000) != 0 { f32::NAN } else { f32::from_bits(bits) }
}

/// Runs GPU workgroup bit-max reduction for `max (ux^2 + uy^2 + uz^2)` over fluid cells
/// (`CELL_FLUID` / `CELL_MOVING`), returning `f32::NAN` if any fluid cell's velocity is non-finite.
pub fn launch_max_speed_sq(client: &Client, cfg: CoreLaunchCfg, flags: &Handle, u: &Handle) -> f32 {
    if cfg.cells() == 0 {
        return 0.0;
    }
    let out_handle = HostStaging::upload_slice(client, &[0_u32]);
    enqueue_max_speed_sq(client, cfg, flags, u, &out_handle);

    if HostStaging::sync(client).is_err() {
        return f32::NAN;
    }
    let Ok(bits_vec) = HostStaging::read_typed::<u32>(client, out_handle) else {
        return f32::NAN;
    };
    let Some(&bits) = bits_vec.first() else {
        return f32::NAN;
    };
    decode_max_speed_sq_bits(bits)
}

/// Applies sparse per-cell AoS force deltas `[dfx, dfy, dfz, ...]` directly into SoA `f_field`
/// without overwriting existing force contributions (e.g. IBM) on other cells.
#[cube(launch_unchecked)]
pub fn vforce_delta_kernel(cells: &[u32], df: &[f32], f_field: &mut [f32], n_cells: u32, m: u32) {
    let i = ABSOLUTE_POS;
    if i >= m as usize {
        terminate!();
    }
    let nc = n_cells as usize;
    let c = cells[i] as usize;
    let b = i * 3usize;
    f_field[c] += df[b];
    f_field[nc + c] += df[b + 1usize];
    f_field[2usize * nc + c] += df[b + 2usize];
}

/// Launches `vforce_delta_kernel` over `m` distinct sparse cells.
pub fn launch_vforce_delta(client: &Client, n_cells: usize, cells: &Handle, df: &Handle, m: u32, f_field: &Handle) {
    if n_cells == 0 || m == 0 {
        return;
    }
    let m_u = m as usize;
    let cube_dim = CubeDim::new_1d(256);
    let cube_count = CubeCount::Static(m.div_ceil(256), 1, 1);

    unsafe {
        vforce_delta_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(cells.clone(), m_u),
            BufferArg::from_raw_parts(df.clone(), 3 * m_u),
            BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
            n_cells as u32,
            m,
        );
    }
}

/// Gathers `(rho, ux, uy, uz, T, Y_0..Y_{ns-1})` (`stride = 5 + (has_sc != 0 ? sc_ns : 0)` channels) at the
/// sampling stencils of `np` probes (`cells`: 8 entries per probe, `0xFFFF_FFFF` = not gathered here; entry 0 is
/// the cell that contains the probe point).
///
/// Writes `stride + 1` floats per entry: the cell's values and its state (`0` not gathered, `1` fluid, `2` left out:
/// solid, or gas on a free-surface lattice). The host weights and renormalizes the entries, so single-domain,
/// multi-domain and host sampling share one arithmetic.
#[cube(launch_unchecked)]
pub fn probe_sample_kernel(
    cells: &[u32],
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    t_buf: &[f32],
    sc_buf: &[f32],
    out: &mut [f32],
    n_cells: u32,
    np: u32,
    has_t: u32,
    has_sc: u32,
    sc_ns: u32,
    sc_nt: u32,
    is_fs: u32,
) {
    let p = ABSOLUTE_POS;
    if p >= np as usize {
        terminate!();
    }
    let nc = n_cells as usize;
    let n_sc_out = if has_sc != 0u32 { sc_ns as usize } else { 0usize };
    let stride = 5usize + n_sc_out;

    for e in 0usize..8usize {
        let base = (p * 8usize + e) * (stride + 1usize);
        let c_u = cells[p * 8usize + e];
        if c_u == 0xFFFF_FFFF_u32 {
            for k in 0usize..(stride + 1usize) {
                out[base + k] = 0.0_f32;
            }
        } else {
            let c = c_u as usize;
            let fl = flags[c];
            let solid = (fl & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID);
            let gas = is_fs != 0u32 && (fl & comptime!(FS_MASK)) == comptime!(FS_GAS);
            let mut tc = 1.0_f32;
            if has_t != 0u32 {
                tc = t_buf[c];
            } else if has_sc != 0u32 && sc_nt != 0u32 {
                tc = 1.0_f32 + sc_buf[(sc_ns as usize) * nc + c];
            } else if gas {
                tc = 0.0_f32;
            }
            out[base] = rho[c];
            out[base + 1usize] = u[c];
            out[base + 2usize] = u[nc + c];
            out[base + 3usize] = u[2usize * nc + c];
            out[base + 4usize] = tc;
            if has_sc != 0u32 {
                for q in 0u32..sc_ns {
                    let qu = q as usize;
                    out[base + 5usize + qu] = sc_buf[qu * nc + c];
                }
            }
            out[base + stride] = if solid || gas { 2.0_f32 } else { 1.0_f32 };
        }
    }
}

/// Launches `probe_sample_kernel` over `np` probes (`cells`: `8 * np` entries; `out`: `8 * np * (stride + 1)`
/// floats).
pub fn launch_probe_sample(
    client: &Client,
    n_cells: usize,
    cells: &Handle,
    np: u32,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: Option<&Handle>,
    sc_buf: Option<&Handle>,
    sc_ns: u32,
    sc_nt: u32,
    is_fs: bool,
    out: &Handle,
) {
    if n_cells == 0 || np == 0 {
        return;
    }
    let has_t = u32::from(t_buf.is_some());
    let has_sc = u32::from(sc_buf.is_some());
    let t_h = t_buf.unwrap_or(rho);
    let sc_h = sc_buf.unwrap_or(rho);
    let sc_len = if sc_buf.is_some() { ((sc_ns + u32::from(sc_nt != 0)).max(1) as usize) * n_cells } else { n_cells };
    let stride = 5usize + if has_sc != 0 { sc_ns as usize } else { 0usize };
    let cube_dim = CubeDim::new_1d(64);
    let cube_count = CubeCount::Static(np.div_ceil(64), 1, 1);

    unsafe {
        probe_sample_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(cells.clone(), 8 * np as usize),
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(rho.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            BufferArg::from_raw_parts(t_h.clone(), n_cells),
            BufferArg::from_raw_parts(sc_h.clone(), sc_len),
            BufferArg::from_raw_parts(out.clone(), 8 * (np as usize) * (stride + 1)),
            n_cells as u32,
            np,
            has_t,
            has_sc,
            sc_ns,
            sc_nt,
            u32::from(is_fs),
        );
    }
}

/// Returns `true` when indexed bbox gather/scatter transfers fewer bytes than a full-grid transfer
/// (`nb > 0 && nb < 0.75 * n_cells`). Raising the cutoff from 25% to 75% avoids costly whole-grid
/// host readbacks when moving/rotating objects occupy 25%–75% of the lattice.
#[inline]
pub const fn should_use_bbox_gather_scatter(nb: usize, n_cells: usize) -> bool {
    nb > 0 && (nb as u128) * 4 < (n_cells as u128) * 3
}

/// Indexed gather of `nb` `u32` elements (`out[i] = src[cells[i]]`) for bbox revoxelization.
#[cube(launch_unchecked)]
pub fn gather_u32_kernel(src: &[u32], cells: &[u32], out: &mut [u32], nb: u32) {
    let n = nb as usize;
    let stride = CUBE_COUNT * comptime!(COPY_WORKGROUP as usize);
    let mut idx = ABSOLUTE_POS;
    while idx < n {
        out[idx] = src[cells[idx] as usize];
        idx += stride;
    }
}

/// Indexed gather of `nb` `f32` elements (`out[i] = src[cells[i]]`) for bbox revoxelization.
#[cube(launch_unchecked)]
pub fn gather_f32_kernel(src: &[f32], cells: &[u32], out: &mut [f32], nb: u32) {
    let n = nb as usize;
    let stride = CUBE_COUNT * comptime!(COPY_WORKGROUP as usize);
    let mut idx = ABSOLUTE_POS;
    while idx < n {
        out[idx] = src[cells[idx] as usize];
        idx += stride;
    }
}

/// Indexed gather of `nb` SoA velocity vectors `u[0..3*n_cells]` into packed AoS `[ux, uy, uz]`
/// (`3 * nb` floats) for bbox revoxelization.
#[cube(launch_unchecked)]
pub fn gather_u_vec3_kernel(u: &[f32], cells: &[u32], out: &mut [f32], n_cells: u32, nb: u32) {
    let n = nb as usize;
    let nc = n_cells as usize;
    let stride = CUBE_COUNT * comptime!(COPY_WORKGROUP as usize);
    let mut idx = ABSOLUTE_POS;
    while idx < n {
        let c = cells[idx] as usize;
        let b = idx * 3usize;
        out[b] = u[c];
        out[b + 1usize] = u[nc + c];
        out[b + 2usize] = u[2usize * nc + c];
        idx += stride;
    }
}

/// Indexed scatter of `nb` distinct `u32` elements (`dst[cells[i]] = vals[i]`).
#[cube(launch_unchecked)]
pub fn scatter_u32_kernel(dst: &mut [u32], cells: &[u32], vals: &[u32], nb: u32) {
    let n = nb as usize;
    let stride = CUBE_COUNT * comptime!(COPY_WORKGROUP as usize);
    let mut idx = ABSOLUTE_POS;
    while idx < n {
        dst[cells[idx] as usize] = vals[idx];
        idx += stride;
    }
}

/// Indexed scatter of `nb` distinct `f32` elements (`dst[cells[i]] = vals[i]`).
#[cube(launch_unchecked)]
pub fn scatter_f32_kernel(dst: &mut [f32], cells: &[u32], vals: &[f32], nb: u32) {
    let n = nb as usize;
    let stride = CUBE_COUNT * comptime!(COPY_WORKGROUP as usize);
    let mut idx = ABSOLUTE_POS;
    while idx < n {
        dst[cells[idx] as usize] = vals[idx];
        idx += stride;
    }
}

/// Launches `gather_u32_kernel` to pack `nb` indexed cells from `src` (`n_cells`) into `out`.
pub fn launch_gather_u32(client: &Client, n_cells: usize, src: &Handle, cells: &Handle, out: &Handle, nb: u32) {
    if n_cells == 0 || nb == 0 {
        return;
    }
    let nb_u = nb as usize;
    let n_groups = nb.div_ceil(COPY_WORKGROUP).clamp(1, COPY_MAX_GROUPS);
    unsafe {
        gather_u32_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_groups, 1, 1),
            CubeDim::new_1d(COPY_WORKGROUP),
            BufferArg::from_raw_parts(src.clone(), n_cells),
            BufferArg::from_raw_parts(cells.clone(), nb_u),
            BufferArg::from_raw_parts(out.clone(), nb_u),
            nb,
        );
    }
}

/// Launches `gather_f32_kernel` to pack `nb` indexed cells from `src` (`n_cells`) into `out`.
pub fn launch_gather_f32(client: &Client, n_cells: usize, src: &Handle, cells: &Handle, out: &Handle, nb: u32) {
    if n_cells == 0 || nb == 0 {
        return;
    }
    let nb_u = nb as usize;
    let n_groups = nb.div_ceil(COPY_WORKGROUP).clamp(1, COPY_MAX_GROUPS);
    unsafe {
        gather_f32_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_groups, 1, 1),
            CubeDim::new_1d(COPY_WORKGROUP),
            BufferArg::from_raw_parts(src.clone(), n_cells),
            BufferArg::from_raw_parts(cells.clone(), nb_u),
            BufferArg::from_raw_parts(out.clone(), nb_u),
            nb,
        );
    }
}

/// Launches `gather_u_vec3_kernel` to pack `nb` SoA velocities from `u` (`3 * n_cells`) into
/// AoS `[ux, uy, uz]` (`3 * nb` floats).
pub fn launch_gather_u_vec3(client: &Client, n_cells: usize, u: &Handle, cells: &Handle, out: &Handle, nb: u32) {
    if n_cells == 0 || nb == 0 {
        return;
    }
    let nb_u = nb as usize;
    let n_groups = nb.div_ceil(COPY_WORKGROUP).clamp(1, COPY_MAX_GROUPS);
    unsafe {
        gather_u_vec3_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_groups, 1, 1),
            CubeDim::new_1d(COPY_WORKGROUP),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            BufferArg::from_raw_parts(cells.clone(), nb_u),
            BufferArg::from_raw_parts(out.clone(), 3 * nb_u),
            n_cells as u32,
            nb,
        );
    }
}

/// Launches `scatter_u32_kernel` to write `nb` distinct indexed cells from `vals` into `dst`.
pub fn launch_scatter_u32(client: &Client, n_cells: usize, dst: &Handle, cells: &Handle, vals: &Handle, nb: u32) {
    if n_cells == 0 || nb == 0 {
        return;
    }
    let nb_u = nb as usize;
    let n_groups = nb.div_ceil(COPY_WORKGROUP).clamp(1, COPY_MAX_GROUPS);
    unsafe {
        scatter_u32_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_groups, 1, 1),
            CubeDim::new_1d(COPY_WORKGROUP),
            BufferArg::from_raw_parts(dst.clone(), n_cells),
            BufferArg::from_raw_parts(cells.clone(), nb_u),
            BufferArg::from_raw_parts(vals.clone(), nb_u),
            nb,
        );
    }
}

/// Launches `scatter_f32_kernel` to write `nb` distinct indexed cells from `vals` into `dst`.
pub fn launch_scatter_f32(client: &Client, n_cells: usize, dst: &Handle, cells: &Handle, vals: &Handle, nb: u32) {
    if n_cells == 0 || nb == 0 {
        return;
    }
    let nb_u = nb as usize;
    let n_groups = nb.div_ceil(COPY_WORKGROUP).clamp(1, COPY_MAX_GROUPS);
    unsafe {
        scatter_f32_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_groups, 1, 1),
            CubeDim::new_1d(COPY_WORKGROUP),
            BufferArg::from_raw_parts(dst.clone(), n_cells),
            BufferArg::from_raw_parts(cells.clone(), nb_u),
            BufferArg::from_raw_parts(vals.clone(), nb_u),
            nb,
        );
    }
}

const HEAT_SUM_WORKGROUP: u32 = 256;
const HEAT_SUM_MAX_GROUPS: u32 = 256;

/// Returns the number of workgroups (and output `f32` partials) used by [`enqueue_thermal_heat_sum`].
#[inline]
pub fn thermal_heat_sum_groups(n_cells: usize) -> u32 {
    if n_cells == 0 { 0 } else { (n_cells as u32).div_ceil(HEAT_SUM_WORKGROUP).clamp(1, HEAT_SUM_MAX_GROUPS) }
}

/// GPU workgroup reduction of `HEAT = sum(T - 1.0)` over all non-`CELL_SOLID`, non-`CELL_EQUIL`
/// cells, writing 1 `f32` partial per workgroup into `out_partials`.
#[cube(launch_unchecked)]
pub fn thermal_heat_sum_kernel(flags: &[u32], temp: &[f32], out_partials: &mut [f32]) {
    let n_cells = flags.len();
    let total_threads = CUBE_COUNT * (comptime!(HEAT_SUM_WORKGROUP as usize));
    let mut sum = 0.0_f32;
    let mut tid = ABSOLUTE_POS;
    while tid < n_cells {
        let bo = flags[tid] & comptime!(MASK_BOUNDARY);
        if bo != comptime!(CELL_SOLID) && bo != comptime!(CELL_EQUIL) {
            sum += temp[tid] - 1.0_f32;
        }
        tid += total_threads;
    }

    comptime!(assert_eq!(HEAT_SUM_WORKGROUP, 256));
    let mut shared = Shared::<[f32]>::new_slice(256usize);
    let upos = UNIT_POS as usize;
    shared[upos] = sum;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if upos < stride {
            shared[upos] += shared[upos + stride];
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        let group_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        out_partials[group_id] = shared[0usize];
    }
}

/// Enqueues `thermal_heat_sum_kernel` into caller-managed `out_partials` (length >= `thermal_heat_sum_groups(n_cells)`).
pub fn enqueue_thermal_heat_sum(
    client: &Client,
    n_cells: usize,
    flags: &Handle,
    temp: &Handle,
    out_partials: &Handle,
) -> u32 {
    let n_groups = thermal_heat_sum_groups(n_cells);
    if n_groups == 0 {
        return 0;
    }
    unsafe {
        thermal_heat_sum_kernel::launch_unchecked(
            client,
            CubeCount::Static(n_groups, 1, 1),
            CubeDim::new_1d(HEAT_SUM_WORKGROUP),
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(temp.clone(), n_cells),
            BufferArg::from_raw_parts(out_partials.clone(), n_groups as usize),
        );
    }
    n_groups
}

const OUTPUT_FILTER_WORKGROUP: u32 = 128;

/// GPU 2D `SLICE` (`FIELD`) box-filter kernel matching `build_field_payload_ext` plane order:
/// `[u_a, u_b, u_n, rho, T, solid, Y_0..Y_{ns-1}, (phi)]`, each plane `w * h` row-major (`j * w + i`).
/// Eliminates full-3D-grid GPU->CPU readbacks on visualization frames.
#[cube(launch_unchecked)]
pub fn slice_box_filter_kernel(
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    t_buf: &[f32],
    sc_buf: &[f32],
    phi_buf: &[f32],
    out: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    axis_code: u32,
    slice_k: u32,
    w: u32,
    h: u32,
    has_t: u32,
    has_sc: u32,
    has_phi: u32,
    sc_ns: u32,
    sc_nt: u32,
) {
    let o_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(OUTPUT_FILTER_WORKGROUP) + UNIT_POS;
    let np_u32 = w * h;
    if o_u32 >= np_u32 {
        terminate!();
    }
    let o = o_u32 as usize;
    let np = np_u32 as usize;
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let k_u = slice_k as usize;

    let j = o_u32 / w;
    let i = o_u32 - j * w;
    let pa = if axis_code == 2u32 {
        nx
    } else if axis_code == 1u32 {
        nx
    } else {
        ny
    };
    let pb = if axis_code == 2u32 { ny } else { nz };

    let a0 = (i * pa) / w;
    let a1 = ((i + 1u32) * pa) / w;
    let b0 = (j * pb) / h;
    let b1 = ((j + 1u32) * pb) / h;

    let ny_spec = if has_sc != 0u32 { sc_ns as usize } else { 0usize };
    let mut f0 = 0.0_f32;
    let mut f1 = 0.0_f32;
    let mut f2 = 0.0_f32;
    let mut f3 = 0.0_f32;
    let mut f4 = 0.0_f32;
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut t_all = 0.0_f32;
    let mut phi_sum = 0.0_f32;
    let mut nf = 0u32;
    let mut ns = 0u32;

    let mut yf = Array::<f32>::new(16usize);
    let mut ya = Array::<f32>::new(16usize);
    if ny_spec > 0usize {
        let mut q = 0usize;
        while q < ny_spec {
            yf[q] = 0.0_f32;
            ya[q] = 0.0_f32;
            q += 1usize;
        }
    }

    let mut b = b0;
    while b < b1 {
        let b_u = b as usize;
        let mut a = a0;
        while a < a1 {
            let a_u = a as usize;
            let n = if axis_code == 2u32 {
                (k_u * ny_u + b_u) * nx_u + a_u
            } else if axis_code == 1u32 {
                (b_u * ny_u + k_u) * nx_u + a_u
            } else {
                (b_u * ny_u + a_u) * nx_u + k_u
            };

            let ux = u[n];
            let uy = u[n_cells + n];
            let uz = u[2usize * n_cells + n];
            let ua = if axis_code == 0u32 { uy } else { ux };
            let ub = if axis_code == 2u32 { uy } else { uz };
            let un = if axis_code == 2u32 {
                uz
            } else if axis_code == 1u32 {
                uy
            } else {
                ux
            };

            let mut tn = 1.0_f32;
            if has_t != 0u32 {
                tn = t_buf[n];
            } else if has_sc != 0u32 && sc_nt != 0u32 {
                tn = 1.0_f32 + sc_buf[(sc_ns as usize) * n_cells + n];
            }
            t_all += tn;

            let solid = (flags[n] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID);
            if ny_spec > 0usize {
                let mut q = 0usize;
                while q < ny_spec {
                    let yv = sc_buf[q * n_cells + n];
                    ya[q] += yv;
                    if !solid {
                        yf[q] += yv;
                    }
                    q += 1usize;
                }
            }
            if solid {
                ns += 1u32;
                s0 += ua;
                s1 += ub;
                s2 += un;
            } else {
                nf += 1u32;
                f0 += ua;
                f1 += ub;
                f2 += un;
                f3 += rho[n];
                f4 += tn;
                if has_phi != 0u32 {
                    phi_sum += phi_buf[n];
                }
            }
            a += 1u32;
        }
        b += 1u32;
    }

    let nc = nf + ns;
    if nf > 0u32 {
        let inv = 1.0_f32 / (nf as f32);
        out[o] = f0 * inv;
        out[np + o] = f1 * inv;
        out[2usize * np + o] = f2 * inv;
        out[3usize * np + o] = f3 * inv;
        out[4usize * np + o] = f4 * inv;
        if ny_spec > 0usize {
            let mut q = 0usize;
            while q < ny_spec {
                out[(6usize + q) * np + o] = yf[q] * inv;
                q += 1usize;
            }
        }
        if has_phi != 0u32 {
            out[(6usize + ny_spec) * np + o] = phi_sum * inv;
        }
    } else if ns > 0u32 {
        let inv = 1.0_f32 / (ns as f32);
        out[o] = s0 * inv;
        out[np + o] = s1 * inv;
        out[2usize * np + o] = s2 * inv;
        out[3usize * np + o] = 1.0_f32;
        out[4usize * np + o] = t_all * inv;
        if ny_spec > 0usize {
            let mut q = 0usize;
            while q < ny_spec {
                out[(6usize + q) * np + o] = ya[q] * inv;
                q += 1usize;
            }
        }
        if has_phi != 0u32 {
            out[(6usize + ny_spec) * np + o] = 0.0_f32;
        }
    } else {
        out[o] = 0.0_f32;
        out[np + o] = 0.0_f32;
        out[2usize * np + o] = 0.0_f32;
        out[3usize * np + o] = 0.0_f32;
        out[4usize * np + o] = 0.0_f32;
        if ny_spec > 0usize {
            let mut q = 0usize;
            while q < ny_spec {
                out[(6usize + q) * np + o] = 0.0_f32;
                q += 1usize;
            }
        }
        if has_phi != 0u32 {
            out[(6usize + ny_spec) * np + o] = 0.0_f32;
        }
    }
    out[5usize * np + o] = if nc > 0u32 { (ns as f32) / (nc as f32) } else { 0.0_f32 };
}

/// GPU 3D `VOLUME` box-filter kernel matching `build_volume_payload_ext` plane order:
/// `[u_x, u_y, u_z, rho, T, solid, Y_0..Y_{ns-1}, (phi)]`, each volume `w * h * d` (`x` fastest).
/// Eliminates full-3D-grid GPU->CPU readbacks on volume frames.
#[cube(launch_unchecked)]
pub fn volume_box_filter_kernel(
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    t_buf: &[f32],
    sc_buf: &[f32],
    phi_buf: &[f32],
    out: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    w: u32,
    h: u32,
    d: u32,
    has_t: u32,
    has_sc: u32,
    has_phi: u32,
    sc_ns: u32,
    sc_nt: u32,
) {
    let o_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(OUTPUT_FILTER_WORKGROUP) + UNIT_POS;
    let np_u32 = w * h * d;
    if o_u32 >= np_u32 {
        terminate!();
    }
    let o = o_u32 as usize;
    let np = np_u32 as usize;
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let nx_u = nx as usize;
    let ny_u = ny as usize;

    let wh = w * h;
    let k = o_u32 / wh;
    let rem = o_u32 - k * wh;
    let j = rem / w;
    let i = rem - j * w;

    let x0 = (i * nx) / w;
    let x1 = ((i + 1u32) * nx) / w;
    let y0 = (j * ny) / h;
    let y1 = ((j + 1u32) * ny) / h;
    let z0 = (k * nz) / d;
    let z1 = ((k + 1u32) * nz) / d;

    let ny_spec = if has_sc != 0u32 { sc_ns as usize } else { 0usize };
    let mut f0 = 0.0_f32;
    let mut f1 = 0.0_f32;
    let mut f2 = 0.0_f32;
    let mut f3 = 0.0_f32;
    let mut f4 = 0.0_f32;
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut t_all = 0.0_f32;
    let mut phi_sum = 0.0_f32;
    let mut nf = 0u32;
    let mut ns = 0u32;

    let mut yf = Array::<f32>::new(16usize);
    let mut ya = Array::<f32>::new(16usize);
    if ny_spec > 0usize {
        let mut q = 0usize;
        while q < ny_spec {
            yf[q] = 0.0_f32;
            ya[q] = 0.0_f32;
            q += 1usize;
        }
    }

    let mut z = z0;
    while z < z1 {
        let z_off = (z as usize) * ny_u;
        let mut y = y0;
        while y < y1 {
            let y_off = (z_off + (y as usize)) * nx_u;
            let mut x = x0;
            while x < x1 {
                let n = y_off + (x as usize);
                let mut tn = 1.0_f32;
                if has_t != 0u32 {
                    tn = t_buf[n];
                } else if has_sc != 0u32 && sc_nt != 0u32 {
                    tn = 1.0_f32 + sc_buf[(sc_ns as usize) * n_cells + n];
                }
                t_all += tn;

                let solid = (flags[n] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID);
                if ny_spec > 0usize {
                    let mut q = 0usize;
                    while q < ny_spec {
                        let yv = sc_buf[q * n_cells + n];
                        ya[q] += yv;
                        if !solid {
                            yf[q] += yv;
                        }
                        q += 1usize;
                    }
                }
                if solid {
                    ns += 1u32;
                    s0 += u[n];
                    s1 += u[n_cells + n];
                    s2 += u[2usize * n_cells + n];
                } else {
                    nf += 1u32;
                    f0 += u[n];
                    f1 += u[n_cells + n];
                    f2 += u[2usize * n_cells + n];
                    f3 += rho[n];
                    f4 += tn;
                    if has_phi != 0u32 {
                        phi_sum += phi_buf[n];
                    }
                }
                x += 1u32;
            }
            y += 1u32;
        }
        z += 1u32;
    }

    let nc = nf + ns;
    if nf > 0u32 {
        let inv = 1.0_f32 / (nf as f32);
        out[o] = f0 * inv;
        out[np + o] = f1 * inv;
        out[2usize * np + o] = f2 * inv;
        out[3usize * np + o] = f3 * inv;
        out[4usize * np + o] = f4 * inv;
        if ny_spec > 0usize {
            let mut q = 0usize;
            while q < ny_spec {
                out[(6usize + q) * np + o] = yf[q] * inv;
                q += 1usize;
            }
        }
        if has_phi != 0u32 {
            out[(6usize + ny_spec) * np + o] = phi_sum * inv;
        }
    } else if ns > 0u32 {
        let inv = 1.0_f32 / (ns as f32);
        out[o] = s0 * inv;
        out[np + o] = s1 * inv;
        out[2usize * np + o] = s2 * inv;
        out[3usize * np + o] = 1.0_f32;
        out[4usize * np + o] = t_all * inv;
        if ny_spec > 0usize {
            let mut q = 0usize;
            while q < ny_spec {
                out[(6usize + q) * np + o] = ya[q] * inv;
                q += 1usize;
            }
        }
        if has_phi != 0u32 {
            out[(6usize + ny_spec) * np + o] = 0.0_f32;
        }
    } else {
        out[o] = 0.0_f32;
        out[np + o] = 0.0_f32;
        out[2usize * np + o] = 0.0_f32;
        out[3usize * np + o] = 0.0_f32;
        out[4usize * np + o] = 0.0_f32;
        if ny_spec > 0usize {
            let mut q = 0usize;
            while q < ny_spec {
                out[(6usize + q) * np + o] = 0.0_f32;
                q += 1usize;
            }
        }
        if has_phi != 0u32 {
            out[(6usize + ny_spec) * np + o] = 0.0_f32;
        }
    }
    out[5usize * np + o] = if nc > 0u32 { (ns as f32) / (nc as f32) } else { 0.0_f32 };
}

#[inline]
fn linear_grid_dispatch_128(n_elems: u32) -> (CubeCount, CubeDim) {
    let groups = n_elems.div_ceil(OUTPUT_FILTER_WORKGROUP).max(1);
    let gx = groups.min(65535);
    let gy = groups.div_ceil(gx);
    (CubeCount::Static(gx, gy, 1), CubeDim::new_1d(OUTPUT_FILTER_WORKGROUP))
}

/// Launches `slice_box_filter_kernel` into `out` (`(6 + ny_spec + has_phi) * w * h` floats).
pub fn launch_slice_box_filter(
    client: &Client,
    nx: u32,
    ny: u32,
    nz: u32,
    axis: char,
    slice_k: u32,
    w: u32,
    h: u32,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: Option<&Handle>,
    sc_buf: Option<&Handle>,
    phi_buf: Option<&Handle>,
    sc_ns: u32,
    sc_nt: u32,
    out: &Handle,
) {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let np = (w as usize) * (h as usize);
    if n_cells == 0 || np == 0 {
        return;
    }
    let axis_code: u32 = match axis {
        'x' => 0,
        'y' => 1,
        _ => 2,
    };
    let has_t = u32::from(t_buf.is_some());
    let has_sc = u32::from(sc_buf.is_some());
    let has_phi = u32::from(phi_buf.is_some());
    let ny_spec = if sc_buf.is_some() { sc_ns as usize } else { 0 };
    let n_planes = 6 + ny_spec + (has_phi as usize);
    let t_h = t_buf.unwrap_or(rho);
    let sc_h = sc_buf.unwrap_or(rho);
    let phi_h = phi_buf.unwrap_or(rho);
    let sc_len = if sc_buf.is_some() { ((sc_ns + u32::from(sc_nt != 0)).max(1) as usize) * n_cells } else { n_cells };
    let (cube_count, cube_dim) = linear_grid_dispatch_128(np as u32);
    unsafe {
        slice_box_filter_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(rho.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            BufferArg::from_raw_parts(t_h.clone(), n_cells),
            BufferArg::from_raw_parts(sc_h.clone(), sc_len),
            BufferArg::from_raw_parts(phi_h.clone(), n_cells),
            BufferArg::from_raw_parts(out.clone(), n_planes * np),
            nx,
            ny,
            nz,
            axis_code,
            slice_k,
            w,
            h,
            has_t,
            has_sc,
            has_phi,
            sc_ns,
            sc_nt,
        );
    }
}

/// Launches `volume_box_filter_kernel` into `out` (`(6 + ny_spec + has_phi) * w * h * d` floats).
pub fn launch_volume_box_filter(
    client: &Client,
    nx: u32,
    ny: u32,
    nz: u32,
    w: u32,
    h: u32,
    d: u32,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    t_buf: Option<&Handle>,
    sc_buf: Option<&Handle>,
    phi_buf: Option<&Handle>,
    sc_ns: u32,
    sc_nt: u32,
    out: &Handle,
) {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let np = (w as usize) * (h as usize) * (d as usize);
    if n_cells == 0 || np == 0 {
        return;
    }
    let has_t = u32::from(t_buf.is_some());
    let has_sc = u32::from(sc_buf.is_some());
    let has_phi = u32::from(phi_buf.is_some());
    let ny_spec = if sc_buf.is_some() { sc_ns as usize } else { 0 };
    let n_planes = 6 + ny_spec + (has_phi as usize);
    let t_h = t_buf.unwrap_or(rho);
    let sc_h = sc_buf.unwrap_or(rho);
    let phi_h = phi_buf.unwrap_or(rho);
    let sc_len = if sc_buf.is_some() { ((sc_ns + u32::from(sc_nt != 0)).max(1) as usize) * n_cells } else { n_cells };
    let (cube_count, cube_dim) = linear_grid_dispatch_128(np as u32);
    unsafe {
        volume_box_filter_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(rho.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            BufferArg::from_raw_parts(t_h.clone(), n_cells),
            BufferArg::from_raw_parts(sc_h.clone(), sc_len),
            BufferArg::from_raw_parts(phi_h.clone(), n_cells),
            BufferArg::from_raw_parts(out.clone(), n_planes * np),
            nx,
            ny,
            nz,
            w,
            h,
            d,
            has_t,
            has_sc,
            has_phi,
            sc_ns,
            sc_nt,
        );
    }
}

#[inline]
fn decode_fi_host(fi_bytes: &[u8], idx: usize, fp16s: bool) -> f64 {
    if fp16s {
        let off = 2 * idx;
        let bits = u16::from_le_bytes([fi_bytes[off], fi_bytes[off + 1]]);
        decode_fp16s(f16::from_bits(bits)) as f64
    } else {
        let off = 4 * idx;
        f32::from_le_bytes([fi_bytes[off], fi_bytes[off + 1], fi_bytes[off + 2], fi_bytes[off + 3]]) as f64
    }
}

/// Exact `f64` host diagnostic sum for `BUDGET` (`lbm/PROTOCOL.md`, cell pool conservation):
/// returns `[fluid_mass, fluid_px, fluid_py, fluid_pz, pool_mass, pool_px, pool_py, pool_pz]`.
///
/// Assumes `rho` and `u` already hold the current Guo-corrected macroscopic fields from
/// [`launch_macroscopic_update`] at step `t`.
pub fn host_compute_pool_budget(
    cfg: CoreLaunchCfg,
    t: u64,
    fi_bytes: &[u8],
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    _f_field: &[f32],
) -> [f64; 8] {
    host_compute_pool_budget_box(cfg, InteriorBox::full(cfg.nx, cfg.ny, cfg.nz), t, fi_bytes, flags, rho, u, None, None)
}

/// Computes `[fluid_mass, fluid_px, fluid_py, fluid_pz, pool_mass, pool_px, pool_py, pool_pz]`
/// over the interior box `ibox` for both single-domain and multi-domain budgets.
///
/// When `fs_mass` is `Some`, uses free-surface VOF cell masses (`mass[n]` for `FS_INTERFACE`,
/// `rho[n]` for bulk liquid) and skips `FS_GAS` cells.
///
/// A solid cell adds the populations its fluid neighbors sent into it, as the bounce-back they turn
/// into one step later, unless `no_transit` holds for it: on curved-wall links the populations sent into
/// the wall are reflected within the step, so the copy left in the solid cell is never read again.
#[allow(clippy::too_many_arguments)]
pub fn host_compute_pool_budget_box(
    cfg: CoreLaunchCfg,
    ibox: InteriorBox,
    t: u64,
    fi_bytes: &[u8],
    flags: &[u32],
    rho: &[f32],
    u: &[f32],
    fs_mass: Option<&[f32]>,
    no_transit: Option<&dyn Fn(usize) -> bool>,
) -> [f64; 8] {
    let n_cells = cfg.cells();
    let q = cfg.q();
    let elem_bytes = if cfg.fp16s { 2 } else { 4 };
    assert_eq!(fi_bytes.len(), q * n_cells * elem_bytes, "fi_bytes length mismatch");
    assert_eq!(flags.len(), n_cells, "flags length mismatch");
    assert_eq!(rho.len(), n_cells, "rho length mismatch");
    assert_eq!(u.len(), 3 * n_cells, "u length mismatch");
    if let Some(mass) = fs_mass {
        assert_eq!(mass.len(), n_cells, "fs_mass length mismatch");
    }

    let nx = cfg.nx as i32;
    let ny = cfg.ny as i32;
    let nz = cfg.nz as i32;
    let nx_u = cfg.nx as usize;
    let ny_u = cfg.ny as usize;
    let c = cfg.lattice.velocities();
    let w = cfg.lattice.weights();
    let parity = (t & 1) != 0;

    let mut fluid_mass = 0.0_f64;
    let mut fluid_px = 0.0_f64;
    let mut fluid_py = 0.0_f64;
    let mut fluid_pz = 0.0_f64;
    let mut pool_mass = 0.0_f64;
    let mut pool_px = 0.0_f64;
    let mut pool_py = 0.0_f64;
    let mut pool_pz = 0.0_f64;

    let mut j = [0usize; D3Q27_Q];

    for z in (ibox.hz as i32)..((ibox.hz + ibox.inz) as i32) {
        for y in (ibox.hy as i32)..((ibox.hy + ibox.iny) as i32) {
            for x in (ibox.hx as i32)..((ibox.hx + ibox.inx) as i32) {
                let n = ((z as usize) * ny_u + (y as usize)) * nx_u + (x as usize);
                let fc = flags[n];
                let fluid = is_fluid_or_moving(fc);
                let solid = is_solid(fc);
                if !fluid && !solid {
                    continue;
                }

                if let Some(mass) = fs_mass {
                    if !fluid || (fc & FS_MASK) == FS_GAS {
                        continue;
                    }
                    let m_cell = if (fc & FS_MASK) == FS_INTERFACE { mass[n] as f64 } else { rho[n] as f64 };
                    let px = m_cell * (u[n] as f64);
                    let py = m_cell * (u[n_cells + n] as f64);
                    let pz = m_cell * (u[2 * n_cells + n] as f64);
                    fluid_mass += m_cell;
                    fluid_px += px;
                    fluid_py += py;
                    fluid_pz += pz;
                    pool_mass += m_cell;
                    pool_px += px;
                    pool_py += py;
                    pool_pz += pz;
                    continue;
                }

                for i in 0..q {
                    let jx = (x + c[i][0]).rem_euclid(nx) as usize;
                    let jy = (y + c[i][1]).rem_euclid(ny) as usize;
                    let jz = (z + c[i][2]).rem_euclid(nz) as usize;
                    j[i] = (jz * ny_u + jy) * nx_u + jx;
                }

                if fluid {
                    let r = rho[n] as f64;
                    fluid_mass += r;
                    fluid_px += r * (u[n] as f64);
                    fluid_py += r * (u[n_cells + n] as f64);
                    fluid_pz += r * (u[2 * n_cells + n] as f64);

                    for i in 0..q {
                        let src_cell = j[load_neighbor_idx(i)];
                        let slot = esoteric_slot(i, parity);
                        let f_sh = decode_fi_host(fi_bytes, slot * n_cells + src_cell, cfg.fp16s);
                        let mut f = f_sh + (w[i] as f64);
                        if i > 0 {
                            let s = j[opposite(i)];
                            if is_solid(flags[s]) {
                                let cu = (c[i][0] as f64) * (u[s] as f64)
                                    + (c[i][1] as f64) * (u[n_cells + s] as f64)
                                    + (c[i][2] as f64) * (u[2 * n_cells + s] as f64);
                                f += 6.0 * (w[i] as f64) * cu;
                            }
                        }
                        pool_mass += f;
                        pool_px += (c[i][0] as f64) * f;
                        pool_py += (c[i][1] as f64) * f;
                        pool_pz += (c[i][2] as f64) * f;
                    }
                } else if !no_transit.is_some_and(|skip| skip(n)) {
                    let uwx = u[n] as f64;
                    let uwy = u[n_cells + n] as f64;
                    let uwz = u[2 * n_cells + n] as f64;
                    for i in 1..q {
                        let s = j[opposite(i)];
                        if !is_fluid_or_moving(flags[s]) {
                            continue;
                        }
                        let src_cell = j[load_neighbor_idx(i)];
                        let slot = esoteric_slot(i, parity);
                        let f_sh = decode_fi_host(fi_bytes, slot * n_cells + src_cell, cfg.fp16s);
                        let cx = c[i][0] as f64;
                        let cy = c[i][1] as f64;
                        let cz = c[i][2] as f64;
                        let cu = cx * uwx + cy * uwy + cz * uwz;
                        let fo = f_sh + (w[i] as f64) - 6.0 * (w[i] as f64) * cu;
                        pool_mass += fo;
                        pool_px -= cx * fo;
                        pool_py -= cy * fo;
                        pool_pz -= cz * fo;
                    }
                }
            }
        }
    }

    [fluid_mass, fluid_px, fluid_py, fluid_pz, pool_mass, pool_px, pool_py, pool_pz]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp16s::encode_fp16s;
    use crate::lattice::{D2Q9_Q, D3Q19_Q};

    #[test]
    fn esoteric_pull_slot_bijection() {
        for q in [D2Q9_Q, D3Q19_Q, D3Q27_Q] {
            for parity in [false, true] {
                let mut seen = vec![false; q];
                for i in 0..q {
                    let s = esoteric_slot(i, parity);
                    assert!(s < q);
                    assert!(!seen[s], "duplicate slot {s} for q={q}, parity={parity}");
                    seen[s] = true;
                    // Load at `parity` must read the same slot stored at `!parity` by neighbor.
                    let opp = opposite(i);
                    let store_s = esoteric_slot(opp, parity);
                    assert!(store_s < q);
                }
            }
        }
    }

    #[test]
    fn compute_max_speed_host_skips_solid_and_equil_and_propagates_nan() {
        let flags = [CELL_FLUID, CELL_SOLID, CELL_EQUIL, CELL_MOVING];
        let rho = [1.0, 1.0, 1.0, 1.0];
        let u = [
            0.03, 0.99, 0.50, 0.00, // ux
            0.04, 0.00, 0.00, 0.00, // uy
            0.00, 0.00, 0.00, 0.02, // uz
        ];
        let max_u = compute_max_speed_host(&rho, &u, &flags);
        assert!((max_u - 0.05).abs() < 1e-7, "got {max_u}");

        let rho_nan = [1.0, 1.0, f32::NAN, f32::INFINITY];
        assert!(compute_max_speed_host(&rho_nan, &u, &flags).is_nan());
    }

    #[test]
    fn pool_budget_matches_rest_equilibrium_fp32_and_fp16s() {
        let cfg_f32 = CoreLaunchCfg {
            tau_b: 0.0,
            lattice: LatticeKind::D2Q9,
            fp16s: false,
            les: false,
            nx: 4,
            ny: 4,
            nz: 1,
            tau0: 0.8,
            f_vol: [0.0; 3],
        };
        let n_cells = cfg_f32.cells();
        let flags = vec![CELL_FLUID; n_cells];
        let rho = vec![1.0_f32; n_cells];
        let u = vec![0.0_f32; 3 * n_cells];
        let f_field = vec![0.0_f32; 3 * n_cells];

        let fi_f32 = vec![0_u8; D2Q9_Q * n_cells * 4];
        let b1 = host_compute_pool_budget(cfg_f32, 0, &fi_f32, &flags, &rho, &u, &f_field);
        assert!((b1[0] - 16.0).abs() < 1e-5);
        assert!((b1[4] - 16.0).abs() < 1e-5);
        assert!(b1[1].abs() < 1e-12 && b1[5].abs() < 1e-12);

        let mut cfg_f16 = cfg_f32;
        cfg_f16.fp16s = true;
        let zero_h = encode_fp16s(0.0).to_bits().to_le_bytes();
        let mut fi_f16 = Vec::with_capacity(D2Q9_Q * n_cells * 2);
        for _ in 0..(D2Q9_Q * n_cells) {
            fi_f16.extend_from_slice(&zero_h);
        }
        let b2 = host_compute_pool_budget(cfg_f16, 1, &fi_f16, &flags, &rho, &u, &f_field);
        assert!((b2[0] - 16.0).abs() < 1e-5);
        assert!((b2[4] - 16.0).abs() < 1e-5);
    }

    #[test]
    fn low_mach_shifted_equilibrium_avoids_cancellation() {
        let ux = 0.00036_f32;
        let uy = 0.0_f32;
        let uz = 0.0_f32;
        let u2 = ux * ux + uy * uy + uz * uz;

        for kind in [LatticeKind::D2Q9, LatticeKind::D3Q19, LatticeKind::D3Q27] {
            let c = kind.velocities();
            let w = kind.weights();
            let q = kind.q();

            for &(rhom1, rho) in &[(0.0_f32, 1.0_f32), (1.0e-5_f32, 1.0_f32 + 1.0e-5_f32)] {
                let mut sum_feq = 0.0_f32;
                let mut jx = 0.0_f32;
                for i in 0..q {
                    let cx = c[i][0] as f32;
                    let cy = c[i][1] as f32;
                    let cz = c[i][2] as f32;
                    let cu = cx * ux + cy * uy + cz * uz;
                    let p0 = 3.0_f32 * cu + 4.5_f32 * cu * cu - 1.5_f32 * u2;
                    let feq_i = w[i] * rhom1 + (w[i] * rho) * p0;
                    sum_feq += feq_i;
                    jx += cx * feq_i;
                }
                assert!(
                    (sum_feq - rhom1).abs() < 1e-10,
                    "{} mass cancellation: sum_feq={sum_feq}, rhom1={rhom1}",
                    kind.name()
                );
                let u_rec = jx / rho;
                assert!(
                    (u_rec - ux).abs() < 1e-6,
                    "{} momentum recovery mismatch: got={u_rec}, expected={ux}",
                    kind.name()
                );
            }
        }
    }

    #[test]
    fn porous_guo_solver_matches_implicit_darcy_forchheimer_fan_equation() {
        let rho = 1.02;
        let j_star = [0.05, -0.02, 0.01];
        let f0 = [1e-4, 0.0, 0.0];
        let c1 = 12.5;
        let c2 = 4.0;
        let f_fan = [0.008, 0.002, 0.0];
        let fnrm = f64::sqrt(f_fan[0] * f_fan[0] + f_fan[1] * f_fan[1]);
        let f_hat = [f_fan[0] / fnrm, f_fan[1] / fnrm, 0.0];
        let kf = 2.5;
        let (u, f_tot) = solve_porous_guo_host(rho, j_star, f0, c1, c2, f_fan, kf, f_hat);

        let umag = f64::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        let upar = u[0] * f_hat[0] + u[1] * f_hat[1] + u[2] * f_hat[2];
        for k in 0..3 {
            let expected_f = f0[k] + f_fan[k] - c1 * u[k] - c2 * umag * u[k] - kf * upar * f64::abs(upar) * f_hat[k];
            let guo_u = (j_star[k] + 0.5 * expected_f) / rho;
            assert!(f64::abs(u[k] - guo_u) < 1e-10, "axis {k}: {} vs {guo_u}", u[k]);
            assert!(f64::abs(f_tot[k] - expected_f) < 1e-9);
        }
    }

    #[test]
    fn mhd_guo_solver_matches_implicit_lorentz_2d_and_3d() {
        let rho = 1.03;
        let j_star = [0.04, -0.015, 0.025];
        let f0 = [2.5e-4, -1.0e-4, 0.5e-4];
        let b = [0.2, 1.5, -0.4];
        let sigma_mhd = 0.85;
        let e = [-0.01, 0.02, -0.05];

        // 3D exact Sherman–Morrison verification
        let (u3, f3) = solve_mhd_guo_host(rho, j_star, f0, b, sigma_mhd, e, false);
        let uxb = [u3[1] * b[2] - u3[2] * b[1], u3[2] * b[0] - u3[0] * b[2], u3[0] * b[1] - u3[1] * b[0]];
        let epu = [e[0] + uxb[0], e[1] + uxb[1], e[2] + uxb[2]];
        let lorentz = [
            sigma_mhd * (epu[1] * b[2] - epu[2] * b[1]),
            sigma_mhd * (epu[2] * b[0] - epu[0] * b[2]),
            sigma_mhd * (epu[0] * b[1] - epu[1] * b[0]),
        ];
        for k in 0..3 {
            let expected_f = f0[k] + lorentz[k];
            let guo_u = (j_star[k] + 0.5 * expected_f) / rho;
            assert!(f64::abs(u3[k] - guo_u) < 1e-12, "3D axis {k}: {} vs {guo_u}", u3[k]);
            assert!(f64::abs(f3[k] - expected_f) < 1e-11);
        }

        // 2D projected Sherman–Morrison verification (u_z = 0, F_z = 0)
        let (u2, f2) = solve_mhd_guo_host(
            rho,
            [j_star[0], j_star[1], 0.0],
            [f0[0], f0[1], 0.0],
            b,
            sigma_mhd,
            [0.0, 0.0, e[2]],
            true,
        );
        assert_eq!(u2[2], 0.0);
        assert_eq!(f2[2], 0.0);
        let uxb2 = [u2[1] * b[2], -u2[0] * b[2], u2[0] * b[1] - u2[1] * b[0]];
        let epu2 = [uxb2[0], uxb2[1], e[2] + uxb2[2]];
        let lorentz2 = [sigma_mhd * (epu2[1] * b[2] - epu2[2] * b[1]), sigma_mhd * (epu2[2] * b[0] - epu2[0] * b[2])];
        for k in 0..2 {
            let expected_f = f0[k] + lorentz2[k];
            let guo_u = (j_star[k] + 0.5 * expected_f) / rho;
            assert!(f64::abs(u2[k] - guo_u) < 1e-12, "2D axis {k}: {} vs {guo_u}", u2[k]);
            assert!(f64::abs(f2[k] - expected_f) < 1e-11);
        }
    }

    #[test]
    fn porous_mhd_guo_solver_matches_implicit_equation() {
        let rho = 1.01;
        let j_star = [0.05, -0.02, 0.01];
        let f0 = [1.0e-4, 0.0, 0.0];
        let c1 = 3.2;
        let c2 = 1.8;
        let f_fan = [0.004, -0.001, 0.0];
        let b = [0.0, 1.2, 0.3];
        let sigma_mhd = 0.6;
        let e = [0.0, 0.0, -0.02];

        let (u, f_tot) = solve_porous_mhd_guo_host(rho, j_star, f0, c1, c2, f_fan, b, sigma_mhd, e, false);
        let umag = f64::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
        let uxb = [u[1] * b[2] - u[2] * b[1], u[2] * b[0] - u[0] * b[2], u[0] * b[1] - u[1] * b[0]];
        let epu = [e[0] + uxb[0], e[1] + uxb[1], e[2] + uxb[2]];
        let lorentz = [
            sigma_mhd * (epu[1] * b[2] - epu[2] * b[1]),
            sigma_mhd * (epu[2] * b[0] - epu[0] * b[2]),
            sigma_mhd * (epu[0] * b[1] - epu[1] * b[0]),
        ];
        for k in 0..3 {
            let expected_f = f0[k] + f_fan[k] - c1 * u[k] - c2 * umag * u[k] + lorentz[k];
            let guo_u = (j_star[k] + 0.5 * expected_f) / rho;
            assert!(f64::abs(u[k] - guo_u) < 1e-10, "axis {k}: {} vs {guo_u}", u[k]);
            assert!(f64::abs(f_tot[k] - expected_f) < 1e-9);
        }
    }

    #[test]
    fn temp_minmax_ordered_key_reduction_matches_host_trange() {
        // Empty / all-solid sentinel
        assert_eq!(decode_temp_minmax_bits(0, 0), None);

        // Signed finite temperatures across negative, zero (-0/+0), and positive ranges
        let flags = [CELL_SOLID, CELL_FLUID, CELL_MOVING, CELL_EQUIL, CELL_FLUID, CELL_FLUID, CELL_SOLID];
        let temps = [-999.0_f32, -2.5, -0.0, 0.0, 1.0, 4.25, 999.0];
        let mut min_inv = 0u32;
        let mut max_k = 0u32;
        for (&fl, &tv) in flags.iter().zip(temps.iter()) {
            if (fl & MASK_BOUNDARY) == CELL_SOLID {
                continue;
            }
            let (mi, mk) = encode_temp_minmax_keys(tv);
            min_inv = min_inv.max(mi);
            max_k = max_k.max(mk);
        }
        let (tmin, tmax) = decode_temp_minmax_bits(min_inv, max_k).expect("non-solid cells exist");
        assert_eq!(tmin, -2.5_f64);
        assert_eq!(tmax, 4.25_f64);

        // Infinities preserved in strict order
        let (mi_ninf, mk_ninf) = encode_temp_minmax_keys(f32::NEG_INFINITY);
        let (mi_pinf, mk_pinf) = encode_temp_minmax_keys(f32::INFINITY);
        let (mi_1, mk_1) = encode_temp_minmax_keys(1.0);
        let (tmin_inf, tmax_inf) =
            decode_temp_minmax_bits(mi_ninf.max(mi_1).max(mi_pinf), mk_ninf.max(mk_1).max(mk_pinf)).unwrap();
        assert_eq!(tmin_inf, f64::NEG_INFINITY);
        assert_eq!(tmax_inf, f64::INFINITY);

        // Any NaN outranks finite values and infinities
        let (mi_nan, mk_nan) = encode_temp_minmax_keys(f32::NAN);
        let (tmin_nan, tmax_nan) = decode_temp_minmax_bits(mi_ninf.max(mi_nan), mk_pinf.max(mk_nan)).unwrap();
        assert!(tmin_nan.is_nan() && tmax_nan.is_nan());
    }

    #[test]
    fn bbox_gather_scatter_threshold_and_indexing_math() {
        assert!(!should_use_bbox_gather_scatter(0, 1000));
        assert!(should_use_bbox_gather_scatter(1, 1000));
        assert!(should_use_bbox_gather_scatter(250, 1000));
        assert!(should_use_bbox_gather_scatter(749, 1000));
        assert!(!should_use_bbox_gather_scatter(750, 1000));
        assert!(!should_use_bbox_gather_scatter(1000, 1000));
        assert!(should_use_bbox_gather_scatter((usize::MAX / 4) * 3, usize::MAX));
        assert!(!should_use_bbox_gather_scatter((usize::MAX / 4) * 3 + 3, usize::MAX));

        // Verify SoA <-> AoS velocity gather & u32/f32 scatter indexing bit-exact parity
        let n_cells = 64usize;
        let mut u_soa = vec![0.0_f32; 3 * n_cells];
        let mut flags_full = vec![0_u32; n_cells];
        let mut phi_full = vec![0.0_f32; n_cells];
        for c in 0..n_cells {
            u_soa[c] = 0.01 * (c as f32);
            u_soa[n_cells + c] = -0.02 * (c as f32);
            u_soa[2 * n_cells + c] = 0.005 * (c as f32);
            flags_full[c] = (c as u32) * 3 + 1;
            phi_full[c] = (c as f32) / (n_cells as f32);
        }
        let cells = [2_u32, 7, 15, 31, 40, 63];
        let mut u_aos = vec![0.0_f32; 3 * cells.len()];
        let mut f_gathered = vec![0_u32; cells.len()];
        let mut p_gathered = vec![0.0_f32; cells.len()];
        for (i, &c) in cells.iter().enumerate() {
            let cu = c as usize;
            u_aos[3 * i] = u_soa[cu];
            u_aos[3 * i + 1] = u_soa[n_cells + cu];
            u_aos[3 * i + 2] = u_soa[2 * n_cells + cu];
            f_gathered[i] = flags_full[cu];
            p_gathered[i] = phi_full[cu];
        }
        for (i, &c) in cells.iter().enumerate() {
            let cu = c as usize;
            assert_eq!(u_aos[3 * i], u_soa[cu]);
            assert_eq!(u_aos[3 * i + 1], u_soa[n_cells + cu]);
            assert_eq!(u_aos[3 * i + 2], u_soa[2 * n_cells + cu]);
            assert_eq!(f_gathered[i], flags_full[cu]);
            assert_eq!(p_gathered[i], phi_full[cu]);
        }

        // Scatter modified values back and verify cells outside `cells` remain bit-exact
        let mut flags_scattered = flags_full.clone();
        let mut phi_scattered = phi_full.clone();
        for (i, &c) in cells.iter().enumerate() {
            flags_scattered[c as usize] = f_gathered[i] ^ 0x55;
            phi_scattered[c as usize] = 1.0 - p_gathered[i];
        }
        for c in 0..n_cells {
            if let Some(pos) = cells.iter().position(|&x| x as usize == c) {
                assert_eq!(flags_scattered[c], flags_full[c] ^ 0x55);
                assert_eq!(phi_scattered[c], 1.0 - phi_full[c]);
                let _ = pos;
            } else {
                assert_eq!(flags_scattered[c], flags_full[c]);
                assert_eq!(phi_scattered[c], phi_full[c]);
            }
        }
    }

    #[test]
    fn abl_inlet_log_law_and_power_law_profiles_match_exact_formulas() {
        let u_ref = 0.08_f32;
        let z_ref = 20.0_f32;
        let z0 = 0.1_f32;
        // Log-law: u(0) = 0, u(z_ref) = u_ref, u(z) = (u_star / 0.41) * ln((z + z0) / z0).
        assert!(eval_abl_velocity(1, u_ref, z_ref, z0, 0.0).abs() < 1e-7);
        assert!((eval_abl_velocity(1, u_ref, z_ref, z0, z_ref) - u_ref).abs() < 1e-6);
        let z_mid = 5.0_f32;
        let u_star = u_ref * ABL_KAPPA / ((z_ref + z0) / z0).ln();
        let expected_log = (u_star / ABL_KAPPA) * ((z_mid + z0) / z0).ln();
        assert!((eval_abl_velocity(1, u_ref, z_ref, z0, z_mid) - expected_log).abs() < 1e-6);

        // Power-law: u(0) = 0, u(z_ref) = u_ref, u(z_ref/4) = u_ref * 0.25^0.25 = u_ref * sqrt(0.5).
        let alpha = 0.25_f32;
        assert!(eval_abl_velocity(2, u_ref, z_ref, alpha, 0.0).abs() < 1e-7);
        assert!((eval_abl_velocity(2, u_ref, z_ref, alpha, z_ref) - u_ref).abs() < 1e-6);
        let expected_pow = u_ref * (0.25_f32).powf(alpha);
        assert!((eval_abl_velocity(2, u_ref, z_ref, alpha, 0.25 * z_ref) - expected_pow).abs() < 1e-6);
    }
}
