//! CubeCL thermal advection-diffusion LBM kernels (`D2Q5` and `D3Q7`) using
//! in-place Esoteric Pull streaming, `FP32` shifted populations (`\tilde{g}_i = g_i - w_i^T`),
//! Protocol v2/v3 factor-of-2 diffusivity (`\tau_T = 2\,\alpha_{\text{arg}} + 1/2`), fixed-temperature
//! `CELL_TEMP_FIXED` Dirichlet resets, and moving-wall adiabatic bounce-back (thermal analogue of the Ladd 1994 moving-wall correction).
//!
//! Buffer layout on GPU (`N = nx * ny * nz`, linear cell index `n = (z * ny + y) * nx + x`):
//! - `gi`: `Q_T * N` `f32` shifted thermal populations (`\tilde{g}_i = g_i - w_i^T`), SoA
//!   `slot * N + n`, with Esoteric Pull parity `t & 1` (`Q_T = 5` for D2Q5, `Q_T = 7` for D3Q7).
//! - `flags`: `N` `u32` cell bitmasks (`CELL_FLUID`, `CELL_SOLID`, `CELL_EQUIL`, `CELL_MOVING` and the
//!   `CELL_TEMP_FIXED` bit; see `crate::flags`).
//! - `t_buf`: `N` `f32` temperature field (reference `T_0 = 1.0`, `T = 1 + \sum \tilde{g}_i`).
//!   `CELL_TEMP_FIXED` and `CELL_EQUIL` cells hold prescribed target temperatures.
//! - `t_frozen`: `N` `f32` snapshot temperature field used by the thermal moving-wall
//!   bounce-back (`T_w(n) (\mathbf{c}_i^T \cdot \mathbf{u}_w(s))`) so non-uniform wall temperatures
//!   stay fixed across each moving-object re-voxelization block.
//! - `u`: `3 * N` `f32` SoA hydrodynamic velocity field (Guo-corrected at fluid cells, wall
//!   velocity `u_w` at `CELL_SOLID` cells, prescribed velocity at `CELL_EQUIL` cells).
//!
//! References:
//! - T. Krüger, H. Kusumaatmaja, A. Kuzmin, O. Shardt, G. Silva, E. M. Viggen,
//!   "The Lattice Boltzmann Method: Principles and Practice," Springer, 2017 (Ch. 8).
//! - A. J. C. Ladd, "Numerical simulations of particulate suspensions via a discretized Boltzmann
//!   equation. Part 1," J. Fluid Mech. 271, 285-309, 1994 (moving-wall bounce-back).
//! - Z. Guo, C. Zheng, B. Shi, "Discrete lattice effects on the forcing term in the lattice
//!   Boltzmann method," Phys. Rev. E 65, 046308, 2002.
//! - M. Lehmann, "Esoteric Pull and Esoteric Push: Two Simple In-Place Streaming Schemes for the
//!   Lattice Boltzmann Method on GPUs," Computation 10(6), 92, 2022.
//! - OpenMultiPhysics `lbm/PROTOCOL.md` (factor-of-2 diffusivity convention and thermal
//!   boundary conventions).

use cubecl::prelude::*;
use cubecl::server::Handle;
use half::f16;

use crate::flags::{CELL_FLUID, MASK_BOUNDARY, CELL_EQUIL, CELL_MOVING, CELL_SOLID, CELL_TEMP_FIXED};
use crate::gpu::staging::HostStaging;
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, LATTICE_D2Q9, MhdCfg, RheologyCfg, box_dispatch, calc_feq_shifted,
    decode_ddf_elem, encode_ddf_elem, esoteric_slot, lattice_cx, lattice_cy, lattice_cz,
    lattice_neighbor_indices, lattice_q, lattice_w, launch_collide_and_stream_ext,
    launch_macroscopic_update_ext, launch_seed_equilibrium, load_neighbor_idx, solve_mhd_guo,
    solve_porous_mhd_guo, store_neighbor_idx,
};
use crate::kernels::les;
use crate::lattice::{
    D2Q5_C, D2Q5_Q, D2Q5_W, D3Q7_C, D3Q7_Q, D3Q7_W, LatticeKind, ThermalLatticeKind, opposite,
};

pub const THERMAL_D2Q5: u32 = 0;
pub const THERMAL_D3Q7: u32 = 1;

pub(crate) const THERMAL_CELL_WORKGROUP: u32 = 128;
pub(crate) const THERMAL_CELL_MAX_GROUPS: u32 = 32768;

/// Launch configuration for thermal advection-diffusion LBM kernels (`D2Q5` / `D3Q7`).
#[derive(Clone, Copy, Debug)]
pub struct ThermalLaunchCfg {
    pub lattice: ThermalLatticeKind,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    /// Protocol v2/v3 diffusivity parameter (`\alpha_{\text{lat}} = \alpha_{\text{arg}} / 2`,
    /// giving `\tau_T = 2\,\alpha_{\text{arg}} + 0.5`).
    pub alpha_arg: f32,
}

impl ThermalLaunchCfg {
    /// Derives the matching `D2Q5` / `D3Q7` thermal config from a hydrodynamic `CoreLaunchCfg`.
    #[inline]
    pub const fn from_core(core: CoreLaunchCfg, alpha_arg: f32) -> Self {
        Self {
            lattice: core.lattice.thermal_counterpart(),
            nx: core.nx,
            ny: core.ny,
            nz: core.nz,
            alpha_arg,
        }
    }

    /// Total number of lattice cells `nx * ny * nz`.
    #[inline]
    pub const fn cells(&self) -> usize {
        (self.nx as usize) * (self.ny as usize) * (self.nz as usize)
    }

    /// Number of discrete thermal velocities (`5` for `D2Q5`, `7` for `D3Q7`).
    #[inline]
    pub const fn q(&self) -> usize {
        self.lattice.q()
    }

    /// Thermal BGK relaxation time `\tau_T = 2 * alpha_arg + 0.5`.
    #[inline]
    pub fn tau_t(&self) -> f32 {
        2.0_f32 * self.alpha_arg + 0.5_f32
    }

    /// Thermal BGK relaxation rate `\omega_T = 1 / \tau_T`.
    #[inline]
    pub fn omega_t(&self) -> f32 {
        1.0_f32 / self.tau_t()
    }

    #[inline]
    pub(crate) const fn lattice_code(&self) -> u32 {
        thermal_to_code(self.lattice)
    }
}

/// Summary scalars extracted from `t_buf` over active cells on the host (`HEAT`, `BUDGET`, `TRANGE`).
#[derive(Clone, Copy, Debug)]
pub struct ThermalStats {
    /// Excess thermal energy `\sum (T - 1)` over fluid + fixed-T fluid cells (`!CELL_SOLID && !CELL_EQUIL`).
    pub heat_excess: f64,
    /// Total fluid temperature sum `\sum T` over `!CELL_SOLID && !CELL_EQUIL`.
    pub total_temp: f64,
    /// Minimum temperature over all non-solid cells (`!CELL_SOLID`).
    pub t_min: f32,
    /// Maximum temperature over all non-solid cells (`!CELL_SOLID`).
    pub t_max: f32,
    /// True if at least one non-solid cell exists (and all inspected values were finite).
    pub any_valid: bool,
}

#[inline]
pub const fn thermal_to_code(kind: ThermalLatticeKind) -> u32 {
    match kind {
        ThermalLatticeKind::D2Q5 => THERMAL_D2Q5,
        ThermalLatticeKind::D3Q7 => THERMAL_D3Q7,
    }
}

#[inline]
pub const fn thermal_q(code: u32) -> usize {
    match code {
        THERMAL_D2Q5 => D2Q5_Q,
        THERMAL_D3Q7 => D3Q7_Q,
        _ => panic!("invalid thermal lattice code"),
    }
}

#[inline]
pub const fn thermal_cx(code: u32, i: usize) -> i32 {
    match code {
        THERMAL_D2Q5 => D2Q5_C[i][0],
        THERMAL_D3Q7 => D3Q7_C[i][0],
        _ => panic!("invalid thermal lattice code"),
    }
}

#[inline]
pub const fn thermal_cy(code: u32, i: usize) -> i32 {
    match code {
        THERMAL_D2Q5 => D2Q5_C[i][1],
        THERMAL_D3Q7 => D3Q7_C[i][1],
        _ => panic!("invalid thermal lattice code"),
    }
}

#[inline]
pub const fn thermal_cz(code: u32, i: usize) -> i32 {
    match code {
        THERMAL_D2Q5 => D2Q5_C[i][2],
        THERMAL_D3Q7 => D3Q7_C[i][2],
        _ => panic!("invalid thermal lattice code"),
    }
}

#[inline]
pub const fn thermal_w(code: u32, i: usize) -> f32 {
    match code {
        THERMAL_D2Q5 => D2Q5_W[i],
        THERMAL_D3Q7 => D3Q7_W[i],
        _ => panic!("invalid thermal lattice code"),
    }
}

#[inline]
pub(crate) fn thermal_cell_dispatch(cfg: ThermalLaunchCfg) -> (CubeCount, CubeDim) {
    box_dispatch(InteriorBox::full(cfg.nx, cfg.ny, cfg.nz))
}

#[inline]
pub(crate) fn thermal_list_dispatch(n_cells: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_cells
        .div_ceil(THERMAL_CELL_WORKGROUP)
        .clamp(1, THERMAL_CELL_MAX_GROUPS);
    (
        CubeCount::Static(n_groups, 1, 1),
        CubeDim::new_1d(THERMAL_CELL_WORKGROUP),
    )
}

#[cube]
pub(crate) fn thermal_neighbor_indices(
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

    let q = comptime!(thermal_q(lattice));
    let mut j = Sequence::<usize>::new();
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(thermal_cx(lattice, i));
        let cy = comptime!(thermal_cy(lattice, i));
        let cz = comptime!(thermal_cz(lattice, i));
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
pub(crate) fn thermal_neighbor_indices_linear(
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
    thermal_neighbor_indices(x, y, z, nx, ny, nz, lattice)
}

/// Cancellation-free shifted quadratic thermal equilibrium for excess temperature `\theta = T - 1`:
/// - rest (`i == 0`): `\tilde{g}_0^{eq} = \theta (w_0^T - |\mathbf{u}|^2)`
/// - non-rest (`i > 0`): `\tilde{g}_i^{eq} = w_i^T \theta (1 + 2 (\mathbf{c}_i^T \cdot \mathbf{u}))^2`
///
/// Transporting excess temperature `\theta = T - 1` eliminates spurious `O(\nabla \cdot \mathbf{u})`
/// compression heating in weakly compressible flows, and the quadratic term eliminates the
/// `-u_\alpha^2` diffusivity defect while keeping weights non-negative up to `|\mathbf{u}| \le 0.5`.
#[cube]
pub(crate) fn calc_geq_shifted(
    tm1: f32,
    ux: f32,
    uy: f32,
    uz: f32,
    #[comptime] i: usize,
    #[comptime] lattice: u32,
    #[comptime] w: f32,
    #[comptime] cx: f32,
    #[comptime] cy: f32,
    #[comptime] cz: f32,
) -> f32 {
    if comptime!(i == 0) {
        let u2 = if comptime!(lattice == THERMAL_D3Q7) {
            ux * ux + uy * uy + uz * uz
        } else {
            ux * ux + uy * uy
        };
        tm1 * (w - u2)
    } else {
        let cu = cx * ux + cy * uy + cz * uz;
        let q = 1.0_f32 + 2.0_f32 * cu;
        (w * tm1) * (q * q)
    }
}

/// Initializes all cells at `t = 0` outgoing thermal Esoteric Pull slots (`store_g(..., 0)`)
/// with shifted equilibrium `\tilde{g}_i^{eq}(T[n], u[n])`.
#[cube(launch_unchecked)]
pub fn thermal_init_equil_kernel(
    gi: &mut [f32],
    t_buf: &[f32],
    u: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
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
    let nz_u = nz as usize;
    let n_cells = nx_u * ny_u * nz_u;
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let j = thermal_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let temp = t_buf[n];
    let tm1 = temp - 1.0_f32;
    let ux = u[n];
    let uy = u[n_cells + n];
    let uz = u[2usize * n_cells + n];

    let q = comptime!(thermal_q(lattice));
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(thermal_cx(lattice, i) as f32);
        let cy = comptime!(thermal_cy(lattice, i) as f32);
        let cz = comptime!(thermal_cz(lattice, i) as f32);
        let w = comptime!(thermal_w(lattice, i));
        let geq_i = calc_geq_shifted(tm1, ux, uy, uz, i, lattice, w, cx, cy, cz);
        let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, false));
        gi[dst_cell + slot * n_cells] = geq_i;
    }
}

/// Writes `\tilde{g}_i^{eq}(T[n], u[n])` via `store_g(n, geq, t)` for `CELL_EQUIL` and `CELL_TEMP_FIXED`
/// cells (excluding `CELL_SOLID`) so neighbors pulling at step `t` see updated prescribed temperatures.
#[cube(launch_unchecked)]
pub fn thermal_apply_boundary_equil_kernel(
    gi: &mut [f32],
    flags: &[u32],
    t_buf: &[f32],
    u: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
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
    let nz_u = nz as usize;
    let n_cells = nx_u * ny_u * nz_u;
    let n = (z as usize * ny_u + y as usize) * nx_u + x as usize;

    let flag = flags[n];
    let bo = flag & comptime!(MASK_BOUNDARY);
    if bo == comptime!(CELL_SOLID) {
        terminate!();
    }
    let is_fixed_t = (flag & comptime!(CELL_TEMP_FIXED)) != 0u32;
    if bo != comptime!(CELL_EQUIL) && !is_fixed_t {
        terminate!();
    }

    let j = thermal_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let temp = t_buf[n];
    let tm1 = temp - 1.0_f32;
    let ux = u[n];
    let uy = u[n_cells + n];
    let uz = u[2usize * n_cells + n];

    let q = comptime!(thermal_q(lattice));
    #[unroll]
    for i in 0usize..q {
        let cx = comptime!(thermal_cx(lattice, i) as f32);
        let cy = comptime!(thermal_cy(lattice, i) as f32);
        let cz = comptime!(thermal_cz(lattice, i) as f32);
        let w = comptime!(thermal_w(lattice, i));
        let geq_i = calc_geq_shifted(tm1, ux, uy, uz, i, lattice, w, cx, cy, cz);
        let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity));
        gi[dst_cell + slot * n_cells] = geq_i;
    }
}

/// Local Discrete Maximum Principle (DMP) limiter for high-Peclet 3D LES (`om_t > 1.0`):
/// keeps every post-collision effective population temperature inside
/// `[min_j theta_j^{in}, max_j theta_j^{in}]` while conserving `\sum g_i = tm1`.
#[cube]
fn dmp_limit_omega_t(
    om_t_in: f32,
    tm1: f32,
    ux: f32,
    uy: f32,
    uz: f32,
    g_in: &Sequence<f32>,
    #[comptime] tlattice: u32,
) -> f32 {
    let qt = comptime!(thermal_q(tlattice));
    let mut om_t = om_t_in;
    if om_t > 1.0_f32 {
        let u2_t = if comptime!(tlattice == THERMAL_D3Q7) {
            ux * ux + uy * uy + uz * uz
        } else {
            ux * ux + uy * uy
        };
        let mut th_in = Sequence::<f32>::new();
        let mut th_min = 0.0_f32;
        let mut th_max = 0.0_f32;
        #[unroll]
        for i in 0usize..qt {
            let w = comptime!(thermal_w(tlattice, i));
            let p_i = if comptime!(i == 0) {
                w - u2_t
            } else {
                let cx = comptime!(thermal_cx(tlattice, i) as f32);
                let cy = comptime!(thermal_cy(tlattice, i) as f32);
                let cz = comptime!(thermal_cz(tlattice, i) as f32);
                let q_u = 1.0_f32 + 2.0_f32 * (cx * ux + cy * uy + cz * uz);
                w * (q_u * q_u)
            };
            let gi_val = *Sequence::<f32>::index(g_in, i);
            let ti = if p_i > 1.0e-6_f32 {
                gi_val / p_i
            } else {
                om_t = 1.0_f32;
                tm1
            };
            if comptime!(i == 0) {
                th_min = ti;
                th_max = ti;
            } else {
                if ti < th_min {
                    th_min = ti;
                }
                if ti > th_max {
                    th_max = ti;
                }
            }
            th_in.push(ti);
        }
        if om_t > 1.0_f32 {
            #[unroll]
            for i in 0usize..qt {
                let ti = *Sequence::<f32>::index(&th_in, i);
                let d = ti - tm1;
                if d > 1.0e-12_f32 {
                    let cap = (ti - th_min) / d;
                    if cap < om_t {
                        om_t = cap;
                    }
                } else if d < -1.0e-12_f32 {
                    let cap = (th_max - ti) / (-d);
                    if cap < om_t {
                        om_t = cap;
                    }
                }
            }
            if om_t < 1.0_f32 {
                om_t = 1.0_f32;
            }
        }
    }
    om_t
}

/// Computes frozen effective thermal collision frequency `\omega_{T,\text{eff}} = 1 / \tau_{T,\text{eff}}`
/// per cell from the steady hydrodynamic populations `fi` (using `rho` and Guo-corrected `u`, so
/// `F_{\text{tot}} = 2 (\rho \mathbf{u} - \mathbf{j}^*)` automatically includes Boussinesq + porous forces).
#[cube(launch_unchecked)]
pub fn compute_frozen_omega_t_kernel<F: Float>(
    fi: &[F],
    flags: &[u32],
    rho_buf: &[f32],
    u: &[f32],
    omega_t_out: &mut [f32],
    tau0: f32,
    tau_t0: f32,
    rheo_nu0: f32,
    rheo_nu_inf: f32,
    rheo_lambda: f32,
    rheo_n: f32,
    rheo_a: f32,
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
    #[comptime] les_on: bool,
    #[comptime] non_newtonian: bool,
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

    let bo = flags[n] & comptime!(MASK_BOUNDARY);
    if bo == comptime!(CELL_SOLID) || bo == comptime!(CELL_EQUIL) {
        omega_t_out[n] = 1.0_f32 / tau_t0;
        terminate!();
    }

    if comptime!(!les_on) {
        omega_t_out[n] = 1.0_f32 / tau_t0;
        terminate!();
    }

    let hj = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let mut sum_f = 0.0_f32;
    let mut jx_star = 0.0_f32;
    let mut jy_star = 0.0_f32;
    let mut jz_star = 0.0_f32;
    let mut f_in = Sequence::<f32>::new();

    #[unroll]
    for i in 0usize..q {
        let src_cell = *Sequence::<usize>::index(&hj, comptime!(load_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity));
        let mut fi_val = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells], fp16s);
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        if comptime!(i > 0) {
            if bo == comptime!(CELL_MOVING) {
                let nb_opp = *Sequence::<usize>::index(&hj, comptime!(opposite(i)));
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
    let ux = u[n];
    let uy = u[n_cells + n];
    let uz = u[2usize * n_cells + n];
    let _r_buf = rho_buf[n];
    let fx_tot = 2.0_f32 * (rho * ux - jx_star);
    let fy_tot = 2.0_f32 * (rho * uy - jy_star);
    let fz_tot = 2.0_f32 * (rho * uz - jz_star);
    let u2 = ux * ux + uy * uy + uz * uz;

    let mut pi_xx = 0.0_f32;
    let mut pi_yy = 0.0_f32;
    let mut pi_zz = 0.0_f32;
    let mut pi_xy = 0.0_f32;
    let mut pi_xz = 0.0_f32;
    let mut pi_yz = 0.0_f32;
    #[unroll]
    for i in 0usize..q {
        let fi_val = *Sequence::<f32>::index(&f_in, i);
        let cx = comptime!(lattice_cx(lattice, i) as f32);
        let cy = comptime!(lattice_cy(lattice, i) as f32);
        let cz = comptime!(lattice_cz(lattice, i) as f32);
        let w = comptime!(lattice_w(lattice, i));
        let feq_i = calc_feq_shifted(sum_f, rho, ux, uy, uz, u2, w, cx, cy, cz);
        let fneq = fi_val - feq_i;
        pi_xx += comptime!((lattice_cx(lattice, i) * lattice_cx(lattice, i)) as f32) * fneq;
        pi_yy += comptime!((lattice_cy(lattice, i) * lattice_cy(lattice, i)) as f32) * fneq;
        pi_zz += comptime!((lattice_cz(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
        pi_xy += comptime!((lattice_cx(lattice, i) * lattice_cy(lattice, i)) as f32) * fneq;
        pi_xz += comptime!((lattice_cx(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
        pi_yz += comptime!((lattice_cy(lattice, i) * lattice_cz(lattice, i)) as f32) * fneq;
    }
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
        les::tau_carreau_yasuda(
            rheo_nu0,
            rheo_nu_inf,
            rheo_lambda,
            rheo_n,
            rheo_a,
            rho,
            pi_norm,
        )
    } else {
        tau0
    };
    let tau_eff = les::tau_smagorinsky(tau_mol, rho, pi_norm).clamp(0.51_f32, 5.0_f32);
    let tau_t_eff = tau_t0 + comptime!(les::SMAGORINSKY_TAU_T_SCALE) * (tau_eff - tau_mol);
    omega_t_out[n] = 1.0_f32 / tau_t_eff;
}

/// Combined single-pass thermal Esoteric Pull streaming + BGK-SRT collision + `CELL_TEMP_FIXED` Dirichlet
/// reset + `CELL_EQUIL` scatter + thermal moving-wall bounce-back (`T_frozen[n] (c_T · u_w)`),
/// with optional per-cell frozen LES collision frequency (`omega_t_buf`) and DMP limiting.
#[cube(launch_unchecked)]
pub fn thermal_collide_and_stream_kernel(
    gi: &mut [f32],
    flags: &[u32],
    t_buf: &[f32],
    t_frozen: &[f32],
    u: &[f32],
    omega_t_buf: &[f32],
    omega_t: f32,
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
    #[comptime] parity: bool,
    #[comptime] use_omega_t_buf: bool,
    #[comptime] les_dmp: bool,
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

    let j = thermal_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(thermal_q(lattice));
    let next_parity = comptime!(!parity);

    if bo == comptime!(CELL_EQUIL) {
        let temp = t_buf[n];
        let tm1 = temp - 1.0_f32;
        let ux = u[n];
        let uy = u[n_cells + n];
        let uz = u[2usize * n_cells + n];

        #[unroll]
        for i in 0usize..q {
            let cx = comptime!(thermal_cx(lattice, i) as f32);
            let cy = comptime!(thermal_cy(lattice, i) as f32);
            let cz = comptime!(thermal_cz(lattice, i) as f32);
            let w = comptime!(thermal_w(lattice, i));
            let geq_i = calc_geq_shifted(tm1, ux, uy, uz, i, lattice, w, cx, cy, cz);
            let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, next_parity));
            gi[dst_cell + slot * n_cells] = geq_i;
        }
    } else {
        let mut g_in = Sequence::<f32>::new();
        let mut sum_g = 0.0_f32;

        #[unroll]
        for i in 0usize..q {
            let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            let mut gi_val = gi[src_cell + slot * n_cells];

            if comptime!(i > 0) {
                if bo == comptime!(CELL_MOVING) {
                    let nb_opp = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                    if (flags[nb_opp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                        // Thermal moving-wall bounce-back in excess-temperature form (Ladd 1994): 2 * w_T / c_{s,T}^2 = 1.0 exact.
                        let cx = comptime!(thermal_cx(lattice, i) as f32);
                        let cy = comptime!(thermal_cy(lattice, i) as f32);
                        let cz = comptime!(thermal_cz(lattice, i) as f32);
                        let uwx = u[nb_opp];
                        let uwy = u[n_cells + nb_opp];
                        let uwz = u[2usize * n_cells + nb_opp];
                        let tw_m1 = t_frozen[n] - 1.0_f32;
                        gi_val += tw_m1 * (cx * uwx + cy * uwy + cz * uwz);
                    }
                }
            }

            g_in.push(gi_val);
            sum_g += gi_val;
        }

        let ux = u[n];
        let uy = u[n_cells + n];
        let uz = u[2usize * n_cells + n];

        if (flag & comptime!(CELL_TEMP_FIXED)) != 0u32 {
            // Fixed-temperature Dirichlet cell (`CELL_TEMP_FIXED` shell or wall layer): reset post-collision
            // outgoing populations to equilibrium at `t_buf[n]`.
            let t_target = t_buf[n];
            let tm1_target = t_target - 1.0_f32;
            #[unroll]
            for i in 0usize..q {
                let cx = comptime!(thermal_cx(lattice, i) as f32);
                let cy = comptime!(thermal_cy(lattice, i) as f32);
                let cz = comptime!(thermal_cz(lattice, i) as f32);
                let w = comptime!(thermal_w(lattice, i));
                let geq_i = calc_geq_shifted(tm1_target, ux, uy, uz, i, lattice, w, cx, cy, cz);
                let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, next_parity));
                gi[dst_cell + slot * n_cells] = geq_i;
            }
        } else {
            let tm1 = sum_g;
            let mut om_t = if comptime!(use_omega_t_buf) {
                omega_t_buf[n]
            } else {
                omega_t
            };
            if comptime!(les_dmp) {
                om_t = dmp_limit_omega_t(om_t, tm1, ux, uy, uz, &g_in, lattice);
            }
            #[unroll]
            for i in 0usize..q {
                let gi_val = *Sequence::<f32>::index(&g_in, i);
                let cx = comptime!(thermal_cx(lattice, i) as f32);
                let cy = comptime!(thermal_cy(lattice, i) as f32);
                let cz = comptime!(thermal_cz(lattice, i) as f32);
                let w = comptime!(thermal_w(lattice, i));
                let geq_i = calc_geq_shifted(tm1, ux, uy, uz, i, lattice, w, cx, cy, cz);
                let g_out_i = gi_val - om_t * (gi_val - geq_i);
                let dst_cell = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, next_parity));
                gi[dst_cell + slot * n_cells] = g_out_i;
            }
        }
    }
}

/// Recomputes macroscopic temperature `t_buf[n] = 1 + \sum \tilde{g}_i` at step `t` for free
/// fluid cells (`CELL_FLUID` / `CELL_MOVING` without `CELL_TEMP_FIXED`), preserving `CELL_SOLID`, `CELL_EQUIL`, and
/// fixed-temperature `CELL_TEMP_FIXED` entries.
#[cube(launch_unchecked)]
pub fn thermal_update_t_kernel(
    gi: &[f32],
    flags: &[u32],
    t_buf: &mut [f32],
    t_frozen: &[f32],
    u: &[f32],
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
    #[comptime] parity: bool,
    #[comptime] has_frozen: bool,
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
    if bo == comptime!(CELL_SOLID) || bo == comptime!(CELL_EQUIL) || (flag & comptime!(CELL_TEMP_FIXED)) != 0u32 {
        terminate!();
    }

    let j = thermal_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(thermal_q(lattice));
    let mut sum_g = 0.0_f32;

    #[unroll]
    for i in 0usize..q {
        let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
        let slot = comptime!(esoteric_slot(i, parity));
        let mut gi_val = gi[src_cell + slot * n_cells];

        if comptime!(has_frozen) {
            if comptime!(i > 0) {
                if bo == comptime!(CELL_MOVING) {
                    let nb_opp = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                    if (flags[nb_opp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                        let cx = comptime!(thermal_cx(lattice, i) as f32);
                        let cy = comptime!(thermal_cy(lattice, i) as f32);
                        let cz = comptime!(thermal_cz(lattice, i) as f32);
                        let uwx = u[nb_opp];
                        let uwy = u[n_cells + nb_opp];
                        let uwz = u[2usize * n_cells + nb_opp];
                        let tw_m1 = t_frozen[n] - 1.0_f32;
                        gi_val += tw_m1 * (cx * uwx + cy * uwy + cz * uwz);
                    }
                }
            }
        }

        sum_g += gi_val;
    }

    t_buf[n] = 1.0_f32 + sum_g;
}

/// Fused single-pass hydrodynamic (`D2Q9`/`D3Q19`/`D3Q27`) and thermal (`D2Q5`/`D3Q7`) Esoteric Pull
/// streaming, collision, Guo + Boussinesq buoyancy, optional Smagorinsky LES,
/// Ladd hydrodynamic & thermal moving bounce-back, `CELL_TEMP_FIXED` reset, and `CELL_EQUIL`
/// scatter. Writes only `fi` and `gi` at `!parity`, keeping `t_buf` and `u` read-only.
#[cube(launch_unchecked)]
pub fn collide_and_stream_thermal_kernel<F: Float>(
    fi: &mut [F],
    gi: &mut [f32],
    flags: &[u32],
    rho_equil: &[f32],
    t_buf: &[f32],
    t_frozen: &[f32],
    u: &[f32],
    f_field: &[f32],
    porous_tab: &[f32],
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    beta: f32,
    tau0: f32,
    tau_t0: f32,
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
    #[comptime] tlattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] les: bool,
    #[comptime] parity: bool,
    #[comptime] has_frozen: bool,
    #[comptime] non_newtonian: bool,
    #[comptime] has_porous: bool,
    #[comptime] has_mhd: bool,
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

    // D2Q5 (0..5) and D3Q7 (0..7) share the exact first `qt` direction offsets of their
    // corresponding hydrodynamic lattice (`D2Q9`, `D3Q19`, `D3Q27`).
    let hj = lattice_neighbor_indices(x, y, z, nx, ny, nz, lattice);
    let q = comptime!(lattice_q(lattice));
    let qt = comptime!(thermal_q(tlattice));
    let next_parity = comptime!(!parity);

    if bo == comptime!(CELL_EQUIL) {
        let r_eq = rho_equil[n];
        let r_eq_m1 = r_eq - 1.0_f32;
        let temp = t_buf[n];
        let tm1 = temp - 1.0_f32;
        let ux = u[n];
        let uy = u[n_cells + n];
        let uz = u[2usize * n_cells + n];
        let u2 = ux * ux + uy * uy + uz * uz;

        #[unroll]
        for i in 0usize..q {
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));
            let feq_i = calc_feq_shifted(r_eq_m1, r_eq, ux, uy, uz, u2, w, cx, cy, cz);
            let dst_cell = *Sequence::<usize>::index(&hj, comptime!(store_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, next_parity));
            fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(feq_i, fp16s);
        }

        #[unroll]
        for i in 0usize..qt {
            let cx = comptime!(thermal_cx(tlattice, i) as f32);
            let cy = comptime!(thermal_cy(tlattice, i) as f32);
            let cz = comptime!(thermal_cz(tlattice, i) as f32);
            let w = comptime!(thermal_w(tlattice, i));
            let geq_i = calc_geq_shifted(tm1, ux, uy, uz, i, tlattice, w, cx, cy, cz);
            let dst_cell = *Sequence::<usize>::index(&hj, comptime!(store_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, next_parity));
            gi[dst_cell + slot * n_cells] = geq_i;
        }
    } else {
        // 1. Gather thermal DDFs (`g_in`) + thermal moving bounce-back -> live `T`.
        let mut g_in = Sequence::<f32>::new();
        let mut sum_g = 0.0_f32;

        #[unroll]
        for i in 0usize..qt {
            let src_cell = *Sequence::<usize>::index(&hj, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            let mut gi_val = gi[src_cell + slot * n_cells];

            if comptime!(has_frozen) {
                if comptime!(i > 0) {
                    if bo == comptime!(CELL_MOVING) {
                        let nb_opp = *Sequence::<usize>::index(&hj, comptime!(opposite(i)));
                        if (flags[nb_opp] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                            let cx = comptime!(thermal_cx(tlattice, i) as f32);
                            let cy = comptime!(thermal_cy(tlattice, i) as f32);
                            let cz = comptime!(thermal_cz(tlattice, i) as f32);
                            let uwx = u[nb_opp];
                            let uwy = u[n_cells + nb_opp];
                            let uwz = u[2usize * n_cells + nb_opp];
                            let tw_m1 = t_frozen[n] - 1.0_f32;
                            gi_val += tw_m1 * (cx * uwx + cy * uwy + cz * uwz);
                        }
                    }
                }
            }

            g_in.push(gi_val);
            sum_g += gi_val;
        }

        let mut tm1 = sum_g;
        if (flag & comptime!(CELL_TEMP_FIXED)) != 0u32 {
            tm1 = t_buf[n] - 1.0_f32;
        }

        // 2. Gather hydrodynamic DDFs (`f_in`) + Ladd moving bounce-back -> Guo `u` with Boussinesq.
        let mut f_in = Sequence::<f32>::new();
        let mut sum_f = 0.0_f32;
        let mut jx_star = 0.0_f32;
        let mut jy_star = 0.0_f32;
        let mut jz_star = 0.0_f32;

        #[unroll]
        for i in 0usize..q {
            let src_cell = *Sequence::<usize>::index(&hj, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            let mut fi_val = decode_ddf_elem::<F>(fi[src_cell + slot * n_cells], fp16s);

            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));

            if comptime!(i > 0) {
                if bo == comptime!(CELL_MOVING) {
                    let nb_opp = *Sequence::<usize>::index(&hj, comptime!(opposite(i)));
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
        let fx0 = f_field[n] - fx_vol * beta * tm1;
        let fy0 = f_field[n_cells + n] - fy_vol * beta * tm1;
        let fz0 = f_field[2usize * n_cells + n] - fz_vol * beta * tm1;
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

        #[unroll]
        for i in 0usize..q {
            let fi_val = *Sequence::<f32>::index(&f_in, i);
            let cx = comptime!(lattice_cx(lattice, i) as f32);
            let cy = comptime!(lattice_cy(lattice, i) as f32);
            let cz = comptime!(lattice_cz(lattice, i) as f32);
            let w = comptime!(lattice_w(lattice, i));
            let feq_i = calc_feq_shifted(sum_f, rho, ux, uy, uz, u2, w, cx, cy, cz);
            feq.push(feq_i);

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

        let (omega_eff, omega_t_eff) = if comptime!(les || non_newtonian) {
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
                les::tau_carreau_yasuda(
                    rheo_nu0,
                    rheo_nu_inf,
                    rheo_lambda,
                    rheo_n,
                    rheo_a,
                    rho,
                    pi_norm,
                )
            } else {
                tau0
            };
            if comptime!(les) {
                let tau_eff = les::tau_smagorinsky(tau_mol, rho, pi_norm).clamp(0.51_f32, 5.0_f32);
                let tau_t_eff = tau_t0 + comptime!(les::SMAGORINSKY_TAU_T_SCALE) * (tau_eff - tau_mol);
                (1.0_f32 / tau_eff, 1.0_f32 / tau_t_eff)
            } else {
                (1.0_f32 / tau_mol, 1.0_f32 / tau_t0)
            }
        } else {
            (1.0_f32 / tau0, 1.0_f32 / tau_t0)
        };

        let guo_scale = 1.0_f32 - 0.5_f32 * omega_eff;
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
            let f_out_i = fi_val - omega_eff * (fi_val - feq_i) + s_i;
            let dst_cell = *Sequence::<usize>::index(&hj, comptime!(store_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, next_parity));
            fi[dst_cell + slot * n_cells] = encode_ddf_elem::<F>(f_out_i, fp16s);
        }

        // 3. Collide & scatter thermal DDFs (`g_out`) using live Guo-corrected `(ux, uy, uz)`.
        if (flag & comptime!(CELL_TEMP_FIXED)) != 0u32 {
            #[unroll]
            for i in 0usize..qt {
                let cx = comptime!(thermal_cx(tlattice, i) as f32);
                let cy = comptime!(thermal_cy(tlattice, i) as f32);
                let cz = comptime!(thermal_cz(tlattice, i) as f32);
                let w = comptime!(thermal_w(tlattice, i));
                let geq_i = calc_geq_shifted(tm1, ux, uy, uz, i, tlattice, w, cx, cy, cz);
                let dst_cell = *Sequence::<usize>::index(&hj, comptime!(store_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, next_parity));
                gi[dst_cell + slot * n_cells] = geq_i;
            }
        } else {
            let mut om_t = omega_t_eff;
            if comptime!(les) {
                om_t = dmp_limit_omega_t(om_t, tm1, ux, uy, uz, &g_in, tlattice);
            }
            #[unroll]
            for i in 0usize..qt {
                let gi_val = *Sequence::<f32>::index(&g_in, i);
                let cx = comptime!(thermal_cx(tlattice, i) as f32);
                let cy = comptime!(thermal_cy(tlattice, i) as f32);
                let cz = comptime!(thermal_cz(tlattice, i) as f32);
                let w = comptime!(thermal_w(tlattice, i));
                let geq_i = calc_geq_shifted(tm1, ux, uy, uz, i, tlattice, w, cx, cy, cz);
                let g_out_i = gi_val - om_t * (gi_val - geq_i);
                let dst_cell = *Sequence::<usize>::index(&hj, comptime!(store_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, next_parity));
                gi[dst_cell + slot * n_cells] = g_out_i;
            }
        }
    }
}

// ============================================================================
// Public Host Launch Wrappers & Reductions
// ============================================================================

/// Initializes outgoing `t = 0` thermal Esoteric Pull slots of `gi` to `\tilde{g}_i^{eq}(T, u)`.
pub fn launch_thermal_init_equil(
    client: &Client,
    cfg: ThermalLaunchCfg,
    gi: &Handle,
    t_buf: &Handle,
    u: &Handle,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let (cube_count, cube_dim) = thermal_cell_dispatch(cfg);
    unsafe {
        thermal_init_equil_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_cells),
            BufferArg::from_raw_parts(t_buf.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            lattice,
        );
    }
}

/// Refreshes outgoing step-`t` thermal equilibrium slots on `CELL_EQUIL` and `CELL_TEMP_FIXED` cells (`!CELL_SOLID`).
pub fn launch_thermal_apply_boundary_equil(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    u: &Handle,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (cube_count, cube_dim) = thermal_cell_dispatch(cfg);
    unsafe {
        thermal_apply_boundary_equil_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_cells),
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(t_buf.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            lattice,
            parity,
        );
    }
}

/// Precomputes per-cell frozen LES effective thermal collision frequency `omega_t_out` over `ibox`.
#[allow(clippy::too_many_arguments)]
pub fn launch_compute_frozen_omega_t_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    t_flow: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    omega_t_out: &Handle,
    rheo: RheologyCfg,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t_flow & 1) != 0;
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        if cfg.fp16s {
            compute_frozen_omega_t_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(omega_t_out.clone(), n_cells),
                cfg.tau0,
                tcfg.tau_t(),
                rheo.nu0,
                rheo.nu_inf,
                rheo.lambda,
                rheo.n,
                rheo.a,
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
                true,
                parity,
                cfg.les,
                rheo.enabled,
            );
        } else {
            compute_frozen_omega_t_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(omega_t_out.clone(), n_cells),
                cfg.tau0,
                tcfg.tau_t(),
                rheo.nu0,
                rheo.nu_inf,
                rheo.lambda,
                rheo.n,
                rheo.a,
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
                false,
                parity,
                cfg.les,
                rheo.enabled,
            );
        }
    }
}

/// Full-grid version of [`launch_compute_frozen_omega_t_sub`].
pub fn launch_compute_frozen_omega_t(
    client: &Client,
    cfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    t_flow: u64,
    fi: &Handle,
    flags: &Handle,
    rho: &Handle,
    u: &Handle,
    omega_t_out: &Handle,
    rheo: RheologyCfg,
) {
    launch_compute_frozen_omega_t_sub(
        client,
        cfg,
        tcfg,
        t_flow,
        fi,
        flags,
        rho,
        u,
        omega_t_out,
        rheo,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Dispatches one thermal Esoteric Pull stream-and-collide step over interior sub-box `ibox`
/// at step `t`, with optional frozen LES effective `omega_t_buf` and DMP limiter.
#[allow(clippy::too_many_arguments)]
pub fn launch_thermal_collide_and_stream_opts_sub(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    omega_t_buf: Option<&Handle>,
    les_dmp: bool,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    debug_assert!(
        ibox.hx + ibox.inx <= cfg.nx
            && ibox.hy + ibox.iny <= cfg.ny
            && ibox.hz + ibox.inz <= cfg.nz
    );
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let frozen_handle = t_frozen.unwrap_or(t_buf);
    let (omega_t_handle, use_omega_t_buf) = match omega_t_buf {
        Some(h) => (h, true),
        None => (t_buf, false),
    };
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        thermal_collide_and_stream_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_cells),
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(t_buf.clone(), n_cells),
            BufferArg::from_raw_parts(frozen_handle.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            BufferArg::from_raw_parts(omega_t_handle.clone(), n_cells),
            cfg.omega_t(),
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
            parity,
            use_omega_t_buf,
            les_dmp,
        );
    }
}

/// Full-grid version of [`launch_thermal_collide_and_stream_opts_sub`].
#[allow(clippy::too_many_arguments)]
pub fn launch_thermal_collide_and_stream_opts(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    omega_t_buf: Option<&Handle>,
    les_dmp: bool,
) {
    launch_thermal_collide_and_stream_opts_sub(
        client,
        cfg,
        t,
        gi,
        flags,
        t_buf,
        t_frozen,
        u,
        omega_t_buf,
        les_dmp,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Dispatches one thermal Esoteric Pull stream-and-collide step over interior sub-box `ibox`
/// at step `t`.
#[allow(clippy::too_many_arguments)]
pub fn launch_thermal_collide_and_stream_sub(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    ibox: InteriorBox,
) {
    launch_thermal_collide_and_stream_opts_sub(
        client, cfg, t, gi, flags, t_buf, t_frozen, u, None, false, ibox,
    );
}

/// Dispatches one thermal Esoteric Pull stream-and-collide step at step `t`.
///
/// When `t_frozen` is `None`, `t_buf` is passed as the read-only moving-wall reference `T_w`
/// (legal because `thermal_collide_and_stream_kernel` treats both `t_buf` and `t_frozen` as read-only).
#[allow(clippy::too_many_arguments)]
pub fn launch_thermal_collide_and_stream(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
) {
    launch_thermal_collide_and_stream_sub(
        client,
        cfg,
        t,
        gi,
        flags,
        t_buf,
        t_frozen,
        u,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Recomputes macroscopic temperature `t_buf` over interior sub-box `ibox` at step `t`.
#[allow(clippy::too_many_arguments)]
pub fn launch_thermal_update_t_sub(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    ibox: InteriorBox,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    debug_assert!(
        ibox.hx + ibox.inx <= cfg.nx
            && ibox.hy + ibox.iny <= cfg.ny
            && ibox.hz + ibox.inz <= cfg.nz
    );
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (frozen_handle, has_frozen) = match t_frozen {
        Some(h) => (h, true),
        None => (u, false),
    };
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        thermal_update_t_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_cells),
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(t_buf.clone(), n_cells),
            BufferArg::from_raw_parts(frozen_handle.clone(), n_cells),
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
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
            parity,
            has_frozen,
        );
    }
}

/// Recomputes macroscopic temperature `t_buf` at step `t` for non-fixed fluid cells.
///
/// Pass `t_frozen = Some(snapshot)` when moving solids (`CELL_MOVING`) are active so the thermal moving-wall term
/// uses the frozen block temperature without aliasing `&mut t_buf`. When `t_frozen` is `None`, the
/// moving-wall term is omitted in this gather pass and `u` is bound as a read-only placeholder.
#[allow(clippy::too_many_arguments)]
pub fn launch_thermal_update_t(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
) {
    launch_thermal_update_t_sub(
        client,
        cfg,
        t,
        gi,
        flags,
        t_buf,
        t_frozen,
        u,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Fused coupled hydro + thermal stream-collide step over interior sub-box `ibox` with optional
/// Carreau–Yasuda rheology and porous/fan blockage.
#[allow(clippy::too_many_arguments)]
/// Fused coupled hydro + thermal stream-collide step with optional Carreau–Yasuda rheology,
/// porous/fan blockage, and MHD Lorentz forcing inside interior sub-box `ibox`.
#[allow(clippy::too_many_arguments)]
pub fn launch_collide_and_stream_thermal_mhd_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    t: u64,
    fi: &Handle,
    gi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    f_field: &Handle,
    beta: f32,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
    ibox: InteriorBox,
) {
    assert_eq!(
        tcfg.lattice,
        cfg.lattice.thermal_counterpart(),
        "thermal lattice must match hydrodynamic lattice counterpart"
    );
    assert!(
        cfg.nx == tcfg.nx && cfg.ny == tcfg.ny && cfg.nz == tcfg.nz,
        "hydro and thermal launch grids must have identical dimensions"
    );
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return;
    }
    debug_assert!(
        ibox.hx + ibox.inx <= cfg.nx
            && ibox.hy + ibox.iny <= cfg.ny
            && ibox.hz + ibox.inz <= cfg.nz
    );
    let q = cfg.q();
    let qt = tcfg.q();
    let lattice = cfg.lattice_code();
    let tlattice = tcfg.lattice_code();
    let parity = (t & 1) != 0;
    let frozen_handle = t_frozen.unwrap_or(t_buf);
    let has_frozen = true;
    let (porous_handle, porous_len, has_porous) = match porous {
        Some((h, len)) if len > 0 => (h, len, true),
        _ => (rho_equil, 1usize, false),
    };
    let eff_e = mhd.effective_e();
    let (cube_count, cube_dim) = box_dispatch(ibox);
    unsafe {
        if cfg.fp16s {
            collide_and_stream_thermal_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(gi.clone(), qt * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho_equil.clone(), n_cells),
                BufferArg::from_raw_parts(t_buf.clone(), n_cells),
                BufferArg::from_raw_parts(frozen_handle.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(porous_handle.clone(), porous_len),
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                cfg.tau0,
                tcfg.tau_t(),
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
                tlattice,
                true,
                cfg.les,
                parity,
                has_frozen,
                rheo.enabled,
                has_porous,
                mhd.enabled,
            );
        } else {
            collide_and_stream_thermal_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(gi.clone(), qt * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(rho_equil.clone(), n_cells),
                BufferArg::from_raw_parts(t_buf.clone(), n_cells),
                BufferArg::from_raw_parts(frozen_handle.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(porous_handle.clone(), porous_len),
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                cfg.tau0,
                tcfg.tau_t(),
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
                tlattice,
                false,
                cfg.les,
                parity,
                has_frozen,
                rheo.enabled,
                has_porous,
                mhd.enabled,
            );
        }
    }
}

/// Full-grid version of [`launch_collide_and_stream_thermal_mhd_sub`].
#[allow(clippy::too_many_arguments)]
pub fn launch_collide_and_stream_thermal_mhd(
    client: &Client,
    cfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    t: u64,
    fi: &Handle,
    gi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    f_field: &Handle,
    beta: f32,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    mhd: MhdCfg,
) {
    launch_collide_and_stream_thermal_mhd_sub(
        client,
        cfg,
        tcfg,
        t,
        fi,
        gi,
        flags,
        rho_equil,
        t_buf,
        t_frozen,
        u,
        f_field,
        beta,
        rheo,
        porous,
        mhd,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

#[allow(clippy::too_many_arguments)]
pub fn launch_collide_and_stream_thermal_opts_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    t: u64,
    fi: &Handle,
    gi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    f_field: &Handle,
    beta: f32,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
    ibox: InteriorBox,
) {
    launch_collide_and_stream_thermal_mhd_sub(
        client,
        cfg,
        tcfg,
        t,
        fi,
        gi,
        flags,
        rho_equil,
        t_buf,
        t_frozen,
        u,
        f_field,
        beta,
        rheo,
        porous,
        MhdCfg::default(),
        ibox,
    );
}

/// Full-grid version of [`launch_collide_and_stream_thermal_opts_sub`].
#[allow(clippy::too_many_arguments)]
pub fn launch_collide_and_stream_thermal_opts(
    client: &Client,
    cfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    t: u64,
    fi: &Handle,
    gi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    f_field: &Handle,
    beta: f32,
    rheo: RheologyCfg,
    porous: Option<(&Handle, usize)>,
) {
    launch_collide_and_stream_thermal_opts_sub(
        client,
        cfg,
        tcfg,
        t,
        fi,
        gi,
        flags,
        rho_equil,
        t_buf,
        t_frozen,
        u,
        f_field,
        beta,
        rheo,
        porous,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Fused coupled hydro + thermal stream-collide step over interior sub-box `ibox`.
#[allow(clippy::too_many_arguments)]
pub fn launch_collide_and_stream_thermal_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    t: u64,
    fi: &Handle,
    gi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    f_field: &Handle,
    beta: f32,
    ibox: InteriorBox,
) {
    launch_collide_and_stream_thermal_opts_sub(
        client,
        cfg,
        tcfg,
        t,
        fi,
        gi,
        flags,
        rho_equil,
        t_buf,
        t_frozen,
        u,
        f_field,
        beta,
        RheologyCfg::default(),
        None,
        ibox,
    );
}

/// Fused coupled hydro + thermal stream-collide step (`D2Q9+D2Q5` or `D3Q19`/`D3Q27+D3Q7`),
/// replacing separate hydro/thermal `collide_and_stream` and intermediate `update_t`/`macroscopic_update`
/// passes inside `STEP` loops. `t_buf` and `u` remain read-only; callers run
/// [`launch_thermal_update_t`] and [`launch_macroscopic_update_ext`] once macroscopic outputs are needed.
#[allow(clippy::too_many_arguments)]
pub fn launch_collide_and_stream_thermal(
    client: &Client,
    cfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    t: u64,
    fi: &Handle,
    gi: &Handle,
    flags: &Handle,
    rho_equil: &Handle,
    t_buf: &Handle,
    t_frozen: Option<&Handle>,
    u: &Handle,
    f_field: &Handle,
    beta: f32,
) {
    launch_collide_and_stream_thermal_sub(
        client,
        cfg,
        tcfg,
        t,
        fi,
        gi,
        flags,
        rho_equil,
        t_buf,
        t_frozen,
        u,
        f_field,
        beta,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    );
}

/// Computes `HEAT`, `BUDGET`, and `TRANGE` thermal diagnostics on the host.
pub fn compute_heat_and_trange_host(t_buf: &[f32], flags: &[u32]) -> ThermalStats {
    let n_cells = flags.len().min(t_buf.len());
    let mut heat_excess = 0.0_f64;
    let mut total_temp = 0.0_f64;
    let mut t_min = 1.0_f32;
    let mut t_max = 1.0_f32;
    let mut any_valid = false;

    for n in 0..n_cells {
        let bo = flags[n] & MASK_BOUNDARY;
        if bo == CELL_SOLID {
            continue;
        }
        let ti = t_buf[n];
        if !ti.is_finite() {
            return ThermalStats {
                heat_excess: f64::NAN,
                total_temp: f64::NAN,
                t_min: f32::NAN,
                t_max: f32::NAN,
                any_valid: true,
            };
        }
        if !any_valid {
            t_min = ti;
            t_max = ti;
            any_valid = true;
        } else {
            if ti < t_min {
                t_min = ti;
            }
            if ti > t_max {
                t_max = ti;
            }
        }
        if bo != CELL_EQUIL {
            let td = ti as f64;
            heat_excess += td - 1.0_f64;
            total_temp += td;
        }
    }

    ThermalStats {
        heat_excess,
        total_temp,
        t_min,
        t_max,
        any_valid,
    }
}

// ============================================================================
// GPU Verification Helper (`selftest`)
// ============================================================================

/// Verifies Phase 5 thermal kernels on `client`:
/// 1. `D2Q5` periodic sinusoidal diffusion decay matching `\alpha_{\text{lat}} = \alpha_{\text{arg}}/2`
///    and conserving `\sum (T - 1)`.
/// 2. `D2Q5` steady Dirichlet `CELL_TEMP_FIXED` conduction against the exact linear profile.
/// 3. `D3Q7` + `collide_and_stream_ext` Boussinesq buoyancy (hot cell rises with `u_y > 0` while `T = 1`
///    neutral fluid remains at zero vertical velocity in the Boussinesq model).
pub fn check_thermal_phase5(client: &Client) -> Result<(), String> {
    // 1. D2Q5 periodic sinusoidal diffusion check.
    {
        let nx = 32u32;
        let ny = 8u32;
        let nz = 1u32;
        let n_cells = (nx * ny * nz) as usize;
        let alpha_arg = 0.2_f32;
        let alpha_lat = (alpha_arg as f64) * 0.5_f64;
        let tcfg = ThermalLaunchCfg {
            lattice: ThermalLatticeKind::D2Q5,
            nx,
            ny,
            nz,
            alpha_arg,
        };
        let amp = 0.1_f64;
        let kx = 2.0_f64 * std::f64::consts::PI / (nx as f64);

        let flags_host = vec![CELL_FLUID; n_cells];
        let u_host = vec![0.0_f32; 3 * n_cells];
        let mut t_init = vec![1.0_f32; n_cells];
        for y in 0..ny as usize {
            for x in 0..nx as usize {
                let xc = (x as f64) + 0.5_f64;
                t_init[y * (nx as usize) + x] = (1.0_f64 + amp * (kx * xc).cos()) as f32;
            }
        }

        let gi = HostStaging::upload_slice(client, &vec![0.0_f32; tcfg.q() * n_cells]);
        let flags = HostStaging::upload_slice(client, &flags_host);
        let t_buf = HostStaging::upload_slice(client, &t_init);
        let u = HostStaging::upload_slice(client, &u_host);

        launch_thermal_init_equil(client, tcfg, &gi, &t_buf, &u);
        let steps = 80u64;
        for step in 0..steps {
            launch_thermal_collide_and_stream(client, tcfg, step, &gi, &flags, &t_buf, None, &u);
        }
        launch_thermal_update_t(client, tcfg, steps, &gi, &flags, &t_buf, None, &u);
        HostStaging::sync(client)?;
        let t_out: Vec<f32> = HostStaging::read_typed(client, t_buf)?;

        let stats = compute_heat_and_trange_host(&t_out, &flags_host);
        if stats.heat_excess.abs() > 1e-4 {
            return Err(format!(
                "D2Q5 thermal diffusion drifted mean excess energy: {}",
                stats.heat_excess
            ));
        }
        let expected_amp = amp * (-alpha_lat * kx * kx * (steps as f64)).exp();
        let mut max_err = 0.0_f64;
        for y in 0..ny as usize {
            for x in 0..nx as usize {
                let xc = (x as f64) + 0.5_f64;
                let exact = 1.0_f64 + expected_amp * (kx * xc).cos();
                let err = ((t_out[y * (nx as usize) + x] as f64) - exact).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        if max_err > 5e-4 {
            return Err(format!(
                "D2Q5 sinusoidal diffusion error too large: max_err={max_err:.6e} (alpha_lat={alpha_lat})"
            ));
        }
    }

    // 2. D2Q5 steady Dirichlet CELL_TEMP_FIXED conduction profile.
    {
        let nx = 18u32;
        let ny = 4u32;
        let nz = 1u32;
        let n_cells = (nx * ny * nz) as usize;
        let tcfg = ThermalLaunchCfg {
            lattice: ThermalLatticeKind::D2Q5,
            nx,
            ny,
            nz,
            alpha_arg: 0.25_f32,
        };
        let mut flags_host = vec![CELL_FLUID; n_cells];
        let mut t_init = vec![1.5_f32; n_cells];
        let u_host = vec![0.0_f32; 3 * n_cells];
        for y in 0..ny as usize {
            let row = y * (nx as usize);
            flags_host[row] = CELL_SOLID;
            flags_host[row + (nx as usize - 1)] = CELL_SOLID;
            flags_host[row + 1] = CELL_FLUID | CELL_TEMP_FIXED;
            t_init[row + 1] = 2.0_f32;
            flags_host[row + (nx as usize - 2)] = CELL_FLUID | CELL_TEMP_FIXED;
            t_init[row + (nx as usize - 2)] = 1.0_f32;
        }

        let gi = HostStaging::upload_slice(client, &vec![0.0_f32; tcfg.q() * n_cells]);
        let flags = HostStaging::upload_slice(client, &flags_host);
        let t_buf = HostStaging::upload_slice(client, &t_init);
        let u = HostStaging::upload_slice(client, &u_host);

        launch_thermal_init_equil(client, tcfg, &gi, &t_buf, &u);
        let steps = 1500u64;
        for step in 0..steps {
            launch_thermal_collide_and_stream(client, tcfg, step, &gi, &flags, &t_buf, None, &u);
        }
        launch_thermal_update_t(client, tcfg, steps, &gi, &flags, &t_buf, None, &u);
        HostStaging::sync(client)?;
        let t_out: Vec<f32> = HostStaging::read_typed(client, t_buf)?;

        let span = (nx - 3) as f64;
        let mut max_err = 0.0_f64;
        for x in 1..(nx as usize - 1) {
            let exact = 2.0_f64 - ((x - 1) as f64) / span;
            let err = ((t_out[x] as f64) - exact).abs();
            if err > max_err {
                max_err = err;
            }
        }
        if max_err > 5e-4 {
            return Err(format!(
                "D2Q5 steady CELL_TEMP_FIXED linear conduction mismatch: max_err={max_err:.6e}"
            ));
        }
    }

    // 3. D3Q7 + D3Q19 coupled Boussinesq buoyancy (Boussinesq sign & neutral-T check).
    {
        let nx = 12u32;
        let ny = 12u32;
        let nz = 12u32;
        let n_cells = (nx * ny * nz) as usize;
        let ccfg = CoreLaunchCfg {
            lattice: LatticeKind::D3Q19,
            fp16s: false,
            les: false,
            nx,
            ny,
            nz,
            tau0: 0.8_f32,
            f_vol: [0.0_f32, -1.0e-3_f32, 0.0_f32],
        };
        let tcfg = ThermalLaunchCfg::from_core(ccfg, 0.1_f32);
        let beta = 1.0_f32;

        let flags_host = vec![CELL_FLUID; n_cells];
        let rho_host = vec![1.0_f32; n_cells];
        let u_host = vec![0.0_f32; 3 * n_cells];
        let f_host = vec![0.0_f32; 3 * n_cells];
        let mut t_init = vec![1.0_f32; n_cells];
        let hot_idx = (6usize * (ny as usize) + 6usize) * (nx as usize) + 6usize;
        let cold_idx = 0usize;
        t_init[hot_idx] = 1.2_f32;

        let fi = HostStaging::upload_slice(client, &vec![0.0_f32; ccfg.q() * n_cells]);
        let gi = HostStaging::upload_slice(client, &vec![0.0_f32; tcfg.q() * n_cells]);
        let flags = HostStaging::upload_slice(client, &flags_host);
        let rho = HostStaging::upload_slice(client, &rho_host);
        let u = HostStaging::upload_slice(client, &u_host);
        let f_field = HostStaging::upload_slice(client, &f_host);
        let t_buf = HostStaging::upload_slice(client, &t_init);

        launch_seed_equilibrium(client, ccfg, &fi, &flags, &rho, &u);
        launch_thermal_init_equil(client, tcfg, &gi, &t_buf, &u);

        let steps = 6u64;
        for step in 0..steps {
            launch_collide_and_stream_ext(
                client,
                ccfg,
                step,
                &fi,
                &flags,
                &rho,
                &u,
                &f_field,
                Some((&t_buf, beta)),
            );
            launch_thermal_collide_and_stream(client, tcfg, step, &gi, &flags, &t_buf, None, &u);
            let next_t = step + 1;
            launch_thermal_update_t(client, tcfg, next_t, &gi, &flags, &t_buf, None, &u);
            launch_macroscopic_update_ext(
                client,
                ccfg,
                next_t,
                &fi,
                &flags,
                &rho,
                &u,
                &f_field,
                Some((&t_buf, beta)),
            );
        }
        HostStaging::sync(client)?;
        let u_out: Vec<f32> = HostStaging::read_typed(client, u)?;
        let uy_hot = u_out[n_cells + hot_idx];
        let uy_cold = u_out[n_cells + cold_idx];
        if !(uy_hot > 0.0_f32 && uy_hot.is_finite()) {
            return Err(format!(
                "D3Q7 Boussinesq hot cell did not accelerate upward: uy_hot={uy_hot}"
            ));
        }
        if uy_cold.abs() > 1e-8_f32 {
            return Err(format!(
                "D3Q7 Boussinesq neutral T=1 far cell accelerated unexpectedly: uy_cold={uy_cold}"
            ));
        }
    }

    // 4. Fused vs. split parity for D2Q9+D2Q5 and D3Q19+D3Q7 (`< 1e-6` across T, rho, u).
    {
        // Case A: 2D D2Q9 + D2Q5 cavity with CELL_SOLID walls, CELL_TEMP_FIXED top/bottom plates, and Boussinesq.
        let nx = 16u32;
        let ny = 10u32;
        let nz = 1u32;
        let n_cells = (nx * ny * nz) as usize;
        let ccfg = CoreLaunchCfg {
            lattice: LatticeKind::D2Q9,
            fp16s: false,
            les: false,
            nx,
            ny,
            nz,
            tau0: 0.85_f32,
            f_vol: [0.0_f32, -5.0e-4_f32, 0.0_f32],
        };
        let tcfg = ThermalLaunchCfg::from_core(ccfg, 0.25_f32);
        let mut flags_host = vec![CELL_FLUID; n_cells];
        let mut t_init = vec![1.05_f32; n_cells];
        let mut u_init = vec![0.0_f32; 3 * n_cells];
        for x in 0..nx as usize {
            flags_host[x] = CELL_SOLID;
            flags_host[(ny as usize - 1) * nx as usize + x] = CELL_SOLID;
            flags_host[nx as usize + x] = CELL_FLUID | CELL_TEMP_FIXED;
            t_init[nx as usize + x] = 1.3_f32;
            flags_host[(ny as usize - 2) * nx as usize + x] = CELL_FLUID | CELL_TEMP_FIXED;
            t_init[(ny as usize - 2) * nx as usize + x] = 0.9_f32;
        }
        let seed = 4usize * (nx as usize) + 8usize;
        u_init[seed] = 0.015_f32;
        t_init[seed] = 1.2_f32;
        verify_fused_matches_split(
            client,
            ccfg,
            tcfg,
            0.8_f32,
            12,
            &flags_host,
            &vec![1.0_f32; n_cells],
            &u_init,
            &vec![0.0_f32; 3 * n_cells],
            &t_init,
            false,
            "D2Q9+D2Q5",
        )?;
    }

    {
        // Case B: 3D D3Q19 + D3Q7 with CELL_EQUIL farfield, moving CELL_SOLID/CELL_MOVING voxel, and CELL_TEMP_FIXED cell.
        let nx = 10u32;
        let ny = 10u32;
        let nz = 10u32;
        let n_cells = (nx * ny * nz) as usize;
        let ccfg = CoreLaunchCfg {
            lattice: LatticeKind::D3Q19,
            fp16s: false,
            les: false,
            nx,
            ny,
            nz,
            tau0: 0.8_f32,
            f_vol: [0.0_f32, -1.0e-3_f32, 0.0_f32],
        };
        let tcfg = ThermalLaunchCfg::from_core(ccfg, 0.15_f32);
        let idx = |x: u32, y: u32, z: u32| -> usize { ((z * ny + y) * nx + x) as usize };
        let mut flags_host = vec![CELL_FLUID; n_cells];
        let mut t_init = vec![1.0_f32; n_cells];
        let mut u_init = vec![0.0_f32; 3 * n_cells];
        for z in 0..nz {
            for y in 0..ny {
                let x0 = idx(0, y, z);
                flags_host[x0] = CELL_EQUIL | CELL_TEMP_FIXED;
                u_init[x0] = 0.01_f32;
                let x1 = idx(nx - 1, y, z);
                flags_host[x1] = CELL_EQUIL;
                u_init[x1] = 0.01_f32;
            }
        }
        let solid = idx(4, 4, 4);
        flags_host[solid] = CELL_SOLID;
        u_init[solid] = 0.02_f32;
        u_init[n_cells + solid] = -0.015_f32;
        u_init[2 * n_cells + solid] = 0.01_f32;
        for d in crate::lattice::D3Q19_C.iter().skip(1) {
            let nb = idx(
                (4i32 + d[0]) as u32,
                (4i32 + d[1]) as u32,
                (4i32 + d[2]) as u32,
            );
            if (flags_host[nb] & MASK_BOUNDARY) == CELL_FLUID {
                flags_host[nb] = CELL_MOVING;
            }
        }
        let hot = idx(6, 5, 5);
        flags_host[hot] = CELL_FLUID | CELL_TEMP_FIXED;
        t_init[hot] = 1.25_f32;
        t_init[idx(5, 6, 5)] = 1.18_f32;

        verify_fused_matches_split(
            client,
            ccfg,
            tcfg,
            1.0_f32,
            10,
            &flags_host,
            &vec![1.0_f32; n_cells],
            &u_init,
            &vec![0.0_f32; 3 * n_cells],
            &t_init,
            true,
            "D3Q19+D3Q7",
        )?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn verify_fused_matches_split(
    client: &Client,
    ccfg: CoreLaunchCfg,
    tcfg: ThermalLaunchCfg,
    beta: f32,
    steps: u64,
    flags_host: &[u32],
    rho_init: &[f32],
    u_init: &[f32],
    f_init: &[f32],
    t_init: &[f32],
    use_frozen: bool,
    label: &str,
) -> Result<(), String> {
    let n_cells = ccfg.cells();
    let fi_s = HostStaging::upload_slice(client, &vec![0.0_f32; ccfg.q() * n_cells]);
    let gi_s = HostStaging::upload_slice(client, &vec![0.0_f32; tcfg.q() * n_cells]);
    let flags_s = HostStaging::upload_slice(client, flags_host);
    let rho_s = HostStaging::upload_slice(client, rho_init);
    let u_s = HostStaging::upload_slice(client, u_init);
    let f_s = HostStaging::upload_slice(client, f_init);
    let t_s = HostStaging::upload_slice(client, t_init);
    let tf_s = if use_frozen {
        Some(HostStaging::upload_slice(client, t_init))
    } else {
        None
    };

    launch_seed_equilibrium(client, ccfg, &fi_s, &flags_s, &rho_s, &u_s);
    launch_thermal_init_equil(client, tcfg, &gi_s, &t_s, &u_s);
    launch_thermal_update_t(
        client,
        tcfg,
        0,
        &gi_s,
        &flags_s,
        &t_s,
        tf_s.as_ref(),
        &u_s,
    );
    launch_macroscopic_update_ext(
        client,
        ccfg,
        0,
        &fi_s,
        &flags_s,
        &rho_s,
        &u_s,
        &f_s,
        Some((&t_s, beta)),
    );
    for step in 0..steps {
        launch_collide_and_stream_ext(
            client,
            ccfg,
            step,
            &fi_s,
            &flags_s,
            &rho_s,
            &u_s,
            &f_s,
            Some((&t_s, beta)),
        );
        launch_thermal_collide_and_stream(
            client,
            tcfg,
            step,
            &gi_s,
            &flags_s,
            &t_s,
            tf_s.as_ref(),
            &u_s,
        );
        let next_t = step + 1;
        launch_thermal_update_t(
            client,
            tcfg,
            next_t,
            &gi_s,
            &flags_s,
            &t_s,
            tf_s.as_ref(),
            &u_s,
        );
        launch_macroscopic_update_ext(
            client,
            ccfg,
            next_t,
            &fi_s,
            &flags_s,
            &rho_s,
            &u_s,
            &f_s,
            Some((&t_s, beta)),
        );
    }

    let fi_f = HostStaging::upload_slice(client, &vec![0.0_f32; ccfg.q() * n_cells]);
    let gi_f = HostStaging::upload_slice(client, &vec![0.0_f32; tcfg.q() * n_cells]);
    let flags_f = HostStaging::upload_slice(client, flags_host);
    let rho_f = HostStaging::upload_slice(client, rho_init);
    let u_f = HostStaging::upload_slice(client, u_init);
    let f_f = HostStaging::upload_slice(client, f_init);
    let t_f = HostStaging::upload_slice(client, t_init);
    let tf_f = if use_frozen {
        Some(HostStaging::upload_slice(client, t_init))
    } else {
        None
    };

    launch_seed_equilibrium(client, ccfg, &fi_f, &flags_f, &rho_f, &u_f);
    launch_thermal_init_equil(client, tcfg, &gi_f, &t_f, &u_f);
    for step in 0..steps {
        launch_collide_and_stream_thermal(
            client,
            ccfg,
            tcfg,
            step,
            &fi_f,
            &gi_f,
            &flags_f,
            &rho_f,
            &t_f,
            tf_f.as_ref(),
            &u_f,
            &f_f,
            beta,
        );
    }
    launch_thermal_update_t(
        client,
        tcfg,
        steps,
        &gi_f,
        &flags_f,
        &t_f,
        tf_f.as_ref(),
        &u_f,
    );
    launch_macroscopic_update_ext(
        client,
        ccfg,
        steps,
        &fi_f,
        &flags_f,
        &rho_f,
        &u_f,
        &f_f,
        Some((&t_f, beta)),
    );

    HostStaging::sync(client)?;
    let rho_hs: Vec<f32> = HostStaging::read_typed(client, rho_s)?;
    let rho_hf: Vec<f32> = HostStaging::read_typed(client, rho_f)?;
    let u_hs: Vec<f32> = HostStaging::read_typed(client, u_s)?;
    let u_hf: Vec<f32> = HostStaging::read_typed(client, u_f)?;
    let t_hs: Vec<f32> = HostStaging::read_typed(client, t_s)?;
    let t_hf: Vec<f32> = HostStaging::read_typed(client, t_f)?;

    let mut max_diff = 0.0_f32;
    let mut worst_tag = "none";
    let mut worst_cell = 0usize;
    let mut worst_pair = (0.0_f32, 0.0_f32);
    for n in 0..n_cells {
        if (flags_host[n] & MASK_BOUNDARY) == CELL_SOLID {
            continue;
        }
        for &(tag, a, b) in &[
            ("rho", rho_hs[n], rho_hf[n]),
            ("T", t_hs[n], t_hf[n]),
            ("ux", u_hs[n], u_hf[n]),
            ("uy", u_hs[n_cells + n], u_hf[n_cells + n]),
            ("uz", u_hs[2 * n_cells + n], u_hf[2 * n_cells + n]),
        ] {
            let d = (a - b).abs();
            if !a.is_finite() || !b.is_finite() || d > max_diff {
                max_diff = if a.is_finite() && b.is_finite() {
                    d
                } else {
                    f32::INFINITY
                };
                worst_tag = tag;
                worst_cell = n;
                worst_pair = (a, b);
            }
        }
    }
    if !(max_diff < 1e-6_f32) {
        return Err(format!(
            "{label} fused vs split parity failed: max_abs_diff={max_diff:.6e} ({worst_tag}@{worst_cell}: split={} vs fused={})",
            worst_pair.0, worst_pair.1
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermal_tau_and_omega_follow_factor_of_two_protocol() {
        let cfg = ThermalLaunchCfg {
            lattice: ThermalLatticeKind::D3Q7,
            nx: 8,
            ny: 8,
            nz: 8,
            alpha_arg: 0.25,
        };
        assert!((cfg.tau_t() - 1.0).abs() < 1e-7);
        assert!((cfg.omega_t() - 1.0).abs() < 1e-7);
        let alpha_lat = 0.25 * (cfg.tau_t() - 0.5);
        assert!((alpha_lat - 0.125).abs() < 1e-7);
    }

    #[test]
    fn thermal_esoteric_slots_are_disjoint_and_conservative() {
        for &kind in &[ThermalLatticeKind::D2Q5, ThermalLatticeKind::D3Q7] {
            let code = thermal_to_code(kind);
            let q = thermal_q(code);
            let w: f64 = (0..q).map(|i| thermal_w(code, i) as f64).sum();
            assert!((w - 1.0).abs() < 1e-7);

            for parity in [false, true] {
                let mut seen = std::collections::HashSet::new();
                for i in 0..q {
                    let s_load = esoteric_slot(i, parity);
                    let d_load = load_neighbor_idx(i);
                    assert!(s_load < q);
                    assert!(d_load < q);
                    // Pair (neighbor offset vector, slot) owned by incoming load at cell n.
                    assert!(seen.insert((d_load, s_load)));

                    // Every odd/even pair satisfies moving-wall prefactor 2*w_T/cs2_T = 1.0.
                    if i > 0 {
                        assert!((2.0 * thermal_w(code, i) / 0.25 - 1.0).abs() < 1e-7);
                    }
                }
            }
        }
    }

    #[test]
    fn heat_and_trange_host_excludes_solid_and_farfield_appropriately() {
        let t = [2.0_f32, 1.5, 0.8, 9.9];
        let f = [CELL_FLUID, CELL_FLUID | CELL_TEMP_FIXED, CELL_EQUIL, CELL_SOLID];
        let st = compute_heat_and_trange_host(&t, &f);
        assert!(st.any_valid);
        assert!((st.heat_excess - 1.5).abs() < 1e-7);
        assert!((st.total_temp - 3.5).abs() < 1e-7);
        assert!((st.t_min - 0.8).abs() < 1e-7);
        assert!((st.t_max - 2.0).abs() < 1e-7);
    }

    #[test]
    fn thermal_velocities_match_hydro_prefix_for_fused_neighbor_reuse() {
        for &(h, t) in &[
            (
                crate::kernels::core::LATTICE_D2Q9,
                THERMAL_D2Q5,
            ),
            (
                crate::kernels::core::LATTICE_D3Q19,
                THERMAL_D3Q7,
            ),
            (
                crate::kernels::core::LATTICE_D3Q27,
                THERMAL_D3Q7,
            ),
        ] {
            let qt = thermal_q(t);
            assert!(qt <= lattice_q(h));
            for i in 0..qt {
                assert_eq!(lattice_cx(h, i), thermal_cx(t, i));
                assert_eq!(lattice_cy(h, i), thermal_cy(t, i));
                assert_eq!(lattice_cz(h, i), thermal_cz(t, i));
            }
        }
    }
}
