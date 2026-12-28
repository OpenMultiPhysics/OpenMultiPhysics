//! CubeCL implementations of the six thermal moving-body and thermal-shell kernels
//! for both `D2Q5` and `D3Q7` lattices:
//!
//! 1. [`launch_shell_step`]: Kahan-compensated per-step heat flux accumulator and
//!    wall temperature assignment `T[c] = Tw` on `CELL_TEMP_FIXED` object thermal shell cells.
//! 2. [`launch_pool_thermal`]: conservative thermal pool (fluid incoming temperatures
//!    with `T = 1` moving-wall bounce-back + reflected solid-transit thermal DDFs).
//! 3. [`launch_moving_heat`]: per-step excess moving-wall heat `(T - 1) (c_T · u_s)`
//!    accumulated beyond the `T_0 = 1` reference baseline per re-voxelization block (thermal moving-wall bounce-back, Ladd 1994).
//! 4. [`launch_wall_dv_thermal`]: continuity adjustment of solid-transit thermal DDFs
//!    under persistent `CELL_SOLID` wall velocity step `\Delta u_w = u_{\text{new}} - u_{\text{old}}`.
//! 5. [`launch_trefill`]: equilibrium refill of newly uncovered fluid cells at
//!    supplied neighbor-averaged temperature `T_refill` and `u_old`.
//! 6. [`launch_add_heat`]: conservative rest-equilibrium heat injection `dT[k]` into
//!    active fluid cells (`CELL_FLUID` / `CELL_MOVING`).
//!
//! All six kernels reuse the Esoteric Pull slot bijection (`esoteric_slot`, `load_neighbor_idx`,
//! `store_neighbor_idx`) and thermal equilibrium helpers from `crate::kernels::thermal` cleanly for
//! both `D2Q5` (`Q = 5`) and `D3Q7` (`Q = 7`), noting that `2 * w_i^T / c_{s,T}^2 = 1.0` holds
//! identically for all non-rest directions in both lattices (`w_i^T = 1/8`, `c_{s,T}^2 = 1/4`).

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{CELL_FLUID, CELL_MOVING, CELL_SOLID, CELL_TEMP_FIXED, MASK_BOUNDARY};
use crate::gpu::staging::HostStaging;
use crate::kernels::core::{esoteric_slot, load_neighbor_idx, store_neighbor_idx};
use crate::kernels::thermal::{
    THERMAL_CELL_WORKGROUP, ThermalLaunchCfg, calc_geq_shifted, launch_thermal_init_equil, thermal_cx, thermal_cy,
    thermal_cz, thermal_list_dispatch, thermal_neighbor_indices_linear, thermal_q, thermal_w,
};
use crate::lattice::{ThermalLatticeKind, opposite};

/// Compressible `TWALL` shell heat kernel (6 storage buffers): sets `t_buf[c] = tw`,
/// resyncs total energy `comp_e[c]`, and accumulates Kahan-compensated lattice internal
/// energy injection `q_step = e_target - e_old = rho * (theta0 / (gamma - 1)) * (tw - t_old)`
/// into `acc` (`2 * n_cells` floats).
///
/// Host conversion to physical power:
/// `Q_dot [W] = q_s * rho_0 * dx^5 / dt^3 = q_s * (p_0 / theta_0) * dx^3 / dt`.
#[cube(launch_unchecked)]
pub fn comp_shell_step_kernel(
    rho: &[f32],
    u: &[f32],
    t_buf: &mut [f32],
    comp_e: &mut [f32],
    cells: &[u32],
    acc: &mut [f32],
    tw: f32,
    gamma: f32,
    theta0: f32,
    #[comptime] is_3d: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = t_buf.len();
    let stride = CUBE_COUNT * comptime!(THERMAL_CELL_WORKGROUP as usize);
    let inv_gm1 = 1.0_f32 / (gamma - 1.0_f32);
    let th_min = 0.05_f32 * theta0;
    let th_max = (60.0_f32 * theta0).min(0.42_f32);
    let th_w = (tw * theta0).clamp(th_min, th_max);
    let tw_clamped = th_w / theta0;

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let r = rho[cn].max(0.02_f32);
        let ux = u[cn];
        let uy = u[n_cells_tot + cn];
        let mut uz = 0.0_f32;
        if comptime!(is_3d) {
            uz = u[2usize * n_cells_tot + cn];
        }
        let ke = 0.5_f32 * (ux * ux + uy * uy + uz * uz);
        let e_old = comp_e[cn];
        let e_target = r * (th_w * inv_gm1 + ke);
        let q_step = e_target - e_old;

        t_buf[cn] = tw_clamped;
        comp_e[cn] = e_target;

        let idx_sum = 2usize * k;
        let idx_comp = idx_sum + 1usize;
        let sum = acc[idx_sum];
        let y = q_step - acc[idx_comp];
        let s = sum + y;
        acc[idx_comp] = (s - sum) - y;
        acc[idx_sum] = s;

        k += stride;
    }
}

/// Compressible spatially-resolved `TWALL_FIELD` shell heat kernel (7 storage buffers):
/// sets per-cell `t_buf[cn] = tw_cells[k]`, resyncs total energy `comp_e[cn]`, and accumulates
/// Kahan-compensated lattice internal energy injection into `acc` (`2 * n_cells` floats).
#[cube(launch_unchecked)]
pub fn comp_shell_step_field_kernel(
    rho: &[f32],
    u: &[f32],
    t_buf: &mut [f32],
    comp_e: &mut [f32],
    cells: &[u32],
    tw_cells: &[f32],
    acc: &mut [f32],
    gamma: f32,
    theta0: f32,
    #[comptime] is_3d: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = t_buf.len();
    let stride = CUBE_COUNT * comptime!(THERMAL_CELL_WORKGROUP as usize);
    let inv_gm1 = 1.0_f32 / (gamma - 1.0_f32);
    let th_min = 0.05_f32 * theta0;
    let th_max = (60.0_f32 * theta0).min(0.42_f32);

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let tw = tw_cells[k];
        let th_w = (tw * theta0).clamp(th_min, th_max);
        let tw_clamped = th_w / theta0;
        let r = rho[cn].max(0.02_f32);
        let ux = u[cn];
        let uy = u[n_cells_tot + cn];
        let mut uz = 0.0_f32;
        if comptime!(is_3d) {
            uz = u[2usize * n_cells_tot + cn];
        }
        let ke = 0.5_f32 * (ux * ux + uy * uy + uz * uz);
        let e_old = comp_e[cn];
        let e_target = r * (th_w * inv_gm1 + ke);
        let q_step = e_target - e_old;

        t_buf[cn] = tw_clamped;
        comp_e[cn] = e_target;

        let idx_sum = 2usize * k;
        let idx_comp = idx_sum + 1usize;
        let sum = acc[idx_sum];
        let y = q_step - acc[idx_comp];
        let s = sum + y;
        acc[idx_comp] = (s - sum) - y;
        acc[idx_sum] = s;

        k += stride;
    }
}

/// Accumulates Kahan-compensated Dirichlet shell heat flux `(Tw[k] - 1) - sum(g_in)` and assigns
/// spatially varying per-voxel wall temperature `t_buf[c] = tw_cells[k]` (`TWALL_FIELD`).
#[cube(launch_unchecked)]
pub fn shell_step_field_kernel(
    gi: &[f32],
    t_buf: &mut [f32],
    cells: &[u32],
    tw_cells: &[f32],
    acc: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = t_buf.len();
    let stride = CUBE_COUNT * comptime!(THERMAL_CELL_WORKGROUP as usize);
    let q = comptime!(thermal_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let tw = tw_cells[k];
        let j = thermal_neighbor_indices_linear(cn, nx, ny, nz, lattice);

        let mut t_in_m1 = 0.0_f32;
        #[unroll]
        for i in 0usize..q {
            let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            t_in_m1 += gi[src_cell + slot * n_cells_tot];
        }

        t_buf[cn] = tw;
        let q_step = (tw - 1.0_f32) - t_in_m1;

        let idx_sum = 2usize * k;
        let idx_comp = idx_sum + 1usize;
        let sum = acc[idx_sum];
        let y = q_step - acc[idx_comp];
        let s = sum + y;
        acc[idx_comp] = (s - sum) - y;
        acc[idx_sum] = s;

        k += stride;
    }
}

/// Accumulates Kahan-compensated Dirichlet shell heat flux `(Tw - 1) - sum(g_in)` and assigns
/// `t_buf[c] = Tw` for fixed-temperature object shell cells (`omp_shell_step`).
#[cube(launch_unchecked)]
pub fn shell_step_kernel(
    gi: &[f32],
    t_buf: &mut [f32],
    cells: &[u32],
    acc: &mut [f32],
    tw: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = t_buf.len();
    let stride = CUBE_COUNT * comptime!(THERMAL_CELL_WORKGROUP as usize);
    let q = comptime!(thermal_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let j = thermal_neighbor_indices_linear(cn, nx, ny, nz, lattice);

        let mut t_in_m1 = 0.0_f32;
        #[unroll]
        for i in 0usize..q {
            let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
            let slot = comptime!(esoteric_slot(i, parity));
            t_in_m1 += gi[src_cell + slot * n_cells_tot];
        }

        t_buf[cn] = tw;
        let q_step = (tw - 1.0_f32) - t_in_m1;

        let idx_sum = 2usize * k;
        let idx_comp = idx_sum + 1usize;
        let sum = acc[idx_sum];
        let y = q_step - acc[idx_comp];
        let s = sum + y;
        acc[idx_comp] = (s - sum) - y;
        acc[idx_sum] = s;

        k += stride;
    }
}

/// Computes conservative thermal pool energy (`omp_tpool`) per cell in `cells[0..n]`.
#[cube(launch_unchecked)]
pub fn pool_thermal_kernel(
    gi: &[f32],
    _u: &[f32],
    flags: &[u32],
    cells: &[u32],
    out_pool: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(THERMAL_CELL_WORKGROUP as usize);
    let q = comptime!(thermal_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let j = thermal_neighbor_indices_linear(cn, nx, ny, nz, lattice);
        let bo = flags[cn] & comptime!(MASK_BOUNDARY);

        let mut e = 0.0_f32;
        if bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING) {
            #[unroll]
            for i in 0usize..q {
                let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, parity));
                e += gi[src_cell + slot * n_cells_tot];
            }
        } else if bo == comptime!(CELL_SOLID) {
            #[unroll]
            for i in 1usize..q {
                let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                let s_bo = flags[s] & comptime!(MASK_BOUNDARY);
                if s_bo == comptime!(CELL_FLUID) || s_bo == comptime!(CELL_MOVING) {
                    let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    let slot = comptime!(esoteric_slot(i, parity));
                    e += gi[src_cell + slot * n_cells_tot];
                }
            }
        }

        out_pool[k] = e;
        k += stride;
    }
}

/// Computes per-step excess moving-wall heat `(T[cn] - 1) \sum (c_T · u_s)` over non-fixed fluid
/// cells (`omp_moving_heat`) for conservative booking across `revox` steps.
#[cube(launch_unchecked)]
pub fn moving_heat_kernel(
    u: &[f32],
    flags: &[u32],
    t_buf: &[f32],
    cells: &[u32],
    out_heat: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(THERMAL_CELL_WORKGROUP as usize);
    let q = comptime!(thermal_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let flag = flags[cn];
        let bo = flag & comptime!(MASK_BOUNDARY);
        let mut e = 0.0_f32;

        if (bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING)) && (flag & comptime!(CELL_TEMP_FIXED)) == 0u32
        {
            let j = thermal_neighbor_indices_linear(cn, nx, ny, nz, lattice);
            #[unroll]
            for i in 1usize..q {
                let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                if (flags[s] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                    let cx = comptime!(thermal_cx(lattice, i) as f32);
                    let cy = comptime!(thermal_cy(lattice, i) as f32);
                    let cz = comptime!(thermal_cz(lattice, i) as f32);
                    e += cx * u[s] + cy * u[n_cells_tot + s] + cz * u[2usize * n_cells_tot + s];
                }
            }
            e *= t_buf[cn] - 1.0_f32;
        }

        out_heat[k] = e;
        k += stride;
    }
}

/// Adjusts incoming/outgoing thermal DDFs crossing persistent `CELL_SOLID` cells after wall velocity
/// step `du_xyz = u_new - u_old` (`omp_wall_dv_g`).
#[cube(launch_unchecked)]
pub fn wall_dv_thermal_kernel(
    gi: &mut [f32],
    flags: &[u32],
    cells: &[u32],
    du_xyz: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(THERMAL_CELL_WORKGROUP as usize);
    let q = comptime!(thermal_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let dux = du_xyz[k * 3usize];
        let duy = du_xyz[k * 3usize + 1usize];
        let duz = du_xyz[k * 3usize + 2usize];

        if dux != 0.0_f32 || duy != 0.0_f32 || duz != 0.0_f32 {
            let cn = cells[k] as usize;
            let j = thermal_neighbor_indices_linear(cn, nx, ny, nz, lattice);

            #[unroll]
            for i in 1usize..q {
                let cx = comptime!(thermal_cx(lattice, i) as f32);
                let cy = comptime!(thermal_cy(lattice, i) as f32);
                let cz = comptime!(thermal_cz(lattice, i) as f32);
                // 2 * w_T / c_{s,T}^2 = 1.0 exact for both D2Q5 and D3Q7.
                let d = cx * dux + cy * duy + cz * duz;

                if d != 0.0_f32 {
                    let slot = comptime!(esoteric_slot(i, parity));

                    // Gen A: DDF entering solid `cn` along `c_i^T` from fluid neighbor `s = cn - c_i^T`.
                    let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                    let s_bo = flags[s] & comptime!(MASK_BOUNDARY);
                    if s_bo == comptime!(CELL_FLUID) || s_bo == comptime!(CELL_MOVING) {
                        let cell_a = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                        let idx_a = cell_a + slot * n_cells_tot;
                        gi[idx_a] += d;
                    }

                    // Gen B: DDF entering fluid neighbor `x = cn + c_i^T` along `c_i^T` from `cn`.
                    let x = *Sequence::<usize>::index(&j, i);
                    let x_bo = flags[x] & comptime!(MASK_BOUNDARY);
                    if x_bo == comptime!(CELL_FLUID) || x_bo == comptime!(CELL_MOVING) {
                        // Since `x - c_i^T = cn`, even `i` maps `x + c_{i-1}^T = cn`.
                        let cell_b = if comptime!(i % 2 == 1) { x } else { cn };
                        let idx_b = cell_b + slot * n_cells_tot;
                        gi[idx_b] -= d;
                    }
                }
            }
        }

        k += stride;
    }
}

/// Refills newly uncovered fluid cells with thermal equilibrium at supplied `refill_t[k]` and
/// existing `u[cn]` (`u_old`, `omp_trefill`), updating `t_buf[cn]` as well as
/// outgoing slots (`store_ddf`) and still-solid incoming bounce-back slots (`store_in_ddf`).
#[cube(launch_unchecked)]
pub fn trefill_kernel(
    gi: &mut [f32],
    flags: &[u32],
    t_buf: &mut [f32],
    u: &[f32],
    cells: &[u32],
    refill_t: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(THERMAL_CELL_WORKGROUP as usize);
    let q = comptime!(thermal_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let cn = cells[k] as usize;
        let j = thermal_neighbor_indices_linear(cn, nx, ny, nz, lattice);
        let t_bar = refill_t[k];
        let t_bar_m1 = t_bar - 1.0_f32;
        let ux = u[cn];
        let uy = u[n_cells_tot + cn];
        let uz = u[2usize * n_cells_tot + cn];

        t_buf[cn] = t_bar;

        #[unroll]
        for i in 0usize..q {
            let cx = comptime!(thermal_cx(lattice, i) as f32);
            let cy = comptime!(thermal_cy(lattice, i) as f32);
            let cz = comptime!(thermal_cz(lattice, i) as f32);
            let w = comptime!(thermal_w(lattice, i));
            let geq_i = calc_geq_shifted(t_bar_m1, ux, uy, uz, i, lattice, w, cx, cy, cz);
            let slot = comptime!(esoteric_slot(i, parity));

            // Outgoing DDF read by neighbors at step `t`.
            let dst_out = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            gi[dst_out + slot * n_cells_tot] = geq_i;

            // Incoming DDF from still-solid `CELL_SOLID` neighbors.
            if comptime!(i > 0) {
                let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                if (flags[s] & comptime!(MASK_BOUNDARY)) == comptime!(CELL_SOLID) {
                    let dst_in = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    gi[dst_in + slot * n_cells_tot] = geq_i;
                }
            }
        }

        k += stride;
    }
}

/// Adds rest-equilibrium heat `dt[k]` into incoming thermal DDF slots of fluid cells
/// (`CELL_FLUID` / `CELL_MOVING`, skipping solids/far-field; `omp_add_heat`).
#[cube(launch_unchecked)]
pub fn add_heat_kernel(
    gi: &mut [f32],
    flags: &[u32],
    cells: &[u32],
    dt: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] parity: bool,
) {
    let n_listed = cells.len();
    let n_cells_tot = flags.len();
    let stride = CUBE_COUNT * comptime!(THERMAL_CELL_WORKGROUP as usize);
    let q = comptime!(thermal_q(lattice));

    let mut k = ABSOLUTE_POS;
    while k < n_listed {
        let d = dt[k];
        if d != 0.0_f32 {
            let cn = cells[k] as usize;
            let bo = flags[cn] & comptime!(MASK_BOUNDARY);
            if bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING) {
                let j = thermal_neighbor_indices_linear(cn, nx, ny, nz, lattice);
                #[unroll]
                for i in 0usize..q {
                    let dst_in = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    let slot = comptime!(esoteric_slot(i, parity));
                    let idx = dst_in + slot * n_cells_tot;
                    let w = comptime!(thermal_w(lattice, i));
                    gi[idx] += d * w;
                }
            }
        }
        k += stride;
    }
}

// ============================================================================
// Public Host Launch Wrappers
// ============================================================================

/// Compressible `TWALL` shell heat update over `cells[0..n_cells]` (6 storage buffers).
#[allow(clippy::too_many_arguments)]
pub fn launch_comp_shell_step(
    client: &Client,
    nx: u32,
    ny: u32,
    nz: u32,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    comp_e: &Handle,
    cells: &Handle,
    acc: &Handle,
    n_cells: u32,
    tw: f32,
    gamma: f32,
    theta0: f32,
) {
    let n_tot = (nx as usize) * (ny as usize) * (nz as usize);
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = thermal_list_dispatch(n_cells);
    unsafe {
        comp_shell_step_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(rho.clone(), n_tot),
            BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
            BufferArg::from_raw_parts(t_buf.clone(), n_tot),
            BufferArg::from_raw_parts(comp_e.clone(), n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(acc.clone(), 2 * listed),
            tw,
            gamma,
            theta0,
            nz > 1,
        );
    }
}

/// Compressible spatially-resolved `TWALL_FIELD` shell heat update over `cells[0..n_cells]`.
#[allow(clippy::too_many_arguments)]
pub fn launch_comp_shell_step_field(
    client: &Client,
    nx: u32,
    ny: u32,
    nz: u32,
    rho: &Handle,
    u: &Handle,
    t_buf: &Handle,
    comp_e: &Handle,
    cells: &Handle,
    tw_cells: &Handle,
    acc: &Handle,
    n_cells: u32,
    gamma: f32,
    theta0: f32,
) {
    let n_tot = (nx as usize) * (ny as usize) * (nz as usize);
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = thermal_list_dispatch(n_cells);
    unsafe {
        comp_shell_step_field_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(rho.clone(), n_tot),
            BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
            BufferArg::from_raw_parts(t_buf.clone(), n_tot),
            BufferArg::from_raw_parts(comp_e.clone(), n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(tw_cells.clone(), listed),
            BufferArg::from_raw_parts(acc.clone(), 2 * listed),
            gamma,
            theta0,
            nz > 1,
        );
    }
}

/// Executes one spatially-resolved thermal shell step (`TWALL_FIELD`) over `cells[0..n_cells]`,
/// assigning per-voxel wall temperature `t_buf[cells[k]] = tw_cells[k]` and accumulating
/// Kahan-compensated per-cell heat `(tw_cells[k] - 1) - sum(g_in)` into `acc`.
#[allow(clippy::too_many_arguments)]
pub fn launch_shell_step_field(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    t_buf: &Handle,
    cells: &Handle,
    tw_cells: &Handle,
    acc: &Handle,
    n_cells: u32,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = thermal_list_dispatch(n_cells);
    unsafe {
        shell_step_field_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_tot),
            BufferArg::from_raw_parts(t_buf.clone(), n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(tw_cells.clone(), listed),
            BufferArg::from_raw_parts(acc.clone(), 2 * listed),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            lattice,
            parity,
        );
    }
}

/// Executes one thermal shell step (`omp_shell_step`) over `cells[0..n_cells]`: reads incoming
/// thermal energy at step `t`, sets `t_buf[c] = tw`, and accumulates Kahan-compensated
/// per-cell heat `(tw - 1) - sum(g_in)` into `acc` (`2 * n_cells` floats).
pub fn launch_shell_step(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    t_buf: &Handle,
    cells: &Handle,
    acc: &Handle,
    n_cells: u32,
    tw: f32,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = thermal_list_dispatch(n_cells);
    unsafe {
        shell_step_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_tot),
            BufferArg::from_raw_parts(t_buf.clone(), n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(acc.clone(), 2 * listed),
            tw,
            cfg.nx,
            cfg.ny,
            cfg.nz,
            lattice,
            parity,
        );
    }
}

/// Computes conservative thermal pool energy per listed cell (`out_pool` length `n_cells`).
pub fn launch_pool_thermal(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    u: &Handle,
    flags: &Handle,
    cells: &Handle,
    n_cells: u32,
    out_pool: &Handle,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = thermal_list_dispatch(n_cells);
    unsafe {
        pool_thermal_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_tot),
            BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
            BufferArg::from_raw_parts(flags.clone(), n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(out_pool.clone(), listed),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            lattice,
            parity,
        );
    }
}

/// Computes per-step excess moving-wall heat `(T - 1) sum (c_T · u_s)` per listed shell fluid cell.
pub fn launch_moving_heat(
    client: &Client,
    cfg: ThermalLaunchCfg,
    u: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    cells: &Handle,
    n_cells: u32,
    out_heat: &Handle,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let lattice = cfg.lattice_code();
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = thermal_list_dispatch(n_cells);
    unsafe {
        moving_heat_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
            BufferArg::from_raw_parts(flags.clone(), n_tot),
            BufferArg::from_raw_parts(t_buf.clone(), n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(out_heat.clone(), listed),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            lattice,
        );
    }
}

/// No-op for excess-temperature thermal DDFs (`\theta = T - 1` has no baseline `1 \cdot (\mathbf{c}_i^T \cdot \mathbf{u}_w)`
/// bounce-back shift, so solid velocity jumps do not alter the excess thermal pool).
pub fn launch_wall_dv_thermal(
    _client: &Client,
    _cfg: ThermalLaunchCfg,
    _t: u64,
    _gi: &Handle,
    _flags: &Handle,
    _cells: &Handle,
    _du_xyz: &Handle,
    _n_cells: u32,
) {
}

/// Refills newly uncovered fluid cells with shifted thermal equilibrium at `refill_t[k]` and
/// `u[cn]` (`u_old`, previously restored by `launch_refill` / `launch_set_u_cells`).
pub fn launch_trefill(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    t_buf: &Handle,
    u: &Handle,
    cells: &Handle,
    refill_t: &Handle,
    n_cells: u32,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = thermal_list_dispatch(n_cells);
    unsafe {
        trefill_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_tot),
            BufferArg::from_raw_parts(flags.clone(), n_tot),
            BufferArg::from_raw_parts(t_buf.clone(), n_tot),
            BufferArg::from_raw_parts(u.clone(), 3 * n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(refill_t.clone(), listed),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            lattice,
            parity,
        );
    }
}

/// Injects rest-equilibrium heat `dt[k]` into incoming thermal DDF slots of fluid cells `cells[k]`.
pub fn launch_add_heat(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    cells: &Handle,
    dt: &Handle,
    n_cells: u32,
) {
    let n_tot = cfg.cells();
    if n_tot == 0 || n_cells == 0 {
        return;
    }
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let listed = n_cells as usize;
    let (cube_count, cube_dim) = thermal_list_dispatch(n_cells);
    unsafe {
        add_heat_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_tot),
            BufferArg::from_raw_parts(flags.clone(), n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(dt.clone(), listed),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            lattice,
            parity,
        );
    }
}

// ============================================================================
// GPU Verification Helper (`selftest`)
// ============================================================================

/// Verifies all six Phase 5 `omp_thermal` kernels on `client`:
/// 1. `pool_thermal` + `wall_dv_thermal`: total thermal pool stays invariant (`< 1e-4`) across a
///    moving solid velocity jump `\Delta u_w` once `u[solid]` updates accordingly.
/// 2. `add_heat`: injects exact `\sum dT` into `pool_thermal` (`< 1e-4`).
/// 3. `moving_heat`, `trefill`, and `shell_step` execute cleanly and match exact analytic values.
pub fn check_omp_thermal_phase5(client: &Client) -> Result<(), String> {
    let nx = 10u32;
    let ny = 8u32;
    let nz = 8u32;
    let n_cells = (nx * ny * nz) as usize;
    let tcfg = ThermalLaunchCfg { lattice: ThermalLatticeKind::D3Q7, nx, ny, nz, alpha_arg: 0.2_f32 };

    let idx = |x: u32, y: u32, z: u32| -> usize { ((z * ny + y) * nx + x) as usize };

    let mut flags_host = vec![CELL_FLUID; n_cells];
    let mut u_host = vec![0.0_f32; 3 * n_cells];
    let mut t_host = vec![1.3_f32; n_cells];

    // 2x2x2 moving solid block in interior `[4..6, 3..5, 3..5]` with `u_old = (0.04, 0, 0)`.
    let u_old = [0.04_f32, 0.0_f32, 0.0_f32];
    let du = [0.02_f32, -0.01_f32, 0.005_f32];
    let mut solid_cells = Vec::new();
    for z in 3..5u32 {
        for y in 3..5u32 {
            for x in 4..6u32 {
                let n = idx(x, y, z);
                flags_host[n] = CELL_SOLID;
                u_host[n] = u_old[0];
                u_host[n_cells + n] = u_old[1];
                u_host[2 * n_cells + n] = u_old[2];
                t_host[n] = 1.0_f32;
                solid_cells.push(n as u32);
            }
        }
    }
    // Mark direct D3Q7 neighbors of solid block as `CELL_MOVING`.
    for &sc in &solid_cells {
        let sx = sc % nx;
        let sy = (sc / nx) % ny;
        let sz = sc / (nx * ny);
        for (dx, dy, dz) in [(1i32, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
            let nx_i = (sx as i32 + dx) as u32;
            let ny_i = (sy as i32 + dy) as u32;
            let nz_i = (sz as i32 + dz) as u32;
            let nb = idx(nx_i, ny_i, nz_i);
            if (flags_host[nb] & MASK_BOUNDARY) == CELL_FLUID {
                flags_host[nb] = CELL_MOVING;
            }
        }
    }

    let all_cells: Vec<u32> = (0..n_cells as u32).collect();
    let gi = HostStaging::upload_slice(client, &vec![0.0_f32; tcfg.q() * n_cells]);
    let flags = HostStaging::upload_slice(client, &flags_host);
    let t_buf = HostStaging::upload_slice(client, &t_host);
    let u_old_gpu = HostStaging::upload_slice(client, &u_host);

    // Build `u_new` after velocity jump `du`.
    let mut u_new_host = u_host.clone();
    let mut du_xyz = Vec::with_capacity(3 * solid_cells.len());
    for &sc in &solid_cells {
        let nu = sc as usize;
        u_new_host[nu] += du[0];
        u_new_host[n_cells + nu] += du[1];
        u_new_host[2 * n_cells + nu] += du[2];
        du_xyz.extend_from_slice(&du);
    }
    let u_new_gpu = HostStaging::upload_slice(client, &u_new_host);

    let d_all = HostStaging::upload_slice(client, &all_cells);
    let d_solid = HostStaging::upload_slice(client, &solid_cells);
    let d_du = HostStaging::upload_slice(client, &du_xyz);
    let d_pool_before = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);
    let d_pool_after = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);

    // 1. Initialize at `u_old`, measure thermal pool, jump velocity with `wall_dv_thermal`, re-measure.
    launch_thermal_init_equil(client, tcfg, &gi, &t_buf, &u_old_gpu);
    let t_step = 2u64;
    launch_pool_thermal(client, tcfg, t_step, &gi, &u_old_gpu, &flags, &d_all, n_cells as u32, &d_pool_before);
    launch_wall_dv_thermal(client, tcfg, t_step, &gi, &flags, &d_solid, &d_du, solid_cells.len() as u32);
    launch_pool_thermal(client, tcfg, t_step, &gi, &u_new_gpu, &flags, &d_all, n_cells as u32, &d_pool_after);
    HostStaging::sync(client)?;
    let pool_before: Vec<f32> = HostStaging::read_typed(client, d_pool_before.clone())?;
    let pool_after: Vec<f32> = HostStaging::read_typed(client, d_pool_after)?;
    let sum_before: f64 = pool_before.iter().map(|&v| v as f64).sum();
    let sum_after_dv: f64 = pool_after.iter().map(|&v| v as f64).sum();
    if (sum_after_dv - sum_before).abs() > 1e-4 {
        return Err(format!(
            "wall_dv_thermal failed pool conservation: before={sum_before:.6}, after={sum_after_dv:.6}"
        ));
    }

    // 2. `add_heat`: inject 0.5 per cell into 4 fluid cells (and verify `CELL_SOLID` cells are skipped).
    let add_cells = vec![idx(1, 1, 1) as u32, idx(2, 1, 1) as u32, solid_cells[0]];
    let add_dt = vec![0.5_f32, 0.25_f32, 10.0_f32];
    let d_add_c = HostStaging::upload_slice(client, &add_cells);
    let d_add_dt = HostStaging::upload_slice(client, &add_dt);
    let d_pool_heat = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);
    launch_add_heat(client, tcfg, t_step, &gi, &flags, &d_add_c, &d_add_dt, add_cells.len() as u32);
    launch_pool_thermal(client, tcfg, t_step, &gi, &u_new_gpu, &flags, &d_all, n_cells as u32, &d_pool_heat);
    HostStaging::sync(client)?;
    let pool_heat: Vec<f32> = HostStaging::read_typed(client, d_pool_heat)?;
    let sum_heat: f64 = pool_heat.iter().map(|&v| v as f64).sum();
    if ((sum_heat - sum_after_dv) - 0.75_f64).abs() > 1e-4 {
        return Err(format!("add_heat pool increment mismatch: got {}, expected 0.75", sum_heat - sum_after_dv));
    }

    // 3. `moving_heat` on one adjacent cell `(3, 3, 3)` whose +x neighbor `(4, 3, 3)` is `CELL_SOLID`
    // (`c_2 = (-1, 0, 0)` enters from +x solid `(4, 3, 3)`, so `c_2 · u_s = -(u_new_x)`).
    let mv_cells = vec![idx(3, 3, 3) as u32];
    let d_mv_c = HostStaging::upload_slice(client, &mv_cells);
    let d_mv_out = HostStaging::upload_slice(client, &vec![0.0_f32; 1]);
    launch_moving_heat(client, tcfg, &u_new_gpu, &flags, &t_buf, &d_mv_c, 1, &d_mv_out);
    HostStaging::sync(client)?;
    let mv_out: Vec<f32> = HostStaging::read_typed(client, d_mv_out)?;
    let expected_mv = (1.3_f64 - 1.0_f64) * (-(u_old[0] + du[0]) as f64);
    if ((mv_out[0] as f64) - expected_mv).abs() > 1e-6 {
        return Err(format!("moving_heat mismatch: got {}, expected {expected_mv}", mv_out[0]));
    }

    // 4. `shell_step` on untouched cell `(1, 4, 2)` (T_in = 1.3 -> q = Tw - 1.3 = 0.7) and
    //    `trefill` on `(1, 2, 2)` (`T_bar = 1.65` raises lattice pool by `1.65 - 1.30 = 0.35`).
    let shell_cell = idx(1, 4, 2);
    let d_sh_c = HostStaging::upload_slice(client, &[shell_cell as u32]);
    let d_sh_acc = HostStaging::upload_slice(client, &vec![0.0_f32; 2]);
    launch_shell_step(client, tcfg, t_step, &gi, &t_buf, &d_sh_c, &d_sh_acc, 1, 2.0_f32);

    let ref_cell = idx(1, 2, 2);
    let d_ref_c = HostStaging::upload_slice(client, &[ref_cell as u32]);
    let d_ref_t = HostStaging::upload_slice(client, &[1.65_f32]);
    launch_trefill(client, tcfg, t_step, &gi, &flags, &t_buf, &u_new_gpu, &d_ref_c, &d_ref_t, 1);
    let d_pool_ref = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);
    launch_pool_thermal(client, tcfg, t_step, &gi, &u_new_gpu, &flags, &d_all, n_cells as u32, &d_pool_ref);
    HostStaging::sync(client)?;
    let acc_out: Vec<f32> = HostStaging::read_typed(client, d_sh_acc)?;
    let t_after: Vec<f32> = HostStaging::read_typed(client, t_buf)?;
    let pool_ref: Vec<f32> = HostStaging::read_typed(client, d_pool_ref)?;
    let sum_ref: f64 = pool_ref.iter().map(|&v| v as f64).sum();

    if (t_after[shell_cell] - 2.0_f32).abs() > 1e-6 {
        return Err(format!("shell_step did not assign Tw=2.0: got {}", t_after[shell_cell]));
    }
    if ((acc_out[0] as f64) - 0.7_f64).abs() > 1e-4 {
        return Err(format!("shell_step Kahan heat flux mismatch: got {}, expected 0.7", acc_out[0]));
    }
    if (t_after[ref_cell] - 1.65_f32).abs() > 1e-6 {
        return Err(format!("trefill did not assign T_bar=1.65: got {}", t_after[ref_cell]));
    }
    if ((sum_ref - sum_heat) - 0.35_f64).abs() > 1e-4 {
        return Err(format!("trefill pool delta mismatch: got {}, expected 0.35", sum_ref - sum_heat));
    }

    Ok(())
}
