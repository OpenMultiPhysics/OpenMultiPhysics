//! Clean-room CubeCL implementations of all six thermal OpenMultiPhysics (`omp_ibm.cl`)
//! moving-body and thermal-shell kernels for both `D2Q5` and `D3Q7` lattices:
//!
//! 1. [`launch_shell_step`] (`omp_shell_step`): Kahan-compensated per-step heat flux accumulator and
//!    wall temperature assignment `T[c] = Tw` on `TYPE_T` object thermal shell cells.
//! 2. [`launch_pool_thermal`] (`omp_tpool`): conservative thermal pool (fluid incoming temperatures
//!    with `T = 1` moving-wall bounce-back + reflected solid-transit thermal DDFs).
//! 3. [`launch_moving_heat`] (`omp_moving_heat`): per-step excess moving-wall heat `(T - 1) (c_T · u_s)`
//!    accumulated beyond the `T_0 = 1` reference baseline per re-voxelization block (OMP Alteration 3).
//! 4. [`launch_wall_dv_thermal`] (`omp_wall_dv_g`): continuity adjustment of solid-transit thermal DDFs
//!    under persistent `TYPE_S` wall velocity step `\Delta u_w = u_{\text{new}} - u_{\text{old}}`.
//! 5. [`launch_trefill`] (`omp_trefill`): equilibrium refill of newly uncovered fluid cells at
//!    supplied neighbor-averaged temperature `T_refill` and `u_old`.
//! 6. [`launch_add_heat`] (`omp_add_heat`): conservative rest-equilibrium heat injection `dT[k]` into
//!    active fluid cells (`CELL_FLUID` / `TYPE_MS`).
//!
//! All six kernels reuse the Esoteric Pull slot bijection (`esoteric_slot`, `load_neighbor_idx`,
//! `store_neighbor_idx`) and thermal equilibrium helpers from `crate::kernels::thermal` cleanly for
//! both `D2Q5` (`Q = 5`) and `D3Q7` (`Q = 7`), noting that `2 * w_i^T / c_{s,T}^2 = 1.0` holds
//! identically for all non-rest directions in both lattices (`w_i^T = 1/8`, `c_{s,T}^2 = 1/4`).

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{CELL_FLUID, TYPE_BO, TYPE_MS, TYPE_S, TYPE_T};
use crate::gpu::staging::HostStaging;
use crate::kernels::core::{esoteric_slot, load_neighbor_idx, store_neighbor_idx};
use crate::kernels::thermal::{
    THERMAL_CELL_WORKGROUP, ThermalLaunchCfg, calc_geq_shifted, compute_thermal_neighbors_linear,
    launch_thermal_init_equil, thermal_cx, thermal_cy, thermal_cz, thermal_list_dispatch, thermal_q,
    thermal_w,
};
use crate::lattice::{ThermalLatticeKind, opposite};

/// Accumulates Kahan-compensated Dirichlet shell heat flux `(Tw - 1) - sum(g_in)` and assigns
/// `t_buf[c] = Tw` for fixed-temperature object shell cells (`omp_ibm.cl::omp_shell_step`).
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
        let j = compute_thermal_neighbors_linear(cn, nx, ny, nz, lattice);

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

/// Computes conservative thermal pool energy (`omp_ibm.cl::omp_tpool`) per cell in `cells[0..n]`.
#[cube(launch_unchecked)]
pub fn pool_thermal_kernel(
    gi: &[f32],
    u: &[f32],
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
        let j = compute_thermal_neighbors_linear(cn, nx, ny, nz, lattice);
        let bo = flags[cn] & comptime!(TYPE_BO);

        let mut e = 0.0_f32;
        if bo == comptime!(CELL_FLUID) || bo == comptime!(TYPE_MS) {
            #[unroll]
            for i in 0usize..q {
                let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                let slot = comptime!(esoteric_slot(i, parity));
                let g_val = gi[src_cell + slot * n_cells_tot] + comptime!(thermal_w(lattice, i));
                e += g_val;

                if comptime!(i > 0) {
                    let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                    if (flags[s] & comptime!(TYPE_BO)) == comptime!(TYPE_S) {
                        let cx = comptime!(thermal_cx(lattice, i) as f32);
                        let cy = comptime!(thermal_cy(lattice, i) as f32);
                        let cz = comptime!(thermal_cz(lattice, i) as f32);
                        let cu = cx * u[s]
                            + cy * u[n_cells_tot + s]
                            + cz * u[2usize * n_cells_tot + s];
                        e += cu;
                    }
                }
            }
        } else if bo == comptime!(TYPE_S) {
            let ux = u[cn];
            let uy = u[n_cells_tot + cn];
            let uz = u[2usize * n_cells_tot + cn];
            #[unroll]
            for i in 1usize..q {
                let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                let s_bo = flags[s] & comptime!(TYPE_BO);
                if s_bo == comptime!(CELL_FLUID) || s_bo == comptime!(TYPE_MS) {
                    let src_cell = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    let slot = comptime!(esoteric_slot(i, parity));
                    let cx = comptime!(thermal_cx(lattice, i) as f32);
                    let cy = comptime!(thermal_cy(lattice, i) as f32);
                    let cz = comptime!(thermal_cz(lattice, i) as f32);
                    let cu = cx * ux + cy * uy + cz * uz;
                    e += gi[src_cell + slot * n_cells_tot] + comptime!(thermal_w(lattice, i)) - cu;
                }
            }
        }

        out_pool[k] = e;
        k += stride;
    }
}

/// Computes per-step excess moving-wall heat `(T[cn] - 1) \sum (c_T · u_s)` over non-fixed fluid
/// cells (`omp_ibm.cl::omp_moving_heat`) for OMP Alteration 3 conservative booking across `revox`.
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
        let bo = flag & comptime!(TYPE_BO);
        let mut e = 0.0_f32;

        if (bo == comptime!(CELL_FLUID) || bo == comptime!(TYPE_MS))
            && (flag & comptime!(TYPE_T)) == 0u32
        {
            let j = compute_thermal_neighbors_linear(cn, nx, ny, nz, lattice);
            #[unroll]
            for i in 1usize..q {
                let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                if (flags[s] & comptime!(TYPE_BO)) == comptime!(TYPE_S) {
                    let cx = comptime!(thermal_cx(lattice, i) as f32);
                    let cy = comptime!(thermal_cy(lattice, i) as f32);
                    let cz = comptime!(thermal_cz(lattice, i) as f32);
                    e += cx * u[s]
                        + cy * u[n_cells_tot + s]
                        + cz * u[2usize * n_cells_tot + s];
                }
            }
            e *= t_buf[cn] - 1.0_f32;
        }

        out_heat[k] = e;
        k += stride;
    }
}

/// Adjusts incoming/outgoing thermal DDFs crossing persistent `TYPE_S` cells after wall velocity
/// step `du_xyz = u_new - u_old` (`omp_ibm.cl::omp_wall_dv_g`).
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
            let j = compute_thermal_neighbors_linear(cn, nx, ny, nz, lattice);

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
                    let s_bo = flags[s] & comptime!(TYPE_BO);
                    if s_bo == comptime!(CELL_FLUID) || s_bo == comptime!(TYPE_MS) {
                        let cell_a =
                            *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                        let idx_a = cell_a + slot * n_cells_tot;
                        gi[idx_a] += d;
                    }

                    // Gen B: DDF entering fluid neighbor `x = cn + c_i^T` along `c_i^T` from `cn`.
                    let x = *Sequence::<usize>::index(&j, i);
                    let x_bo = flags[x] & comptime!(TYPE_BO);
                    if x_bo == comptime!(CELL_FLUID) || x_bo == comptime!(TYPE_MS) {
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
/// existing `u[cn]` (`u_old`, `omp_ibm.cl::omp_trefill`), updating `t_buf[cn]` as well as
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
        let j = compute_thermal_neighbors_linear(cn, nx, ny, nz, lattice);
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
            let geq_i = calc_geq_shifted(t_bar_m1, t_bar, ux, uy, uz, w, cx, cy, cz);
            let slot = comptime!(esoteric_slot(i, parity));

            // Outgoing DDF read by neighbors at step `t`.
            let dst_out = *Sequence::<usize>::index(&j, comptime!(store_neighbor_idx(i)));
            gi[dst_out + slot * n_cells_tot] = geq_i;

            // Incoming DDF from still-solid `TYPE_S` neighbors.
            if comptime!(i > 0) {
                let s = *Sequence::<usize>::index(&j, comptime!(opposite(i)));
                if (flags[s] & comptime!(TYPE_BO)) == comptime!(TYPE_S) {
                    let dst_in = *Sequence::<usize>::index(&j, comptime!(load_neighbor_idx(i)));
                    gi[dst_in + slot * n_cells_tot] = geq_i;
                }
            }
        }

        k += stride;
    }
}

/// Adds rest-equilibrium heat `dt[k]` into incoming thermal DDF slots of fluid cells
/// (`CELL_FLUID` / `TYPE_MS`, skipping solids/far-field; `omp_ibm.cl::omp_add_heat`).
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
            let bo = flags[cn] & comptime!(TYPE_BO);
            if bo == comptime!(CELL_FLUID) || bo == comptime!(TYPE_MS) {
                let j = compute_thermal_neighbors_linear(cn, nx, ny, nz, lattice);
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

/// Executes one thermal shell step (`omp_shell_step`) over `cells[0..n_cells]`: reads incoming
/// thermal energy at step `t`, sets `t_buf[c] = tw`, and accumulates Kahan-compensated
/// per-cell heat `(tw - 1) - sum(g_in)` into `acc` (`2 * n_cells` floats).
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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

/// Adjusts solid-transit thermal DDFs across persistent `TYPE_S` cells after `du_xyz = u_new - u_old`.
#[allow(clippy::too_many_arguments)]
pub fn launch_wall_dv_thermal(
    client: &Client,
    cfg: ThermalLaunchCfg,
    t: u64,
    gi: &Handle,
    flags: &Handle,
    cells: &Handle,
    du_xyz: &Handle,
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
        wall_dv_thermal_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gi.clone(), q * n_tot),
            BufferArg::from_raw_parts(flags.clone(), n_tot),
            BufferArg::from_raw_parts(cells.clone(), listed),
            BufferArg::from_raw_parts(du_xyz.clone(), 3 * listed),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            lattice,
            parity,
        );
    }
}

/// Refills newly uncovered fluid cells with shifted thermal equilibrium at `refill_t[k]` and
/// `u[cn]` (`u_old`, previously restored by `launch_refill` / `launch_set_u_cells`).
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
    let tcfg = ThermalLaunchCfg {
        lattice: ThermalLatticeKind::D3Q7,
        nx,
        ny,
        nz,
        alpha_arg: 0.2_f32,
    };

    let idx = |x: u32, y: u32, z: u32| -> usize {
        ((z * ny + y) * nx + x) as usize
    };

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
                flags_host[n] = TYPE_S;
                u_host[n] = u_old[0];
                u_host[n_cells + n] = u_old[1];
                u_host[2 * n_cells + n] = u_old[2];
                t_host[n] = 1.0_f32;
                solid_cells.push(n as u32);
            }
        }
    }
    // Mark direct D3Q7 neighbors of solid block as `TYPE_MS`.
    for &sc in &solid_cells {
        let sx = sc % nx;
        let sy = (sc / nx) % ny;
        let sz = sc / (nx * ny);
        for (dx, dy, dz) in [(1i32, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
            let nx_i = (sx as i32 + dx) as u32;
            let ny_i = (sy as i32 + dy) as u32;
            let nz_i = (sz as i32 + dz) as u32;
            let nb = idx(nx_i, ny_i, nz_i);
            if (flags_host[nb] & TYPE_BO) == CELL_FLUID {
                flags_host[nb] = TYPE_MS;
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
    launch_pool_thermal(
        client,
        tcfg,
        t_step,
        &gi,
        &u_old_gpu,
        &flags,
        &d_all,
        n_cells as u32,
        &d_pool_before,
    );
    launch_wall_dv_thermal(
        client,
        tcfg,
        t_step,
        &gi,
        &flags,
        &d_solid,
        &d_du,
        solid_cells.len() as u32,
    );
    launch_pool_thermal(
        client,
        tcfg,
        t_step,
        &gi,
        &u_new_gpu,
        &flags,
        &d_all,
        n_cells as u32,
        &d_pool_after,
    );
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

    // 2. `add_heat`: inject 0.5 per cell into 4 fluid cells (and verify `TYPE_S` cells are skipped).
    let add_cells = vec![idx(1, 1, 1) as u32, idx(2, 1, 1) as u32, solid_cells[0]];
    let add_dt = vec![0.5_f32, 0.25_f32, 10.0_f32];
    let d_add_c = HostStaging::upload_slice(client, &add_cells);
    let d_add_dt = HostStaging::upload_slice(client, &add_dt);
    let d_pool_heat = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);
    launch_add_heat(
        client,
        tcfg,
        t_step,
        &gi,
        &flags,
        &d_add_c,
        &d_add_dt,
        add_cells.len() as u32,
    );
    launch_pool_thermal(
        client,
        tcfg,
        t_step,
        &gi,
        &u_new_gpu,
        &flags,
        &d_all,
        n_cells as u32,
        &d_pool_heat,
    );
    HostStaging::sync(client)?;
    let pool_heat: Vec<f32> = HostStaging::read_typed(client, d_pool_heat)?;
    let sum_heat: f64 = pool_heat.iter().map(|&v| v as f64).sum();
    if ((sum_heat - sum_after_dv) - 0.75_f64).abs() > 1e-4 {
        return Err(format!(
            "add_heat pool increment mismatch: got {}, expected 0.75",
            sum_heat - sum_after_dv
        ));
    }

    // 3. `moving_heat` on one adjacent cell `(3, 3, 3)` whose +x neighbor `(4, 3, 3)` is `TYPE_S`
    // (`c_2 = (-1, 0, 0)` enters from +x solid `(4, 3, 3)`, so `c_2 · u_s = -(u_new_x)`).
    let mv_cells = vec![idx(3, 3, 3) as u32];
    let d_mv_c = HostStaging::upload_slice(client, &mv_cells);
    let d_mv_out = HostStaging::upload_slice(client, &vec![0.0_f32; 1]);
    launch_moving_heat(client, tcfg, &u_new_gpu, &flags, &t_buf, &d_mv_c, 1, &d_mv_out);
    HostStaging::sync(client)?;
    let mv_out: Vec<f32> = HostStaging::read_typed(client, d_mv_out)?;
    let expected_mv = (1.3_f64 - 1.0_f64) * (-(u_old[0] + du[0]) as f64);
    if ((mv_out[0] as f64) - expected_mv).abs() > 1e-6 {
        return Err(format!(
            "moving_heat mismatch: got {}, expected {expected_mv}",
            mv_out[0]
        ));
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
    launch_trefill(
        client,
        tcfg,
        t_step,
        &gi,
        &flags,
        &t_buf,
        &u_new_gpu,
        &d_ref_c,
        &d_ref_t,
        1,
    );
    let d_pool_ref = HostStaging::upload_slice(client, &vec![0.0_f32; n_cells]);
    launch_pool_thermal(
        client,
        tcfg,
        t_step,
        &gi,
        &u_new_gpu,
        &flags,
        &d_all,
        n_cells as u32,
        &d_pool_ref,
    );
    HostStaging::sync(client)?;
    let acc_out: Vec<f32> = HostStaging::read_typed(client, d_sh_acc)?;
    let t_after: Vec<f32> = HostStaging::read_typed(client, t_buf)?;
    let pool_ref: Vec<f32> = HostStaging::read_typed(client, d_pool_ref)?;
    let sum_ref: f64 = pool_ref.iter().map(|&v| v as f64).sum();

    if (t_after[shell_cell] - 2.0_f32).abs() > 1e-6 {
        return Err(format!(
            "shell_step did not assign Tw=2.0: got {}",
            t_after[shell_cell]
        ));
    }
    if ((acc_out[0] as f64) - 0.7_f64).abs() > 1e-4 {
        return Err(format!(
            "shell_step Kahan heat flux mismatch: got {}, expected 0.7",
            acc_out[0]
        ));
    }
    if (t_after[ref_cell] - 1.65_f32).abs() > 1e-6 {
        return Err(format!(
            "trefill did not assign T_bar=1.65: got {}",
            t_after[ref_cell]
        ));
    }
    if ((sum_ref - sum_heat) - 0.35_f64).abs() > 1e-4 {
        return Err(format!(
            "trefill pool delta mismatch: got {}, expected 0.35",
            sum_ref - sum_heat
        ));
    }

    Ok(())
}
