//! CubeCL Lagrangian particle kernels: passive RK2 midpoint tracer advection
//! and two-way Schiller–Naumann / Stokes drag coupling with Peskin trilinear (2D: bilinear)
//! force spreading into the shared body-force field `f_field`.
//!
//! Buffer layouts (`N_p` particles on host or per Cartesian sub-domain):
//! - `pv`: `6 * N_p` `f32` positions and velocities `[x, y, z, vx, vy, vz]` in local coordinates.
//! - `old_fj`: `6 * N_p` `f32` previously applied fluid impulse and position `[jx, jy, jz, ox, oy, oz]`.
//! - `active`: `N_p` `u32` status flags (`1` = active, `0` = exited at `CELL_EQUIL`).
//! - `migrated_flag`: `1` `Atomic<u32>` sentinel set to `1` whenever any particle exits the
//!   sub-domain interior box `[hx..hx+inx) x [hy..hy+iny) x [hz..hz+inz)` along a split axis.
//!
//! References:
//! - C. S. Peskin, "The immersed boundary method," Acta Numerica 11, 479–517, 2002.
//! - L. Schiller, A. Naumann, "Über die grundlegenden Berechnungen bei der Schwerkraftaufbereitung,"
//!   Z. Ver. Dtsch. Ing. 77, 318–320, 1933.

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::flags::{CELL_EQUIL, CELL_FLUID, CELL_MOVING, CELL_SOLID, FS_GAS, FS_MASK, MASK_BOUNDARY};
use crate::gpu::staging::HostStaging;
use crate::kernels::core::InteriorBox;
use crate::kernels::omp_ibm::ibm_cell_masked;

pub const PART_PV_STRIDE: usize = 6;
pub const PART_OLD_FJ_STRIDE: usize = 6;
pub const PART_METRICS_STRIDE: usize = 11;

const PART_WORKGROUP: u32 = 64;
const PART_METRICS_WORKGROUP: u32 = 128;
const PART_METRICS_MAX_GROUPS: u32 = 256;
const PART_MAX_GRID_X: u32 = 32768;

/// Launch configuration for Lagrangian particle kernels across unsplit (`split_mask = 0`)
/// and multi-domain (`split_mask != 0`) executions.
#[derive(Clone, Copy, Debug)]
pub struct ParticlesLaunchCfg {
    pub np: u32,
    pub nx: u32,
    pub ny: u32,
    pub nz: u32,
    pub rho_p: f32,
    pub diameter: f32,
    pub restitution: f32,
    pub g_lat: [f32; 3],
    pub nu_lat: f32,
    pub fs_enabled: bool,
    pub split_mask: u32,
    pub periodic_mask: u32,
    pub closed_outer_mask: u32,
    pub halo_w: u32,
    pub ibox: InteriorBox,
}

/// Dielectrophoresis (`DEP_FIELD`) force configuration for particle kernels (`\mathbf{F}_{\text{DEP}} = \alpha\,\nabla|\mathbf{E}|^2`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepKernelCfg {
    pub enabled: bool,
    pub has_grid: bool,
    /// Uniform pre-multiplied DEP force `\alpha_{\text{lat}}\,\nabla|\mathbf{E}|^2` [lattice force].
    pub f_uniform: [f32; 3],
    /// Grid pre-multiplied scale `\alpha_{\text{lat}}\,\max|\nabla|\mathbf{E}|^2|` for normalized SoA grid [lattice force].
    pub alpha_scale: f32,
    /// Grid dimensions `(nxg, nyg, nzg)` of the optional spatial normalized gradient buffer.
    pub grid_dims: [u32; 3],
    /// Offset added to global position on this sub-domain (`local = global + coord_offset`).
    pub coord_offset: [f32; 3],
    /// Global fluid domain dimensions `(nx, ny, nz)` used to map global particle positions to `dep_grid`.
    pub global_dims: [u32; 3],
}

impl Default for DepKernelCfg {
    fn default() -> Self {
        Self {
            enabled: false,
            has_grid: false,
            f_uniform: [0.0; 3],
            alpha_scale: 0.0,
            grid_dims: [1, 1, 1],
            coord_offset: [0.0; 3],
            global_dims: [1, 1, 1],
        }
    }
}

/// Aggregated scalar metrics over all active particles (`0..np`), independent of frame `stride`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PartMetricsAccum {
    pub active_count: u64,
    pub sum_pos: [f64; 3],
    pub sum_vel: [f64; 3],
    pub sum_speed: f64,
    pub sum_v2: f64,
    pub max_speed: f64,
    pub non_finite: bool,
}

impl PartMetricsAccum {
    /// Merges another sub-domain or batch accumulation into `self`.
    pub fn merge(&mut self, other: &Self) {
        self.active_count += other.active_count;
        for a in 0..3 {
            self.sum_pos[a] += other.sum_pos[a];
            self.sum_vel[a] += other.sum_vel[a];
        }
        self.sum_speed += other.sum_speed;
        self.sum_v2 += other.sum_v2;
        self.max_speed = self.max_speed.max(other.max_speed);
        self.non_finite |= other.non_finite;
    }
}

/// Number of reduction workgroups for `np` particles (`0` when `np == 0`).
#[inline]
pub fn part_metrics_groups(np: u32) -> u32 {
    if np == 0 {
        0
    } else {
        np.div_ceil(PART_METRICS_WORKGROUP).clamp(1, PART_METRICS_MAX_GROUPS)
    }
}

/// Device buffers allocated per particle set (single-domain or per sub-domain).
#[derive(Clone, Debug)]
pub struct ParticleGpuBuffers {
    pub np: u32,
    pub pv: Handle,
    pub old_fj: Handle,
    pub active: Handle,
    /// Pre-allocated GPU reduction scratch (`PART_METRICS_STRIDE * metrics_groups.max(1)` `f32`).
    pub metrics_out: Handle,
    pub metrics_groups: u32,
}

impl ParticleGpuBuffers {
    /// Allocates and uploads `[pv, old_fj, active]` onto `client`.
    pub fn upload(client: &Client, pv: &[f32], old_fj: &[f32], active: &[u32]) -> Self {
        let np = active.len() as u32;
        let metrics_groups = part_metrics_groups(np);
        let metrics_len = PART_METRICS_STRIDE * (metrics_groups.max(1) as usize);
        Self {
            np,
            pv: HostStaging::upload_slice(client, pv),
            old_fj: HostStaging::upload_slice(client, old_fj),
            active: HostStaging::upload_slice(client, active),
            metrics_out: HostStaging::upload_slice(client, &vec![0.0_f32; metrics_len]),
            metrics_groups,
        }
    }

    /// Reads back `[pv, old_fj, active]` synchronously from `client`.
    pub fn read_all(&self, client: &Client) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>), String> {
        let raw = HostStaging::read_many_sync(client, vec![self.pv.clone(), self.old_fj.clone(), self.active.clone()])?;
        Ok((f32::from_bytes(&raw[0]).to_vec(), f32::from_bytes(&raw[1]).to_vec(), u32::from_bytes(&raw[2]).to_vec()))
    }
}

#[inline]
fn linear_dispatch_64(n_items: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_items.div_ceil(PART_WORKGROUP).max(1);
    let gx = n_groups.min(PART_MAX_GRID_X);
    let gy = n_groups.div_ceil(PART_MAX_GRID_X);
    (CubeCount::Static(gx, gy, 1), CubeDim::new_1d(PART_WORKGROUP))
}

#[cube]
fn part_atomic_add_f32_cas(target: &[Atomic<u32>], idx: usize, delta: f32) {
    let mut old = target[idx].load();
    loop {
        let new_f = f32::reinterpret(old) + delta;
        let new = u32::reinterpret(new_f);
        let prev = target[idx].compare_exchange_weak(old, new);
        if prev == old {
            break;
        }
        old = prev;
    }
}

#[cube]
fn part_stencil(px: f32, py: f32, pz: f32) -> (i32, i32, i32, f32, f32, f32) {
    let xa = px - 0.5_f32;
    let ya = py - 0.5_f32;
    let za = pz - 0.5_f32;
    let bx = xa.floor() as i32;
    let by = ya.floor() as i32;
    let bz = za.floor() as i32;
    (bx, by, bz, xa - (bx as f32), ya - (by as f32), za - (bz as f32))
}

#[cube]
fn part_weight(
    bx: i32,
    by: i32,
    bz: i32,
    frx: f32,
    fry: f32,
    frz: f32,
    c: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) -> (f32, usize) {
    let i = ((c >> 2u32) & 1u32) as i32;
    let jj = ((c >> 1u32) & 1u32) as i32;
    let kk = (c & 1u32) as i32;
    let x = bx + i;
    let y = by + jj;
    let mut z = bz + kk;

    let mut skip = false;
    let mut wz = if kk != 0_i32 { frz } else { 1.0_f32 - frz };
    if nz == 1u32 {
        if kk != 0_i32 {
            skip = true;
        } else {
            z = 0_i32;
            wz = 1.0_f32;
        }
    }

    let mut w_res = 0.0_f32;
    let mut n_res = 0usize;
    if !skip {
        let (ok, n) = ibm_cell_masked(x, y, z, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
        if ok {
            let wx = if i != 0_i32 { frx } else { 1.0_f32 - frx };
            let wy = if jj != 0_i32 { fry } else { 1.0_f32 - fry };
            w_res = wx * wy * wz;
            n_res = n;
        }
    }
    (w_res, n_res)
}

#[cube]
fn part_is_valid_fluid(f: u32, #[comptime] fs_enabled: bool) -> bool {
    let bo = f & comptime!(MASK_BOUNDARY);
    let mut ok = bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING);
    if comptime!(fs_enabled) {
        if (f & comptime!(FS_MASK)) == comptime!(FS_GAS) {
            ok = false;
        }
    }
    ok
}

#[cube]
fn part_sample_rho_u(
    px: f32,
    py: f32,
    pz: f32,
    rho: &[f32],
    u: &[f32],
    flags: &[u32],
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] fs_enabled: bool,
    #[comptime] sample_rho: bool,
) -> (f32, f32, f32, f32, f32) {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let (bx, by, bz, frx, fry, frz) = part_stencil(px, py, pz);
    let mut ws = 0.0_f32;
    let mut rs = 0.0_f32;
    let mut usx = 0.0_f32;
    let mut usy = 0.0_f32;
    let mut usz = 0.0_f32;

    for c in 0u32..8u32 {
        let (wc, n) =
            part_weight(bx, by, bz, frx, fry, frz, c, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
        if wc > 0.0_f32 && part_is_valid_fluid(flags[n], fs_enabled) {
            ws += wc;
            if comptime!(sample_rho) {
                rs += wc * rho[n];
            }
            usx += wc * u[n];
            usy += wc * u[n_cells + n];
            usz += wc * u[2usize * n_cells + n];
        }
    }

    let mut r_out = 1.0_f32;
    let mut ux_out = 0.0_f32;
    let mut uy_out = 0.0_f32;
    let mut uz_out = 0.0_f32;
    if ws > 0.0_f32 {
        let inv_ws = 1.0_f32 / ws;
        if comptime!(sample_rho) {
            r_out = rs * inv_ws;
        }
        ux_out = usx * inv_ws;
        uy_out = usy * inv_ws;
        uz_out = usz * inv_ws;
    }
    if nz == 1u32 {
        uz_out = 0.0_f32;
    }
    (ws, r_out, ux_out, uy_out, uz_out)
}

#[cube]
fn part_spread_sum_weights(
    bx: i32,
    by: i32,
    bz: i32,
    frx: f32,
    fry: f32,
    frz: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] fs_enabled: bool,
) -> f32 {
    let mut ws = 0.0_f32;
    for c in 0u32..8u32 {
        let (wc, n) =
            part_weight(bx, by, bz, frx, fry, frz, c, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
        if wc > 0.0_f32 && part_is_valid_fluid(flags[n], fs_enabled) {
            ws += wc;
        }
    }
    ws
}

#[cube]
fn part_spread_at_native(
    f_field: &[Atomic<f32>],
    flags: &[u32],
    px: f32,
    py: f32,
    pz: f32,
    fx: f32,
    fy: f32,
    fz: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] fs_enabled: bool,
) -> bool {
    let (bx, by, bz, frx, fry, frz) = part_stencil(px, py, pz);
    let ws = part_spread_sum_weights(
        bx,
        by,
        bz,
        frx,
        fry,
        frz,
        nx,
        ny,
        nz,
        flags,
        split_mask,
        closed_outer_mask,
        halo_w,
        fs_enabled,
    );
    let mut spread_ok = false;
    if ws > 0.0_f32 {
        spread_ok = true;
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        let inv_ws = 1.0_f32 / ws;
        for c in 0u32..8u32 {
            let (wc, n) =
                part_weight(bx, by, bz, frx, fry, frz, c, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
            if wc > 0.0_f32 && part_is_valid_fluid(flags[n], fs_enabled) {
                let s = wc * inv_ws;
                let fcx = fx * s;
                let fcy = fy * s;
                let fcz = fz * s;
                if fcx != 0.0_f32 {
                    f_field[n].fetch_add(fcx);
                }
                if fcy != 0.0_f32 {
                    f_field[n_cells + n].fetch_add(fcy);
                }
                if nz > 1u32 && fcz != 0.0_f32 {
                    f_field[2usize * n_cells + n].fetch_add(fcz);
                }
            }
        }
    }
    spread_ok
}

#[cube]
fn part_spread_at_cas(
    f_field: &[Atomic<u32>],
    flags: &[u32],
    px: f32,
    py: f32,
    pz: f32,
    fx: f32,
    fy: f32,
    fz: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] fs_enabled: bool,
) -> bool {
    let (bx, by, bz, frx, fry, frz) = part_stencil(px, py, pz);
    let ws = part_spread_sum_weights(
        bx,
        by,
        bz,
        frx,
        fry,
        frz,
        nx,
        ny,
        nz,
        flags,
        split_mask,
        closed_outer_mask,
        halo_w,
        fs_enabled,
    );
    let mut spread_ok = false;
    if ws > 0.0_f32 {
        spread_ok = true;
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        let inv_ws = 1.0_f32 / ws;
        for c in 0u32..8u32 {
            let (wc, n) =
                part_weight(bx, by, bz, frx, fry, frz, c, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
            if wc > 0.0_f32 && part_is_valid_fluid(flags[n], fs_enabled) {
                let s = wc * inv_ws;
                let fcx = fx * s;
                let fcy = fy * s;
                let fcz = fz * s;
                if fcx != 0.0_f32 {
                    part_atomic_add_f32_cas(f_field, n, fcx);
                }
                if fcy != 0.0_f32 {
                    part_atomic_add_f32_cas(f_field, n_cells + n, fcy);
                }
                if nz > 1u32 && fcz != 0.0_f32 {
                    part_atomic_add_f32_cas(f_field, 2usize * n_cells + n, fcz);
                }
            }
        }
    }
    spread_ok
}

#[cube]
fn wrap_float_coord(x: f32, len: f32) -> f32 {
    let mut r = x - (x / len).floor() * len;
    if r >= len {
        r -= len;
    }
    if r < 0.0_f32 {
        r = 0.0_f32;
    }
    if r >= len {
        r = 0.0_f32;
    }
    r
}

/// Clamps coordinate `c` along one axis inside `[halo_w, n - halo_w - 1]` for split closed
/// outer faces so out-of-bounds checks inspect the outer boundary layer instead of wrapped neighbor
/// halos.
#[cube]
fn part_clamp_axis_coord(c: i32, n: u32, is_split: bool, closed_neg: bool, closed_pos: bool, halo_w: u32) -> usize {
    let lo = if is_split && closed_neg { halo_w as i32 } else { 0_i32 };
    let raw_hi = if is_split && closed_pos { (n as i32) - (halo_w as i32) - 1_i32 } else { (n as i32) - 1_i32 };
    let hi = if raw_hi < lo { lo } else { raw_hi };
    c.clamp(lo, hi) as usize
}

/// Returns `0` = valid fluid/gas/interface cell, `1` = `CELL_SOLID` solid or out-of-bounds wall,
/// `2` = `CELL_EQUIL` far-field exit cell.
#[cube]
fn part_classify_pos(
    px: f32,
    py: f32,
    pz: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) -> u32 {
    let ix = px.floor() as i32;
    let iy = py.floor() as i32;
    let iz = if nz == 1u32 { 0_i32 } else { pz.floor() as i32 };
    let (ok, n) = ibm_cell_masked(ix, iy, iz, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
    let mut state = 0u32;
    if ok {
        let bo = flags[n] & comptime!(MASK_BOUNDARY);
        if bo == comptime!(CELL_EQUIL) {
            state = 2u32;
        } else if bo == comptime!(CELL_SOLID) {
            state = 1u32;
        }
    } else {
        // Out of bounds across a non-periodic or closed outer boundary: inspect nearest clamped
        // boundary cell to distinguish `CELL_EQUIL` exit vs `CELL_SOLID` solid reflection.
        let cx = part_clamp_axis_coord(
            ix,
            nx,
            (split_mask & 1u32) != 0u32,
            (closed_outer_mask & 1u32) != 0u32,
            (closed_outer_mask & 2u32) != 0u32,
            halo_w,
        );
        let cy = part_clamp_axis_coord(
            iy,
            ny,
            (split_mask & 2u32) != 0u32,
            (closed_outer_mask & 4u32) != 0u32,
            (closed_outer_mask & 8u32) != 0u32,
            halo_w,
        );
        let cz = if nz == 1u32 {
            0usize
        } else {
            part_clamp_axis_coord(
                iz,
                nz,
                (split_mask & 4u32) != 0u32,
                (closed_outer_mask & 16u32) != 0u32,
                (closed_outer_mask & 32u32) != 0u32,
                halo_w,
            )
        };
        let cn = (cz * (ny as usize) + cy) * (nx as usize) + cx;
        let bo = flags[cn] & comptime!(MASK_BOUNDARY);
        if bo == comptime!(CELL_EQUIL) {
            state = 2u32;
        } else {
            state = 1u32;
        }
    }
    state
}

#[cube]
fn part_entry_t(p0: f32, p1: f32, i0: i32, i1: i32) -> (f32, f32, i32) {
    if i1 > i0 && p1 != p0 {
        let face = i1 as f32;
        ((face - p0) / (p1 - p0), face, 1_i32)
    } else if i1 < i0 && p1 != p0 {
        let face = (i1 + 1_i32) as f32;
        ((face - p0) / (p1 - p0), face, -1_i32)
    } else {
        (-1.0_f32, 0.0_f32, 0_i32)
    }
}

#[cube]
fn part_reflect_one_axis(p1: f32, v1: f32, face: f32, dir: i32, e_p: f32) -> (f32, f32) {
    let mut r = face - e_p * (p1 - face);
    if dir > 0_i32 && r >= face {
        r = face - 1.0e-5_f32;
    } else if dir < 0_i32 && r <= face {
        r = face + 1.0e-5_f32;
    }
    (r, -e_p * v1)
}

/// Applies `CELL_EQUIL` deactivation, `CELL_SOLID` face reflection with restitution `e_p` (and fallback
/// clamp to `X^n`), unsplit periodic wrap, and split-axis migration flag detection.
/// Returns `(x_new, y_new, z_new, vx_new, vy_new, vz_new, active_new)`.
#[cube]
fn part_apply_bc(
    x0: f32,
    y0: f32,
    z0: f32,
    x_cand: f32,
    y_cand: f32,
    z_cand: f32,
    vx_cand: f32,
    vy_cand: f32,
    vz_cand: f32,
    e_p: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    split_mask: u32,
    periodic_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    migrated_flag: &[Atomic<u32>],
) -> (f32, f32, f32, f32, f32, f32, u32) {
    let mut x_out = x_cand;
    let mut y_out = y_cand;
    let mut z_out = if nz == 1u32 { 0.5_f32 } else { z_cand };
    let mut vx_out = vx_cand;
    let mut vy_out = vy_cand;
    let mut vz_out = if nz == 1u32 { 0.0_f32 } else { vz_cand };
    let mut act_out = 1u32;

    let st = part_classify_pos(x_out, y_out, z_out, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
    if st == 2u32 {
        act_out = 0u32;
    } else if st == 1u32 {
        let ix0 = x0.floor() as i32;
        let iy0 = y0.floor() as i32;
        let iz0 = if nz == 1u32 { 0_i32 } else { z0.floor() as i32 };

        let mut ix1 = x_out.floor() as i32;
        let mut iy1 = y_out.floor() as i32;
        let mut iz1 = if nz == 1u32 { 0_i32 } else { z_out.floor() as i32 };

        // First reflection across the primary solid entry face (largest entry t in [0, 1]).
        let (tx, fx, dx_dir) = part_entry_t(x0, x_out, ix0, ix1);
        let (ty, fy, dy_dir) = part_entry_t(y0, y_out, iy0, iy1);
        let (tz, fz, dz_dir) = if nz > 1u32 { part_entry_t(z0, z_out, iz0, iz1) } else { (-1.0_f32, 0.0_f32, 0_i32) };

        let mut hit_ax = 3u32;
        let mut best_t = f32::cast_from(-0.5_f32);
        if dx_dir != 0_i32 && tx >= best_t && tx <= 1.0001_f32 {
            best_t = tx;
            hit_ax = 0u32;
        }
        if dy_dir != 0_i32 && ty >= best_t && ty <= 1.0001_f32 {
            best_t = ty;
            hit_ax = 1u32;
        }
        if nz > 1u32 && dz_dir != 0_i32 && tz >= best_t && tz <= 1.0001_f32 {
            hit_ax = 2u32;
        }

        if hit_ax == 0u32 {
            let (rx, rvx) = part_reflect_one_axis(x_out, vx_out, fx, dx_dir, e_p);
            x_out = rx;
            vx_out = rvx;
        } else if hit_ax == 1u32 {
            let (ry, rvy) = part_reflect_one_axis(y_out, vy_out, fy, dy_dir, e_p);
            y_out = ry;
            vy_out = rvy;
        } else if hit_ax == 2u32 {
            let (rz, rvz) = part_reflect_one_axis(z_out, vz_out, fz, dz_dir, e_p);
            z_out = rz;
            vz_out = rvz;
        }

        let st2 = part_classify_pos(x_out, y_out, z_out, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
        if st2 == 2u32 {
            act_out = 0u32;
        } else if st2 == 1u32 {
            // Concave corner fallback: reflect secondary crossed face before clamping to X^n.
            ix1 = x_out.floor() as i32;
            iy1 = y_out.floor() as i32;
            iz1 = if nz == 1u32 { 0_i32 } else { z_out.floor() as i32 };
            let (tx2, fx2, dx2) = part_entry_t(x0, x_out, ix0, ix1);
            let (ty2, fy2, dy2) = part_entry_t(y0, y_out, iy0, iy1);
            let (tz2, fz2, dz2) =
                if nz > 1u32 { part_entry_t(z0, z_out, iz0, iz1) } else { (-1.0_f32, 0.0_f32, 0_i32) };
            let mut hit2 = 3u32;
            let mut bt2 = f32::cast_from(-0.5_f32);
            if dx2 != 0_i32 && tx2 >= bt2 && tx2 <= 1.0001_f32 {
                bt2 = tx2;
                hit2 = 0u32;
            }
            if dy2 != 0_i32 && ty2 >= bt2 && ty2 <= 1.0001_f32 {
                bt2 = ty2;
                hit2 = 1u32;
            }
            if nz > 1u32 && dz2 != 0_i32 && tz2 >= bt2 && tz2 <= 1.0001_f32 {
                hit2 = 2u32;
            }
            if hit2 == 0u32 {
                let (rx, rvx) = part_reflect_one_axis(x_out, vx_out, fx2, dx2, e_p);
                x_out = rx;
                vx_out = rvx;
            } else if hit2 == 1u32 {
                let (ry, rvy) = part_reflect_one_axis(y_out, vy_out, fy2, dy2, e_p);
                y_out = ry;
                vy_out = rvy;
            } else if hit2 == 2u32 {
                let (rz, rvz) = part_reflect_one_axis(z_out, vz_out, fz2, dz2, e_p);
                z_out = rz;
                vz_out = rvz;
            }

            let st3 = part_classify_pos(x_out, y_out, z_out, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
            if st3 == 2u32 {
                act_out = 0u32;
            } else if st3 == 1u32 {
                // Final fallback: clamp back to X^n and invert velocity with restitution.
                x_out = x0;
                y_out = y0;
                z_out = if nz == 1u32 { 0.5_f32 } else { z0 };
                vx_out = -e_p * vx_cand;
                vy_out = -e_p * vy_cand;
                vz_out = if nz == 1u32 { 0.0_f32 } else { -e_p * vz_cand };
            }
        }
    }

    if (split_mask & 1u32) == 0u32 && (periodic_mask & 1u32) != 0u32 {
        x_out = wrap_float_coord(x_out, nx as f32);
    }
    if (split_mask & 2u32) == 0u32 && (periodic_mask & 2u32) != 0u32 {
        y_out = wrap_float_coord(y_out, ny as f32);
    }
    if nz > 1u32 && (split_mask & 4u32) == 0u32 && (periodic_mask & 4u32) != 0u32 {
        z_out = wrap_float_coord(z_out, nz as f32);
    }

    if act_out != 0u32 && split_mask != 0u32 {
        let mut migrated = false;
        if (split_mask & 1u32) != 0u32 && (x_out < (hx as f32) || x_out >= ((hx + inx) as f32)) {
            migrated = true;
        }
        if (split_mask & 2u32) != 0u32 && (y_out < (hy as f32) || y_out >= ((hy + iny) as f32)) {
            migrated = true;
        }
        if nz > 1u32 && (split_mask & 4u32) != 0u32 && (z_out < (hz as f32) || z_out >= ((hz + inz) as f32)) {
            migrated = true;
        }
        if migrated {
            migrated_flag[0usize].fetch_max(1u32);
        }
    }

    (x_out, y_out, z_out, vx_out, vy_out, vz_out, act_out)
}

#[cube]
fn dep_sample_grad(
    px: f32,
    py: f32,
    pz: f32,
    dep_grid: &[f32],
    dep_fx: f32,
    dep_fy: f32,
    dep_fz: f32,
    dep_alpha_scale: f32,
    dep_nx: u32,
    dep_ny: u32,
    dep_nz: u32,
    dep_off_x: f32,
    dep_off_y: f32,
    dep_off_z: f32,
    glob_nx: u32,
    glob_ny: u32,
    glob_nz: u32,
    #[comptime] dep_on: bool,
    #[comptime] dep_has_grid: bool,
) -> (f32, f32, f32) {
    let mut out_x = 0.0_f32;
    let mut out_y = 0.0_f32;
    let mut out_z = 0.0_f32;
    if comptime!(dep_on) {
        if comptime!(!dep_has_grid) {
            out_x = dep_fx;
            out_y = dep_fy;
            out_z = dep_fz;
        } else {
            let gx = px - dep_off_x;
            let gy = py - dep_off_y;
            let gz = pz - dep_off_z;

            let nx_max = (dep_nx - 1u32) as f32;
            let ny_max = (dep_ny - 1u32) as f32;
            let nz_max = (dep_nz - 1u32) as f32;

            let sx = ((gx / (glob_nx as f32).max(1.0_f32)) * (dep_nx as f32) - 0.5_f32).clamp(0.0_f32, nx_max);
            let sy = ((gy / (glob_ny as f32).max(1.0_f32)) * (dep_ny as f32) - 0.5_f32).clamp(0.0_f32, ny_max);
            let sz = if dep_nz <= 1u32 || glob_nz <= 1u32 {
                0.0_f32
            } else {
                ((gz / (glob_nz as f32)) * (dep_nz as f32) - 0.5_f32).clamp(0.0_f32, nz_max)
            };

            let i0f = sx.floor();
            let j0f = sy.floor();
            let k0f = sz.floor();
            let wx = sx - i0f;
            let wy = sy - j0f;
            let wz = sz - k0f;

            let i0 = i0f as usize;
            let j0 = j0f as usize;
            let k0 = k0f as usize;
            let i1 = if i0 + 1usize < dep_nx as usize { i0 + 1usize } else { i0 };
            let j1 = if j0 + 1usize < dep_ny as usize { j0 + 1usize } else { j0 };
            let k1 = if k0 + 1usize < dep_nz as usize { k0 + 1usize } else { k0 };

            let dx_u = dep_nx as usize;
            let dy_u = dep_ny as usize;
            let ng_cells = dx_u * dy_u * (dep_nz as usize);

            let r00 = k0 * dy_u;
            let r10 = k1 * dy_u;
            let n000 = (r00 + j0) * dx_u + i0;
            let n100 = (r00 + j0) * dx_u + i1;
            let n010 = (r00 + j1) * dx_u + i0;
            let n110 = (r00 + j1) * dx_u + i1;
            let n001 = (r10 + j0) * dx_u + i0;
            let n101 = (r10 + j0) * dx_u + i1;
            let n011 = (r10 + j1) * dx_u + i0;
            let n111 = (r10 + j1) * dx_u + i1;

            let ox = 1.0_f32 - wx;
            let oy = 1.0_f32 - wy;
            let oz = 1.0_f32 - wz;
            let w000 = ox * oy * oz;
            let w100 = wx * oy * oz;
            let w010 = ox * wy * oz;
            let w110 = wx * wy * oz;
            let w001 = ox * oy * wz;
            let w101 = wx * oy * wz;
            let w011 = ox * wy * wz;
            let w111 = wx * wy * wz;

            let gx_v = w000 * dep_grid[n000]
                + w100 * dep_grid[n100]
                + w010 * dep_grid[n010]
                + w110 * dep_grid[n110]
                + w001 * dep_grid[n001]
                + w101 * dep_grid[n101]
                + w011 * dep_grid[n011]
                + w111 * dep_grid[n111];
            let gy_v = w000 * dep_grid[ng_cells + n000]
                + w100 * dep_grid[ng_cells + n100]
                + w010 * dep_grid[ng_cells + n010]
                + w110 * dep_grid[ng_cells + n110]
                + w001 * dep_grid[ng_cells + n001]
                + w101 * dep_grid[ng_cells + n101]
                + w011 * dep_grid[ng_cells + n011]
                + w111 * dep_grid[ng_cells + n111];
            let gz_v = if glob_nz <= 1u32 {
                0.0_f32
            } else {
                w000 * dep_grid[2usize * ng_cells + n000]
                    + w100 * dep_grid[2usize * ng_cells + n100]
                    + w010 * dep_grid[2usize * ng_cells + n010]
                    + w110 * dep_grid[2usize * ng_cells + n110]
                    + w001 * dep_grid[2usize * ng_cells + n001]
                    + w101 * dep_grid[2usize * ng_cells + n101]
                    + w011 * dep_grid[2usize * ng_cells + n011]
                    + w111 * dep_grid[2usize * ng_cells + n111]
            };

            out_x = dep_alpha_scale * gx_v;
            out_y = dep_alpha_scale * gy_v;
            out_z = dep_alpha_scale * gz_v;
        }
    }
    (out_x, out_y, out_z)
}

#[cube]
fn part_schiller_naumann_step(
    vx: f32,
    vy: f32,
    vz: f32,
    ufx: f32,
    ufy: f32,
    ufz: f32,
    rho_p: f32,
    d: f32,
    nu: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    f_dep_x: f32,
    f_dep_y: f32,
    f_dep_z: f32,
    nz: u32,
) -> (f32, f32, f32, f32, f32, f32) {
    let pi_6 = 0.5235987755982989_f32;
    let vp = pi_6 * d * d * d;
    let mp = rho_p * vp;
    let dvx = ufx - vx;
    let dvy = ufy - vy;
    let dvz = if nz == 1u32 { 0.0_f32 } else { ufz - vz };
    let v_rel = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
    let re_p = v_rel * d / nu;
    let re_pow = if re_p > 1.0e-30_f32 { (0.687_f32 * re_p.ln()).exp() } else { 0.0_f32 };
    let c_sn = 1.0_f32 + 0.15_f32 * re_pow;
    let tau_p = (rho_p * d * d) / (18.0_f32 * nu * c_sn);

    let g_scale = 1.0_f32 - 1.0_f32 / rho_p;
    let inv_mp = 1.0_f32 / mp.max(1.0e-30_f32);
    let geff_x = g_scale * gx + f_dep_x * inv_mp;
    let geff_y = g_scale * gy + f_dep_y * inv_mp;
    let geff_z = if nz == 1u32 { 0.0_f32 } else { g_scale * gz + f_dep_z * inv_mp };

    let inv_tau = 1.0_f32 / tau_p.max(1.0e-30_f32);
    let (alpha_p, drift_g) = if inv_tau < 1.0e-4_f32 {
        let poly = 1.0_f32 - 0.5_f32 * inv_tau + (inv_tau * inv_tau) / 6.0_f32;
        (inv_tau * poly, poly)
    } else {
        let a = 1.0_f32 - (-inv_tau).exp();
        (a, a * tau_p)
    };
    let decay = 1.0_f32 - alpha_p;

    let vx_new = decay * vx + alpha_p * ufx + drift_g * geff_x;
    let vy_new = decay * vy + alpha_p * ufy + drift_g * geff_y;
    let vz_new = if nz == 1u32 { 0.0_f32 } else { decay * vz + alpha_p * ufz + drift_g * geff_z };

    let submerged_w = (rho_p - 1.0_f32) * vp;
    let jx = submerged_w * gx + f_dep_x - mp * (vx_new - vx);
    let jy = submerged_w * gy + f_dep_y - mp * (vy_new - vy);
    let jz = if nz == 1u32 { 0.0_f32 } else { submerged_w * gz + f_dep_z - mp * (vz_new - vz) };
    (vx_new, vy_new, vz_new, jx, jy, jz)
}

/// Passive RK2 midpoint advection kernel (`mode = passive`) with optional Stokes-DEP drift.
#[cube(launch_unchecked)]
pub fn particles_advect_passive_kernel(
    u: &[f32],
    flags: &[u32],
    dep_grid: &[f32],
    pv: &mut [f32],
    active: &mut [u32],
    migrated_flag: &[Atomic<u32>],
    np: u32,
    d: f32,
    nu: f32,
    e_p: f32,
    dep_fx: f32,
    dep_fy: f32,
    dep_fz: f32,
    dep_alpha_scale: f32,
    dep_nx: u32,
    dep_ny: u32,
    dep_nz: u32,
    dep_off_x: f32,
    dep_off_y: f32,
    dep_off_z: f32,
    glob_nx: u32,
    glob_ny: u32,
    glob_nz: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    periodic_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] fs_enabled: bool,
    #[comptime] dep_on: bool,
    #[comptime] dep_has_grid: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(PART_WORKGROUP) + UNIT_POS;
    if i_u32 >= np {
        terminate!();
    }
    let i = i_u32 as usize;
    if active[i] == 0u32 {
        terminate!();
    }

    let base = i * 6usize;
    let x0 = pv[base];
    let y0 = pv[base + 1usize];
    let z0 = if nz == 1u32 { 0.5_f32 } else { pv[base + 2usize] };
    let mut inv_stokes = 0.0_f32;
    if comptime!(dep_on) {
        inv_stokes = 1.0_f32 / (9.42477796076938_f32 * nu * d).max(1.0e-30_f32);
    }

    let (_, _, u0x_f, u0y_f, u0z_f) = part_sample_rho_u(
        x0,
        y0,
        z0,
        u,
        u,
        flags,
        nx,
        ny,
        nz,
        split_mask,
        closed_outer_mask,
        halo_w,
        fs_enabled,
        false,
    );
    let (fd0x, fd0y, fd0z) = dep_sample_grad(
        x0,
        y0,
        z0,
        dep_grid,
        dep_fx,
        dep_fy,
        dep_fz,
        dep_alpha_scale,
        dep_nx,
        dep_ny,
        dep_nz,
        dep_off_x,
        dep_off_y,
        dep_off_z,
        glob_nx,
        glob_ny,
        glob_nz,
        dep_on,
        dep_has_grid,
    );
    let u0x = u0x_f + fd0x * inv_stokes;
    let u0y = u0y_f + fd0y * inv_stokes;
    let u0z = if nz == 1u32 { 0.0_f32 } else { u0z_f + fd0z * inv_stokes };

    let xm = x0 + 0.5_f32 * u0x;
    let ym = y0 + 0.5_f32 * u0y;
    let zm = if nz == 1u32 { 0.5_f32 } else { z0 + 0.5_f32 * u0z };

    let (_, _, umx_f, umy_f, umz_f) = part_sample_rho_u(
        xm,
        ym,
        zm,
        u,
        u,
        flags,
        nx,
        ny,
        nz,
        split_mask,
        closed_outer_mask,
        halo_w,
        fs_enabled,
        false,
    );
    let (fdmx, fdmy, fdmz) = dep_sample_grad(
        xm,
        ym,
        zm,
        dep_grid,
        dep_fx,
        dep_fy,
        dep_fz,
        dep_alpha_scale,
        dep_nx,
        dep_ny,
        dep_nz,
        dep_off_x,
        dep_off_y,
        dep_off_z,
        glob_nx,
        glob_ny,
        glob_nz,
        dep_on,
        dep_has_grid,
    );
    let umx = umx_f + fdmx * inv_stokes;
    let umy = umy_f + fdmy * inv_stokes;
    let umz = if nz == 1u32 { 0.0_f32 } else { umz_f + fdmz * inv_stokes };

    let x1 = x0 + umx;
    let y1 = y0 + umy;
    let z1 = if nz == 1u32 { 0.5_f32 } else { z0 + umz };

    let (x_new, y_new, z_new, vx_tmp, vy_tmp, vz_tmp, act_new) = part_apply_bc(
        x0,
        y0,
        z0,
        x1,
        y1,
        z1,
        umx,
        umy,
        umz,
        e_p,
        nx,
        ny,
        nz,
        flags,
        split_mask,
        periodic_mask,
        closed_outer_mask,
        halo_w,
        hx,
        hy,
        hz,
        inx,
        iny,
        inz,
        migrated_flag,
    );

    let (_, _, v1x_f, v1y_f, v1z_f) = part_sample_rho_u(
        x_new,
        y_new,
        z_new,
        u,
        u,
        flags,
        nx,
        ny,
        nz,
        split_mask,
        closed_outer_mask,
        halo_w,
        fs_enabled,
        false,
    );
    let (fd1x, fd1y, fd1z) = dep_sample_grad(
        x_new,
        y_new,
        z_new,
        dep_grid,
        dep_fx,
        dep_fy,
        dep_fz,
        dep_alpha_scale,
        dep_nx,
        dep_ny,
        dep_nz,
        dep_off_x,
        dep_off_y,
        dep_off_z,
        glob_nx,
        glob_ny,
        glob_nz,
        dep_on,
        dep_has_grid,
    );
    let v1x = v1x_f + fd1x * inv_stokes;
    let v1y = v1y_f + fd1y * inv_stokes;
    let v1z = if nz == 1u32 { 0.0_f32 } else { v1z_f + fd1z * inv_stokes };

    pv[base] = x_new;
    pv[base + 1usize] = y_new;
    pv[base + 2usize] = z_new;
    if act_new == 0u32 {
        pv[base + 3usize] = vx_tmp;
        pv[base + 4usize] = vy_tmp;
        pv[base + 5usize] = vz_tmp;
        active[i] = 0u32;
    } else {
        pv[base + 3usize] = v1x;
        pv[base + 4usize] = v1y;
        pv[base + 5usize] = v1z;
    }
}

/// Two-way coupled Schiller–Naumann / Stokes particle kernel using native `Atomic<f32>`.
#[cube(launch_unchecked)]
pub fn particles_couple_native_kernel(
    rho: &[f32],
    u: &[f32],
    flags: &[u32],
    f_field: &[Atomic<f32>],
    dep_grid: &[f32],
    pv: &mut [f32],
    old_fj: &mut [f32],
    active: &mut [u32],
    migrated_flag: &[Atomic<u32>],
    np: u32,
    rho_p: f32,
    d: f32,
    nu: f32,
    e_p: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    dep_fx: f32,
    dep_fy: f32,
    dep_fz: f32,
    dep_alpha_scale: f32,
    dep_nx: u32,
    dep_ny: u32,
    dep_nz: u32,
    dep_off_x: f32,
    dep_off_y: f32,
    dep_off_z: f32,
    glob_nx: u32,
    glob_ny: u32,
    glob_nz: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    periodic_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] dep_on: bool,
    #[comptime] dep_has_grid: bool,
    #[comptime] fs_enabled: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(PART_WORKGROUP) + UNIT_POS;
    if i_u32 >= np {
        terminate!();
    }
    let i = i_u32 as usize;
    let act = active[i];
    if act == 0u32 {
        terminate!();
    }

    let base = i * 6usize;
    let jox = old_fj[base];
    let joy = old_fj[base + 1usize];
    let joz = old_fj[base + 2usize];
    let ox = old_fj[base + 3usize];
    let oy = old_fj[base + 4usize];
    let oz = old_fj[base + 5usize];
    if jox != 0.0_f32 || joy != 0.0_f32 || joz != 0.0_f32 {
        let _ = part_spread_at_native(
            f_field,
            flags,
            ox,
            oy,
            oz,
            -jox,
            -joy,
            -joz,
            nx,
            ny,
            nz,
            split_mask,
            closed_outer_mask,
            halo_w,
            fs_enabled,
        );
    }

    let x0 = pv[base];
    let y0 = pv[base + 1usize];
    let z0 = if nz == 1u32 { 0.5_f32 } else { pv[base + 2usize] };
    let vx0 = pv[base + 3usize];
    let vy0 = pv[base + 4usize];
    let vz0 = if nz == 1u32 { 0.0_f32 } else { pv[base + 5usize] };

    let (ws, _rf, ufx, ufy, ufz) =
        part_sample_rho_u(x0, y0, z0, rho, u, flags, nx, ny, nz, split_mask, closed_outer_mask, halo_w, fs_enabled, false);
    let (fdx, fdy, fdz) = dep_sample_grad(
        x0,
        y0,
        z0,
        dep_grid,
        dep_fx,
        dep_fy,
        dep_fz,
        dep_alpha_scale,
        dep_nx,
        dep_ny,
        dep_nz,
        dep_off_x,
        dep_off_y,
        dep_off_z,
        glob_nx,
        glob_ny,
        glob_nz,
        dep_on,
        dep_has_grid,
    );

    let (vx_cand, vy_cand, vz_cand, jx, jy, jz) = if ws > 0.0_f32 {
        part_schiller_naumann_step(vx0, vy0, vz0, ufx, ufy, ufz, rho_p, d, nu, gx, gy, gz, fdx, fdy, fdz, nz)
    } else {
        let mp = rho_p * 0.5235987755982989_f32 * d * d * d;
        let inv_mp = 1.0_f32 / mp.max(1.0e-30_f32);
        (
            vx0 + gx + fdx * inv_mp,
            vy0 + gy + fdy * inv_mp,
            if nz == 1u32 { 0.0_f32 } else { vz0 + gz + fdz * inv_mp },
            0.0_f32,
            0.0_f32,
            0.0_f32,
        )
    };

    let x_cand = x0 + 0.5_f32 * (vx0 + vx_cand);
    let y_cand = y0 + 0.5_f32 * (vy0 + vy_cand);
    let z_cand = if nz == 1u32 { 0.5_f32 } else { z0 + 0.5_f32 * (vz0 + vz_cand) };

    let (x_new, y_new, z_new, vx_new, vy_new, vz_new, act_new) = part_apply_bc(
        x0,
        y0,
        z0,
        x_cand,
        y_cand,
        z_cand,
        vx_cand,
        vy_cand,
        vz_cand,
        e_p,
        nx,
        ny,
        nz,
        flags,
        split_mask,
        periodic_mask,
        closed_outer_mask,
        halo_w,
        hx,
        hy,
        hz,
        inx,
        iny,
        inz,
        migrated_flag,
    );

    pv[base] = x_new;
    pv[base + 1usize] = y_new;
    pv[base + 2usize] = z_new;
    pv[base + 3usize] = vx_new;
    pv[base + 4usize] = vy_new;
    pv[base + 5usize] = vz_new;

    if act_new == 0u32 {
        active[i] = 0u32;
        for m in 0usize..6usize {
            old_fj[base + m] = 0.0_f32;
        }
        terminate!();
    }

    let spread_ok = part_spread_at_native(
        f_field,
        flags,
        x_new,
        y_new,
        z_new,
        jx,
        jy,
        jz,
        nx,
        ny,
        nz,
        split_mask,
        closed_outer_mask,
        halo_w,
        fs_enabled,
    );
    if spread_ok {
        old_fj[base] = jx;
        old_fj[base + 1usize] = jy;
        old_fj[base + 2usize] = jz;
        old_fj[base + 3usize] = x_new;
        old_fj[base + 4usize] = y_new;
        old_fj[base + 5usize] = z_new;
    } else {
        for m in 0usize..6usize {
            old_fj[base + m] = 0.0_f32;
        }
    }
}

/// Two-way coupled Schiller–Naumann / Stokes particle kernel using `Atomic<u32>` CAS (`!SHADER_FLOAT32_ATOMIC`).
#[cube(launch_unchecked)]
pub fn particles_couple_cas_kernel(
    rho: &[f32],
    u: &[f32],
    flags: &[u32],
    f_field: &[Atomic<u32>],
    dep_grid: &[f32],
    pv: &mut [f32],
    old_fj: &mut [f32],
    active: &mut [u32],
    migrated_flag: &[Atomic<u32>],
    np: u32,
    rho_p: f32,
    d: f32,
    nu: f32,
    e_p: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    dep_fx: f32,
    dep_fy: f32,
    dep_fz: f32,
    dep_alpha_scale: f32,
    dep_nx: u32,
    dep_ny: u32,
    dep_nz: u32,
    dep_off_x: f32,
    dep_off_y: f32,
    dep_off_z: f32,
    glob_nx: u32,
    glob_ny: u32,
    glob_nz: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    periodic_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    hx: u32,
    hy: u32,
    hz: u32,
    inx: u32,
    iny: u32,
    inz: u32,
    #[comptime] dep_on: bool,
    #[comptime] dep_has_grid: bool,
    #[comptime] fs_enabled: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(PART_WORKGROUP) + UNIT_POS;
    if i_u32 >= np {
        terminate!();
    }
    let i = i_u32 as usize;
    let act = active[i];
    if act == 0u32 {
        terminate!();
    }

    let base = i * 6usize;
    let jox = old_fj[base];
    let joy = old_fj[base + 1usize];
    let joz = old_fj[base + 2usize];
    let ox = old_fj[base + 3usize];
    let oy = old_fj[base + 4usize];
    let oz = old_fj[base + 5usize];
    if jox != 0.0_f32 || joy != 0.0_f32 || joz != 0.0_f32 {
        let _ = part_spread_at_cas(
            f_field,
            flags,
            ox,
            oy,
            oz,
            -jox,
            -joy,
            -joz,
            nx,
            ny,
            nz,
            split_mask,
            closed_outer_mask,
            halo_w,
            fs_enabled,
        );
    }

    let x0 = pv[base];
    let y0 = pv[base + 1usize];
    let z0 = if nz == 1u32 { 0.5_f32 } else { pv[base + 2usize] };
    let vx0 = pv[base + 3usize];
    let vy0 = pv[base + 4usize];
    let vz0 = if nz == 1u32 { 0.0_f32 } else { pv[base + 5usize] };

    let (ws, _rf, ufx, ufy, ufz) =
        part_sample_rho_u(x0, y0, z0, rho, u, flags, nx, ny, nz, split_mask, closed_outer_mask, halo_w, fs_enabled, false);
    let (fdx, fdy, fdz) = dep_sample_grad(
        x0,
        y0,
        z0,
        dep_grid,
        dep_fx,
        dep_fy,
        dep_fz,
        dep_alpha_scale,
        dep_nx,
        dep_ny,
        dep_nz,
        dep_off_x,
        dep_off_y,
        dep_off_z,
        glob_nx,
        glob_ny,
        glob_nz,
        dep_on,
        dep_has_grid,
    );

    let (vx_cand, vy_cand, vz_cand, jx, jy, jz) = if ws > 0.0_f32 {
        part_schiller_naumann_step(vx0, vy0, vz0, ufx, ufy, ufz, rho_p, d, nu, gx, gy, gz, fdx, fdy, fdz, nz)
    } else {
        let mp = rho_p * 0.5235987755982989_f32 * d * d * d;
        let inv_mp = 1.0_f32 / mp.max(1.0e-30_f32);
        (
            vx0 + gx + fdx * inv_mp,
            vy0 + gy + fdy * inv_mp,
            if nz == 1u32 { 0.0_f32 } else { vz0 + gz + fdz * inv_mp },
            0.0_f32,
            0.0_f32,
            0.0_f32,
        )
    };

    let x_cand = x0 + 0.5_f32 * (vx0 + vx_cand);
    let y_cand = y0 + 0.5_f32 * (vy0 + vy_cand);
    let z_cand = if nz == 1u32 { 0.5_f32 } else { z0 + 0.5_f32 * (vz0 + vz_cand) };

    let (x_new, y_new, z_new, vx_new, vy_new, vz_new, act_new) = part_apply_bc(
        x0,
        y0,
        z0,
        x_cand,
        y_cand,
        z_cand,
        vx_cand,
        vy_cand,
        vz_cand,
        e_p,
        nx,
        ny,
        nz,
        flags,
        split_mask,
        periodic_mask,
        closed_outer_mask,
        halo_w,
        hx,
        hy,
        hz,
        inx,
        iny,
        inz,
        migrated_flag,
    );

    pv[base] = x_new;
    pv[base + 1usize] = y_new;
    pv[base + 2usize] = z_new;
    pv[base + 3usize] = vx_new;
    pv[base + 4usize] = vy_new;
    pv[base + 5usize] = vz_new;

    if act_new == 0u32 {
        active[i] = 0u32;
        for m in 0usize..6usize {
            old_fj[base + m] = 0.0_f32;
        }
        terminate!();
    }

    let spread_ok = part_spread_at_cas(
        f_field,
        flags,
        x_new,
        y_new,
        z_new,
        jx,
        jy,
        jz,
        nx,
        ny,
        nz,
        split_mask,
        closed_outer_mask,
        halo_w,
        fs_enabled,
    );
    if spread_ok {
        old_fj[base] = jx;
        old_fj[base + 1usize] = jy;
        old_fj[base + 2usize] = jz;
        old_fj[base + 3usize] = x_new;
        old_fj[base + 4usize] = y_new;
        old_fj[base + 5usize] = z_new;
    } else {
        for m in 0usize..6usize {
            old_fj[base + m] = 0.0_f32;
        }
    }
}

/// Removes (`-J_old` at `X_old`) stored impulses from `f_field` via native `Atomic<f32>`.
#[cube(launch_unchecked)]
pub fn particles_remove_forces_native_kernel(
    flags: &[u32],
    f_field: &[Atomic<f32>],
    old_fj: &mut [f32],
    np: u32,
    clear_old_fj: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] fs_enabled: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(PART_WORKGROUP) + UNIT_POS;
    if i_u32 >= np {
        terminate!();
    }
    let base = (i_u32 as usize) * 6usize;
    let jox = old_fj[base];
    let joy = old_fj[base + 1usize];
    let joz = old_fj[base + 2usize];
    let ox = old_fj[base + 3usize];
    let oy = old_fj[base + 4usize];
    let oz = old_fj[base + 5usize];
    if jox != 0.0_f32 || joy != 0.0_f32 || joz != 0.0_f32 {
        let _ = part_spread_at_native(
            f_field,
            flags,
            ox,
            oy,
            oz,
            -jox,
            -joy,
            -joz,
            nx,
            ny,
            nz,
            split_mask,
            closed_outer_mask,
            halo_w,
            fs_enabled,
        );
    }
    if clear_old_fj != 0u32 {
        for m in 0usize..6usize {
            old_fj[base + m] = 0.0_f32;
        }
    }
}

/// Removes (`-J_old` at `X_old`) stored impulses from `f_field` via `Atomic<u32>` CAS.
#[cube(launch_unchecked)]
pub fn particles_remove_forces_cas_kernel(
    flags: &[u32],
    f_field: &[Atomic<u32>],
    old_fj: &mut [f32],
    np: u32,
    clear_old_fj: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] fs_enabled: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(PART_WORKGROUP) + UNIT_POS;
    if i_u32 >= np {
        terminate!();
    }
    let base = (i_u32 as usize) * 6usize;
    let jox = old_fj[base];
    let joy = old_fj[base + 1usize];
    let joz = old_fj[base + 2usize];
    let ox = old_fj[base + 3usize];
    let oy = old_fj[base + 4usize];
    let oz = old_fj[base + 5usize];
    if jox != 0.0_f32 || joy != 0.0_f32 || joz != 0.0_f32 {
        let _ = part_spread_at_cas(
            f_field,
            flags,
            ox,
            oy,
            oz,
            -jox,
            -joy,
            -joz,
            nx,
            ny,
            nz,
            split_mask,
            closed_outer_mask,
            halo_w,
            fs_enabled,
        );
    }
    if clear_old_fj != 0u32 {
        for m in 0usize..6usize {
            old_fj[base + m] = 0.0_f32;
        }
    }
}

/// Seeds (`+J_old` at `X_old`) stored impulses into `f_field` via native `Atomic<f32>`.
#[cube(launch_unchecked)]
pub fn particles_seed_forces_native_kernel(
    flags: &[u32],
    f_field: &[Atomic<f32>],
    old_fj: &[f32],
    active: &[u32],
    np: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] fs_enabled: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(PART_WORKGROUP) + UNIT_POS;
    if i_u32 >= np {
        terminate!();
    }
    let i = i_u32 as usize;
    if active[i] == 0u32 {
        terminate!();
    }
    let base = i * 6usize;
    let jox = old_fj[base];
    let joy = old_fj[base + 1usize];
    let joz = old_fj[base + 2usize];
    let ox = old_fj[base + 3usize];
    let oy = old_fj[base + 4usize];
    let oz = old_fj[base + 5usize];
    if jox != 0.0_f32 || joy != 0.0_f32 || joz != 0.0_f32 {
        let _ = part_spread_at_native(
            f_field,
            flags,
            ox,
            oy,
            oz,
            jox,
            joy,
            joz,
            nx,
            ny,
            nz,
            split_mask,
            closed_outer_mask,
            halo_w,
            fs_enabled,
        );
    }
}

/// Seeds (`+J_old` at `X_old`) stored impulses into `f_field` via `Atomic<u32>` CAS.
#[cube(launch_unchecked)]
pub fn particles_seed_forces_cas_kernel(
    flags: &[u32],
    f_field: &[Atomic<u32>],
    old_fj: &[f32],
    active: &[u32],
    np: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] fs_enabled: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(PART_WORKGROUP) + UNIT_POS;
    if i_u32 >= np {
        terminate!();
    }
    let i = i_u32 as usize;
    if active[i] == 0u32 {
        terminate!();
    }
    let base = i * 6usize;
    let jox = old_fj[base];
    let joy = old_fj[base + 1usize];
    let joz = old_fj[base + 2usize];
    let ox = old_fj[base + 3usize];
    let oy = old_fj[base + 4usize];
    let oz = old_fj[base + 5usize];
    if jox != 0.0_f32 || joy != 0.0_f32 || joz != 0.0_f32 {
        let _ = part_spread_at_cas(
            f_field,
            flags,
            ox,
            oy,
            oz,
            jox,
            joy,
            joz,
            nx,
            ny,
            nz,
            split_mask,
            closed_outer_mask,
            halo_w,
            fs_enabled,
        );
    }
}

/// Dispatches RK2 passive particle advection (`particles_advect_passive_kernel`) with optional DEP drift.
pub fn launch_particles_advect_passive_dep(
    client: &Client,
    cfg: ParticlesLaunchCfg,
    dep: DepKernelCfg,
    dep_grid: Option<&Handle>,
    u: &Handle,
    flags: &Handle,
    pv: &Handle,
    active: &Handle,
    migrated_flag: &Handle,
) {
    let n_cells = (cfg.nx as usize) * (cfg.ny as usize) * (cfg.nz as usize);
    if n_cells == 0 || cfg.np == 0 {
        return;
    }
    let np = cfg.np as usize;
    let nu = cfg.nu_lat.max(1.0e-12_f32);
    let dep_has_grid = dep.enabled && dep.has_grid && dep_grid.is_some();
    let (dep_handle, dep_len) = if let (true, Some(h)) = (dep_has_grid, dep_grid) {
        let nc = (dep.grid_dims[0] as usize) * (dep.grid_dims[1] as usize) * (dep.grid_dims[2] as usize);
        (h, (3 * nc).max(3))
    } else {
        (u, 3 * n_cells)
    };
    let (cube_count, cube_dim) = linear_dispatch_64(cfg.np);
    unsafe {
        particles_advect_passive_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(dep_handle.clone(), dep_len),
            BufferArg::from_raw_parts(pv.clone(), PART_PV_STRIDE * np),
            BufferArg::from_raw_parts(active.clone(), np),
            BufferArg::from_raw_parts(migrated_flag.clone(), 1),
            cfg.np,
            cfg.diameter,
            nu,
            cfg.restitution,
            dep.f_uniform[0],
            dep.f_uniform[1],
            dep.f_uniform[2],
            dep.alpha_scale,
            dep.grid_dims[0].max(1),
            dep.grid_dims[1].max(1),
            dep.grid_dims[2].max(1),
            dep.coord_offset[0],
            dep.coord_offset[1],
            dep.coord_offset[2],
            dep.global_dims[0].max(1),
            dep.global_dims[1].max(1),
            dep.global_dims[2].max(1),
            cfg.nx,
            cfg.ny,
            cfg.nz,
            cfg.split_mask,
            cfg.periodic_mask,
            cfg.closed_outer_mask,
            cfg.halo_w,
            cfg.ibox.hx,
            cfg.ibox.hy,
            cfg.ibox.hz,
            cfg.ibox.inx,
            cfg.ibox.iny,
            cfg.ibox.inz,
            cfg.fs_enabled,
            dep.enabled,
            dep_has_grid,
        );
    }
}

/// Dispatches RK2 passive particle advection (`particles_advect_passive_kernel`).
pub fn launch_particles_advect_passive(
    client: &Client,
    cfg: ParticlesLaunchCfg,
    u: &Handle,
    flags: &Handle,
    pv: &Handle,
    active: &Handle,
    migrated_flag: &Handle,
) {
    launch_particles_advect_passive_dep(
        client,
        cfg,
        DepKernelCfg::default(),
        None,
        u,
        flags,
        pv,
        active,
        migrated_flag,
    );
}

/// Dispatches two-way coupled Schiller–Naumann / Stokes particle update with optional DEP forcing
/// and Peskin impulse spread.
pub fn launch_particles_couple_stokes_dep(
    client: &Client,
    cfg: ParticlesLaunchCfg,
    native_f32_atomic: bool,
    dep: DepKernelCfg,
    dep_grid: Option<&Handle>,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    pv: &Handle,
    old_fj: &Handle,
    active: &Handle,
    migrated_flag: &Handle,
) {
    let n_cells = (cfg.nx as usize) * (cfg.ny as usize) * (cfg.nz as usize);
    if n_cells == 0 || cfg.np == 0 {
        return;
    }
    let np = cfg.np as usize;
    let nu = cfg.nu_lat.max(1.0e-12_f32);
    let dep_has_grid = dep.enabled && dep.has_grid && dep_grid.is_some();
    let (dep_handle, dep_len) = if let (true, Some(h)) = (dep_has_grid, dep_grid) {
        let nc = (dep.grid_dims[0] as usize) * (dep.grid_dims[1] as usize) * (dep.grid_dims[2] as usize);
        (h, (3 * nc).max(3))
    } else {
        (rho, n_cells)
    };
    let (cube_count, cube_dim) = linear_dispatch_64(cfg.np);
    unsafe {
        if native_f32_atomic {
            particles_couple_native_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(dep_handle.clone(), dep_len),
                BufferArg::from_raw_parts(pv.clone(), PART_PV_STRIDE * np),
                BufferArg::from_raw_parts(old_fj.clone(), PART_OLD_FJ_STRIDE * np),
                BufferArg::from_raw_parts(active.clone(), np),
                BufferArg::from_raw_parts(migrated_flag.clone(), 1),
                cfg.np,
                cfg.rho_p,
                cfg.diameter,
                nu,
                cfg.restitution,
                cfg.g_lat[0],
                cfg.g_lat[1],
                cfg.g_lat[2],
                dep.f_uniform[0],
                dep.f_uniform[1],
                dep.f_uniform[2],
                dep.alpha_scale,
                dep.grid_dims[0].max(1),
                dep.grid_dims[1].max(1),
                dep.grid_dims[2].max(1),
                dep.coord_offset[0],
                dep.coord_offset[1],
                dep.coord_offset[2],
                dep.global_dims[0].max(1),
                dep.global_dims[1].max(1),
                dep.global_dims[2].max(1),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                cfg.split_mask,
                cfg.periodic_mask,
                cfg.closed_outer_mask,
                cfg.halo_w,
                cfg.ibox.hx,
                cfg.ibox.hy,
                cfg.ibox.hz,
                cfg.ibox.inx,
                cfg.ibox.iny,
                cfg.ibox.inz,
                dep.enabled,
                dep_has_grid,
                cfg.fs_enabled,
            );
        } else {
            particles_couple_cas_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(dep_handle.clone(), dep_len),
                BufferArg::from_raw_parts(pv.clone(), PART_PV_STRIDE * np),
                BufferArg::from_raw_parts(old_fj.clone(), PART_OLD_FJ_STRIDE * np),
                BufferArg::from_raw_parts(active.clone(), np),
                BufferArg::from_raw_parts(migrated_flag.clone(), 1),
                cfg.np,
                cfg.rho_p,
                cfg.diameter,
                nu,
                cfg.restitution,
                cfg.g_lat[0],
                cfg.g_lat[1],
                cfg.g_lat[2],
                dep.f_uniform[0],
                dep.f_uniform[1],
                dep.f_uniform[2],
                dep.alpha_scale,
                dep.grid_dims[0].max(1),
                dep.grid_dims[1].max(1),
                dep.grid_dims[2].max(1),
                dep.coord_offset[0],
                dep.coord_offset[1],
                dep.coord_offset[2],
                dep.global_dims[0].max(1),
                dep.global_dims[1].max(1),
                dep.global_dims[2].max(1),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                cfg.split_mask,
                cfg.periodic_mask,
                cfg.closed_outer_mask,
                cfg.halo_w,
                cfg.ibox.hx,
                cfg.ibox.hy,
                cfg.ibox.hz,
                cfg.ibox.inx,
                cfg.ibox.iny,
                cfg.ibox.inz,
                dep.enabled,
                dep_has_grid,
                cfg.fs_enabled,
            );
        }
    }
}

/// Dispatches two-way coupled Schiller–Naumann / Stokes particle update and Peskin impulse spread.
pub fn launch_particles_couple_stokes(
    client: &Client,
    cfg: ParticlesLaunchCfg,
    native_f32_atomic: bool,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    pv: &Handle,
    old_fj: &Handle,
    active: &Handle,
    migrated_flag: &Handle,
) {
    launch_particles_couple_stokes_dep(
        client,
        cfg,
        native_f32_atomic,
        DepKernelCfg::default(),
        None,
        rho,
        u,
        flags,
        f_field,
        pv,
        old_fj,
        active,
        migrated_flag,
    );
}

/// Subtracts previously applied impulses (`-J_old` at `X_old`) from `f_field` and optionally zeroes `old_fj`.
pub fn launch_particles_remove_forces(
    client: &Client,
    cfg: ParticlesLaunchCfg,
    native_f32_atomic: bool,
    flags: &Handle,
    f_field: &Handle,
    old_fj: &Handle,
    clear_old_fj: bool,
) {
    let n_cells = (cfg.nx as usize) * (cfg.ny as usize) * (cfg.nz as usize);
    if n_cells == 0 || cfg.np == 0 {
        return;
    }
    let np = cfg.np as usize;
    let (cube_count, cube_dim) = linear_dispatch_64(cfg.np);
    unsafe {
        if native_f32_atomic {
            particles_remove_forces_native_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(old_fj.clone(), PART_OLD_FJ_STRIDE * np),
                cfg.np,
                u32::from(clear_old_fj),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                cfg.split_mask,
                cfg.closed_outer_mask,
                cfg.halo_w,
                cfg.fs_enabled,
            );
        } else {
            particles_remove_forces_cas_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(old_fj.clone(), PART_OLD_FJ_STRIDE * np),
                cfg.np,
                u32::from(clear_old_fj),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                cfg.split_mask,
                cfg.closed_outer_mask,
                cfg.halo_w,
                cfg.fs_enabled,
            );
        }
    }
}

/// Spreads stored impulses (`+J_old` at `X_old`) into `f_field` for `RESTORE` or post-migration seeding.
pub fn launch_particles_seed_forces(
    client: &Client,
    cfg: ParticlesLaunchCfg,
    native_f32_atomic: bool,
    flags: &Handle,
    f_field: &Handle,
    old_fj: &Handle,
    active: &Handle,
) {
    let n_cells = (cfg.nx as usize) * (cfg.ny as usize) * (cfg.nz as usize);
    if n_cells == 0 || cfg.np == 0 {
        return;
    }
    let np = cfg.np as usize;
    let (cube_count, cube_dim) = linear_dispatch_64(cfg.np);
    unsafe {
        if native_f32_atomic {
            particles_seed_forces_native_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(old_fj.clone(), PART_OLD_FJ_STRIDE * np),
                BufferArg::from_raw_parts(active.clone(), np),
                cfg.np,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                cfg.split_mask,
                cfg.closed_outer_mask,
                cfg.halo_w,
                cfg.fs_enabled,
            );
        } else {
            particles_seed_forces_cas_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(old_fj.clone(), PART_OLD_FJ_STRIDE * np),
                BufferArg::from_raw_parts(active.clone(), np),
                cfg.np,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                cfg.split_mask,
                cfg.closed_outer_mask,
                cfg.halo_w,
                cfg.fs_enabled,
            );
        }
    }
}

#[cube]
fn f32_is_non_finite_bits(v: f32) -> bool {
    (u32::reinterpret(v) & 0x7FFF_FFFF_u32) >= 0x7F80_0000_u32
}

/// GPU workgroup reduction of exact scalar particle metrics over all `0..np` particles
/// (active count, global position sum, velocity sum, speed sum, `|v|^2` sum, max speed,
/// and non-finite sentinel), writing `PART_METRICS_STRIDE` floats per workgroup.
#[cube(launch_unchecked)]
pub fn part_metrics_reduce_kernel(
    pv: &[f32],
    active: &[u32],
    out_red: &mut [f32],
    np: u32,
    off_x: f32,
    off_y: f32,
    off_z: f32,
) {
    let np_u = np as usize;
    let total_threads = CUBE_COUNT * comptime!(PART_METRICS_WORKGROUP as usize);

    let mut l_cnt = 0.0_f32;
    let mut l_px = 0.0_f32;
    let mut l_py = 0.0_f32;
    let mut l_pz = 0.0_f32;
    let mut l_vx = 0.0_f32;
    let mut l_vy = 0.0_f32;
    let mut l_vz = 0.0_f32;
    let mut l_spd = 0.0_f32;
    let mut l_v2 = 0.0_f32;
    let mut l_max = 0.0_f32;
    let mut l_nf = 0.0_f32;

    let mut tid = ABSOLUTE_POS;
    while tid < np_u {
        if active[tid] != 0u32 {
            let b = tid * 6usize;
            let px = pv[b] - off_x;
            let py = pv[b + 1usize] - off_y;
            let pz = pv[b + 2usize] - off_z;
            let vx = pv[b + 3usize];
            let vy = pv[b + 4usize];
            let vz = pv[b + 5usize];
            let bad = f32_is_non_finite_bits(px)
                || f32_is_non_finite_bits(py)
                || f32_is_non_finite_bits(pz)
                || f32_is_non_finite_bits(vx)
                || f32_is_non_finite_bits(vy)
                || f32_is_non_finite_bits(vz);
            if bad {
                l_nf = 1.0_f32;
            } else {
                let v2 = vx * vx + vy * vy + vz * vz;
                let spd = v2.sqrt();
                l_cnt += 1.0_f32;
                l_px += px;
                l_py += py;
                l_pz += pz;
                l_vx += vx;
                l_vy += vy;
                l_vz += vz;
                l_spd += spd;
                l_v2 += v2;
                if spd > l_max {
                    l_max = spd;
                }
            }
        }
        tid += total_threads;
    }

    comptime!(assert_eq!(PART_METRICS_WORKGROUP, 128));
    let mut s_cnt = Shared::<[f32]>::new_slice(128usize);
    let mut s_px = Shared::<[f32]>::new_slice(128usize);
    let mut s_py = Shared::<[f32]>::new_slice(128usize);
    let mut s_pz = Shared::<[f32]>::new_slice(128usize);
    let mut s_vx = Shared::<[f32]>::new_slice(128usize);
    let mut s_vy = Shared::<[f32]>::new_slice(128usize);
    let mut s_vz = Shared::<[f32]>::new_slice(128usize);
    let mut s_spd = Shared::<[f32]>::new_slice(128usize);
    let mut s_v2 = Shared::<[f32]>::new_slice(128usize);
    let mut s_max = Shared::<[f32]>::new_slice(128usize);
    let mut s_nf = Shared::<[f32]>::new_slice(128usize);

    let upos = UNIT_POS as usize;
    s_cnt[upos] = l_cnt;
    s_px[upos] = l_px;
    s_py[upos] = l_py;
    s_pz[upos] = l_pz;
    s_vx[upos] = l_vx;
    s_vy[upos] = l_vy;
    s_vz[upos] = l_vz;
    s_spd[upos] = l_spd;
    s_v2[upos] = l_v2;
    s_max[upos] = l_max;
    s_nf[upos] = l_nf;
    sync_cube();

    let mut stride = 64usize;
    while stride > 0usize {
        if upos < stride {
            s_cnt[upos] += s_cnt[upos + stride];
            s_px[upos] += s_px[upos + stride];
            s_py[upos] += s_py[upos + stride];
            s_pz[upos] += s_pz[upos + stride];
            s_vx[upos] += s_vx[upos + stride];
            s_vy[upos] += s_vy[upos + stride];
            s_vz[upos] += s_vz[upos + stride];
            s_spd[upos] += s_spd[upos + stride];
            s_v2[upos] += s_v2[upos + stride];
            let cand = s_max[upos + stride];
            if cand > s_max[upos] {
                s_max[upos] = cand;
            }
            let nf_c = s_nf[upos + stride];
            if nf_c > s_nf[upos] {
                s_nf[upos] = nf_c;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        let g = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
        let o = g * comptime!(PART_METRICS_STRIDE);
        out_red[o] = s_cnt[0usize];
        out_red[o + 1usize] = s_px[0usize];
        out_red[o + 2usize] = s_py[0usize];
        out_red[o + 3usize] = s_pz[0usize];
        out_red[o + 4usize] = s_vx[0usize];
        out_red[o + 5usize] = s_vy[0usize];
        out_red[o + 6usize] = s_vz[0usize];
        out_red[o + 7usize] = s_spd[0usize];
        out_red[o + 8usize] = s_v2[0usize];
        out_red[o + 9usize] = s_max[0usize];
        out_red[o + 10usize] = s_nf[0usize];
    }
}

/// Launches GPU reduction of exact particle scalar metrics into `out_red` and returns the
/// number of workgroups launched.
pub fn launch_part_metrics_reduce(
    client: &Client,
    np: u32,
    coord_offset: [f32; 3],
    pv: &Handle,
    active: &Handle,
    out_red: &Handle,
) -> u32 {
    let groups = part_metrics_groups(np);
    if groups == 0 {
        return 0;
    }
    let np_u = np as usize;
    let out_len = PART_METRICS_STRIDE * (groups as usize);
    unsafe {
        part_metrics_reduce_kernel::launch_unchecked(
            client,
            CubeCount::Static(groups, 1, 1),
            CubeDim::new_1d(PART_METRICS_WORKGROUP),
            BufferArg::from_raw_parts(pv.clone(), PART_PV_STRIDE * np_u),
            BufferArg::from_raw_parts(active.clone(), np_u),
            BufferArg::from_raw_parts(out_red.clone(), out_len),
            np,
            coord_offset[0],
            coord_offset[1],
            coord_offset[2],
        );
    }
    groups
}

/// Folds `n_groups` workgroup partial rows emitted by [`part_metrics_reduce_kernel`] into exact
/// double-precision aggregates.
pub fn sum_part_metrics_partials(partials: &[f32], n_groups: u32) -> PartMetricsAccum {
    let mut acc = PartMetricsAccum::default();
    let ng = (n_groups as usize).min(partials.len() / PART_METRICS_STRIDE);
    for g in 0..ng {
        let o = g * PART_METRICS_STRIDE;
        let cnt = partials[o];
        if !cnt.is_finite() || partials[o + 10] > 0.0_f32 {
            acc.non_finite = true;
            continue;
        }
        acc.active_count += cnt.round().max(0.0) as u64;
        acc.sum_pos[0] += partials[o + 1] as f64;
        acc.sum_pos[1] += partials[o + 2] as f64;
        acc.sum_pos[2] += partials[o + 3] as f64;
        acc.sum_vel[0] += partials[o + 4] as f64;
        acc.sum_vel[1] += partials[o + 5] as f64;
        acc.sum_vel[2] += partials[o + 6] as f64;
        acc.sum_speed += partials[o + 7] as f64;
        acc.sum_v2 += partials[o + 8] as f64;
        let ms = partials[o + 9] as f64;
        if ms > acc.max_speed {
            acc.max_speed = ms;
        }
        if !acc.sum_pos[0].is_finite()
            || !acc.sum_pos[1].is_finite()
            || !acc.sum_pos[2].is_finite()
            || !acc.sum_vel[0].is_finite()
            || !acc.sum_vel[1].is_finite()
            || !acc.sum_vel[2].is_finite()
            || !acc.sum_speed.is_finite()
            || !acc.sum_v2.is_finite()
            || !ms.is_finite()
        {
            acc.non_finite = true;
        }
    }
    acc
}

/// CPU reference reduction matching [`part_metrics_reduce_kernel`] over all `0..active.len()` particles.
pub fn host_compute_part_metrics(pv: &[f32], active: &[u32], coord_offset: [f32; 3]) -> PartMetricsAccum {
    let mut acc = PartMetricsAccum::default();
    let n = active.len().min(pv.len() / PART_PV_STRIDE);
    for i in 0..n {
        if active[i] == 0 {
            continue;
        }
        let b = i * PART_PV_STRIDE;
        let px = pv[b] - coord_offset[0];
        let py = pv[b + 1] - coord_offset[1];
        let pz = pv[b + 2] - coord_offset[2];
        let vx = pv[b + 3];
        let vy = pv[b + 4];
        let vz = pv[b + 5];
        if !(px.is_finite() && py.is_finite() && pz.is_finite() && vx.is_finite() && vy.is_finite() && vz.is_finite()) {
            acc.non_finite = true;
            continue;
        }
        let v2 = (vx as f64) * (vx as f64) + (vy as f64) * (vy as f64) + (vz as f64) * (vz as f64);
        let spd = v2.sqrt();
        acc.active_count += 1;
        acc.sum_pos[0] += px as f64;
        acc.sum_pos[1] += py as f64;
        acc.sum_pos[2] += pz as f64;
        acc.sum_vel[0] += vx as f64;
        acc.sum_vel[1] += vy as f64;
        acc.sum_vel[2] += vz as f64;
        acc.sum_speed += spd;
        acc.sum_v2 += v2;
        if spd > acc.max_speed {
            acc.max_speed = spd;
        }
    }
    acc
}

/// CPU-mirrored Schiller–Naumann semi-implicit step with Taylor cancellation guard (`1/tau_p < 1e-4`)
/// and optional external dielectrophoretic force `f_dep`, matching `part_schiller_naumann_step`.
pub fn host_eval_coupled_stokes_dep(
    v0: [f32; 3],
    u_f: [f32; 3],
    rho_p: f32,
    d: f32,
    nu: f32,
    g_lat: [f32; 3],
    f_dep: [f32; 3],
    is_2d: bool,
) -> ([f32; 3], [f32; 3], f32) {
    let pi_6 = std::f64::consts::PI as f32 / 6.0_f32;
    let vp = pi_6 * d * d * d;
    let mp = rho_p * vp;
    let dvx = u_f[0] - v0[0];
    let dvy = u_f[1] - v0[1];
    let dvz = if is_2d { 0.0_f32 } else { u_f[2] - v0[2] };
    let v_rel = (dvx * dvx + dvy * dvy + dvz * dvz).sqrt();
    let re_p = v_rel * d / nu;
    let re_pow = if re_p > 1.0e-30_f32 { (0.687_f32 * re_p.ln()).exp() } else { 0.0_f32 };
    let c_sn = 1.0_f32 + 0.15_f32 * re_pow;
    let tau_p = (rho_p * d * d) / (18.0_f32 * nu * c_sn);

    let g_scale = 1.0_f32 - 1.0_f32 / rho_p;
    let inv_mp = 1.0_f32 / mp.max(1.0e-30_f32);
    let geff = [
        g_scale * g_lat[0] + f_dep[0] * inv_mp,
        g_scale * g_lat[1] + f_dep[1] * inv_mp,
        if is_2d { 0.0_f32 } else { g_scale * g_lat[2] + f_dep[2] * inv_mp },
    ];

    let inv_tau = 1.0_f32 / tau_p.max(1.0e-30_f32);
    let (alpha_p, drift_g) = if inv_tau < 1.0e-4_f32 {
        let poly = 1.0_f32 - 0.5_f32 * inv_tau + (inv_tau * inv_tau) / 6.0_f32;
        (inv_tau * poly, poly)
    } else {
        let a = 1.0_f32 - (-inv_tau).exp();
        (a, a * tau_p)
    };
    let decay = 1.0_f32 - alpha_p;

    let v_new = [
        decay * v0[0] + alpha_p * u_f[0] + drift_g * geff[0],
        decay * v0[1] + alpha_p * u_f[1] + drift_g * geff[1],
        if is_2d { 0.0_f32 } else { decay * v0[2] + alpha_p * u_f[2] + drift_g * geff[2] },
    ];
    let submerged_w = (rho_p - 1.0_f32) * vp;
    let j = [
        submerged_w * g_lat[0] + f_dep[0] - mp * (v_new[0] - v0[0]),
        submerged_w * g_lat[1] + f_dep[1] - mp * (v_new[1] - v0[1]),
        if is_2d { 0.0_f32 } else { submerged_w * g_lat[2] + f_dep[2] - mp * (v_new[2] - v0[2]) },
    ];
    (v_new, j, tau_p)
}

/// CPU-mirrored Schiller–Naumann semi-implicit step with Taylor cancellation guard (`1/tau_p < 1e-4`),
/// matching `part_schiller_naumann_step`.
pub fn host_eval_coupled_stokes(
    v0: [f32; 3],
    u_f: [f32; 3],
    rho_p: f32,
    d: f32,
    nu: f32,
    g_lat: [f32; 3],
    is_2d: bool,
) -> ([f32; 3], [f32; 3], f32) {
    host_eval_coupled_stokes_dep(v0, u_f, rho_p, d, nu, g_lat, [0.0; 3], is_2d)
}

/// CPU-mirrored RK2 midpoint advection step on an arbitrary velocity evaluator `u_fn`.
pub fn host_eval_passive_rk2<F>(x0: [f32; 3], u_fn: F) -> ([f32; 3], [f32; 3])
where
    F: Fn([f32; 3]) -> [f32; 3],
{
    let u0 = u_fn(x0);
    let xm = [x0[0] + 0.5_f32 * u0[0], x0[1] + 0.5_f32 * u0[1], x0[2] + 0.5_f32 * u0[2]];
    let um = u_fn(xm);
    let x1 = [x0[0] + um[0], x0[1] + um[1], x0[2] + um[2]];
    let v1 = u_fn(x1);
    (x1, v1)
}

/// CPU-mirrored wall face reflection across the primary solid entry face with restitution `e_p`
/// (returning `(x_refl, v_refl)`).
pub fn host_reflect_solid_face(x0: [f32; 3], x_cand: [f32; 3], v_cand: [f32; 3], e_p: f32) -> ([f32; 3], [f32; 3]) {
    let mut best_ax = None;
    let mut best_t = -0.5_f32;
    let mut best_face = 0.0_f32;
    let mut best_dir = 0_i32;
    for ax in 0..3 {
        let i0 = x0[ax].floor() as i32;
        let i1 = x_cand[ax].floor() as i32;
        if i1 != i0 && x_cand[ax] != x0[ax] {
            let dir = if i1 > i0 { 1 } else { -1 };
            let face = if i1 > i0 { i1 as f32 } else { (i1 + 1) as f32 };
            let t = (face - x0[ax]) / (x_cand[ax] - x0[ax]);
            if t >= best_t && t <= 1.0001_f32 {
                best_t = t;
                best_ax = Some(ax);
                best_face = face;
                best_dir = dir;
            }
        }
    }
    let Some(ax) = best_ax else {
        return (x0, [-e_p * v_cand[0], -e_p * v_cand[1], -e_p * v_cand[2]]);
    };
    let mut xr = x_cand;
    let mut vr = v_cand;
    let mut r = best_face - e_p * (x_cand[ax] - best_face);
    if best_dir > 0 && r >= best_face {
        r = best_face - 1.0e-5_f32;
    } else if best_dir < 0 && r <= best_face {
        r = best_face + 1.0e-5_f32;
    }
    xr[ax] = r;
    vr[ax] = -e_p * v_cand[ax];
    (xr, vr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rk2_passive_poiseuille_and_rotational_accuracy() {
        // Channel Poiseuille flow u_x(y) = U0 * (1 - ((y - yc) / H)^2), u_y = 0.
        let u0 = 0.08_f32;
        let yc = 16.0_f32;
        let half_h = 15.0_f32;
        let mut x = [2.5_f32, 9.25_f32, 0.5_f32];
        let x_start = x;
        let poiseuille = |p: [f32; 3]| -> [f32; 3] {
            let eta = (p[1] - yc) / half_h;
            [u0 * (1.0_f32 - eta * eta), 0.0_f32, 0.0_f32]
        };
        let mut v = [0.0_f32; 3];
        for _ in 0..200 {
            (x, v) = host_eval_passive_rk2(x, poiseuille);
        }
        let expected_ux = poiseuille(x_start)[0];
        let expected_x = x_start[0] + 200.0_f32 * expected_ux;
        assert!((x[0] - expected_x).abs() < 1e-4, "Poiseuille drift: {}", x[0] - expected_x);
        assert!((x[1] - x_start[1]).abs() < 1e-7);
        assert!((v[0] - expected_ux).abs() < 1e-7);

        // Linear solid-body rotation u = (-w*y, w*x, 0): RK2 midpoint radius growth is O(w^4).
        let w = 0.05_f32;
        let mut p = [10.0_f32, 0.0_f32, 0.5_f32];
        let rot_flow = |q: [f32; 3]| -> [f32; 3] { [-w * q[1], w * q[0], 0.0_f32] };
        for _ in 0..40 {
            (p, _) = host_eval_passive_rk2(p, rot_flow);
        }
        let r_final = (p[0] * p[0] + p[1] * p[1]).sqrt();
        assert!((r_final - 10.0_f32).abs() < 1e-3, "RK2 radius error: {}", r_final - 10.0);
    }

    #[test]
    fn stokes_schiller_naumann_settling_and_taylor_guard() {
        // Low-Re Stokes regime settling to terminal velocity.
        let rho_p = 2.0_f32;
        let d = 0.25_f32;
        let nu = 0.1_f32;
        let g = [0.0_f32, -1.0e-4_f32, 0.0_f32];
        let mut v = [0.0_f32; 3];
        let mut j = [0.0_f32; 3];
        let mut tau_p = 0.0_f32;
        for _ in 0..500 {
            (v, j, tau_p) = host_eval_coupled_stokes(v, [0.0; 3], rho_p, d, nu, g, false);
        }
        let vp = (std::f64::consts::PI / 6.0) * (d as f64).powi(3);
        let re_term = (v[1].abs() as f64) * (d as f64) / (nu as f64);
        let c_sn = 1.0 + 0.15 * re_term.powf(0.687);
        let tau_expected = (rho_p as f64) * (d as f64).powi(2) / (18.0 * (nu as f64) * c_sn);
        let v_term_expected = tau_expected * (1.0 - 1.0 / (rho_p as f64)) * (g[1] as f64);
        assert!((tau_p as f64 - tau_expected).abs() / tau_expected < 1e-6);
        assert!(
            ((v[1] as f64) - v_term_expected).abs() / v_term_expected.abs() < 1e-5,
            "terminal velocity mismatch: got {} vs {}",
            v[1],
            v_term_expected
        );
        let submerged_w = ((rho_p as f64) - 1.0) * vp * (g[1] as f64);
        assert!(((j[1] as f64) - submerged_w).abs() < 1e-11);

        // Large-tau_p Taylor guard (1/tau_p < 1e-4) avoids 1 - exp(-x) cancellation.
        let rho_heavy = 1.0e6_f32;
        let nu_tiny = 1.0e-3_f32;
        let g_tiny = [0.0_f32, -1.0e-5_f32, 0.0_f32];
        let (v_big, _, tau_big) = host_eval_coupled_stokes([0.0; 3], [0.0; 3], rho_heavy, d, nu_tiny, g_tiny, true);
        assert!(1.0_f32 / tau_big < 1.0e-4_f32);
        let expected_step = (1.0 - 1.0 / rho_heavy) * g_tiny[1];
        assert!(
            (v_big[1] - expected_step).abs() / expected_step.abs() < 1e-4,
            "Taylor guard mismatch: got {} vs {}",
            v_big[1],
            expected_step
        );
    }

    #[test]
    fn exact_momentum_impulse_balance() {
        let rho_p = 3.25_f32;
        let d = 0.3_f32;
        let nu = 0.05_f32;
        let g = [2.0e-4_f32, -5.0e-4_f32, 1.0e-4_f32];
        let v0 = [0.03_f32, -0.02_f32, 0.01_f32];
        let u_f = [-0.01_f32, 0.04_f32, -0.005_f32];
        let (v1, j, _) = host_eval_coupled_stokes(v0, u_f, rho_p, d, nu, g, false);

        let vp = (std::f64::consts::PI / 6.0) * (d as f64).powi(3);
        let mp = (rho_p as f64) * vp;
        for ax in 0..3 {
            let lhs = (j[ax] as f64) + mp * ((v1[ax] as f64) - (v0[ax] as f64));
            let rhs = ((rho_p as f64) - 1.0) * vp * (g[ax] as f64);
            assert!((lhs - rhs).abs() < 1e-9, "impulse balance mismatch on axis {ax}: lhs={lhs} rhs={rhs}");
        }
    }

    #[test]
    fn solid_wall_reflection_restitution() {
        // Elastic bounce e_p = 1.0 across x = 1.0.
        let (xr1, vr1) = host_reflect_solid_face([1.1, 4.2, 0.5], [0.9, 4.3, 0.5], [-0.2, 0.1, 0.0], 1.0);
        assert!((xr1[0] - 1.1).abs() < 1e-6);
        assert!((xr1[1] - 4.3).abs() < 1e-6);
        assert!((vr1[0] - 0.2).abs() < 1e-6);
        assert!((vr1[1] - 0.1).abs() < 1e-6);

        // Partial restitution e_p = 0.5 across y = 10.0.
        let (xr2, vr2) = host_reflect_solid_face([5.2, 9.8, 2.1], [5.3, 10.4, 2.2], [0.1, 0.6, 0.1], 0.5);
        assert!((xr2[1] - 9.8).abs() < 1e-6);
        assert!((vr2[1] - (-0.3)).abs() < 1e-6);

        // Sticky wall e_p = 0.0 stays strictly outside solid cell [10, 11).
        let (xr0, vr0) = host_reflect_solid_face([5.2, 9.8, 2.1], [5.3, 10.4, 2.2], [0.1, 0.6, 0.1], 0.0);
        assert!(xr0[1] < 10.0);
        assert!((vr0[1] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn dep_stokes_drift_passive_and_coupled() {
        let d = 0.05_f32;
        let nu = 0.1_f32;
        let rho_p = 1.0_f32;
        let f_dep = [1.5e-5_f32, -2.5e-5_f32, 0.0_f32];
        let stokes_drag = 3.0_f64 * std::f64::consts::PI * (nu as f64) * (d as f64);
        let expected_v = [(f_dep[0] as f64) / stokes_drag, (f_dep[1] as f64) / stokes_drag, 0.0_f64];

        // Passive RK2 tracer velocity in quiescent fluid matches Stokes-DEP terminal velocity directly.
        let (_, v_pass) = host_eval_passive_rk2([4.0, 4.0, 0.5], |_| [expected_v[0] as f32, expected_v[1] as f32, 0.0]);
        assert!(((v_pass[0] as f64) - expected_v[0]).abs() < 1e-10);
        assert!(((v_pass[1] as f64) - expected_v[1]).abs() < 1e-10);

        // Coupled Schiller–Naumann converges to F_DEP / (3 pi nu d) with exact momentum transfer.
        let mut v = [0.0_f32; 3];
        for _ in 0..200 {
            let (vn, _, _) = host_eval_coupled_stokes_dep(v, [0.0; 3], rho_p, d, nu, [0.0; 3], f_dep, true);
            v = vn;
        }
        let rel_err =
            ((v[0] as f64 - expected_v[0]).hypot(v[1] as f64 - expected_v[1])) / expected_v[0].hypot(expected_v[1]);
        assert!(rel_err < 1e-3, "coupled Stokes-DEP rel_err={rel_err}");
    }

    #[test]
    fn part_metrics_partials_fold_matches_full_unthinned_population() {
        // 500 particles with non-uniform velocities so strided sampling would bias kinetic energy.
        let n = 500usize;
        let mut pv = vec![0.0_f32; n * PART_PV_STRIDE];
        let mut active = vec![1_u32; n];
        for i in 0..n {
            if i % 7 == 0 {
                active[i] = 0;
                continue;
            }
            let b = i * PART_PV_STRIDE;
            pv[b] = 2.0 + (i as f32) * 0.1;
            pv[b + 1] = 3.0 + ((i % 13) as f32) * 0.25;
            pv[b + 2] = 0.5;
            // Give odd indices much higher speed so stride=2 severely underestimates KE.
            let s = if i % 2 == 1 { 0.12_f32 } else { 0.01_f32 };
            pv[b + 3] = s;
            pv[b + 4] = 0.5 * s;
            pv[b + 5] = 0.0;
        }
        let exact = host_compute_part_metrics(&pv, &active, [0.0; 3]);
        // Simulate 4 workgroup partials partitioning the population.
        let mut partials = vec![0.0_f32; 4 * PART_METRICS_STRIDE];
        for g in 0..4 {
            let start = g * 125;
            let end = (start + 125).min(n);
            let sub = host_compute_part_metrics(
                &pv[start * PART_PV_STRIDE..end * PART_PV_STRIDE],
                &active[start..end],
                [0.0; 3],
            );
            let o = g * PART_METRICS_STRIDE;
            partials[o] = sub.active_count as f32;
            partials[o + 1] = sub.sum_pos[0] as f32;
            partials[o + 2] = sub.sum_pos[1] as f32;
            partials[o + 3] = sub.sum_pos[2] as f32;
            partials[o + 4] = sub.sum_vel[0] as f32;
            partials[o + 5] = sub.sum_vel[1] as f32;
            partials[o + 6] = sub.sum_vel[2] as f32;
            partials[o + 7] = sub.sum_speed as f32;
            partials[o + 8] = sub.sum_v2 as f32;
            partials[o + 9] = sub.max_speed as f32;
            partials[o + 10] = 0.0;
        }
        let folded = sum_part_metrics_partials(&partials, 4);
        assert_eq!(folded.active_count, exact.active_count);
        assert!(!folded.non_finite);
        assert!((folded.sum_v2 - exact.sum_v2).abs() < 1e-4);
        assert!((folded.max_speed - exact.max_speed).abs() < 1e-6);
        assert!((folded.sum_speed - exact.sum_speed).abs() < 1e-3);

        // Non-finite propagation flags divergence cleanly.
        partials[10] = 1.0;
        assert!(sum_part_metrics_partials(&partials, 4).non_finite);
    }
}
