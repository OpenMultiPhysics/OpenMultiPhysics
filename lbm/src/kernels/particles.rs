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

use crate::flags::{CELL_FLUID, FS_GAS, FS_MASK, MASK_BOUNDARY, CELL_EQUIL, CELL_MOVING, CELL_SOLID};
use crate::gpu::staging::HostStaging;
use crate::kernels::core::InteriorBox;
use crate::kernels::omp_ibm::ibm_cell_masked;

pub const PART_PV_STRIDE: usize = 6;
pub const PART_OLD_FJ_STRIDE: usize = 6;

const PART_WORKGROUP: u32 = 64;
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

/// Device buffers allocated per particle set (single-domain or per sub-domain).
#[derive(Clone, Debug)]
pub struct ParticleGpuBuffers {
    pub np: u32,
    pub pv: Handle,
    pub old_fj: Handle,
    pub active: Handle,
}

impl ParticleGpuBuffers {
    /// Allocates and uploads `[pv, old_fj, active]` onto `client`.
    pub fn upload(client: &Client, pv: &[f32], old_fj: &[f32], active: &[u32]) -> Self {
        let np = active.len() as u32;
        Self {
            np,
            pv: HostStaging::upload_slice(client, pv),
            old_fj: HostStaging::upload_slice(client, old_fj),
            active: HostStaging::upload_slice(client, active),
        }
    }

    /// Reads back `[pv, old_fj, active]` synchronously from `client`.
    pub fn read_all(&self, client: &Client) -> Result<(Vec<f32>, Vec<f32>, Vec<u32>), String> {
        let raw = HostStaging::read_many_sync(
            client,
            vec![self.pv.clone(), self.old_fj.clone(), self.active.clone()],
        )?;
        Ok((
            f32::from_bytes(&raw[0]).to_vec(),
            f32::from_bytes(&raw[1]).to_vec(),
            u32::from_bytes(&raw[2]).to_vec(),
        ))
    }
}

#[inline]
fn linear_dispatch_64(n_items: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_items.div_ceil(PART_WORKGROUP).max(1);
    let gx = n_groups.min(PART_MAX_GRID_X);
    let gy = n_groups.div_ceil(PART_MAX_GRID_X);
    (
        CubeCount::Static(gx, gy, 1),
        CubeDim::new_1d(PART_WORKGROUP),
    )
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
        let (ok, n) = ibm_cell_masked(
            x,
            y,
            z,
            nx,
            ny,
            nz,
            flags,
            split_mask,
            closed_outer_mask,
            halo_w,
        );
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
        let (wc, n) = part_weight(
            bx,
            by,
            bz,
            frx,
            fry,
            frz,
            c,
            nx,
            ny,
            nz,
            flags,
            split_mask,
            closed_outer_mask,
            halo_w,
        );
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
) -> f32 {
    let mut ws = 0.0_f32;
    for c in 0u32..8u32 {
        let (wc, n) = part_weight(
            bx,
            by,
            bz,
            frx,
            fry,
            frz,
            c,
            nx,
            ny,
            nz,
            flags,
            split_mask,
            closed_outer_mask,
            halo_w,
        );
        if wc > 0.0_f32 && part_is_valid_fluid(flags[n], false) {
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
    );
    let mut spread_ok = false;
    if ws > 0.0_f32 {
        spread_ok = true;
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        let inv_ws = 1.0_f32 / ws;
        for c in 0u32..8u32 {
            let (wc, n) = part_weight(
                bx,
                by,
                bz,
                frx,
                fry,
                frz,
                c,
                nx,
                ny,
                nz,
                flags,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
            if wc > 0.0_f32 && part_is_valid_fluid(flags[n], false) {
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
    );
    let mut spread_ok = false;
    if ws > 0.0_f32 {
        spread_ok = true;
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        let inv_ws = 1.0_f32 / ws;
        for c in 0u32..8u32 {
            let (wc, n) = part_weight(
                bx,
                by,
                bz,
                frx,
                fry,
                frz,
                c,
                nx,
                ny,
                nz,
                flags,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
            if wc > 0.0_f32 && part_is_valid_fluid(flags[n], false) {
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
fn part_clamp_axis_coord(
    c: i32,
    n: u32,
    is_split: bool,
    closed_neg: bool,
    closed_pos: bool,
    halo_w: u32,
) -> usize {
    let lo = if is_split && closed_neg {
        halo_w as i32
    } else {
        0_i32
    };
    let raw_hi = if is_split && closed_pos {
        (n as i32) - (halo_w as i32) - 1_i32
    } else {
        (n as i32) - 1_i32
    };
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
    let (ok, n) = ibm_cell_masked(
        ix,
        iy,
        iz,
        nx,
        ny,
        nz,
        flags,
        split_mask,
        closed_outer_mask,
        halo_w,
    );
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

    let st = part_classify_pos(
        x_out,
        y_out,
        z_out,
        nx,
        ny,
        nz,
        flags,
        split_mask,
        closed_outer_mask,
        halo_w,
    );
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
        let (tz, fz, dz_dir) = if nz > 1u32 {
            part_entry_t(z0, z_out, iz0, iz1)
        } else {
            (-1.0_f32, 0.0_f32, 0_i32)
        };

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

        let st2 = part_classify_pos(
            x_out,
            y_out,
            z_out,
            nx,
            ny,
            nz,
            flags,
            split_mask,
            closed_outer_mask,
            halo_w,
        );
        if st2 == 2u32 {
            act_out = 0u32;
        } else if st2 == 1u32 {
            // Concave corner fallback: reflect secondary crossed face before clamping to X^n.
            ix1 = x_out.floor() as i32;
            iy1 = y_out.floor() as i32;
            iz1 = if nz == 1u32 { 0_i32 } else { z_out.floor() as i32 };
            let (tx2, fx2, dx2) = part_entry_t(x0, x_out, ix0, ix1);
            let (ty2, fy2, dy2) = part_entry_t(y0, y_out, iy0, iy1);
            let (tz2, fz2, dz2) = if nz > 1u32 {
                part_entry_t(z0, z_out, iz0, iz1)
            } else {
                (-1.0_f32, 0.0_f32, 0_i32)
            };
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

            let st3 = part_classify_pos(
                x_out,
                y_out,
                z_out,
                nx,
                ny,
                nz,
                flags,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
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
        if (split_mask & 1u32) != 0u32
            && (x_out < (hx as f32) || x_out >= ((hx + inx) as f32))
        {
            migrated = true;
        }
        if (split_mask & 2u32) != 0u32
            && (y_out < (hy as f32) || y_out >= ((hy + iny) as f32))
        {
            migrated = true;
        }
        if nz > 1u32
            && (split_mask & 4u32) != 0u32
            && (z_out < (hz as f32) || z_out >= ((hz + inz) as f32))
        {
            migrated = true;
        }
        if migrated {
            migrated_flag[0usize].fetch_max(1u32);
        }
    }

    (x_out, y_out, z_out, vx_out, vy_out, vz_out, act_out)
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
    let re_pow = if re_p > 1.0e-30_f32 {
        (0.687_f32 * re_p.ln()).exp()
    } else {
        0.0_f32
    };
    let c_sn = 1.0_f32 + 0.15_f32 * re_pow;
    let tau_p = (rho_p * d * d) / (18.0_f32 * nu * c_sn);

    let g_scale = 1.0_f32 - 1.0_f32 / rho_p;
    let geff_x = g_scale * gx;
    let geff_y = g_scale * gy;
    let geff_z = if nz == 1u32 { 0.0_f32 } else { g_scale * gz };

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
    let vz_new = if nz == 1u32 {
        0.0_f32
    } else {
        decay * vz + alpha_p * ufz + drift_g * geff_z
    };

    let submerged_w = (rho_p - 1.0_f32) * vp;
    let jx = submerged_w * gx - mp * (vx_new - vx);
    let jy = submerged_w * gy - mp * (vy_new - vy);
    let jz = if nz == 1u32 {
        0.0_f32
    } else {
        submerged_w * gz - mp * (vz_new - vz)
    };
    (vx_new, vy_new, vz_new, jx, jy, jz)
}

/// Passive RK2 midpoint advection kernel (`mode = passive`).
#[cube(launch_unchecked)]
pub fn particles_advect_passive_kernel(
    u: &[f32],
    flags: &[u32],
    pv: &mut [f32],
    active: &mut [u32],
    migrated_flag: &[Atomic<u32>],
    np: u32,
    e_p: f32,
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

    let (_, _, u0x, u0y, u0z) = part_sample_rho_u(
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

    let xm = x0 + 0.5_f32 * u0x;
    let ym = y0 + 0.5_f32 * u0y;
    let zm = if nz == 1u32 {
        0.5_f32
    } else {
        z0 + 0.5_f32 * u0z
    };

    let (_, _, umx, umy, umz) = part_sample_rho_u(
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

    let (_, _, v1x, v1y, v1z) = part_sample_rho_u(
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
        );
    }

    let x0 = pv[base];
    let y0 = pv[base + 1usize];
    let z0 = if nz == 1u32 { 0.5_f32 } else { pv[base + 2usize] };
    let vx0 = pv[base + 3usize];
    let vy0 = pv[base + 4usize];
    let vz0 = if nz == 1u32 { 0.0_f32 } else { pv[base + 5usize] };

    let (_, _rf, ufx, ufy, ufz) = part_sample_rho_u(
        x0,
        y0,
        z0,
        rho,
        u,
        flags,
        nx,
        ny,
        nz,
        split_mask,
        closed_outer_mask,
        halo_w,
        false,
        true,
    );

    let (vx_cand, vy_cand, vz_cand, jx, jy, jz) = part_schiller_naumann_step(
        vx0, vy0, vz0, ufx, ufy, ufz, rho_p, d, nu, gx, gy, gz, nz,
    );

    let x_cand = x0 + 0.5_f32 * (vx0 + vx_cand);
    let y_cand = y0 + 0.5_f32 * (vy0 + vy_cand);
    let z_cand = if nz == 1u32 {
        0.5_f32
    } else {
        z0 + 0.5_f32 * (vz0 + vz_cand)
    };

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
        );
    }

    let x0 = pv[base];
    let y0 = pv[base + 1usize];
    let z0 = if nz == 1u32 { 0.5_f32 } else { pv[base + 2usize] };
    let vx0 = pv[base + 3usize];
    let vy0 = pv[base + 4usize];
    let vz0 = if nz == 1u32 { 0.0_f32 } else { pv[base + 5usize] };

    let (_, _rf, ufx, ufy, ufz) = part_sample_rho_u(
        x0,
        y0,
        z0,
        rho,
        u,
        flags,
        nx,
        ny,
        nz,
        split_mask,
        closed_outer_mask,
        halo_w,
        false,
        true,
    );

    let (vx_cand, vy_cand, vz_cand, jx, jy, jz) = part_schiller_naumann_step(
        vx0, vy0, vz0, ufx, ufy, ufz, rho_p, d, nu, gx, gy, gz, nz,
    );

    let x_cand = x0 + 0.5_f32 * (vx0 + vx_cand);
    let y_cand = y0 + 0.5_f32 * (vy0 + vy_cand);
    let z_cand = if nz == 1u32 {
        0.5_f32
    } else {
        z0 + 0.5_f32 * (vz0 + vz_cand)
    };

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
        );
    }
}

/// Dispatches RK2 passive particle advection (`particles_advect_passive_kernel`).
#[allow(clippy::too_many_arguments)]
pub fn launch_particles_advect_passive(
    client: &Client,
    cfg: ParticlesLaunchCfg,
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
    let (cube_count, cube_dim) = linear_dispatch_64(cfg.np);
    unsafe {
        particles_advect_passive_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
            BufferArg::from_raw_parts(flags.clone(), n_cells),
            BufferArg::from_raw_parts(pv.clone(), PART_PV_STRIDE * np),
            BufferArg::from_raw_parts(active.clone(), np),
            BufferArg::from_raw_parts(migrated_flag.clone(), 1),
            cfg.np,
            cfg.restitution,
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
        );
    }
}

/// Dispatches two-way coupled Schiller–Naumann / Stokes particle update and Peskin impulse spread.
#[allow(clippy::too_many_arguments)]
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
    let n_cells = (cfg.nx as usize) * (cfg.ny as usize) * (cfg.nz as usize);
    if n_cells == 0 || cfg.np == 0 {
        return;
    }
    let np = cfg.np as usize;
    let nu = cfg.nu_lat.max(1.0e-12_f32);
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
            );
        }
    }
}

/// Subtracts previously applied impulses (`-J_old` at `X_old`) from `f_field` and optionally zeroes `old_fj`.
#[allow(clippy::too_many_arguments)]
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
            );
        }
    }
}

/// Spreads stored impulses (`+J_old` at `X_old`) into `f_field` for `RESTORE` or post-migration seeding.
#[allow(clippy::too_many_arguments)]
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
            );
        }
    }
}

/// CPU-mirrored Schiller–Naumann semi-implicit step with Taylor cancellation guard (`1/tau_p < 1e-4`),
/// matching `part_schiller_naumann_step`.
#[allow(clippy::too_many_arguments)]
pub fn host_eval_coupled_stokes(
    v0: [f32; 3],
    u_f: [f32; 3],
    rho_p: f32,
    d: f32,
    nu: f32,
    g_lat: [f32; 3],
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
    let re_pow = if re_p > 1.0e-30_f32 {
        (0.687_f32 * re_p.ln()).exp()
    } else {
        0.0_f32
    };
    let c_sn = 1.0_f32 + 0.15_f32 * re_pow;
    let tau_p = (rho_p * d * d) / (18.0_f32 * nu * c_sn);

    let g_scale = 1.0_f32 - 1.0_f32 / rho_p;
    let geff = [
        g_scale * g_lat[0],
        g_scale * g_lat[1],
        if is_2d { 0.0_f32 } else { g_scale * g_lat[2] },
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
        if is_2d {
            0.0_f32
        } else {
            decay * v0[2] + alpha_p * u_f[2] + drift_g * geff[2]
        },
    ];
    let submerged_w = (rho_p - 1.0_f32) * vp;
    let j = [
        submerged_w * g_lat[0] - mp * (v_new[0] - v0[0]),
        submerged_w * g_lat[1] - mp * (v_new[1] - v0[1]),
        if is_2d {
            0.0_f32
        } else {
            submerged_w * g_lat[2] - mp * (v_new[2] - v0[2])
        },
    ];
    (v_new, j, tau_p)
}

/// CPU-mirrored RK2 midpoint advection step on an arbitrary velocity evaluator `u_fn`.
pub fn host_eval_passive_rk2<F>(x0: [f32; 3], u_fn: F) -> ([f32; 3], [f32; 3])
where
    F: Fn([f32; 3]) -> [f32; 3],
{
    let u0 = u_fn(x0);
    let xm = [
        x0[0] + 0.5_f32 * u0[0],
        x0[1] + 0.5_f32 * u0[1],
        x0[2] + 0.5_f32 * u0[2],
    ];
    let um = u_fn(xm);
    let x1 = [x0[0] + um[0], x0[1] + um[1], x0[2] + um[2]];
    let v1 = u_fn(x1);
    (x1, v1)
}

/// CPU-mirrored wall face reflection across the primary solid entry face with restitution `e_p`
/// (returning `(x_refl, v_refl)`).
pub fn host_reflect_solid_face(
    x0: [f32; 3],
    x_cand: [f32; 3],
    v_cand: [f32; 3],
    e_p: f32,
) -> ([f32; 3], [f32; 3]) {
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
        let (v_big, _, tau_big) =
            host_eval_coupled_stokes([0.0; 3], [0.0; 3], rho_heavy, d, nu_tiny, g_tiny, true);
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
            assert!(
                (lhs - rhs).abs() < 1e-9,
                "impulse balance mismatch on axis {ax}: lhs={lhs} rhs={rhs}"
            );
        }
    }

    #[test]
    fn solid_wall_reflection_restitution() {
        // Elastic bounce e_p = 1.0 across x = 1.0.
        let (xr1, vr1) =
            host_reflect_solid_face([1.1, 4.2, 0.5], [0.9, 4.3, 0.5], [-0.2, 0.1, 0.0], 1.0);
        assert!((xr1[0] - 1.1).abs() < 1e-6);
        assert!((xr1[1] - 4.3).abs() < 1e-6);
        assert!((vr1[0] - 0.2).abs() < 1e-6);
        assert!((vr1[1] - 0.1).abs() < 1e-6);

        // Partial restitution e_p = 0.5 across y = 10.0.
        let (xr2, vr2) =
            host_reflect_solid_face([5.2, 9.8, 2.1], [5.3, 10.4, 2.2], [0.1, 0.6, 0.1], 0.5);
        assert!((xr2[1] - 9.8).abs() < 1e-6);
        assert!((vr2[1] - (-0.3)).abs() < 1e-6);

        // Sticky wall e_p = 0.0 stays strictly outside solid cell [10, 11).
        let (xr0, vr0) =
            host_reflect_solid_face([5.2, 9.8, 2.1], [5.3, 10.4, 2.2], [0.1, 0.6, 0.1], 0.0);
        assert!(xr0[1] < 10.0);
        assert!((vr0[1] - 0.0).abs() < 1e-6);
    }
}
