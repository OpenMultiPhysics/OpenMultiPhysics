//! CubeCL Immersed Boundary Method (IBM) kernels: direct forcing (`ibm_force`),
//! atomic Peskin force spreading (`ibm_spread`), and regularized generalized winding number
//! enclosed-fluid integration (`ibm_enclosed`).
//!
//! Buffer layouts (`lbm/PROTOCOL.md`):
//! - `mk`: `10 * nm` `f32` marker descriptors `[X0.xyz, V0.xyz, area, n0.xyz]`.
//! - `mfn`: `10 * nm` `f32` scratch forcing output `[f.xyz, X.xyz, pp, pm, u_tau, tau_w]`.
//! - `mf`: `6 * nm` `f32` persistent previous forcing `[f_old.xyz, p_old.xyz]`.
//! - `ms`: `7 * nm` `f32` accumulated upload-frame force, pressure probes, and wall shear `[fu.xyz, pp, pm, u_tau, tau_w]`.
//! - `tot`: `6` `f32` atomic accumulators `[Fx, Fy, Fz, Tqx, Tqy, Tqz]`.
//! - `pts`: `6 * nm` `f32` current-step marker positions and area-weighted normals `[X.xyz, (a*n).xyz]`.
//! - `out_red`: `7 * n_groups` `f32` partial sums `[V, Px, Py, Pz, Lx, Ly, Lz]` per 64-thread cube.
//!
//! References:
//! - C. S. Peskin, "The immersed boundary method," Acta Numerica 11, 479–517, 2002.
//! - M. Uhlmann, "An immersed boundary method with direct forcing for the simulation of
//!   particulate flows," J. Comput. Phys. 209, 448–476, 2005.
//! - S. Kang, Y. A. Hassan, "A comparative study of direct-forcing immersed boundary-lattice
//!   Boltzmann methods for stationary complex geometries," Int. J. Numer. Meth. Fluids 66, 2011.
//! - A. Jacobson, L. Kavan, O. Sorkine-Hornung, "Robust inside-outside segmentation using
//!   generalized winding numbers," ACM Trans. Graph. 32(4), 33, 2013.

use cubecl::prelude::*;
use cubecl::server::Handle;
use half::f16;

use crate::flags::{CELL_EQUIL, CELL_FLUID, CELL_MOVING, CELL_SOLID, MASK_BOUNDARY};
use crate::kernels::core::{
    CoreLaunchCfg, InteriorBox, decode_ddf_elem, esoteric_slot, lattice_cx, lattice_cy, lattice_cz,
    lattice_neighbor_indices_linear, lattice_q, lattice_w, load_neighbor_idx,
};
use crate::lattice::opposite;

const IBM_WORKGROUP: u32 = 64;
const IBM_MAX_GRID_X: u32 = 32768;

/// Rigid-body / deformable marker-set motion state for IBM forcing and spreading.
#[derive(Clone, Copy, Debug)]
pub struct IbmKinematicsCfg {
    pub nm: u32,
    pub c0: [f32; 3],
    pub v: [f32; 3],
    pub w: [f32; 3],
    pub k: f32,
}

#[inline]
fn linear_dispatch_64(n_items: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_items.div_ceil(IBM_WORKGROUP).max(1);
    let gx = n_groups.min(IBM_MAX_GRID_X);
    let gy = n_groups.div_ceil(IBM_MAX_GRID_X);
    (CubeCount::Static(gx, gy, 1), CubeDim::new_1d(IBM_WORKGROUP))
}

#[cube]
fn ibm_atomic_add_f32_cas(target: &[Atomic<u32>], idx: usize, delta: f32) {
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

/// Rodrigues rotation of vector `(vx, vy, vz)` by rotation vector `(ax, ay, az)`.
#[cube]
pub(crate) fn ibm_rotate(ax: f32, ay: f32, az: f32, vx: f32, vy: f32, vz: f32) -> (f32, f32, f32) {
    let th = (ax * ax + ay * ay + az * az).sqrt();
    if th < 1.0e-9_f32 {
        (vx + (ay * vz - az * vy), vy + (az * vx - ax * vz), vz + (ax * vy - ay * vx))
    } else {
        let inv_th = 1.0_f32 / th;
        let kx = ax * inv_th;
        let ky = ay * inv_th;
        let kz = az * inv_th;
        let c = th.cos();
        let s = th.sin();
        let kdv = (kx * vx + ky * vy + kz * vz) * (1.0_f32 - c);
        let cx = ky * vz - kz * vy;
        let cy = kz * vx - kx * vz;
        let cz = kx * vy - ky * vx;
        (vx * c + cx * s + kx * kdv, vy * c + cy * s + ky * kdv, vz * c + cz * s + kz * kdv)
    }
}

#[cube]
fn ibm_kinematics(
    mk: &[f32],
    i: usize,
    c0x: f32,
    c0y: f32,
    c0z: f32,
    vx: f32,
    vy: f32,
    vz: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    k: f32,
) -> (f32, f32, f32, f32, f32, f32) {
    let base = i * 10usize;
    let x0x = mk[base];
    let x0y = mk[base + 1usize];
    let x0z = mk[base + 2usize];
    let v0x = mk[base + 3usize];
    let v0y = mk[base + 4usize];
    let v0z = mk[base + 5usize];

    let r0x = x0x - c0x;
    let r0y = x0y - c0y;
    let r0z = x0z - c0z;

    let wxr_x = wy * r0z - wz * r0y;
    let wxr_y = wz * r0x - wx * r0z;
    let wxr_z = wx * r0y - wy * r0x;

    let vrx = v0x - (vx + wxr_x);
    let vry = v0y - (vy + wxr_y);
    let vrz = v0z - (vz + wxr_z);

    let phix = wx * k;
    let phiy = wy * k;
    let phiz = wz * k;
    let ckx = c0x + vx * k;
    let cky = c0y + vy * k;
    let ckz = c0z + vz * k;

    let (dx, dy, dz) = ibm_rotate(phix, phiy, phiz, r0x + vrx * k, r0y + vry * k, r0z + vrz * k);
    let xx = ckx + dx;
    let xy = cky + dy;
    let xz = ckz + dz;

    let (rvx, rvy, rvz) = ibm_rotate(phix, phiy, phiz, vrx, vry, vrz);
    let vel_x = vx + (wy * dz - wz * dy) + rvx;
    let vel_y = vy + (wz * dx - wx * dz) + rvy;
    let vel_z = vz + (wx * dy - wy * dx) + rvz;

    (xx, xy, xz, vel_x, vel_y, vel_z)
}

#[cube]
fn ibm_is_fluid_flag(f: u32) -> bool {
    let bo = f & comptime!(MASK_BOUNDARY);
    bo == comptime!(CELL_FLUID) || bo == comptime!(CELL_MOVING)
}

#[cube]
fn ibm_stencil(px: f32, py: f32, pz: f32) -> (i32, i32, i32, f32, f32, f32) {
    let xa = px - 0.5_f32;
    let ya = py - 0.5_f32;
    let za = pz - 0.5_f32;
    let bx = xa.floor() as i32;
    let by = ya.floor() as i32;
    let bz = za.floor() as i32;
    (bx, by, bz, xa - (bx as f32), ya - (by as f32), za - (bz as f32))
}

#[cube]
fn wrap_axis_coord(c: i32, n: i32) -> (i32, bool) {
    let mut res = c;
    let mut wrapped = false;
    if c < 0_i32 || c >= n {
        res = ((c % n) + n) % n;
        wrapped = true;
    }
    (res, wrapped)
}

/// Maps `(x, y, z)` into linear cell index with optional periodic wrapping across unsplit
/// faces (`(split_mask >> axis) & 1 == 0`) or strict `[0..n_pad)` bounds on split axes
/// (`(split_mask >> axis) & 1 != 0`), also rejecting halo cells `[0..halo_w)` /
/// `[n_pad - halo_w..n_pad)` on non-periodic global outer faces flagged in `closed_outer_mask`
/// (`bits 0..=5` = `-X, +X, -Y, +Y, -Z, +Z`). Returns `(false, _)` on out-of-bounds,
/// closed outer halo, or solid/farfield periodic face cross.
#[cube]
pub(crate) fn ibm_cell_masked(
    x: i32,
    y: i32,
    z: i32,
    nx: u32,
    ny: u32,
    nz: u32,
    flags: &[u32],
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) -> (bool, usize) {
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let nz_i = nz as i32;
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let halo_i = halo_w as i32;

    let split_x = (split_mask & 1u32) != 0u32;
    let split_y = (split_mask & 2u32) != 0u32;
    let split_z = (split_mask & 4u32) != 0u32;

    let mut ok = true;
    let mut cx = x;
    let mut wx = false;
    if split_x {
        if x < 0_i32 || x >= nx_i {
            ok = false;
            cx = 0_i32;
        } else if ((closed_outer_mask & 1u32) != 0u32 && x < halo_i)
            || ((closed_outer_mask & 2u32) != 0u32 && x >= nx_i - halo_i)
        {
            ok = false;
        }
    } else {
        let (rx, w) = wrap_axis_coord(x, nx_i);
        cx = rx;
        wx = w;
    }

    let mut cy = y;
    let mut wy = false;
    if split_y {
        if y < 0_i32 || y >= ny_i {
            ok = false;
            cy = 0_i32;
        } else if ((closed_outer_mask & 4u32) != 0u32 && y < halo_i)
            || ((closed_outer_mask & 8u32) != 0u32 && y >= ny_i - halo_i)
        {
            ok = false;
        }
    } else {
        let (ry, w) = wrap_axis_coord(y, ny_i);
        cy = ry;
        wy = w;
    }

    let mut cz = z;
    let mut wz = false;
    if split_z {
        if z < 0_i32 || z >= nz_i {
            ok = false;
            cz = 0_i32;
        } else if ((closed_outer_mask & 16u32) != 0u32 && z < halo_i)
            || ((closed_outer_mask & 32u32) != 0u32 && z >= nz_i - halo_i)
        {
            ok = false;
        }
    } else {
        let (rz, w) = wrap_axis_coord(z, nz_i);
        cz = rz;
        wz = w;
    }

    let cx_u = cx as usize;
    let cy_u = cy as usize;
    let cz_u = cz as usize;
    let n = (cz_u * ny_u + cy_u) * nx_u + cx_u;

    if ok && wx {
        let f0 = (cz_u * ny_u + cy_u) * nx_u;
        let f1 = f0 + (nx_u - 1usize);
        let b0 = flags[f0] & comptime!(MASK_BOUNDARY);
        let b1 = flags[f1] & comptime!(MASK_BOUNDARY);
        if b0 == comptime!(CELL_SOLID)
            || b0 == comptime!(CELL_EQUIL)
            || b1 == comptime!(CELL_SOLID)
            || b1 == comptime!(CELL_EQUIL)
        {
            ok = false;
        }
    }
    if ok && wy {
        let base = cz_u * ny_u * nx_u + cx_u;
        let f0 = base;
        let f1 = base + (ny_u - 1usize) * nx_u;
        let b0 = flags[f0] & comptime!(MASK_BOUNDARY);
        let b1 = flags[f1] & comptime!(MASK_BOUNDARY);
        if b0 == comptime!(CELL_SOLID)
            || b0 == comptime!(CELL_EQUIL)
            || b1 == comptime!(CELL_SOLID)
            || b1 == comptime!(CELL_EQUIL)
        {
            ok = false;
        }
    }
    if ok && wz {
        let base = cy_u * nx_u + cx_u;
        let f0 = base;
        let f1 = base + (nz_u - 1usize) * ny_u * nx_u;
        let b0 = flags[f0] & comptime!(MASK_BOUNDARY);
        let b1 = flags[f1] & comptime!(MASK_BOUNDARY);
        if b0 == comptime!(CELL_SOLID)
            || b0 == comptime!(CELL_EQUIL)
            || b1 == comptime!(CELL_SOLID)
            || b1 == comptime!(CELL_EQUIL)
        {
            ok = false;
        }
    }
    (ok, n)
}

/// Maps `(x, y, z)` into linear cell index with periodic wrapping across open faces,
/// returning `(false, 0)` if wrapping crossed a `CELL_SOLID` or `CELL_EQUIL` face layer.
#[cube]
pub(crate) fn ibm_cell(x: i32, y: i32, z: i32, nx: u32, ny: u32, nz: u32, flags: &[u32]) -> (bool, usize) {
    ibm_cell_masked(x, y, z, nx, ny, nz, flags, 0u32, 0u32, 0u32)
}

#[cube]
fn ibm_weight(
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
fn ibm_cell_rho_u<F: Float>(
    n: usize,
    fi: &[F],
    rho: &[f32],
    u: &[f32],
    flags: &[u32],
    f_field: &[f32],
    t_buf: &[f32],
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    beta: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] use_cached_fields: bool,
    #[comptime] comp: bool,
) -> (f32, f32, f32, f32, f32) {
    let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
    let bo = flags[n] & comptime!(MASK_BOUNDARY);
    let mut rn_out = 1.0_f32;
    let mut tn_out = 1.0_f32;
    if comptime!(comp) {
        tn_out = t_buf[n];
    }
    let ux_out: f32;
    let uy_out: f32;
    let uz_out: f32;
    if comptime!(use_cached_fields) {
        if bo != comptime!(CELL_SOLID) {
            rn_out = rho[n];
        }
        ux_out = u[n];
        uy_out = u[n_cells + n];
        uz_out = u[2usize * n_cells + n];
    } else if bo == comptime!(CELL_SOLID) {
        ux_out = u[n];
        uy_out = u[n_cells + n];
        uz_out = u[2usize * n_cells + n];
    } else if bo == comptime!(CELL_EQUIL) {
        rn_out = rho[n];
        ux_out = u[n];
        uy_out = u[n_cells + n];
        uz_out = u[2usize * n_cells + n];
    } else {
        let j = lattice_neighbor_indices_linear(n, nx, ny, nz, lattice);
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

        let rn = 1.0_f32 + sum_f;
        let inv_r = 1.0_f32 / rn;
        let mut fx_tot = f_field[n];
        let mut fy_tot = f_field[n_cells + n];
        let mut fz_tot = f_field[2usize * n_cells + n];
        if comptime!(thermal) {
            let factor = -beta * (t_buf[n] - 1.0_f32);
            fx_tot += factor * fx_vol;
            fy_tot += factor * fy_vol;
            fz_tot += factor * fz_vol;
        } else {
            fx_tot += fx_vol;
            fy_tot += fy_vol;
            fz_tot += fz_vol;
        }
        rn_out = rn;
        ux_out = (jx_star + 0.5_f32 * fx_tot) * inv_r;
        uy_out = (jy_star + 0.5_f32 * fy_tot) * inv_r;
        uz_out = (jz_star + 0.5_f32 * fz_tot) * inv_r;
    }
    (rn_out, ux_out, uy_out, uz_out, tn_out)
}

#[cube]
fn ibm_sample<F: Float>(
    px: f32,
    py: f32,
    pz: f32,
    fi: &[F],
    rho: &[f32],
    u: &[f32],
    flags: &[u32],
    f_field: &[f32],
    t_buf: &[f32],
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    beta: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] use_cached_fields: bool,
    #[comptime] comp: bool,
) -> (f32, f32, f32, f32, f32, f32) {
    let (bx, by, bz, frx, fry, frz) = ibm_stencil(px, py, pz);
    let mut ws = 0.0_f32;
    let mut rs = 0.0_f32;
    let mut ts = 0.0_f32;
    let mut usx = 0.0_f32;
    let mut usy = 0.0_f32;
    let mut usz = 0.0_f32;

    for c in 0u32..8u32 {
        let (wc, n) =
            ibm_weight(bx, by, bz, frx, fry, frz, c, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
        if wc > 0.0_f32 {
            let (rn, ux, uy, uz, tn) = ibm_cell_rho_u::<F>(
                n,
                fi,
                rho,
                u,
                flags,
                f_field,
                t_buf,
                fx_vol,
                fy_vol,
                fz_vol,
                beta,
                nx,
                ny,
                nz,
                lattice,
                fp16s,
                parity,
                thermal,
                use_cached_fields,
                comp,
            );
            ws += wc;
            rs += wc * rn;
            ts += wc * tn;
            usx += wc * ux;
            usy += wc * uy;
            usz += wc * uz;
        }
    }

    let mut r_out = 1.0_f32;
    let mut t_out = 1.0_f32;
    let mut ux_out = 0.0_f32;
    let mut uy_out = 0.0_f32;
    let mut uz_out = 0.0_f32;
    if ws > 0.0_f32 {
        let inv_ws = 1.0_f32 / ws;
        r_out = rs * inv_ws;
        t_out = ts * inv_ws;
        ux_out = usx * inv_ws;
        uy_out = usy * inv_ws;
        uz_out = usz * inv_ws;
    }
    (ws, r_out, ux_out, uy_out, uz_out, t_out)
}

/// Evaluates marker kinematics, optional pressure probes & log-law slip target velocity,
/// and incremental direct forcing (`f = f_old + gain * 2 * rho * (Vt - u)`).
#[cube(launch_unchecked)]
pub fn ibm_force_kernel<F: Float>(
    fi: &[F],
    rho: &[f32],
    u: &[f32],
    flags: &[u32],
    f_field: &[f32],
    t_buf: &[f32],
    mk: &[f32],
    mfn: &mut [f32],
    mf: &[f32],
    nm: u32,
    c0x: f32,
    c0y: f32,
    c0z: f32,
    vx: f32,
    vy: f32,
    vz: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    k: f32,
    gain: f32,
    mode: u32,
    h: f32,
    nu_lat: f32,
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    beta: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] use_cached_fields: bool,
    #[comptime] comp: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(IBM_WORKGROUP) + UNIT_POS;
    if i_u32 >= nm {
        terminate!();
    }
    let i = i_u32 as usize;

    let (xx, xy, xz0, vel_x, vel_y, vel_z0) = ibm_kinematics(mk, i, c0x, c0y, c0z, vx, vy, vz, wx, wy, wz, k);
    let mut xz = xz0;
    let mut vel_z = vel_z0;
    if nz == 1u32 {
        xz = 0.5_f32;
        vel_z = 0.0_f32;
    }

    let mk_base = i * 10usize;
    let (nx_r0, ny_r0, nz_r0) =
        ibm_rotate(wx * k, wy * k, wz * k, mk[mk_base + 7usize], mk[mk_base + 8usize], mk[mk_base + 9usize]);
    let mut nx_r = nx_r0;
    let mut ny_r = ny_r0;
    let mut nz_r = nz_r0;
    if nz == 1u32 {
        nz_r = 0.0_f32;
    }

    let nl = (nx_r * nx_r + ny_r * ny_r + nz_r * nz_r).sqrt();
    let mut pp = 0.0_f32;
    let mut pm = 0.0_f32;
    let mut u_tau = 0.0_f32;
    let mut tau_w = 0.0_f32;
    let mut vtx = vel_x;
    let mut vty = vel_y;
    let mut vtz = vel_z;

    if nl > 0.5_f32 {
        let inv_nl = 1.0_f32 / nl;
        nx_r *= inv_nl;
        ny_r *= inv_nl;
        nz_r *= inv_nl;

        let (_, rp, upx, upy, upz, tp) = ibm_sample::<F>(
            xx + h * nx_r,
            xy + h * ny_r,
            xz + h * nz_r,
            fi,
            rho,
            u,
            flags,
            f_field,
            t_buf,
            fx_vol,
            fy_vol,
            fz_vol,
            beta,
            nx,
            ny,
            nz,
            split_mask,
            closed_outer_mask,
            halo_w,
            lattice,
            fp16s,
            parity,
            thermal,
            use_cached_fields,
            comp,
        );
        pp = if comptime!(comp) { rp * tp - 1.0_f32 } else { rp - 1.0_f32 };

        if (mode & 2u32) != 0u32 {
            let (_, rm, _, _, _, tm) = ibm_sample::<F>(
                xx - h * nx_r,
                xy - h * ny_r,
                xz - h * nz_r,
                fi,
                rho,
                u,
                flags,
                f_field,
                t_buf,
                fx_vol,
                fy_vol,
                fz_vol,
                beta,
                nx,
                ny,
                nz,
                split_mask,
                closed_outer_mask,
                halo_w,
                lattice,
                fp16s,
                parity,
                thermal,
                use_cached_fields,
                comp,
            );
            pm = if comptime!(comp) { rm * tm - 1.0_f32 } else { rm - 1.0_f32 };
        }

        // Wall friction velocity u_tau and wall shear stress tau_w = rho * u_tau^2 from tangential
        // relative velocity at wall-normal probe distance h (viscous sublayer or smooth-wall log law).
        let urx = upx - vel_x;
        let ury = upy - vel_y;
        let urz = upz - vel_z;
        let urn = urx * nx_r + ury * ny_r + urz * nz_r;
        let utx = urx - urn * nx_r;
        let uty = ury - urn * ny_r;
        let utz = urz - urn * nz_r;
        let ul = (utx * utx + uty * uty + utz * utz).sqrt();
        if ul > 1.0e-9_f32 && h > 0.0_f32 && nu_lat > 0.0_f32 {
            let mut ub = (nu_lat * ul / h).sqrt();
            if (mode & 1u32) != 0u32 && ul > 1.0e-6_f32 && (h * ul / nu_lat).sqrt() > 11.0_f32 {
                // Smooth-wall logarithmic law of the wall (kappa = 0.41, B = 5.2; Pope, Turbulent Flows, 2000, Ch. 7)
                for _it in 0u32..8u32 {
                    let fv = ul / ub - ((h * ub / nu_lat).ln() / 0.41_f32 + 5.2_f32);
                    let df = -ul / (ub * ub) - 1.0_f32 / (0.41_f32 * ub);
                    ub = (ub - fv / df).max(1.0e-9_f32);
                }
                let dplus = 0.5_f32 * ub / nu_lat;
                let us = if dplus > 11.0_f32 { ub * (dplus.ln() / 0.41_f32 + 5.2_f32) } else { ub * dplus };
                let us_clamped = us.clamp(0.0_f32, ul);
                let ratio = us_clamped / ul;
                vtx = vel_x + utx * ratio;
                vty = vel_y + uty * ratio;
                vtz = vel_z + utz * ratio;
            }
            u_tau = ub;
            tau_w = rp.max(0.0_f32) * ub * ub;
        }
    }

    let (ws, rx, ux, uy, uz, _) = ibm_sample::<F>(
        xx,
        xy,
        xz,
        fi,
        rho,
        u,
        flags,
        f_field,
        t_buf,
        fx_vol,
        fy_vol,
        fz_vol,
        beta,
        nx,
        ny,
        nz,
        split_mask,
        closed_outer_mask,
        halo_w,
        lattice,
        fp16s,
        parity,
        thermal,
        use_cached_fields,
        comp,
    );

    let mf_base = i * 6usize;
    let mut fx = mf[mf_base];
    let mut fy = mf[mf_base + 1usize];
    let mut fz = mf[mf_base + 2usize];
    if ws > 0.0_f32 {
        let coeff = 2.0_f32 * gain * rx;
        fx += coeff * (vtx - ux);
        fy += coeff * (vty - uy);
        fz += coeff * (vtz - uz);
    } else {
        fx = 0.0_f32;
        fy = 0.0_f32;
        fz = 0.0_f32;
    }
    if nz == 1u32 {
        fz = 0.0_f32;
    }

    let out_base = i * 10usize;
    mfn[out_base] = fx;
    mfn[out_base + 1usize] = fy;
    mfn[out_base + 2usize] = fz;
    mfn[out_base + 3usize] = xx;
    mfn[out_base + 4usize] = xy;
    mfn[out_base + 5usize] = xz;
    mfn[out_base + 6usize] = pp;
    mfn[out_base + 7usize] = pm;
    mfn[out_base + 8usize] = u_tau;
    mfn[out_base + 9usize] = tau_w;
}

#[cube]
fn ibm_spread_sum_weights(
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
        let (wc, n) =
            ibm_weight(bx, by, bz, frx, fry, frz, c, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
        if wc > 0.0_f32 && ibm_is_fluid_flag(flags[n]) {
            ws += wc;
        }
    }
    ws
}

#[cube]
fn ibm_spread_at_cas(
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
) {
    let (bx, by, bz, frx, fry, frz) = ibm_stencil(px, py, pz);
    let ws =
        ibm_spread_sum_weights(bx, by, bz, frx, fry, frz, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
    if ws > 0.0_f32 {
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        let inv_ws = 1.0_f32 / ws;
        for c in 0u32..8u32 {
            let (wc, n) =
                ibm_weight(bx, by, bz, frx, fry, frz, c, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
            if wc > 0.0_f32 && ibm_is_fluid_flag(flags[n]) {
                let s = wc * inv_ws;
                let fcx = fx * s;
                let fcy = fy * s;
                let fcz = fz * s;
                if fcx != 0.0_f32 {
                    ibm_atomic_add_f32_cas(f_field, n, fcx);
                }
                if fcy != 0.0_f32 {
                    ibm_atomic_add_f32_cas(f_field, n_cells + n, fcy);
                }
                if fcz != 0.0_f32 {
                    ibm_atomic_add_f32_cas(f_field, 2usize * n_cells + n, fcz);
                }
            }
        }
    }
}

#[cube]
fn ibm_spread_at_native(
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
) {
    let (bx, by, bz, frx, fry, frz) = ibm_stencil(px, py, pz);
    let ws =
        ibm_spread_sum_weights(bx, by, bz, frx, fry, frz, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
    if ws > 0.0_f32 {
        let n_cells = (nx as usize) * (ny as usize) * (nz as usize);
        let inv_ws = 1.0_f32 / ws;
        for c in 0u32..8u32 {
            let (wc, n) =
                ibm_weight(bx, by, bz, frx, fry, frz, c, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
            if wc > 0.0_f32 && ibm_is_fluid_flag(flags[n]) {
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
                if fcz != 0.0_f32 {
                    f_field[2usize * n_cells + n].fetch_add(fcz);
                }
            }
        }
    }
}

/// Spreads marker forces into `f_field` via `Atomic<u32>` CAS (`!SHADER_FLOAT32_ATOMIC` path)
/// and reduces per-workgroup force/torque totals in shared memory so only thread 0 updates `tot`.
#[cube(launch_unchecked)]
pub fn ibm_spread_cas_kernel(
    flags: &[u32],
    f_field: &[Atomic<u32>],
    mk: &[f32],
    mfn: &[f32],
    mf: &mut [f32],
    ms: &mut [f32],
    tot: &[Atomic<u32>],
    nm: u32,
    remove: u32,
    c0x: f32,
    c0y: f32,
    c0z: f32,
    vx: f32,
    vy: f32,
    vz: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    k: f32,
    acc: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(IBM_WORKGROUP) + UNIT_POS;
    let lid = UNIT_POS as usize;

    let mut fsx = 0.0_f32;
    let mut fsy = 0.0_f32;
    let mut fsz = 0.0_f32;
    let mut tqx = 0.0_f32;
    let mut tqy = 0.0_f32;
    let mut tqz = 0.0_f32;

    if i_u32 < nm {
        let i = i_u32 as usize;

        let area = mk[i * 10usize + 6usize];
        let mf_base = i * 6usize;
        let f_old_x = mf[mf_base];
        let f_old_y = mf[mf_base + 1usize];
        let f_old_z = mf[mf_base + 2usize];
        let p_old_x = mf[mf_base + 3usize];
        let p_old_y = mf[mf_base + 4usize];
        let p_old_z = mf[mf_base + 5usize];

        if f_old_x != 0.0_f32 || f_old_y != 0.0_f32 || f_old_z != 0.0_f32 {
            ibm_spread_at_cas(
                f_field,
                flags,
                p_old_x,
                p_old_y,
                p_old_z,
                -f_old_x * area,
                -f_old_y * area,
                -f_old_z * area,
                nx,
                ny,
                nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
        }

        if remove != 0u32 {
            mf[mf_base] = 0.0_f32;
            mf[mf_base + 1usize] = 0.0_f32;
            mf[mf_base + 2usize] = 0.0_f32;
        } else {
            let mfn_base = i * 10usize;
            let fx = mfn[mfn_base];
            let fy = mfn[mfn_base + 1usize];
            let fz = mfn[mfn_base + 2usize];
            let xx = mfn[mfn_base + 3usize];
            let xy = mfn[mfn_base + 4usize];
            let xz = mfn[mfn_base + 5usize];

            ibm_spread_at_cas(
                f_field,
                flags,
                xx,
                xy,
                xz,
                fx * area,
                fy * area,
                fz * area,
                nx,
                ny,
                nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );

            mf[mf_base] = fx;
            mf[mf_base + 1usize] = fy;
            mf[mf_base + 2usize] = fz;
            mf[mf_base + 3usize] = xx;
            mf[mf_base + 4usize] = xy;
            mf[mf_base + 5usize] = xz;

            if acc != 0u32 {
                fsx = -fx * area;
                fsy = -fy * area;
                fsz = -fz * area;
                let (fux, fuy, fuz) = ibm_rotate(-wx * k, -wy * k, -wz * k, fsx, fsy, fsz);

                let ms_base = i * 7usize;
                ms[ms_base] += fux;
                ms[ms_base + 1usize] += fuy;
                ms[ms_base + 2usize] += fuz;
                ms[ms_base + 3usize] += mfn[mfn_base + 6usize];
                ms[ms_base + 4usize] += mfn[mfn_base + 7usize];
                ms[ms_base + 5usize] += mfn[mfn_base + 8usize];
                ms[ms_base + 6usize] += mfn[mfn_base + 9usize];

                let rx = xx - (c0x + vx * k);
                let ry = xy - (c0y + vy * k);
                let rz = xz - (c0z + vz * k);
                tqx = ry * fsz - rz * fsy;
                tqy = rz * fsx - rx * fsz;
                tqz = rx * fsy - ry * fsx;
            }
        }
    }

    // Workgroup tree reduction over all 64 lanes with unconditional barriers (safe under WGSL/Metal
    // uniformity analysis): only lane 0 issues up to 6 atomic CAS updates to global `tot[0..6]`.
    comptime!(assert_eq!(IBM_WORKGROUP, 64));
    let mut red = Shared::<[f32]>::new_slice(384usize);
    let base = lid * 6usize;
    red[base] = fsx;
    red[base + 1usize] = fsy;
    red[base + 2usize] = fsz;
    red[base + 3usize] = tqx;
    red[base + 4usize] = tqy;
    red[base + 5usize] = tqz;
    sync_cube();

    let mut s = 32usize;
    while s > 0usize {
        if lid < s {
            let ob = (lid + s) * 6usize;
            red[base] += red[ob];
            red[base + 1usize] += red[ob + 1usize];
            red[base + 2usize] += red[ob + 2usize];
            red[base + 3usize] += red[ob + 3usize];
            red[base + 4usize] += red[ob + 4usize];
            red[base + 5usize] += red[ob + 5usize];
        }
        sync_cube();
        s /= 2usize;
    }

    if lid == 0usize && remove == 0u32 && acc != 0u32 {
        let s0 = red[0usize];
        let s1 = red[1usize];
        let s2 = red[2usize];
        let s3 = red[3usize];
        let s4 = red[4usize];
        let s5 = red[5usize];
        if s0 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 0usize, s0);
        }
        if s1 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 1usize, s1);
        }
        if s2 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 2usize, s2);
        }
        if s3 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 3usize, s3);
        }
        if s4 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 4usize, s4);
        }
        if s5 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 5usize, s5);
        }
    }
}

/// Spreads marker forces into `f_field` via native `Atomic<f32>::fetch_add` and reduces
/// per-workgroup force/torque totals in shared memory so only thread 0 updates `tot`.
#[cube(launch_unchecked)]
pub fn ibm_spread_native_kernel(
    flags: &[u32],
    f_field: &[Atomic<f32>],
    mk: &[f32],
    mfn: &[f32],
    mf: &mut [f32],
    ms: &mut [f32],
    tot: &[Atomic<f32>],
    nm: u32,
    remove: u32,
    c0x: f32,
    c0y: f32,
    c0z: f32,
    vx: f32,
    vy: f32,
    vz: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    k: f32,
    acc: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(IBM_WORKGROUP) + UNIT_POS;
    let lid = UNIT_POS as usize;

    let mut fsx = 0.0_f32;
    let mut fsy = 0.0_f32;
    let mut fsz = 0.0_f32;
    let mut tqx = 0.0_f32;
    let mut tqy = 0.0_f32;
    let mut tqz = 0.0_f32;

    if i_u32 < nm {
        let i = i_u32 as usize;

        let area = mk[i * 10usize + 6usize];
        let mf_base = i * 6usize;
        let f_old_x = mf[mf_base];
        let f_old_y = mf[mf_base + 1usize];
        let f_old_z = mf[mf_base + 2usize];
        let p_old_x = mf[mf_base + 3usize];
        let p_old_y = mf[mf_base + 4usize];
        let p_old_z = mf[mf_base + 5usize];

        if f_old_x != 0.0_f32 || f_old_y != 0.0_f32 || f_old_z != 0.0_f32 {
            ibm_spread_at_native(
                f_field,
                flags,
                p_old_x,
                p_old_y,
                p_old_z,
                -f_old_x * area,
                -f_old_y * area,
                -f_old_z * area,
                nx,
                ny,
                nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
        }

        if remove != 0u32 {
            mf[mf_base] = 0.0_f32;
            mf[mf_base + 1usize] = 0.0_f32;
            mf[mf_base + 2usize] = 0.0_f32;
        } else {
            let mfn_base = i * 10usize;
            let fx = mfn[mfn_base];
            let fy = mfn[mfn_base + 1usize];
            let fz = mfn[mfn_base + 2usize];
            let xx = mfn[mfn_base + 3usize];
            let xy = mfn[mfn_base + 4usize];
            let xz = mfn[mfn_base + 5usize];

            ibm_spread_at_native(
                f_field,
                flags,
                xx,
                xy,
                xz,
                fx * area,
                fy * area,
                fz * area,
                nx,
                ny,
                nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );

            mf[mf_base] = fx;
            mf[mf_base + 1usize] = fy;
            mf[mf_base + 2usize] = fz;
            mf[mf_base + 3usize] = xx;
            mf[mf_base + 4usize] = xy;
            mf[mf_base + 5usize] = xz;

            if acc != 0u32 {
                fsx = -fx * area;
                fsy = -fy * area;
                fsz = -fz * area;
                let (fux, fuy, fuz) = ibm_rotate(-wx * k, -wy * k, -wz * k, fsx, fsy, fsz);

                let ms_base = i * 7usize;
                ms[ms_base] += fux;
                ms[ms_base + 1usize] += fuy;
                ms[ms_base + 2usize] += fuz;
                ms[ms_base + 3usize] += mfn[mfn_base + 6usize];
                ms[ms_base + 4usize] += mfn[mfn_base + 7usize];
                ms[ms_base + 5usize] += mfn[mfn_base + 8usize];
                ms[ms_base + 6usize] += mfn[mfn_base + 9usize];

                let rx = xx - (c0x + vx * k);
                let ry = xy - (c0y + vy * k);
                let rz = xz - (c0z + vz * k);
                tqx = ry * fsz - rz * fsy;
                tqy = rz * fsx - rx * fsz;
                tqz = rx * fsy - ry * fsx;
            }
        }
    }

    comptime!(assert_eq!(IBM_WORKGROUP, 64));
    let mut red = Shared::<[f32]>::new_slice(384usize);
    let base = lid * 6usize;
    red[base] = fsx;
    red[base + 1usize] = fsy;
    red[base + 2usize] = fsz;
    red[base + 3usize] = tqx;
    red[base + 4usize] = tqy;
    red[base + 5usize] = tqz;
    sync_cube();

    let mut s = 32usize;
    while s > 0usize {
        if lid < s {
            let ob = (lid + s) * 6usize;
            red[base] += red[ob];
            red[base + 1usize] += red[ob + 1usize];
            red[base + 2usize] += red[ob + 2usize];
            red[base + 3usize] += red[ob + 3usize];
            red[base + 4usize] += red[ob + 4usize];
            red[base + 5usize] += red[ob + 5usize];
        }
        sync_cube();
        s /= 2usize;
    }

    if lid == 0usize && remove == 0u32 && acc != 0u32 {
        let s0 = red[0usize];
        let s1 = red[1usize];
        let s2 = red[2usize];
        let s3 = red[3usize];
        let s4 = red[4usize];
        let s5 = red[5usize];
        if s0 != 0.0_f32 {
            tot[0usize].fetch_add(s0);
        }
        if s1 != 0.0_f32 {
            tot[1usize].fetch_add(s1);
        }
        if s2 != 0.0_f32 {
            tot[2usize].fetch_add(s2);
        }
        if s3 != 0.0_f32 {
            tot[3usize].fetch_add(s3);
        }
        if s4 != 0.0_f32 {
            tot[4usize].fetch_add(s4);
        }
        if s5 != 0.0_f32 {
            tot[5usize].fetch_add(s5);
        }
    }
}

/// Lightweight multi-direct forcing inner correction pass (Kang & Hassan 2011; Kempe & Fröhlich
/// 2012, J. Comput. Phys. 231:3663) for no-slip markers (`(mode & 1) == 0`).
///
/// Reuses marker positions `(xx, xy, xz)` stored in `mfn[3..6]` by Pass 0, skips pressure probes
/// and log-law Newton iterations, samples the updated fluid velocity `u + f_field / (2 * rho)`,
/// and writes the incremental forcing correction `Delta_f = 2 * gain_m * rho * (Vt - u_curr)`
/// into `mf[0..3]` without overwriting `mfn` or accumulating `ms`/`tot` until the spread pass.
///
/// Storage buffers: **9** (`fi`, `rho`, `u`, `flags`, `f_field`, `t_buf`, `mk`, `mfn`, `mf`).
#[cube(launch_unchecked)]
pub fn ibm_mdf_force_kernel<F: Float>(
    fi: &[F],
    rho: &[f32],
    u: &[f32],
    flags: &[u32],
    f_field: &[f32],
    t_buf: &[f32],
    mk: &[f32],
    mfn: &[f32],
    mf: &mut [f32],
    nm: u32,
    c0x: f32,
    c0y: f32,
    c0z: f32,
    vx: f32,
    vy: f32,
    vz: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    k: f32,
    gain_m: f32,
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    beta: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] use_cached_fields: bool,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(IBM_WORKGROUP) + UNIT_POS;
    if i_u32 >= nm {
        terminate!();
    }
    let i = i_u32 as usize;

    let (_, _, _, vel_x, vel_y, vel_z0) = ibm_kinematics(mk, i, c0x, c0y, c0z, vx, vy, vz, wx, wy, wz, k);
    let vel_z = if nz == 1u32 { 0.0_f32 } else { vel_z0 };

    let mfn_base = i * 10usize;
    let xx = mfn[mfn_base + 3usize];
    let xy = mfn[mfn_base + 4usize];
    let xz = mfn[mfn_base + 5usize];

    let (ws, rx, ux, uy, uz, _) = ibm_sample::<F>(
        xx,
        xy,
        xz,
        fi,
        rho,
        u,
        flags,
        f_field,
        t_buf,
        fx_vol,
        fy_vol,
        fz_vol,
        beta,
        nx,
        ny,
        nz,
        split_mask,
        closed_outer_mask,
        halo_w,
        lattice,
        fp16s,
        parity,
        thermal,
        use_cached_fields,
        false,
    );

    let mut dfx = 0.0_f32;
    let mut dfy = 0.0_f32;
    let mut dfz = 0.0_f32;
    if ws > 0.0_f32 {
        let coeff = 2.0_f32 * gain_m * rx;
        dfx = coeff * (vel_x - ux);
        dfy = coeff * (vel_y - uy);
        dfz = if nz == 1u32 { 0.0_f32 } else { coeff * (vel_z - uz) };
    }

    let mf_base = i * 6usize;
    mf[mf_base] = dfx;
    mf[mf_base + 1usize] = dfy;
    mf[mf_base + 2usize] = dfz;
}

/// Additive multi-direct forcing spread pass (`!SHADER_FLOAT32_ATOMIC` CAS path):
/// spreads incremental `Delta_f = mf[0..3]` directly into `f_field` (no subtract-then-add
/// cancellation), accumulates `mfn[0..3] += Delta_f`, and when `finalize != 0` commits
/// `mf = (mfn[0..3], mfn[3..6])` and folds `ms` and workgroup-reduced `tot`.
///
/// Storage buffers: **7** (`flags`, `f_field`, `mk`, `mfn`, `mf`, `ms`, `tot`).
#[cube(launch_unchecked)]
pub fn ibm_mdf_spread_cas_kernel(
    flags: &[u32],
    f_field: &[Atomic<u32>],
    mk: &[f32],
    mfn: &mut [f32],
    mf: &mut [f32],
    ms: &mut [f32],
    tot: &[Atomic<u32>],
    nm: u32,
    c0x: f32,
    c0y: f32,
    c0z: f32,
    vx: f32,
    vy: f32,
    vz: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    k: f32,
    finalize: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(IBM_WORKGROUP) + UNIT_POS;
    let lid = UNIT_POS as usize;

    let mut fsx = 0.0_f32;
    let mut fsy = 0.0_f32;
    let mut fsz = 0.0_f32;
    let mut tqx = 0.0_f32;
    let mut tqy = 0.0_f32;
    let mut tqz = 0.0_f32;

    if i_u32 < nm {
        let i = i_u32 as usize;
        let area = mk[i * 10usize + 6usize];
        let mf_base = i * 6usize;
        let mfn_base = i * 10usize;
        let dfx = mf[mf_base];
        let dfy = mf[mf_base + 1usize];
        let dfz = mf[mf_base + 2usize];
        let xx = mfn[mfn_base + 3usize];
        let xy = mfn[mfn_base + 4usize];
        let xz = mfn[mfn_base + 5usize];

        if dfx != 0.0_f32 || dfy != 0.0_f32 || dfz != 0.0_f32 {
            ibm_spread_at_cas(
                f_field,
                flags,
                xx,
                xy,
                xz,
                dfx * area,
                dfy * area,
                dfz * area,
                nx,
                ny,
                nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
        }

        let fx = mfn[mfn_base] + dfx;
        let fy = mfn[mfn_base + 1usize] + dfy;
        let fz = mfn[mfn_base + 2usize] + dfz;
        mfn[mfn_base] = fx;
        mfn[mfn_base + 1usize] = fy;
        mfn[mfn_base + 2usize] = fz;

        if finalize != 0u32 {
            mf[mf_base] = fx;
            mf[mf_base + 1usize] = fy;
            mf[mf_base + 2usize] = fz;
            mf[mf_base + 3usize] = xx;
            mf[mf_base + 4usize] = xy;
            mf[mf_base + 5usize] = xz;

            fsx = -fx * area;
            fsy = -fy * area;
            fsz = -fz * area;
            let (fux, fuy, fuz) = ibm_rotate(-wx * k, -wy * k, -wz * k, fsx, fsy, fsz);

            let ms_base = i * 7usize;
            ms[ms_base] += fux;
            ms[ms_base + 1usize] += fuy;
            ms[ms_base + 2usize] += fuz;
            ms[ms_base + 3usize] += mfn[mfn_base + 6usize];
            ms[ms_base + 4usize] += mfn[mfn_base + 7usize];
            ms[ms_base + 5usize] += mfn[mfn_base + 8usize];
            ms[ms_base + 6usize] += mfn[mfn_base + 9usize];

            let rx = xx - (c0x + vx * k);
            let ry = xy - (c0y + vy * k);
            let rz = xz - (c0z + vz * k);
            tqx = ry * fsz - rz * fsy;
            tqy = rz * fsx - rx * fsz;
            tqz = rx * fsy - ry * fsx;
        }
    }

    comptime!(assert_eq!(IBM_WORKGROUP, 64));
    let mut red = Shared::<[f32]>::new_slice(384usize);
    let base = lid * 6usize;
    red[base] = fsx;
    red[base + 1usize] = fsy;
    red[base + 2usize] = fsz;
    red[base + 3usize] = tqx;
    red[base + 4usize] = tqy;
    red[base + 5usize] = tqz;
    sync_cube();

    let mut s = 32usize;
    while s > 0usize {
        if lid < s {
            let ob = (lid + s) * 6usize;
            red[base] += red[ob];
            red[base + 1usize] += red[ob + 1usize];
            red[base + 2usize] += red[ob + 2usize];
            red[base + 3usize] += red[ob + 3usize];
            red[base + 4usize] += red[ob + 4usize];
            red[base + 5usize] += red[ob + 5usize];
        }
        sync_cube();
        s /= 2usize;
    }

    if lid == 0usize && finalize != 0u32 {
        let s0 = red[0usize];
        let s1 = red[1usize];
        let s2 = red[2usize];
        let s3 = red[3usize];
        let s4 = red[4usize];
        let s5 = red[5usize];
        if s0 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 0usize, s0);
        }
        if s1 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 1usize, s1);
        }
        if s2 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 2usize, s2);
        }
        if s3 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 3usize, s3);
        }
        if s4 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 4usize, s4);
        }
        if s5 != 0.0_f32 {
            ibm_atomic_add_f32_cas(tot, 5usize, s5);
        }
    }
}

/// Additive multi-direct forcing spread pass (native `Atomic<f32>::fetch_add` path).
///
/// Storage buffers: **7** (`flags`, `f_field`, `mk`, `mfn`, `mf`, `ms`, `tot`).
#[cube(launch_unchecked)]
pub fn ibm_mdf_spread_native_kernel(
    flags: &[u32],
    f_field: &[Atomic<f32>],
    mk: &[f32],
    mfn: &mut [f32],
    mf: &mut [f32],
    ms: &mut [f32],
    tot: &[Atomic<f32>],
    nm: u32,
    c0x: f32,
    c0y: f32,
    c0z: f32,
    vx: f32,
    vy: f32,
    vz: f32,
    wx: f32,
    wy: f32,
    wz: f32,
    k: f32,
    finalize: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    let i_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(IBM_WORKGROUP) + UNIT_POS;
    let lid = UNIT_POS as usize;

    let mut fsx = 0.0_f32;
    let mut fsy = 0.0_f32;
    let mut fsz = 0.0_f32;
    let mut tqx = 0.0_f32;
    let mut tqy = 0.0_f32;
    let mut tqz = 0.0_f32;

    if i_u32 < nm {
        let i = i_u32 as usize;
        let area = mk[i * 10usize + 6usize];
        let mf_base = i * 6usize;
        let mfn_base = i * 10usize;
        let dfx = mf[mf_base];
        let dfy = mf[mf_base + 1usize];
        let dfz = mf[mf_base + 2usize];
        let xx = mfn[mfn_base + 3usize];
        let xy = mfn[mfn_base + 4usize];
        let xz = mfn[mfn_base + 5usize];

        if dfx != 0.0_f32 || dfy != 0.0_f32 || dfz != 0.0_f32 {
            ibm_spread_at_native(
                f_field,
                flags,
                xx,
                xy,
                xz,
                dfx * area,
                dfy * area,
                dfz * area,
                nx,
                ny,
                nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
        }

        let fx = mfn[mfn_base] + dfx;
        let fy = mfn[mfn_base + 1usize] + dfy;
        let fz = mfn[mfn_base + 2usize] + dfz;
        mfn[mfn_base] = fx;
        mfn[mfn_base + 1usize] = fy;
        mfn[mfn_base + 2usize] = fz;

        if finalize != 0u32 {
            mf[mf_base] = fx;
            mf[mf_base + 1usize] = fy;
            mf[mf_base + 2usize] = fz;
            mf[mf_base + 3usize] = xx;
            mf[mf_base + 4usize] = xy;
            mf[mf_base + 5usize] = xz;

            fsx = -fx * area;
            fsy = -fy * area;
            fsz = -fz * area;
            let (fux, fuy, fuz) = ibm_rotate(-wx * k, -wy * k, -wz * k, fsx, fsy, fsz);

            let ms_base = i * 7usize;
            ms[ms_base] += fux;
            ms[ms_base + 1usize] += fuy;
            ms[ms_base + 2usize] += fuz;
            ms[ms_base + 3usize] += mfn[mfn_base + 6usize];
            ms[ms_base + 4usize] += mfn[mfn_base + 7usize];
            ms[ms_base + 5usize] += mfn[mfn_base + 8usize];
            ms[ms_base + 6usize] += mfn[mfn_base + 9usize];

            let rx = xx - (c0x + vx * k);
            let ry = xy - (c0y + vy * k);
            let rz = xz - (c0z + vz * k);
            tqx = ry * fsz - rz * fsy;
            tqy = rz * fsx - rx * fsz;
            tqz = rx * fsy - ry * fsx;
        }
    }

    comptime!(assert_eq!(IBM_WORKGROUP, 64));
    let mut red = Shared::<[f32]>::new_slice(384usize);
    let base = lid * 6usize;
    red[base] = fsx;
    red[base + 1usize] = fsy;
    red[base + 2usize] = fsz;
    red[base + 3usize] = tqx;
    red[base + 4usize] = tqy;
    red[base + 5usize] = tqz;
    sync_cube();

    let mut s = 32usize;
    while s > 0usize {
        if lid < s {
            let ob = (lid + s) * 6usize;
            red[base] += red[ob];
            red[base + 1usize] += red[ob + 1usize];
            red[base + 2usize] += red[ob + 2usize];
            red[base + 3usize] += red[ob + 3usize];
            red[base + 4usize] += red[ob + 4usize];
            red[base + 5usize] += red[ob + 5usize];
        }
        sync_cube();
        s /= 2usize;
    }

    if lid == 0usize && finalize != 0u32 {
        let s0 = red[0usize];
        let s1 = red[1usize];
        let s2 = red[2usize];
        let s3 = red[3usize];
        let s4 = red[4usize];
        let s5 = red[5usize];
        if s0 != 0.0_f32 {
            tot[0usize].fetch_add(s0);
        }
        if s1 != 0.0_f32 {
            tot[1usize].fetch_add(s1);
        }
        if s2 != 0.0_f32 {
            tot[2usize].fetch_add(s2);
        }
        if s3 != 0.0_f32 {
            tot[3usize].fetch_add(s3);
        }
        if s4 != 0.0_f32 {
            tot[4usize].fetch_add(s4);
        }
        if s5 != 0.0_f32 {
            tot[5usize].fetch_add(s5);
        }
    }
}

/// Enclosed fluid volume, momentum, and angular momentum via regularized generalized winding
/// number (`eps^2 = 0.25`) summed over 64-thread workgroups into `out_red[7 * group .. +7]`.
#[cube(launch_unchecked)]
pub fn ibm_enclosed_kernel<F: Float>(
    fi: &[F],
    rho: &[f32],
    u: &[f32],
    flags: &[u32],
    f_field: &[f32],
    t_buf: &[f32],
    pts: &[f32],
    nm: u32,
    ckx: f32,
    cky: f32,
    ckz: f32,
    bx: i32,
    by: i32,
    bz: i32,
    bnx: u32,
    bny: u32,
    bnz: u32,
    n_groups: u32,
    fx_vol: f32,
    fy_vol: f32,
    fz_vol: f32,
    beta: f32,
    nx: u32,
    ny: u32,
    nz: u32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    out_red: &mut [f32],
    #[comptime] lattice: u32,
    #[comptime] fp16s: bool,
    #[comptime] parity: bool,
    #[comptime] thermal: bool,
    #[comptime] use_cached_fields: bool,
    #[comptime] comp: bool,
) {
    let group_id = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) as usize;
    let lid = UNIT_POS as usize;
    let gid = group_id * (comptime!(IBM_WORKGROUP as usize)) + lid;
    let nb = (bnx as usize) * (bny as usize) * (bnz as usize);

    let mut v = Array::<f32>::new(7usize);
    #[unroll]
    for q in 0usize..7usize {
        v[q] = 0.0_f32;
    }

    if gid < nb {
        let bnx_u = bnx as usize;
        let bny_u = bny as usize;
        let x = bx + ((gid % bnx_u) as i32);
        let y = by + (((gid / bnx_u) % bny_u) as i32);
        let z = bz + ((gid / (bnx_u * bny_u)) as i32);

        let (ok, n) = ibm_cell_masked(x, y, z, nx, ny, nz, flags, split_mask, closed_outer_mask, halo_w);
        if ok && ibm_is_fluid_flag(flags[n]) {
            let px = (x as f32) + 0.5_f32;
            let py = (y as f32) + 0.5_f32;
            let pz = if nz == 1u32 { 0.5_f32 } else { (z as f32) + 0.5_f32 };

            let mut wn = 0.0_f32;
            let nm_u = nm as usize;
            let mut i = 0usize;
            while i < nm_u {
                let p_base = i * 6usize;
                let rx = pts[p_base] - px;
                let ry = pts[p_base + 1usize] - py;
                let rz = pts[p_base + 2usize] - pz;
                let anx = pts[p_base + 3usize];
                let any = pts[p_base + 4usize];
                let anz = pts[p_base + 5usize];
                if nz == 1u32 {
                    wn += (rx * anx + ry * any) / (rx * rx + ry * ry + 0.25_f32);
                } else {
                    let d2 = rx * rx + ry * ry + rz * rz + 0.25_f32;
                    wn += (rx * anx + ry * any + rz * anz) / (d2 * d2.sqrt());
                }
                i += 1usize;
            }

            let scale = if nz == 1u32 { 0.15915494_f32 } else { 0.07957747_f32 };
            let phi = (wn * scale).clamp(0.0_f32, 1.0_f32);
            if phi > 0.0_f32 {
                let (rn, ux, uy, uz, _) = ibm_cell_rho_u::<F>(
                    n,
                    fi,
                    rho,
                    u,
                    flags,
                    f_field,
                    t_buf,
                    fx_vol,
                    fy_vol,
                    fz_vol,
                    beta,
                    nx,
                    ny,
                    nz,
                    lattice,
                    fp16s,
                    parity,
                    thermal,
                    use_cached_fields,
                    comp,
                );
                let pr = phi * rn;
                let mx = ux * pr;
                let my = uy * pr;
                let mz = uz * pr;
                let dx = px - ckx;
                let dy = py - cky;
                let dz = pz - ckz;
                v[0usize] = phi;
                v[1usize] = mx;
                v[2usize] = my;
                v[3usize] = mz;
                v[4usize] = dy * mz - dz * my;
                v[5usize] = dz * mx - dx * mz;
                v[6usize] = dx * my - dy * mx;
            }
        }
    }

    comptime!(assert_eq!(IBM_WORKGROUP, 64));
    let mut red = Shared::<[f32]>::new_slice(64usize);
    #[unroll]
    for q in 0usize..7usize {
        red[lid] = v[q];
        sync_cube();
        let mut s = 32usize;
        while s > 0usize {
            if lid < s {
                red[lid] += red[lid + s];
            }
            sync_cube();
            s /= 2usize;
        }
        if lid == 0usize && group_id < (n_groups as usize) {
            out_red[group_id * 7usize + q] = red[0usize];
        }
        sync_cube();
    }
}

/// Dispatches `ibm_force_kernel` for `kin.nm` markers at step `t` inside a possibly
/// domain-decomposed padded box (`use_cached_fields` reads pre-synced `rho`/`u` directly;
/// `split_mask` disables periodic wrapping along split axes; `closed_outer_mask` with `halo_w`
/// rejects global non-periodic outer halo slabs on split axes).
pub fn launch_ibm_force_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    kin: IbmKinematicsCfg,
    gain: f32,
    mode: u32,
    h: f32,
    thermal: Option<(&Handle, f32)>,
    use_cached_fields: bool,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    launch_ibm_force_inner(
        client,
        cfg,
        t,
        fi,
        rho,
        u,
        flags,
        f_field,
        mk,
        mfn,
        mf,
        kin,
        gain,
        mode,
        h,
        thermal,
        use_cached_fields,
        false,
        split_mask,
        closed_outer_mask,
        halo_w,
    );
}

/// Compressible ideal-gas variant of [`launch_ibm_force_sub`]: samples `rho * T_tilde - 1`
/// for IBM pressure probes `pp`/`pm` while retaining true density `rho` for direct forcing and
/// wall shear `tau_w`.
#[allow(clippy::too_many_arguments)]
pub fn launch_ibm_force_comp_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    t_buf: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    kin: IbmKinematicsCfg,
    gain: f32,
    mode: u32,
    h: f32,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    launch_ibm_force_inner(
        client,
        cfg,
        t,
        fi,
        rho,
        u,
        flags,
        f_field,
        mk,
        mfn,
        mf,
        kin,
        gain,
        mode,
        h,
        Some((t_buf, 0.0_f32)),
        true,
        true,
        split_mask,
        closed_outer_mask,
        halo_w,
    );
}

/// Full-grid compressible variant of [`launch_ibm_force_ext`].
#[allow(clippy::too_many_arguments)]
pub fn launch_ibm_force_comp_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    t_buf: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    kin: IbmKinematicsCfg,
    gain: f32,
    mode: u32,
    h: f32,
) {
    launch_ibm_force_comp_sub(
        client, cfg, t, fi, rho, u, flags, f_field, t_buf, mk, mfn, mf, kin, gain, mode, h, 0_u32, 0_u32, 0_u32,
    );
}

#[allow(clippy::too_many_arguments)]
fn launch_ibm_force_inner(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    kin: IbmKinematicsCfg,
    gain: f32,
    mode: u32,
    h: f32,
    thermal: Option<(&Handle, f32)>,
    use_cached_fields: bool,
    comp: bool,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || kin.nm == 0 {
        return;
    }
    let nm = kin.nm as usize;
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let nu_lat = (cfg.tau0 - 0.5_f32) / 3.0_f32;
    let (t_handle, beta, has_t) = match thermal {
        Some((th, b)) => (th, b, !comp),
        None => (rho, 0.0_f32, false),
    };
    let (cube_count, cube_dim) = linear_dispatch_64(kin.nm);

    unsafe {
        if cfg.fp16s {
            ibm_force_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(t_handle.clone(), n_cells),
                BufferArg::from_raw_parts(mk.clone(), 10 * nm),
                BufferArg::from_raw_parts(mfn.clone(), 10 * nm),
                BufferArg::from_raw_parts(mf.clone(), 6 * nm),
                kin.nm,
                kin.c0[0],
                kin.c0[1],
                kin.c0[2],
                kin.v[0],
                kin.v[1],
                kin.v[2],
                kin.w[0],
                kin.w[1],
                kin.w[2],
                kin.k,
                gain,
                mode,
                h,
                nu_lat,
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
                lattice,
                true,
                parity,
                has_t,
                use_cached_fields,
                comp,
            );
        } else {
            ibm_force_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(t_handle.clone(), n_cells),
                BufferArg::from_raw_parts(mk.clone(), 10 * nm),
                BufferArg::from_raw_parts(mfn.clone(), 10 * nm),
                BufferArg::from_raw_parts(mf.clone(), 6 * nm),
                kin.nm,
                kin.c0[0],
                kin.c0[1],
                kin.c0[2],
                kin.v[0],
                kin.v[1],
                kin.v[2],
                kin.w[0],
                kin.w[1],
                kin.w[2],
                kin.k,
                gain,
                mode,
                h,
                nu_lat,
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
                lattice,
                false,
                parity,
                has_t,
                use_cached_fields,
                comp,
            );
        }
    }
}

/// Dispatches `ibm_force_kernel` for `kin.nm` markers at step `t`, optionally applying
/// Boussinesq thermal buoyancy (`-f_vol * beta * (T - 1)`) when `thermal` is `Some`.
pub fn launch_ibm_force_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    kin: IbmKinematicsCfg,
    gain: f32,
    mode: u32,
    h: f32,
    thermal: Option<(&Handle, f32)>,
) {
    launch_ibm_force_sub(
        client, cfg, t, fi, rho, u, flags, f_field, mk, mfn, mf, kin, gain, mode, h, thermal, false, 0_u32, 0_u32,
        0_u32,
    );
}

/// Dispatches non-thermal `ibm_force_kernel` for `kin.nm` markers at step `t`.
pub fn launch_ibm_force(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    kin: IbmKinematicsCfg,
    gain: f32,
    mode: u32,
    h: f32,
) {
    launch_ibm_force_ext(client, cfg, t, fi, rho, u, flags, f_field, mk, mfn, mf, kin, gain, mode, h, None);
}

/// Dispatches `ibm_spread_native_kernel` or `ibm_spread_cas_kernel` with split-axis
/// wrap-suppression `split_mask` (`(split_mask >> axis) & 1 != 0` omits periodic wrapping on `axis`)
/// and non-periodic global outer-face rejection (`closed_outer_mask`, `halo_w`).
pub fn launch_ibm_spread_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    native_f32_atomic: bool,
    flags: &Handle,
    f_field: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    ms: &Handle,
    tot: &Handle,
    kin: IbmKinematicsCfg,
    remove: bool,
    acc: bool,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || kin.nm == 0 {
        return;
    }
    let nm = kin.nm as usize;
    let (cube_count, cube_dim) = linear_dispatch_64(kin.nm);

    unsafe {
        if native_f32_atomic {
            ibm_spread_native_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(mk.clone(), 10 * nm),
                BufferArg::from_raw_parts(mfn.clone(), 10 * nm),
                BufferArg::from_raw_parts(mf.clone(), 6 * nm),
                BufferArg::from_raw_parts(ms.clone(), 7 * nm),
                BufferArg::from_raw_parts(tot.clone(), 6),
                kin.nm,
                u32::from(remove),
                kin.c0[0],
                kin.c0[1],
                kin.c0[2],
                kin.v[0],
                kin.v[1],
                kin.v[2],
                kin.w[0],
                kin.w[1],
                kin.w[2],
                kin.k,
                u32::from(acc),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
        } else {
            ibm_spread_cas_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(mk.clone(), 10 * nm),
                BufferArg::from_raw_parts(mfn.clone(), 10 * nm),
                BufferArg::from_raw_parts(mf.clone(), 6 * nm),
                BufferArg::from_raw_parts(ms.clone(), 7 * nm),
                BufferArg::from_raw_parts(tot.clone(), 6),
                kin.nm,
                u32::from(remove),
                kin.c0[0],
                kin.c0[1],
                kin.c0[2],
                kin.v[0],
                kin.v[1],
                kin.v[2],
                kin.w[0],
                kin.w[1],
                kin.w[2],
                kin.k,
                u32::from(acc),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
        }
    }
}

/// Dispatches `ibm_spread_native_kernel` or `ibm_spread_cas_kernel` according to `native_f32_atomic`.
pub fn launch_ibm_spread(
    client: &Client,
    cfg: CoreLaunchCfg,
    native_f32_atomic: bool,
    flags: &Handle,
    f_field: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    ms: &Handle,
    tot: &Handle,
    kin: IbmKinematicsCfg,
    remove: bool,
    acc: bool,
) {
    launch_ibm_spread_sub(
        client,
        cfg,
        native_f32_atomic,
        flags,
        f_field,
        mk,
        mfn,
        mf,
        ms,
        tot,
        kin,
        remove,
        acc,
        0_u32,
        0_u32,
        0_u32,
    );
}

/// Dispatches the lightweight multi-direct forcing inner correction pass (`ibm_mdf_force_kernel`).
#[allow(clippy::too_many_arguments)]
pub fn launch_ibm_mdf_force_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    kin: IbmKinematicsCfg,
    gain_m: f32,
    thermal: Option<(&Handle, f32)>,
    use_cached_fields: bool,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || kin.nm == 0 {
        return;
    }
    let nm = kin.nm as usize;
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (t_handle, beta, has_t) = match thermal {
        Some((th, b)) => (th, b, true),
        None => (rho, 0.0_f32, false),
    };
    let (cube_count, cube_dim) = linear_dispatch_64(kin.nm);

    unsafe {
        if cfg.fp16s {
            ibm_mdf_force_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(t_handle.clone(), n_cells),
                BufferArg::from_raw_parts(mk.clone(), 10 * nm),
                BufferArg::from_raw_parts(mfn.clone(), 10 * nm),
                BufferArg::from_raw_parts(mf.clone(), 6 * nm),
                kin.nm,
                kin.c0[0],
                kin.c0[1],
                kin.c0[2],
                kin.v[0],
                kin.v[1],
                kin.v[2],
                kin.w[0],
                kin.w[1],
                kin.w[2],
                kin.k,
                gain_m,
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
                lattice,
                true,
                parity,
                has_t,
                use_cached_fields,
            );
        } else {
            ibm_mdf_force_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(t_handle.clone(), n_cells),
                BufferArg::from_raw_parts(mk.clone(), 10 * nm),
                BufferArg::from_raw_parts(mfn.clone(), 10 * nm),
                BufferArg::from_raw_parts(mf.clone(), 6 * nm),
                kin.nm,
                kin.c0[0],
                kin.c0[1],
                kin.c0[2],
                kin.v[0],
                kin.v[1],
                kin.v[2],
                kin.w[0],
                kin.w[1],
                kin.w[2],
                kin.k,
                gain_m,
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
                lattice,
                false,
                parity,
                has_t,
                use_cached_fields,
            );
        }
    }
}

/// Dispatches the additive multi-direct forcing spread pass (`ibm_mdf_spread_native_kernel` or
/// `ibm_mdf_spread_cas_kernel`).
#[allow(clippy::too_many_arguments)]
pub fn launch_ibm_mdf_spread_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    native_f32_atomic: bool,
    flags: &Handle,
    f_field: &Handle,
    mk: &Handle,
    mfn: &Handle,
    mf: &Handle,
    ms: &Handle,
    tot: &Handle,
    kin: IbmKinematicsCfg,
    finalize: bool,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
) {
    let n_cells = cfg.cells();
    if n_cells == 0 || kin.nm == 0 {
        return;
    }
    let nm = kin.nm as usize;
    let (cube_count, cube_dim) = linear_dispatch_64(kin.nm);

    unsafe {
        if native_f32_atomic {
            ibm_mdf_spread_native_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(mk.clone(), 10 * nm),
                BufferArg::from_raw_parts(mfn.clone(), 10 * nm),
                BufferArg::from_raw_parts(mf.clone(), 6 * nm),
                BufferArg::from_raw_parts(ms.clone(), 7 * nm),
                BufferArg::from_raw_parts(tot.clone(), 6),
                kin.nm,
                kin.c0[0],
                kin.c0[1],
                kin.c0[2],
                kin.v[0],
                kin.v[1],
                kin.v[2],
                kin.w[0],
                kin.w[1],
                kin.w[2],
                kin.k,
                u32::from(finalize),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
        } else {
            ibm_mdf_spread_cas_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(mk.clone(), 10 * nm),
                BufferArg::from_raw_parts(mfn.clone(), 10 * nm),
                BufferArg::from_raw_parts(mf.clone(), 6 * nm),
                BufferArg::from_raw_parts(ms.clone(), 7 * nm),
                BufferArg::from_raw_parts(tot.clone(), 6),
                kin.nm,
                kin.c0[0],
                kin.c0[1],
                kin.c0[2],
                kin.v[0],
                kin.v[1],
                kin.v[2],
                kin.w[0],
                kin.w[1],
                kin.w[2],
                kin.k,
                u32::from(finalize),
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
            );
        }
    }
}

/// Dispatches `ibm_enclosed_kernel` clipped to interior box `ibox` on split axes (`split_mask`),
/// with non-periodic outer-face rejection (`closed_outer_mask`, `halo_w`), optionally reading
/// cached `(rho, u)` and applying Boussinesq buoyancy.
pub fn launch_ibm_enclosed_sub(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    pts: &Handle,
    nm: u32,
    ck: [f32; 3],
    b0: [i32; 3],
    bn: [u32; 3],
    out_red: &Handle,
    thermal: Option<(&Handle, f32)>,
    use_cached_fields: bool,
    split_mask: u32,
    closed_outer_mask: u32,
    halo_w: u32,
    ibox: InteriorBox,
) -> u32 {
    let n_cells = cfg.cells();
    if n_cells == 0 || ibox.cells() == 0 {
        return 0;
    }
    let mut cb0 = b0;
    let mut cbn = bn;
    let h_arr = [ibox.hx as i32, ibox.hy as i32, ibox.hz as i32];
    let i_arr = [ibox.inx as i32, ibox.iny as i32, ibox.inz as i32];
    for a in 0..3 {
        if (split_mask & (1u32 << a)) != 0 {
            let start = b0[a].max(h_arr[a]);
            let end = (b0[a] + (bn[a] as i32)).min(h_arr[a] + i_arr[a]);
            if end <= start {
                return 0;
            }
            cb0[a] = start;
            cbn[a] = (end - start) as u32;
        }
    }

    let nb = (cbn[0] as u64) * (cbn[1] as u64) * (cbn[2] as u64);
    if nb == 0 {
        return 0;
    }
    let n_groups = nb.div_ceil(IBM_WORKGROUP as u64) as u32;
    let gx = n_groups.min(IBM_MAX_GRID_X);
    let gy = n_groups.div_ceil(IBM_MAX_GRID_X);
    let cube_count = CubeCount::Static(gx, gy, 1);
    let cube_dim = CubeDim::new_1d(IBM_WORKGROUP);
    let q = cfg.q();
    let lattice = cfg.lattice_code();
    let parity = (t & 1) != 0;
    let (t_handle, beta, has_t) = match thermal {
        Some((th, b)) => (th, b, true),
        None => (rho, 0.0_f32, false),
    };

    unsafe {
        if cfg.fp16s {
            ibm_enclosed_kernel::launch_unchecked::<f16>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(t_handle.clone(), n_cells),
                BufferArg::from_raw_parts(pts.clone(), 6 * (nm as usize)),
                nm,
                ck[0],
                ck[1],
                ck[2],
                cb0[0],
                cb0[1],
                cb0[2],
                cbn[0],
                cbn[1],
                cbn[2],
                n_groups,
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
                BufferArg::from_raw_parts(out_red.clone(), 7 * (n_groups as usize)),
                lattice,
                true,
                parity,
                has_t,
                use_cached_fields,
                false,
            );
        } else {
            ibm_enclosed_kernel::launch_unchecked::<f32>(
                client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(fi.clone(), q * n_cells),
                BufferArg::from_raw_parts(rho.clone(), n_cells),
                BufferArg::from_raw_parts(u.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(flags.clone(), n_cells),
                BufferArg::from_raw_parts(f_field.clone(), 3 * n_cells),
                BufferArg::from_raw_parts(t_handle.clone(), n_cells),
                BufferArg::from_raw_parts(pts.clone(), 6 * (nm as usize)),
                nm,
                ck[0],
                ck[1],
                ck[2],
                cb0[0],
                cb0[1],
                cb0[2],
                cbn[0],
                cbn[1],
                cbn[2],
                n_groups,
                cfg.f_vol[0],
                cfg.f_vol[1],
                cfg.f_vol[2],
                beta,
                cfg.nx,
                cfg.ny,
                cfg.nz,
                split_mask,
                closed_outer_mask,
                halo_w,
                BufferArg::from_raw_parts(out_red.clone(), 7 * (n_groups as usize)),
                lattice,
                false,
                parity,
                has_t,
                use_cached_fields,
                false,
            );
        }
    }
    n_groups
}

/// Dispatches `ibm_enclosed_kernel` over box `[b0, b0 + bn)` and returns `n_groups` written to `out_red`,
/// optionally applying Boussinesq thermal buoyancy (`-f_vol * beta * (T - 1)`).
pub fn launch_ibm_enclosed_ext(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    pts: &Handle,
    nm: u32,
    ck: [f32; 3],
    b0: [i32; 3],
    bn: [u32; 3],
    out_red: &Handle,
    thermal: Option<(&Handle, f32)>,
) -> u32 {
    launch_ibm_enclosed_sub(
        client,
        cfg,
        t,
        fi,
        rho,
        u,
        flags,
        f_field,
        pts,
        nm,
        ck,
        b0,
        bn,
        out_red,
        thermal,
        false,
        0_u32,
        0_u32,
        0_u32,
        InteriorBox::full(cfg.nx, cfg.ny, cfg.nz),
    )
}

/// Dispatches non-thermal `ibm_enclosed_kernel` over box `[b0, b0 + bn)` and returns `n_groups`
/// written to `out_red`.
pub fn launch_ibm_enclosed(
    client: &Client,
    cfg: CoreLaunchCfg,
    t: u64,
    fi: &Handle,
    rho: &Handle,
    u: &Handle,
    flags: &Handle,
    f_field: &Handle,
    pts: &Handle,
    nm: u32,
    ck: [f32; 3],
    b0: [i32; 3],
    bn: [u32; 3],
    out_red: &Handle,
) -> u32 {
    launch_ibm_enclosed_ext(client, cfg, t, fi, rho, u, flags, f_field, pts, nm, ck, b0, bn, out_red, None)
}
