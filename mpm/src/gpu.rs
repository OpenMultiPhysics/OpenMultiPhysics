//! CubeCL `0.11.4` GPU MLS-MPM / APIC kernels (`wgpu` Metal/Vulkan/DX12 + CUDA).
//!
//! Portable atomic P2G and rigid-body wrench accumulation:
//! - Uses native `Atomic<f32>::fetch_add` when `SHADER_FLOAT32_ATOMIC` is available
//!   (CUDA, Apple Metal 3+, capable Vulkan).
//! - Falls back to `Atomic<u32>` IEEE-754 CAS float addition (`atomic_add_f32_cas`) on
//!   adapters without native `f32` atomics (DX12, older Vulkan, WGSL software adapters).
//!
//! Every kernel binds at most 6 storage buffers to stay strictly within WGSL
//! `max_storage_buffers_per_shader_stage` (`8`).

// CubeCL `#[cube]` kernels require initialized `let mut` bindings before branching.
#![allow(unused_assignments)]

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::gpu_rt::{DeviceCapabilities, DeviceInfo, HostStaging, init_client, refine_capabilities, select_device};
use crate::materials::{
    DerivedConfig, MaterialKind, MeshSdfGrid, MpmParams, RigidBodyKind, RigidBodyState, RigidWrench, SolverMode,
    StepStats,
};

const WORKGROUP_128: u32 = 128;
const WORKGROUP_256: u32 = 256;
const MAX_GRID_X: u32 = 32768;
const NON_FINITE_SENTINEL_BITS: u32 = 0x7FC0_0000;
const P2G_INVALID_KEY: u32 = 0xFFFF_FFFF;
const PCG_CHECK_INTERVAL: usize = 32;

pub const MAT_SAND: u32 = 0;
pub const MAT_SNOW: u32 = 1;
pub const MAT_SOFT_SOLID: u32 = 2;
pub const MAT_VISCOUS: u32 = 3;

/// `f32` stride per rigid body in `bodies_buf`:
/// `[kind, px, py, pz, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz, d0, d1, d2, ox, oy, oz, mu,
///   sdf_ox, sdf_oy, sdf_oz, sdf_h, sdf_nx, sdf_ny, sdf_nz, sdf_offset]`.
pub const BODY_STRIDE: usize = 29;

#[inline]
fn material_code(m: MaterialKind) -> u32 {
    match m {
        MaterialKind::Sand => MAT_SAND,
        MaterialKind::Snow => MAT_SNOW,
        MaterialKind::SoftSolid => MAT_SOFT_SOLID,
        MaterialKind::Viscous => MAT_VISCOUS,
    }
}

#[inline]
fn linear_dispatch_128(n_items: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_items.div_ceil(WORKGROUP_128).max(1);
    let gx = n_groups.min(MAX_GRID_X);
    let gy = n_groups.div_ceil(MAX_GRID_X);
    (CubeCount::Static(gx, gy, 1), CubeDim::new_1d(WORKGROUP_128))
}

#[inline]
fn linear_dispatch_256(n_items: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_items.div_ceil(WORKGROUP_256).max(1);
    let gx = n_groups.min(MAX_GRID_X);
    let gy = n_groups.div_ceil(MAX_GRID_X);
    (CubeCount::Static(gx, gy, 1), CubeDim::new_1d(WORKGROUP_256))
}

#[cube]
fn atomic_add_f32_cas(target: &[Atomic<u32>], idx: usize, delta: f32) {
    if delta != 0.0_f32 {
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
}

#[cube]
fn q_rot_cube(qw: f32, qx: f32, qy: f32, qz: f32, vx: f32, vy: f32, vz: f32) -> (f32, f32, f32) {
    let tx = 2.0_f32 * (qy * vz - qz * vy);
    let ty = 2.0_f32 * (qz * vx - qx * vz);
    let tz = 2.0_f32 * (qx * vy - qy * vx);
    (vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx))
}

#[cube]
fn body_sdf_cube(kind: u32, xlx: f32, xly: f32, xlz: f32, d0: f32, d1: f32, d2: f32) -> (f32, f32, f32, f32) {
    let mut phi = 1.0_f32;
    let mut nx = 0.0_f32;
    let mut ny = 0.0_f32;
    let mut nz = 1.0_f32;

    if kind == 1u32 {
        // Sphere: d0 = radius
        let r = d0.max(1.0e-6_f32);
        let dist = (xlx * xlx + xly * xly + xlz * xlz).sqrt();
        phi = dist - r;
        if dist > 1.0e-7_f32 {
            let inv = 1.0_f32 / dist;
            nx = xlx * inv;
            ny = xly * inv;
            nz = xlz * inv;
        }
    } else if kind == 0u32 {
        // Box: d0,d1,d2 = half-extents
        let hx = d0.abs().max(1.0e-6_f32);
        let hy = d1.abs().max(1.0e-6_f32);
        let hz = d2.abs().max(1.0e-6_f32);
        let qx = xlx.abs() - hx;
        let qy = xly.abs() - hy;
        let qz = xlz.abs() - hz;
        let ox = qx.max(0.0_f32);
        let oy = qy.max(0.0_f32);
        let oz = qz.max(0.0_f32);
        let out_d = (ox * ox + oy * oy + oz * oz).sqrt();
        let in_d = qx.max(qy).max(qz).min(0.0_f32);
        phi = out_d + in_d;
        if out_d > 1.0e-7_f32 {
            let sx = if xlx >= 0.0_f32 { 1.0_f32 } else { -1.0_f32 };
            let sy = if xly >= 0.0_f32 { 1.0_f32 } else { -1.0_f32 };
            let sz = if xlz >= 0.0_f32 { 1.0_f32 } else { -1.0_f32 };
            let inv = 1.0_f32 / out_d;
            nx = sx * ox * inv;
            ny = sy * oy * inv;
            nz = sz * oz * inv;
        } else if qx >= qy && qx >= qz {
            nx = if xlx >= 0.0_f32 { 1.0_f32 } else { -1.0_f32 };
            ny = 0.0_f32;
            nz = 0.0_f32;
        } else if qy >= qz {
            nx = 0.0_f32;
            ny = if xly >= 0.0_f32 { 1.0_f32 } else { -1.0_f32 };
            nz = 0.0_f32;
        } else {
            nx = 0.0_f32;
            ny = 0.0_f32;
            nz = if xlz >= 0.0_f32 { 1.0_f32 } else { -1.0_f32 };
        }
    } else if kind == 2u32 {
        // Cylinder: d0 = radius, d1 = half_length, d2 = axis (0|1|2)
        let r = d0.abs().max(1.0e-6_f32);
        let hl = d1.abs().max(1.0e-6_f32);
        let ax = (d2 + 0.5_f32).floor() as i32;
        let u = if ax == 0_i32 { xly } else { xlx };
        let v = if ax == 2_i32 { xly } else { xlz };
        let z = if ax == 0_i32 {
            xlx
        } else if ax == 1_i32 {
            xly
        } else {
            xlz
        };
        let r_perp = (u * u + v * v).sqrt();
        let dr = r_perp - r;
        let dz = z.abs() - hl;
        let odr = dr.max(0.0_f32);
        let odz = dz.max(0.0_f32);
        let out_d = (odr * odr + odz * odz).sqrt();
        let in_d = dr.max(dz).min(0.0_f32);
        phi = out_d + in_d;

        let mut nu = 0.0_f32;
        let mut nv = 0.0_f32;
        let mut nzz = 0.0_f32;
        let sgn_z = if z >= 0.0_f32 { 1.0_f32 } else { -1.0_f32 };
        if out_d > 1.0e-7_f32 {
            let inv = 1.0_f32 / out_d;
            let nr = odr * inv;
            let cu = if r_perp > 1.0e-7_f32 { u / r_perp } else { 1.0_f32 };
            let cv = if r_perp > 1.0e-7_f32 { v / r_perp } else { 0.0_f32 };
            nu = nr * cu;
            nv = nr * cv;
            nzz = sgn_z * odz * inv;
        } else if dr >= dz {
            nu = if r_perp > 1.0e-7_f32 { u / r_perp } else { 1.0_f32 };
            nv = if r_perp > 1.0e-7_f32 { v / r_perp } else { 0.0_f32 };
            nzz = 0.0_f32;
        } else {
            nu = 0.0_f32;
            nv = 0.0_f32;
            nzz = sgn_z;
        }

        if ax == 0_i32 {
            nx = nzz;
            ny = nu;
            nz = nv;
        } else if ax == 1_i32 {
            nx = nu;
            ny = nzz;
            nz = nv;
        } else {
            nx = nu;
            ny = nv;
            nz = nzz;
        }
    } else if kind == 5u32 {
        // Plane: d0,d1,d2 = local outward unit normal
        let nlen = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
        if nlen > 1.0e-7_f32 {
            let inv = 1.0_f32 / nlen;
            nx = d0 * inv;
            ny = d1 * inv;
            nz = d2 * inv;
        }
        phi = xlx * nx + xly * ny + xlz * nz;
    } else {
        // Ellipsoid: d0,d1,d2 = semi-axes
        let rx = d0.abs().max(1.0e-6_f32);
        let ry = d1.abs().max(1.0e-6_f32);
        let rz = d2.abs().max(1.0e-6_f32);
        let q0x = xlx / rx;
        let q0y = xly / ry;
        let q0z = xlz / rz;
        let k0 = (q0x * q0x + q0y * q0y + q0z * q0z).sqrt();
        let q1x = xlx / (rx * rx);
        let q1y = xly / (ry * ry);
        let q1z = xlz / (rz * rz);
        let k1 = (q1x * q1x + q1y * q1y + q1z * q1z).sqrt();
        if k1 > 1.0e-7_f32 {
            phi = k0 * (k0 - 1.0_f32) / k1;
            let inv = 1.0_f32 / k1;
            nx = q1x * inv;
            ny = q1y * inv;
            nz = q1z * inv;
        } else {
            phi = -rx.min(ry).min(rz);
        }
    }
    (phi, nx, ny, nz)
}

#[cube]
fn sample_mesh_sdf_cube(
    sdf_data: &[f32],
    sdf_off: usize,
    snx: usize,
    sny: usize,
    snz: usize,
    ux: f32,
    uy: f32,
    uz: f32,
) -> f32 {
    let max_x = (snx - 1usize) as f32;
    let max_y = (sny - 1usize) as f32;
    let max_z = (snz - 1usize) as f32;
    let cx = ux.clamp(0.0_f32, max_x);
    let cy = uy.clamp(0.0_f32, max_y);
    let cz = uz.clamp(0.0_f32, max_z);

    let mut i0 = (cx.floor() as u32) as usize;
    let mut j0 = (cy.floor() as u32) as usize;
    let mut k0 = (cz.floor() as u32) as usize;
    if i0 + 1usize >= snx {
        i0 = snx - 2usize;
    }
    if j0 + 1usize >= sny {
        j0 = sny - 2usize;
    }
    if k0 + 1usize >= snz {
        k0 = snz - 2usize;
    }
    let tx = (cx - (i0 as f32)).clamp(0.0_f32, 1.0_f32);
    let ty = (cy - (j0 as f32)).clamp(0.0_f32, 1.0_f32);
    let tz = (cz - (k0 as f32)).clamp(0.0_f32, 1.0_f32);

    let b00 = sdf_off + (i0 * sny + j0) * snz + k0;
    let b01 = sdf_off + (i0 * sny + (j0 + 1usize)) * snz + k0;
    let b10 = sdf_off + ((i0 + 1usize) * sny + j0) * snz + k0;
    let b11 = sdf_off + ((i0 + 1usize) * sny + (j0 + 1usize)) * snz + k0;

    let c00 = sdf_data[b00] * (1.0_f32 - tz) + sdf_data[b00 + 1usize] * tz;
    let c01 = sdf_data[b01] * (1.0_f32 - tz) + sdf_data[b01 + 1usize] * tz;
    let c10 = sdf_data[b10] * (1.0_f32 - tz) + sdf_data[b10 + 1usize] * tz;
    let c11 = sdf_data[b11] * (1.0_f32 - tz) + sdf_data[b11 + 1usize] * tz;
    let c0 = c00 * (1.0_f32 - ty) + c01 * ty;
    let c1 = c10 * (1.0_f32 - ty) + c11 * ty;
    c0 * (1.0_f32 - tx) + c1 * tx
}

#[cube]
fn body_mesh_sdf_cube(
    xlx: f32,
    xly: f32,
    xlz: f32,
    sdf_ox: f32,
    sdf_oy: f32,
    sdf_oz: f32,
    sdf_h: f32,
    snx: usize,
    sny: usize,
    snz: usize,
    sdf_off: usize,
    sdf_data: &[f32],
) -> (f32, f32, f32, f32) {
    let mut phi = 1.0_f32;
    let mut nx = 0.0_f32;
    let mut ny = 0.0_f32;
    let mut nz = 1.0_f32;

    if snx >= 2usize && sny >= 2usize && snz >= 2usize && sdf_h > 1.0e-7_f32 {
        let inv_h = 1.0_f32 / sdf_h;
        let max_x = (snx - 1usize) as f32;
        let max_y = (sny - 1usize) as f32;
        let max_z = (snz - 1usize) as f32;
        let ux = (xlx - sdf_ox) * inv_h;
        let uy = (xly - sdf_oy) * inv_h;
        let uz = (xlz - sdf_oz) * inv_h;
        let cx = ux.clamp(0.0_f32, max_x);
        let cy = uy.clamp(0.0_f32, max_y);
        let cz = uz.clamp(0.0_f32, max_z);

        let dx = xlx - (sdf_ox + cx * sdf_h);
        let dy = xly - (sdf_oy + cy * sdf_h);
        let dz = xlz - (sdf_oz + cz * sdf_h);
        let dn = (dx * dx + dy * dy + dz * dz).sqrt();
        let phi_c = sample_mesh_sdf_cube(sdf_data, sdf_off, snx, sny, snz, cx, cy, cz);

        if dn > 1.0e-6_f32 {
            phi = phi_c + dn;
            let inv_d = 1.0_f32 / dn;
            nx = dx * inv_d;
            ny = dy * inv_d;
            nz = dz * inv_d;
        } else {
            phi = phi_c;
            let du = 0.5_f32;
            let uxp = (cx + du).min(max_x);
            let uxm = (cx - du).max(0.0_f32);
            let uyp = (cy + du).min(max_y);
            let uym = (cy - du).max(0.0_f32);
            let uzp = (cz + du).min(max_z);
            let uzm = (cz - du).max(0.0_f32);

            let gx = (sample_mesh_sdf_cube(sdf_data, sdf_off, snx, sny, snz, uxp, cy, cz)
                - sample_mesh_sdf_cube(sdf_data, sdf_off, snx, sny, snz, uxm, cy, cz))
                / ((uxp - uxm).max(1.0e-5_f32) * sdf_h);
            let gy = (sample_mesh_sdf_cube(sdf_data, sdf_off, snx, sny, snz, cx, uyp, cz)
                - sample_mesh_sdf_cube(sdf_data, sdf_off, snx, sny, snz, cx, uym, cz))
                / ((uyp - uym).max(1.0e-5_f32) * sdf_h);
            let gz = (sample_mesh_sdf_cube(sdf_data, sdf_off, snx, sny, snz, cx, cy, uzp)
                - sample_mesh_sdf_cube(sdf_data, sdf_off, snx, sny, snz, cx, cy, uzm))
                / ((uzp - uzm).max(1.0e-5_f32) * sdf_h);

            let gn = (gx * gx + gy * gy + gz * gz).sqrt();
            if gn > 1.0e-7_f32 {
                let inv_g = 1.0_f32 / gn;
                nx = gx * inv_g;
                ny = gy * inv_g;
                nz = gz * inv_g;
            }
        }
    }
    (phi, nx, ny, nz)
}

#[cube]
fn jacobi_pair_cube(s: &mut Array<f32>, v: &mut Array<f32>, p: usize, q: usize) {
    let app = s[p * 3usize + p];
    let aqq = s[q * 3usize + q];
    let apq = s[p * 3usize + q];
    if apq.abs() > 1.0e-7_f32 * (app.abs() + aqq.abs() + 1.0_f32) {
        let d = app - aqq;
        let g = 2.0_f32 * apq;
        let r = (d * d + g * g).sqrt();
        let sgn_d = if d >= 0.0_f32 { 1.0_f32 } else { -1.0_f32 };
        let c = (0.5_f32 * (1.0_f32 + d.abs() / r)).sqrt();
        let sn = (sgn_d * g) / (2.0_f32 * r * c);

        for row in 0usize..3usize {
            let rp = row * 3usize + p;
            let rq = row * 3usize + q;
            let sp = c * s[rp] + sn * s[rq];
            let sq = -sn * s[rp] + c * s[rq];
            s[rp] = sp;
            s[rq] = sq;
        }
        for col in 0usize..3usize {
            let pc = p * 3usize + col;
            let qc = q * 3usize + col;
            let sp = c * s[pc] + sn * s[qc];
            let sq = -sn * s[pc] + c * s[qc];
            s[pc] = sp;
            s[qc] = sq;
        }
        s[p * 3usize + q] = 0.0_f32;
        s[q * 3usize + p] = 0.0_f32;

        for row in 0usize..3usize {
            let rp = row * 3usize + p;
            let rq = row * 3usize + q;
            let vp = c * v[rp] + sn * v[rq];
            let vq = -sn * v[rp] + c * v[rq];
            v[rp] = vp;
            v[rq] = vq;
        }
    }
}

#[cube]
fn sort_col_pair_cube(b: &mut Array<f32>, v: &mut Array<f32>, n2: &mut Array<f32>, i: usize, j: usize) {
    if n2[i] < n2[j] {
        let tn = n2[i];
        n2[i] = n2[j];
        n2[j] = tn;
        for row in 0usize..3usize {
            let ri = row * 3usize + i;
            let rj = row * 3usize + j;
            let r2 = row * 3usize + 2usize;
            let tb = b[ri];
            b[ri] = b[rj];
            b[rj] = tb;
            let tv = v[ri];
            v[ri] = v[rj];
            v[rj] = tv;
            b[r2] = -b[r2];
            v[r2] = -v[r2];
        }
    }
}

/// Branch-safe 3x3 signed SVD on GPU (`F = U * diag(sig) * V^T`, `det(U) = det(V) = +1`).
#[cube]
fn svd3_cube(f: &Array<f32>, u_out: &mut Array<f32>, sig_out: &mut Array<f32>, v_out: &mut Array<f32>) {
    let mut s = Array::<f32>::new(9usize);
    for i in 0usize..3usize {
        for j in 0usize..3usize {
            s[i * 3usize + j] = f[i] * f[j] + f[3usize + i] * f[3usize + j] + f[6usize + i] * f[6usize + j];
            v_out[i * 3usize + j] = if i == j { 1.0_f32 } else { 0.0_f32 };
        }
    }

    for _sweep in 0usize..6usize {
        jacobi_pair_cube(&mut s, v_out, 0usize, 1usize);
        jacobi_pair_cube(&mut s, v_out, 0usize, 2usize);
        jacobi_pair_cube(&mut s, v_out, 1usize, 2usize);
    }

    let mut b = Array::<f32>::new(9usize);
    for i in 0usize..3usize {
        for j in 0usize..3usize {
            b[i * 3usize + j] = f[i * 3usize] * v_out[j]
                + f[i * 3usize + 1usize] * v_out[3usize + j]
                + f[i * 3usize + 2usize] * v_out[6usize + j];
        }
    }

    let det_v = v_out[0usize] * (v_out[4usize] * v_out[8usize] - v_out[5usize] * v_out[7usize])
        - v_out[1usize] * (v_out[3usize] * v_out[8usize] - v_out[5usize] * v_out[6usize])
        + v_out[2usize] * (v_out[3usize] * v_out[7usize] - v_out[4usize] * v_out[6usize]);
    if det_v < 0.0_f32 {
        for row in 0usize..3usize {
            let r2 = row * 3usize + 2usize;
            v_out[r2] = -v_out[r2];
            b[r2] = -b[r2];
        }
    }

    let mut n2 = Array::<f32>::new(3usize);
    for k in 0usize..3usize {
        let c0 = b[k];
        let c1 = b[3usize + k];
        let c2 = b[6usize + k];
        n2[k] = c0 * c0 + c1 * c1 + c2 * c2;
    }
    sort_col_pair_cube(&mut b, v_out, &mut n2, 0usize, 1usize);
    sort_col_pair_cube(&mut b, v_out, &mut n2, 0usize, 2usize);
    sort_col_pair_cube(&mut b, v_out, &mut n2, 1usize, 2usize);

    let n0 = (b[0usize] * b[0usize] + b[3usize] * b[3usize] + b[6usize] * b[6usize]).sqrt();
    let mut u0x = 1.0_f32;
    let mut u0y = 0.0_f32;
    let mut u0z = 0.0_f32;
    if n0 > 1.0e-7_f32 {
        let inv0 = 1.0_f32 / n0;
        u0x = b[0usize] * inv0;
        u0y = b[3usize] * inv0;
        u0z = b[6usize] * inv0;
    }

    let dot01 = u0x * b[1usize] + u0y * b[4usize] + u0z * b[7usize];
    let b1x = b[1usize] - dot01 * u0x;
    let b1y = b[4usize] - dot01 * u0y;
    let b1z = b[7usize] - dot01 * u0z;
    let n1 = (b1x * b1x + b1y * b1y + b1z * b1z).sqrt();
    let mut u1x = 0.0_f32;
    let mut u1y = 1.0_f32;
    let mut u1z = 0.0_f32;
    if n1 > 1.0e-7_f32 {
        let inv1 = 1.0_f32 / n1;
        u1x = b1x * inv1;
        u1y = b1y * inv1;
        u1z = b1z * inv1;
    } else {
        let mut ex = 0.0_f32;
        let mut ey = 0.0_f32;
        let mut ez = 0.0_f32;
        let ax = u0x.abs();
        let ay = u0y.abs();
        let az = u0z.abs();
        if ax <= ay && ax <= az {
            ex = 1.0_f32;
        } else if ay <= az {
            ey = 1.0_f32;
        } else {
            ez = 1.0_f32;
        }
        let cx = u0y * ez - u0z * ey;
        let cy = u0z * ex - u0x * ez;
        let cz = u0x * ey - u0y * ex;
        let cn = (cx * cx + cy * cy + cz * cz).sqrt().max(1.0e-12_f32);
        let invc = 1.0_f32 / cn;
        u1x = cx * invc;
        u1y = cy * invc;
        u1z = cz * invc;
    }

    let u2x = u0y * u1z - u0z * u1y;
    let u2y = u0z * u1x - u0x * u1z;
    let u2z = u0x * u1y - u0y * u1x;

    u_out[0usize] = u0x;
    u_out[3usize] = u0y;
    u_out[6usize] = u0z;
    u_out[1usize] = u1x;
    u_out[4usize] = u1y;
    u_out[7usize] = u1z;
    u_out[2usize] = u2x;
    u_out[5usize] = u2y;
    u_out[8usize] = u2z;

    for k in 0usize..3usize {
        sig_out[k] = u_out[k] * b[k] + u_out[3usize + k] * b[3usize + k] + u_out[6usize + k] * b[6usize + k];
    }
}

#[cube]
fn compute_tau_cube(
    f_arr: &Array<f32>,
    c_arr: &Array<f32>,
    jpp: f32,
    mu0: f32,
    lam0: f32,
    bulk: f32,
    viscosity: f32,
    tau_out: &mut Array<f32>,
    #[comptime] mat_code: u32,
) {
    if comptime!(mat_code == MAT_SOFT_SOLID) {
        let det = f_arr[0usize] * (f_arr[4usize] * f_arr[8usize] - f_arr[5usize] * f_arr[7usize])
            - f_arr[1usize] * (f_arr[3usize] * f_arr[8usize] - f_arr[5usize] * f_arr[6usize])
            + f_arr[2usize] * (f_arr[3usize] * f_arr[7usize] - f_arr[4usize] * f_arr[6usize]);
        let j = det.max(0.05_f32);
        let lnj = lam0 * j.ln();
        for i in 0usize..3usize {
            for k in 0usize..3usize {
                let fft = f_arr[i * 3usize] * f_arr[k * 3usize]
                    + f_arr[i * 3usize + 1usize] * f_arr[k * 3usize + 1usize]
                    + f_arr[i * 3usize + 2usize] * f_arr[k * 3usize + 2usize];
                let delta = if i == k { 1.0_f32 } else { 0.0_f32 };
                tau_out[i * 3usize + k] = mu0 * (fft - delta) + lnj * delta;
            }
        }
    } else {
        // Viscous: Tait EOS + Newtonian deviatoric viscous stress
        let jp = jpp.max(0.1_f32);
        let jp2 = jp * jp;
        let jp4 = jp2 * jp2;
        let inv_jp7 = 1.0_f32 / (jp4 * jp2 * jp);
        let press = ((bulk / 7.0_f32) * (inv_jp7 - 1.0_f32)).max(0.0_f32);
        let tr_d = c_arr[0usize] + c_arr[4usize] + c_arr[8usize];
        for i in 0usize..3usize {
            for k in 0usize..3usize {
                let d_ik = 0.5_f32 * (c_arr[i * 3usize + k] + c_arr[k * 3usize + i]);
                let delta = if i == k { 1.0_f32 } else { 0.0_f32 };
                tau_out[i * 3usize + k] =
                    (-press * jp) * delta + 2.0_f32 * viscosity * jp * (d_ik - (tr_d / 3.0_f32) * delta);
            }
        }
    }
}

#[cube(launch_unchecked)]
pub fn mpm_clear_f32_kernel(buf: &mut [f32], len: u32) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_256) + UNIT_POS;
    if idx >= len {
        terminate!();
    }
    buf[idx as usize] = 0.0_f32;
}

#[cube(launch_unchecked)]
pub fn mpm_clear_u32_kernel(buf: &mut [u32], len: u32) {
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_256) + UNIT_POS;
    if idx >= len {
        terminate!();
    }
    buf[idx as usize] = 0u32;
}

#[cube(launch_unchecked)]
pub fn mpm_p2g_native_kernel(
    p_xv: &[f32],
    p_c: &[f32],
    p_ftau: &[f32],
    p_mjp: &[f32],
    grid: &[Atomic<f32>],
    np: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    dt: f32,
    dx: f32,
    inv_dx: f32,
    ox: f32,
    oy: f32,
    oz: f32,
    vol0: f32,
    mu0: f32,
    lam0: f32,
    bulk: f32,
    viscosity: f32,
    #[comptime] mat_code: u32,
) {
    let p_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_128) + UNIT_POS;
    let active = p_u32 < np;
    let up = UNIT_POS as usize;
    let np_u = np as usize;
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let nz_i = nz as i32;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_nodes = (nx as usize) * ny_u * nz_u;

    let mut mp = 0.0_f32;
    let mut mvx = 0.0_f32;
    let mut mvy = 0.0_f32;
    let mut mvz = 0.0_f32;
    let mut upx = 0.0_f32;
    let mut upy = 0.0_f32;
    let mut upz = 0.0_f32;
    let mut bx = 0_i32;
    let mut by = 0_i32;
    let mut bz = 0_i32;
    let mut q = Array::<f32>::new(9usize);
    let mut wx = Array::<f32>::new(3usize);
    let mut wy = Array::<f32>::new(3usize);
    let mut wz = Array::<f32>::new(3usize);
    let inv_key = P2G_INVALID_KEY;
    let mut key = 0xFFFF_FFFF_u32;

    if active {
        let p = p_u32 as usize;
        let px = p_xv[p];
        let py = p_xv[np_u + p];
        let pz = p_xv[2usize * np_u + p];
        let vx = p_xv[3usize * np_u + p];
        let vy = p_xv[4usize * np_u + p];
        let vz = p_xv[5usize * np_u + p];
        mp = p_mjp[p];
        let mut jpp = 1.0_f32;
        if comptime!(mat_code == MAT_VISCOUS) {
            jpp = p_mjp[np_u + p];
        }

        let mut c_arr = Array::<f32>::new(9usize);
        for m in 0usize..9usize {
            c_arr[m] = p_c[m * np_u + p];
        }

        let mut tau = Array::<f32>::new(9usize);
        if comptime!(mat_code == MAT_SAND || mat_code == MAT_SNOW) {
            let t00 = p_ftau[9usize * np_u + p];
            let t11 = p_ftau[10usize * np_u + p];
            let t22 = p_ftau[11usize * np_u + p];
            let t01 = p_ftau[12usize * np_u + p];
            let t02 = p_ftau[13usize * np_u + p];
            let t12 = p_ftau[14usize * np_u + p];
            tau[0usize] = t00;
            tau[1usize] = t01;
            tau[2usize] = t02;
            tau[3usize] = t01;
            tau[4usize] = t11;
            tau[5usize] = t12;
            tau[6usize] = t02;
            tau[7usize] = t12;
            tau[8usize] = t22;
        } else {
            let mut f_arr = Array::<f32>::new(9usize);
            for m in 0usize..9usize {
                f_arr[m] = p_ftau[m * np_u + p];
            }
            compute_tau_cube(&f_arr, &c_arr, jpp, mu0, lam0, bulk, viscosity, &mut tau, mat_code);
        }

        let stress_scale = 4.0_f32 * dt * inv_dx * inv_dx * vol0;
        for m in 0usize..9usize {
            q[m] = mp * c_arr[m] - stress_scale * tau[m];
        }
        mvx = mp * vx;
        mvy = mp * vy;
        mvz = mp * vz;

        upx = (px - ox) * inv_dx;
        upy = (py - oy) * inv_dx;
        upz = (pz - oz) * inv_dx;
        bx = (upx - 0.5_f32).floor() as i32;
        by = (upy - 0.5_f32).floor() as i32;
        bz = (upz - 0.5_f32).floor() as i32;

        let fx = upx - (bx as f32);
        let fy = upy - (by as f32);
        let fz = upz - (bz as f32);
        wx[0usize] = 0.5_f32 * (1.5_f32 - fx) * (1.5_f32 - fx);
        wx[1usize] = 0.75_f32 - (fx - 1.0_f32) * (fx - 1.0_f32);
        wx[2usize] = 0.5_f32 * (fx - 0.5_f32) * (fx - 0.5_f32);
        wy[0usize] = 0.5_f32 * (1.5_f32 - fy) * (1.5_f32 - fy);
        wy[1usize] = 0.75_f32 - (fy - 1.0_f32) * (fy - 1.0_f32);
        wy[2usize] = 0.5_f32 * (fy - 0.5_f32) * (fy - 0.5_f32);
        wz[0usize] = 0.5_f32 * (1.5_f32 - fz) * (1.5_f32 - fz);
        wz[1usize] = 0.75_f32 - (fz - 1.0_f32) * (fz - 1.0_f32);
        wz[2usize] = 0.5_f32 * (fz - 0.5_f32) * (fz - 0.5_f32);

        if bx >= 0_i32 && bx + 2_i32 < nx_i && by >= 0_i32 && by + 2_i32 < ny_i && bz >= 0_i32 && bz + 2_i32 < nz_i {
            key = ((bx as u32) * ny + (by as u32)) * nz + (bz as u32);
        }
    }

    // Workgroup-coalesced same-cell + overlapping z-pencil pre-accumulation in shared memory:
    // merges identical-cell runs and consecutive (bx, by, bz..bz+2) stencil overlaps before
    // issuing global grid atomics (reducing global atomic traffic by ~4-5.6x for coherent blocks).
    let mut sh_key = Shared::<[u32]>::new_slice(129usize);
    let mut sh_f = Shared::<[f32]>::new_slice(1536usize);
    let mut sh_carry = Shared::<[f32]>::new_slice(1024usize);

    sh_key[up] = key;
    if up == 0usize {
        sh_key[128usize] = 0u32;
    }
    sync_cube();

    let valid_key = key != inv_key;
    let same_prev = valid_key && up > 0usize && sh_key[up - 1usize] == key;
    let adj_prev = valid_key && up > 0usize && key >= 1u32 && sh_key[up - 1usize] == key - 1u32;
    if same_prev || adj_prev {
        sh_key[128usize] = 1u32;
    }
    sync_cube();

    if sh_key[128usize] == 0u32 {
        if active {
            for i in 0usize..3usize {
                let ix = bx + (i as i32);
                if ix >= 0_i32 && ix < nx_i {
                    let dpx = ((ix as f32) - upx) * dx;
                    let bx0 = mvx + q[0usize] * dpx;
                    let bx1 = mvy + q[3usize] * dpx;
                    let bx2 = mvz + q[6usize] * dpx;
                    for j in 0usize..3usize {
                        let iy = by + (j as i32);
                        if iy >= 0_i32 && iy < ny_i {
                            let dpy = ((iy as f32) - upy) * dx;
                            let wij = wx[i] * wy[j];
                            let bxy0 = bx0 + q[1usize] * dpy;
                            let bxy1 = bx1 + q[4usize] * dpy;
                            let bxy2 = bx2 + q[7usize] * dpy;
                            let base_n = ((ix as usize) * ny_u + (iy as usize)) * nz_u;
                            for k in 0usize..3usize {
                                let iz = bz + (k as i32);
                                if iz >= 0_i32 && iz < nz_i {
                                    let dpz = ((iz as f32) - upz) * dx;
                                    let w = wij * wz[k];
                                    let nidx = base_n + (iz as usize);
                                    let px_c = w * (bxy0 + q[2usize] * dpz);
                                    let py_c = w * (bxy1 + q[5usize] * dpz);
                                    let pz_c = w * (bxy2 + q[8usize] * dpz);
                                    grid[nidx].fetch_add(w * mp);
                                    grid[n_nodes + nidx].fetch_add(px_c);
                                    grid[2usize * n_nodes + nidx].fetch_add(py_c);
                                    grid[3usize * n_nodes + nidx].fetch_add(pz_c);
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        let is_head = valid_key && !same_prev;
        let mut run_end = up + 1usize;
        let mut has_prev = false;
        let mut prev_head = 0usize;
        let mut has_prev2 = false;
        let mut prev2_head = 0usize;
        let mut has_next = false;

        if is_head {
            while run_end < 128usize && sh_key[run_end] == key {
                run_end += 1usize;
            }
            if up > 0usize && key >= 1u32 && sh_key[up - 1usize] == key - 1u32 {
                has_prev = true;
                let mut p1 = up - 1usize;
                while p1 > 0usize && sh_key[p1 - 1usize] == key - 1u32 {
                    p1 -= 1usize;
                }
                prev_head = p1;
                if p1 > 0usize && key >= 2u32 && sh_key[p1 - 1usize] == key - 2u32 {
                    has_prev2 = true;
                    let mut p2 = p1 - 1usize;
                    while p2 > 0usize && sh_key[p2 - 1usize] == key - 2u32 {
                        p2 -= 1usize;
                    }
                    prev2_head = p2;
                }
            }
            if run_end < 128usize && sh_key[run_end] == key + 1u32 {
                has_next = true;
            }
        }

        let bz_f = bz as f32;
        let dpz0 = (bz_f - upz) * dx;
        let dpz1 = (bz_f + 1.0_f32 - upz) * dx;
        let dpz2 = (bz_f + 2.0_f32 - upz) * dx;

        for i in 0usize..3usize {
            let dpx = (((bx + (i as i32)) as f32) - upx) * dx;
            let bx0 = mvx + q[0usize] * dpx;
            let bx1 = mvy + q[3usize] * dpx;
            let bx2 = mvz + q[6usize] * dpx;
            for j in 0usize..3usize {
                if valid_key {
                    let dpy = (((by + (j as i32)) as f32) - upy) * dx;
                    let wij = wx[i] * wy[j];
                    let bxy0 = bx0 + q[1usize] * dpy;
                    let bxy1 = bx1 + q[4usize] * dpy;
                    let bxy2 = bx2 + q[7usize] * dpy;

                    let w0 = wij * wz[0usize];
                    sh_f[up] = w0 * mp;
                    sh_f[128usize + up] = w0 * (bxy0 + q[2usize] * dpz0);
                    sh_f[256usize + up] = w0 * (bxy1 + q[5usize] * dpz0);
                    sh_f[384usize + up] = w0 * (bxy2 + q[8usize] * dpz0);

                    let w1 = wij * wz[1usize];
                    sh_f[512usize + up] = w1 * mp;
                    sh_f[640usize + up] = w1 * (bxy0 + q[2usize] * dpz1);
                    sh_f[768usize + up] = w1 * (bxy1 + q[5usize] * dpz1);
                    sh_f[896usize + up] = w1 * (bxy2 + q[8usize] * dpz1);

                    let w2 = wij * wz[2usize];
                    sh_f[1024usize + up] = w2 * mp;
                    sh_f[1152usize + up] = w2 * (bxy0 + q[2usize] * dpz2);
                    sh_f[1280usize + up] = w2 * (bxy1 + q[5usize] * dpz2);
                    sh_f[1408usize + up] = w2 * (bxy2 + q[8usize] * dpz2);
                }
                sync_cube();

                let mut m0 = 0.0_f32;
                let mut px0 = 0.0_f32;
                let mut py0 = 0.0_f32;
                let mut pz0 = 0.0_f32;
                let mut m1 = 0.0_f32;
                let mut px1 = 0.0_f32;
                let mut py1 = 0.0_f32;
                let mut pz1 = 0.0_f32;
                let mut m2 = 0.0_f32;
                let mut px2 = 0.0_f32;
                let mut py2 = 0.0_f32;
                let mut pz2 = 0.0_f32;

                if is_head {
                    let mut t = up;
                    while t < run_end {
                        m0 += sh_f[t];
                        px0 += sh_f[128usize + t];
                        py0 += sh_f[256usize + t];
                        pz0 += sh_f[384usize + t];
                        m1 += sh_f[512usize + t];
                        px1 += sh_f[640usize + t];
                        py1 += sh_f[768usize + t];
                        pz1 += sh_f[896usize + t];
                        m2 += sh_f[1024usize + t];
                        px2 += sh_f[1152usize + t];
                        py2 += sh_f[1280usize + t];
                        pz2 += sh_f[1408usize + t];
                        t += 1usize;
                    }
                    sh_carry[up] = m1;
                    sh_carry[128usize + up] = px1;
                    sh_carry[256usize + up] = py1;
                    sh_carry[384usize + up] = pz1;
                    sh_carry[512usize + up] = m2;
                    sh_carry[640usize + up] = px2;
                    sh_carry[768usize + up] = py2;
                    sh_carry[896usize + up] = pz2;
                }
                sync_cube();

                if is_head {
                    let nidx0 = (key as usize) + (i * ny_u + j) * nz_u;
                    if has_prev {
                        m0 += sh_carry[prev_head];
                        px0 += sh_carry[128usize + prev_head];
                        py0 += sh_carry[256usize + prev_head];
                        pz0 += sh_carry[384usize + prev_head];
                    }
                    if has_prev2 {
                        m0 += sh_carry[512usize + prev2_head];
                        px0 += sh_carry[640usize + prev2_head];
                        py0 += sh_carry[768usize + prev2_head];
                        pz0 += sh_carry[896usize + prev2_head];
                    }
                    grid[nidx0].fetch_add(m0);
                    grid[n_nodes + nidx0].fetch_add(px0);
                    grid[2usize * n_nodes + nidx0].fetch_add(py0);
                    grid[3usize * n_nodes + nidx0].fetch_add(pz0);

                    if !has_next {
                        if has_prev {
                            m1 += sh_carry[512usize + prev_head];
                            px1 += sh_carry[640usize + prev_head];
                            py1 += sh_carry[768usize + prev_head];
                            pz1 += sh_carry[896usize + prev_head];
                        }
                        let nidx1 = nidx0 + 1usize;
                        grid[nidx1].fetch_add(m1);
                        grid[n_nodes + nidx1].fetch_add(px1);
                        grid[2usize * n_nodes + nidx1].fetch_add(py1);
                        grid[3usize * n_nodes + nidx1].fetch_add(pz1);

                        let nidx2 = nidx0 + 2usize;
                        grid[nidx2].fetch_add(m2);
                        grid[n_nodes + nidx2].fetch_add(px2);
                        grid[2usize * n_nodes + nidx2].fetch_add(py2);
                        grid[3usize * n_nodes + nidx2].fetch_add(pz2);
                    }
                }
            }
        }

        if active && !valid_key {
            for i in 0usize..3usize {
                let ix = bx + (i as i32);
                if ix >= 0_i32 && ix < nx_i {
                    let dpx = ((ix as f32) - upx) * dx;
                    let bx0 = mvx + q[0usize] * dpx;
                    let bx1 = mvy + q[3usize] * dpx;
                    let bx2 = mvz + q[6usize] * dpx;
                    for j in 0usize..3usize {
                        let iy = by + (j as i32);
                        if iy >= 0_i32 && iy < ny_i {
                            let dpy = ((iy as f32) - upy) * dx;
                            let wij = wx[i] * wy[j];
                            let bxy0 = bx0 + q[1usize] * dpy;
                            let bxy1 = bx1 + q[4usize] * dpy;
                            let bxy2 = bx2 + q[7usize] * dpy;
                            let base_n = ((ix as usize) * ny_u + (iy as usize)) * nz_u;
                            for k in 0usize..3usize {
                                let iz = bz + (k as i32);
                                if iz >= 0_i32 && iz < nz_i {
                                    let dpz = ((iz as f32) - upz) * dx;
                                    let w = wij * wz[k];
                                    let nidx = base_n + (iz as usize);
                                    let px_c = w * (bxy0 + q[2usize] * dpz);
                                    let py_c = w * (bxy1 + q[5usize] * dpz);
                                    let pz_c = w * (bxy2 + q[8usize] * dpz);
                                    grid[nidx].fetch_add(w * mp);
                                    grid[n_nodes + nidx].fetch_add(px_c);
                                    grid[2usize * n_nodes + nidx].fetch_add(py_c);
                                    grid[3usize * n_nodes + nidx].fetch_add(pz_c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cube(launch_unchecked)]
pub fn mpm_p2g_cas_kernel(
    p_xv: &[f32],
    p_c: &[f32],
    p_ftau: &[f32],
    p_mjp: &[f32],
    grid: &[Atomic<u32>],
    np: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    dt: f32,
    dx: f32,
    inv_dx: f32,
    ox: f32,
    oy: f32,
    oz: f32,
    vol0: f32,
    mu0: f32,
    lam0: f32,
    bulk: f32,
    viscosity: f32,
    #[comptime] mat_code: u32,
) {
    let p_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_128) + UNIT_POS;
    let active = p_u32 < np;
    let up = UNIT_POS as usize;
    let np_u = np as usize;
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let nz_i = nz as i32;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_nodes = (nx as usize) * ny_u * nz_u;

    let mut mp = 0.0_f32;
    let mut mvx = 0.0_f32;
    let mut mvy = 0.0_f32;
    let mut mvz = 0.0_f32;
    let mut upx = 0.0_f32;
    let mut upy = 0.0_f32;
    let mut upz = 0.0_f32;
    let mut bx = 0_i32;
    let mut by = 0_i32;
    let mut bz = 0_i32;
    let mut q = Array::<f32>::new(9usize);
    let mut wx = Array::<f32>::new(3usize);
    let mut wy = Array::<f32>::new(3usize);
    let mut wz = Array::<f32>::new(3usize);
    let inv_key = P2G_INVALID_KEY;
    let mut key = 0xFFFF_FFFF_u32;

    if active {
        let p = p_u32 as usize;
        let px = p_xv[p];
        let py = p_xv[np_u + p];
        let pz = p_xv[2usize * np_u + p];
        let vx = p_xv[3usize * np_u + p];
        let vy = p_xv[4usize * np_u + p];
        let vz = p_xv[5usize * np_u + p];
        mp = p_mjp[p];
        let mut jpp = 1.0_f32;
        if comptime!(mat_code == MAT_VISCOUS) {
            jpp = p_mjp[np_u + p];
        }

        let mut c_arr = Array::<f32>::new(9usize);
        for m in 0usize..9usize {
            c_arr[m] = p_c[m * np_u + p];
        }

        let mut tau = Array::<f32>::new(9usize);
        if comptime!(mat_code == MAT_SAND || mat_code == MAT_SNOW) {
            let t00 = p_ftau[9usize * np_u + p];
            let t11 = p_ftau[10usize * np_u + p];
            let t22 = p_ftau[11usize * np_u + p];
            let t01 = p_ftau[12usize * np_u + p];
            let t02 = p_ftau[13usize * np_u + p];
            let t12 = p_ftau[14usize * np_u + p];
            tau[0usize] = t00;
            tau[1usize] = t01;
            tau[2usize] = t02;
            tau[3usize] = t01;
            tau[4usize] = t11;
            tau[5usize] = t12;
            tau[6usize] = t02;
            tau[7usize] = t12;
            tau[8usize] = t22;
        } else {
            let mut f_arr = Array::<f32>::new(9usize);
            for m in 0usize..9usize {
                f_arr[m] = p_ftau[m * np_u + p];
            }
            compute_tau_cube(&f_arr, &c_arr, jpp, mu0, lam0, bulk, viscosity, &mut tau, mat_code);
        }

        let stress_scale = 4.0_f32 * dt * inv_dx * inv_dx * vol0;
        for m in 0usize..9usize {
            q[m] = mp * c_arr[m] - stress_scale * tau[m];
        }
        mvx = mp * vx;
        mvy = mp * vy;
        mvz = mp * vz;

        upx = (px - ox) * inv_dx;
        upy = (py - oy) * inv_dx;
        upz = (pz - oz) * inv_dx;
        bx = (upx - 0.5_f32).floor() as i32;
        by = (upy - 0.5_f32).floor() as i32;
        bz = (upz - 0.5_f32).floor() as i32;

        let fx = upx - (bx as f32);
        let fy = upy - (by as f32);
        let fz = upz - (bz as f32);
        wx[0usize] = 0.5_f32 * (1.5_f32 - fx) * (1.5_f32 - fx);
        wx[1usize] = 0.75_f32 - (fx - 1.0_f32) * (fx - 1.0_f32);
        wx[2usize] = 0.5_f32 * (fx - 0.5_f32) * (fx - 0.5_f32);
        wy[0usize] = 0.5_f32 * (1.5_f32 - fy) * (1.5_f32 - fy);
        wy[1usize] = 0.75_f32 - (fy - 1.0_f32) * (fy - 1.0_f32);
        wy[2usize] = 0.5_f32 * (fy - 0.5_f32) * (fy - 0.5_f32);
        wz[0usize] = 0.5_f32 * (1.5_f32 - fz) * (1.5_f32 - fz);
        wz[1usize] = 0.75_f32 - (fz - 1.0_f32) * (fz - 1.0_f32);
        wz[2usize] = 0.5_f32 * (fz - 0.5_f32) * (fz - 0.5_f32);

        if bx >= 0_i32 && bx + 2_i32 < nx_i && by >= 0_i32 && by + 2_i32 < ny_i && bz >= 0_i32 && bz + 2_i32 < nz_i {
            key = ((bx as u32) * ny + (by as u32)) * nz + (bz as u32);
        }
    }

    // Workgroup-coalesced same-cell + overlapping z-pencil pre-accumulation in shared memory:
    // eliminates warp-internal CAS retries on identical and z-adjacent cells before global CAS.
    let mut sh_key = Shared::<[u32]>::new_slice(129usize);
    let mut sh_f = Shared::<[f32]>::new_slice(1536usize);
    let mut sh_carry = Shared::<[f32]>::new_slice(1024usize);

    sh_key[up] = key;
    if up == 0usize {
        sh_key[128usize] = 0u32;
    }
    sync_cube();

    let valid_key = key != inv_key;
    let same_prev = valid_key && up > 0usize && sh_key[up - 1usize] == key;
    let adj_prev = valid_key && up > 0usize && key >= 1u32 && sh_key[up - 1usize] == key - 1u32;
    if same_prev || adj_prev {
        sh_key[128usize] = 1u32;
    }
    sync_cube();

    if sh_key[128usize] == 0u32 {
        if active {
            for i in 0usize..3usize {
                let ix = bx + (i as i32);
                if ix >= 0_i32 && ix < nx_i {
                    let dpx = ((ix as f32) - upx) * dx;
                    let bx0 = mvx + q[0usize] * dpx;
                    let bx1 = mvy + q[3usize] * dpx;
                    let bx2 = mvz + q[6usize] * dpx;
                    for j in 0usize..3usize {
                        let iy = by + (j as i32);
                        if iy >= 0_i32 && iy < ny_i {
                            let dpy = ((iy as f32) - upy) * dx;
                            let wij = wx[i] * wy[j];
                            let bxy0 = bx0 + q[1usize] * dpy;
                            let bxy1 = bx1 + q[4usize] * dpy;
                            let bxy2 = bx2 + q[7usize] * dpy;
                            let base_n = ((ix as usize) * ny_u + (iy as usize)) * nz_u;
                            for k in 0usize..3usize {
                                let iz = bz + (k as i32);
                                if iz >= 0_i32 && iz < nz_i {
                                    let dpz = ((iz as f32) - upz) * dx;
                                    let w = wij * wz[k];
                                    let nidx = base_n + (iz as usize);
                                    let px_c = w * (bxy0 + q[2usize] * dpz);
                                    let py_c = w * (bxy1 + q[5usize] * dpz);
                                    let pz_c = w * (bxy2 + q[8usize] * dpz);
                                    atomic_add_f32_cas(grid, nidx, w * mp);
                                    atomic_add_f32_cas(grid, n_nodes + nidx, px_c);
                                    atomic_add_f32_cas(grid, 2usize * n_nodes + nidx, py_c);
                                    atomic_add_f32_cas(grid, 3usize * n_nodes + nidx, pz_c);
                                }
                            }
                        }
                    }
                }
            }
        }
    } else {
        let is_head = valid_key && !same_prev;
        let mut run_end = up + 1usize;
        let mut has_prev = false;
        let mut prev_head = 0usize;
        let mut has_prev2 = false;
        let mut prev2_head = 0usize;
        let mut has_next = false;

        if is_head {
            while run_end < 128usize && sh_key[run_end] == key {
                run_end += 1usize;
            }
            if up > 0usize && key >= 1u32 && sh_key[up - 1usize] == key - 1u32 {
                has_prev = true;
                let mut p1 = up - 1usize;
                while p1 > 0usize && sh_key[p1 - 1usize] == key - 1u32 {
                    p1 -= 1usize;
                }
                prev_head = p1;
                if p1 > 0usize && key >= 2u32 && sh_key[p1 - 1usize] == key - 2u32 {
                    has_prev2 = true;
                    let mut p2 = p1 - 1usize;
                    while p2 > 0usize && sh_key[p2 - 1usize] == key - 2u32 {
                        p2 -= 1usize;
                    }
                    prev2_head = p2;
                }
            }
            if run_end < 128usize && sh_key[run_end] == key + 1u32 {
                has_next = true;
            }
        }

        let bz_f = bz as f32;
        let dpz0 = (bz_f - upz) * dx;
        let dpz1 = (bz_f + 1.0_f32 - upz) * dx;
        let dpz2 = (bz_f + 2.0_f32 - upz) * dx;

        for i in 0usize..3usize {
            let dpx = (((bx + (i as i32)) as f32) - upx) * dx;
            let bx0 = mvx + q[0usize] * dpx;
            let bx1 = mvy + q[3usize] * dpx;
            let bx2 = mvz + q[6usize] * dpx;
            for j in 0usize..3usize {
                if valid_key {
                    let dpy = (((by + (j as i32)) as f32) - upy) * dx;
                    let wij = wx[i] * wy[j];
                    let bxy0 = bx0 + q[1usize] * dpy;
                    let bxy1 = bx1 + q[4usize] * dpy;
                    let bxy2 = bx2 + q[7usize] * dpy;

                    let w0 = wij * wz[0usize];
                    sh_f[up] = w0 * mp;
                    sh_f[128usize + up] = w0 * (bxy0 + q[2usize] * dpz0);
                    sh_f[256usize + up] = w0 * (bxy1 + q[5usize] * dpz0);
                    sh_f[384usize + up] = w0 * (bxy2 + q[8usize] * dpz0);

                    let w1 = wij * wz[1usize];
                    sh_f[512usize + up] = w1 * mp;
                    sh_f[640usize + up] = w1 * (bxy0 + q[2usize] * dpz1);
                    sh_f[768usize + up] = w1 * (bxy1 + q[5usize] * dpz1);
                    sh_f[896usize + up] = w1 * (bxy2 + q[8usize] * dpz1);

                    let w2 = wij * wz[2usize];
                    sh_f[1024usize + up] = w2 * mp;
                    sh_f[1152usize + up] = w2 * (bxy0 + q[2usize] * dpz2);
                    sh_f[1280usize + up] = w2 * (bxy1 + q[5usize] * dpz2);
                    sh_f[1408usize + up] = w2 * (bxy2 + q[8usize] * dpz2);
                }
                sync_cube();

                let mut m0 = 0.0_f32;
                let mut px0 = 0.0_f32;
                let mut py0 = 0.0_f32;
                let mut pz0 = 0.0_f32;
                let mut m1 = 0.0_f32;
                let mut px1 = 0.0_f32;
                let mut py1 = 0.0_f32;
                let mut pz1 = 0.0_f32;
                let mut m2 = 0.0_f32;
                let mut px2 = 0.0_f32;
                let mut py2 = 0.0_f32;
                let mut pz2 = 0.0_f32;

                if is_head {
                    let mut t = up;
                    while t < run_end {
                        m0 += sh_f[t];
                        px0 += sh_f[128usize + t];
                        py0 += sh_f[256usize + t];
                        pz0 += sh_f[384usize + t];
                        m1 += sh_f[512usize + t];
                        px1 += sh_f[640usize + t];
                        py1 += sh_f[768usize + t];
                        pz1 += sh_f[896usize + t];
                        m2 += sh_f[1024usize + t];
                        px2 += sh_f[1152usize + t];
                        py2 += sh_f[1280usize + t];
                        pz2 += sh_f[1408usize + t];
                        t += 1usize;
                    }
                    sh_carry[up] = m1;
                    sh_carry[128usize + up] = px1;
                    sh_carry[256usize + up] = py1;
                    sh_carry[384usize + up] = pz1;
                    sh_carry[512usize + up] = m2;
                    sh_carry[640usize + up] = px2;
                    sh_carry[768usize + up] = py2;
                    sh_carry[896usize + up] = pz2;
                }
                sync_cube();

                if is_head {
                    let nidx0 = (key as usize) + (i * ny_u + j) * nz_u;
                    if has_prev {
                        m0 += sh_carry[prev_head];
                        px0 += sh_carry[128usize + prev_head];
                        py0 += sh_carry[256usize + prev_head];
                        pz0 += sh_carry[384usize + prev_head];
                    }
                    if has_prev2 {
                        m0 += sh_carry[512usize + prev2_head];
                        px0 += sh_carry[640usize + prev2_head];
                        py0 += sh_carry[768usize + prev2_head];
                        pz0 += sh_carry[896usize + prev2_head];
                    }
                    atomic_add_f32_cas(grid, nidx0, m0);
                    atomic_add_f32_cas(grid, n_nodes + nidx0, px0);
                    atomic_add_f32_cas(grid, 2usize * n_nodes + nidx0, py0);
                    atomic_add_f32_cas(grid, 3usize * n_nodes + nidx0, pz0);

                    if !has_next {
                        if has_prev {
                            m1 += sh_carry[512usize + prev_head];
                            px1 += sh_carry[640usize + prev_head];
                            py1 += sh_carry[768usize + prev_head];
                            pz1 += sh_carry[896usize + prev_head];
                        }
                        let nidx1 = nidx0 + 1usize;
                        atomic_add_f32_cas(grid, nidx1, m1);
                        atomic_add_f32_cas(grid, n_nodes + nidx1, px1);
                        atomic_add_f32_cas(grid, 2usize * n_nodes + nidx1, py1);
                        atomic_add_f32_cas(grid, 3usize * n_nodes + nidx1, pz1);

                        let nidx2 = nidx0 + 2usize;
                        atomic_add_f32_cas(grid, nidx2, m2);
                        atomic_add_f32_cas(grid, n_nodes + nidx2, px2);
                        atomic_add_f32_cas(grid, 2usize * n_nodes + nidx2, py2);
                        atomic_add_f32_cas(grid, 3usize * n_nodes + nidx2, pz2);
                    }
                }
            }
        }

        if active && !valid_key {
            for i in 0usize..3usize {
                let ix = bx + (i as i32);
                if ix >= 0_i32 && ix < nx_i {
                    let dpx = ((ix as f32) - upx) * dx;
                    let bx0 = mvx + q[0usize] * dpx;
                    let bx1 = mvy + q[3usize] * dpx;
                    let bx2 = mvz + q[6usize] * dpx;
                    for j in 0usize..3usize {
                        let iy = by + (j as i32);
                        if iy >= 0_i32 && iy < ny_i {
                            let dpy = ((iy as f32) - upy) * dx;
                            let wij = wx[i] * wy[j];
                            let bxy0 = bx0 + q[1usize] * dpy;
                            let bxy1 = bx1 + q[4usize] * dpy;
                            let bxy2 = bx2 + q[7usize] * dpy;
                            let base_n = ((ix as usize) * ny_u + (iy as usize)) * nz_u;
                            for k in 0usize..3usize {
                                let iz = bz + (k as i32);
                                if iz >= 0_i32 && iz < nz_i {
                                    let dpz = ((iz as f32) - upz) * dx;
                                    let w = wij * wz[k];
                                    let nidx = base_n + (iz as usize);
                                    let px_c = w * (bxy0 + q[2usize] * dpz);
                                    let py_c = w * (bxy1 + q[5usize] * dpz);
                                    let pz_c = w * (bxy2 + q[8usize] * dpz);
                                    atomic_add_f32_cas(grid, nidx, w * mp);
                                    atomic_add_f32_cas(grid, n_nodes + nidx, px_c);
                                    atomic_add_f32_cas(grid, 2usize * n_nodes + nidx, py_c);
                                    atomic_add_f32_cas(grid, 3usize * n_nodes + nidx, pz_c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cube]
fn apply_wall_bc_cube(
    ix: usize,
    iy: usize,
    iz: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    floor_mu: f32,
    side_mu: f32,
    floor_face: u32,
    vx_in: f32,
    vy_in: f32,
    vz_in: f32,
) -> (f32, f32, f32) {
    let mut vx = vx_in;
    let mut vy = vy_in;
    let mut vz = vz_in;

    // X walls: face 0 (-x, ix <= 3) and face 1 (+x, ix >= nx - 4).
    // Every node of the wall layer removes its inward normal velocity and applies Coulomb friction against its own
    // removed normal velocity, so the friction impulse is mu times the normal impulse of the wall.
    let mu_x_lo = if floor_face == 0u32 { floor_mu } else { side_mu };
    let mu_x_hi = if floor_face == 1u32 { floor_mu } else { side_mu };
    if ix <= 3usize {
        if vx < 0.0_f32 {
            let vn = vx;
            vx = 0.0_f32;
            if mu_x_lo > 0.0_f32 {
                let vt_n = (vy * vy + vz * vz).sqrt();
                if vt_n <= -mu_x_lo * vn || vt_n < 1.0e-7_f32 {
                    vy = 0.0_f32;
                    vz = 0.0_f32;
                } else {
                    let s = 1.0_f32 + mu_x_lo * vn / vt_n;
                    vy *= s;
                    vz *= s;
                }
            }
        }
    } else if ix >= nx - 4usize {
        if vx > 0.0_f32 {
            let vn = -vx;
            vx = 0.0_f32;
            if mu_x_hi > 0.0_f32 {
                let vt_n = (vy * vy + vz * vz).sqrt();
                if vt_n <= -mu_x_hi * vn || vt_n < 1.0e-7_f32 {
                    vy = 0.0_f32;
                    vz = 0.0_f32;
                } else {
                    let s = 1.0_f32 + mu_x_hi * vn / vt_n;
                    vy *= s;
                    vz *= s;
                }
            }
        }
    }

    // Y walls: face 2 (-y, iy <= 3) and face 3 (+y, iy >= ny - 4).
    let mu_y_lo = if floor_face == 2u32 { floor_mu } else { side_mu };
    let mu_y_hi = if floor_face == 3u32 { floor_mu } else { side_mu };
    if iy <= 3usize {
        if vy < 0.0_f32 {
            let vn = vy;
            vy = 0.0_f32;
            if mu_y_lo > 0.0_f32 {
                let vt_n = (vx * vx + vz * vz).sqrt();
                if vt_n <= -mu_y_lo * vn || vt_n < 1.0e-7_f32 {
                    vx = 0.0_f32;
                    vz = 0.0_f32;
                } else {
                    let s = 1.0_f32 + mu_y_lo * vn / vt_n;
                    vx *= s;
                    vz *= s;
                }
            }
        }
    } else if iy >= ny - 4usize {
        if vy > 0.0_f32 {
            let vn = -vy;
            vy = 0.0_f32;
            if mu_y_hi > 0.0_f32 {
                let vt_n = (vx * vx + vz * vz).sqrt();
                if vt_n <= -mu_y_hi * vn || vt_n < 1.0e-7_f32 {
                    vx = 0.0_f32;
                    vz = 0.0_f32;
                } else {
                    let s = 1.0_f32 + mu_y_hi * vn / vt_n;
                    vx *= s;
                    vz *= s;
                }
            }
        }
    }

    // Z walls: face 4 (-z, iz <= 3) and face 5 (+z, iz >= nz - 4).
    let mu_z_lo = if floor_face == 4u32 { floor_mu } else { side_mu };
    let mu_z_hi = if floor_face == 5u32 { floor_mu } else { side_mu };
    if iz <= 3usize {
        if vz < 0.0_f32 {
            let vn = vz;
            vz = 0.0_f32;
            if mu_z_lo > 0.0_f32 {
                let vt_n = (vx * vx + vy * vy).sqrt();
                if vt_n <= -mu_z_lo * vn || vt_n < 1.0e-7_f32 {
                    vx = 0.0_f32;
                    vy = 0.0_f32;
                } else {
                    let s = 1.0_f32 + mu_z_lo * vn / vt_n;
                    vx *= s;
                    vy *= s;
                }
            }
        }
    } else if iz >= nz - 4usize {
        if vz > 0.0_f32 {
            let vn = -vz;
            vz = 0.0_f32;
            if mu_z_hi > 0.0_f32 {
                let vt_n = (vx * vx + vy * vy).sqrt();
                if vt_n <= -mu_z_hi * vn || vt_n < 1.0e-7_f32 {
                    vx = 0.0_f32;
                    vy = 0.0_f32;
                } else {
                    let s = 1.0_f32 + mu_z_hi * vn / vt_n;
                    vx *= s;
                    vy *= s;
                }
            }
        }
    }

    (vx, vy, vz)
}

#[cube]
fn is_finite_pos_f32(v: f32) -> bool {
    let bits = u32::reinterpret(v);
    let exp_mask = 0x7F80_0000_u32;
    (bits & exp_mask) != exp_mask && v > 0.0_f32
}

#[cube]
fn eval_body_pose_sdf_cube(
    xix: f32,
    xiy: f32,
    xiz: f32,
    bodies: &[f32],
    sdf_data: &[f32],
    bi: usize,
    t_off: f32,
) -> (f32, f32, f32, f32, f32, f32, f32) {
    let base = bi * comptime!(BODY_STRIDE);
    let kind = (bodies[base] + 0.5_f32).floor() as u32;
    let bvx = bodies[base + 8usize];
    let bvy = bodies[base + 9usize];
    let bvz = bodies[base + 10usize];
    let bwx = bodies[base + 11usize];
    let bwy = bodies[base + 12usize];
    let bwz = bodies[base + 13usize];
    let bpx = bodies[base + 1usize] + t_off * bvx;
    let bpy = bodies[base + 2usize] + t_off * bvy;
    let bpz = bodies[base + 3usize] + t_off * bvz;
    let mut qw = bodies[base + 4usize];
    let mut qx = bodies[base + 5usize];
    let mut qy = bodies[base + 6usize];
    let mut qz = bodies[base + 7usize];
    if t_off > 0.0_f32 {
        let w2 = bwx * bwx + bwy * bwy + bwz * bwz;
        if w2 > 1.0e-20_f32 {
            let wn = w2.sqrt();
            let half_th = 0.5_f32 * wn * t_off;
            let c = if half_th < 1.0e-3_f32 {
                let h2 = half_th * half_th;
                1.0_f32 - 0.5_f32 * h2
            } else {
                half_th.cos()
            };
            let s_over_w = if half_th < 1.0e-3_f32 {
                let h2 = half_th * half_th;
                0.5_f32 * t_off * (1.0_f32 - h2 / 6.0_f32)
            } else {
                half_th.sin() / wn
            };
            let dqw = c;
            let dqx = s_over_w * bwx;
            let dqy = s_over_w * bwy;
            let dqz = s_over_w * bwz;
            let nqw = dqw * qw - dqx * qx - dqy * qy - dqz * qz;
            let nqx = dqw * qx + dqx * qw + dqy * qz - dqz * qy;
            let nqy = dqw * qy - dqx * qz + dqy * qw + dqz * qx;
            let nqz = dqw * qz + dqx * qy - dqy * qx + dqz * qw;
            let qn = (nqw * nqw + nqx * nqx + nqy * nqy + nqz * nqz).sqrt().max(1.0e-12_f32);
            let inv_q = 1.0_f32 / qn;
            qw = nqw * inv_q;
            qx = nqx * inv_q;
            qy = nqy * inv_q;
            qz = nqz * inv_q;
        }
    }
    let d0 = bodies[base + 14usize];
    let d1 = bodies[base + 15usize];
    let d2 = bodies[base + 16usize];
    let offx = bodies[base + 17usize];
    let offy = bodies[base + 18usize];
    let offz = bodies[base + 19usize];

    let (owx, owy, owz) = q_rot_cube(qw, qx, qy, qz, offx, offy, offz);
    let rx_c = xix - (bpx + owx);
    let ry_c = xiy - (bpy + owy);
    let rz_c = xiz - (bpz + owz);
    let (xlx, xly, xlz) = q_rot_cube(qw, -qx, -qy, -qz, rx_c, ry_c, rz_c);

    let mut phi = 1.0_f32;
    let mut nlx = 0.0_f32;
    let mut nly = 0.0_f32;
    let mut nlz = 1.0_f32;
    if kind == 4u32 {
        let sdf_ox = bodies[base + 21usize];
        let sdf_oy = bodies[base + 22usize];
        let sdf_oz = bodies[base + 23usize];
        let sdf_h = bodies[base + 24usize];
        let snx = ((bodies[base + 25usize] + 0.5_f32).floor() as u32) as usize;
        let sny = ((bodies[base + 26usize] + 0.5_f32).floor() as u32) as usize;
        let snz = ((bodies[base + 27usize] + 0.5_f32).floor() as u32) as usize;
        let sdf_off = ((bodies[base + 28usize] + 0.5_f32).floor() as u32) as usize;
        let (p_m, nx_m, ny_m, nz_m) =
            body_mesh_sdf_cube(xlx, xly, xlz, sdf_ox, sdf_oy, sdf_oz, sdf_h, snx, sny, snz, sdf_off, sdf_data);
        phi = p_m;
        nlx = nx_m;
        nly = ny_m;
        nlz = nz_m;
    } else {
        let (p_a, nx_a, ny_a, nz_a) = body_sdf_cube(kind, xlx, xly, xlz, d0, d1, d2);
        phi = p_a;
        nlx = nx_a;
        nly = ny_a;
        nlz = nz_a;
    }
    let (nox, noy, noz) = q_rot_cube(qw, qx, qy, qz, nlx, nly, nlz);
    (phi, nox, noy, noz, bpx, bpy, bpz)
}

#[cube]
fn project_particle_body_cube(
    xox: f32,
    xoy: f32,
    xoz: f32,
    xnx: f32,
    xny: f32,
    xnz: f32,
    vx_cur: f32,
    vy_cur: f32,
    vz_cur: f32,
    dt: f32,
    dx: f32,
    bodies: &[f32],
    sdf_data: &[f32],
    bi: usize,
    sub_elapsed: f32,
) -> (bool, bool, f32, f32, f32, f32, f32, f32, f32, f32) {
    let base = bi * comptime!(BODY_STRIDE);
    let bvx = bodies[base + 8usize];
    let bvy = bodies[base + 9usize];
    let bvz = bodies[base + 10usize];
    let bwx = bodies[base + 11usize];
    let bwy = bodies[base + 12usize];
    let bwz = bodies[base + 13usize];
    let mu_b = bodies[base + 20usize].max(0.0_f32);

    let (phi_new, nnx, nny, nnz, bpx, bpy, bpz) =
        eval_body_pose_sdf_cube(xnx, xny, xnz, bodies, sdf_data, bi, sub_elapsed + dt);

    let mut hit = false;
    let mut imp_hit = false;
    let mut px_out = xnx;
    let mut py_out = xny;
    let mut pz_out = xnz;
    let mut vx_out = vx_cur;
    let mut vy_out = vy_cur;
    let mut vz_out = vz_cur;
    let mut arm_x_out = 0.0_f32;
    let mut arm_y_out = 0.0_f32;

    if phi_new < 0.0_f32 {
        hit = true;
        let eps_surf = 1.0e-4_f32 * dx;
        let (phi_old, nox, noy, noz, bpx_o, bpy_o, bpz_o) =
            eval_body_pose_sdf_cube(xox, xoy, xoz, bodies, sdf_data, bi, sub_elapsed);
        let dot_n = nnx * nox + nny * noy + nnz * noz;
        let mut npx = nnx;
        let mut npy = nny;
        let mut npz = nnz;
        if phi_old >= -eps_surf && dot_n < 0.0_f32 {
            let rox = xox - bpx_o;
            let roy = xoy - bpy_o;
            let roz = xoz - bpz_o;
            let vbx_o = bvx + (bwy * roz - bwz * roy);
            let vby_o = bvy + (bwz * rox - bwx * roz);
            let vbz_o = bvz + (bwx * roy - bwy * rox);
            px_out = xox + dt * vbx_o + eps_surf * nox;
            py_out = xoy + dt * vby_o + eps_surf * noy;
            pz_out = xoz + dt * vbz_o + eps_surf * noz;
            npx = nox;
            npy = noy;
            npz = noz;
        } else {
            let push = -phi_new + eps_surf;
            px_out = xnx + push * nnx;
            py_out = xny + push * nny;
            pz_out = xnz + push * nnz;
        }
        let arm_x = px_out - bpx;
        let arm_y = py_out - bpy;
        let arm_z = pz_out - bpz;
        arm_x_out = arm_x;
        arm_y_out = arm_y;
        let vbx = bvx + (bwy * arm_z - bwz * arm_y);
        let vby = bvy + (bwz * arm_x - bwx * arm_z);
        let vbz = bvz + (bwx * arm_y - bwy * arm_x);
        let vrx = vx_cur - vbx;
        let vry = vy_cur - vby;
        let vrz = vz_cur - vbz;
        let vn = vrx * npx + vry * npy + vrz * npz;
        if vn < 0.0_f32 {
            imp_hit = true;
            let vtx = vrx - vn * npx;
            let vty = vry - vn * npy;
            let vtz = vrz - vn * npz;
            let vt_n = (vtx * vtx + vty * vty + vtz * vtz).sqrt();
            let mut nrx = 0.0_f32;
            let mut nry = 0.0_f32;
            let mut nrz = 0.0_f32;
            if vt_n > -mu_b * vn && vt_n > 1.0e-7_f32 {
                let s = mu_b * vn / vt_n;
                nrx = vtx + s * vtx;
                nry = vty + s * vty;
                nrz = vtz + s * vtz;
            }
            vx_out = vbx + nrx;
            vy_out = vby + nry;
            vz_out = vbz + nrz;
        }
    }

    (hit, imp_hit, px_out, py_out, pz_out, vx_out, vy_out, vz_out, arm_x_out, arm_y_out)
}

#[cube]
fn collide_body_cube(
    mi: f32,
    xix: f32,
    xiy: f32,
    xiz: f32,
    vx_cur: f32,
    vy_cur: f32,
    vz_cur: f32,
    bodies: &[f32],
    sdf_data: &[f32],
    bi: usize,
    sub_elapsed: f32,
) -> (bool, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
    let base = bi * comptime!(BODY_STRIDE);
    let kind = (bodies[base] + 0.5_f32).floor() as u32;
    let bvx = bodies[base + 8usize];
    let bvy = bodies[base + 9usize];
    let bvz = bodies[base + 10usize];
    let bwx = bodies[base + 11usize];
    let bwy = bodies[base + 12usize];
    let bwz = bodies[base + 13usize];
    let bpx = bodies[base + 1usize] + sub_elapsed * bvx;
    let bpy = bodies[base + 2usize] + sub_elapsed * bvy;
    let bpz = bodies[base + 3usize] + sub_elapsed * bvz;
    let mut qw = bodies[base + 4usize];
    let mut qx = bodies[base + 5usize];
    let mut qy = bodies[base + 6usize];
    let mut qz = bodies[base + 7usize];
    if sub_elapsed > 0.0_f32 {
        let w2 = bwx * bwx + bwy * bwy + bwz * bwz;
        if w2 > 1.0e-20_f32 {
            let wn = w2.sqrt();
            let half_th = 0.5_f32 * wn * sub_elapsed;
            let c = if half_th < 1.0e-3_f32 {
                let h2 = half_th * half_th;
                1.0_f32 - 0.5_f32 * h2
            } else {
                half_th.cos()
            };
            let s_over_w = if half_th < 1.0e-3_f32 {
                let h2 = half_th * half_th;
                0.5_f32 * sub_elapsed * (1.0_f32 - h2 / 6.0_f32)
            } else {
                half_th.sin() / wn
            };
            let dqw = c;
            let dqx = s_over_w * bwx;
            let dqy = s_over_w * bwy;
            let dqz = s_over_w * bwz;
            let nqw = dqw * qw - dqx * qx - dqy * qy - dqz * qz;
            let nqx = dqw * qx + dqx * qw + dqy * qz - dqz * qy;
            let nqy = dqw * qy - dqx * qz + dqy * qw + dqz * qx;
            let nqz = dqw * qz + dqx * qy - dqy * qx + dqz * qw;
            let qn = (nqw * nqw + nqx * nqx + nqy * nqy + nqz * nqz).sqrt().max(1.0e-12_f32);
            let inv_q = 1.0_f32 / qn;
            qw = nqw * inv_q;
            qx = nqx * inv_q;
            qy = nqy * inv_q;
            qz = nqz * inv_q;
        }
    }
    let d0 = bodies[base + 14usize];
    let d1 = bodies[base + 15usize];
    let d2 = bodies[base + 16usize];
    let offx = bodies[base + 17usize];
    let offy = bodies[base + 18usize];
    let offz = bodies[base + 19usize];
    let mu_b = bodies[base + 20usize].max(0.0_f32);

    let (owx, owy, owz) = q_rot_cube(qw, qx, qy, qz, offx, offy, offz);
    let rx_c = xix - (bpx + owx);
    let ry_c = xiy - (bpy + owy);
    let rz_c = xiz - (bpz + owz);
    let (xlx, xly, xlz) = q_rot_cube(qw, -qx, -qy, -qz, rx_c, ry_c, rz_c);

    let mut phi = 1.0_f32;
    let mut nlx = 0.0_f32;
    let mut nly = 0.0_f32;
    let mut nlz = 1.0_f32;
    if kind == 4u32 {
        let sdf_ox = bodies[base + 21usize];
        let sdf_oy = bodies[base + 22usize];
        let sdf_oz = bodies[base + 23usize];
        let sdf_h = bodies[base + 24usize];
        let snx = ((bodies[base + 25usize] + 0.5_f32).floor() as u32) as usize;
        let sny = ((bodies[base + 26usize] + 0.5_f32).floor() as u32) as usize;
        let snz = ((bodies[base + 27usize] + 0.5_f32).floor() as u32) as usize;
        let sdf_off = ((bodies[base + 28usize] + 0.5_f32).floor() as u32) as usize;
        let (p_m, nx_m, ny_m, nz_m) =
            body_mesh_sdf_cube(xlx, xly, xlz, sdf_ox, sdf_oy, sdf_oz, sdf_h, snx, sny, snz, sdf_off, sdf_data);
        phi = p_m;
        nlx = nx_m;
        nly = ny_m;
        nlz = nz_m;
    } else {
        let (p_a, nx_a, ny_a, nz_a) = body_sdf_cube(kind, xlx, xly, xlz, d0, d1, d2);
        phi = p_a;
        nlx = nx_a;
        nly = ny_a;
        nlz = nz_a;
    }

    let mut hit = false;
    let mut vx_new = vx_cur;
    let mut vy_new = vy_cur;
    let mut vz_new = vz_cur;
    let mut dpx = 0.0_f32;
    let mut dpy = 0.0_f32;
    let mut dpz = 0.0_f32;
    let mut tqx = 0.0_f32;
    let mut tqy = 0.0_f32;
    let mut tqz = 0.0_f32;

    if phi <= 0.0_f32 {
        let (nox, noy, noz) = q_rot_cube(qw, qx, qy, qz, nlx, nly, nlz);
        let arm_x = xix - bpx;
        let arm_y = xiy - bpy;
        let arm_z = xiz - bpz;
        let vbx = bvx + (bwy * arm_z - bwz * arm_y);
        let vby = bvy + (bwz * arm_x - bwx * arm_z);
        let vbz = bvz + (bwx * arm_y - bwy * arm_x);
        let vrx = vx_cur - vbx;
        let vry = vy_cur - vby;
        let vrz = vz_cur - vbz;
        let vn = vrx * nox + vry * noy + vrz * noz;
        if vn < 0.0_f32 {
            hit = true;
            let vtx = vrx - vn * nox;
            let vty = vry - vn * noy;
            let vtz = vrz - vn * noz;
            let vt_n = (vtx * vtx + vty * vty + vtz * vtz).sqrt();
            let mut nrx = 0.0_f32;
            let mut nry = 0.0_f32;
            let mut nrz = 0.0_f32;
            if vt_n > -mu_b * vn && vt_n > 1.0e-7_f32 {
                let s = mu_b * vn / vt_n;
                nrx = vtx + s * vtx;
                nry = vty + s * vty;
                nrz = vtz + s * vtz;
            }
            vx_new = vbx + nrx;
            vy_new = vby + nry;
            vz_new = vbz + nrz;
            dpx = mi * (vx_new - vx_cur);
            dpy = mi * (vy_new - vy_cur);
            dpz = mi * (vz_new - vz_cur);
            tqx = arm_y * dpz - arm_z * dpy;
            tqy = arm_z * dpx - arm_x * dpz;
            tqz = arm_x * dpy - arm_y * dpx;
        }
    }

    (hit, vx_new, vy_new, vz_new, dpx, dpy, dpz, tqx, tqy, tqz)
}

/// Computes harmonic cell mass `8 / sum(1 / m_i)` for active Q1 cells (`m_i > 1e-18`).
#[cube(launch_unchecked)]
pub fn mpm_pcg_init_cells_kernel(grid: &[f32], pcg_diag_cm: &mut [f32], nx: u32, ny: u32, nz: u32) {
    let c_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_256) + UNIT_POS;
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_nodes = nx_u * ny_u * nz_u;
    let cidx = c_u32 as usize;
    if cidx >= n_nodes {
        terminate!();
    }

    let cz = cidx % nz_u;
    let tmp = cidx / nz_u;
    let cy = tmp % ny_u;
    let cx = tmp / ny_u;
    if cx + 1usize >= nx_u || cy + 1usize >= ny_u || cz + 1usize >= nz_u {
        pcg_diag_cm[n_nodes + cidx] = 0.0_f32;
        terminate!();
    }

    let stride_x = ny_u * nz_u;
    let stride_y = nz_u;
    let b00 = cidx;
    let b01 = cidx + stride_y;
    let b10 = cidx + stride_x;
    let b11 = b10 + stride_y;
    let m000 = grid[b00];
    let m001 = grid[b00 + 1usize];
    let m010 = grid[b01];
    let m011 = grid[b01 + 1usize];
    let m100 = grid[b10];
    let m101 = grid[b10 + 1usize];
    let m110 = grid[b11];
    let m111 = grid[b11 + 1usize];

    let eps = 1.0e-18_f32;
    if m000 > eps && m001 > eps && m010 > eps && m011 > eps && m100 > eps && m101 > eps && m110 > eps && m111 > eps {
        let m_sum = m000 + m001 + m010 + m011 + m100 + m101 + m110 + m111;
        pcg_diag_cm[n_nodes + cidx] = 0.125_f32 * m_sum;
    } else {
        pcg_diag_cm[n_nodes + cidx] = 0.0_f32;
    }
}

/// Builds diagonal Jacobi preconditioner `diag[i] = m_i + d_unit * sum_{c ni i} m_c` (0 on empty nodes).
#[cube(launch_unchecked)]
pub fn mpm_pcg_build_diag_kernel(grid: &[f32], pcg_diag_cm: &mut [f32], nx: u32, ny: u32, nz: u32, d_unit: f32) {
    let n_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_256) + UNIT_POS;
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_nodes = nx_u * ny_u * nz_u;
    let nidx = n_u32 as usize;
    if nidx >= n_nodes {
        terminate!();
    }

    let mi = grid[nidx];
    if mi <= 1.0e-18_f32 {
        pcg_diag_cm[nidx] = 0.0_f32;
        terminate!();
    }

    let iz = nidx % nz_u;
    let tmp = nidx / nz_u;
    let iy = tmp % ny_u;
    let ix = tmp / ny_u;
    let mut cm_sum = 0.0_f32;
    for a in 0usize..2usize {
        if ix >= a && ix - a + 1usize < nx_u {
            for b in 0usize..2usize {
                if iy >= b && iy - b + 1usize < ny_u {
                    for c in 0usize..2usize {
                        if iz >= c && iz - c + 1usize < nz_u {
                            let cidx = ((ix - a) * ny_u + (iy - b)) * nz_u + (iz - c);
                            cm_sum += pcg_diag_cm[n_nodes + cidx];
                        }
                    }
                }
            }
        }
    }
    pcg_diag_cm[nidx] = mi + d_unit * cm_sum;
}

/// Computes predictor velocity `v* = p/m + dt*g` (pre-clamping incoming domain-wall normal
/// velocity so the implicit volumetric operator sees wall impacts), copies to `pcg_p`, and
/// reduces `||M v*||^2` -> `pcg_reduce[5]`.
#[cube(launch_unchecked)]
pub fn mpm_pcg_prepare_vel_native_kernel(
    grid: &mut [f32],
    pcg_p: &mut [f32],
    pcg_reduce: &[Atomic<f32>],
    ny: u32,
    nz: u32,
    n_nodes: u32,
    hi_ix: u32,
    hi_iy: u32,
    hi_iz: u32,
    dt: f32,
    gx: f32,
    gy: f32,
    gz: f32,
) {
    let n_u = n_nodes as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let hi_x = hi_ix as usize;
    let hi_y = hi_iy as usize;
    let hi_z = hi_iz as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_rhs2 = 0.0_f32;

    while tid < n_u {
        let mi = grid[tid];
        if mi <= 1.0e-18_f32 {
            grid[n_u + tid] = 0.0_f32;
            grid[2usize * n_u + tid] = 0.0_f32;
            grid[3usize * n_u + tid] = 0.0_f32;
            pcg_p[tid] = 0.0_f32;
            pcg_p[n_u + tid] = 0.0_f32;
            pcg_p[2usize * n_u + tid] = 0.0_f32;
        } else {
            let inv_m = 1.0_f32 / mi;
            let mut vx = grid[n_u + tid] * inv_m + dt * gx;
            let mut vy = grid[2usize * n_u + tid] * inv_m + dt * gy;
            let mut vz = grid[3usize * n_u + tid] * inv_m + dt * gz;
            let iz = tid % nz_u;
            let tmp = tid / nz_u;
            let iy = tmp % ny_u;
            let ix = tmp / ny_u;
            if ix <= 3usize && vx < 0.0_f32 {
                vx = 0.0_f32;
            } else if ix >= hi_x && vx > 0.0_f32 {
                vx = 0.0_f32;
            }
            if iy <= 3usize && vy < 0.0_f32 {
                vy = 0.0_f32;
            } else if iy >= hi_y && vy > 0.0_f32 {
                vy = 0.0_f32;
            }
            if iz <= 3usize && vz < 0.0_f32 {
                vz = 0.0_f32;
            } else if iz >= hi_z && vz > 0.0_f32 {
                vz = 0.0_f32;
            }
            grid[n_u + tid] = vx;
            grid[2usize * n_u + tid] = vy;
            grid[3usize * n_u + tid] = vz;
            pcg_p[tid] = vx;
            pcg_p[n_u + tid] = vy;
            pcg_p[2usize * n_u + tid] = vz;
            let bx = mi * vx;
            let by = mi * vy;
            let bz = mi * vz;
            l_rhs2 += bx * bx + by * by + bz * bz;
        }
        tid += total_threads;
    }

    let mut sh = Shared::<[f32]>::new_slice(256usize);
    let up = UNIT_POS as usize;
    sh[up] = l_rhs2;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            sh[up] += sh[up + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        pcg_reduce[5usize].fetch_add(sh[0usize]);
    }
}

#[cube(launch_unchecked)]
pub fn mpm_pcg_prepare_vel_cas_kernel(
    grid: &mut [f32],
    pcg_p: &mut [f32],
    pcg_reduce: &[Atomic<u32>],
    ny: u32,
    nz: u32,
    n_nodes: u32,
    hi_ix: u32,
    hi_iy: u32,
    hi_iz: u32,
    dt: f32,
    gx: f32,
    gy: f32,
    gz: f32,
) {
    let n_u = n_nodes as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let hi_x = hi_ix as usize;
    let hi_y = hi_iy as usize;
    let hi_z = hi_iz as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_rhs2 = 0.0_f32;

    while tid < n_u {
        let mi = grid[tid];
        if mi <= 1.0e-18_f32 {
            grid[n_u + tid] = 0.0_f32;
            grid[2usize * n_u + tid] = 0.0_f32;
            grid[3usize * n_u + tid] = 0.0_f32;
            pcg_p[tid] = 0.0_f32;
            pcg_p[n_u + tid] = 0.0_f32;
            pcg_p[2usize * n_u + tid] = 0.0_f32;
        } else {
            let inv_m = 1.0_f32 / mi;
            let mut vx = grid[n_u + tid] * inv_m + dt * gx;
            let mut vy = grid[2usize * n_u + tid] * inv_m + dt * gy;
            let mut vz = grid[3usize * n_u + tid] * inv_m + dt * gz;
            let iz = tid % nz_u;
            let tmp = tid / nz_u;
            let iy = tmp % ny_u;
            let ix = tmp / ny_u;
            if ix <= 3usize && vx < 0.0_f32 {
                vx = 0.0_f32;
            } else if ix >= hi_x && vx > 0.0_f32 {
                vx = 0.0_f32;
            }
            if iy <= 3usize && vy < 0.0_f32 {
                vy = 0.0_f32;
            } else if iy >= hi_y && vy > 0.0_f32 {
                vy = 0.0_f32;
            }
            if iz <= 3usize && vz < 0.0_f32 {
                vz = 0.0_f32;
            } else if iz >= hi_z && vz > 0.0_f32 {
                vz = 0.0_f32;
            }
            grid[n_u + tid] = vx;
            grid[2usize * n_u + tid] = vy;
            grid[3usize * n_u + tid] = vz;
            pcg_p[tid] = vx;
            pcg_p[n_u + tid] = vy;
            pcg_p[2usize * n_u + tid] = vz;
            let bx = mi * vx;
            let by = mi * vy;
            let bz = mi * vz;
            l_rhs2 += bx * bx + by * by + bz * bz;
        }
        tid += total_threads;
    }

    let mut sh = Shared::<[f32]>::new_slice(256usize);
    let up = UNIT_POS as usize;
    sh[up] = l_rhs2;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            sh[up] += sh[up + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        atomic_add_f32_cas(pcg_reduce, 5usize, sh[0usize]);
    }
}

#[cube]
fn eval_cell_walsh_cube(
    buf: &[f32],
    off: usize,
    b00: usize,
    b01: usize,
    b10: usize,
    b11: usize,
) -> (f32, f32, f32, f32, f32, f32, f32) {
    let v000 = buf[off + b00];
    let v001 = buf[off + b00 + 1usize];
    let v010 = buf[off + b01];
    let v011 = buf[off + b01 + 1usize];
    let v100 = buf[off + b10];
    let v101 = buf[off + b10 + 1usize];
    let v110 = buf[off + b11];
    let v111 = buf[off + b11 + 1usize];

    let s00 = v000 + v001;
    let d00 = v001 - v000;
    let s01 = v010 + v011;
    let d01 = v011 - v010;
    let s10 = v100 + v101;
    let d10 = v101 - v100;
    let s11 = v110 + v111;
    let d11 = v111 - v110;

    let ss0 = s00 + s01;
    let sd0 = s01 - s00;
    let ss1 = s10 + s11;
    let sd1 = s11 - s10;
    let ds0 = d00 + d01;
    let dd0 = d01 - d00;
    let ds1 = d10 + d11;
    let dd1 = d11 - d10;

    (
        0.25_f32 * (ss1 - ss0),
        0.25_f32 * (sd0 + sd1),
        0.25_f32 * (ds0 + ds1),
        0.125_f32 * (sd1 - sd0),
        0.125_f32 * (dd0 + dd1),
        0.125_f32 * (ds1 - ds0),
        0.125_f32 * (dd1 - dd0),
    )
}

/// Evaluates Q1 cell-centered symmetric strain-rate stress and 4 Flanagan-Belytschko hourglass modes.
#[cube(launch_unchecked)]
pub fn mpm_pcg_cell_eval_kernel(
    pcg_p: &[f32],
    pcg_diag_cm: &[f32],
    cell_stress: &mut [f32],
    cell_hg_a: &mut [f32],
    cell_hg_b: &mut [f32],
    pcg_scalars: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    alpha_mu: f32,
    alpha_lam: f32,
    alpha_hg: f32,
) {
    if pcg_scalars[2usize] > 0.5_f32 {
        terminate!();
    }
    let c_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_128) + UNIT_POS;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_nodes = (nx as usize) * ny_u * nz_u;
    let cidx = c_u32 as usize;
    if cidx >= n_nodes {
        terminate!();
    }

    let cm = pcg_diag_cm[n_nodes + cidx];
    if cm <= 0.0_f32 {
        for m in 0usize..6usize {
            cell_stress[m * n_nodes + cidx] = 0.0_f32;
            cell_hg_a[m * n_nodes + cidx] = 0.0_f32;
            cell_hg_b[m * n_nodes + cidx] = 0.0_f32;
        }
        terminate!();
    }

    let stride_x = ny_u * nz_u;
    let stride_y = nz_u;
    let b00 = cidx;
    let b01 = cidx + stride_y;
    let b10 = cidx + stride_x;
    let b11 = b10 + stride_y;

    let (g00, g01, g02, hxy0, hyz0, hzx0, hxyz0) = eval_cell_walsh_cube(pcg_p, 0usize, b00, b01, b10, b11);
    let (g10, g11, g12, hxy1, hyz1, hzx1, hxyz1) = eval_cell_walsh_cube(pcg_p, n_nodes, b00, b01, b10, b11);
    let (g20, g21, g22, hxy2, hyz2, hzx2, hxyz2) = eval_cell_walsh_cube(pcg_p, 2usize * n_nodes, b00, b01, b10, b11);

    let dxx = g00;
    let dyy = g11;
    let dzz = g22;
    let dxy = 0.5_f32 * (g01 + g10);
    let dyz = 0.5_f32 * (g12 + g21);
    let dzx = 0.5_f32 * (g20 + g02);
    let tr_d = dxx + dyy + dzz;
    let sc = 0.25_f32 * cm;
    let two_mu = 2.0_f32 * alpha_mu;

    cell_stress[cidx] = sc * (two_mu * dxx + alpha_lam * tr_d);
    cell_stress[n_nodes + cidx] = sc * (two_mu * dyy + alpha_lam * tr_d);
    cell_stress[2usize * n_nodes + cidx] = sc * (two_mu * dzz + alpha_lam * tr_d);
    cell_stress[3usize * n_nodes + cidx] = sc * (two_mu * dxy);
    cell_stress[4usize * n_nodes + cidx] = sc * (two_mu * dyz);
    cell_stress[5usize * n_nodes + cidx] = sc * (two_mu * dzx);

    let hsc = cm * alpha_hg;
    cell_hg_a[cidx] = hsc * hxy0;
    cell_hg_a[n_nodes + cidx] = hsc * hxy1;
    cell_hg_a[2usize * n_nodes + cidx] = hsc * hxy2;
    cell_hg_a[3usize * n_nodes + cidx] = hsc * hyz0;
    cell_hg_a[4usize * n_nodes + cidx] = hsc * hyz1;
    cell_hg_a[5usize * n_nodes + cidx] = hsc * hyz2;
    cell_hg_b[cidx] = hsc * hzx0;
    cell_hg_b[n_nodes + cidx] = hsc * hzx1;
    cell_hg_b[2usize * n_nodes + cidx] = hsc * hzx2;
    cell_hg_b[3usize * n_nodes + cidx] = hsc * hxyz0;
    cell_hg_b[4usize * n_nodes + cidx] = hsc * hxyz1;
    cell_hg_b[5usize * n_nodes + cidx] = hsc * hxyz2;
}

/// Gathers cell stresses and hourglass modes onto nodes: `pcg_q = K * p`.
#[cube(launch_unchecked)]
pub fn mpm_pcg_node_kv_kernel(
    cell_stress: &[f32],
    cell_hg_a: &[f32],
    cell_hg_b: &[f32],
    pcg_q: &mut [f32],
    pcg_scalars: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
) {
    if pcg_scalars[2usize] > 0.5_f32 {
        terminate!();
    }
    let n_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_128) + UNIT_POS;
    let nx_u = nx as usize;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_nodes = nx_u * ny_u * nz_u;
    let nidx = n_u32 as usize;
    if nidx >= n_nodes {
        terminate!();
    }

    let iz = nidx % nz_u;
    let tmp = nidx / nz_u;
    let iy = tmp % ny_u;
    let ix = tmp / ny_u;

    let mut qx = 0.0_f32;
    let mut qy = 0.0_f32;
    let mut qz = 0.0_f32;

    for a in 0usize..2usize {
        if ix >= a && ix - a + 1usize < nx_u {
            let xi = if a == 0usize { -1.0_f32 } else { 1.0_f32 };
            for b in 0usize..2usize {
                if iy >= b && iy - b + 1usize < ny_u {
                    let eta = if b == 0usize { -1.0_f32 } else { 1.0_f32 };
                    let hxy = xi * eta;
                    let base_c = ((ix - a) * ny_u + (iy - b)) * nz_u + iz;
                    for c in 0usize..2usize {
                        if iz >= c && iz - c + 1usize < nz_u {
                            let zeta = if c == 0usize { -1.0_f32 } else { 1.0_f32 };
                            let cidx = base_c - c;
                            let sxx = cell_stress[cidx];
                            let syy = cell_stress[n_nodes + cidx];
                            let szz = cell_stress[2usize * n_nodes + cidx];
                            let sxy = cell_stress[3usize * n_nodes + cidx];
                            let syz = cell_stress[4usize * n_nodes + cidx];
                            let szx = cell_stress[5usize * n_nodes + cidx];

                            qx += sxx * xi + sxy * eta + szx * zeta;
                            qy += sxy * xi + syy * eta + syz * zeta;
                            qz += szx * xi + syz * eta + szz * zeta;

                            let hyz = eta * zeta;
                            let hzx = zeta * xi;
                            let hxyz = hxy * zeta;
                            qx += hxy * cell_hg_a[cidx]
                                + hyz * cell_hg_a[3usize * n_nodes + cidx]
                                + hzx * cell_hg_b[cidx]
                                + hxyz * cell_hg_b[3usize * n_nodes + cidx];
                            qy += hxy * cell_hg_a[n_nodes + cidx]
                                + hyz * cell_hg_a[4usize * n_nodes + cidx]
                                + hzx * cell_hg_b[n_nodes + cidx]
                                + hxyz * cell_hg_b[4usize * n_nodes + cidx];
                            qz += hxy * cell_hg_a[2usize * n_nodes + cidx]
                                + hyz * cell_hg_a[5usize * n_nodes + cidx]
                                + hzx * cell_hg_b[2usize * n_nodes + cidx]
                                + hxyz * cell_hg_b[5usize * n_nodes + cidx];
                        }
                    }
                }
            }
        }
    }

    pcg_q[nidx] = qx;
    pcg_q[n_nodes + nidx] = qy;
    pcg_q[2usize * n_nodes + nidx] = qz;
}

/// Sets `r = -q = -K v*`, `p = r / diag`, reduces `||r||^2` -> `[1]` and `dot(r, z)` -> `[2]`.
#[cube(launch_unchecked)]
pub fn mpm_pcg_init_rzp_native_kernel(
    pcg_diag_cm: &[f32],
    pcg_q: &[f32],
    pcg_r: &mut [f32],
    pcg_p: &mut [f32],
    pcg_reduce: &[Atomic<f32>],
    n_nodes: u32,
) {
    let n_u = n_nodes as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_r2 = 0.0_f32;
    let mut l_rz = 0.0_f32;

    while tid < n_u {
        let d = pcg_diag_cm[tid];
        if d > 0.0_f32 {
            let inv_d = 1.0_f32 / d;
            let rx = -pcg_q[tid];
            let ry = -pcg_q[n_u + tid];
            let rz = -pcg_q[2usize * n_u + tid];
            let zx = rx * inv_d;
            let zy = ry * inv_d;
            let zz = rz * inv_d;
            pcg_r[tid] = rx;
            pcg_r[n_u + tid] = ry;
            pcg_r[2usize * n_u + tid] = rz;
            pcg_p[tid] = zx;
            pcg_p[n_u + tid] = zy;
            pcg_p[2usize * n_u + tid] = zz;
            l_r2 += rx * rx + ry * ry + rz * rz;
            l_rz += rx * zx + ry * zy + rz * zz;
        } else {
            pcg_r[tid] = 0.0_f32;
            pcg_r[n_u + tid] = 0.0_f32;
            pcg_r[2usize * n_u + tid] = 0.0_f32;
            pcg_p[tid] = 0.0_f32;
            pcg_p[n_u + tid] = 0.0_f32;
            pcg_p[2usize * n_u + tid] = 0.0_f32;
        }
        tid += total_threads;
    }

    let mut sh = Shared::<[f32]>::new_slice(512usize);
    let up = UNIT_POS as usize;
    sh[up] = l_r2;
    sh[256usize + up] = l_rz;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            let oth = up + stride;
            sh[up] += sh[oth];
            sh[256usize + up] += sh[256usize + oth];
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        pcg_reduce[1usize].fetch_add(sh[0usize]);
        pcg_reduce[2usize].fetch_add(sh[256usize]);
    }
}

#[cube(launch_unchecked)]
pub fn mpm_pcg_init_rzp_cas_kernel(
    pcg_diag_cm: &[f32],
    pcg_q: &[f32],
    pcg_r: &mut [f32],
    pcg_p: &mut [f32],
    pcg_reduce: &[Atomic<u32>],
    n_nodes: u32,
) {
    let n_u = n_nodes as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_r2 = 0.0_f32;
    let mut l_rz = 0.0_f32;

    while tid < n_u {
        let d = pcg_diag_cm[tid];
        if d > 0.0_f32 {
            let inv_d = 1.0_f32 / d;
            let rx = -pcg_q[tid];
            let ry = -pcg_q[n_u + tid];
            let rz = -pcg_q[2usize * n_u + tid];
            let zx = rx * inv_d;
            let zy = ry * inv_d;
            let zz = rz * inv_d;
            pcg_r[tid] = rx;
            pcg_r[n_u + tid] = ry;
            pcg_r[2usize * n_u + tid] = rz;
            pcg_p[tid] = zx;
            pcg_p[n_u + tid] = zy;
            pcg_p[2usize * n_u + tid] = zz;
            l_r2 += rx * rx + ry * ry + rz * rz;
            l_rz += rx * zx + ry * zy + rz * zz;
        } else {
            pcg_r[tid] = 0.0_f32;
            pcg_r[n_u + tid] = 0.0_f32;
            pcg_r[2usize * n_u + tid] = 0.0_f32;
            pcg_p[tid] = 0.0_f32;
            pcg_p[n_u + tid] = 0.0_f32;
            pcg_p[2usize * n_u + tid] = 0.0_f32;
        }
        tid += total_threads;
    }

    let mut sh = Shared::<[f32]>::new_slice(512usize);
    let up = UNIT_POS as usize;
    sh[up] = l_r2;
    sh[256usize + up] = l_rz;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            let oth = up + stride;
            sh[up] += sh[oth];
            sh[256usize + up] += sh[256usize + oth];
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        atomic_add_f32_cas(pcg_reduce, 1usize, sh[0usize]);
        atomic_add_f32_cas(pcg_reduce, 2usize, sh[256usize]);
    }
}

/// Initializes on-device PCG tolerance `tol2 -> pcg_scalars[3]` and early-exit convergence flag
/// `done -> pcg_scalars[2]` directly from `pcg_reduce[1, 2, 5]`, avoiding an init host readback.
#[cube(launch_unchecked)]
pub fn mpm_pcg_init_scalars_kernel(pcg_reduce: &[f32], pcg_scalars: &mut [f32]) {
    if UNIT_POS != 0u32 {
        terminate!();
    }
    let r_norm2 = pcg_reduce[1usize];
    let rz = pcg_reduce[2usize];
    let rhs_norm2 = pcg_reduce[5usize];
    let scaled = 1.0e-12_f32 * rhs_norm2;
    let tol2 = if scaled > 1.0e-36_f32 { scaled } else { 1.0e-36_f32 };
    pcg_scalars[3usize] = tol2;
    if is_finite_pos_f32(rhs_norm2)
        && is_finite_pos_f32(r_norm2)
        && is_finite_pos_f32(rz)
        && r_norm2 > tol2
        && rz > 1.0e-36_f32
    {
        pcg_scalars[2usize] = 0.0_f32;
    } else {
        pcg_scalars[0usize] = 0.0_f32;
        pcg_scalars[1usize] = 0.0_f32;
        pcg_scalars[2usize] = 1.0_f32;
    }
}

/// Adds `M * p` to `q = K * p` (`q = (M + K) * p`) and reduces `pq = dot(p, q)` -> `pcg_reduce[0]`.
#[cube(launch_unchecked)]
pub fn mpm_pcg_mass_dot_native_kernel(
    grid: &[f32],
    pcg_p: &[f32],
    pcg_q: &mut [f32],
    pcg_scalars: &[f32],
    pcg_reduce: &[Atomic<f32>],
    n_nodes: u32,
) {
    if pcg_scalars[2usize] > 0.5_f32 {
        terminate!();
    }
    let n_u = n_nodes as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_pq = 0.0_f32;

    while tid < n_u {
        let mi = grid[tid];
        if mi > 1.0e-18_f32 {
            let px = pcg_p[tid];
            let py = pcg_p[n_u + tid];
            let pz = pcg_p[2usize * n_u + tid];
            let qx = mi * px + pcg_q[tid];
            let qy = mi * py + pcg_q[n_u + tid];
            let qz = mi * pz + pcg_q[2usize * n_u + tid];
            pcg_q[tid] = qx;
            pcg_q[n_u + tid] = qy;
            pcg_q[2usize * n_u + tid] = qz;
            l_pq += px * qx + py * qy + pz * qz;
        }
        tid += total_threads;
    }

    let mut sh = Shared::<[f32]>::new_slice(256usize);
    let up = UNIT_POS as usize;
    sh[up] = l_pq;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            sh[up] += sh[up + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        pcg_reduce[0usize].fetch_add(sh[0usize]);
    }
}

#[cube(launch_unchecked)]
pub fn mpm_pcg_mass_dot_cas_kernel(
    grid: &[f32],
    pcg_p: &[f32],
    pcg_q: &mut [f32],
    pcg_scalars: &[f32],
    pcg_reduce: &[Atomic<u32>],
    n_nodes: u32,
) {
    if pcg_scalars[2usize] > 0.5_f32 {
        terminate!();
    }
    let n_u = n_nodes as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_pq = 0.0_f32;

    while tid < n_u {
        let mi = grid[tid];
        if mi > 1.0e-18_f32 {
            let px = pcg_p[tid];
            let py = pcg_p[n_u + tid];
            let pz = pcg_p[2usize * n_u + tid];
            let qx = mi * px + pcg_q[tid];
            let qy = mi * py + pcg_q[n_u + tid];
            let qz = mi * pz + pcg_q[2usize * n_u + tid];
            pcg_q[tid] = qx;
            pcg_q[n_u + tid] = qy;
            pcg_q[2usize * n_u + tid] = qz;
            l_pq += px * qx + py * qy + pz * qz;
        }
        tid += total_threads;
    }

    let mut sh = Shared::<[f32]>::new_slice(256usize);
    let up = UNIT_POS as usize;
    sh[up] = l_pq;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            sh[up] += sh[up + stride];
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        atomic_add_f32_cas(pcg_reduce, 0usize, sh[0usize]);
    }
}

/// Computes `alpha = rz / pq` on-device and clears `r_norm2_new, rz_new`.
#[cube(launch_unchecked)]
pub fn mpm_pcg_scalar_alpha_kernel(pcg_reduce: &mut [f32], pcg_scalars: &mut [f32]) {
    if UNIT_POS != 0u32 {
        terminate!();
    }
    let done = pcg_scalars[2usize];
    let tol2 = pcg_scalars[3usize];
    let pq = pcg_reduce[0usize];
    let r_norm2 = pcg_reduce[1usize];
    let rz = pcg_reduce[2usize];
    if done < 0.5_f32
        && is_finite_pos_f32(r_norm2)
        && r_norm2 > tol2
        && is_finite_pos_f32(pq)
        && pq > 1.0e-36_f32
        && is_finite_pos_f32(rz)
        && rz > 1.0e-36_f32
    {
        pcg_scalars[0usize] = rz / pq;
    } else {
        pcg_scalars[0usize] = 0.0_f32;
        pcg_scalars[2usize] = 1.0_f32;
    }
    pcg_reduce[3usize] = 0.0_f32;
    pcg_reduce[4usize] = 0.0_f32;
}

/// Updates grid velocity `v += alpha * p`.
#[cube(launch_unchecked)]
pub fn mpm_pcg_update_v_kernel(grid: &mut [f32], pcg_p: &[f32], pcg_scalars: &[f32], n_nodes: u32) {
    if pcg_scalars[2usize] > 0.5_f32 {
        terminate!();
    }
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_256) + UNIT_POS;
    let n_u = n_nodes as usize;
    let nidx = idx as usize;
    if nidx >= n_u {
        terminate!();
    }
    let alpha = pcg_scalars[0usize];
    grid[n_u + nidx] += alpha * pcg_p[nidx];
    grid[2usize * n_u + nidx] += alpha * pcg_p[n_u + nidx];
    grid[3usize * n_u + nidx] += alpha * pcg_p[2usize * n_u + nidx];
}

/// Updates `r -= alpha * q`, reduces `r_norm2_new` -> `[3]` and `rz_new = dot(r, r/diag)` -> `[4]`.
#[cube(launch_unchecked)]
pub fn mpm_pcg_update_rz_native_kernel(
    pcg_diag_cm: &[f32],
    pcg_r: &mut [f32],
    pcg_q: &[f32],
    pcg_scalars: &[f32],
    pcg_reduce: &[Atomic<f32>],
    n_nodes: u32,
) {
    if pcg_scalars[2usize] > 0.5_f32 {
        terminate!();
    }
    let alpha = pcg_scalars[0usize];
    let n_u = n_nodes as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_r2 = 0.0_f32;
    let mut l_rz = 0.0_f32;

    while tid < n_u {
        let d = pcg_diag_cm[tid];
        if d > 0.0_f32 {
            let rx = pcg_r[tid] - alpha * pcg_q[tid];
            let ry = pcg_r[n_u + tid] - alpha * pcg_q[n_u + tid];
            let rz = pcg_r[2usize * n_u + tid] - alpha * pcg_q[2usize * n_u + tid];
            pcg_r[tid] = rx;
            pcg_r[n_u + tid] = ry;
            pcg_r[2usize * n_u + tid] = rz;
            let inv_d = 1.0_f32 / d;
            l_r2 += rx * rx + ry * ry + rz * rz;
            l_rz += (rx * rx + ry * ry + rz * rz) * inv_d;
        }
        tid += total_threads;
    }

    let mut sh = Shared::<[f32]>::new_slice(512usize);
    let up = UNIT_POS as usize;
    sh[up] = l_r2;
    sh[256usize + up] = l_rz;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            let oth = up + stride;
            sh[up] += sh[oth];
            sh[256usize + up] += sh[256usize + oth];
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        pcg_reduce[3usize].fetch_add(sh[0usize]);
        pcg_reduce[4usize].fetch_add(sh[256usize]);
    }
}

#[cube(launch_unchecked)]
pub fn mpm_pcg_update_rz_cas_kernel(
    pcg_diag_cm: &[f32],
    pcg_r: &mut [f32],
    pcg_q: &[f32],
    pcg_scalars: &[f32],
    pcg_reduce: &[Atomic<u32>],
    n_nodes: u32,
) {
    if pcg_scalars[2usize] > 0.5_f32 {
        terminate!();
    }
    let alpha = pcg_scalars[0usize];
    let n_u = n_nodes as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_r2 = 0.0_f32;
    let mut l_rz = 0.0_f32;

    while tid < n_u {
        let d = pcg_diag_cm[tid];
        if d > 0.0_f32 {
            let rx = pcg_r[tid] - alpha * pcg_q[tid];
            let ry = pcg_r[n_u + tid] - alpha * pcg_q[n_u + tid];
            let rz = pcg_r[2usize * n_u + tid] - alpha * pcg_q[2usize * n_u + tid];
            pcg_r[tid] = rx;
            pcg_r[n_u + tid] = ry;
            pcg_r[2usize * n_u + tid] = rz;
            let inv_d = 1.0_f32 / d;
            let r2i = rx * rx + ry * ry + rz * rz;
            l_r2 += r2i;
            l_rz += r2i * inv_d;
        }
        tid += total_threads;
    }

    let mut sh = Shared::<[f32]>::new_slice(512usize);
    let up = UNIT_POS as usize;
    sh[up] = l_r2;
    sh[256usize + up] = l_rz;
    sync_cube();
    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            let oth = up + stride;
            sh[up] += sh[oth];
            sh[256usize + up] += sh[256usize + oth];
        }
        sync_cube();
        stride /= 2usize;
    }
    if UNIT_POS == 0u32 {
        atomic_add_f32_cas(pcg_reduce, 3usize, sh[0usize]);
        atomic_add_f32_cas(pcg_reduce, 4usize, sh[256usize]);
    }
}

/// Computes `beta = rz_new / rz` on-device, advances `r_norm2/rz`, and clears `pq`.
#[cube(launch_unchecked)]
pub fn mpm_pcg_scalar_beta_kernel(pcg_reduce: &mut [f32], pcg_scalars: &mut [f32]) {
    if UNIT_POS != 0u32 {
        terminate!();
    }
    let done = pcg_scalars[2usize];
    let tol2 = pcg_scalars[3usize];
    let r_norm2_new = pcg_reduce[3usize];
    let rz_new = pcg_reduce[4usize];
    let rz = pcg_reduce[2usize];
    if done < 0.5_f32
        && is_finite_pos_f32(r_norm2_new)
        && r_norm2_new > tol2
        && is_finite_pos_f32(rz_new)
        && rz_new > 1.0e-36_f32
        && is_finite_pos_f32(rz)
        && rz > 1.0e-36_f32
    {
        pcg_scalars[1usize] = rz_new / rz;
        pcg_reduce[1usize] = r_norm2_new;
        pcg_reduce[2usize] = rz_new;
    } else {
        pcg_scalars[1usize] = 0.0_f32;
        pcg_scalars[2usize] = 1.0_f32;
    }
    pcg_reduce[0usize] = 0.0_f32;
}

/// Updates search direction `p = (r / diag) + beta * p`.
#[cube(launch_unchecked)]
pub fn mpm_pcg_update_p_kernel(
    pcg_diag_cm: &[f32],
    pcg_r: &[f32],
    pcg_p: &mut [f32],
    pcg_scalars: &[f32],
    n_nodes: u32,
) {
    if pcg_scalars[2usize] > 0.5_f32 {
        terminate!();
    }
    let idx = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_256) + UNIT_POS;
    let n_u = n_nodes as usize;
    let nidx = idx as usize;
    if nidx >= n_u {
        terminate!();
    }
    let d = pcg_diag_cm[nidx];
    if d > 0.0_f32 {
        let inv_d = 1.0_f32 / d;
        let beta = pcg_scalars[1usize];
        pcg_p[nidx] = pcg_r[nidx] * inv_d + beta * pcg_p[nidx];
        pcg_p[n_u + nidx] = pcg_r[n_u + nidx] * inv_d + beta * pcg_p[n_u + nidx];
        pcg_p[2usize * n_u + nidx] = pcg_r[2usize * n_u + nidx] * inv_d + beta * pcg_p[2usize * n_u + nidx];
    }
}

/// Copies at most `out_count` deterministically strided particle `[x, y, z]` positions into
/// a compact AoS staging buffer (`3 * out_count` floats).
#[cube(launch_unchecked)]
pub fn mpm_downsample_pos_kernel(p_xv: &[f32], out_pos: &mut [f32], np: u32, out_count: u32) {
    let k = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_256) + UNIT_POS;
    if k >= out_count {
        terminate!();
    }
    let np_u = np as usize;
    let idx = if out_count >= np {
        k as usize
    } else if out_count <= 65535u32 {
        let q = np / out_count;
        let r = np % out_count;
        (k * q + (k * r) / out_count) as usize
    } else {
        let est = ((k as f32) * ((np as f32) / (out_count as f32))).floor() as u32;
        if est >= np { (np - 1u32) as usize } else { est as usize }
    };
    let ko = (k as usize) * 3usize;
    out_pos[ko] = p_xv[idx];
    out_pos[ko + 1usize] = p_xv[np_u + idx];
    out_pos[ko + 2usize] = p_xv[2usize * np_u + idx];
}

#[cube(launch_unchecked)]
pub fn mpm_grid_update_native_kernel(
    grid: &mut [f32],
    bodies: &[f32],
    wrenches: &[Atomic<f32>],
    sdf_data: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    n_bodies: u32,
    dt: f32,
    sub_elapsed: f32,
    dx: f32,
    ox: f32,
    oy: f32,
    oz: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    wall_mu: f32,
    side_mu: f32,
    floor_face: u32,
    vel_ready: u32,
) {
    let n_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_128) + UNIT_POS;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_nodes = (nx as usize) * ny_u * nz_u;
    let nidx = n_u32 as usize;
    if nidx >= n_nodes {
        terminate!();
    }

    let mi = grid[nidx];
    if mi <= 1.0e-18_f32 {
        grid[n_nodes + nidx] = 0.0_f32;
        grid[2usize * n_nodes + nidx] = 0.0_f32;
        grid[3usize * n_nodes + nidx] = 0.0_f32;
        terminate!();
    }

    let inv_m = 1.0_f32 / mi;
    let mut vx = if vel_ready == 0u32 { grid[n_nodes + nidx] * inv_m + dt * gx } else { grid[n_nodes + nidx] };
    let mut vy =
        if vel_ready == 0u32 { grid[2usize * n_nodes + nidx] * inv_m + dt * gy } else { grid[2usize * n_nodes + nidx] };
    let mut vz =
        if vel_ready == 0u32 { grid[3usize * n_nodes + nidx] * inv_m + dt * gz } else { grid[3usize * n_nodes + nidx] };

    let iz = nidx % nz_u;
    let tmp = nidx / nz_u;
    let iy = tmp % ny_u;
    let ix = tmp / ny_u;
    let xix = ox + (ix as f32) * dx;
    let xiy = oy + (iy as f32) * dx;
    let xiz = oz + (iz as f32) * dx;

    let nb = n_bodies as usize;
    let mut bi = 0usize;
    while bi < nb {
        let (hit, nvx, nvy, nvz, dpx, dpy, dpz, tqx, tqy, tqz) =
            collide_body_cube(mi, xix, xiy, xiz, vx, vy, vz, bodies, sdf_data, bi, sub_elapsed);
        if hit {
            vx = nvx;
            vy = nvy;
            vz = nvz;
            let wbase = bi * 6usize;
            wrenches[wbase].fetch_add(-dpx);
            wrenches[wbase + 1usize].fetch_add(-dpy);
            wrenches[wbase + 2usize].fetch_add(-dpz);
            wrenches[wbase + 3usize].fetch_add(-tqx);
            wrenches[wbase + 4usize].fetch_add(-tqy);
            wrenches[wbase + 5usize].fetch_add(-tqz);
        }
        bi += 1usize;
    }

    let (fx, fy, fz) =
        apply_wall_bc_cube(ix, iy, iz, nx as usize, ny_u, nz_u, wall_mu, side_mu, floor_face, vx, vy, vz);
    grid[n_nodes + nidx] = fx;
    grid[2usize * n_nodes + nidx] = fy;
    grid[3usize * n_nodes + nidx] = fz;
}

#[cube(launch_unchecked)]
pub fn mpm_grid_update_cas_kernel(
    grid: &mut [f32],
    bodies: &[f32],
    wrenches: &[Atomic<u32>],
    sdf_data: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    n_bodies: u32,
    dt: f32,
    sub_elapsed: f32,
    dx: f32,
    ox: f32,
    oy: f32,
    oz: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    wall_mu: f32,
    side_mu: f32,
    floor_face: u32,
    vel_ready: u32,
) {
    let n_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_128) + UNIT_POS;
    let ny_u = ny as usize;
    let nz_u = nz as usize;
    let n_nodes = (nx as usize) * ny_u * nz_u;
    let nidx = n_u32 as usize;
    if nidx >= n_nodes {
        terminate!();
    }

    let mi = grid[nidx];
    if mi <= 1.0e-18_f32 {
        grid[n_nodes + nidx] = 0.0_f32;
        grid[2usize * n_nodes + nidx] = 0.0_f32;
        grid[3usize * n_nodes + nidx] = 0.0_f32;
        terminate!();
    }

    let inv_m = 1.0_f32 / mi;
    let mut vx = if vel_ready == 0u32 { grid[n_nodes + nidx] * inv_m + dt * gx } else { grid[n_nodes + nidx] };
    let mut vy =
        if vel_ready == 0u32 { grid[2usize * n_nodes + nidx] * inv_m + dt * gy } else { grid[2usize * n_nodes + nidx] };
    let mut vz =
        if vel_ready == 0u32 { grid[3usize * n_nodes + nidx] * inv_m + dt * gz } else { grid[3usize * n_nodes + nidx] };

    let iz = nidx % nz_u;
    let tmp = nidx / nz_u;
    let iy = tmp % ny_u;
    let ix = tmp / ny_u;
    let xix = ox + (ix as f32) * dx;
    let xiy = oy + (iy as f32) * dx;
    let xiz = oz + (iz as f32) * dx;

    let nb = n_bodies as usize;
    let mut bi = 0usize;
    while bi < nb {
        let (hit, nvx, nvy, nvz, dpx, dpy, dpz, tqx, tqy, tqz) =
            collide_body_cube(mi, xix, xiy, xiz, vx, vy, vz, bodies, sdf_data, bi, sub_elapsed);
        if hit {
            vx = nvx;
            vy = nvy;
            vz = nvz;
            let wbase = bi * 6usize;
            atomic_add_f32_cas(wrenches, wbase, -dpx);
            atomic_add_f32_cas(wrenches, wbase + 1usize, -dpy);
            atomic_add_f32_cas(wrenches, wbase + 2usize, -dpz);
            atomic_add_f32_cas(wrenches, wbase + 3usize, -tqx);
            atomic_add_f32_cas(wrenches, wbase + 4usize, -tqy);
            atomic_add_f32_cas(wrenches, wbase + 5usize, -tqz);
        }
        bi += 1usize;
    }

    let (fx, fy, fz) =
        apply_wall_bc_cube(ix, iy, iz, nx as usize, ny_u, nz_u, wall_mu, side_mu, floor_face, vx, vy, vz);
    grid[n_nodes + nidx] = fx;
    grid[2usize * n_nodes + nidx] = fy;
    grid[3usize * n_nodes + nidx] = fz;
}

#[cube(launch_unchecked)]
pub fn mpm_g2p_kernel(
    p_xv: &mut [f32],
    p_c: &mut [f32],
    p_ftau: &mut [f32],
    p_mjp: &mut [f32],
    grid: &[f32],
    np: u32,
    nx: u32,
    ny: u32,
    nz: u32,
    dt: f32,
    dx: f32,
    inv_dx: f32,
    ox: f32,
    oy: f32,
    oz: f32,
    bmin_x: f32,
    bmin_y: f32,
    bmin_z: f32,
    bmax_x: f32,
    bmax_y: f32,
    bmax_z: f32,
    mu0: f32,
    lam0: f32,
    alpha_dp: f32,
    hardening: f32,
    #[comptime] mat_code: u32,
) {
    let p_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_128) + UNIT_POS;
    if p_u32 >= np {
        terminate!();
    }
    let np_u = np as usize;
    let p = p_u32 as usize;
    let n_nodes = (nx as usize) * (ny as usize) * (nz as usize);

    let px = p_xv[p];
    let py = p_xv[np_u + p];
    let pz = p_xv[2usize * np_u + p];

    let upx = (px - ox) * inv_dx;
    let upy = (py - oy) * inv_dx;
    let upz = (pz - oz) * inv_dx;
    let bx = (upx - 0.5_f32).floor() as i32;
    let by = (upy - 0.5_f32).floor() as i32;
    let bz = (upz - 0.5_f32).floor() as i32;

    let fx = upx - (bx as f32);
    let fy = upy - (by as f32);
    let fz = upz - (bz as f32);
    let mut wx = Array::<f32>::new(3usize);
    let mut wy = Array::<f32>::new(3usize);
    let mut wz = Array::<f32>::new(3usize);
    let mut wz_dz = Array::<f32>::new(3usize);
    wx[0usize] = 0.5_f32 * (1.5_f32 - fx) * (1.5_f32 - fx);
    wx[1usize] = 0.75_f32 - (fx - 1.0_f32) * (fx - 1.0_f32);
    wx[2usize] = 0.5_f32 * (fx - 0.5_f32) * (fx - 0.5_f32);
    wy[0usize] = 0.5_f32 * (1.5_f32 - fy) * (1.5_f32 - fy);
    wy[1usize] = 0.75_f32 - (fy - 1.0_f32) * (fy - 1.0_f32);
    wy[2usize] = 0.5_f32 * (fy - 0.5_f32) * (fy - 0.5_f32);
    wz[0usize] = 0.5_f32 * (1.5_f32 - fz) * (1.5_f32 - fz);
    wz[1usize] = 0.75_f32 - (fz - 1.0_f32) * (fz - 1.0_f32);
    wz[2usize] = 0.5_f32 * (fz - 0.5_f32) * (fz - 0.5_f32);
    let bz_f = bz as f32;
    wz_dz[0usize] = wz[0usize] * (bz_f - upz) * dx;
    wz_dz[1usize] = wz[1usize] * (bz_f + 1.0_f32 - upz) * dx;
    wz_dz[2usize] = wz[2usize] * (bz_f + 2.0_f32 - upz) * dx;

    let mut vnx = 0.0_f32;
    let mut vny = 0.0_f32;
    let mut vnz = 0.0_f32;
    let mut c00 = 0.0_f32;
    let mut c01 = 0.0_f32;
    let mut c02 = 0.0_f32;
    let mut c10 = 0.0_f32;
    let mut c11 = 0.0_f32;
    let mut c12 = 0.0_f32;
    let mut c20 = 0.0_f32;
    let mut c21 = 0.0_f32;
    let mut c22 = 0.0_f32;

    let c_scale = 4.0_f32 * inv_dx * inv_dx;
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let nz_i = nz as i32;
    let ny_u = ny as usize;
    let nz_u = nz as usize;

    for i in 0usize..3usize {
        let ix = bx + (i as i32);
        if ix >= 0_i32 && ix < nx_i {
            let dpx = ((ix as f32) - upx) * dx;
            let mut sj_vx = 0.0_f32;
            let mut sj_vy = 0.0_f32;
            let mut sj_vz = 0.0_f32;
            let mut sj_vyx = 0.0_f32;
            let mut sj_vyy = 0.0_f32;
            let mut sj_vyz = 0.0_f32;
            let mut sj_vzx = 0.0_f32;
            let mut sj_vzy = 0.0_f32;
            let mut sj_vzz = 0.0_f32;
            for j in 0usize..3usize {
                let iy = by + (j as i32);
                if iy >= 0_i32 && iy < ny_i {
                    let dpy = ((iy as f32) - upy) * dx;
                    let base_n = ((ix as usize) * ny_u + (iy as usize)) * nz_u;
                    let mut sk_vx = 0.0_f32;
                    let mut sk_vy = 0.0_f32;
                    let mut sk_vz = 0.0_f32;
                    let mut sk_vzx = 0.0_f32;
                    let mut sk_vzy = 0.0_f32;
                    let mut sk_vzz = 0.0_f32;
                    for k in 0usize..3usize {
                        let iz = bz + (k as i32);
                        if iz >= 0_i32 && iz < nz_i {
                            let wk = wz[k];
                            let wzk = wz_dz[k];
                            let nidx = base_n + (iz as usize);
                            let vxi = grid[n_nodes + nidx];
                            let vyi = grid[2usize * n_nodes + nidx];
                            let vzi = grid[3usize * n_nodes + nidx];

                            sk_vx += wk * vxi;
                            sk_vy += wk * vyi;
                            sk_vz += wk * vzi;
                            sk_vzx += wzk * vxi;
                            sk_vzy += wzk * vyi;
                            sk_vzz += wzk * vzi;
                        }
                    }
                    let wj = wy[j];
                    let wjd = wj * dpy;
                    sj_vx += wj * sk_vx;
                    sj_vy += wj * sk_vy;
                    sj_vz += wj * sk_vz;
                    sj_vyx += wjd * sk_vx;
                    sj_vyy += wjd * sk_vy;
                    sj_vyz += wjd * sk_vz;
                    sj_vzx += wj * sk_vzx;
                    sj_vzy += wj * sk_vzy;
                    sj_vzz += wj * sk_vzz;
                }
            }
            let wi = wx[i];
            let wid = wi * dpx;
            vnx += wi * sj_vx;
            vny += wi * sj_vy;
            vnz += wi * sj_vz;
            c00 += wid * sj_vx;
            c10 += wid * sj_vy;
            c20 += wid * sj_vz;
            c01 += wi * sj_vyx;
            c11 += wi * sj_vyy;
            c21 += wi * sj_vyz;
            c02 += wi * sj_vzx;
            c12 += wi * sj_vzy;
            c22 += wi * sj_vzz;
        }
    }

    c00 *= c_scale;
    c01 *= c_scale;
    c02 *= c_scale;
    c10 *= c_scale;
    c11 *= c_scale;
    c12 *= c_scale;
    c20 *= c_scale;
    c21 *= c_scale;
    c22 *= c_scale;

    let pad = 1.0e-5_f32 * dx;
    p_xv[p] = (px + dt * vnx).clamp(bmin_x + pad, bmax_x - pad);
    p_xv[np_u + p] = (py + dt * vny).clamp(bmin_y + pad, bmax_y - pad);
    p_xv[2usize * np_u + p] = (pz + dt * vnz).clamp(bmin_z + pad, bmax_z - pad);
    p_xv[3usize * np_u + p] = vnx;
    p_xv[4usize * np_u + p] = vny;
    p_xv[5usize * np_u + p] = vnz;

    p_c[p] = c00;
    p_c[np_u + p] = c01;
    p_c[2usize * np_u + p] = c02;
    p_c[3usize * np_u + p] = c10;
    p_c[4usize * np_u + p] = c11;
    p_c[5usize * np_u + p] = c12;
    p_c[6usize * np_u + p] = c20;
    p_c[7usize * np_u + p] = c21;
    p_c[8usize * np_u + p] = c22;

    let mut inc = Array::<f32>::new(9usize);
    inc[0usize] = 1.0_f32 + dt * c00;
    inc[1usize] = dt * c01;
    inc[2usize] = dt * c02;
    inc[3usize] = dt * c10;
    inc[4usize] = 1.0_f32 + dt * c11;
    inc[5usize] = dt * c12;
    inc[6usize] = dt * c20;
    inc[7usize] = dt * c21;
    inc[8usize] = 1.0_f32 + dt * c22;

    if comptime!(mat_code == MAT_VISCOUS) {
        let det_inc = inc[0usize] * (inc[4usize] * inc[8usize] - inc[5usize] * inc[7usize])
            - inc[1usize] * (inc[3usize] * inc[8usize] - inc[5usize] * inc[6usize])
            + inc[2usize] * (inc[3usize] * inc[7usize] - inc[4usize] * inc[6usize]);
        let j_new = (det_inc * p_mjp[np_u + p]).clamp(0.2_f32, 5.0_f32);
        p_mjp[np_u + p] = j_new;
        let s = (j_new.ln() / 3.0_f32).exp();
        for m in 0usize..9usize {
            p_ftau[m * np_u + p] = if m == 0usize || m == 4usize || m == 8usize { s } else { 0.0_f32 };
        }
        terminate!();
    }

    let mut f_old = Array::<f32>::new(9usize);
    for m in 0usize..9usize {
        f_old[m] = p_ftau[m * np_u + p];
    }
    let mut f_tr = Array::<f32>::new(9usize);
    for i in 0usize..3usize {
        for j in 0usize..3usize {
            f_tr[i * 3usize + j] = inc[i * 3usize] * f_old[j]
                + inc[i * 3usize + 1usize] * f_old[3usize + j]
                + inc[i * 3usize + 2usize] * f_old[6usize + j];
        }
    }

    if comptime!(mat_code == MAT_SOFT_SOLID) {
        for m in 0usize..9usize {
            p_ftau[m * np_u + p] = f_tr[m];
        }
    } else {
        let mut u = Array::<f32>::new(9usize);
        let mut sig = Array::<f32>::new(3usize);
        let mut v = Array::<f32>::new(9usize);
        svd3_cube(&f_tr, &mut u, &mut sig, &mut v);

        let mut s_new = Array::<f32>::new(3usize);
        let mut d0 = 0.0_f32;
        let mut d1 = 0.0_f32;
        let mut d2 = 0.0_f32;
        if comptime!(mat_code == MAT_SNOW) {
            let s0 = sig[0usize].clamp(0.975_f32, 1.0075_f32);
            let s1 = sig[1usize].clamp(0.975_f32, 1.0075_f32);
            let s2 = sig[2usize].clamp(0.975_f32, 1.0075_f32);
            s_new[0usize] = s0;
            s_new[1usize] = s1;
            s_new[2usize] = s2;
            let det_tr = (sig[0usize] * sig[1usize] * sig[2usize]).max(1.0e-6_f32);
            let det_c = (s0 * s1 * s2).max(1.0e-6_f32);
            let jp_new = (p_mjp[np_u + p] * (det_tr / det_c)).clamp(0.05_f32, 20.0_f32);
            p_mjp[np_u + p] = jp_new;

            let h_fac = (hardening * (1.0_f32 - jp_new)).clamp(-10.0_f32, 3.0_f32).exp().min(20.0_f32);
            let mu_e = mu0 * h_fac;
            let lam_e = lam0 * h_fac;
            let je = det_c.max(0.05_f32);
            let vol_term = lam_e * (je - 1.0_f32) * je;
            d0 = 2.0_f32 * mu_e * s0 * (s0 - 1.0_f32) + vol_term;
            d1 = 2.0_f32 * mu_e * s1 * (s1 - 1.0_f32) + vol_term;
            d2 = 2.0_f32 * mu_e * s2 * (s2 - 1.0_f32) + vol_term;
        } else {
            // MAT_SAND: Klar (2016) volume-preserving Drucker-Prager return mapping
            let e0 = sig[0usize].max(1.0e-4_f32).ln();
            let e1 = sig[1usize].max(1.0e-4_f32).ln();
            let e2 = sig[2usize].max(1.0e-4_f32).ln();
            let tr_e = e0 + e1 + e2;
            let mut en0 = 0.0_f32;
            let mut en1 = 0.0_f32;
            let mut en2 = 0.0_f32;
            if tr_e <= 0.0_f32 {
                let e_bar = tr_e / 3.0_f32;
                let eh0 = e0 - e_bar;
                let eh1 = e1 - e_bar;
                let eh2 = e2 - e_bar;
                let nh = (eh0 * eh0 + eh1 * eh1 + eh2 * eh2).sqrt();
                let dg = nh + ((3.0_f32 * lam0 + 2.0_f32 * mu0) / (2.0_f32 * mu0)) * alpha_dp * tr_e;
                if dg <= 0.0_f32 {
                    en0 = e0;
                    en1 = e1;
                    en2 = e2;
                } else if nh > 1.0e-7_f32 {
                    let s = dg / nh;
                    en0 = e0 - s * eh0;
                    en1 = e1 - s * eh1;
                    en2 = e2 - s * eh2;
                }
            }
            s_new[0usize] = en0.exp();
            s_new[1usize] = en1.exp();
            s_new[2usize] = en2.exp();
            let tr_en = en0 + en1 + en2;
            d0 = 2.0_f32 * mu0 * en0 + lam0 * tr_en;
            d1 = 2.0_f32 * mu0 * en1 + lam0 * tr_en;
            d2 = 2.0_f32 * mu0 * en2 + lam0 * tr_en;
        }

        for i in 0usize..3usize {
            for j in 0usize..3usize {
                p_ftau[(i * 3usize + j) * np_u + p] = u[i * 3usize] * s_new[0usize] * v[j * 3usize]
                    + u[i * 3usize + 1usize] * s_new[1usize] * v[j * 3usize + 1usize]
                    + u[i * 3usize + 2usize] * s_new[2usize] * v[j * 3usize + 2usize];
            }
        }
        p_ftau[9usize * np_u + p] =
            u[0usize] * d0 * u[0usize] + u[1usize] * d1 * u[1usize] + u[2usize] * d2 * u[2usize];
        p_ftau[10usize * np_u + p] =
            u[3usize] * d0 * u[3usize] + u[4usize] * d1 * u[4usize] + u[5usize] * d2 * u[5usize];
        p_ftau[11usize * np_u + p] =
            u[6usize] * d0 * u[6usize] + u[7usize] * d1 * u[7usize] + u[8usize] * d2 * u[8usize];
        p_ftau[12usize * np_u + p] =
            u[0usize] * d0 * u[3usize] + u[1usize] * d1 * u[4usize] + u[2usize] * d2 * u[5usize];
        p_ftau[13usize * np_u + p] =
            u[0usize] * d0 * u[6usize] + u[1usize] * d1 * u[7usize] + u[2usize] * d2 * u[8usize];
        p_ftau[14usize * np_u + p] =
            u[3usize] * d0 * u[6usize] + u[4usize] * d1 * u[7usize] + u[5usize] * d2 * u[8usize];
    }
}

/// Post-G2P particle-level rigid-body SDF non-penetration and Coulomb friction projection
/// (native f32 atomic wrench path). Prevents thin blades (thickness <= dx) from tunneling between
/// Eulerian grid nodes while conserving exact action-reaction impulses.
#[cube(launch_unchecked)]
pub fn mpm_particle_collide_native_kernel(
    p_xv: &mut [f32],
    p_mjp: &[f32],
    bodies: &[f32],
    wrenches: &[Atomic<f32>],
    sdf_data: &[f32],
    np: u32,
    n_bodies: u32,
    dt: f32,
    sub_elapsed: f32,
    dx: f32,
    bmin_x: f32,
    bmin_y: f32,
    bmin_z: f32,
    bmax_x: f32,
    bmax_y: f32,
    bmax_z: f32,
) {
    let p_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_128) + UNIT_POS;
    if p_u32 >= np {
        terminate!();
    }
    let np_u = np as usize;
    let p = p_u32 as usize;

    let mut px = p_xv[p];
    let mut py = p_xv[np_u + p];
    let mut pz = p_xv[2usize * np_u + p];
    let mut vx = p_xv[3usize * np_u + p];
    let mut vy = p_xv[4usize * np_u + p];
    let mut vz = p_xv[5usize * np_u + p];
    let mp = p_mjp[p];

    let xox = px - dt * vx;
    let xoy = py - dt * vy;
    let xoz = pz - dt * vz;

    let mut hit_any = false;
    let nb = n_bodies as usize;
    let mut bi = 0usize;
    while bi < nb {
        let (hit, imp_hit, npx, npy, npz, nvx, nvy, nvz, arm_x, arm_y) = project_particle_body_cube(
            xox,
            xoy,
            xoz,
            px,
            py,
            pz,
            vx,
            vy,
            vz,
            dt,
            dx,
            bodies,
            sdf_data,
            bi,
            sub_elapsed,
        );
        if hit {
            hit_any = true;
            if imp_hit {
                let base = bi * comptime!(BODY_STRIDE);
                let bpz = bodies[base + 3usize] + (sub_elapsed + dt) * bodies[base + 10usize];
                let arm_z = npz - bpz;
                let dpx = mp * (nvx - vx);
                let dpy = mp * (nvy - vy);
                let dpz = mp * (nvz - vz);
                let tqx = arm_y * dpz - arm_z * dpy;
                let tqy = arm_z * dpx - arm_x * dpz;
                let tqz = arm_x * dpy - arm_y * dpx;
                let wbase = bi * 6usize;
                wrenches[wbase].fetch_add(-dpx);
                wrenches[wbase + 1usize].fetch_add(-dpy);
                wrenches[wbase + 2usize].fetch_add(-dpz);
                wrenches[wbase + 3usize].fetch_add(-tqx);
                wrenches[wbase + 4usize].fetch_add(-tqy);
                wrenches[wbase + 5usize].fetch_add(-tqz);
                vx = nvx;
                vy = nvy;
                vz = nvz;
            }
            px = npx;
            py = npy;
            pz = npz;
        }
        bi += 1usize;
    }

    if hit_any {
        let pad = 1.0e-5_f32 * dx;
        p_xv[p] = px.clamp(bmin_x + pad, bmax_x - pad);
        p_xv[np_u + p] = py.clamp(bmin_y + pad, bmax_y - pad);
        p_xv[2usize * np_u + p] = pz.clamp(bmin_z + pad, bmax_z - pad);
        p_xv[3usize * np_u + p] = vx;
        p_xv[4usize * np_u + p] = vy;
        p_xv[5usize * np_u + p] = vz;
    }
}

/// Post-G2P particle-level rigid-body SDF non-penetration and Coulomb friction projection
/// (CAS atomic wrench path for WebGPU / Metal).
#[cube(launch_unchecked)]
pub fn mpm_particle_collide_cas_kernel(
    p_xv: &mut [f32],
    p_mjp: &[f32],
    bodies: &[f32],
    wrenches: &[Atomic<u32>],
    sdf_data: &[f32],
    np: u32,
    n_bodies: u32,
    dt: f32,
    sub_elapsed: f32,
    dx: f32,
    bmin_x: f32,
    bmin_y: f32,
    bmin_z: f32,
    bmax_x: f32,
    bmax_y: f32,
    bmax_z: f32,
) {
    let p_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_128) + UNIT_POS;
    if p_u32 >= np {
        terminate!();
    }
    let np_u = np as usize;
    let p = p_u32 as usize;

    let mut px = p_xv[p];
    let mut py = p_xv[np_u + p];
    let mut pz = p_xv[2usize * np_u + p];
    let mut vx = p_xv[3usize * np_u + p];
    let mut vy = p_xv[4usize * np_u + p];
    let mut vz = p_xv[5usize * np_u + p];
    let mp = p_mjp[p];

    let xox = px - dt * vx;
    let xoy = py - dt * vy;
    let xoz = pz - dt * vz;

    let mut hit_any = false;
    let nb = n_bodies as usize;
    let mut bi = 0usize;
    while bi < nb {
        let (hit, imp_hit, npx, npy, npz, nvx, nvy, nvz, arm_x, arm_y) = project_particle_body_cube(
            xox,
            xoy,
            xoz,
            px,
            py,
            pz,
            vx,
            vy,
            vz,
            dt,
            dx,
            bodies,
            sdf_data,
            bi,
            sub_elapsed,
        );
        if hit {
            hit_any = true;
            if imp_hit {
                let base = bi * comptime!(BODY_STRIDE);
                let bpz = bodies[base + 3usize] + (sub_elapsed + dt) * bodies[base + 10usize];
                let arm_z = npz - bpz;
                let dpx = mp * (nvx - vx);
                let dpy = mp * (nvy - vy);
                let dpz = mp * (nvz - vz);
                let tqx = arm_y * dpz - arm_z * dpy;
                let tqy = arm_z * dpx - arm_x * dpz;
                let tqz = arm_x * dpy - arm_y * dpx;
                let wbase = bi * 6usize;
                atomic_add_f32_cas(wrenches, wbase, -dpx);
                atomic_add_f32_cas(wrenches, wbase + 1usize, -dpy);
                atomic_add_f32_cas(wrenches, wbase + 2usize, -dpz);
                atomic_add_f32_cas(wrenches, wbase + 3usize, -tqx);
                atomic_add_f32_cas(wrenches, wbase + 4usize, -tqy);
                atomic_add_f32_cas(wrenches, wbase + 5usize, -tqz);
                vx = nvx;
                vy = nvy;
                vz = nvz;
            }
            px = npx;
            py = npy;
            pz = npz;
        }
        bi += 1usize;
    }

    if hit_any {
        let pad = 1.0e-5_f32 * dx;
        p_xv[p] = px.clamp(bmin_x + pad, bmax_x - pad);
        p_xv[np_u + p] = py.clamp(bmin_y + pad, bmax_y - pad);
        p_xv[2usize * np_u + p] = pz.clamp(bmin_z + pad, bmax_z - pad);
        p_xv[3usize * np_u + p] = vx;
        p_xv[4usize * np_u + p] = vy;
        p_xv[5usize * np_u + p] = vz;
    }
}

#[cube]
fn clean_speed_sq_bits(v2: f32) -> u32 {
    let bits = u32::reinterpret(v2);
    let is_zero = v2 == 0.0_f32;
    let is_bad = !is_zero && (((bits & 0x7F80_0000_u32) == 0x7F80_0000_u32) || ((bits & 0x8000_0000_u32) != 0u32));
    if is_bad {
        comptime!(NON_FINITE_SENTINEL_BITS)
    } else if is_zero {
        0u32
    } else {
        bits
    }
}

#[cube]
fn encode_ordered_f32_bits(v: f32) -> u32 {
    let bits = u32::reinterpret(v);
    if (bits & 0x7F80_0000_u32) == 0x7F80_0000_u32 {
        0u32
    } else if (bits & 0x8000_0000_u32) == 0u32 {
        bits ^ 0x8000_0000_u32
    } else {
        bits ^ 0xFFFF_FFFF_u32
    }
}

#[inline]
fn decode_ordered_u32(ord: u32) -> f32 {
    let bits = if (ord & 0x8000_0000) != 0 { ord ^ 0x8000_0000 } else { !ord };
    f32::from_bits(bits)
}

#[cube]
fn mpm_particle_thermo_metrics(
    p_ftau: &[f32],
    p_mjp: &[f32],
    tid: usize,
    np_u: usize,
    vol0: f32,
    mu0: f32,
    lam0: f32,
    bulk: f32,
    #[comptime] mat_code: u32,
) -> (f32, f32, f32) {
    let mp = p_mjp[tid];
    let jp = p_mjp[np_u + tid].max(0.05_f32);
    let mut j_tot = jp;
    let mut press = 0.0_f32;
    let mut eps_p = 0.0_f32;
    if comptime!(mat_code == MAT_SAND || mat_code == MAT_SNOW) {
        let f0 = p_ftau[tid];
        let f1 = p_ftau[np_u + tid];
        let f2 = p_ftau[2usize * np_u + tid];
        let f3 = p_ftau[3usize * np_u + tid];
        let f4 = p_ftau[4usize * np_u + tid];
        let f5 = p_ftau[5usize * np_u + tid];
        let f6 = p_ftau[6usize * np_u + tid];
        let f7 = p_ftau[7usize * np_u + tid];
        let f8 = p_ftau[8usize * np_u + tid];
        let det_e = (f0 * (f4 * f8 - f5 * f7) - f1 * (f3 * f8 - f5 * f6) + f2 * (f3 * f7 - f4 * f6)).max(0.05_f32);
        j_tot = (det_e * jp).max(0.05_f32);
        let tr_tau = p_ftau[9usize * np_u + tid] + p_ftau[10usize * np_u + tid] + p_ftau[11usize * np_u + tid];
        press = -tr_tau / (3.0_f32 * j_tot);
        eps_p = jp.ln().abs();
    } else if comptime!(mat_code == MAT_SOFT_SOLID) {
        let f0 = p_ftau[tid];
        let f1 = p_ftau[np_u + tid];
        let f2 = p_ftau[2usize * np_u + tid];
        let f3 = p_ftau[3usize * np_u + tid];
        let f4 = p_ftau[4usize * np_u + tid];
        let f5 = p_ftau[5usize * np_u + tid];
        let f6 = p_ftau[6usize * np_u + tid];
        let f7 = p_ftau[7usize * np_u + tid];
        let f8 = p_ftau[8usize * np_u + tid];
        let det_e = (f0 * (f4 * f8 - f5 * f7) - f1 * (f3 * f8 - f5 * f6) + f2 * (f3 * f7 - f4 * f6)).max(0.05_f32);
        j_tot = det_e;
        let f_fro2 = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3 + f4 * f4 + f5 * f5 + f6 * f6 + f7 * f7 + f8 * f8;
        let tr_tau = mu0 * (f_fro2 - 3.0_f32) + 3.0_f32 * lam0 * det_e.ln();
        press = -tr_tau / (3.0_f32 * det_e);
    } else {
        let jv = jp.max(0.1_f32);
        j_tot = jv;
        let j2 = jv * jv;
        let j4 = j2 * j2;
        let inv_j7 = 1.0_f32 / (j4 * j2 * jv);
        press = ((bulk / 7.0_f32) * (inv_j7 - 1.0_f32)).max(0.0_f32);
    }
    let rho_p = if vol0 > 0.0_f32 { mp / (vol0 * j_tot) } else { 0.0_f32 };
    (press, rho_p, eps_p)
}

#[cube(launch_unchecked)]
pub fn mpm_stats_native_kernel(
    p_xv: &[f32],
    p_ftau: &[f32],
    p_mjp: &[f32],
    stats_sums: &[Atomic<f32>],
    stats_max_v2: &[Atomic<u32>],
    np: u32,
    vol0: f32,
    mu0: f32,
    lam0: f32,
    bulk: f32,
    #[comptime] mat_code: u32,
) {
    let np_u = np as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_m = 0.0_f32;
    let mut l_ke = 0.0_f32;
    let mut l_mx = 0.0_f32;
    let mut l_my = 0.0_f32;
    let mut l_mz = 0.0_f32;
    let mut l_sp = 0.0_f32;
    let mut l_srho = 0.0_f32;
    let mut l_mv2 = 0u32;
    let mut l_minx = 0u32;
    let mut l_miny = 0u32;
    let mut l_minz = 0u32;
    let mut l_maxx = 0u32;
    let mut l_maxy = 0u32;
    let mut l_maxz = 0u32;
    let mut l_mep = 0u32;

    while tid < np_u {
        let px = p_xv[tid];
        let py = p_xv[np_u + tid];
        let pz = p_xv[2usize * np_u + tid];
        let vx = p_xv[3usize * np_u + tid];
        let vy = p_xv[4usize * np_u + tid];
        let vz = p_xv[5usize * np_u + tid];
        let mp = p_mjp[tid];
        let v2 = vx * vx + vy * vy + vz * vz;

        l_m += mp;
        l_ke += 0.5_f32 * mp * v2;
        l_mx += mp * px;
        l_my += mp * py;
        l_mz += mp * pz;
        let (press, rho_p, eps_p) = mpm_particle_thermo_metrics(p_ftau, p_mjp, tid, np_u, vol0, mu0, lam0, bulk, mat_code);
        l_sp += press;
        l_srho += rho_p;
        let b = clean_speed_sq_bits(v2);
        if b > l_mv2 {
            l_mv2 = b;
        }
        let b_ep = clean_speed_sq_bits(eps_p);
        if b_ep > l_mep {
            l_mep = b_ep;
        }
        let b_minx = encode_ordered_f32_bits(-px);
        if b_minx > l_minx {
            l_minx = b_minx;
        }
        let b_miny = encode_ordered_f32_bits(-py);
        if b_miny > l_miny {
            l_miny = b_miny;
        }
        let b_minz = encode_ordered_f32_bits(-pz);
        if b_minz > l_minz {
            l_minz = b_minz;
        }
        let b_maxx = encode_ordered_f32_bits(px);
        if b_maxx > l_maxx {
            l_maxx = b_maxx;
        }
        let b_maxy = encode_ordered_f32_bits(py);
        if b_maxy > l_maxy {
            l_maxy = b_maxy;
        }
        let b_maxz = encode_ordered_f32_bits(pz);
        if b_maxz > l_maxz {
            l_maxz = b_maxz;
        }
        tid += total_threads;
    }

    let mut sh_f = Shared::<[f32]>::new_slice(1792usize);
    let mut sh_u = Shared::<[u32]>::new_slice(2048usize);
    let up = UNIT_POS as usize;
    sh_f[up] = l_m;
    sh_f[256usize + up] = l_ke;
    sh_f[512usize + up] = l_mx;
    sh_f[768usize + up] = l_my;
    sh_f[1024usize + up] = l_mz;
    sh_f[1280usize + up] = l_sp;
    sh_f[1536usize + up] = l_srho;
    sh_u[up] = l_mv2;
    sh_u[256usize + up] = l_minx;
    sh_u[512usize + up] = l_miny;
    sh_u[768usize + up] = l_minz;
    sh_u[1024usize + up] = l_maxx;
    sh_u[1280usize + up] = l_maxy;
    sh_u[1536usize + up] = l_maxz;
    sh_u[1792usize + up] = l_mep;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            let oth = up + stride;
            sh_f[up] += sh_f[oth];
            sh_f[256usize + up] += sh_f[256usize + oth];
            sh_f[512usize + up] += sh_f[512usize + oth];
            sh_f[768usize + up] += sh_f[768usize + oth];
            sh_f[1024usize + up] += sh_f[1024usize + oth];
            sh_f[1280usize + up] += sh_f[1280usize + oth];
            sh_f[1536usize + up] += sh_f[1536usize + oth];
            let ob0 = sh_u[oth];
            if ob0 > sh_u[up] {
                sh_u[up] = ob0;
            }
            let ob1 = sh_u[256usize + oth];
            if ob1 > sh_u[256usize + up] {
                sh_u[256usize + up] = ob1;
            }
            let ob2 = sh_u[512usize + oth];
            if ob2 > sh_u[512usize + up] {
                sh_u[512usize + up] = ob2;
            }
            let ob3 = sh_u[768usize + oth];
            if ob3 > sh_u[768usize + up] {
                sh_u[768usize + up] = ob3;
            }
            let ob4 = sh_u[1024usize + oth];
            if ob4 > sh_u[1024usize + up] {
                sh_u[1024usize + up] = ob4;
            }
            let ob5 = sh_u[1280usize + oth];
            if ob5 > sh_u[1280usize + up] {
                sh_u[1280usize + up] = ob5;
            }
            let ob6 = sh_u[1536usize + oth];
            if ob6 > sh_u[1536usize + up] {
                sh_u[1536usize + up] = ob6;
            }
            let ob7 = sh_u[1792usize + oth];
            if ob7 > sh_u[1792usize + up] {
                sh_u[1792usize + up] = ob7;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        stats_sums[0usize].fetch_add(sh_f[0usize]);
        stats_sums[1usize].fetch_add(sh_f[256usize]);
        stats_sums[2usize].fetch_add(sh_f[512usize]);
        stats_sums[3usize].fetch_add(sh_f[768usize]);
        stats_sums[4usize].fetch_add(sh_f[1024usize]);
        stats_sums[5usize].fetch_add(sh_f[1280usize]);
        stats_sums[6usize].fetch_add(sh_f[1536usize]);
        stats_max_v2[0usize].fetch_max(sh_u[0usize]);
        stats_max_v2[1usize].fetch_max(sh_u[256usize]);
        stats_max_v2[2usize].fetch_max(sh_u[512usize]);
        stats_max_v2[3usize].fetch_max(sh_u[768usize]);
        stats_max_v2[4usize].fetch_max(sh_u[1024usize]);
        stats_max_v2[5usize].fetch_max(sh_u[1280usize]);
        stats_max_v2[6usize].fetch_max(sh_u[1536usize]);
        stats_max_v2[7usize].fetch_max(sh_u[1792usize]);
    }
}

#[cube(launch_unchecked)]
pub fn mpm_stats_cas_kernel(
    p_xv: &[f32],
    p_ftau: &[f32],
    p_mjp: &[f32],
    stats_sums: &[Atomic<u32>],
    stats_max_v2: &[Atomic<u32>],
    np: u32,
    vol0: f32,
    mu0: f32,
    lam0: f32,
    bulk: f32,
    #[comptime] mat_code: u32,
) {
    let np_u = np as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_m = 0.0_f32;
    let mut l_ke = 0.0_f32;
    let mut l_mx = 0.0_f32;
    let mut l_my = 0.0_f32;
    let mut l_mz = 0.0_f32;
    let mut l_sp = 0.0_f32;
    let mut l_srho = 0.0_f32;
    let mut l_mv2 = 0u32;
    let mut l_minx = 0u32;
    let mut l_miny = 0u32;
    let mut l_minz = 0u32;
    let mut l_maxx = 0u32;
    let mut l_maxy = 0u32;
    let mut l_maxz = 0u32;
    let mut l_mep = 0u32;

    while tid < np_u {
        let px = p_xv[tid];
        let py = p_xv[np_u + tid];
        let pz = p_xv[2usize * np_u + tid];
        let vx = p_xv[3usize * np_u + tid];
        let vy = p_xv[4usize * np_u + tid];
        let vz = p_xv[5usize * np_u + tid];
        let mp = p_mjp[tid];
        let v2 = vx * vx + vy * vy + vz * vz;

        l_m += mp;
        l_ke += 0.5_f32 * mp * v2;
        l_mx += mp * px;
        l_my += mp * py;
        l_mz += mp * pz;
        let (press, rho_p, eps_p) = mpm_particle_thermo_metrics(p_ftau, p_mjp, tid, np_u, vol0, mu0, lam0, bulk, mat_code);
        l_sp += press;
        l_srho += rho_p;
        let b = clean_speed_sq_bits(v2);
        if b > l_mv2 {
            l_mv2 = b;
        }
        let b_ep = clean_speed_sq_bits(eps_p);
        if b_ep > l_mep {
            l_mep = b_ep;
        }
        let b_minx = encode_ordered_f32_bits(-px);
        if b_minx > l_minx {
            l_minx = b_minx;
        }
        let b_miny = encode_ordered_f32_bits(-py);
        if b_miny > l_miny {
            l_miny = b_miny;
        }
        let b_minz = encode_ordered_f32_bits(-pz);
        if b_minz > l_minz {
            l_minz = b_minz;
        }
        let b_maxx = encode_ordered_f32_bits(px);
        if b_maxx > l_maxx {
            l_maxx = b_maxx;
        }
        let b_maxy = encode_ordered_f32_bits(py);
        if b_maxy > l_maxy {
            l_maxy = b_maxy;
        }
        let b_maxz = encode_ordered_f32_bits(pz);
        if b_maxz > l_maxz {
            l_maxz = b_maxz;
        }
        tid += total_threads;
    }

    let mut sh_f = Shared::<[f32]>::new_slice(1792usize);
    let mut sh_u = Shared::<[u32]>::new_slice(2048usize);
    let up = UNIT_POS as usize;
    sh_f[up] = l_m;
    sh_f[256usize + up] = l_ke;
    sh_f[512usize + up] = l_mx;
    sh_f[768usize + up] = l_my;
    sh_f[1024usize + up] = l_mz;
    sh_f[1280usize + up] = l_sp;
    sh_f[1536usize + up] = l_srho;
    sh_u[up] = l_mv2;
    sh_u[256usize + up] = l_minx;
    sh_u[512usize + up] = l_miny;
    sh_u[768usize + up] = l_minz;
    sh_u[1024usize + up] = l_maxx;
    sh_u[1280usize + up] = l_maxy;
    sh_u[1536usize + up] = l_maxz;
    sh_u[1792usize + up] = l_mep;
    sync_cube();

    let mut stride = 128usize;
    while stride > 0usize {
        if up < stride {
            let oth = up + stride;
            sh_f[up] += sh_f[oth];
            sh_f[256usize + up] += sh_f[256usize + oth];
            sh_f[512usize + up] += sh_f[512usize + oth];
            sh_f[768usize + up] += sh_f[768usize + oth];
            sh_f[1024usize + up] += sh_f[1024usize + oth];
            sh_f[1280usize + up] += sh_f[1280usize + oth];
            sh_f[1536usize + up] += sh_f[1536usize + oth];
            let ob0 = sh_u[oth];
            if ob0 > sh_u[up] {
                sh_u[up] = ob0;
            }
            let ob1 = sh_u[256usize + oth];
            if ob1 > sh_u[256usize + up] {
                sh_u[256usize + up] = ob1;
            }
            let ob2 = sh_u[512usize + oth];
            if ob2 > sh_u[512usize + up] {
                sh_u[512usize + up] = ob2;
            }
            let ob3 = sh_u[768usize + oth];
            if ob3 > sh_u[768usize + up] {
                sh_u[768usize + up] = ob3;
            }
            let ob4 = sh_u[1024usize + oth];
            if ob4 > sh_u[1024usize + up] {
                sh_u[1024usize + up] = ob4;
            }
            let ob5 = sh_u[1280usize + oth];
            if ob5 > sh_u[1280usize + up] {
                sh_u[1280usize + up] = ob5;
            }
            let ob6 = sh_u[1536usize + oth];
            if ob6 > sh_u[1536usize + up] {
                sh_u[1536usize + up] = ob6;
            }
            let ob7 = sh_u[1792usize + oth];
            if ob7 > sh_u[1792usize + up] {
                sh_u[1792usize + up] = ob7;
            }
        }
        sync_cube();
        stride /= 2usize;
    }

    if UNIT_POS == 0u32 {
        atomic_add_f32_cas(stats_sums, 0usize, sh_f[0usize]);
        atomic_add_f32_cas(stats_sums, 1usize, sh_f[256usize]);
        atomic_add_f32_cas(stats_sums, 2usize, sh_f[512usize]);
        atomic_add_f32_cas(stats_sums, 3usize, sh_f[768usize]);
        atomic_add_f32_cas(stats_sums, 4usize, sh_f[1024usize]);
        atomic_add_f32_cas(stats_sums, 5usize, sh_f[1280usize]);
        atomic_add_f32_cas(stats_sums, 6usize, sh_f[1536usize]);
        stats_max_v2[0usize].fetch_max(sh_u[0usize]);
        stats_max_v2[1usize].fetch_max(sh_u[256usize]);
        stats_max_v2[2usize].fetch_max(sh_u[512usize]);
        stats_max_v2[3usize].fetch_max(sh_u[768usize]);
        stats_max_v2[4usize].fetch_max(sh_u[1024usize]);
        stats_max_v2[5usize].fetch_max(sh_u[1280usize]);
        stats_max_v2[6usize].fetch_max(sh_u[1536usize]);
        stats_max_v2[7usize].fetch_max(sh_u[1792usize]);
    }
}

/// GPU MLS-MPM simulation state powered by CubeCL `0.11.4`.
pub struct MpmGpuEngine {
    pub device: DeviceInfo,
    pub caps: DeviceCapabilities,
    client: Client,
    pub params: MpmParams,
    pub cfg: DerivedConfig,
    pub t: f64,
    pub total_substeps: u64,
    pub np: usize,
    pub vol0: f32,
    pub last_max_speed: f64,
    p_xv: Handle,
    p_c: Handle,
    p_ftau: Handle,
    p_ftau_len: usize,
    p_mjp: Handle,
    grid: Handle,
    pcg_r: Handle,
    pcg_p: Handle,
    pcg_q: Handle,
    pcg_diag_cm: Handle,
    cell_stress: Handle,
    cell_hg_a: Handle,
    cell_hg_b: Handle,
    pcg_reduce: Handle,
    pcg_scalars: Handle,
    pos_snap_buf: Handle,
    pos_snap_cap: usize,
    bodies_buf: Handle,
    bodies_cap: usize,
    wrenches_buf: Handle,
    wrenches_cap: usize,
    sdf_data_buf: Handle,
    sdf_data_len: usize,
    registered_sdf_values: Vec<f32>,
    registered_sdf_meta: Vec<([f32; 3], f32, [u32; 3], u32)>,
    stats_sums: Handle,
    stats_max_v2: Handle,
}

impl MpmGpuEngine {
    /// Initializes GPU buffers and seeds particles on the selected CubeCL device.
    pub fn new(params: MpmParams, device_id: i32, require_gpu: bool) -> Result<Self, String> {
        let devices = crate::gpu_rt::enumerate_devices()?;
        let dev = select_device(&devices, device_id, require_gpu)?;
        Self::new_on_device(params, &dev)
    }

    pub fn new_on_device(params: MpmParams, dev: &DeviceInfo) -> Result<Self, String> {
        let cfg = params.validate_and_derive()?;
        let (pts, vol0_f64) = params.seed_box_particles()?;
        let np = pts.len();

        let client = init_client(dev)?;
        let caps = refine_capabilities(&dev.capabilities, &client);

        let has_tau_cache = matches!(params.material, MaterialKind::Sand | MaterialKind::Snow);
        let p_ftau_len = if has_tau_cache { 15usize * np } else { 9usize * np };
        let grid_bytes = (4usize * cfg.n_nodes * 4) as u64;
        let imp_max_bytes =
            if params.solver_mode == SolverMode::Implicit { (6usize * cfg.n_nodes * 4) as u64 } else { 0 };
        let max_part_bytes = (p_ftau_len.max(9 * np) * 4) as u64;
        if caps.max_storage_buffer_binding_size > 0
            && (grid_bytes.max(imp_max_bytes) > caps.max_storage_buffer_binding_size
                || max_part_bytes > caps.max_storage_buffer_binding_size)
        {
            return Err(format!(
                "buffer size exceeds adapter max_storage_buffer_binding_size ({} MB)",
                caps.max_storage_buffer_binding_size / (1024 * 1024)
            ));
        }

        let mut xv = vec![0.0_f32; 6 * np];
        let v0 = params.init_vel;
        for (i, p) in pts.iter().enumerate() {
            xv[i] = p[0] as f32;
            xv[np + i] = p[1] as f32;
            xv[2 * np + i] = p[2] as f32;
            xv[3 * np + i] = v0[0] as f32;
            xv[4 * np + i] = v0[1] as f32;
            xv[5 * np + i] = v0[2] as f32;
        }
        let c_buf = vec![0.0_f32; 9 * np];
        let mut ftau_buf = vec![0.0_f32; p_ftau_len];
        for i in 0..np {
            ftau_buf[i] = 1.0_f32;
            ftau_buf[4 * np + i] = 1.0_f32;
            ftau_buf[8 * np + i] = 1.0_f32;
        }
        let mp = (params.rho * vol0_f64) as f32;
        let mut mjp = vec![1.0_f32; 2 * np];
        for m in &mut mjp[..np] {
            *m = mp;
        }

        let grid_host = vec![0.0_f32; 4 * cfg.n_nodes];
        let is_imp = params.solver_mode == SolverMode::Implicit;
        let imp_3 = if is_imp { 3 * cfg.n_nodes } else { 1 };
        let imp_2 = if is_imp { 2 * cfg.n_nodes } else { 1 };
        let imp_6 = if is_imp { 6 * cfg.n_nodes } else { 1 };
        let bodies_cap = 16usize;
        let bodies_host = vec![0.0_f32; bodies_cap * BODY_STRIDE];
        let wrenches_host = vec![0.0_f32; bodies_cap * 6];
        let sdf_dummy = vec![1.0_f32; 8];
        let stats_sums_host = vec![0.0_f32; 7];
        let stats_max_host = vec![0u32; 8];
        let pos_snap_cap = np.min(crate::protocol::MAX_SNAPSHOT_PARTICLES).max(1);

        let p_xv = HostStaging::upload_slice(&client, &xv);
        let p_c = HostStaging::upload_slice(&client, &c_buf);
        let p_ftau = HostStaging::upload_slice(&client, &ftau_buf);
        let p_mjp = HostStaging::upload_slice(&client, &mjp);
        let grid = HostStaging::upload_slice(&client, &grid_host);
        let pcg_r = client.empty(imp_3 * std::mem::size_of::<f32>());
        let pcg_p = client.empty(imp_3 * std::mem::size_of::<f32>());
        let pcg_q = client.empty(imp_3 * std::mem::size_of::<f32>());
        let pcg_diag_cm = client.empty(imp_2 * std::mem::size_of::<f32>());
        let cell_stress = client.empty(imp_6 * std::mem::size_of::<f32>());
        let cell_hg_a = client.empty(imp_6 * std::mem::size_of::<f32>());
        let cell_hg_b = client.empty(imp_6 * std::mem::size_of::<f32>());
        let pcg_reduce = HostStaging::upload_slice(&client, &[0.0_f32; 6]);
        let pcg_scalars = HostStaging::upload_slice(&client, &[0.0_f32; 4]);
        let pos_snap_buf = client.empty(pos_snap_cap * 3 * std::mem::size_of::<f32>());
        let bodies_buf = HostStaging::upload_slice(&client, &bodies_host);
        let wrenches_buf = HostStaging::upload_slice(&client, &wrenches_host);
        let sdf_data_buf = HostStaging::upload_slice(&client, &sdf_dummy);
        let stats_sums = HostStaging::upload_slice(&client, &stats_sums_host);
        let stats_max_v2 = HostStaging::upload_slice(&client, &stats_max_host);

        let last_max_speed = (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]).sqrt();

        Ok(Self {
            device: dev.clone(),
            caps,
            client,
            params,
            cfg,
            t: 0.0,
            total_substeps: 0,
            np,
            vol0: vol0_f64 as f32,
            last_max_speed,
            p_xv,
            p_c,
            p_ftau,
            p_ftau_len,
            p_mjp,
            grid,
            pcg_r,
            pcg_p,
            pcg_q,
            pcg_diag_cm,
            cell_stress,
            cell_hg_a,
            cell_hg_b,
            pcg_reduce,
            pcg_scalars,
            pos_snap_buf,
            pos_snap_cap,
            bodies_buf,
            bodies_cap,
            wrenches_buf,
            wrenches_cap: bodies_cap,
            sdf_data_buf,
            sdf_data_len: sdf_dummy.len(),
            registered_sdf_values: Vec::new(),
            registered_sdf_meta: Vec::new(),
            stats_sums,
            stats_max_v2,
        })
    }

    /// Registers static body-local triangle-mesh SDF grids once on the GPU device.
    pub fn register_mesh_sdfs(&mut self, sdfs: Vec<MeshSdfGrid>) -> Result<(), String> {
        let mut flat = Vec::<f32>::new();
        let mut meta = Vec::with_capacity(sdfs.len());
        for g in &sdfs {
            g.validate()?;
            let off = flat.len() as u32;
            flat.extend_from_slice(&g.values);
            meta.push((
                [g.origin[0] as f32, g.origin[1] as f32, g.origin[2] as f32],
                g.h as f32,
                [g.dims[0] as u32, g.dims[1] as u32, g.dims[2] as u32],
                off,
            ));
        }
        if flat.is_empty() {
            flat.resize(8, 1.0_f32);
        }
        self.sdf_data_buf = HostStaging::upload_slice(&self.client, &flat);
        self.sdf_data_len = flat.len();
        self.registered_sdf_values = flat;
        self.registered_sdf_meta = meta;
        Ok(())
    }

    /// Advances over macro interval `dt` [s] on GPU and reads back compact summary + wrenches.
    pub fn step_macro(&mut self, dt: f64, bodies: &[RigidBodyState]) -> Result<(StepStats, Vec<RigidWrench>), String> {
        if !(dt.is_finite() && dt >= 0.0) {
            return Err("step dt must be finite and >= 0".into());
        }
        if dt == 0.0 {
            let stats = self.read_stats(0)?;
            let wrenches = bodies.iter().map(|b| RigidWrench { id: b.id, force: [0.0; 3], torque: [0.0; 3] }).collect();
            return Ok((stats, wrenches));
        }

        let nb = bodies.len();
        if nb > self.bodies_cap {
            self.bodies_cap = nb.next_power_of_two();
            self.bodies_buf = HostStaging::upload_slice(&self.client, &vec![0.0_f32; self.bodies_cap * BODY_STRIDE]);
            self.wrenches_cap = self.bodies_cap;
            self.wrenches_buf = HostStaging::upload_slice(&self.client, &vec![0.0_f32; self.wrenches_cap * 6]);
        }

        // Clear wrench & stats accumulators
        self.clear_accumulators(nb);

        let body_max_v = bodies
            .iter()
            .map(|b| (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt())
            .fold(0.0_f64, f64::max);
        let (n_sub, dt_sub) = self.params.substeps_for(&self.cfg, dt, self.last_max_speed.max(body_max_v));
        let dt_f32 = dt_sub as f32;
        let dx_f32 = self.params.dx as f32;
        let inv_dx = 1.0_f32 / dx_f32;
        let [nx, ny, nz] = [self.cfg.dims[0] as u32, self.cfg.dims[1] as u32, self.cfg.dims[2] as u32];
        let n_nodes = self.cfg.n_nodes;
        let mat_code = material_code(self.params.material);
        let native_f32_atomic = self.caps.shader_float32_atomic;

        // Resolve per-body mesh SDF metadata (pre-registered or inline)
        let has_inline_sdf = bodies.iter().any(|b| b.kind == RigidBodyKind::MeshSdf && b.mesh_sdf.is_some());
        let mut step_sdf_meta: Vec<([f32; 3], f32, [u32; 3], u32)> = vec![([0.0; 3], 1.0, [0; 3], 0); nb];
        let (active_sdf_buf, active_sdf_len) = if has_inline_sdf {
            let mut combined = self.registered_sdf_values.clone();
            for (bi, b) in bodies.iter().enumerate() {
                if b.kind == RigidBodyKind::MeshSdf {
                    if let Some(g) = &b.mesh_sdf {
                        g.validate()?;
                        let off = combined.len() as u32;
                        combined.extend_from_slice(&g.values);
                        step_sdf_meta[bi] = (
                            [g.origin[0] as f32, g.origin[1] as f32, g.origin[2] as f32],
                            g.h as f32,
                            [g.dims[0] as u32, g.dims[1] as u32, g.dims[2] as u32],
                            off,
                        );
                    } else if let Some(id) = b.mesh_sdf_id
                        && let Some(&m) = self.registered_sdf_meta.get(id as usize)
                    {
                        step_sdf_meta[bi] = m;
                    }
                }
            }
            if combined.is_empty() {
                combined.resize(8, 1.0_f32);
            }
            let len = combined.len();
            let h = HostStaging::upload_slice(&self.client, &combined);
            (h, len)
        } else {
            for (bi, b) in bodies.iter().enumerate() {
                if b.kind == RigidBodyKind::MeshSdf
                    && let Some(id) = b.mesh_sdf_id
                    && let Some(&m) = self.registered_sdf_meta.get(id as usize)
                {
                    step_sdf_meta[bi] = m;
                }
            }
            (self.sdf_data_buf.clone(), self.sdf_data_len)
        };

        // Upload body state ONCE per macro step; substep kinematics advance on-device.
        if nb > 0 {
            let mut body_packed = vec![0.0_f32; nb * BODY_STRIDE];
            pack_bodies(bodies, &step_sdf_meta, &mut body_packed);
            HostStaging::write_bytes(&self.client, &self.bodies_buf, bytemuck::cast_slice(&body_packed));
        }

        let is_implicit = self.params.solver_mode == SolverMode::Implicit;
        let inv_dx2 = inv_dx * inv_dx;
        let visc_alpha = if self.params.material == MaterialKind::Viscous && self.params.viscosity > 0.0 {
            dt_f32 * (self.params.viscosity as f32) * inv_dx2 / (self.params.rho as f32)
        } else {
            0.0_f32
        };
        let alpha_mu = dt_f32 * dt_f32 * (self.cfg.implicit_shear_speed_sq as f32) * inv_dx2 + visc_alpha;
        let alpha_lam = dt_f32 * dt_f32 * (self.cfg.implicit_lame_speed_sq as f32) * inv_dx2;
        let alpha_hg = 0.25_f32 * (2.0_f32 * alpha_mu + alpha_lam);
        let vel_ready: u32 = if is_implicit && (alpha_mu > 0.0_f32 || alpha_lam > 0.0_f32) { 1 } else { 0 };
        let d_unit = (4.0_f32 * alpha_mu + alpha_lam) / 16.0_f32 + 0.5_f32 * alpha_hg;
        let max_wg = self.caps.max_workgroups_per_dim.clamp(1, MAX_GRID_X);
        let n_groups_grid = (n_nodes as u32).div_ceil(WORKGROUP_256).clamp(1, max_wg);
        let cc_red = CubeCount::Static(n_groups_grid, 1, 1);
        let cd_red = CubeDim::new_1d(WORKGROUP_256);

        for sub in 0..n_sub {
            // 1. Clear grid (4 * n_nodes floats)
            let grid_len = (4 * n_nodes) as u32;
            let (cc_clr, cd_clr) = linear_dispatch_256(grid_len);
            unsafe {
                mpm_clear_f32_kernel::launch_unchecked(
                    &self.client,
                    cc_clr,
                    cd_clr,
                    BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                    grid_len,
                );
            }

            // 2. P2G scatter
            let (cc_p, cd_p) = linear_dispatch_128(self.np as u32);
            unsafe {
                if native_f32_atomic {
                    mpm_p2g_native_kernel::launch_unchecked(
                        &self.client,
                        cc_p.clone(),
                        cd_p,
                        BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                        BufferArg::from_raw_parts(self.p_c.clone(), 9 * self.np),
                        BufferArg::from_raw_parts(self.p_ftau.clone(), self.p_ftau_len),
                        BufferArg::from_raw_parts(self.p_mjp.clone(), 2 * self.np),
                        BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                        self.np as u32,
                        nx,
                        ny,
                        nz,
                        dt_f32,
                        dx_f32,
                        inv_dx,
                        self.cfg.origin[0] as f32,
                        self.cfg.origin[1] as f32,
                        self.cfg.origin[2] as f32,
                        self.vol0,
                        self.cfg.mu0 as f32,
                        self.cfg.lam0 as f32,
                        self.cfg.bulk as f32,
                        self.params.viscosity as f32,
                        mat_code,
                    );
                } else {
                    mpm_p2g_cas_kernel::launch_unchecked(
                        &self.client,
                        cc_p.clone(),
                        cd_p,
                        BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                        BufferArg::from_raw_parts(self.p_c.clone(), 9 * self.np),
                        BufferArg::from_raw_parts(self.p_ftau.clone(), self.p_ftau_len),
                        BufferArg::from_raw_parts(self.p_mjp.clone(), 2 * self.np),
                        BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                        self.np as u32,
                        nx,
                        ny,
                        nz,
                        dt_f32,
                        dx_f32,
                        inv_dx,
                        self.cfg.origin[0] as f32,
                        self.cfg.origin[1] as f32,
                        self.cfg.origin[2] as f32,
                        self.vol0,
                        self.cfg.mu0 as f32,
                        self.cfg.lam0 as f32,
                        self.cfg.bulk as f32,
                        self.params.viscosity as f32,
                        mat_code,
                    );
                }
            }

            // 3. Optional implicit backward-Euler grid momentum solve (rotationally-invariant Q1 Jacobi-PCG)
            if vel_ready != 0 {
                self.solve_implicit_gpu(
                    nx,
                    ny,
                    nz,
                    n_nodes,
                    dt_f32,
                    alpha_mu,
                    alpha_lam,
                    alpha_hg,
                    d_unit,
                    cc_red.clone(),
                    cd_red,
                )?;
            }

            // 3b. Grid update + SDF collision (analytic & MeshSdf) + wall BCs
            let (cc_g, cd_g) = linear_dispatch_128(n_nodes as u32);
            let b_len = self.bodies_cap * BODY_STRIDE;
            let w_len = self.wrenches_cap * 6;
            let sub_elapsed = (sub as f32) * dt_f32;
            unsafe {
                if native_f32_atomic {
                    mpm_grid_update_native_kernel::launch_unchecked(
                        &self.client,
                        cc_g,
                        cd_g,
                        BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                        BufferArg::from_raw_parts(self.bodies_buf.clone(), b_len),
                        BufferArg::from_raw_parts(self.wrenches_buf.clone(), w_len),
                        BufferArg::from_raw_parts(active_sdf_buf.clone(), active_sdf_len),
                        nx,
                        ny,
                        nz,
                        nb as u32,
                        dt_f32,
                        sub_elapsed,
                        dx_f32,
                        self.cfg.origin[0] as f32,
                        self.cfg.origin[1] as f32,
                        self.cfg.origin[2] as f32,
                        self.params.gravity[0] as f32,
                        self.params.gravity[1] as f32,
                        self.params.gravity[2] as f32,
                        self.cfg.wall_friction as f32,
                        self.cfg.side_wall_friction as f32,
                        self.cfg.floor_face as u32,
                        vel_ready,
                    );
                } else {
                    mpm_grid_update_cas_kernel::launch_unchecked(
                        &self.client,
                        cc_g,
                        cd_g,
                        BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                        BufferArg::from_raw_parts(self.bodies_buf.clone(), b_len),
                        BufferArg::from_raw_parts(self.wrenches_buf.clone(), w_len),
                        BufferArg::from_raw_parts(active_sdf_buf.clone(), active_sdf_len),
                        nx,
                        ny,
                        nz,
                        nb as u32,
                        dt_f32,
                        sub_elapsed,
                        dx_f32,
                        self.cfg.origin[0] as f32,
                        self.cfg.origin[1] as f32,
                        self.cfg.origin[2] as f32,
                        self.params.gravity[0] as f32,
                        self.params.gravity[1] as f32,
                        self.params.gravity[2] as f32,
                        self.cfg.wall_friction as f32,
                        self.cfg.side_wall_friction as f32,
                        self.cfg.floor_face as u32,
                        vel_ready,
                    );
                }
            }

            // 4. G2P gather + advection + constitutive return mapping & tau cache
            unsafe {
                mpm_g2p_kernel::launch_unchecked(
                    &self.client,
                    cc_p,
                    cd_p,
                    BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                    BufferArg::from_raw_parts(self.p_c.clone(), 9 * self.np),
                    BufferArg::from_raw_parts(self.p_ftau.clone(), self.p_ftau_len),
                    BufferArg::from_raw_parts(self.p_mjp.clone(), 2 * self.np),
                    BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                    self.np as u32,
                    nx,
                    ny,
                    nz,
                    dt_f32,
                    dx_f32,
                    inv_dx,
                    self.cfg.origin[0] as f32,
                    self.cfg.origin[1] as f32,
                    self.cfg.origin[2] as f32,
                    self.params.box_min[0] as f32,
                    self.params.box_min[1] as f32,
                    self.params.box_min[2] as f32,
                    self.params.box_max[0] as f32,
                    self.params.box_max[1] as f32,
                    self.params.box_max[2] as f32,
                    self.cfg.mu0 as f32,
                    self.cfg.lam0 as f32,
                    self.cfg.alpha_dp as f32,
                    self.params.hardening as f32,
                    mat_code,
                );
            }

            // 5. Particle-level rigid-body SDF non-penetration & Coulomb friction projection
            if nb > 0 {
                let (cc_pc, cd_pc) = linear_dispatch_128(self.np as u32);
                unsafe {
                    if native_f32_atomic {
                        mpm_particle_collide_native_kernel::launch_unchecked(
                            &self.client,
                            cc_pc,
                            cd_pc,
                            BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                            BufferArg::from_raw_parts(self.p_mjp.clone(), 2 * self.np),
                            BufferArg::from_raw_parts(self.bodies_buf.clone(), b_len),
                            BufferArg::from_raw_parts(self.wrenches_buf.clone(), w_len),
                            BufferArg::from_raw_parts(active_sdf_buf.clone(), active_sdf_len),
                            self.np as u32,
                            nb as u32,
                            dt_f32,
                            sub_elapsed,
                            dx_f32,
                            self.params.box_min[0] as f32,
                            self.params.box_min[1] as f32,
                            self.params.box_min[2] as f32,
                            self.params.box_max[0] as f32,
                            self.params.box_max[1] as f32,
                            self.params.box_max[2] as f32,
                        );
                    } else {
                        mpm_particle_collide_cas_kernel::launch_unchecked(
                            &self.client,
                            cc_pc,
                            cd_pc,
                            BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                            BufferArg::from_raw_parts(self.p_mjp.clone(), 2 * self.np),
                            BufferArg::from_raw_parts(self.bodies_buf.clone(), b_len),
                            BufferArg::from_raw_parts(self.wrenches_buf.clone(), w_len),
                            BufferArg::from_raw_parts(active_sdf_buf.clone(), active_sdf_len),
                            self.np as u32,
                            nb as u32,
                            dt_f32,
                            sub_elapsed,
                            dx_f32,
                            self.params.box_min[0] as f32,
                            self.params.box_min[1] as f32,
                            self.params.box_min[2] as f32,
                            self.params.box_max[0] as f32,
                            self.params.box_max[1] as f32,
                            self.params.box_max[2] as f32,
                        );
                    }
                }
            }
        }

        self.t += dt;
        self.total_substeps += u64::from(n_sub);

        // Merged single GPU readback for stats + wrenches
        self.launch_stats_kernel();
        let mut handles = vec![self.stats_sums.clone(), self.stats_max_v2.clone()];
        if nb > 0 {
            handles.push(self.wrenches_buf.clone());
        }
        let raw = HostStaging::read_many_sync(&self.client, handles)?;
        let stats = self.parse_stats_bytes(&raw[0], &raw[1], n_sub)?;
        self.last_max_speed = stats.max_speed;

        let wrenches = if nb > 0 {
            let raw_w = f32::from_bytes(&raw[2]);
            let inv_dt = 1.0 / dt;
            bodies
                .iter()
                .enumerate()
                .map(|(bi, b)| {
                    let o = bi * 6;
                    RigidWrench {
                        id: b.id,
                        force: [
                            f64::from(raw_w[o]) * inv_dt,
                            f64::from(raw_w[o + 1]) * inv_dt,
                            f64::from(raw_w[o + 2]) * inv_dt,
                        ],
                        torque: [
                            f64::from(raw_w[o + 3]) * inv_dt,
                            f64::from(raw_w[o + 4]) * inv_dt,
                            f64::from(raw_w[o + 5]) * inv_dt,
                        ],
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        Ok((stats, wrenches))
    }

    fn solve_implicit_gpu(
        &self,
        nx: u32,
        ny: u32,
        nz: u32,
        n_nodes: usize,
        dt_f32: f32,
        alpha_mu: f32,
        alpha_lam: f32,
        alpha_hg: f32,
        d_unit: f32,
        cc_red: CubeCount,
        cd_red: CubeDim,
    ) -> Result<(), String> {
        let n_u32 = n_nodes as u32;
        let (cc_256, cd_256) = linear_dispatch_256(n_u32);
        let (cc_128, cd_128) = linear_dispatch_128(n_u32);
        let cc_clr = CubeCount::Static(1, 1, 1);
        let cd_clr = CubeDim::new_1d(WORKGROUP_256);
        let cc_s1 = CubeCount::Static(1, 1, 1);
        let cd_s1 = CubeDim::new_1d(32);
        let native_f32_atomic = self.caps.shader_float32_atomic;
        let gx = self.params.gravity[0] as f32;
        let gy = self.params.gravity[1] as f32;
        let gz = self.params.gravity[2] as f32;

        unsafe {
            mpm_clear_f32_kernel::launch_unchecked(
                &self.client,
                cc_clr.clone(),
                cd_clr,
                BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                6u32,
            );
            mpm_clear_f32_kernel::launch_unchecked(
                &self.client,
                cc_clr,
                cd_clr,
                BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                4u32,
            );
            mpm_pcg_init_cells_kernel::launch_unchecked(
                &self.client,
                cc_256.clone(),
                cd_256,
                BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                BufferArg::from_raw_parts(self.pcg_diag_cm.clone(), 2 * n_nodes),
                nx,
                ny,
                nz,
            );
            mpm_pcg_build_diag_kernel::launch_unchecked(
                &self.client,
                cc_256.clone(),
                cd_256,
                BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                BufferArg::from_raw_parts(self.pcg_diag_cm.clone(), 2 * n_nodes),
                nx,
                ny,
                nz,
                d_unit,
            );
            let hi_ix =
                (((self.params.box_max[0] - self.cfg.origin[0]) / self.params.dx) - 1e-6).ceil().max(0.0) as u32;
            let hi_iy =
                (((self.params.box_max[1] - self.cfg.origin[1]) / self.params.dx) - 1e-6).ceil().max(0.0) as u32;
            let hi_iz =
                (((self.params.box_max[2] - self.cfg.origin[2]) / self.params.dx) - 1e-6).ceil().max(0.0) as u32;
            if native_f32_atomic {
                mpm_pcg_prepare_vel_native_kernel::launch_unchecked(
                    &self.client,
                    cc_red.clone(),
                    cd_red,
                    BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                    ny,
                    nz,
                    n_u32,
                    hi_ix,
                    hi_iy,
                    hi_iz,
                    dt_f32,
                    gx,
                    gy,
                    gz,
                );
            } else {
                mpm_pcg_prepare_vel_cas_kernel::launch_unchecked(
                    &self.client,
                    cc_red.clone(),
                    cd_red,
                    BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                    ny,
                    nz,
                    n_u32,
                    hi_ix,
                    hi_iy,
                    hi_iz,
                    dt_f32,
                    gx,
                    gy,
                    gz,
                );
            }
            mpm_pcg_cell_eval_kernel::launch_unchecked(
                &self.client,
                cc_128.clone(),
                cd_128,
                BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                BufferArg::from_raw_parts(self.pcg_diag_cm.clone(), 2 * n_nodes),
                BufferArg::from_raw_parts(self.cell_stress.clone(), 6 * n_nodes),
                BufferArg::from_raw_parts(self.cell_hg_a.clone(), 6 * n_nodes),
                BufferArg::from_raw_parts(self.cell_hg_b.clone(), 6 * n_nodes),
                BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                nx,
                ny,
                nz,
                alpha_mu,
                alpha_lam,
                alpha_hg,
            );
            mpm_pcg_node_kv_kernel::launch_unchecked(
                &self.client,
                cc_128.clone(),
                cd_128,
                BufferArg::from_raw_parts(self.cell_stress.clone(), 6 * n_nodes),
                BufferArg::from_raw_parts(self.cell_hg_a.clone(), 6 * n_nodes),
                BufferArg::from_raw_parts(self.cell_hg_b.clone(), 6 * n_nodes),
                BufferArg::from_raw_parts(self.pcg_q.clone(), 3 * n_nodes),
                BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                nx,
                ny,
                nz,
            );
            if native_f32_atomic {
                mpm_pcg_init_rzp_native_kernel::launch_unchecked(
                    &self.client,
                    cc_red.clone(),
                    cd_red,
                    BufferArg::from_raw_parts(self.pcg_diag_cm.clone(), 2 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_q.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_r.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                    n_u32,
                );
            } else {
                mpm_pcg_init_rzp_cas_kernel::launch_unchecked(
                    &self.client,
                    cc_red.clone(),
                    cd_red,
                    BufferArg::from_raw_parts(self.pcg_diag_cm.clone(), 2 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_q.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_r.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                    n_u32,
                );
            }
            mpm_pcg_init_scalars_kernel::launch_unchecked(
                &self.client,
                cc_s1.clone(),
                cd_s1,
                BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
            );
        }

        const MAX_ITERS: usize = 64;
        for iter in 0..MAX_ITERS {
            unsafe {
                mpm_pcg_cell_eval_kernel::launch_unchecked(
                    &self.client,
                    cc_128.clone(),
                    cd_128,
                    BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_diag_cm.clone(), 2 * n_nodes),
                    BufferArg::from_raw_parts(self.cell_stress.clone(), 6 * n_nodes),
                    BufferArg::from_raw_parts(self.cell_hg_a.clone(), 6 * n_nodes),
                    BufferArg::from_raw_parts(self.cell_hg_b.clone(), 6 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                    nx,
                    ny,
                    nz,
                    alpha_mu,
                    alpha_lam,
                    alpha_hg,
                );
                mpm_pcg_node_kv_kernel::launch_unchecked(
                    &self.client,
                    cc_128.clone(),
                    cd_128,
                    BufferArg::from_raw_parts(self.cell_stress.clone(), 6 * n_nodes),
                    BufferArg::from_raw_parts(self.cell_hg_a.clone(), 6 * n_nodes),
                    BufferArg::from_raw_parts(self.cell_hg_b.clone(), 6 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_q.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                    nx,
                    ny,
                    nz,
                );
                if native_f32_atomic {
                    mpm_pcg_mass_dot_native_kernel::launch_unchecked(
                        &self.client,
                        cc_red.clone(),
                        cd_red,
                        BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_q.clone(), 3 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                        BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                        n_u32,
                    );
                } else {
                    mpm_pcg_mass_dot_cas_kernel::launch_unchecked(
                        &self.client,
                        cc_red.clone(),
                        cd_red,
                        BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_q.clone(), 3 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                        BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                        n_u32,
                    );
                }
                mpm_pcg_scalar_alpha_kernel::launch_unchecked(
                    &self.client,
                    cc_s1.clone(),
                    cd_s1,
                    BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                    BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                );
                mpm_pcg_update_v_kernel::launch_unchecked(
                    &self.client,
                    cc_256.clone(),
                    cd_256,
                    BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                    n_u32,
                );
                if native_f32_atomic {
                    mpm_pcg_update_rz_native_kernel::launch_unchecked(
                        &self.client,
                        cc_red.clone(),
                        cd_red,
                        BufferArg::from_raw_parts(self.pcg_diag_cm.clone(), 2 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_r.clone(), 3 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_q.clone(), 3 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                        BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                        n_u32,
                    );
                } else {
                    mpm_pcg_update_rz_cas_kernel::launch_unchecked(
                        &self.client,
                        cc_red.clone(),
                        cd_red,
                        BufferArg::from_raw_parts(self.pcg_diag_cm.clone(), 2 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_r.clone(), 3 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_q.clone(), 3 * n_nodes),
                        BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                        BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                        n_u32,
                    );
                }
                mpm_pcg_scalar_beta_kernel::launch_unchecked(
                    &self.client,
                    cc_s1.clone(),
                    cd_s1,
                    BufferArg::from_raw_parts(self.pcg_reduce.clone(), 6),
                    BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                );
                mpm_pcg_update_p_kernel::launch_unchecked(
                    &self.client,
                    cc_256.clone(),
                    cd_256,
                    BufferArg::from_raw_parts(self.pcg_diag_cm.clone(), 2 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_r.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_p.clone(), 3 * n_nodes),
                    BufferArg::from_raw_parts(self.pcg_scalars.clone(), 4),
                    n_u32,
                );
            }
            if (iter + 1) % PCG_CHECK_INTERVAL == 0 && iter + 1 < MAX_ITERS {
                let sc = HostStaging::read_typed::<f32>(&self.client, self.pcg_scalars.clone())?;
                if sc[2] > 0.5_f32 {
                    break;
                }
            }
        }
        Ok(())
    }

    fn clear_stats_buffers(&self) {
        let (cc_s, cd_s) = (CubeCount::Static(1, 1, 1), CubeDim::new_1d(WORKGROUP_256));
        unsafe {
            mpm_clear_f32_kernel::launch_unchecked(
                &self.client,
                cc_s.clone(),
                cd_s,
                BufferArg::from_raw_parts(self.stats_sums.clone(), 7),
                7,
            );
            mpm_clear_u32_kernel::launch_unchecked(
                &self.client,
                cc_s,
                cd_s,
                BufferArg::from_raw_parts(self.stats_max_v2.clone(), 8),
                8,
            );
        }
    }

    fn clear_accumulators(&self, nb: usize) {
        let w_len = (nb.max(1) * 6) as u32;
        let (cc_w, cd_w) = linear_dispatch_256(w_len);
        unsafe {
            mpm_clear_f32_kernel::launch_unchecked(
                &self.client,
                cc_w,
                cd_w,
                BufferArg::from_raw_parts(self.wrenches_buf.clone(), self.wrenches_cap * 6),
                w_len,
            );
        }
        self.clear_stats_buffers();
    }

    fn launch_stats_kernel(&self) {
        let max_wg = self.caps.max_workgroups_per_dim.clamp(1, MAX_GRID_X);
        let n_groups = (self.np as u32).div_ceil(WORKGROUP_256).clamp(1, max_wg);
        let cc = CubeCount::Static(n_groups, 1, 1);
        let cd = CubeDim::new_1d(WORKGROUP_256);
        let mat_code = material_code(self.params.material);
        unsafe {
            if self.caps.shader_float32_atomic {
                mpm_stats_native_kernel::launch_unchecked(
                    &self.client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                    BufferArg::from_raw_parts(self.p_ftau.clone(), self.p_ftau_len),
                    BufferArg::from_raw_parts(self.p_mjp.clone(), 2 * self.np),
                    BufferArg::from_raw_parts(self.stats_sums.clone(), 7),
                    BufferArg::from_raw_parts(self.stats_max_v2.clone(), 8),
                    self.np as u32,
                    self.vol0,
                    self.cfg.mu0 as f32,
                    self.cfg.lam0 as f32,
                    self.cfg.bulk as f32,
                    mat_code,
                );
            } else {
                mpm_stats_cas_kernel::launch_unchecked(
                    &self.client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                    BufferArg::from_raw_parts(self.p_ftau.clone(), self.p_ftau_len),
                    BufferArg::from_raw_parts(self.p_mjp.clone(), 2 * self.np),
                    BufferArg::from_raw_parts(self.stats_sums.clone(), 7),
                    BufferArg::from_raw_parts(self.stats_max_v2.clone(), 8),
                    self.np as u32,
                    self.vol0,
                    self.cfg.mu0 as f32,
                    self.cfg.lam0 as f32,
                    self.cfg.bulk as f32,
                    mat_code,
                );
            }
        }
    }

    fn parse_stats_bytes(&self, sums_raw: &[u8], max_raw: &[u8], substeps: u32) -> Result<StepStats, String> {
        let sums = f32::from_bytes(sums_raw);
        let u = u32::from_bytes(max_raw);
        let max_bits = u[0];
        let v2_max = f32::from_bits(max_bits);
        if !v2_max.is_finite() {
            return Err("MPM GPU instability detected (non-finite particle velocity)".into());
        }
        let total_mass = f64::from(sums[0]);
        let ke = f64::from(sums[1]);
        let inv_m = if total_mass > 0.0 { 1.0 / total_mass } else { 0.0 };
        let inv_n = if self.np > 0 { 1.0 / (self.np as f64) } else { 0.0 };
        let mean_pressure = if sums.len() >= 6 { f64::from(sums[5]) * inv_n } else { 0.0 };
        let mean_density = if sums.len() >= 7 { f64::from(sums[6]) * inv_n } else { 0.0 };
        let max_plastic_strain = if u.len() >= 8 { f64::from(f32::from_bits(u[7]).max(0.0)) } else { 0.0 };
        let (bbox_min, bbox_max) = if self.np > 0 && u.len() >= 7 {
            let lo = [
                if u[1] != 0 { f64::from(-decode_ordered_u32(u[1])) } else { 0.0 },
                if u[2] != 0 { f64::from(-decode_ordered_u32(u[2])) } else { 0.0 },
                if u[3] != 0 { f64::from(-decode_ordered_u32(u[3])) } else { 0.0 },
            ];
            let hi = [
                if u[4] != 0 { f64::from(decode_ordered_u32(u[4])) } else { 0.0 },
                if u[5] != 0 { f64::from(decode_ordered_u32(u[5])) } else { 0.0 },
                if u[6] != 0 { f64::from(decode_ordered_u32(u[6])) } else { 0.0 },
            ];
            (lo, hi)
        } else {
            ([0.0; 3], [0.0; 3])
        };
        Ok(StepStats {
            t: self.t,
            substeps,
            particle_count: self.np,
            total_mass,
            kinetic_energy: ke,
            com: [f64::from(sums[2]) * inv_m, f64::from(sums[3]) * inv_m, f64::from(sums[4]) * inv_m],
            max_speed: f64::from(v2_max.max(0.0).sqrt()),
            bbox_min,
            bbox_max,
            mean_pressure,
            max_plastic_strain,
            mean_density,
            dissipation_energy: 0.0,
            dissipation_power: 0.0,
        })
    }

    /// Runs workgroup reduction over particles and reads back 6 scalar statistics.
    pub fn read_stats(&self, substeps: u32) -> Result<StepStats, String> {
        self.clear_stats_buffers();
        self.launch_stats_kernel();
        let raw = HostStaging::read_many_sync(&self.client, vec![self.stats_sums.clone(), self.stats_max_v2.clone()])?;
        self.parse_stats_bytes(&raw[0], &raw[1], substeps)
    }

    /// Reads all particle positions and velocities `[x, y, z, vx, vy, vz]` back to host.
    pub fn export_particles(&self) -> Result<Vec<[f64; 6]>, String> {
        let xv = HostStaging::read_typed::<f32>(&self.client, self.p_xv.clone())?;
        let mut out = Vec::with_capacity(self.np);
        for i in 0..self.np {
            out.push([
                f64::from(xv[i]),
                f64::from(xv[self.np + i]),
                f64::from(xv[2 * self.np + i]),
                f64::from(xv[3 * self.np + i]),
                f64::from(xv[4 * self.np + i]),
                f64::from(xv[5 * self.np + i]),
            ]);
        }
        Ok(out)
    }

    /// Downsamples at most `max_particles` particle positions on-device into a compact staging
    /// buffer (`3 * out_count` floats) and reads back `([[x, y, z], ...], total_count)`.
    pub fn export_positions(&self, max_particles: usize) -> Result<(Vec<[f32; 3]>, usize), String> {
        let total = self.np;
        let cap = max_particles.max(1);
        let out_count = total.min(cap);
        let buf = if out_count == self.pos_snap_cap {
            self.pos_snap_buf.clone()
        } else {
            self.client.empty(out_count * 3 * std::mem::size_of::<f32>())
        };
        let (cc, cd) = linear_dispatch_256(out_count as u32);
        unsafe {
            mpm_downsample_pos_kernel::launch_unchecked(
                &self.client,
                cc,
                cd,
                BufferArg::from_raw_parts(self.p_xv.clone(), 6 * total),
                BufferArg::from_raw_parts(buf.clone(), out_count * 3),
                total as u32,
                out_count as u32,
            );
        }
        let raw = HostStaging::read_typed::<f32>(&self.client, buf)?;
        let mut out = Vec::with_capacity(out_count);
        for c in raw.chunks_exact(3).take(out_count) {
            out.push([c[0], c[1], c[2]]);
        }
        Ok((out, total))
    }
}

fn pack_bodies(bodies: &[RigidBodyState], sdf_meta: &[([f32; 3], f32, [u32; 3], u32)], dst: &mut [f32]) {
    for (bi, b) in bodies.iter().enumerate() {
        let o = bi * BODY_STRIDE;
        dst[o] = (b.kind as u32) as f32;
        dst[o + 1] = b.pos[0] as f32;
        dst[o + 2] = b.pos[1] as f32;
        dst[o + 3] = b.pos[2] as f32;
        dst[o + 4] = b.quat[0] as f32;
        dst[o + 5] = b.quat[1] as f32;
        dst[o + 6] = b.quat[2] as f32;
        dst[o + 7] = b.quat[3] as f32;
        dst[o + 8] = b.vel[0] as f32;
        dst[o + 9] = b.vel[1] as f32;
        dst[o + 10] = b.vel[2] as f32;
        dst[o + 11] = b.angvel[0] as f32;
        dst[o + 12] = b.angvel[1] as f32;
        dst[o + 13] = b.angvel[2] as f32;
        dst[o + 14] = b.dims[0] as f32;
        dst[o + 15] = b.dims[1] as f32;
        dst[o + 16] = b.dims[2] as f32;
        dst[o + 17] = b.offset[0] as f32;
        dst[o + 18] = b.offset[1] as f32;
        dst[o + 19] = b.offset[2] as f32;
        dst[o + 20] = b.mu as f32;
        let (so, sh, sdims, soff) = sdf_meta.get(bi).copied().unwrap_or(([0.0; 3], 1.0, [0; 3], 0));
        dst[o + 21] = so[0];
        dst[o + 22] = so[1];
        dst[o + 23] = so[2];
        dst[o + 24] = sh;
        dst[o + 25] = sdims[0] as f32;
        dst[o + 26] = sdims[1] as f32;
        dst[o + 27] = sdims[2] as f32;
        dst[o + 28] = soff as f32;
    }
}

/// Host reference mirror of `mpm_pcg_init_scalars_kernel`: computes `(done, tol2)` from
/// `(r_norm2, rz, rhs_norm2)` without host-side rounding drift.
#[inline]
pub fn pcg_init_scalars_host(r_norm2: f32, rz: f32, rhs_norm2: f32) -> (f32, f32) {
    let scaled = 1.0e-12_f32 * rhs_norm2;
    let tol2 = if scaled > 1.0e-36_f32 { scaled } else { 1.0e-36_f32 };
    let active = rhs_norm2.is_finite()
        && rhs_norm2 > 0.0_f32
        && r_norm2.is_finite()
        && r_norm2 > tol2
        && rz.is_finite()
        && rz > 1.0e-36_f32;
    (if active { 0.0_f32 } else { 1.0_f32 }, tol2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Host mirror of the workgroup-coalesced P2G scatter (same-cell run reduction + overlapping
    /// z-pencil carry) returning `(grid_4n, global_atomic_node_writes)` for parity verification.
    fn p2g_coalesced_workgroup_host(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f32,
        ox: f32,
        oy: f32,
        oz: f32,
        particles: &[[f32; 7]], // [px, py, pz, vx, vy, vz, mp]
        q_mats: &[[f32; 9]],
    ) -> (Vec<f32>, usize) {
        let inv_dx = 1.0_f32 / dx;
        let n_nodes = nx * ny * nz;
        let mut grid = vec![0.0_f32; 4 * n_nodes];
        let mut atomic_nodes = 0usize;
        let wg = WORKGROUP_128 as usize;

        for chunk_start in (0..particles.len()).step_by(wg) {
            let chunk_len = (particles.len() - chunk_start).min(wg);
            let mut keys = [P2G_INVALID_KEY; 128];
            let mut bxyz = [[0_i32; 3]; 128];
            let mut up_xyz = [[0.0_f32; 3]; 128];
            let mut w_xyz = [[[0.0_f32; 3]; 3]; 128];
            let mut mv = [[0.0_f32; 3]; 128];
            let mut mp_v = [0.0_f32; 128];
            let mut qv = [[0.0_f32; 9]; 128];

            for up in 0..chunk_len {
                let idx = chunk_start + up;
                let p = particles[idx];
                let mp = p[6];
                mp_v[up] = mp;
                mv[up] = [mp * p[3], mp * p[4], mp * p[5]];
                qv[up] = q_mats[idx];
                let upx = (p[0] - ox) * inv_dx;
                let upy = (p[1] - oy) * inv_dx;
                let upz = (p[2] - oz) * inv_dx;
                up_xyz[up] = [upx, upy, upz];
                let bx = (upx - 0.5_f32).floor() as i32;
                let by = (upy - 0.5_f32).floor() as i32;
                let bz = (upz - 0.5_f32).floor() as i32;
                bxyz[up] = [bx, by, bz];
                for (a, &(u, b)) in [(upx, bx), (upy, by), (upz, bz)].iter().enumerate() {
                    let f = u - (b as f32);
                    w_xyz[up][a] = [
                        0.5_f32 * (1.5_f32 - f) * (1.5_f32 - f),
                        0.75_f32 - (f - 1.0_f32) * (f - 1.0_f32),
                        0.5_f32 * (f - 0.5_f32) * (f - 0.5_f32),
                    ];
                }
                if bx >= 0 && bx + 2 < nx as i32 && by >= 0 && by + 2 < ny as i32 && bz >= 0 && bz + 2 < nz as i32 {
                    keys[up] = (((bx as u32) * (ny as u32) + (by as u32)) * (nz as u32)) + (bz as u32);
                }
            }

            let mut any_merge = false;
            for up in 1..128 {
                let k = keys[up];
                if k != P2G_INVALID_KEY && (keys[up - 1] == k || (k >= 1 && keys[up - 1] == k - 1)) {
                    any_merge = true;
                    break;
                }
            }

            let mut emit = |nidx: usize, m: f32, px: f32, py: f32, pz: f32| {
                grid[nidx] += m;
                grid[n_nodes + nidx] += px;
                grid[2 * n_nodes + nidx] += py;
                grid[3 * n_nodes + nidx] += pz;
                atomic_nodes += 1;
            };

            if !any_merge {
                for up in 0..chunk_len {
                    let [bx, by, bz] = bxyz[up];
                    let [upx, upy, upz] = up_xyz[up];
                    let q = qv[up];
                    for i in 0..3 {
                        let ix = bx + i as i32;
                        if ix >= 0 && ix < nx as i32 {
                            let dpx = (ix as f32 - upx) * dx;
                            for j in 0..3 {
                                let iy = by + j as i32;
                                if iy >= 0 && iy < ny as i32 {
                                    let dpy = (iy as f32 - upy) * dx;
                                    let wij = w_xyz[up][0][i] * w_xyz[up][1][j];
                                    for k in 0..3 {
                                        let iz = bz + k as i32;
                                        if iz >= 0 && iz < nz as i32 {
                                            let dpz = (iz as f32 - upz) * dx;
                                            let w = wij * w_xyz[up][2][k];
                                            let nidx = ((ix as usize) * ny + (iy as usize)) * nz + (iz as usize);
                                            emit(
                                                nidx,
                                                w * mp_v[up],
                                                w * (mv[up][0] + q[0] * dpx + q[1] * dpy + q[2] * dpz),
                                                w * (mv[up][1] + q[3] * dpx + q[4] * dpy + q[5] * dpz),
                                                w * (mv[up][2] + q[6] * dpx + q[7] * dpy + q[8] * dpz),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }

            let mut is_head = [false; 128];
            let mut run_end = [0usize; 128];
            let mut has_prev = [false; 128];
            let mut prev_head = [0usize; 128];
            let mut has_prev2 = [false; 128];
            let mut prev2_head = [0usize; 128];
            let mut has_next = [false; 128];

            for up in 0..128 {
                let k = keys[up];
                let valid = k != P2G_INVALID_KEY;
                let same_prev = valid && up > 0 && keys[up - 1] == k;
                if valid && !same_prev {
                    is_head[up] = true;
                    let mut e = up + 1;
                    while e < 128 && keys[e] == k {
                        e += 1;
                    }
                    run_end[up] = e;
                    if up > 0 && k >= 1 && keys[up - 1] == k - 1 {
                        has_prev[up] = true;
                        let mut p1 = up - 1;
                        while p1 > 0 && keys[p1 - 1] == k - 1 {
                            p1 -= 1;
                        }
                        prev_head[up] = p1;
                        if p1 > 0 && k >= 2 && keys[p1 - 1] == k - 2 {
                            has_prev2[up] = true;
                            let mut p2 = p1 - 1;
                            while p2 > 0 && keys[p2 - 1] == k - 2 {
                                p2 -= 1;
                            }
                            prev2_head[up] = p2;
                        }
                    }
                    if e < 128 && keys[e] == k + 1 {
                        has_next[up] = true;
                    }
                }
            }

            for i in 0..3 {
                for j in 0..3 {
                    let mut sh_f = [[0.0_f32; 12]; 128];
                    for up in 0..chunk_len {
                        if keys[up] != P2G_INVALID_KEY {
                            let [bx, by, bz] = bxyz[up];
                            let [upx, upy, upz] = up_xyz[up];
                            let q = qv[up];
                            let dpx = ((bx + i as i32) as f32 - upx) * dx;
                            let dpy = ((by + j as i32) as f32 - upy) * dx;
                            let wij = w_xyz[up][0][i] * w_xyz[up][1][j];
                            let bxy0 = mv[up][0] + q[0] * dpx + q[1] * dpy;
                            let bxy1 = mv[up][1] + q[3] * dpx + q[4] * dpy;
                            let bxy2 = mv[up][2] + q[6] * dpx + q[7] * dpy;
                            for k in 0..3 {
                                let dpz = ((bz + k as i32) as f32 - upz) * dx;
                                let w = wij * w_xyz[up][2][k];
                                sh_f[up][k * 4] = w * mp_v[up];
                                sh_f[up][k * 4 + 1] = w * (bxy0 + q[2] * dpz);
                                sh_f[up][k * 4 + 2] = w * (bxy1 + q[5] * dpz);
                                sh_f[up][k * 4 + 3] = w * (bxy2 + q[8] * dpz);
                            }
                        }
                    }
                    let mut sh_carry = [[0.0_f32; 8]; 128];
                    let mut s0 = [[0.0_f32; 4]; 128];
                    for up in 0..128 {
                        if is_head[up] {
                            for t in up..run_end[up] {
                                for c in 0..4 {
                                    s0[up][c] += sh_f[t][c];
                                    sh_carry[up][c] += sh_f[t][4 + c];
                                    sh_carry[up][4 + c] += sh_f[t][8 + c];
                                }
                            }
                        }
                    }
                    for up in 0..128 {
                        if is_head[up] {
                            let nidx0 = (keys[up] as usize) + (i * ny + j) * nz;
                            let mut c0 = s0[up];
                            if has_prev[up] {
                                for c in 0..4 {
                                    c0[c] += sh_carry[prev_head[up]][c];
                                }
                            }
                            if has_prev2[up] {
                                for c in 0..4 {
                                    c0[c] += sh_carry[prev2_head[up]][4 + c];
                                }
                            }
                            emit(nidx0, c0[0], c0[1], c0[2], c0[3]);
                            if !has_next[up] {
                                let mut c1 = [sh_carry[up][0], sh_carry[up][1], sh_carry[up][2], sh_carry[up][3]];
                                if has_prev[up] {
                                    for c in 0..4 {
                                        c1[c] += sh_carry[prev_head[up]][4 + c];
                                    }
                                }
                                emit(nidx0 + 1, c1[0], c1[1], c1[2], c1[3]);
                                emit(nidx0 + 2, sh_carry[up][4], sh_carry[up][5], sh_carry[up][6], sh_carry[up][7]);
                            }
                        }
                    }
                }
            }

            for up in 0..chunk_len {
                if keys[up] == P2G_INVALID_KEY {
                    let [bx, by, bz] = bxyz[up];
                    let [upx, upy, upz] = up_xyz[up];
                    let q = qv[up];
                    for i in 0..3 {
                        let ix = bx + i as i32;
                        if ix >= 0 && ix < nx as i32 {
                            let dpx = (ix as f32 - upx) * dx;
                            for j in 0..3 {
                                let iy = by + j as i32;
                                if iy >= 0 && iy < ny as i32 {
                                    let dpy = (iy as f32 - upy) * dx;
                                    let wij = w_xyz[up][0][i] * w_xyz[up][1][j];
                                    for k in 0..3 {
                                        let iz = bz + k as i32;
                                        if iz >= 0 && iz < nz as i32 {
                                            let dpz = (iz as f32 - upz) * dx;
                                            let w = wij * w_xyz[up][2][k];
                                            let nidx = ((ix as usize) * ny + (iy as usize)) * nz + (iz as usize);
                                            emit(
                                                nidx,
                                                w * mp_v[up],
                                                w * (mv[up][0] + q[0] * dpx + q[1] * dpy + q[2] * dpz),
                                                w * (mv[up][1] + q[3] * dpx + q[4] * dpy + q[5] * dpz),
                                                w * (mv[up][2] + q[6] * dpx + q[7] * dpy + q[8] * dpz),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        (grid, atomic_nodes)
    }

    fn p2g_direct_ref_host(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f32,
        ox: f32,
        oy: f32,
        oz: f32,
        particles: &[[f32; 7]],
        q_mats: &[[f32; 9]],
    ) -> Vec<f32> {
        let inv_dx = 1.0_f32 / dx;
        let n_nodes = nx * ny * nz;
        let mut grid = vec![0.0_f32; 4 * n_nodes];
        for (idx, p) in particles.iter().enumerate() {
            let mp = p[6];
            let mv = [mp * p[3], mp * p[4], mp * p[5]];
            let q = q_mats[idx];
            let upx = (p[0] - ox) * inv_dx;
            let upy = (p[1] - oy) * inv_dx;
            let upz = (p[2] - oz) * inv_dx;
            let bx = (upx - 0.5_f32).floor() as i32;
            let by = (upy - 0.5_f32).floor() as i32;
            let bz = (upz - 0.5_f32).floor() as i32;
            let mut w3 = [[0.0_f32; 3]; 3];
            for (a, &(u, b)) in [(upx, bx), (upy, by), (upz, bz)].iter().enumerate() {
                let f = u - (b as f32);
                w3[a] = [
                    0.5_f32 * (1.5_f32 - f) * (1.5_f32 - f),
                    0.75_f32 - (f - 1.0_f32) * (f - 1.0_f32),
                    0.5_f32 * (f - 0.5_f32) * (f - 0.5_f32),
                ];
            }
            for i in 0..3 {
                let ix = bx + i as i32;
                if ix >= 0 && ix < nx as i32 {
                    let dpx = (ix as f32 - upx) * dx;
                    for j in 0..3 {
                        let iy = by + j as i32;
                        if iy >= 0 && iy < ny as i32 {
                            let dpy = (iy as f32 - upy) * dx;
                            let wij = w3[0][i] * w3[1][j];
                            for k in 0..3 {
                                let iz = bz + k as i32;
                                if iz >= 0 && iz < nz as i32 {
                                    let dpz = (iz as f32 - upz) * dx;
                                    let w = wij * w3[2][k];
                                    let nidx = ((ix as usize) * ny + (iy as usize)) * nz + (iz as usize);
                                    grid[nidx] += w * mp;
                                    grid[n_nodes + nidx] += w * (mv[0] + q[0] * dpx + q[1] * dpy + q[2] * dpz);
                                    grid[2 * n_nodes + nidx] += w * (mv[1] + q[3] * dpx + q[4] * dpy + q[5] * dpz);
                                    grid[3 * n_nodes + nidx] += w * (mv[2] + q[6] * dpx + q[7] * dpy + q[8] * dpz);
                                }
                            }
                        }
                    }
                }
            }
        }
        grid
    }

    #[test]
    fn p2g_coalesced_scatter_matches_direct_reference_and_reduces_atomics() {
        let (nx, ny, nz) = (10usize, 10usize, 12usize);
        let dx = 0.05_f32;
        let (ox, oy, oz) = (0.0_f32, 0.0_f32, 0.0_f32);

        // Coherent seeded layout (2x2x2 per cell + boundary particles + non-multiple-of-128 tail)
        let mut particles = Vec::new();
        let mut q_mats = Vec::new();
        let mut idx = 0usize;
        for ix in 1..15 {
            for iy in 1..15 {
                for iz in 0..22 {
                    if particles.len() >= 317 {
                        break;
                    }
                    let px = (ix as f32 + 0.5) * 0.5 * dx;
                    let py = (iy as f32 + 0.5) * 0.5 * dx;
                    let pz = (iz as f32 + 0.5) * 0.5 * dx;
                    let f = (idx as f32) * 0.013;
                    particles.push([px, py, pz, 0.2 * f.sin(), -0.15 * f.cos(), 0.3, 0.02 + 0.001 * (idx % 5) as f32]);
                    q_mats.push([0.1, -0.02, 0.03, -0.02, 0.08, 0.01, 0.03, 0.01, -0.05]);
                    idx += 1;
                }
            }
        }

        // Also append non-monotonic & gap-2 & singleton patterns in an extra workgroup
        let extra = [
            [0.21, 0.21, 0.11, 0.1, -0.2, 0.3, 0.05],  // cell z=2
            [0.21, 0.21, 0.21, -0.1, 0.2, 0.1, 0.04],  // cell z=4 (gap of 2)
            [0.21, 0.21, 0.26, 0.2, 0.1, -0.3, 0.03],  // cell z=5 (+1)
            [0.21, 0.21, 0.16, 0.3, -0.1, 0.2, 0.06],  // cell z=3 (non-monotonic jump back)
            [0.01, 0.01, 0.01, -0.2, 0.3, -0.1, 0.02], // boundary (bx=0, invalid or edge)
            [0.48, 0.48, 0.58, 0.1, 0.2, 0.3, 0.02],   // near upper boundary (invalid key)
        ];
        for (k, p) in extra.iter().enumerate() {
            particles.push(*p);
            q_mats.push([0.05 * (k as f32 + 1.0); 9]);
        }

        let ref_grid = p2g_direct_ref_host(nx, ny, nz, dx, ox, oy, oz, &particles, &q_mats);
        let (coal_grid, atomic_nodes) = p2g_coalesced_workgroup_host(nx, ny, nz, dx, ox, oy, oz, &particles, &q_mats);

        assert_eq!(ref_grid.len(), coal_grid.len());
        for (i, (&r, &c)) in ref_grid.iter().zip(coal_grid.iter()).enumerate() {
            assert!((r - c).abs() <= 1.0e-5 * r.abs().max(1.0), "node slot {i} mismatch: ref={r}, coalesced={c}");
        }
        // Direct scatter issues 27 node atomics per interior particle; coalescing should cut by > 3x
        let direct_est = particles.len() * 27;
        assert!(
            atomic_nodes * 3 < direct_est,
            "expected >3x reduction in global atomic node writes, got {atomic_nodes} vs {direct_est}"
        );
    }

    #[test]
    fn pcg_init_scalars_matches_cpu_convergence_predicate() {
        let cases = [
            (1.0e-4_f32, 1.0e-3_f32, 1.0_f32, 0.0_f32),       // active
            (1.0e-14_f32, 1.0e-3_f32, 1.0_f32, 1.0_f32),      // already converged (r2 <= tol2)
            (1.0e-4_f32, 1.0e-3_f32, 0.0_f32, 1.0_f32),       // zero rhs
            (1.0e-4_f32, 0.0_f32, 1.0_f32, 1.0_f32),          // zero rz breakdown
            (f32::NAN, 1.0_f32, 1.0_f32, 1.0_f32),            // NaN residual
            (1.0_f32, 1.0_f32, f32::INFINITY, 1.0_f32),       // Inf rhs
            (1.0e-30_f32, 1.0e-30_f32, 1.0e-30_f32, 0.0_f32), // tiny rhs clamped to 1e-36
        ];
        for (r2, rz, rhs2, expected_done) in cases {
            let (done, tol2) = pcg_init_scalars_host(r2, rz, rhs2);
            assert_eq!(done, expected_done, "mismatch for ({r2}, {rz}, {rhs2})");
            let ref_tol2 = (1.0e-12_f64 * f64::from(rhs2)).max(1.0e-36) as f32;
            if rhs2.is_finite() {
                assert!(
                    (tol2 - ref_tol2).abs() <= 1.0e-6 * ref_tol2.max(1.0e-36),
                    "tol2 mismatch: got {tol2}, ref {ref_tol2}"
                );
            }
        }
    }
}
