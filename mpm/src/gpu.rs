//! CubeCL `0.11.4` GPU MLS-MPM / APIC kernels (`wgpu` Metal/Vulkan/DX12 + CUDA).
//!
//! Portable atomic P2G and rigid-body wrench accumulation:
//! - Uses native `Atomic<f32>::fetch_add` when `SHADER_FLOAT32_ATOMIC` is available
//!   (CUDA, Apple Metal 3+, capable Vulkan).
//! - Falls back to `Atomic<u32>` IEEE-754 CAS float addition (`atomic_add_f32_cas`) on
//!   adapters without native `f32` atomics (DX12, older Vulkan, WGSL software adapters).
//!
//! Every kernel binds at most 5 storage buffers to stay strictly within WGSL
//! `max_storage_buffers_per_shader_stage` (`8`).

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::gpu_rt::{DeviceCapabilities, DeviceInfo, HostStaging, init_client, refine_capabilities, select_device};
use crate::materials::{
    DerivedConfig, MaterialKind, MeshSdfGrid, MpmParams, RigidBodyKind, RigidBodyState,
    RigidWrench, SolverMode, StepStats,
};

const WORKGROUP_64: u32 = 64;
const WORKGROUP_256: u32 = 256;
const MAX_GRID_X: u32 = 32768;
const NON_FINITE_SENTINEL_BITS: u32 = 0x7FC0_0000;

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
fn linear_dispatch_64(n_items: u32) -> (CubeCount, CubeDim) {
    let n_groups = n_items.div_ceil(WORKGROUP_64).max(1);
    let gx = n_groups.min(MAX_GRID_X);
    let gy = n_groups.div_ceil(MAX_GRID_X);
    (CubeCount::Static(gx, gy, 1), CubeDim::new_1d(WORKGROUP_64))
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
    (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )
}

#[cube]
fn body_sdf_cube(
    kind: u32,
    xlx: f32,
    xly: f32,
    xlz: f32,
    d0: f32,
    d1: f32,
    d2: f32,
) -> (f32, f32, f32, f32) {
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
fn sort_col_pair_cube(
    b: &mut Array<f32>,
    v: &mut Array<f32>,
    n2: &mut Array<f32>,
    i: usize,
    j: usize,
) {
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
fn svd3_cube(
    f: &Array<f32>,
    u_out: &mut Array<f32>,
    sig_out: &mut Array<f32>,
    v_out: &mut Array<f32>,
) {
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
    hardening: f32,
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
    } else if comptime!(mat_code == MAT_SNOW) {
        let mut u = Array::<f32>::new(9usize);
        let mut sig = Array::<f32>::new(3usize);
        let mut v = Array::<f32>::new(9usize);
        svd3_cube(f_arr, &mut u, &mut sig, &mut v);
        let h_fac = (hardening * (1.0_f32 - jpp)).clamp(-10.0_f32, 3.0_f32).exp().min(20.0_f32);
        let mu_e = mu0 * h_fac;
        let lam_e = lam0 * h_fac;
        let je = (sig[0usize] * sig[1usize] * sig[2usize]).max(0.05_f32);
        let vol_term = lam_e * (je - 1.0_f32) * je;
        let d0 = 2.0_f32 * mu_e * sig[0usize] * (sig[0usize] - 1.0_f32) + vol_term;
        let d1 = 2.0_f32 * mu_e * sig[1usize] * (sig[1usize] - 1.0_f32) + vol_term;
        let d2 = 2.0_f32 * mu_e * sig[2usize] * (sig[2usize] - 1.0_f32) + vol_term;
        for i in 0usize..3usize {
            for j in 0usize..3usize {
                tau_out[i * 3usize + j] = u[i * 3usize] * d0 * u[j * 3usize]
                    + u[i * 3usize + 1usize] * d1 * u[j * 3usize + 1usize]
                    + u[i * 3usize + 2usize] * d2 * u[j * 3usize + 2usize];
            }
        }
    } else if comptime!(mat_code == MAT_SAND) {
        let mut u = Array::<f32>::new(9usize);
        let mut sig = Array::<f32>::new(3usize);
        let mut v = Array::<f32>::new(9usize);
        svd3_cube(f_arr, &mut u, &mut sig, &mut v);
        let e0 = sig[0usize].max(1.0e-4_f32).ln();
        let e1 = sig[1usize].max(1.0e-4_f32).ln();
        let e2 = sig[2usize].max(1.0e-4_f32).ln();
        let tr_e = e0 + e1 + e2;
        let d0 = 2.0_f32 * mu0 * e0 + lam0 * tr_e;
        let d1 = 2.0_f32 * mu0 * e1 + lam0 * tr_e;
        let d2 = 2.0_f32 * mu0 * e2 + lam0 * tr_e;
        for i in 0usize..3usize {
            for j in 0usize..3usize {
                tau_out[i * 3usize + j] = u[i * 3usize] * d0 * u[j * 3usize]
                    + u[i * 3usize + 1usize] * d1 * u[j * 3usize + 1usize]
                    + u[i * 3usize + 2usize] * d2 * u[j * 3usize + 2usize];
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
    p_f: &[f32],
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
    hardening: f32,
    viscosity: f32,
    #[comptime] mat_code: u32,
) {
    let p_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_64) + UNIT_POS;
    if p_u32 >= np {
        terminate!();
    }
    let np_u = np as usize;
    let p = p_u32 as usize;
    let n_nodes = (nx as usize) * (ny as usize) * (nz as usize);

    let px = p_xv[p];
    let py = p_xv[np_u + p];
    let pz = p_xv[2usize * np_u + p];
    let vx = p_xv[3usize * np_u + p];
    let vy = p_xv[4usize * np_u + p];
    let vz = p_xv[5usize * np_u + p];
    let mp = p_mjp[p];
    let jpp = p_mjp[np_u + p];

    let mut c_arr = Array::<f32>::new(9usize);
    let mut f_arr = Array::<f32>::new(9usize);
    for m in 0usize..9usize {
        c_arr[m] = p_c[m * np_u + p];
        f_arr[m] = p_f[m * np_u + p];
    }

    let mut tau = Array::<f32>::new(9usize);
    compute_tau_cube(
        &f_arr,
        &c_arr,
        jpp,
        mu0,
        lam0,
        bulk,
        hardening,
        viscosity,
        &mut tau,
        mat_code,
    );

    let stress_scale = 4.0_f32 * dt * inv_dx * inv_dx * vol0;
    let mut q = Array::<f32>::new(9usize);
    for m in 0usize..9usize {
        q[m] = mp * c_arr[m] - stress_scale * tau[m];
    }
    let mvx = mp * vx;
    let mvy = mp * vy;
    let mvz = mp * vz;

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
    wx[0usize] = 0.5_f32 * (1.5_f32 - fx) * (1.5_f32 - fx);
    wx[1usize] = 0.75_f32 - (fx - 1.0_f32) * (fx - 1.0_f32);
    wx[2usize] = 0.5_f32 * (fx - 0.5_f32) * (fx - 0.5_f32);
    wy[0usize] = 0.5_f32 * (1.5_f32 - fy) * (1.5_f32 - fy);
    wy[1usize] = 0.75_f32 - (fy - 1.0_f32) * (fy - 1.0_f32);
    wy[2usize] = 0.5_f32 * (fy - 0.5_f32) * (fy - 0.5_f32);
    wz[0usize] = 0.5_f32 * (1.5_f32 - fz) * (1.5_f32 - fz);
    wz[1usize] = 0.75_f32 - (fz - 1.0_f32) * (fz - 1.0_f32);
    wz[2usize] = 0.5_f32 * (fz - 0.5_f32) * (fz - 0.5_f32);

    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let nz_i = nz as i32;
    let ny_u = ny as usize;
    let nz_u = nz as usize;

    for i in 0usize..3usize {
        let ix = bx + (i as i32);
        if ix >= 0_i32 && ix < nx_i {
            let dpx = ((ix as f32) - upx) * dx;
            for j in 0usize..3usize {
                let iy = by + (j as i32);
                if iy >= 0_i32 && iy < ny_i {
                    let dpy = ((iy as f32) - upy) * dx;
                    let wij = wx[i] * wy[j];
                    let base_n = ((ix as usize) * ny_u + (iy as usize)) * nz_u;
                    for k in 0usize..3usize {
                        let iz = bz + (k as i32);
                        if iz >= 0_i32 && iz < nz_i {
                            let dpz = ((iz as f32) - upz) * dx;
                            let w = wij * wz[k];
                            let nidx = base_n + (iz as usize);
                            let px_c = w * (mvx + q[0usize] * dpx + q[1usize] * dpy + q[2usize] * dpz);
                            let py_c = w * (mvy + q[3usize] * dpx + q[4usize] * dpy + q[5usize] * dpz);
                            let pz_c = w * (mvz + q[6usize] * dpx + q[7usize] * dpy + q[8usize] * dpz);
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

#[cube(launch_unchecked)]
pub fn mpm_p2g_cas_kernel(
    p_xv: &[f32],
    p_c: &[f32],
    p_f: &[f32],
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
    hardening: f32,
    viscosity: f32,
    #[comptime] mat_code: u32,
) {
    let p_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_64) + UNIT_POS;
    if p_u32 >= np {
        terminate!();
    }
    let np_u = np as usize;
    let p = p_u32 as usize;
    let n_nodes = (nx as usize) * (ny as usize) * (nz as usize);

    let px = p_xv[p];
    let py = p_xv[np_u + p];
    let pz = p_xv[2usize * np_u + p];
    let vx = p_xv[3usize * np_u + p];
    let vy = p_xv[4usize * np_u + p];
    let vz = p_xv[5usize * np_u + p];
    let mp = p_mjp[p];
    let jpp = p_mjp[np_u + p];

    let mut c_arr = Array::<f32>::new(9usize);
    let mut f_arr = Array::<f32>::new(9usize);
    for m in 0usize..9usize {
        c_arr[m] = p_c[m * np_u + p];
        f_arr[m] = p_f[m * np_u + p];
    }

    let mut tau = Array::<f32>::new(9usize);
    compute_tau_cube(
        &f_arr,
        &c_arr,
        jpp,
        mu0,
        lam0,
        bulk,
        hardening,
        viscosity,
        &mut tau,
        mat_code,
    );

    let stress_scale = 4.0_f32 * dt * inv_dx * inv_dx * vol0;
    let mut q = Array::<f32>::new(9usize);
    for m in 0usize..9usize {
        q[m] = mp * c_arr[m] - stress_scale * tau[m];
    }
    let mvx = mp * vx;
    let mvy = mp * vy;
    let mvz = mp * vz;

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
    wx[0usize] = 0.5_f32 * (1.5_f32 - fx) * (1.5_f32 - fx);
    wx[1usize] = 0.75_f32 - (fx - 1.0_f32) * (fx - 1.0_f32);
    wx[2usize] = 0.5_f32 * (fx - 0.5_f32) * (fx - 0.5_f32);
    wy[0usize] = 0.5_f32 * (1.5_f32 - fy) * (1.5_f32 - fy);
    wy[1usize] = 0.75_f32 - (fy - 1.0_f32) * (fy - 1.0_f32);
    wy[2usize] = 0.5_f32 * (fy - 0.5_f32) * (fy - 0.5_f32);
    wz[0usize] = 0.5_f32 * (1.5_f32 - fz) * (1.5_f32 - fz);
    wz[1usize] = 0.75_f32 - (fz - 1.0_f32) * (fz - 1.0_f32);
    wz[2usize] = 0.5_f32 * (fz - 0.5_f32) * (fz - 0.5_f32);

    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let nz_i = nz as i32;
    let ny_u = ny as usize;
    let nz_u = nz as usize;

    for i in 0usize..3usize {
        let ix = bx + (i as i32);
        if ix >= 0_i32 && ix < nx_i {
            let dpx = ((ix as f32) - upx) * dx;
            for j in 0usize..3usize {
                let iy = by + (j as i32);
                if iy >= 0_i32 && iy < ny_i {
                    let dpy = ((iy as f32) - upy) * dx;
                    let wij = wx[i] * wy[j];
                    let base_n = ((ix as usize) * ny_u + (iy as usize)) * nz_u;
                    for k in 0usize..3usize {
                        let iz = bz + (k as i32);
                        if iz >= 0_i32 && iz < nz_i {
                            let dpz = ((iz as f32) - upz) * dx;
                            let w = wij * wz[k];
                            let nidx = base_n + (iz as usize);
                            let px_c = w * (mvx + q[0usize] * dpx + q[1usize] * dpy + q[2usize] * dpz);
                            let py_c = w * (mvy + q[3usize] * dpx + q[4usize] * dpy + q[5usize] * dpz);
                            let pz_c = w * (mvz + q[6usize] * dpx + q[7usize] * dpy + q[8usize] * dpz);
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

#[cube]
fn apply_wall_bc_cube(
    ix: usize,
    iy: usize,
    iz: usize,
    xix: f32,
    xiy: f32,
    xiz: f32,
    bmax_x: f32,
    bmax_y: f32,
    bmax_z: f32,
    dx: f32,
    wall_mu: f32,
    vx_in: f32,
    vy_in: f32,
    vz_in: f32,
) -> (f32, f32, f32) {
    let mut vx = vx_in;
    let mut vy = vy_in;
    let mut vz = vz_in;
    let tol = 1.0e-5_f32 * dx;

    // X walls
    let nwx = if ix <= 3usize {
        1.0_f32
    } else if xix >= bmax_x - tol {
        -1.0_f32
    } else {
        0.0_f32
    };
    if nwx != 0.0_f32 {
        let vn = vx * nwx;
        if vn < 0.0_f32 {
            vx = 0.0_f32;
            if wall_mu > 0.0_f32 {
                let vt_n = (vy * vy + vz * vz).sqrt();
                if vt_n <= -wall_mu * vn || vt_n < 1.0e-7_f32 {
                    vy = 0.0_f32;
                    vz = 0.0_f32;
                } else {
                    let s = 1.0_f32 + wall_mu * vn / vt_n;
                    vy *= s;
                    vz *= s;
                }
            }
        }
    }

    // Y walls
    let nwy = if iy <= 3usize {
        1.0_f32
    } else if xiy >= bmax_y - tol {
        -1.0_f32
    } else {
        0.0_f32
    };
    if nwy != 0.0_f32 {
        let vn = vy * nwy;
        if vn < 0.0_f32 {
            vy = 0.0_f32;
            if wall_mu > 0.0_f32 {
                let vt_n = (vx * vx + vz * vz).sqrt();
                if vt_n <= -wall_mu * vn || vt_n < 1.0e-7_f32 {
                    vx = 0.0_f32;
                    vz = 0.0_f32;
                } else {
                    let s = 1.0_f32 + wall_mu * vn / vt_n;
                    vx *= s;
                    vz *= s;
                }
            }
        }
    }

    // Z walls
    let nwz = if iz <= 3usize {
        1.0_f32
    } else if xiz >= bmax_z - tol {
        -1.0_f32
    } else {
        0.0_f32
    };
    if nwz != 0.0_f32 {
        let vn = vz * nwz;
        if vn < 0.0_f32 {
            vz = 0.0_f32;
            if wall_mu > 0.0_f32 {
                let vt_n = (vx * vx + vy * vy).sqrt();
                if vt_n <= -wall_mu * vn || vt_n < 1.0e-7_f32 {
                    vx = 0.0_f32;
                    vy = 0.0_f32;
                } else {
                    let s = 1.0_f32 + wall_mu * vn / vt_n;
                    vx *= s;
                    vy *= s;
                }
            }
        }
    }

    (vx, vy, vz)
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
) -> (bool, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
    let base = bi * comptime!(BODY_STRIDE);
    let kind = (bodies[base] + 0.5_f32).floor() as u32;
    let bpx = bodies[base + 1usize];
    let bpy = bodies[base + 2usize];
    let bpz = bodies[base + 3usize];
    let qw = bodies[base + 4usize];
    let qx = bodies[base + 5usize];
    let qy = bodies[base + 6usize];
    let qz = bodies[base + 7usize];
    let bvx = bodies[base + 8usize];
    let bvy = bodies[base + 9usize];
    let bvz = bodies[base + 10usize];
    let bwx = bodies[base + 11usize];
    let bwy = bodies[base + 12usize];
    let bwz = bodies[base + 13usize];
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
        let (p_m, nx_m, ny_m, nz_m) = body_mesh_sdf_cube(
            xlx, xly, xlz, sdf_ox, sdf_oy, sdf_oz, sdf_h, snx, sny, snz, sdf_off, sdf_data,
        );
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

/// Prepares predictor velocity `v* = p/m + dt*g` in both `rhs_vel` and `grid[1..4]` before
/// matrix-free implicit backward-Euler damped Jacobi sweeps (2 storage buffers).
#[cube(launch_unchecked)]
pub fn mpm_implicit_prepare_kernel(
    grid: &mut [f32],
    rhs_vel: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    dt: f32,
    gx: f32,
    gy: f32,
    gz: f32,
) {
    let n_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_64) + UNIT_POS;
    let n_nodes = (nx as usize) * (ny as usize) * (nz as usize);
    let nidx = n_u32 as usize;
    if nidx >= n_nodes {
        terminate!();
    }
    let mi = grid[nidx];
    if mi <= 1.0e-18_f32 {
        grid[n_nodes + nidx] = 0.0_f32;
        grid[2usize * n_nodes + nidx] = 0.0_f32;
        grid[3usize * n_nodes + nidx] = 0.0_f32;
        rhs_vel[nidx] = 0.0_f32;
        rhs_vel[n_nodes + nidx] = 0.0_f32;
        rhs_vel[2usize * n_nodes + nidx] = 0.0_f32;
        terminate!();
    }
    let inv_m = 1.0_f32 / mi;
    let vx = grid[n_nodes + nidx] * inv_m + dt * gx;
    let vy = grid[2usize * n_nodes + nidx] * inv_m + dt * gy;
    let vz = grid[3usize * n_nodes + nidx] * inv_m + dt * gz;
    grid[n_nodes + nidx] = vx;
    grid[2usize * n_nodes + nidx] = vy;
    grid[3usize * n_nodes + nidx] = vz;
    rhs_vel[nidx] = vx;
    rhs_vel[n_nodes + nidx] = vy;
    rhs_vel[2usize * n_nodes + nidx] = vz;
}

/// Matrix-free damped Jacobi sweep reading current iterate from `grid[1..4]` and writing to `vel_tmp`
/// for `(M + dt^2 * alpha * K) v = M v*` (3 storage buffers).
#[cube(launch_unchecked)]
pub fn mpm_implicit_jacobi_to_tmp_kernel(
    grid: &[f32],
    rhs_vel: &[f32],
    vel_tmp: &mut [f32],
    nx: u32,
    ny: u32,
    nz: u32,
    coeff: f32,
    omega: f32,
) {
    let n_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_64) + UNIT_POS;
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
        vel_tmp[nidx] = 0.0_f32;
        vel_tmp[n_nodes + nidx] = 0.0_f32;
        vel_tmp[2usize * n_nodes + nidx] = 0.0_f32;
        terminate!();
    }

    let iz = nidx % nz_u;
    let tmp = nidx / nz_u;
    let iy = tmp % ny_u;
    let ix = tmp / ny_u;
    let stride_x = ny_u * nz_u;
    let stride_y = nz_u;

    let mut w_sum = 0.0_f32;
    let mut svx = 0.0_f32;
    let mut svy = 0.0_f32;
    let mut svz = 0.0_f32;

    if ix > 0usize {
        let nb = nidx - stride_x;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * grid[n_nodes + nb];
            svy += wij * grid[2usize * n_nodes + nb];
            svz += wij * grid[3usize * n_nodes + nb];
        }
    }
    if ix + 1usize < nx_u {
        let nb = nidx + stride_x;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * grid[n_nodes + nb];
            svy += wij * grid[2usize * n_nodes + nb];
            svz += wij * grid[3usize * n_nodes + nb];
        }
    }
    if iy > 0usize {
        let nb = nidx - stride_y;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * grid[n_nodes + nb];
            svy += wij * grid[2usize * n_nodes + nb];
            svz += wij * grid[3usize * n_nodes + nb];
        }
    }
    if iy + 1usize < ny_u {
        let nb = nidx + stride_y;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * grid[n_nodes + nb];
            svy += wij * grid[2usize * n_nodes + nb];
            svz += wij * grid[3usize * n_nodes + nb];
        }
    }
    if iz > 0usize {
        let nb = nidx - 1usize;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * grid[n_nodes + nb];
            svy += wij * grid[2usize * n_nodes + nb];
            svz += wij * grid[3usize * n_nodes + nb];
        }
    }
    if iz + 1usize < nz_u {
        let nb = nidx + 1usize;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * grid[n_nodes + nb];
            svy += wij * grid[2usize * n_nodes + nb];
            svz += wij * grid[3usize * n_nodes + nb];
        }
    }

    let inv_d = 1.0_f32 / (mi + w_sum);
    let vx_j = (mi * rhs_vel[nidx] + svx) * inv_d;
    let vy_j = (mi * rhs_vel[n_nodes + nidx] + svy) * inv_d;
    let vz_j = (mi * rhs_vel[2usize * n_nodes + nidx] + svz) * inv_d;
    let one_m = 1.0_f32 - omega;
    vel_tmp[nidx] = one_m * grid[n_nodes + nidx] + omega * vx_j;
    vel_tmp[n_nodes + nidx] = one_m * grid[2usize * n_nodes + nidx] + omega * vy_j;
    vel_tmp[2usize * n_nodes + nidx] = one_m * grid[3usize * n_nodes + nidx] + omega * vz_j;
}

/// Matrix-free damped Jacobi sweep reading current iterate from `vel_tmp` and writing back to
/// `grid[1..4]` (3 storage buffers; mass slice `grid[0..n_nodes]` is read-only).
#[cube(launch_unchecked)]
pub fn mpm_implicit_jacobi_to_grid_kernel(
    grid: &mut [f32],
    rhs_vel: &[f32],
    vel_tmp: &[f32],
    nx: u32,
    ny: u32,
    nz: u32,
    coeff: f32,
    omega: f32,
) {
    let n_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_64) + UNIT_POS;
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
        grid[n_nodes + nidx] = 0.0_f32;
        grid[2usize * n_nodes + nidx] = 0.0_f32;
        grid[3usize * n_nodes + nidx] = 0.0_f32;
        terminate!();
    }

    let iz = nidx % nz_u;
    let tmp = nidx / nz_u;
    let iy = tmp % ny_u;
    let ix = tmp / ny_u;
    let stride_x = ny_u * nz_u;
    let stride_y = nz_u;

    let mut w_sum = 0.0_f32;
    let mut svx = 0.0_f32;
    let mut svy = 0.0_f32;
    let mut svz = 0.0_f32;

    if ix > 0usize {
        let nb = nidx - stride_x;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * vel_tmp[nb];
            svy += wij * vel_tmp[n_nodes + nb];
            svz += wij * vel_tmp[2usize * n_nodes + nb];
        }
    }
    if ix + 1usize < nx_u {
        let nb = nidx + stride_x;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * vel_tmp[nb];
            svy += wij * vel_tmp[n_nodes + nb];
            svz += wij * vel_tmp[2usize * n_nodes + nb];
        }
    }
    if iy > 0usize {
        let nb = nidx - stride_y;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * vel_tmp[nb];
            svy += wij * vel_tmp[n_nodes + nb];
            svz += wij * vel_tmp[2usize * n_nodes + nb];
        }
    }
    if iy + 1usize < ny_u {
        let nb = nidx + stride_y;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * vel_tmp[nb];
            svy += wij * vel_tmp[n_nodes + nb];
            svz += wij * vel_tmp[2usize * n_nodes + nb];
        }
    }
    if iz > 0usize {
        let nb = nidx - 1usize;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * vel_tmp[nb];
            svy += wij * vel_tmp[n_nodes + nb];
            svz += wij * vel_tmp[2usize * n_nodes + nb];
        }
    }
    if iz + 1usize < nz_u {
        let nb = nidx + 1usize;
        let mj = grid[nb];
        if mj > 1.0e-18_f32 {
            let wij = coeff * (2.0_f32 * mi * mj) / (mi + mj);
            w_sum += wij;
            svx += wij * vel_tmp[nb];
            svy += wij * vel_tmp[n_nodes + nb];
            svz += wij * vel_tmp[2usize * n_nodes + nb];
        }
    }

    let inv_d = 1.0_f32 / (mi + w_sum);
    let vx_j = (mi * rhs_vel[nidx] + svx) * inv_d;
    let vy_j = (mi * rhs_vel[n_nodes + nidx] + svy) * inv_d;
    let vz_j = (mi * rhs_vel[2usize * n_nodes + nidx] + svz) * inv_d;
    let one_m = 1.0_f32 - omega;
    grid[n_nodes + nidx] = one_m * vel_tmp[nidx] + omega * vx_j;
    grid[2usize * n_nodes + nidx] = one_m * vel_tmp[n_nodes + nidx] + omega * vy_j;
    grid[3usize * n_nodes + nidx] = one_m * vel_tmp[2usize * n_nodes + nidx] + omega * vz_j;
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
    dx: f32,
    ox: f32,
    oy: f32,
    oz: f32,
    bmax_x: f32,
    bmax_y: f32,
    bmax_z: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    wall_mu: f32,
    vel_ready: u32,
) {
    let n_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_64) + UNIT_POS;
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
    let mut vx = if vel_ready == 0u32 {
        grid[n_nodes + nidx] * inv_m + dt * gx
    } else {
        grid[n_nodes + nidx]
    };
    let mut vy = if vel_ready == 0u32 {
        grid[2usize * n_nodes + nidx] * inv_m + dt * gy
    } else {
        grid[2usize * n_nodes + nidx]
    };
    let mut vz = if vel_ready == 0u32 {
        grid[3usize * n_nodes + nidx] * inv_m + dt * gz
    } else {
        grid[3usize * n_nodes + nidx]
    };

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
            collide_body_cube(mi, xix, xiy, xiz, vx, vy, vz, bodies, sdf_data, bi);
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

    let (fx, fy, fz) = apply_wall_bc_cube(
        ix, iy, iz, xix, xiy, xiz, bmax_x, bmax_y, bmax_z, dx, wall_mu, vx, vy, vz,
    );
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
    dx: f32,
    ox: f32,
    oy: f32,
    oz: f32,
    bmax_x: f32,
    bmax_y: f32,
    bmax_z: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    wall_mu: f32,
    vel_ready: u32,
) {
    let n_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_64) + UNIT_POS;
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
    let mut vx = if vel_ready == 0u32 {
        grid[n_nodes + nidx] * inv_m + dt * gx
    } else {
        grid[n_nodes + nidx]
    };
    let mut vy = if vel_ready == 0u32 {
        grid[2usize * n_nodes + nidx] * inv_m + dt * gy
    } else {
        grid[2usize * n_nodes + nidx]
    };
    let mut vz = if vel_ready == 0u32 {
        grid[3usize * n_nodes + nidx] * inv_m + dt * gz
    } else {
        grid[3usize * n_nodes + nidx]
    };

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
            collide_body_cube(mi, xix, xiy, xiz, vx, vy, vz, bodies, sdf_data, bi);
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

    let (fx, fy, fz) = apply_wall_bc_cube(
        ix, iy, iz, xix, xiy, xiz, bmax_x, bmax_y, bmax_z, dx, wall_mu, vx, vy, vz,
    );
    grid[n_nodes + nidx] = fx;
    grid[2usize * n_nodes + nidx] = fy;
    grid[3usize * n_nodes + nidx] = fz;
}

#[cube(launch_unchecked)]
pub fn mpm_g2p_kernel(
    p_xv: &mut [f32],
    p_c: &mut [f32],
    p_f: &mut [f32],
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
    #[comptime] mat_code: u32,
) {
    let p_u32 = (CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X) * comptime!(WORKGROUP_64) + UNIT_POS;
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
    wx[0usize] = 0.5_f32 * (1.5_f32 - fx) * (1.5_f32 - fx);
    wx[1usize] = 0.75_f32 - (fx - 1.0_f32) * (fx - 1.0_f32);
    wx[2usize] = 0.5_f32 * (fx - 0.5_f32) * (fx - 0.5_f32);
    wy[0usize] = 0.5_f32 * (1.5_f32 - fy) * (1.5_f32 - fy);
    wy[1usize] = 0.75_f32 - (fy - 1.0_f32) * (fy - 1.0_f32);
    wy[2usize] = 0.5_f32 * (fy - 0.5_f32) * (fy - 0.5_f32);
    wz[0usize] = 0.5_f32 * (1.5_f32 - fz) * (1.5_f32 - fz);
    wz[1usize] = 0.75_f32 - (fz - 1.0_f32) * (fz - 1.0_f32);
    wz[2usize] = 0.5_f32 * (fz - 0.5_f32) * (fz - 0.5_f32);

    let mut vnx = 0.0_f32;
    let mut vny = 0.0_f32;
    let mut vnz = 0.0_f32;
    let mut c_new = Array::<f32>::new(9usize);
    for m in 0usize..9usize {
        c_new[m] = 0.0_f32;
    }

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
            for j in 0usize..3usize {
                let iy = by + (j as i32);
                if iy >= 0_i32 && iy < ny_i {
                    let dpy = ((iy as f32) - upy) * dx;
                    let wij = wx[i] * wy[j];
                    let base_n = ((ix as usize) * ny_u + (iy as usize)) * nz_u;
                    for k in 0usize..3usize {
                        let iz = bz + (k as i32);
                        if iz >= 0_i32 && iz < nz_i {
                            let dpz = ((iz as f32) - upz) * dx;
                            let w = wij * wz[k];
                            let nidx = base_n + (iz as usize);
                            let vxi = grid[n_nodes + nidx];
                            let vyi = grid[2usize * n_nodes + nidx];
                            let vzi = grid[3usize * n_nodes + nidx];

                            vnx += w * vxi;
                            vny += w * vyi;
                            vnz += w * vzi;

                            let wc = c_scale * w;
                            c_new[0usize] += wc * vxi * dpx;
                            c_new[1usize] += wc * vxi * dpy;
                            c_new[2usize] += wc * vxi * dpz;
                            c_new[3usize] += wc * vyi * dpx;
                            c_new[4usize] += wc * vyi * dpy;
                            c_new[5usize] += wc * vyi * dpz;
                            c_new[6usize] += wc * vzi * dpx;
                            c_new[7usize] += wc * vzi * dpy;
                            c_new[8usize] += wc * vzi * dpz;
                        }
                    }
                }
            }
        }
    }

    let pad = 1.0e-5_f32 * dx;
    p_xv[p] = (px + dt * vnx).clamp(bmin_x + pad, bmax_x - pad);
    p_xv[np_u + p] = (py + dt * vny).clamp(bmin_y + pad, bmax_y - pad);
    p_xv[2usize * np_u + p] = (pz + dt * vnz).clamp(bmin_z + pad, bmax_z - pad);
    p_xv[3usize * np_u + p] = vnx;
    p_xv[4usize * np_u + p] = vny;
    p_xv[5usize * np_u + p] = vnz;

    for m in 0usize..9usize {
        p_c[m * np_u + p] = c_new[m];
    }

    let mut inc = Array::<f32>::new(9usize);
    for m in 0usize..9usize {
        inc[m] = dt * c_new[m];
    }
    inc[0usize] += 1.0_f32;
    inc[4usize] += 1.0_f32;
    inc[8usize] += 1.0_f32;

    if comptime!(mat_code == MAT_VISCOUS) {
        let det_inc = inc[0usize] * (inc[4usize] * inc[8usize] - inc[5usize] * inc[7usize])
            - inc[1usize] * (inc[3usize] * inc[8usize] - inc[5usize] * inc[6usize])
            + inc[2usize] * (inc[3usize] * inc[7usize] - inc[4usize] * inc[6usize]);
        let j_new = (det_inc * p_mjp[np_u + p]).clamp(0.2_f32, 5.0_f32);
        p_mjp[np_u + p] = j_new;
        let s = (j_new.ln() / 3.0_f32).exp();
        for m in 0usize..9usize {
            p_f[m * np_u + p] = if m == 0usize || m == 4usize || m == 8usize { s } else { 0.0_f32 };
        }
        terminate!();
    }

    let mut f_old = Array::<f32>::new(9usize);
    for m in 0usize..9usize {
        f_old[m] = p_f[m * np_u + p];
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
            p_f[m * np_u + p] = f_tr[m];
        }
    } else {
        let mut u = Array::<f32>::new(9usize);
        let mut sig = Array::<f32>::new(3usize);
        let mut v = Array::<f32>::new(9usize);
        svd3_cube(&f_tr, &mut u, &mut sig, &mut v);

        let mut s_new = Array::<f32>::new(3usize);
        if comptime!(mat_code == MAT_SNOW) {
            s_new[0usize] = sig[0usize].clamp(0.975_f32, 1.0075_f32);
            s_new[1usize] = sig[1usize].clamp(0.975_f32, 1.0075_f32);
            s_new[2usize] = sig[2usize].clamp(0.975_f32, 1.0075_f32);
            let det_tr = (sig[0usize] * sig[1usize] * sig[2usize]).max(1.0e-6_f32);
            let det_c = (s_new[0usize] * s_new[1usize] * s_new[2usize]).max(1.0e-6_f32);
            p_mjp[np_u + p] = (p_mjp[np_u + p] * (det_tr / det_c)).clamp(0.05_f32, 20.0_f32);
        } else {
            // MAT_SAND: Klar (2016) volume-preserving Drucker-Prager return mapping
            let e0 = sig[0usize].max(1.0e-4_f32).ln();
            let e1 = sig[1usize].max(1.0e-4_f32).ln();
            let e2 = sig[2usize].max(1.0e-4_f32).ln();
            let tr_e = e0 + e1 + e2;
            if tr_e > 0.0_f32 {
                s_new[0usize] = 1.0_f32;
                s_new[1usize] = 1.0_f32;
                s_new[2usize] = 1.0_f32;
            } else {
                let e_bar = tr_e / 3.0_f32;
                let eh0 = e0 - e_bar;
                let eh1 = e1 - e_bar;
                let eh2 = e2 - e_bar;
                let nh = (eh0 * eh0 + eh1 * eh1 + eh2 * eh2).sqrt();
                let dg = nh + ((3.0_f32 * lam0 + 2.0_f32 * mu0) / (2.0_f32 * mu0)) * alpha_dp * tr_e;
                if dg <= 0.0_f32 {
                    s_new[0usize] = e0.exp();
                    s_new[1usize] = e1.exp();
                    s_new[2usize] = e2.exp();
                } else if nh > 1.0e-7_f32 {
                    let s = dg / nh;
                    s_new[0usize] = (e0 - s * eh0).exp();
                    s_new[1usize] = (e1 - s * eh1).exp();
                    s_new[2usize] = (e2 - s * eh2).exp();
                } else {
                    s_new[0usize] = 1.0_f32;
                    s_new[1usize] = 1.0_f32;
                    s_new[2usize] = 1.0_f32;
                }
            }
        }

        for i in 0usize..3usize {
            for j in 0usize..3usize {
                p_f[(i * 3usize + j) * np_u + p] = u[i * 3usize] * s_new[0usize] * v[j * 3usize]
                    + u[i * 3usize + 1usize] * s_new[1usize] * v[j * 3usize + 1usize]
                    + u[i * 3usize + 2usize] * s_new[2usize] * v[j * 3usize + 2usize];
            }
        }
    }
}

#[cube]
fn clean_speed_sq_bits(v2: f32) -> u32 {
    let bits = u32::reinterpret(v2);
    let is_zero = v2 == 0.0_f32;
    let is_bad = !is_zero
        && (((bits & 0x7F80_0000_u32) == 0x7F80_0000_u32)
            || ((bits & 0x8000_0000_u32) != 0u32));
    if is_bad {
        comptime!(NON_FINITE_SENTINEL_BITS)
    } else if is_zero {
        0u32
    } else {
        bits
    }
}

#[cube(launch_unchecked)]
pub fn mpm_stats_native_kernel(
    p_xv: &[f32],
    p_mjp: &[f32],
    stats_sums: &[Atomic<f32>],
    stats_max_v2: &[Atomic<u32>],
    np: u32,
) {
    let np_u = np as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_m = 0.0_f32;
    let mut l_ke = 0.0_f32;
    let mut l_mx = 0.0_f32;
    let mut l_my = 0.0_f32;
    let mut l_mz = 0.0_f32;
    let mut l_mv2 = 0u32;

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
        let b = clean_speed_sq_bits(v2);
        if b > l_mv2 {
            l_mv2 = b;
        }
        tid += total_threads;
    }

    let mut sh_f = Shared::<[f32]>::new_slice(1280usize);
    let mut sh_u = Shared::<[u32]>::new_slice(256usize);
    let up = UNIT_POS as usize;
    sh_f[up] = l_m;
    sh_f[256usize + up] = l_ke;
    sh_f[512usize + up] = l_mx;
    sh_f[768usize + up] = l_my;
    sh_f[1024usize + up] = l_mz;
    sh_u[up] = l_mv2;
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
            let ob = sh_u[oth];
            if ob > sh_u[up] {
                sh_u[up] = ob;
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
        stats_max_v2[0usize].fetch_max(sh_u[0usize]);
    }
}

#[cube(launch_unchecked)]
pub fn mpm_stats_cas_kernel(
    p_xv: &[f32],
    p_mjp: &[f32],
    stats_sums: &[Atomic<u32>],
    stats_max_v2: &[Atomic<u32>],
    np: u32,
) {
    let np_u = np as usize;
    let total_threads = CUBE_COUNT * (comptime!(WORKGROUP_256 as usize));
    let mut tid = ABSOLUTE_POS;
    let mut l_m = 0.0_f32;
    let mut l_ke = 0.0_f32;
    let mut l_mx = 0.0_f32;
    let mut l_my = 0.0_f32;
    let mut l_mz = 0.0_f32;
    let mut l_mv2 = 0u32;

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
        let b = clean_speed_sq_bits(v2);
        if b > l_mv2 {
            l_mv2 = b;
        }
        tid += total_threads;
    }

    let mut sh_f = Shared::<[f32]>::new_slice(1280usize);
    let mut sh_u = Shared::<[u32]>::new_slice(256usize);
    let up = UNIT_POS as usize;
    sh_f[up] = l_m;
    sh_f[256usize + up] = l_ke;
    sh_f[512usize + up] = l_mx;
    sh_f[768usize + up] = l_my;
    sh_f[1024usize + up] = l_mz;
    sh_u[up] = l_mv2;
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
            let ob = sh_u[oth];
            if ob > sh_u[up] {
                sh_u[up] = ob;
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
        stats_max_v2[0usize].fetch_max(sh_u[0usize]);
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
    p_f: Handle,
    p_mjp: Handle,
    grid: Handle,
    rhs_vel: Handle,
    vel_tmp: Handle,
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

        let grid_bytes = (4usize * cfg.n_nodes * 4) as u64;
        let part_bytes = (26usize * np * 4) as u64;
        if caps.max_storage_buffer_binding_size > 0
            && (grid_bytes > caps.max_storage_buffer_binding_size
                || part_bytes > caps.max_storage_buffer_binding_size)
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
        let mut f_buf = vec![0.0_f32; 9 * np];
        for i in 0..np {
            f_buf[i] = 1.0_f32;
            f_buf[4 * np + i] = 1.0_f32;
            f_buf[8 * np + i] = 1.0_f32;
        }
        let mp = (params.rho * vol0_f64) as f32;
        let mut mjp = vec![1.0_f32; 2 * np];
        for m in &mut mjp[..np] {
            *m = mp;
        }

        let grid_host = vec![0.0_f32; 4 * cfg.n_nodes];
        let imp_len = if params.solver_mode == SolverMode::Implicit {
            3 * cfg.n_nodes
        } else {
            1
        };
        let rhs_vel_host = vec![0.0_f32; imp_len];
        let vel_tmp_host = vec![0.0_f32; imp_len];
        let bodies_cap = 16usize;
        let bodies_host = vec![0.0_f32; bodies_cap * BODY_STRIDE];
        let wrenches_host = vec![0.0_f32; bodies_cap * 6];
        let sdf_dummy = vec![1.0_f32; 8];
        let stats_sums_host = vec![0.0_f32; 5];
        let stats_max_host = vec![0u32; 1];

        let p_xv = HostStaging::upload_slice(&client, &xv);
        let p_c = HostStaging::upload_slice(&client, &c_buf);
        let p_f = HostStaging::upload_slice(&client, &f_buf);
        let p_mjp = HostStaging::upload_slice(&client, &mjp);
        let grid = HostStaging::upload_slice(&client, &grid_host);
        let rhs_vel = HostStaging::upload_slice(&client, &rhs_vel_host);
        let vel_tmp = HostStaging::upload_slice(&client, &vel_tmp_host);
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
            p_f,
            p_mjp,
            grid,
            rhs_vel,
            vel_tmp,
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
    pub fn step_macro(
        &mut self,
        dt: f64,
        bodies: &[RigidBodyState],
    ) -> Result<(StepStats, Vec<RigidWrench>), String> {
        if !(dt.is_finite() && dt >= 0.0) {
            return Err("step dt must be finite and >= 0".into());
        }
        if dt == 0.0 {
            let stats = self.read_stats(0)?;
            let wrenches = bodies
                .iter()
                .map(|b| RigidWrench {
                    id: b.id,
                    force: [0.0; 3],
                    torque: [0.0; 3],
                })
                .collect();
            return Ok((stats, wrenches));
        }

        let nb = bodies.len();
        if nb > self.bodies_cap {
            self.bodies_cap = nb.next_power_of_two();
            self.bodies_buf =
                HostStaging::upload_slice(&self.client, &vec![0.0_f32; self.bodies_cap * BODY_STRIDE]);
            self.wrenches_cap = self.bodies_cap;
            self.wrenches_buf =
                HostStaging::upload_slice(&self.client, &vec![0.0_f32; self.wrenches_cap * 6]);
        }

        // Clear wrench & stats accumulators
        self.clear_accumulators(nb);

        let body_max_v = bodies
            .iter()
            .map(|b| (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt())
            .fold(0.0_f64, f64::max);
        let (n_sub, dt_sub) = self
            .params
            .substeps_for(&self.cfg, dt, self.last_max_speed.max(body_max_v));
        let dt_f32 = dt_sub as f32;
        let dx_f32 = self.params.dx as f32;
        let inv_dx = 1.0_f32 / dx_f32;
        let [nx, ny, nz] = [
            self.cfg.dims[0] as u32,
            self.cfg.dims[1] as u32,
            self.cfg.dims[2] as u32,
        ];
        let n_nodes = self.cfg.n_nodes;
        let mat_code = material_code(self.params.material);
        let native_f32_atomic = self.caps.shader_float32_atomic;

        let mut body_step = bodies.to_vec();
        let mut body_packed = vec![0.0_f32; nb.max(1) * BODY_STRIDE];

        // Resolve per-body mesh SDF metadata (pre-registered or inline)
        let has_inline_sdf = bodies
            .iter()
            .any(|b| b.kind == RigidBodyKind::MeshSdf && b.mesh_sdf.is_some());
        let mut step_sdf_meta: Vec<([f32; 3], f32, [u32; 3], u32)> =
            vec![([0.0; 3], 1.0, [0; 3], 0); nb];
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

        let is_implicit = self.params.solver_mode == SolverMode::Implicit;
        let inv_dx2 = inv_dx * inv_dx;
        let visc_coeff = if self.params.material == MaterialKind::Viscous && self.params.viscosity > 0.0 {
            dt_f32 * (self.params.viscosity as f32) * inv_dx2 / (self.params.rho as f32)
        } else {
            0.0_f32
        };
        let implicit_coeff = dt_f32 * dt_f32 * (self.cfg.implicit_wave_speed_sq as f32) * inv_dx2 + visc_coeff;
        let vel_ready: u32 = if is_implicit && implicit_coeff > 0.0_f32 { 1 } else { 0 };

        for sub in 0..n_sub {
            if nb > 0 {
                pack_bodies(&body_step, &step_sdf_meta, &mut body_packed);
                HostStaging::write_bytes(
                    &self.client,
                    &self.bodies_buf,
                    bytemuck::cast_slice(&body_packed),
                );
            }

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
            let (cc_p, cd_p) = linear_dispatch_64(self.np as u32);
            unsafe {
                if native_f32_atomic {
                    mpm_p2g_native_kernel::launch_unchecked(
                        &self.client,
                        cc_p.clone(),
                        cd_p,
                        BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                        BufferArg::from_raw_parts(self.p_c.clone(), 9 * self.np),
                        BufferArg::from_raw_parts(self.p_f.clone(), 9 * self.np),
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
                        self.params.hardening as f32,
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
                        BufferArg::from_raw_parts(self.p_f.clone(), 9 * self.np),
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
                        self.params.hardening as f32,
                        self.params.viscosity as f32,
                        mat_code,
                    );
                }
            }

            // 3. Optional implicit backward-Euler grid momentum solve (matrix-free damped Jacobi)
            let (cc_g, cd_g) = linear_dispatch_64(n_nodes as u32);
            if vel_ready != 0 {
                unsafe {
                    mpm_implicit_prepare_kernel::launch_unchecked(
                        &self.client,
                        cc_g.clone(),
                        cd_g,
                        BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                        BufferArg::from_raw_parts(self.rhs_vel.clone(), 3 * n_nodes),
                        nx,
                        ny,
                        nz,
                        dt_f32,
                        self.params.gravity[0] as f32,
                        self.params.gravity[1] as f32,
                        self.params.gravity[2] as f32,
                    );
                    // 16 ping-pong pairs = 32 damped Jacobi sweeps (omega = 0.65); final iterate
                    // lands directly in `self.grid[n_nodes..4*n_nodes]`.
                    let omega = 0.65_f32;
                    for _pair in 0..16 {
                        mpm_implicit_jacobi_to_tmp_kernel::launch_unchecked(
                            &self.client,
                            cc_g.clone(),
                            cd_g,
                            BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                            BufferArg::from_raw_parts(self.rhs_vel.clone(), 3 * n_nodes),
                            BufferArg::from_raw_parts(self.vel_tmp.clone(), 3 * n_nodes),
                            nx,
                            ny,
                            nz,
                            implicit_coeff,
                            omega,
                        );
                        mpm_implicit_jacobi_to_grid_kernel::launch_unchecked(
                            &self.client,
                            cc_g.clone(),
                            cd_g,
                            BufferArg::from_raw_parts(self.grid.clone(), 4 * n_nodes),
                            BufferArg::from_raw_parts(self.rhs_vel.clone(), 3 * n_nodes),
                            BufferArg::from_raw_parts(self.vel_tmp.clone(), 3 * n_nodes),
                            nx,
                            ny,
                            nz,
                            implicit_coeff,
                            omega,
                        );
                    }
                }
            }

            // 3b. Grid update + SDF collision (analytic & MeshSdf) + wall BCs
            let b_len = self.bodies_cap * BODY_STRIDE;
            let w_len = self.wrenches_cap * 6;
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
                        dx_f32,
                        self.cfg.origin[0] as f32,
                        self.cfg.origin[1] as f32,
                        self.cfg.origin[2] as f32,
                        self.params.box_max[0] as f32,
                        self.params.box_max[1] as f32,
                        self.params.box_max[2] as f32,
                        self.params.gravity[0] as f32,
                        self.params.gravity[1] as f32,
                        self.params.gravity[2] as f32,
                        self.cfg.wall_friction as f32,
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
                        dx_f32,
                        self.cfg.origin[0] as f32,
                        self.cfg.origin[1] as f32,
                        self.cfg.origin[2] as f32,
                        self.params.box_max[0] as f32,
                        self.params.box_max[1] as f32,
                        self.params.box_max[2] as f32,
                        self.params.gravity[0] as f32,
                        self.params.gravity[1] as f32,
                        self.params.gravity[2] as f32,
                        self.cfg.wall_friction as f32,
                        vel_ready,
                    );
                }
            }

            // 4. G2P gather + advection + constitutive return mapping
            unsafe {
                mpm_g2p_kernel::launch_unchecked(
                    &self.client,
                    cc_p,
                    cd_p,
                    BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                    BufferArg::from_raw_parts(self.p_c.clone(), 9 * self.np),
                    BufferArg::from_raw_parts(self.p_f.clone(), 9 * self.np),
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
                    mat_code,
                );
            }

            if sub + 1 < n_sub && nb > 0 {
                for b in &mut body_step {
                    b.pos[0] += dt_sub * b.vel[0];
                    b.pos[1] += dt_sub * b.vel[1];
                    b.pos[2] += dt_sub * b.vel[2];
                }
            }
        }

        self.t += dt;
        self.total_substeps += u64::from(n_sub);

        let stats = self.read_stats(n_sub)?;
        self.last_max_speed = stats.max_speed;

        let wrenches = if nb > 0 {
            let raw_w = HostStaging::read_typed::<f32>(&self.client, self.wrenches_buf.clone())?;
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

    fn clear_accumulators(&self, nb: usize) {
        let w_len = (nb.max(1) * 6) as u32;
        let (cc_w, cd_w) = linear_dispatch_256(w_len);
        let (cc_s, cd_s) = (CubeCount::Static(1, 1, 1), CubeDim::new_1d(WORKGROUP_256));
        unsafe {
            mpm_clear_f32_kernel::launch_unchecked(
                &self.client,
                cc_w,
                cd_w,
                BufferArg::from_raw_parts(self.wrenches_buf.clone(), self.wrenches_cap * 6),
                w_len,
            );
            mpm_clear_f32_kernel::launch_unchecked(
                &self.client,
                cc_s.clone(),
                cd_s,
                BufferArg::from_raw_parts(self.stats_sums.clone(), 5),
                5,
            );
            mpm_clear_u32_kernel::launch_unchecked(
                &self.client,
                cc_s,
                cd_s,
                BufferArg::from_raw_parts(self.stats_max_v2.clone(), 1),
                1,
            );
        }
    }

    /// Runs workgroup reduction over particles and reads back 6 scalar statistics.
    pub fn read_stats(&self, substeps: u32) -> Result<StepStats, String> {
        let n_groups = (self.np as u32).div_ceil(WORKGROUP_256).clamp(1, MAX_GRID_X);
        let cc = CubeCount::Static(n_groups, 1, 1);
        let cd = CubeDim::new_1d(WORKGROUP_256);
        unsafe {
            if self.caps.shader_float32_atomic {
                mpm_stats_native_kernel::launch_unchecked(
                    &self.client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                    BufferArg::from_raw_parts(self.p_mjp.clone(), 2 * self.np),
                    BufferArg::from_raw_parts(self.stats_sums.clone(), 5),
                    BufferArg::from_raw_parts(self.stats_max_v2.clone(), 1),
                    self.np as u32,
                );
            } else {
                mpm_stats_cas_kernel::launch_unchecked(
                    &self.client,
                    cc,
                    cd,
                    BufferArg::from_raw_parts(self.p_xv.clone(), 6 * self.np),
                    BufferArg::from_raw_parts(self.p_mjp.clone(), 2 * self.np),
                    BufferArg::from_raw_parts(self.stats_sums.clone(), 5),
                    BufferArg::from_raw_parts(self.stats_max_v2.clone(), 1),
                    self.np as u32,
                );
            }
        }

        let raw = HostStaging::read_many_sync(
            &self.client,
            vec![self.stats_sums.clone(), self.stats_max_v2.clone()],
        )?;
        let sums = f32::from_bytes(&raw[0]);
        let max_bits = u32::from_bytes(&raw[1])[0];
        let v2_max = f32::from_bits(max_bits);
        if !v2_max.is_finite() {
            return Err("MPM GPU instability detected (non-finite particle velocity)".into());
        }
        let total_mass = f64::from(sums[0]);
        let ke = f64::from(sums[1]);
        let inv_m = if total_mass > 0.0 { 1.0 / total_mass } else { 0.0 };
        Ok(StepStats {
            t: self.t,
            substeps,
            particle_count: self.np,
            total_mass,
            kinetic_energy: ke,
            com: [
                f64::from(sums[2]) * inv_m,
                f64::from(sums[3]) * inv_m,
                f64::from(sums[4]) * inv_m,
            ],
            max_speed: f64::from(v2_max.max(0.0).sqrt()),
        })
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

    /// Reads deterministically downsampled particle positions `[[x, y, z], ...]` back to host
    /// (capped at `max_particles`, returning `(positions, total_count)`).
    pub fn export_positions(&self, max_particles: usize) -> Result<(Vec<[f32; 3]>, usize), String> {
        let xv = HostStaging::read_typed::<f32>(&self.client, self.p_xv.clone())?;
        let total = self.np;
        let cap = max_particles.max(1);
        if total <= cap {
            let mut out = Vec::with_capacity(total);
            for i in 0..total {
                out.push([xv[i], xv[total + i], xv[2 * total + i]]);
            }
            Ok((out, total))
        } else {
            let mut out = Vec::with_capacity(cap);
            for k in 0..cap {
                let idx = (k * total) / cap;
                out.push([xv[idx], xv[total + idx], xv[2 * total + idx]]);
            }
            Ok((out, total))
        }
    }
}

fn pack_bodies(
    bodies: &[RigidBodyState],
    sdf_meta: &[([f32; 3], f32, [u32; 3], u32)],
    dst: &mut [f32],
) {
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
        let (so, sh, sdims, soff) = sdf_meta
            .get(bi)
            .copied()
            .unwrap_or(([0.0; 3], 1.0, [0; 3], 0));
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
