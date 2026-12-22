//! Compact in-process pure-Rust Rayon `f64` MLS-MPM / APIC fallback solver.
//!
//! Keeps `omp` free of `cubecl` dependencies while executing identically to `mpm::cpu` when
//! `backend = CPU` or when the `omp-mpm` GPU helper executable is not present in `Auto (GPU)` mode.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

const PARALLEL_THRESHOLD: usize = 1024;

#[derive(Clone, Copy)]
struct ActiveCell {
    mass: f64,
    corners: [usize; 8],
}

const CORNER_SIGNS: [[f64; 7]; 8] = [
    [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
    [-1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0],
    [1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0],
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
];

/// Constitutive material selection matching `mpm::materials::MaterialKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialKind {
    Sand,
    Snow,
    SoftSolid,
    Viscous,
}

impl MaterialKind {
    pub fn from_choice(choice: &str) -> Self {
        if choice.starts_with("Snow") {
            Self::Snow
        } else if choice.starts_with("Soft") {
            Self::SoftSolid
        } else if choice.starts_with("Viscous") {
            Self::Viscous
        } else {
            Self::Sand
        }
    }

    pub fn protocol_str(self) -> &'static str {
        match self {
            Self::Sand => "sand",
            Self::Snow => "snow",
            Self::SoftSolid => "soft_solid",
            Self::Viscous => "viscous",
        }
    }
}

/// Grid momentum time-integration mode matching `mpm::materials::SolverMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolverMode {
    #[default]
    Explicit,
    Implicit,
}

impl SolverMode {
    pub fn from_choice(choice: &str) -> Self {
        if choice.eq_ignore_ascii_case("Implicit") { Self::Implicit } else { Self::Explicit }
    }

    pub fn protocol_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Implicit => "implicit",
        }
    }
}

/// Regular 3D signed distance field grid in body-local coordinates (`phi < 0` inside).
#[derive(Clone, Debug)]
pub struct MeshSdfGrid {
    pub origin: [f64; 3],
    pub h: f64,
    pub dims: [usize; 3],
    pub values: Vec<f32>,
}

impl MeshSdfGrid {
    #[inline]
    pub fn sample_trilinear(&self, u: [f64; 3]) -> f64 {
        let [nx, ny, nz] = self.dims;
        let ux = u[0].clamp(0.0, (nx - 1) as f64);
        let uy = u[1].clamp(0.0, (ny - 1) as f64);
        let uz = u[2].clamp(0.0, (nz - 1) as f64);

        let i0 = (ux.floor() as usize).min(nx - 2);
        let j0 = (uy.floor() as usize).min(ny - 2);
        let k0 = (uz.floor() as usize).min(nz - 2);
        let tx = (ux - i0 as f64).clamp(0.0, 1.0);
        let ty = (uy - j0 as f64).clamp(0.0, 1.0);
        let tz = (uz - k0 as f64).clamp(0.0, 1.0);

        let at = |i: usize, j: usize, k: usize| -> f64 { f64::from(self.values[(i * ny + j) * nz + k]) };

        let c00 = at(i0, j0, k0) * (1.0 - tz) + at(i0, j0, k0 + 1) * tz;
        let c01 = at(i0, j0 + 1, k0) * (1.0 - tz) + at(i0, j0 + 1, k0 + 1) * tz;
        let c10 = at(i0 + 1, j0, k0) * (1.0 - tz) + at(i0 + 1, j0, k0 + 1) * tz;
        let c11 = at(i0 + 1, j0 + 1, k0) * (1.0 - tz) + at(i0 + 1, j0 + 1, k0 + 1) * tz;
        let c0 = c00 * (1.0 - ty) + c01 * ty;
        let c1 = c10 * (1.0 - ty) + c11 * ty;
        c0 * (1.0 - tx) + c1 * tx
    }

    #[inline]
    pub fn eval_grad_local(&self, xl: [f64; 3]) -> (f64, [f64; 3]) {
        let [nx, ny, nz] = self.dims;
        if nx < 2 || ny < 2 || nz < 2 || self.values.len() < nx * ny * nz || self.h <= 0.0 {
            return (1.0, [0.0, 0.0, 1.0]);
        }
        let inv_h = 1.0 / self.h;
        let max_u = [(nx - 1) as f64, (ny - 1) as f64, (nz - 1) as f64];
        let u = [(xl[0] - self.origin[0]) * inv_h, (xl[1] - self.origin[1]) * inv_h, (xl[2] - self.origin[2]) * inv_h];
        let uc = [u[0].clamp(0.0, max_u[0]), u[1].clamp(0.0, max_u[1]), u[2].clamp(0.0, max_u[2])];
        let diff = [
            xl[0] - (self.origin[0] + uc[0] * self.h),
            xl[1] - (self.origin[1] + uc[1] * self.h),
            xl[2] - (self.origin[2] + uc[2] * self.h),
        ];
        let dn = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
        let phi_c = self.sample_trilinear(uc);
        if dn > 1e-12 {
            return (phi_c + dn, [diff[0] / dn, diff[1] / dn, diff[2] / dn]);
        }

        const DU: f64 = 0.5;
        let uxp = (uc[0] + DU).min(max_u[0]);
        let uxm = (uc[0] - DU).max(0.0);
        let uyp = (uc[1] + DU).min(max_u[1]);
        let uym = (uc[1] - DU).max(0.0);
        let uzp = (uc[2] + DU).min(max_u[2]);
        let uzm = (uc[2] - DU).max(0.0);

        let gx = (self.sample_trilinear([uxp, uc[1], uc[2]]) - self.sample_trilinear([uxm, uc[1], uc[2]]))
            / ((uxp - uxm).max(1e-6) * self.h);
        let gy = (self.sample_trilinear([uc[0], uyp, uc[2]]) - self.sample_trilinear([uc[0], uym, uc[2]]))
            / ((uyp - uym).max(1e-6) * self.h);
        let gz = (self.sample_trilinear([uc[0], uc[1], uzp]) - self.sample_trilinear([uc[0], uc[1], uzm]))
            / ((uzp - uzm).max(1e-6) * self.h);

        let gn = (gx * gx + gy * gy + gz * gz).sqrt();
        let n_loc = if gn > 1e-12 { [gx / gn, gy / gn, gz / gn] } else { [0.0, 0.0, 1.0] };
        (phi_c, n_loc)
    }
}

/// Rigid-body SDF primitive shape matching `mpm::materials::RigidBodyKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RigidKind {
    Box,
    Sphere,
    Cylinder,
    Ellipsoid,
    MeshSdf,
    Plane,
}

impl RigidKind {
    pub fn protocol_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Sphere => "sphere",
            Self::Cylinder => "cylinder",
            Self::Ellipsoid => "ellipsoid",
            Self::MeshSdf => "mesh_sdf",
            Self::Plane => "plane",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BodyKinState {
    pub id: i32,
    pub kind: RigidKind,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub vel: [f64; 3],
    pub angvel: [f64; 3],
    pub dims: [f64; 3],
    pub offset: [f64; 3],
    pub mu: f64,
    pub mesh_sdf: Option<Arc<MeshSdfGrid>>,
}

#[derive(Clone, Debug)]
pub struct MpmDomainCfg {
    pub material: MaterialKind,
    pub box_min: [f64; 3],
    pub box_max: [f64; 3],
    pub seed_min: [f64; 3],
    pub seed_max: [f64; 3],
    pub dx: f64,
    pub rho: f64,
    pub young: f64,
    pub nu: f64,
    pub friction_angle: f64,
    pub hardening: f64,
    pub viscosity: f64,
    pub wall_friction: f64,
    pub side_wall_friction: f64,
    pub ppc: usize,
    pub cfl: f64,
    pub gravity: [f64; 3],
    pub init_vel: [f64; 3],
    pub solver_mode: SolverMode,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FallbackStats {
    pub substeps: u32,
    pub particle_count: usize,
    pub total_mass: f64,
    pub kinetic_energy: f64,
    pub com: [f64; 3],
    pub max_speed: f64,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    pub mean_pressure: f64,
    pub max_plastic_strain: f64,
    pub mean_density: f64,
    /// Total plastic, viscous, and contact/wall frictional dissipation energy [J] over the macro step. Domain walls
    /// contribute only the tangential kinetic energy removed by their Coulomb friction (the friction work); the normal
    /// velocity removed at a wall is the wall reaction and is not counted.
    pub dissipation_energy: f64,
    /// Step-averaged mechanical-to-thermal dissipation power `dissipation_energy / dt` [W].
    pub dissipation_power: f64,
}

#[inline]
fn floor_face_index(gravity: [f64; 3]) -> usize {
    let ax = gravity[0].abs();
    let ay = gravity[1].abs();
    let az = gravity[2].abs();
    if ax <= 1e-12 && ay <= 1e-12 && az <= 1e-12 {
        4
    } else if az >= ax && az >= ay {
        if gravity[2] <= 0.0 { 4 } else { 5 }
    } else if ay >= ax {
        if gravity[1] <= 0.0 { 2 } else { 3 }
    } else if gravity[0] <= 0.0 {
        0
    } else {
        1
    }
}

#[inline]
fn atomic_add_f64(cell: &AtomicU64, delta: f64) {
    if delta == 0.0 {
        return;
    }
    let mut old = cell.load(Ordering::Relaxed);
    loop {
        let new = (f64::from_bits(old) + delta).to_bits();
        match cell.compare_exchange_weak(old, new, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(actual) => old = actual,
        }
    }
}

#[inline]
fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let tx = 2.0 * (y * v[2] - z * v[1]);
    let ty = 2.0 * (z * v[0] - x * v[2]);
    let tz = 2.0 * (x * v[1] - y * v[0]);
    [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)]
}

#[inline]
fn advance_quat(q: [f64; 4], angvel: [f64; 3], dt: f64) -> [f64; 4] {
    let w2 = angvel[0] * angvel[0] + angvel[1] * angvel[1] + angvel[2] * angvel[2];
    if dt == 0.0 || w2 <= 1e-30 {
        return q;
    }
    let wn = w2.sqrt();
    let half_th = 0.5 * wn * dt;
    let (c, s_over_w) = if half_th < 1e-4 {
        (1.0 - 0.5 * half_th * half_th, 0.5 * dt * (1.0 - half_th * half_th / 6.0))
    } else {
        (half_th.cos(), half_th.sin() / wn)
    };
    let dq = [c, s_over_w * angvel[0], s_over_w * angvel[1], s_over_w * angvel[2]];
    let out = [
        dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2] - dq[3] * q[3],
        dq[0] * q[1] + dq[1] * q[0] + dq[2] * q[3] - dq[3] * q[2],
        dq[0] * q[2] - dq[1] * q[3] + dq[2] * q[0] + dq[3] * q[1],
        dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1] + dq[3] * q[0],
    ];
    let n = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
    if n > 1e-12 {
        let inv = 1.0 / n;
        [out[0] * inv, out[1] * inv, out[2] * inv, out[3] * inv]
    } else {
        q
    }
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

#[inline]
fn mat3_det(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn svd3(f: [[f64; 3]; 3]) -> ([[f64; 3]; 3], [f64; 3], [[f64; 3]; 3]) {
    let mut s = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            s[i][j] = f[0][i] * f[0][j] + f[1][i] * f[1][j] + f[2][i] * f[2][j];
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for _ in 0..6 {
        for (p, q) in PAIRS {
            let (app, aqq, apq) = (s[p][p], s[q][q], s[p][q]);
            if apq.abs() <= 1e-15 * (app.abs() + aqq.abs() + 1.0) {
                continue;
            }
            let d = app - aqq;
            let g = 2.0 * apq;
            let r = d.hypot(g);
            let sgn_d = if d >= 0.0 { 1.0 } else { -1.0 };
            let c = (0.5 * (1.0 + d.abs() / r)).sqrt();
            let sn = (sgn_d * g) / (2.0 * r * c);
            for row in 0..3 {
                let (sp, sq) = (c * s[row][p] + sn * s[row][q], -sn * s[row][p] + c * s[row][q]);
                s[row][p] = sp;
                s[row][q] = sq;
                let (vp, vq) = (c * v[row][p] + sn * v[row][q], -sn * v[row][p] + c * v[row][q]);
                v[row][p] = vp;
                v[row][q] = vq;
            }
            for col in 0..3 {
                let (sp, sq) = (c * s[p][col] + sn * s[q][col], -sn * s[p][col] + c * s[q][col]);
                s[p][col] = sp;
                s[q][col] = sq;
            }
            s[p][q] = 0.0;
            s[q][p] = 0.0;
        }
    }
    let mut b = mat3_mul(f, v);
    if mat3_det(v) < 0.0 {
        for row in 0..3 {
            v[row][2] = -v[row][2];
            b[row][2] = -b[row][2];
        }
    }
    let mut n2 = [0.0; 3];
    for k in 0..3 {
        n2[k] = b[0][k] * b[0][k] + b[1][k] * b[1][k] + b[2][k] * b[2][k];
    }
    for (i, j) in PAIRS {
        if n2[i] < n2[j] {
            n2.swap(i, j);
            for row in 0..3 {
                b[row].swap(i, j);
                v[row].swap(i, j);
                b[row][2] = -b[row][2];
                v[row][2] = -v[row][2];
            }
        }
    }
    let n0 = (b[0][0] * b[0][0] + b[1][0] * b[1][0] + b[2][0] * b[2][0]).sqrt();
    let u0 = if n0 > 1e-12 { [b[0][0] / n0, b[1][0] / n0, b[2][0] / n0] } else { [1.0, 0.0, 0.0] };
    let dot01 = u0[0] * b[0][1] + u0[1] * b[1][1] + u0[2] * b[2][1];
    let b1 = [b[0][1] - dot01 * u0[0], b[1][1] - dot01 * u0[1], b[2][1] - dot01 * u0[2]];
    let n1 = (b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]).sqrt();
    let u1 = if n1 > 1e-12 {
        [b1[0] / n1, b1[1] / n1, b1[2] / n1]
    } else {
        let mut e = [0.0; 3];
        if u0[0].abs() <= u0[1].abs() && u0[0].abs() <= u0[2].abs() {
            e[0] = 1.0;
        } else if u0[1].abs() <= u0[2].abs() {
            e[1] = 1.0;
        } else {
            e[2] = 1.0;
        }
        let c1 = cross(u0, e);
        let cn = (c1[0] * c1[0] + c1[1] * c1[1] + c1[2] * c1[2]).sqrt();
        [c1[0] / cn, c1[1] / cn, c1[2] / cn]
    };
    let u2 = cross(u0, u1);
    let u = [[u0[0], u1[0], u2[0]], [u0[1], u1[1], u2[1]], [u0[2], u1[2], u2[2]]];
    let sig = [
        u[0][0] * b[0][0] + u[1][0] * b[1][0] + u[2][0] * b[2][0],
        u[0][1] * b[0][1] + u[1][1] * b[1][1] + u[2][1] * b[2][1],
        u[0][2] * b[0][2] + u[1][2] * b[1][2] + u[2][2] * b[2][2],
    ];
    (u, sig, v)
}

#[inline]
fn eval_body_sdf(b: &BodyKinState, xi: [f64; 3]) -> (f64, [f64; 3]) {
    let off_w = qrot(b.quat, b.offset);
    let dx = [xi[0] - (b.pos[0] + off_w[0]), xi[1] - (b.pos[1] + off_w[1]), xi[2] - (b.pos[2] + off_w[2])];
    let xl = qrot([b.quat[0], -b.quat[1], -b.quat[2], -b.quat[3]], dx);
    let (phi, n_loc) = match b.kind {
        RigidKind::Sphere => {
            let r = b.dims[0].abs().max(1e-9);
            let d = (xl[0] * xl[0] + xl[1] * xl[1] + xl[2] * xl[2]).sqrt();
            (d - r, if d > 1e-12 { [xl[0] / d, xl[1] / d, xl[2] / d] } else { [0.0, 0.0, 1.0] })
        }
        RigidKind::Box => {
            let (hx, hy, hz) = (b.dims[0].abs().max(1e-9), b.dims[1].abs().max(1e-9), b.dims[2].abs().max(1e-9));
            let q = [xl[0].abs() - hx, xl[1].abs() - hy, xl[2].abs() - hz];
            let (ox, oy, oz) = (q[0].max(0.0), q[1].max(0.0), q[2].max(0.0));
            let out_d = (ox * ox + oy * oy + oz * oz).sqrt();
            let in_d = q[0].max(q[1]).max(q[2]).min(0.0);
            let n = if out_d > 1e-12 {
                [xl[0].signum() * ox / out_d, xl[1].signum() * oy / out_d, xl[2].signum() * oz / out_d]
            } else if q[0] >= q[1] && q[0] >= q[2] {
                [if xl[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0]
            } else if q[1] >= q[2] {
                [0.0, if xl[1] >= 0.0 { 1.0 } else { -1.0 }, 0.0]
            } else {
                [0.0, 0.0, if xl[2] >= 0.0 { 1.0 } else { -1.0 }]
            };
            (out_d + in_d, n)
        }
        RigidKind::Cylinder => {
            let r = b.dims[0].abs().max(1e-9);
            let hl = b.dims[1].abs().max(1e-9);
            let ax = (b.dims[2].round() as i32).clamp(0, 2) as usize;
            let (u, v, z) = match ax {
                0 => (xl[1], xl[2], xl[0]),
                1 => (xl[0], xl[2], xl[1]),
                _ => (xl[0], xl[1], xl[2]),
            };
            let rp = (u * u + v * v).sqrt();
            let (dr, dz) = (rp - r, z.abs() - hl);
            let (odr, odz) = (dr.max(0.0), dz.max(0.0));
            let out_d = (odr * odr + odz * odz).sqrt();
            let in_d = dr.max(dz).min(0.0);
            let (nu, nv, nz) = if out_d > 1e-12 {
                let nr = odr / out_d;
                let (cu, cv) = if rp > 1e-12 { (u / rp, v / rp) } else { (1.0, 0.0) };
                (nr * cu, nr * cv, z.signum() * odz / out_d)
            } else if dr >= dz {
                if rp > 1e-12 { (u / rp, v / rp, 0.0) } else { (1.0, 0.0, 0.0) }
            } else {
                (0.0, 0.0, if z >= 0.0 { 1.0 } else { -1.0 })
            };
            let n_loc = match ax {
                0 => [nz, nu, nv],
                1 => [nu, nz, nv],
                _ => [nu, nv, nz],
            };
            (out_d + in_d, n_loc)
        }
        RigidKind::Ellipsoid => {
            let (rx, ry, rz) = (b.dims[0].abs().max(1e-9), b.dims[1].abs().max(1e-9), b.dims[2].abs().max(1e-9));
            let q0 = [xl[0] / rx, xl[1] / ry, xl[2] / rz];
            let k0 = (q0[0] * q0[0] + q0[1] * q0[1] + q0[2] * q0[2]).sqrt();
            let q1 = [xl[0] / (rx * rx), xl[1] / (ry * ry), xl[2] / (rz * rz)];
            let k1 = (q1[0] * q1[0] + q1[1] * q1[1] + q1[2] * q1[2]).sqrt();
            if k1 > 1e-12 {
                (k0 * (k0 - 1.0) / k1, [q1[0] / k1, q1[1] / k1, q1[2] / k1])
            } else {
                (-rx.min(ry).min(rz), [0.0, 0.0, 1.0])
            }
        }
        RigidKind::MeshSdf => {
            if let Some(g) = &b.mesh_sdf {
                g.eval_grad_local(xl)
            } else {
                (1.0, [0.0, 0.0, 1.0])
            }
        }
        RigidKind::Plane => {
            let nlen = (b.dims[0] * b.dims[0] + b.dims[1] * b.dims[1] + b.dims[2] * b.dims[2]).sqrt();
            let n = if nlen > 1e-12 { [b.dims[0] / nlen, b.dims[1] / nlen, b.dims[2] / nlen] } else { [0.0, 0.0, 1.0] };
            (xl[0] * n[0] + xl[1] * n[1] + xl[2] * n[2], n)
        }
    };
    (phi, qrot(b.quat, n_loc))
}

/// Pure-Rust Rayon CPU fallback solver matching `mpm::cpu::MpmCpuEngine`.
pub struct CpuFallbackSolver {
    cfg: MpmDomainCfg,
    origin: [f64; 3],
    dims: [usize; 3],
    mu0: f64,
    lam0: f64,
    mu0_base: f64,
    lam0_base: f64,
    bulk: f64,
    alpha_dp: f64,
    alpha_dp_base: f64,
    temp_scale: f64,
    wall_mu: f64,
    side_wall_mu: f64,
    floor_face: usize,
    c_wave: f64,
    implicit_shear_speed_sq: f64,
    implicit_lame_speed_sq: f64,
    x: Vec<[f64; 3]>,
    v: Vec<[f64; 3]>,
    c: Vec<[[f64; 3]; 3]>,
    f: Vec<[[f64; 3]; 3]>,
    tau: Vec<[f64; 6]>,
    jp: Vec<f64>,
    m: Vec<f64>,
    vol0: f64,
    last_max_speed: f64,
    gm: Vec<AtomicU64>,
    gpx: Vec<AtomicU64>,
    gpy: Vec<AtomicU64>,
    gpz: Vec<AtomicU64>,
    gm_val: Vec<f64>,
    gvx: Vec<f64>,
    gvy: Vec<f64>,
    gvz: Vec<f64>,
    pcg_node_to_active: Vec<i32>,
    pcg_cell_to_active: Vec<i32>,
    pcg_node_bc_mask: Vec<u8>,
    pcg_active_nodes: Vec<usize>,
    pcg_bc_mask: Vec<u8>,
    pcg_active_cells: Vec<ActiveCell>,
    pcg_inc_cells: Vec<[(usize, u8); 8]>,
    pcg_m_act: Vec<f64>,
    pcg_v_act: Vec<[f64; 3]>,
    pcg_diag: Vec<f64>,
    pcg_r: Vec<[f64; 3]>,
    pcg_z: Vec<[f64; 3]>,
    pcg_p: Vec<[f64; 3]>,
    pcg_q: Vec<[f64; 3]>,
    pcg_cell_stress: Vec<[f64; 6]>,
    pcg_cell_hg: Vec<[[f64; 3]; 4]>,
}

impl CpuFallbackSolver {
    pub fn new(cfg: MpmDomainCfg) -> Result<Self, String> {
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for k in 0..3 {
            lo[k] = cfg.seed_min[k].max(cfg.box_min[k]);
            hi[k] = cfg.seed_max[k].min(cfg.box_max[k]);
            if hi[k] <= lo[k] {
                return Err("seed region does not overlap domain box".into());
            }
        }
        let origin = [cfg.box_min[0] - 3.0 * cfg.dx, cfg.box_min[1] - 3.0 * cfg.dx, cfg.box_min[2] - 3.0 * cfg.dx];
        let mut dims = [0usize; 3];
        for k in 0..3 {
            dims[k] = ((cfg.box_max[k] - cfg.box_min[k]) / cfg.dx).ceil().max(1.0) as usize + 7;
        }
        let n_nodes = dims[0] * dims[1] * dims[2];

        let sub = (cfg.ppc.max(1) as f64).cbrt().round().max(1.0) as usize;
        let step = cfg.dx / (sub as f64);
        let vol0 = step * step * step;
        let mut x = Vec::new();
        let nx = ((((hi[0] - lo[0]) / step) + 1e-9).floor() as usize).max(1);
        let ny = ((((hi[1] - lo[1]) / step) + 1e-9).floor() as usize).max(1);
        let nz = ((((hi[2] - lo[2]) / step) + 1e-9).floor() as usize).max(1);
        for ix in 0..nx {
            let px = lo[0] + (ix as f64 + 0.5) * step;
            if px >= hi[0] {
                continue;
            }
            for iy in 0..ny {
                let py = lo[1] + (iy as f64 + 0.5) * step;
                if py >= hi[1] {
                    continue;
                }
                for iz in 0..nz {
                    let pz = lo[2] + (iz as f64 + 0.5) * step;
                    if pz >= hi[2] {
                        continue;
                    }
                    x.push([px, py, pz]);
                }
            }
        }
        if x.is_empty() {
            x.push([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]);
        }

        let n = x.len();
        let mp = cfg.rho * vol0;
        let mu0 = cfg.young / (2.0 * (1.0 + cfg.nu));
        let lam0 = (cfg.young * cfg.nu) / ((1.0 + cfg.nu) * (1.0 - 2.0 * cfg.nu));
        let bulk = lam0 + (2.0 / 3.0) * mu0;
        let phi = cfg.friction_angle.to_radians();
        let sin_phi = phi.sin();
        let alpha_dp = (2.0_f64 / 3.0).sqrt() * (2.0 * sin_phi) / (3.0 - sin_phi);
        let wall_mu = if cfg.wall_friction >= 0.0 {
            cfg.wall_friction
        } else {
            match cfg.material {
                MaterialKind::Sand => (0.6 * phi).tan(),
                MaterialKind::Snow => 0.2,
                MaterialKind::SoftSolid | MaterialKind::Viscous => 0.0,
            }
        };
        let side_wall_mu = if cfg.side_wall_friction >= 0.0 {
            cfg.side_wall_friction
        } else if cfg.wall_friction >= 0.0 {
            cfg.wall_friction
        } else {
            0.0
        };
        let floor_face = floor_face_index(cfg.gravity);
        let stiff = match cfg.material {
            MaterialKind::Snow if cfg.hardening > 0.0 => 20.0_f64.min(cfg.hardening.exp()),
            _ => 1.0,
        };
        let c_wave = ((stiff * (lam0 + 2.0 * mu0)) / cfg.rho).sqrt();
        let (implicit_shear_speed_sq, implicit_lame_speed_sq) = match cfg.material {
            MaterialKind::Viscous => (0.0, bulk / cfg.rho),
            _ => (stiff * mu0 / cfg.rho, stiff * lam0 / cfg.rho),
        };
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let v0 = cfg.init_vel;
        let last_max_speed = (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]).sqrt();
        let imp_len = if cfg.solver_mode == SolverMode::Implicit { n_nodes } else { 0 };
        let mk = || (0..n_nodes).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();

        Ok(Self {
            cfg,
            origin,
            dims,
            mu0,
            lam0,
            mu0_base: mu0,
            lam0_base: lam0,
            bulk,
            alpha_dp,
            alpha_dp_base: alpha_dp,
            temp_scale: 1.0,
            wall_mu,
            side_wall_mu,
            floor_face,
            c_wave,
            implicit_shear_speed_sq,
            implicit_lame_speed_sq,
            x,
            v: vec![v0; n],
            c: vec![[[0.0; 3]; 3]; n],
            f: vec![eye; n],
            tau: vec![[0.0; 6]; n],
            jp: vec![1.0; n],
            m: vec![mp; n],
            vol0,
            last_max_speed,
            gm: mk(),
            gpx: mk(),
            gpy: mk(),
            gpz: mk(),
            gm_val: vec![0.0; n_nodes],
            gvx: vec![0.0; n_nodes],
            gvy: vec![0.0; n_nodes],
            gvz: vec![0.0; n_nodes],
            pcg_node_to_active: vec![-1; imp_len],
            pcg_cell_to_active: vec![-1; imp_len],
            pcg_node_bc_mask: vec![0; imp_len],
            pcg_active_nodes: Vec::new(),
            pcg_bc_mask: Vec::new(),
            pcg_active_cells: Vec::new(),
            pcg_inc_cells: Vec::new(),
            pcg_m_act: Vec::new(),
            pcg_v_act: Vec::new(),
            pcg_diag: Vec::new(),
            pcg_r: Vec::new(),
            pcg_z: Vec::new(),
            pcg_p: Vec::new(),
            pcg_q: Vec::new(),
            pcg_cell_stress: Vec::new(),
            pcg_cell_hg: Vec::new(),
        })
    }

    /// Scales elastic Lamé moduli (`mu0`, `lam0`) and Drucker–Prager yield parameter (`alpha_dp`)
    /// by `scale = clamp(1 + temp_tc * (T - 293.15 K), 0.05, 10.0)` for thermo-mechanical coupling.
    /// No-op when `scale` is unchanged (zero overhead for default `temp_tc == 0.0`).
    pub fn set_temp_scale(&mut self, scale: f64) {
        if !scale.is_finite() {
            return;
        }
        let s = scale.clamp(0.05, 10.0);
        if (s - self.temp_scale).abs() <= 1e-12 {
            return;
        }
        self.temp_scale = s;
        self.mu0 = self.mu0_base * s;
        self.lam0 = self.lam0_base * s;
        self.alpha_dp = self.alpha_dp_base * s;
        let stiff = match self.cfg.material {
            MaterialKind::Snow if self.cfg.hardening > 0.0 => 20.0_f64.min(self.cfg.hardening.exp()),
            _ => 1.0,
        };
        self.c_wave = ((stiff * (self.lam0 + 2.0 * self.mu0)) / self.cfg.rho).sqrt();
        let (shear_sq, lame_sq) = match self.cfg.material {
            MaterialKind::Viscous => (0.0, self.bulk / self.cfg.rho),
            _ => (stiff * self.mu0 / self.cfg.rho, stiff * self.lam0 / self.cfg.rho),
        };
        self.implicit_shear_speed_sq = shear_sq;
        self.implicit_lame_speed_sq = lame_sq;
    }

    /// Exports deterministically downsampled particle positions `[[x, y, z], ...]` capped at
    /// `max_particles` for live 3D `Visual::Particles` snapshots.
    pub fn particle_positions(&self, max_particles: usize) -> Vec<[f32; 3]> {
        let total = self.x.len();
        let cap = max_particles.max(1);
        if total <= cap {
            self.x.iter().map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect()
        } else {
            let mut out = Vec::with_capacity(cap);
            for k in 0..cap {
                let idx = (k * total) / cap;
                let p = self.x[idx];
                out.push([p[0] as f32, p[1] as f32, p[2] as f32]);
            }
            out
        }
    }

    pub fn stats(&self) -> FallbackStats {
        self.stats_with_substeps(0)
    }

    pub fn stats_with_substeps(&self, substeps: u32) -> FallbackStats {
        let mat = self.cfg.material;
        let vol0 = self.vol0;
        let mu0 = self.mu0;
        let lam0 = self.lam0;
        let bulk = self.bulk;
        let n = self.x.len();
        let eval_thermo = |i: usize, mp: f64| -> (f64, f64, f64) {
            let jp = self.jp[i].max(0.05);
            let (j_tot, press, ep) = match mat {
                MaterialKind::Sand | MaterialKind::Snow => {
                    let je = mat3_det(self.f[i]).max(0.05);
                    let jt = (je * jp).max(0.05);
                    let t = self.tau[i];
                    (jt, -(t[0] + t[1] + t[2]) / (3.0 * jt), jp.ln().abs())
                }
                MaterialKind::SoftSolid => {
                    let f = self.f[i];
                    let je = mat3_det(f).max(0.05);
                    let f_fro2 = f[0][0] * f[0][0]
                        + f[0][1] * f[0][1]
                        + f[0][2] * f[0][2]
                        + f[1][0] * f[1][0]
                        + f[1][1] * f[1][1]
                        + f[1][2] * f[1][2]
                        + f[2][0] * f[2][0]
                        + f[2][1] * f[2][1]
                        + f[2][2] * f[2][2];
                    let tr_tau = mu0 * (f_fro2 - 3.0) + 3.0 * lam0 * je.ln();
                    (je, -tr_tau / (3.0 * je), 0.0)
                }
                MaterialKind::Viscous => {
                    let jv = jp.max(0.1);
                    let p = ((bulk / 7.0) * (jv.powi(-7) - 1.0)).max(0.0);
                    (jv, p, 0.0)
                }
            };
            let rho_p = if vol0 > 0.0 { mp / (vol0 * j_tot) } else { 0.0 };
            (press, rho_p, ep)
        };
        let (tm, ke, mx, my, mz, mv2, bmin, bmax, sp, srho, mep) = if n >= PARALLEL_THRESHOLD {
            (0..n)
                .into_par_iter()
                .fold(
                    || (0.0, 0.0, 0.0, 0.0, 0.0, 0.0_f64, [f64::INFINITY; 3], [f64::NEG_INFINITY; 3], 0.0, 0.0, 0.0_f64),
                    |(mut tm, mut ke, mut mx, mut my, mut mz, mut mv2, mut lo, mut hi, mut sp, mut srho, mut mep), i| {
                        let xp = self.x[i];
                        let vp = self.v[i];
                        let mp = self.m[i];
                        let v2 = vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2];
                        tm += mp;
                        ke += 0.5 * mp * v2;
                        mx += mp * xp[0];
                        my += mp * xp[1];
                        mz += mp * xp[2];
                        mv2 = mv2.max(v2);
                        for k in 0..3 {
                            if xp[k] < lo[k] {
                                lo[k] = xp[k];
                            }
                            if xp[k] > hi[k] {
                                hi[k] = xp[k];
                            }
                        }
                        let (press, rho_p, ep) = eval_thermo(i, mp);
                        sp += press;
                        srho += rho_p;
                        mep = mep.max(ep);
                        (tm, ke, mx, my, mz, mv2, lo, hi, sp, srho, mep)
                    },
                )
                .reduce(
                    || (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [f64::INFINITY; 3], [f64::NEG_INFINITY; 3], 0.0, 0.0, 0.0),
                    |a, b| {
                        (
                            a.0 + b.0,
                            a.1 + b.1,
                            a.2 + b.2,
                            a.3 + b.3,
                            a.4 + b.4,
                            a.5.max(b.5),
                            [a.6[0].min(b.6[0]), a.6[1].min(b.6[1]), a.6[2].min(b.6[2])],
                            [a.7[0].max(b.7[0]), a.7[1].max(b.7[1]), a.7[2].max(b.7[2])],
                            a.8 + b.8,
                            a.9 + b.9,
                            a.10.max(b.10),
                        )
                    },
                )
        } else {
            let (mut tm, mut ke, mut mx, mut my, mut mz, mut mv2) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0_f64);
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            let (mut sp, mut srho, mut mep) = (0.0, 0.0, 0.0_f64);
            for i in 0..n {
                let xp = self.x[i];
                let vp = self.v[i];
                let mp = self.m[i];
                let v2 = vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2];
                tm += mp;
                ke += 0.5 * mp * v2;
                mx += mp * xp[0];
                my += mp * xp[1];
                mz += mp * xp[2];
                mv2 = mv2.max(v2);
                for k in 0..3 {
                    if xp[k] < lo[k] {
                        lo[k] = xp[k];
                    }
                    if xp[k] > hi[k] {
                        hi[k] = xp[k];
                    }
                }
                let (press, rho_p, ep) = eval_thermo(i, mp);
                sp += press;
                srho += rho_p;
                mep = mep.max(ep);
            }
            (tm, ke, mx, my, mz, mv2, lo, hi, sp, srho, mep)
        };
        let inv_m = if tm > 0.0 { 1.0 / tm } else { 0.0 };
        let inv_n = if n > 0 { 1.0 / (n as f64) } else { 0.0 };
        let (bbox_min, bbox_max) = if self.x.is_empty() { ([0.0; 3], [0.0; 3]) } else { (bmin, bmax) };
        FallbackStats {
            substeps,
            particle_count: n,
            total_mass: tm,
            kinetic_energy: ke,
            com: [mx * inv_m, my * inv_m, mz * inv_m],
            max_speed: mv2.sqrt(),
            bbox_min,
            bbox_max,
            mean_pressure: sp * inv_n,
            max_plastic_strain: mep,
            mean_density: srho * inv_n,
            dissipation_energy: 0.0,
            dissipation_power: 0.0,
        }
    }

    pub fn step(&mut self, dt: f64, bodies: &[BodyKinState]) -> (FallbackStats, Vec<([f64; 3], [f64; 3])>) {
        if dt <= 0.0 {
            return (self.stats(), vec![([0.0; 3], [0.0; 3]); bodies.len()]);
        }
        let body_max_v = bodies
            .iter()
            .map(|b| (b.vel[0] * b.vel[0] + b.vel[1] * b.vel[1] + b.vel[2] * b.vel[2]).sqrt())
            .fold(0.0_f64, f64::max);
        let mut dt_crit = match self.cfg.solver_mode {
            SolverMode::Explicit => {
                let v_bound = self.c_wave.max(self.last_max_speed).max(body_max_v).max(1.0);
                self.cfg.cfl * self.cfg.dx / v_bound
            }
            SolverMode::Implicit => {
                let v_bound = self.last_max_speed.max(body_max_v).max(1.0);
                self.cfg.cfl * self.cfg.dx / v_bound
            }
        };
        if self.cfg.solver_mode == SolverMode::Explicit
            && self.cfg.material == MaterialKind::Viscous
            && self.cfg.viscosity > 0.0
        {
            dt_crit = dt_crit.min(self.cfg.cfl * self.cfg.rho * self.cfg.dx * self.cfg.dx / (6.0 * self.cfg.viscosity));
        }
        let n_sub = (dt / dt_crit).ceil().clamp(1.0, 20_000.0) as u32;
        let dt_sub = dt / f64::from(n_sub);

        let mut imp_acc = vec![([0.0_f64; 3], [0.0_f64; 3]); bodies.len()];
        let mut body_step = bodies.to_vec();
        let mut e_diss_total = 0.0_f64;
        for sub in 0..n_sub {
            e_diss_total += self.step_sub(dt_sub, &body_step, &mut imp_acc);
            if sub + 1 < n_sub {
                for b in &mut body_step {
                    b.pos[0] += dt_sub * b.vel[0];
                    b.pos[1] += dt_sub * b.vel[1];
                    b.pos[2] += dt_sub * b.vel[2];
                    b.quat = advance_quat(b.quat, b.angvel, dt_sub);
                }
            }
        }

        let inv_dt = 1.0 / dt;
        let wrenches = imp_acc
            .into_iter()
            .map(|(f, t)| {
                ([f[0] * inv_dt, f[1] * inv_dt, f[2] * inv_dt], [t[0] * inv_dt, t[1] * inv_dt, t[2] * inv_dt])
            })
            .collect();
        let mut st = self.stats_with_substeps(n_sub);
        st.dissipation_energy = if e_diss_total.is_finite() { e_diss_total.max(0.0) } else { 0.0 };
        st.dissipation_power = st.dissipation_energy * inv_dt;
        self.last_max_speed = st.max_speed;
        (st, wrenches)
    }

    /// Advances one MLS-MPM substep of duration `dt` [s] and returns total dissipated mechanical
    /// energy [J] (rigid-body contact, wall impact/friction, plasticity, and viscous shear).
    fn step_sub(&mut self, dt: f64, bodies: &[BodyKinState], imp_acc: &mut [([f64; 3], [f64; 3])]) -> f64 {
        let [nx, ny, nz] = self.dims;
        let n_nodes = nx * ny * nz;
        let dx = self.cfg.dx;
        let inv_dx = 1.0 / dx;
        let origin = self.origin;
        let n_p = self.x.len();

        if n_nodes >= PARALLEL_THRESHOLD {
            self.gm.par_iter().zip(self.gpx.par_iter()).zip(self.gpy.par_iter()).zip(self.gpz.par_iter()).for_each(
                |(((m, px), py), pz)| {
                    m.store(0, Ordering::Relaxed);
                    px.store(0, Ordering::Relaxed);
                    py.store(0, Ordering::Relaxed);
                    pz.store(0, Ordering::Relaxed);
                },
            );
        } else {
            for i in 0..n_nodes {
                self.gm[i].store(0, Ordering::Relaxed);
                self.gpx[i].store(0, Ordering::Relaxed);
                self.gpy[i].store(0, Ordering::Relaxed);
                self.gpz[i].store(0, Ordering::Relaxed);
            }
        }

        let material = self.cfg.material;
        let (mu0, lam0, bulk, hardening, viscosity, vol0) =
            (self.mu0, self.lam0, self.bulk, self.cfg.hardening, self.cfg.viscosity, self.vol0);
        let stress_scale = 4.0 * dt * inv_dx * inv_dx * vol0;

        let p2g_particle = |p: usize| {
            let (xp, vp, cp, mp) = (self.x[p], self.v[p], self.c[p], self.m[p]);
            let tau = match material {
                MaterialKind::Sand | MaterialKind::Snow => {
                    let t = self.tau[p];
                    [[t[0], t[3], t[4]], [t[3], t[1], t[5]], [t[4], t[5], t[2]]]
                }
                MaterialKind::SoftSolid => {
                    let fp = self.f[p];
                    let j = mat3_det(fp).max(0.05);
                    let lnj = lam0 * j.ln();
                    let mut t = [[0.0; 3]; 3];
                    for i in 0..3 {
                        for k in 0..3 {
                            let fft = fp[i][0] * fp[k][0] + fp[i][1] * fp[k][1] + fp[i][2] * fp[k][2];
                            let d = if i == k { 1.0 } else { 0.0 };
                            t[i][k] = mu0 * (fft - d) + lnj * d;
                        }
                    }
                    t
                }
                MaterialKind::Viscous => {
                    let jp = self.jp[p].max(0.1);
                    let press = ((bulk / 7.0) * (jp.powi(-7) - 1.0)).max(0.0);
                    let trd = cp[0][0] + cp[1][1] + cp[2][2];
                    let mut t = [[0.0; 3]; 3];
                    for i in 0..3 {
                        for k in 0..3 {
                            let dik = 0.5 * (cp[i][k] + cp[k][i]);
                            let d = if i == k { 1.0 } else { 0.0 };
                            t[i][k] = (-press * jp) * d + 2.0 * viscosity * jp * (dik - (trd / 3.0) * d);
                        }
                    }
                    t
                }
            };
            let mut q = [[0.0; 3]; 3];
            for r in 0..3 {
                for c in 0..3 {
                    q[r][c] = mp * cp[r][c] - stress_scale * tau[r][c];
                }
            }
            let mv = [mp * vp[0], mp * vp[1], mp * vp[2]];
            let up = [(xp[0] - origin[0]) * inv_dx, (xp[1] - origin[1]) * inv_dx, (xp[2] - origin[2]) * inv_dx];
            let (bx, by, bz) =
                ((up[0] - 0.5).floor() as isize, (up[1] - 0.5).floor() as isize, (up[2] - 0.5).floor() as isize);
            let fx = [up[0] - bx as f64, up[1] - by as f64, up[2] - bz as f64];
            let wx = [0.5 * (1.5 - fx[0]).powi(2), 0.75 - (fx[0] - 1.0).powi(2), 0.5 * (fx[0] - 0.5).powi(2)];
            let wy = [0.5 * (1.5 - fx[1]).powi(2), 0.75 - (fx[1] - 1.0).powi(2), 0.5 * (fx[1] - 0.5).powi(2)];
            let wz = [0.5 * (1.5 - fx[2]).powi(2), 0.75 - (fx[2] - 1.0).powi(2), 0.5 * (fx[2] - 0.5).powi(2)];
            let dpz_arr = [(bz as f64 - up[2]) * dx, ((bz + 1) as f64 - up[2]) * dx, ((bz + 2) as f64 - up[2]) * dx];

            for i in 0..3isize {
                let ix = bx + i;
                if ix < 0 || ix >= nx as isize {
                    continue;
                }
                let dpx = (ix as f64 - up[0]) * dx;
                let bx0 = mv[0] + q[0][0] * dpx;
                let bx1 = mv[1] + q[1][0] * dpx;
                let bx2 = mv[2] + q[2][0] * dpx;
                for j in 0..3isize {
                    let iy = by + j;
                    if iy < 0 || iy >= ny as isize {
                        continue;
                    }
                    let dpy = (iy as f64 - up[1]) * dx;
                    let wij = wx[i as usize] * wy[j as usize];
                    let bxy0 = bx0 + q[0][1] * dpy;
                    let bxy1 = bx1 + q[1][1] * dpy;
                    let bxy2 = bx2 + q[2][1] * dpy;
                    let base = (ix as usize * ny + iy as usize) * nz;
                    for k in 0..3isize {
                        let iz = bz + k;
                        if iz < 0 || iz >= nz as isize {
                            continue;
                        }
                        let dpz = dpz_arr[k as usize];
                        let w = wij * wz[k as usize];
                        let nidx = base + iz as usize;
                        atomic_add_f64(&self.gm[nidx], w * mp);
                        atomic_add_f64(&self.gpx[nidx], w * (bxy0 + q[0][2] * dpz));
                        atomic_add_f64(&self.gpy[nidx], w * (bxy1 + q[1][2] * dpz));
                        atomic_add_f64(&self.gpz[nidx], w * (bxy2 + q[2][2] * dpz));
                    }
                }
            }
        };

        if n_p >= PARALLEL_THRESHOLD {
            (0..n_p).into_par_iter().for_each(p2g_particle);
        } else {
            for p in 0..n_p {
                p2g_particle(p);
            }
        }

        let nb = bodies.len();
        let (gravity, box_max, floor_mu, side_mu, floor_face, dims) =
            (self.cfg.gravity, self.cfg.box_max, self.wall_mu, self.side_wall_mu, self.floor_face, self.dims);
        let (gm, gpx, gpy, gpz) = (&self.gm, &self.gpx, &self.gpy, &self.gpz);

        self.gm_val
            .par_iter_mut()
            .zip(self.gvx.par_iter_mut())
            .zip(self.gvy.par_iter_mut())
            .zip(self.gvz.par_iter_mut())
            .enumerate()
            .for_each(|(nidx, (((m_o, vx_o), vy_o), vz_o))| {
                let mi = f64::from_bits(gm[nidx].load(Ordering::Relaxed));
                *m_o = mi;
                if mi <= 1e-18 {
                    *vx_o = 0.0;
                    *vy_o = 0.0;
                    *vz_o = 0.0;
                } else {
                    let inv_m = 1.0 / mi;
                    *vx_o = f64::from_bits(gpx[nidx].load(Ordering::Relaxed)) * inv_m + dt * gravity[0];
                    *vy_o = f64::from_bits(gpy[nidx].load(Ordering::Relaxed)) * inv_m + dt * gravity[1];
                    *vz_o = f64::from_bits(gpz[nidx].load(Ordering::Relaxed)) * inv_m + dt * gravity[2];
                }
            });

        if self.cfg.solver_mode == SolverMode::Implicit {
            // Pre-clamp incoming domain-wall normal velocity before the implicit solve and record a
            // per-node 3-bit Dirichlet mask so projected PCG holds wall-clamped components at 0.
            if self.pcg_node_bc_mask.len() != n_nodes {
                self.pcg_node_bc_mask.resize(n_nodes, 0);
            }
            for nidx in 0..n_nodes {
                if self.gm_val[nidx] <= 1e-18 {
                    self.pcg_node_bc_mask[nidx] = 0;
                    continue;
                }
                let iz = nidx % nz;
                let tmp = nidx / nz;
                let iy = tmp % ny;
                let ix = tmp / ny;
                let mut mask = 0u8;
                if ix <= 3 && self.gvx[nidx] < 0.0 {
                    self.gvx[nidx] = 0.0;
                    mask |= 1;
                } else if origin[0] + (ix as f64) * dx >= box_max[0] - 1e-9 * dx && self.gvx[nidx] > 0.0 {
                    self.gvx[nidx] = 0.0;
                    mask |= 1;
                }
                if iy <= 3 && self.gvy[nidx] < 0.0 {
                    self.gvy[nidx] = 0.0;
                    mask |= 2;
                } else if origin[1] + (iy as f64) * dx >= box_max[1] - 1e-9 * dx && self.gvy[nidx] > 0.0 {
                    self.gvy[nidx] = 0.0;
                    mask |= 2;
                }
                if iz <= 3 && self.gvz[nidx] < 0.0 {
                    self.gvz[nidx] = 0.0;
                    mask |= 4;
                } else if origin[2] + (iz as f64) * dx >= box_max[2] - 1e-9 * dx && self.gvz[nidx] > 0.0 {
                    self.gvz[nidx] = 0.0;
                    mask |= 4;
                }
                self.pcg_node_bc_mask[nidx] = mask;
            }
            self.solve_implicit_grid_momentum(dt);
        }

        let gm_val = &self.gm_val;
        let (step_imp, e_diss_grid) = self
            .gvx
            .par_iter_mut()
            .zip(self.gvy.par_iter_mut())
            .zip(self.gvz.par_iter_mut())
            .enumerate()
            .fold(
                || (vec![([0.0_f64; 3], [0.0_f64; 3]); nb], 0.0_f64),
                |(mut loc, mut ed), (nidx, ((vx_o, vy_o), vz_o))| {
                    let mi = gm_val[nidx];
                    if mi <= 1e-18 {
                        *vx_o = 0.0;
                        *vy_o = 0.0;
                        *vz_o = 0.0;
                        return (loc, ed);
                    }
                    let mut vi = [*vx_o, *vy_o, *vz_o];
                    let iz = nidx % nz;
                    let tmp = nidx / nz;
                    let iy = tmp % ny;
                    let ix = tmp / ny;
                    let xi = [origin[0] + ix as f64 * dx, origin[1] + iy as f64 * dx, origin[2] + iz as f64 * dx];

                    for (bi, b) in bodies.iter().enumerate() {
                        let (phi, n_out) = eval_body_sdf(b, xi);
                        if phi <= 0.0 {
                            let r_arm = [xi[0] - b.pos[0], xi[1] - b.pos[1], xi[2] - b.pos[2]];
                            let wcr = cross(b.angvel, r_arm);
                            let vb = [b.vel[0] + wcr[0], b.vel[1] + wcr[1], b.vel[2] + wcr[2]];
                            let vrel = [vi[0] - vb[0], vi[1] - vb[1], vi[2] - vb[2]];
                            let vn = vrel[0] * n_out[0] + vrel[1] * n_out[1] + vrel[2] * n_out[2];
                            if vn < 0.0 {
                                let vt = [vrel[0] - vn * n_out[0], vrel[1] - vn * n_out[1], vrel[2] - vn * n_out[2]];
                                let vtn = (vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]).sqrt();
                                let mu_b = b.mu.max(0.0);
                                let vrn = if vtn <= -mu_b * vn || vtn < 1e-12 {
                                    [0.0; 3]
                                } else {
                                    let s = mu_b * vn / vtn;
                                    [vt[0] + s * vt[0], vt[1] + s * vt[1], vt[2] + s * vt[2]]
                                };
                                let vrel2 = vrel[0] * vrel[0] + vrel[1] * vrel[1] + vrel[2] * vrel[2];
                                let vrn2 = vrn[0] * vrn[0] + vrn[1] * vrn[1] + vrn[2] * vrn[2];
                                ed += (0.5 * mi * (vrel2 - vrn2)).max(0.0);
                                let vi_new = [vb[0] + vrn[0], vb[1] + vrn[1], vb[2] + vrn[2]];
                                let dp = [mi * (vi_new[0] - vi[0]), mi * (vi_new[1] - vi[1]), mi * (vi_new[2] - vi[2])];
                                vi = vi_new;
                                let tq = cross(r_arm, dp);
                                for a in 0..3 {
                                    loc[bi].0[a] -= dp[a];
                                    loc[bi].1[a] -= tq[a];
                                }
                            }
                        }
                    }

                    // Domain walls: the wall layer is `idx <= 3` (low side) and `idx >= dim - 4` (high side). Every node in
                    // the layer loses its inward normal velocity, and the Coulomb friction removes `mu |v_n|` of the
                    // tangential speed at the same node, so the total friction impulse is `mu` times the total normal
                    // impulse of the wall. The dissipation counts only the kinetic energy removed by this tangential
                    // impulse; the normal velocity removed does no friction work (it is the wall reaction).
                    let idx_a = [ix, iy, iz];
                    for ax in 0..3 {
                        let (wn, wall_mu) = if idx_a[ax] <= 3 {
                            let face = 2 * ax;
                            (1.0, if face == floor_face { floor_mu } else { side_mu })
                        } else if idx_a[ax] >= dims[ax] - 4 {
                            let face = 2 * ax + 1;
                            (-1.0, if face == floor_face { floor_mu } else { side_mu })
                        } else {
                            (0.0, 0.0)
                        };
                        if wn != 0.0 {
                            let vn = vi[ax] * wn;
                            if vn < 0.0 {
                                vi[ax] = 0.0;
                                if wall_mu > 0.0 {
                                    let v2_before = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
                                    let vtn = v2_before.sqrt();
                                    if vtn <= -wall_mu * vn || vtn < 1e-12 {
                                        vi = [0.0; 3];
                                    } else {
                                        let s = 1.0 + wall_mu * vn / vtn;
                                        vi[0] *= s;
                                        vi[1] *= s;
                                        vi[2] *= s;
                                    }
                                    let v2_after = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
                                    ed += (0.5 * mi * (v2_before - v2_after)).max(0.0);
                                }
                            }
                        }
                    }
                    *vx_o = vi[0];
                    *vy_o = vi[1];
                    *vz_o = vi[2];
                    (loc, ed)
                },
            )
            .reduce(
                || (vec![([0.0; 3], [0.0; 3]); nb], 0.0_f64),
                |(mut a, ea), (b, eb)| {
                    for k in 0..nb {
                        for j in 0..3 {
                            a[k].0[j] += b[k].0[j];
                            a[k].1[j] += b[k].1[j];
                        }
                    }
                    (a, ea + eb)
                },
            );

        for k in 0..nb {
            for j in 0..3 {
                imp_acc[k].0[j] += step_imp[k].0[j];
                imp_acc[k].1[j] += step_imp[k].1[j];
            }
        }

        let (box_min, alpha_dp) = (self.cfg.box_min, self.alpha_dp);
        let c_scale = 4.0 * inv_dx * inv_dx;
        let pad = 1e-5 * dx;
        let (gvx, gvy, gvz) = (&self.gvx, &self.gvy, &self.gvz);

        let g2p_particle = |((((xp, vp), cp), fp), (jpp, taup)): (
            (((&mut [f64; 3], &mut [f64; 3]), &mut [[f64; 3]; 3]), &mut [[f64; 3]; 3]),
            (&mut f64, &mut [f64; 6]),
        )| -> f64 {
            let up = [(xp[0] - origin[0]) * inv_dx, (xp[1] - origin[1]) * inv_dx, (xp[2] - origin[2]) * inv_dx];
            let (bx, by, bz) =
                ((up[0] - 0.5).floor() as isize, (up[1] - 0.5).floor() as isize, (up[2] - 0.5).floor() as isize);
            let fx = [up[0] - bx as f64, up[1] - by as f64, up[2] - bz as f64];
            let wx = [0.5 * (1.5 - fx[0]).powi(2), 0.75 - (fx[0] - 1.0).powi(2), 0.5 * (fx[0] - 0.5).powi(2)];
            let wy = [0.5 * (1.5 - fx[1]).powi(2), 0.75 - (fx[1] - 1.0).powi(2), 0.5 * (fx[1] - 0.5).powi(2)];
            let wz = [0.5 * (1.5 - fx[2]).powi(2), 0.75 - (fx[2] - 1.0).powi(2), 0.5 * (fx[2] - 0.5).powi(2)];
            let wz_dz = [
                wz[0] * (bz as f64 - up[2]) * dx,
                wz[1] * ((bz + 1) as f64 - up[2]) * dx,
                wz[2] * ((bz + 2) as f64 - up[2]) * dx,
            ];
            let mut vn = [0.0; 3];
            let mut cn = [[0.0; 3]; 3];

            for i in 0..3isize {
                let ix = bx + i;
                if ix < 0 || ix >= nx as isize {
                    continue;
                }
                let dpx = (ix as f64 - up[0]) * dx;
                let mut sj_v = [0.0; 3];
                let mut sj_vy = [0.0; 3];
                let mut sj_vz = [0.0; 3];
                for j in 0..3isize {
                    let iy = by + j;
                    if iy < 0 || iy >= ny as isize {
                        continue;
                    }
                    let dpy = (iy as f64 - up[1]) * dx;
                    let base = (ix as usize * ny + iy as usize) * nz;
                    let mut sk_v = [0.0; 3];
                    let mut sk_vz = [0.0; 3];
                    for k in 0..3isize {
                        let iz = bz + k;
                        if iz < 0 || iz >= nz as isize {
                            continue;
                        }
                        let wk = wz[k as usize];
                        let wzk = wz_dz[k as usize];
                        let nidx = base + iz as usize;
                        let (vxi, vyi, vzi) = (gvx[nidx], gvy[nidx], gvz[nidx]);
                        sk_v[0] += wk * vxi;
                        sk_v[1] += wk * vyi;
                        sk_v[2] += wk * vzi;
                        sk_vz[0] += wzk * vxi;
                        sk_vz[1] += wzk * vyi;
                        sk_vz[2] += wzk * vzi;
                    }
                    let wj = wy[j as usize];
                    let wjd = wj * dpy;
                    sj_v[0] += wj * sk_v[0];
                    sj_v[1] += wj * sk_v[1];
                    sj_v[2] += wj * sk_v[2];
                    sj_vy[0] += wjd * sk_v[0];
                    sj_vy[1] += wjd * sk_v[1];
                    sj_vy[2] += wjd * sk_v[2];
                    sj_vz[0] += wj * sk_vz[0];
                    sj_vz[1] += wj * sk_vz[1];
                    sj_vz[2] += wj * sk_vz[2];
                }
                let wi = wx[i as usize];
                let wid = wi * dpx;
                vn[0] += wi * sj_v[0];
                vn[1] += wi * sj_v[1];
                vn[2] += wi * sj_v[2];
                cn[0][0] += wid * sj_v[0];
                cn[1][0] += wid * sj_v[1];
                cn[2][0] += wid * sj_v[2];
                cn[0][1] += wi * sj_vy[0];
                cn[1][1] += wi * sj_vy[1];
                cn[2][1] += wi * sj_vy[2];
                cn[0][2] += wi * sj_vz[0];
                cn[1][2] += wi * sj_vz[1];
                cn[2][2] += wi * sj_vz[2];
            }
            for r in 0..3 {
                for c in 0..3 {
                    cn[r][c] *= c_scale;
                }
            }
            for a in 0..3 {
                xp[a] = (xp[a] + dt * vn[a]).clamp(box_min[a] + pad, box_max[a] - pad);
            }
            *vp = vn;
            *cp = cn;

            let inc = [
                [1.0 + dt * cn[0][0], dt * cn[0][1], dt * cn[0][2]],
                [dt * cn[1][0], 1.0 + dt * cn[1][1], dt * cn[1][2]],
                [dt * cn[2][0], dt * cn[2][1], 1.0 + dt * cn[2][2]],
            ];
            let f_tr = mat3_mul(inc, *fp);
            match material {
                MaterialKind::SoftSolid => {
                    *fp = f_tr;
                    0.0
                }
                MaterialKind::Snow => {
                    let (u, sig, v_m) = svd3(f_tr);
                    let sc = [sig[0].clamp(0.975, 1.0075), sig[1].clamp(0.975, 1.0075), sig[2].clamp(0.975, 1.0075)];
                    let det_tr = (sig[0] * sig[1] * sig[2]).max(1e-6);
                    let det_c = (sc[0] * sc[1] * sc[2]).max(1e-6);
                    let jp_new = (*jpp * (det_tr / det_c)).clamp(0.05, 20.0);
                    *jpp = jp_new;
                    for i in 0..3 {
                        for j in 0..3 {
                            fp[i][j] =
                                u[i][0] * sc[0] * v_m[j][0] + u[i][1] * sc[1] * v_m[j][1] + u[i][2] * sc[2] * v_m[j][2];
                        }
                    }
                    let h_fac = (hardening * (1.0 - jp_new)).exp().min(20.0);
                    let (mu_e, lam_e) = (mu0 * h_fac, lam0 * h_fac);
                    let je = det_c.max(0.05);
                    let vt = lam_e * (je - 1.0) * je;
                    let diag = [
                        2.0 * mu_e * sc[0] * (sc[0] - 1.0) + vt,
                        2.0 * mu_e * sc[1] * (sc[1] - 1.0) + vt,
                        2.0 * mu_e * sc[2] * (sc[2] - 1.0) + vt,
                    ];
                    *taup = u_diag_ut_sym(u, diag);
                    // Plastic compaction energy drop Psi(sig) - Psi(sc) [J] (Stomakhin 2013 FCR).
                    let psi_tr = mu_e
                        * ((sig[0] - 1.0).powi(2) + (sig[1] - 1.0).powi(2) + (sig[2] - 1.0).powi(2))
                        + 0.5 * lam_e * (det_tr - 1.0).powi(2);
                    let psi_c = mu_e
                        * ((sc[0] - 1.0).powi(2) + (sc[1] - 1.0).powi(2) + (sc[2] - 1.0).powi(2))
                        + 0.5 * lam_e * (je - 1.0).powi(2);
                    (vol0 * (psi_tr - psi_c)).max(0.0)
                }
                MaterialKind::Sand => {
                    let (u, sig, v_m) = svd3(f_tr);
                    let eps = [sig[0].max(1e-4).ln(), sig[1].max(1e-4).ln(), sig[2].max(1e-4).ln()];
                    let tre = eps[0] + eps[1] + eps[2];
                    let en = if tre > 0.0 {
                        [0.0; 3]
                    } else {
                        let eb = tre / 3.0;
                        let eh = [eps[0] - eb, eps[1] - eb, eps[2] - eb];
                        let nh = (eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]).sqrt();
                        let dg = nh + ((3.0 * lam0 + 2.0 * mu0) / (2.0 * mu0)) * alpha_dp * tre;
                        if dg <= 0.0 {
                            eps
                        } else if nh > 1e-12 {
                            let s = dg / nh;
                            [eps[0] - s * eh[0], eps[1] - s * eh[1], eps[2] - s * eh[2]]
                        } else {
                            [0.0; 3]
                        }
                    };
                    let sc = [en[0].exp(), en[1].exp(), en[2].exp()];
                    for i in 0..3 {
                        for j in 0..3 {
                            fp[i][j] =
                                u[i][0] * sc[0] * v_m[j][0] + u[i][1] * sc[1] * v_m[j][1] + u[i][2] * sc[2] * v_m[j][2];
                        }
                    }
                    let tr_en = en[0] + en[1] + en[2];
                    let diag = [
                        2.0 * mu0 * en[0] + lam0 * tr_en,
                        2.0 * mu0 * en[1] + lam0 * tr_en,
                        2.0 * mu0 * en[2] + lam0 * tr_en,
                    ];
                    *taup = u_diag_ut_sym(u, diag);
                    // Hencky elastic strain energy released by Drucker-Prager return mapping [J].
                    let psi_tr = mu0 * (eps[0] * eps[0] + eps[1] * eps[1] + eps[2] * eps[2]) + 0.5 * lam0 * tre * tre;
                    let psi_en = mu0 * (en[0] * en[0] + en[1] * en[1] + en[2] * en[2]) + 0.5 * lam0 * tr_en * tr_en;
                    (vol0 * (psi_tr - psi_en)).max(0.0)
                }
                MaterialKind::Viscous => {
                    let j_new = (mat3_det(inc) * *jpp).clamp(0.2, 5.0);
                    *jpp = j_new;
                    let s = j_new.cbrt();
                    *fp = [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]];
                    // Newtonian deviatoric viscous dissipation V_p * 2 * mu * ||D'||_F^2 * dt [J].
                    if viscosity > 0.0 {
                        let tr_d = cn[0][0] + cn[1][1] + cn[2][2];
                        let d00 = cn[0][0] - tr_d / 3.0;
                        let d11 = cn[1][1] - tr_d / 3.0;
                        let d22 = cn[2][2] - tr_d / 3.0;
                        let d01 = 0.5 * (cn[0][1] + cn[1][0]);
                        let d02 = 0.5 * (cn[0][2] + cn[2][0]);
                        let d12 = 0.5 * (cn[1][2] + cn[2][1]);
                        let frob2 = d00 * d00 + d11 * d11 + d22 * d22 + 2.0 * (d01 * d01 + d02 * d02 + d12 * d12);
                        (vol0 * j_new * 2.0 * viscosity * frob2 * dt).max(0.0)
                    } else {
                        0.0
                    }
                }
            }
        };

        let e_diss_constitutive: f64 = if n_p >= PARALLEL_THRESHOLD {
            self.x
                .par_iter_mut()
                .zip(self.v.par_iter_mut())
                .zip(self.c.par_iter_mut())
                .zip(self.f.par_iter_mut())
                .zip(self.jp.par_iter_mut().zip(self.tau.par_iter_mut()))
                .map(g2p_particle)
                .sum()
        } else {
            self.x
                .iter_mut()
                .zip(self.v.iter_mut())
                .zip(self.c.iter_mut())
                .zip(self.f.iter_mut())
                .zip(self.jp.iter_mut().zip(self.tau.iter_mut()))
                .map(g2p_particle)
                .sum()
        };

        // Particle-level rigid-body SDF non-penetration & Coulomb friction projection at end-of-substep
        // pose: prevents thin blades (thickness <= dx) from tunneling between Eulerian grid nodes while
        // preserving exact Newton's 3rd-law impulse balance on coupled rigid bodies.
        let mut e_diss_part = 0.0_f64;
        if !bodies.is_empty() {
            let mut bodies_next = bodies.to_vec();
            for b in &mut bodies_next {
                b.pos[0] += dt * b.vel[0];
                b.pos[1] += dt * b.vel[1];
                b.pos[2] += dt * b.vel[2];
                b.quat = advance_quat(b.quat, b.angvel, dt);
            }
            let eps_surf = 1e-4 * dx;
            let box_max_p = self.cfg.box_max;
            let project_particle =
                |loc: &mut Vec<([f64; 3], [f64; 3])>, ed: &mut f64, ((xp, vp), &mp): ((&mut [f64; 3], &mut [f64; 3]), &f64)| {
                    let mut xn = *xp;
                    let mut vn = *vp;
                    let xo = [xn[0] - dt * vn[0], xn[1] - dt * vn[1], xn[2] - dt * vn[2]];
                    let mut hit_any = false;
                    for (bi, (b_old, b_next)) in bodies.iter().zip(bodies_next.iter()).enumerate() {
                        let (phi_new, n_new) = eval_body_sdf(b_next, xn);
                        if phi_new < 0.0 {
                            hit_any = true;
                            let (phi_old, n_old) = eval_body_sdf(b_old, xo);
                            let dot_n = n_new[0] * n_old[0] + n_new[1] * n_old[1] + n_new[2] * n_old[2];
                            let n_push = if phi_old >= -eps_surf && dot_n < 0.0 {
                                let r_old = [xo[0] - b_old.pos[0], xo[1] - b_old.pos[1], xo[2] - b_old.pos[2]];
                                let wcr_old = cross(b_old.angvel, r_old);
                                let vb_old =
                                    [b_old.vel[0] + wcr_old[0], b_old.vel[1] + wcr_old[1], b_old.vel[2] + wcr_old[2]];
                                xn = [
                                    xo[0] + dt * vb_old[0] + eps_surf * n_old[0],
                                    xo[1] + dt * vb_old[1] + eps_surf * n_old[1],
                                    xo[2] + dt * vb_old[2] + eps_surf * n_old[2],
                                ];
                                n_old
                            } else {
                                let push = -phi_new + eps_surf;
                                xn[0] += push * n_new[0];
                                xn[1] += push * n_new[1];
                                xn[2] += push * n_new[2];
                                n_new
                            };
                            let r_arm = [xn[0] - b_next.pos[0], xn[1] - b_next.pos[1], xn[2] - b_next.pos[2]];
                            let wcr = cross(b_next.angvel, r_arm);
                            let vb = [b_next.vel[0] + wcr[0], b_next.vel[1] + wcr[1], b_next.vel[2] + wcr[2]];
                            let vrel = [vn[0] - vb[0], vn[1] - vb[1], vn[2] - vb[2]];
                            let vn_n = vrel[0] * n_push[0] + vrel[1] * n_push[1] + vrel[2] * n_push[2];
                            if vn_n < 0.0 {
                                let vt = [
                                    vrel[0] - vn_n * n_push[0],
                                    vrel[1] - vn_n * n_push[1],
                                    vrel[2] - vn_n * n_push[2],
                                ];
                                let vt_n = (vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]).sqrt();
                                let mu_b = b_next.mu.max(0.0);
                                let vrn = if vt_n <= -mu_b * vn_n || vt_n < 1e-12 {
                                    [0.0; 3]
                                } else {
                                    let s = mu_b * vn_n / vt_n;
                                    [vt[0] + s * vt[0], vt[1] + s * vt[1], vt[2] + s * vt[2]]
                                };
                                let vrel2 = vrel[0] * vrel[0] + vrel[1] * vrel[1] + vrel[2] * vrel[2];
                                let vrn2 = vrn[0] * vrn[0] + vrn[1] * vrn[1] + vrn[2] * vrn[2];
                                *ed += (0.5 * mp * (vrel2 - vrn2)).max(0.0);
                                let v_after = [vb[0] + vrn[0], vb[1] + vrn[1], vb[2] + vrn[2]];
                                let dp =
                                    [mp * (v_after[0] - vn[0]), mp * (v_after[1] - vn[1]), mp * (v_after[2] - vn[2])];
                                vn = v_after;
                                let tq = cross(r_arm, dp);
                                for a in 0..3 {
                                    loc[bi].0[a] -= dp[a];
                                    loc[bi].1[a] -= tq[a];
                                }
                            }
                        }
                    }
                    if hit_any {
                        for a in 0..3 {
                            xn[a] = xn[a].clamp(box_min[a] + pad, box_max_p[a] - pad);
                        }
                        *xp = xn;
                        *vp = vn;
                    }
                };
            let (part_imp, part_ed) = if n_p >= PARALLEL_THRESHOLD {
                self.x
                    .par_iter_mut()
                    .zip(self.v.par_iter_mut())
                    .zip(self.m.par_iter())
                    .fold(
                        || (vec![([0.0_f64; 3], [0.0_f64; 3]); nb], 0.0_f64),
                        |(mut loc, mut ed), item| {
                            project_particle(&mut loc, &mut ed, item);
                            (loc, ed)
                        },
                    )
                    .reduce(
                        || (vec![([0.0_f64; 3], [0.0_f64; 3]); nb], 0.0_f64),
                        |(mut a, ea), (b, eb)| {
                            for k in 0..nb {
                                for j in 0..3 {
                                    a[k].0[j] += b[k].0[j];
                                    a[k].1[j] += b[k].1[j];
                                }
                            }
                            (a, ea + eb)
                        },
                    )
            } else {
                let mut loc = vec![([0.0_f64; 3], [0.0_f64; 3]); nb];
                let mut ed = 0.0_f64;
                for item in self.x.iter_mut().zip(self.v.iter_mut()).zip(self.m.iter()) {
                    project_particle(&mut loc, &mut ed, item);
                }
                (loc, ed)
            };
            e_diss_part = part_ed;
            for k in 0..nb {
                for j in 0..3 {
                    imp_acc[k].0[j] += part_imp[k].0[j];
                    imp_acc[k].1[j] += part_imp[k].1[j];
                }
            }
        }
        e_diss_grid + e_diss_constitutive + e_diss_part
    }

    /// Matrix-free Jacobi-preconditioned Conjugate Gradient (PCG) solve for the rotationally-
    /// invariant linearized backward-Euler implicit grid momentum system `(M + dt^2 * K) v^{n+1} = M v*`.
    fn solve_implicit_grid_momentum(&mut self, dt: f64) {
        let [nx, ny, nz] = self.dims;
        let n_nodes = nx * ny * nz;
        let dx = self.cfg.dx;
        let inv_dx2 = 1.0 / (dx * dx);
        let visc_alpha = if self.cfg.material == MaterialKind::Viscous && self.cfg.viscosity > 0.0 {
            dt * self.cfg.viscosity * inv_dx2 / self.cfg.rho
        } else {
            0.0
        };
        let alpha_mu = dt * dt * self.implicit_shear_speed_sq * inv_dx2 + visc_alpha;
        let alpha_lam = dt * dt * self.implicit_lame_speed_sq * inv_dx2;
        let alpha_hg = 0.25 * (2.0 * alpha_mu + alpha_lam);
        if alpha_mu <= 0.0 && alpha_lam <= 0.0 {
            return;
        }

        if self.pcg_node_to_active.len() != n_nodes {
            self.pcg_node_to_active.resize(n_nodes, -1);
            self.pcg_cell_to_active.resize(n_nodes, -1);
        }

        let stride_x = ny * nz;
        let stride_y = nz;
        let gm = &self.gm_val;

        self.pcg_active_nodes.clear();
        self.pcg_bc_mask.clear();
        self.pcg_m_act.clear();
        self.pcg_v_act.clear();
        for nidx in 0..n_nodes {
            let mi = gm[nidx];
            if mi > 1e-18 {
                let aidx = self.pcg_active_nodes.len();
                let mask = self.pcg_node_bc_mask.get(nidx).copied().unwrap_or(0);
                self.pcg_node_to_active[nidx] = aidx as i32;
                self.pcg_active_nodes.push(nidx);
                self.pcg_bc_mask.push(mask);
                self.pcg_m_act.push(mi);
                self.pcg_v_act.push(apply_bc_mask([self.gvx[nidx], self.gvy[nidx], self.gvz[nidx]], mask));
            }
        }
        let n_act = self.pcg_active_nodes.len();
        if n_act == 0 {
            return;
        }

        self.pcg_active_cells.clear();
        for &nidx in &self.pcg_active_nodes {
            let iz = nidx % nz;
            let tmp = nidx / nz;
            let iy = tmp % ny;
            let ix = tmp / ny;
            if ix + 1 >= nx || iy + 1 >= ny || iz + 1 >= nz {
                continue;
            }
            let c_n = [
                nidx,
                nidx + 1,
                nidx + stride_y,
                nidx + stride_y + 1,
                nidx + stride_x,
                nidx + stride_x + 1,
                nidx + stride_x + stride_y,
                nidx + stride_x + stride_y + 1,
            ];
            let mut corners = [0usize; 8];
            let mut ok = true;
            let mut m_sum = 0.0_f64;
            for m in 0..8 {
                let a = self.pcg_node_to_active[c_n[m]];
                if a < 0 {
                    ok = false;
                    break;
                }
                let au = a as usize;
                corners[m] = au;
                m_sum += self.pcg_m_act[au];
            }
            if ok {
                let c_dense = self.pcg_active_cells.len();
                self.pcg_cell_to_active[nidx] = c_dense as i32;
                self.pcg_active_cells.push(ActiveCell { mass: 0.125 * m_sum, corners });
            }
        }
        let n_ac = self.pcg_active_cells.len();
        if n_ac == 0 {
            for &nidx in &self.pcg_active_nodes {
                self.pcg_node_to_active[nidx] = -1;
            }
            return;
        }

        self.pcg_inc_cells.resize(n_act, [(usize::MAX, 0); 8]);
        for aidx in 0..n_act {
            let nidx = self.pcg_active_nodes[aidx];
            let iz = nidx % nz;
            let tmp = nidx / nz;
            let iy = tmp % ny;
            let ix = tmp / ny;
            let mut inc = [(usize::MAX, 0u8); 8];
            for m in 0..8 {
                let a = (m >> 2) & 1;
                let b = (m >> 1) & 1;
                let c = m & 1;
                if ix >= a && iy >= b && iz >= c {
                    let cnidx = nidx - a * stride_x - b * stride_y - c;
                    let cd = self.pcg_cell_to_active[cnidx];
                    if cd >= 0 {
                        inc[m] = (cd as usize, m as u8);
                    }
                }
            }
            self.pcg_inc_cells[aidx] = inc;
        }

        self.pcg_diag.resize(n_act, 0.0);
        self.pcg_r.resize(n_act, [0.0; 3]);
        self.pcg_z.resize(n_act, [0.0; 3]);
        self.pcg_p.resize(n_act, [0.0; 3]);
        self.pcg_q.resize(n_act, [0.0; 3]);
        self.pcg_cell_stress.resize(n_ac, [0.0; 6]);
        self.pcg_cell_hg.resize(n_ac, [[0.0; 3]; 4]);

        let d_unit = (4.0 * alpha_mu + alpha_lam) / 16.0 + 0.5 * alpha_hg;
        self.pcg_p.copy_from_slice(&self.pcg_v_act);
        eval_cells(
            &self.pcg_active_cells,
            &self.pcg_p,
            alpha_mu,
            alpha_lam,
            alpha_hg,
            &mut self.pcg_cell_stress,
            &mut self.pcg_cell_hg,
        );
        eval_nodes_kv(&self.pcg_inc_cells, &self.pcg_cell_stress, &self.pcg_cell_hg, &mut self.pcg_q);

        let (rhs_norm2, r_norm2, mut rz) = if n_act >= PARALLEL_THRESHOLD {
            let active_cells = &self.pcg_active_cells;
            let inc_cells = &self.pcg_inc_cells;
            let bc_mask = &self.pcg_bc_mask;
            let m_act = &self.pcg_m_act;
            let v_act = &self.pcg_v_act;
            let q_vec = &self.pcg_q;
            self.pcg_diag
                .par_iter_mut()
                .zip(self.pcg_r.par_iter_mut())
                .zip(self.pcg_z.par_iter_mut())
                .zip(self.pcg_p.par_iter_mut())
                .enumerate()
                .map(|(aidx, (((d_o, r_o), z_o), p_o))| {
                    let mi = m_act[aidx];
                    let vi = v_act[aidx];
                    let mask = bc_mask[aidx];
                    let rhs2 = (mi * vi[0]).powi(2) + (mi * vi[1]).powi(2) + (mi * vi[2]).powi(2);
                    let mut cm_sum = 0.0_f64;
                    for &(cd, _) in &inc_cells[aidx] {
                        if cd != usize::MAX {
                            cm_sum += active_cells[cd].mass;
                        }
                    }
                    let d = mi + d_unit * cm_sum;
                    *d_o = d;
                    let inv_d = 1.0 / d;
                    let qi = q_vec[aidx];
                    let ri = apply_bc_mask([-qi[0], -qi[1], -qi[2]], mask);
                    let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                    *r_o = ri;
                    *z_o = zi;
                    *p_o = zi;
                    (rhs2, ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2], ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2])
                })
                .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
        } else {
            let (mut rhs2_s, mut r2_s, mut rz_s) = (0.0, 0.0, 0.0);
            for aidx in 0..n_act {
                let mi = self.pcg_m_act[aidx];
                let vi = self.pcg_v_act[aidx];
                let mask = self.pcg_bc_mask[aidx];
                let rhs2 = (mi * vi[0]).powi(2) + (mi * vi[1]).powi(2) + (mi * vi[2]).powi(2);
                let mut cm_sum = 0.0_f64;
                for &(cd, _) in &self.pcg_inc_cells[aidx] {
                    if cd != usize::MAX {
                        cm_sum += self.pcg_active_cells[cd].mass;
                    }
                }
                let d = mi + d_unit * cm_sum;
                let inv_d = 1.0 / d;
                let qi = self.pcg_q[aidx];
                let ri = apply_bc_mask([-qi[0], -qi[1], -qi[2]], mask);
                let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                self.pcg_diag[aidx] = d;
                self.pcg_r[aidx] = ri;
                self.pcg_z[aidx] = zi;
                self.pcg_p[aidx] = zi;
                rhs2_s += rhs2;
                r2_s += ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2];
                rz_s += ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2];
            }
            (rhs2_s, r2_s, rz_s)
        };

        let tol2 = 1e-20 * rhs_norm2.max(1e-30);
        if r_norm2 > tol2 && rz > 1e-300 {
            for _ in 0..64 {
                eval_cells(
                    &self.pcg_active_cells,
                    &self.pcg_p,
                    alpha_mu,
                    alpha_lam,
                    alpha_hg,
                    &mut self.pcg_cell_stress,
                    &mut self.pcg_cell_hg,
                );
                let pq: f64 = if n_act >= PARALLEL_THRESHOLD {
                    let inc_cells = &self.pcg_inc_cells;
                    let c_stress = &self.pcg_cell_stress;
                    let c_hg = &self.pcg_cell_hg;
                    let bc_mask = &self.pcg_bc_mask;
                    let m_act = &self.pcg_m_act;
                    let p_vec = &self.pcg_p;
                    self.pcg_q
                        .par_iter_mut()
                        .enumerate()
                        .map(|(aidx, q_o)| {
                            let kv = gather_node_kv(&inc_cells[aidx], c_stress, c_hg);
                            let mi = m_act[aidx];
                            let pi = p_vec[aidx];
                            let qi = apply_bc_mask(
                                [mi * pi[0] + kv[0], mi * pi[1] + kv[1], mi * pi[2] + kv[2]],
                                bc_mask[aidx],
                            );
                            *q_o = qi;
                            pi[0] * qi[0] + pi[1] * qi[1] + pi[2] * qi[2]
                        })
                        .sum()
                } else {
                    let mut pq_s = 0.0_f64;
                    for aidx in 0..n_act {
                        let kv = gather_node_kv(&self.pcg_inc_cells[aidx], &self.pcg_cell_stress, &self.pcg_cell_hg);
                        let mi = self.pcg_m_act[aidx];
                        let pi = self.pcg_p[aidx];
                        let qi = apply_bc_mask(
                            [mi * pi[0] + kv[0], mi * pi[1] + kv[1], mi * pi[2] + kv[2]],
                            self.pcg_bc_mask[aidx],
                        );
                        self.pcg_q[aidx] = qi;
                        pq_s += pi[0] * qi[0] + pi[1] * qi[1] + pi[2] * qi[2];
                    }
                    pq_s
                };

                if !pq.is_finite() || pq <= 1e-300 {
                    break;
                }
                let alpha_cg = rz / pq;

                let (r_norm2_new, rz_new) = if n_act >= PARALLEL_THRESHOLD {
                    let bc_mask = &self.pcg_bc_mask;
                    let p_vec = &self.pcg_p;
                    let q_vec = &self.pcg_q;
                    let diag_vec = &self.pcg_diag;
                    self.pcg_v_act
                        .par_iter_mut()
                        .zip(self.pcg_r.par_iter_mut())
                        .zip(self.pcg_z.par_iter_mut())
                        .enumerate()
                        .map(|(aidx, ((v_o, r_o), z_o))| {
                            let mask = bc_mask[aidx];
                            let pi = p_vec[aidx];
                            *v_o = apply_bc_mask(
                                [v_o[0] + alpha_cg * pi[0], v_o[1] + alpha_cg * pi[1], v_o[2] + alpha_cg * pi[2]],
                                mask,
                            );
                            let qi = q_vec[aidx];
                            let ri = apply_bc_mask(
                                [r_o[0] - alpha_cg * qi[0], r_o[1] - alpha_cg * qi[1], r_o[2] - alpha_cg * qi[2]],
                                mask,
                            );
                            *r_o = ri;
                            let inv_d = 1.0 / diag_vec[aidx];
                            let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                            *z_o = zi;
                            (
                                ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2],
                                ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2],
                            )
                        })
                        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1))
                } else {
                    let (mut r2_s, mut rz_s) = (0.0_f64, 0.0_f64);
                    for aidx in 0..n_act {
                        let mask = self.pcg_bc_mask[aidx];
                        let pi = self.pcg_p[aidx];
                        let vo = self.pcg_v_act[aidx];
                        self.pcg_v_act[aidx] = apply_bc_mask(
                            [vo[0] + alpha_cg * pi[0], vo[1] + alpha_cg * pi[1], vo[2] + alpha_cg * pi[2]],
                            mask,
                        );
                        let qi = self.pcg_q[aidx];
                        let ri = apply_bc_mask(
                            [
                                self.pcg_r[aidx][0] - alpha_cg * qi[0],
                                self.pcg_r[aidx][1] - alpha_cg * qi[1],
                                self.pcg_r[aidx][2] - alpha_cg * qi[2],
                            ],
                            mask,
                        );
                        self.pcg_r[aidx] = ri;
                        let inv_d = 1.0 / self.pcg_diag[aidx];
                        let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                        self.pcg_z[aidx] = zi;
                        r2_s += ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2];
                        rz_s += ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2];
                    }
                    (r2_s, rz_s)
                };

                if r_norm2_new <= tol2 || !rz_new.is_finite() || rz_new <= 1e-300 {
                    break;
                }
                let beta_cg = rz_new / rz;
                if n_act >= PARALLEL_THRESHOLD {
                    let bc_mask = &self.pcg_bc_mask;
                    let z_vec = &self.pcg_z;
                    self.pcg_p.par_iter_mut().enumerate().for_each(|(aidx, p_o)| {
                        let zi = z_vec[aidx];
                        *p_o = apply_bc_mask(
                            [zi[0] + beta_cg * p_o[0], zi[1] + beta_cg * p_o[1], zi[2] + beta_cg * p_o[2]],
                            bc_mask[aidx],
                        );
                    });
                } else {
                    for aidx in 0..n_act {
                        let zi = self.pcg_z[aidx];
                        let po = self.pcg_p[aidx];
                        self.pcg_p[aidx] = apply_bc_mask(
                            [zi[0] + beta_cg * po[0], zi[1] + beta_cg * po[1], zi[2] + beta_cg * po[2]],
                            self.pcg_bc_mask[aidx],
                        );
                    }
                }
                rz = rz_new;
            }
        }

        for aidx in 0..n_act {
            let nidx = self.pcg_active_nodes[aidx];
            let v = self.pcg_v_act[aidx];
            self.gvx[nidx] = v[0];
            self.gvy[nidx] = v[1];
            self.gvz[nidx] = v[2];
            self.pcg_node_to_active[nidx] = -1;
            self.pcg_cell_to_active[nidx] = -1;
        }
    }
}

#[inline]
fn apply_bc_mask(mut v: [f64; 3], mask: u8) -> [f64; 3] {
    if (mask & 1) != 0 {
        v[0] = 0.0;
    }
    if (mask & 2) != 0 {
        v[1] = 0.0;
    }
    if (mask & 4) != 0 {
        v[2] = 0.0;
    }
    v
}

#[inline]
fn u_diag_ut_sym(u: [[f64; 3]; 3], d: [f64; 3]) -> [f64; 6] {
    [
        u[0][0] * d[0] * u[0][0] + u[0][1] * d[1] * u[0][1] + u[0][2] * d[2] * u[0][2],
        u[1][0] * d[0] * u[1][0] + u[1][1] * d[1] * u[1][1] + u[1][2] * d[2] * u[1][2],
        u[2][0] * d[0] * u[2][0] + u[2][1] * d[1] * u[2][1] + u[2][2] * d[2] * u[2][2],
        u[0][0] * d[0] * u[1][0] + u[0][1] * d[1] * u[1][1] + u[0][2] * d[2] * u[1][2],
        u[0][0] * d[0] * u[2][0] + u[0][1] * d[1] * u[2][1] + u[0][2] * d[2] * u[2][2],
        u[1][0] * d[0] * u[2][0] + u[1][1] * d[1] * u[2][1] + u[1][2] * d[2] * u[2][2],
    ]
}

#[inline]
fn eval_one_cell(
    cell: &ActiveCell,
    p_vec: &[[f64; 3]],
    alpha_mu: f64,
    alpha_lam: f64,
    alpha_hg: f64,
) -> ([f64; 6], [[f64; 3]; 4]) {
    let mut g = [[0.0_f64; 3]; 3];
    let mut hg = [[0.0_f64; 3]; 4];
    for c in 0..3 {
        let v000 = p_vec[cell.corners[0]][c];
        let v001 = p_vec[cell.corners[1]][c];
        let v010 = p_vec[cell.corners[2]][c];
        let v011 = p_vec[cell.corners[3]][c];
        let v100 = p_vec[cell.corners[4]][c];
        let v101 = p_vec[cell.corners[5]][c];
        let v110 = p_vec[cell.corners[6]][c];
        let v111 = p_vec[cell.corners[7]][c];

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

        g[c][0] = 0.25 * (ss1 - ss0);
        g[c][1] = 0.25 * (sd0 + sd1);
        g[c][2] = 0.25 * (ds0 + ds1);
        hg[0][c] = 0.125 * (sd1 - sd0);
        hg[1][c] = 0.125 * (dd0 + dd1);
        hg[2][c] = 0.125 * (ds1 - ds0);
        hg[3][c] = 0.125 * (dd1 - dd0);
    }
    let dxx = g[0][0];
    let dyy = g[1][1];
    let dzz = g[2][2];
    let dxy = 0.5 * (g[0][1] + g[1][0]);
    let dyz = 0.5 * (g[1][2] + g[2][1]);
    let dzx = 0.5 * (g[2][0] + g[0][2]);
    let tr_d = dxx + dyy + dzz;
    let sc = 0.25 * cell.mass;
    let stress = [
        sc * (2.0 * alpha_mu * dxx + alpha_lam * tr_d),
        sc * (2.0 * alpha_mu * dyy + alpha_lam * tr_d),
        sc * (2.0 * alpha_mu * dzz + alpha_lam * tr_d),
        sc * (2.0 * alpha_mu * dxy),
        sc * (2.0 * alpha_mu * dyz),
        sc * (2.0 * alpha_mu * dzx),
    ];
    let hg_sc = cell.mass * alpha_hg;
    for m in 0..4 {
        for c in 0..3 {
            hg[m][c] *= hg_sc;
        }
    }
    (stress, hg)
}

fn eval_cells(
    active_cells: &[ActiveCell],
    p_vec: &[[f64; 3]],
    alpha_mu: f64,
    alpha_lam: f64,
    alpha_hg: f64,
    cell_stress: &mut [[f64; 6]],
    cell_hg: &mut [[[f64; 3]; 4]],
) {
    if active_cells.len() >= PARALLEL_THRESHOLD {
        active_cells.par_iter().zip(cell_stress.par_iter_mut()).zip(cell_hg.par_iter_mut()).for_each(
            |((cell, s_o), hg_o)| {
                let (s, hg) = eval_one_cell(cell, p_vec, alpha_mu, alpha_lam, alpha_hg);
                *s_o = s;
                *hg_o = hg;
            },
        );
    } else {
        for ((cell, s_o), hg_o) in active_cells.iter().zip(cell_stress.iter_mut()).zip(cell_hg.iter_mut()) {
            let (s, hg) = eval_one_cell(cell, p_vec, alpha_mu, alpha_lam, alpha_hg);
            *s_o = s;
            *hg_o = hg;
        }
    }
}

#[inline]
fn gather_node_kv(inc: &[(usize, u8); 8], cell_stress: &[[f64; 6]], cell_hg: &[[[f64; 3]; 4]]) -> [f64; 3] {
    let mut kv = [0.0_f64; 3];
    for &(cd, corner_m) in inc {
        if cd == usize::MAX {
            continue;
        }
        let s = CORNER_SIGNS[corner_m as usize];
        let st = cell_stress[cd];
        kv[0] += st[0] * s[0] + st[3] * s[1] + st[5] * s[2];
        kv[1] += st[3] * s[0] + st[1] * s[1] + st[4] * s[2];
        kv[2] += st[5] * s[0] + st[4] * s[1] + st[2] * s[2];
        let hg = cell_hg[cd];
        kv[0] += s[3] * hg[0][0] + s[4] * hg[1][0] + s[5] * hg[2][0] + s[6] * hg[3][0];
        kv[1] += s[3] * hg[0][1] + s[4] * hg[1][1] + s[5] * hg[2][1] + s[6] * hg[3][1];
        kv[2] += s[3] * hg[0][2] + s[4] * hg[1][2] + s[5] * hg[2][2] + s[6] * hg[3][2];
    }
    kv
}

fn eval_nodes_kv(
    inc_cells: &[[(usize, u8); 8]],
    cell_stress: &[[f64; 6]],
    cell_hg: &[[[f64; 3]; 4]],
    q_vec: &mut [[f64; 3]],
) {
    if inc_cells.len() >= PARALLEL_THRESHOLD {
        inc_cells.par_iter().zip(q_vec.par_iter_mut()).for_each(|(inc, q_o)| {
            *q_o = gather_node_kv(inc, cell_stress, cell_hg);
        });
    } else {
        for (inc, q_o) in inc_cells.iter().zip(q_vec.iter_mut()) {
            *q_o = gather_node_kv(inc, cell_stress, cell_hg);
        }
    }
}
