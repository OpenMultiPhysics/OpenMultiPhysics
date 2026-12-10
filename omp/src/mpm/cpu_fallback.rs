//! Compact in-process pure-Rust Rayon `f64` MLS-MPM / APIC fallback solver.
//!
//! Keeps `omp` free of `cubecl` dependencies while executing identically to `mpm::cpu` when
//! `backend = CPU` or when the `omp-mpm` GPU helper executable is not present in `Auto (GPU)` mode.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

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
        if choice.eq_ignore_ascii_case("Implicit") {
            Self::Implicit
        } else {
            Self::Explicit
        }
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

        let at = |i: usize, j: usize, k: usize| -> f64 {
            f64::from(self.values[(i * ny + j) * nz + k])
        };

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
        let u = [
            (xl[0] - self.origin[0]) * inv_h,
            (xl[1] - self.origin[1]) * inv_h,
            (xl[2] - self.origin[2]) * inv_h,
        ];
        let uc = [
            u[0].clamp(0.0, max_u[0]),
            u[1].clamp(0.0, max_u[1]),
            u[2].clamp(0.0, max_u[2]),
        ];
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

        let gx = (self.sample_trilinear([uxp, uc[1], uc[2]])
            - self.sample_trilinear([uxm, uc[1], uc[2]]))
            / ((uxp - uxm).max(1e-6) * self.h);
        let gy = (self.sample_trilinear([uc[0], uyp, uc[2]])
            - self.sample_trilinear([uc[0], uym, uc[2]]))
            / ((uyp - uym).max(1e-6) * self.h);
        let gz = (self.sample_trilinear([uc[0], uc[1], uzp])
            - self.sample_trilinear([uc[0], uc[1], uzm]))
            / ((uzp - uzm).max(1e-6) * self.h);

        let gn = (gx * gx + gy * gy + gz * gz).sqrt();
        let n_loc = if gn > 1e-12 {
            [gx / gn, gy / gn, gz / gn]
        } else {
            [0.0, 0.0, 1.0]
        };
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
    pub ppc: usize,
    pub cfl: f64,
    pub gravity: [f64; 3],
    pub init_vel: [f64; 3],
    pub solver_mode: SolverMode,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FallbackStats {
    pub particle_count: usize,
    pub total_mass: f64,
    pub kinetic_energy: f64,
    pub com: [f64; 3],
    pub max_speed: f64,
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
    [
        v[0] + w * tx + (y * tz - z * ty),
        v[1] + w * ty + (z * tx - x * tz),
        v[2] + w * tz + (x * ty - y * tx),
    ]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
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
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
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
    let u0 = if n0 > 1e-12 {
        [b[0][0] / n0, b[1][0] / n0, b[2][0] / n0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let dot01 = u0[0] * b[0][1] + u0[1] * b[1][1] + u0[2] * b[2][1];
    let b1 = [
        b[0][1] - dot01 * u0[0],
        b[1][1] - dot01 * u0[1],
        b[2][1] - dot01 * u0[2],
    ];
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
    let dx = [
        xi[0] - (b.pos[0] + off_w[0]),
        xi[1] - (b.pos[1] + off_w[1]),
        xi[2] - (b.pos[2] + off_w[2]),
    ];
    let xl = qrot([b.quat[0], -b.quat[1], -b.quat[2], -b.quat[3]], dx);
    let (phi, n_loc) = match b.kind {
        RigidKind::Sphere => {
            let r = b.dims[0].abs().max(1e-9);
            let d = (xl[0] * xl[0] + xl[1] * xl[1] + xl[2] * xl[2]).sqrt();
            (
                d - r,
                if d > 1e-12 { [xl[0] / d, xl[1] / d, xl[2] / d] } else { [0.0, 0.0, 1.0] },
            )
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
            let n = if nlen > 1e-12 {
                [b.dims[0] / nlen, b.dims[1] / nlen, b.dims[2] / nlen]
            } else {
                [0.0, 0.0, 1.0]
            };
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
    bulk: f64,
    alpha_dp: f64,
    wall_mu: f64,
    c_wave: f64,
    implicit_wave_speed_sq: f64,
    x: Vec<[f64; 3]>,
    v: Vec<[f64; 3]>,
    c: Vec<[[f64; 3]; 3]>,
    f: Vec<[[f64; 3]; 3]>,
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
        let origin = [
            cfg.box_min[0] - 3.0 * cfg.dx,
            cfg.box_min[1] - 3.0 * cfg.dx,
            cfg.box_min[2] - 3.0 * cfg.dx,
        ];
        let mut dims = [0usize; 3];
        for k in 0..3 {
            dims[k] = ((cfg.box_max[k] - cfg.box_min[k]) / cfg.dx).ceil().max(1.0) as usize + 7;
        }
        let n_nodes = dims[0] * dims[1] * dims[2];

        let sub = (cfg.ppc.max(1) as f64).cbrt().round().max(1.0) as usize;
        let step = cfg.dx / (sub as f64);
        let vol0 = step * step * step;
        let mut x = Vec::new();
        let nx = (((hi[0] - lo[0]) / step).floor() as usize).max(1);
        let ny = (((hi[1] - lo[1]) / step).floor() as usize).max(1);
        let nz = (((hi[2] - lo[2]) / step).floor() as usize).max(1);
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
                MaterialKind::Sand => phi.tan(),
                MaterialKind::Snow => 0.2,
                MaterialKind::SoftSolid | MaterialKind::Viscous => 0.0,
            }
        };
        let stiff = match cfg.material {
            MaterialKind::Snow if cfg.hardening > 0.0 => 20.0_f64.min(cfg.hardening.exp()),
            _ => 1.0,
        };
        let c_wave = ((stiff * (lam0 + 2.0 * mu0)) / cfg.rho).sqrt();
        let eff_mod = match cfg.material {
            MaterialKind::Viscous => bulk,
            _ => stiff * (lam0 + 2.0 * mu0).max(1.5 * bulk),
        };
        let implicit_wave_speed_sq = eff_mod / cfg.rho;
        let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let v0 = cfg.init_vel;
        let last_max_speed = (v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]).sqrt();
        let mk = || (0..n_nodes).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();

        Ok(Self {
            cfg,
            origin,
            dims,
            mu0,
            lam0,
            bulk,
            alpha_dp,
            wall_mu,
            c_wave,
            implicit_wave_speed_sq,
            x,
            v: vec![v0; n],
            c: vec![[[0.0; 3]; 3]; n],
            f: vec![eye; n],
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
        })
    }

    /// Exports deterministically downsampled particle positions `[[x, y, z], ...]` capped at
    /// `max_particles` for live 3D `Visual::Particles` snapshots.
    pub fn particle_positions(&self, max_particles: usize) -> Vec<[f32; 3]> {
        let total = self.x.len();
        let cap = max_particles.max(1);
        if total <= cap {
            self.x
                .iter()
                .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
                .collect()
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
        let (tm, ke, mx, my, mz, mv2) = self
            .x
            .par_iter()
            .zip(self.v.par_iter())
            .zip(self.m.par_iter())
            .fold(
                || (0.0, 0.0, 0.0, 0.0, 0.0, 0.0_f64),
                |(mut tm, mut ke, mut mx, mut my, mut mz, mut mv2), ((xp, vp), &mp)| {
                    let v2 = vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2];
                    tm += mp;
                    ke += 0.5 * mp * v2;
                    mx += mp * xp[0];
                    my += mp * xp[1];
                    mz += mp * xp[2];
                    mv2 = mv2.max(v2);
                    (tm, ke, mx, my, mz, mv2)
                },
            )
            .reduce(
                || (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4, a.5.max(b.5)),
            );
        let inv_m = if tm > 0.0 { 1.0 / tm } else { 0.0 };
        FallbackStats {
            particle_count: self.x.len(),
            total_mass: tm,
            kinetic_energy: ke,
            com: [mx * inv_m, my * inv_m, mz * inv_m],
            max_speed: mv2.sqrt(),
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
        for sub in 0..n_sub {
            self.step_sub(dt_sub, &body_step, &mut imp_acc);
            if sub + 1 < n_sub {
                for b in &mut body_step {
                    b.pos[0] += dt_sub * b.vel[0];
                    b.pos[1] += dt_sub * b.vel[1];
                    b.pos[2] += dt_sub * b.vel[2];
                }
            }
        }

        let inv_dt = 1.0 / dt;
        let wrenches = imp_acc
            .into_iter()
            .map(|(f, t)| {
                (
                    [f[0] * inv_dt, f[1] * inv_dt, f[2] * inv_dt],
                    [t[0] * inv_dt, t[1] * inv_dt, t[2] * inv_dt],
                )
            })
            .collect();
        let st = self.stats();
        self.last_max_speed = st.max_speed;
        (st, wrenches)
    }

    fn step_sub(&mut self, dt: f64, bodies: &[BodyKinState], imp_acc: &mut [([f64; 3], [f64; 3])]) {
        let [nx, ny, nz] = self.dims;
        let dx = self.cfg.dx;
        let inv_dx = 1.0 / dx;
        let origin = self.origin;
        let n_p = self.x.len();

        self.gm
            .par_iter()
            .zip(self.gpx.par_iter())
            .zip(self.gpy.par_iter())
            .zip(self.gpz.par_iter())
            .for_each(|(((m, px), py), pz)| {
                m.store(0, Ordering::Relaxed);
                px.store(0, Ordering::Relaxed);
                py.store(0, Ordering::Relaxed);
                pz.store(0, Ordering::Relaxed);
            });

        let material = self.cfg.material;
        let (mu0, lam0, bulk, hardening, viscosity, vol0) = (
            self.mu0,
            self.lam0,
            self.bulk,
            self.cfg.hardening,
            self.cfg.viscosity,
            self.vol0,
        );
        let stress_scale = 4.0 * dt * inv_dx * inv_dx * vol0;

        (0..n_p).into_par_iter().for_each(|p| {
            let (xp, vp, cp, fp, mp, jpp) = (self.x[p], self.v[p], self.c[p], self.f[p], self.m[p], self.jp[p]);
            let tau = match material {
                MaterialKind::SoftSolid => {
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
                MaterialKind::Snow => {
                    let (u, sig, _) = svd3(fp);
                    let h_fac = (hardening * (1.0 - jpp)).exp().min(20.0);
                    let (mu_e, lam_e) = (mu0 * h_fac, lam0 * h_fac);
                    let je = (sig[0] * sig[1] * sig[2]).max(0.05);
                    let vt = lam_e * (je - 1.0) * je;
                    let diag = [
                        2.0 * mu_e * sig[0] * (sig[0] - 1.0) + vt,
                        2.0 * mu_e * sig[1] * (sig[1] - 1.0) + vt,
                        2.0 * mu_e * sig[2] * (sig[2] - 1.0) + vt,
                    ];
                    let mut t = [[0.0; 3]; 3];
                    for i in 0..3 {
                        for j in 0..3 {
                            t[i][j] = u[i][0] * diag[0] * u[j][0] + u[i][1] * diag[1] * u[j][1] + u[i][2] * diag[2] * u[j][2];
                        }
                    }
                    t
                }
                MaterialKind::Sand => {
                    let (u, sig, _) = svd3(fp);
                    let eps = [sig[0].max(1e-4).ln(), sig[1].max(1e-4).ln(), sig[2].max(1e-4).ln()];
                    let tre = eps[0] + eps[1] + eps[2];
                    let diag = [2.0 * mu0 * eps[0] + lam0 * tre, 2.0 * mu0 * eps[1] + lam0 * tre, 2.0 * mu0 * eps[2] + lam0 * tre];
                    let mut t = [[0.0; 3]; 3];
                    for i in 0..3 {
                        for j in 0..3 {
                            t[i][j] = u[i][0] * diag[0] * u[j][0] + u[i][1] * diag[1] * u[j][1] + u[i][2] * diag[2] * u[j][2];
                        }
                    }
                    t
                }
                MaterialKind::Viscous => {
                    let jp = jpp.max(0.1);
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
            let (bx, by, bz) = ((up[0] - 0.5).floor() as isize, (up[1] - 0.5).floor() as isize, (up[2] - 0.5).floor() as isize);
            let fx = [up[0] - bx as f64, up[1] - by as f64, up[2] - bz as f64];
            let wx = [0.5 * (1.5 - fx[0]).powi(2), 0.75 - (fx[0] - 1.0).powi(2), 0.5 * (fx[0] - 0.5).powi(2)];
            let wy = [0.5 * (1.5 - fx[1]).powi(2), 0.75 - (fx[1] - 1.0).powi(2), 0.5 * (fx[1] - 0.5).powi(2)];
            let wz = [0.5 * (1.5 - fx[2]).powi(2), 0.75 - (fx[2] - 1.0).powi(2), 0.5 * (fx[2] - 0.5).powi(2)];

            for i in 0..3isize {
                let ix = bx + i;
                if ix < 0 || ix >= nx as isize {
                    continue;
                }
                let dpx = (ix as f64 - up[0]) * dx;
                for j in 0..3isize {
                    let iy = by + j;
                    if iy < 0 || iy >= ny as isize {
                        continue;
                    }
                    let dpy = (iy as f64 - up[1]) * dx;
                    let wij = wx[i as usize] * wy[j as usize];
                    let base = (ix as usize * ny + iy as usize) * nz;
                    for k in 0..3isize {
                        let iz = bz + k;
                        if iz < 0 || iz >= nz as isize {
                            continue;
                        }
                        let dpz = (iz as f64 - up[2]) * dx;
                        let w = wij * wz[k as usize];
                        let nidx = base + iz as usize;
                        atomic_add_f64(&self.gm[nidx], w * mp);
                        atomic_add_f64(&self.gpx[nidx], w * (mv[0] + q[0][0] * dpx + q[0][1] * dpy + q[0][2] * dpz));
                        atomic_add_f64(&self.gpy[nidx], w * (mv[1] + q[1][0] * dpx + q[1][1] * dpy + q[1][2] * dpz));
                        atomic_add_f64(&self.gpz[nidx], w * (mv[2] + q[2][0] * dpx + q[2][1] * dpy + q[2][2] * dpz));
                    }
                }
            }
        });

        let nb = bodies.len();
        let (gravity, box_max, wall_mu) = (self.cfg.gravity, self.cfg.box_max, self.wall_mu);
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
            self.solve_implicit_grid_momentum(dt);
        }

        let gm_val = &self.gm_val;
        let step_imp = self
            .gvx
            .par_iter_mut()
            .zip(self.gvy.par_iter_mut())
            .zip(self.gvz.par_iter_mut())
            .enumerate()
            .fold(
                || vec![([0.0_f64; 3], [0.0_f64; 3]); nb],
                |mut loc, (nidx, ((vx_o, vy_o), vz_o))| {
                    let mi = gm_val[nidx];
                    if mi <= 1e-18 {
                        *vx_o = 0.0;
                        *vy_o = 0.0;
                        *vz_o = 0.0;
                        return loc;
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

                    let idx_a = [ix, iy, iz];
                    for ax in 0..3 {
                        let wn = if idx_a[ax] <= 3 {
                            1.0
                        } else if xi[ax] >= box_max[ax] - 1e-9 * dx {
                            -1.0
                        } else {
                            0.0
                        };
                        if wn != 0.0 {
                            let vn = vi[ax] * wn;
                            if vn < 0.0 {
                                vi[ax] = 0.0;
                                if wall_mu > 0.0 {
                                    let vtn = (vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2]).sqrt();
                                    if vtn <= -wall_mu * vn || vtn < 1e-12 {
                                        vi = [0.0; 3];
                                    } else {
                                        let s = 1.0 + wall_mu * vn / vtn;
                                        vi[0] *= s;
                                        vi[1] *= s;
                                        vi[2] *= s;
                                    }
                                }
                            }
                        }
                    }
                    *vx_o = vi[0];
                    *vy_o = vi[1];
                    *vz_o = vi[2];
                    loc
                },
            )
            .reduce(
                || vec![([0.0; 3], [0.0; 3]); nb],
                |mut a, b| {
                    for k in 0..nb {
                        for j in 0..3 {
                            a[k].0[j] += b[k].0[j];
                            a[k].1[j] += b[k].1[j];
                        }
                    }
                    a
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

        self.x
            .par_iter_mut()
            .zip(self.v.par_iter_mut())
            .zip(self.c.par_iter_mut())
            .zip(self.f.par_iter_mut())
            .zip(self.jp.par_iter_mut())
            .for_each(|((((xp, vp), cp), fp), jpp)| {
                let up = [(xp[0] - origin[0]) * inv_dx, (xp[1] - origin[1]) * inv_dx, (xp[2] - origin[2]) * inv_dx];
                let (bx, by, bz) = ((up[0] - 0.5).floor() as isize, (up[1] - 0.5).floor() as isize, (up[2] - 0.5).floor() as isize);
                let fx = [up[0] - bx as f64, up[1] - by as f64, up[2] - bz as f64];
                let wx = [0.5 * (1.5 - fx[0]).powi(2), 0.75 - (fx[0] - 1.0).powi(2), 0.5 * (fx[0] - 0.5).powi(2)];
                let wy = [0.5 * (1.5 - fx[1]).powi(2), 0.75 - (fx[1] - 1.0).powi(2), 0.5 * (fx[1] - 0.5).powi(2)];
                let wz = [0.5 * (1.5 - fx[2]).powi(2), 0.75 - (fx[2] - 1.0).powi(2), 0.5 * (fx[2] - 0.5).powi(2)];
                let mut vn = [0.0; 3];
                let mut cn = [[0.0; 3]; 3];

                for i in 0..3isize {
                    let ix = bx + i;
                    if ix < 0 || ix >= nx as isize {
                        continue;
                    }
                    let dpx = (ix as f64 - up[0]) * dx;
                    for j in 0..3isize {
                        let iy = by + j;
                        if iy < 0 || iy >= ny as isize {
                            continue;
                        }
                        let dpy = (iy as f64 - up[1]) * dx;
                        let wij = wx[i as usize] * wy[j as usize];
                        let base = (ix as usize * ny + iy as usize) * nz;
                        for k in 0..3isize {
                            let iz = bz + k;
                            if iz < 0 || iz >= nz as isize {
                                continue;
                            }
                            let dpz = (iz as f64 - up[2]) * dx;
                            let w = wij * wz[k as usize];
                            let nidx = base + iz as usize;
                            let (vxi, vyi, vzi) = (gvx[nidx], gvy[nidx], gvz[nidx]);
                            vn[0] += w * vxi;
                            vn[1] += w * vyi;
                            vn[2] += w * vzi;
                            let wc = c_scale * w;
                            cn[0][0] += wc * vxi * dpx;
                            cn[0][1] += wc * vxi * dpy;
                            cn[0][2] += wc * vxi * dpz;
                            cn[1][0] += wc * vyi * dpx;
                            cn[1][1] += wc * vyi * dpy;
                            cn[1][2] += wc * vyi * dpz;
                            cn[2][0] += wc * vzi * dpx;
                            cn[2][1] += wc * vzi * dpy;
                            cn[2][2] += wc * vzi * dpz;
                        }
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
                    MaterialKind::SoftSolid => *fp = f_tr,
                    MaterialKind::Snow => {
                        let (u, sig, v_m) = svd3(f_tr);
                        let sc = [sig[0].clamp(0.975, 1.0075), sig[1].clamp(0.975, 1.0075), sig[2].clamp(0.975, 1.0075)];
                        let det_tr = (sig[0] * sig[1] * sig[2]).max(1e-6);
                        let det_c = (sc[0] * sc[1] * sc[2]).max(1e-6);
                        *jpp = (*jpp * (det_tr / det_c)).clamp(0.05, 20.0);
                        for i in 0..3 {
                            for j in 0..3 {
                                fp[i][j] = u[i][0] * sc[0] * v_m[j][0] + u[i][1] * sc[1] * v_m[j][1] + u[i][2] * sc[2] * v_m[j][2];
                            }
                        }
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
                                fp[i][j] = u[i][0] * sc[0] * v_m[j][0] + u[i][1] * sc[1] * v_m[j][1] + u[i][2] * sc[2] * v_m[j][2];
                            }
                        }
                    }
                    MaterialKind::Viscous => {
                        let j_new = (mat3_det(inc) * *jpp).clamp(0.2, 5.0);
                        *jpp = j_new;
                        let s = j_new.cbrt();
                        *fp = [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, s]];
                    }
                }
            });
    }

    /// Matrix-free Jacobi-preconditioned Conjugate Gradient (PCG) solve for the linearized
    /// backward-Euler implicit grid momentum system `(M + dt^2 * alpha * K) v^{n+1} = M v*`.
    fn solve_implicit_grid_momentum(&mut self, dt: f64) {
        let [nx, ny, nz] = self.dims;
        let n_nodes = nx * ny * nz;
        let dx = self.cfg.dx;
        let inv_dx2 = 1.0 / (dx * dx);
        let visc_coeff = if self.cfg.material == MaterialKind::Viscous && self.cfg.viscosity > 0.0 {
            dt * self.cfg.viscosity * inv_dx2 / self.cfg.rho
        } else {
            0.0
        };
        let coeff = dt * dt * self.implicit_wave_speed_sq * inv_dx2 + visc_coeff;
        if coeff <= 0.0 {
            return;
        }

        let stride_x = ny * nz;
        let stride_y = nz;
        let gm = &self.gm_val;
        let active: Vec<usize> = (0..n_nodes).filter(|&i| gm[i] > 1e-18).collect();
        if active.is_empty() {
            return;
        }

        let mut diag = vec![0.0_f64; n_nodes];
        let mut r = vec![[0.0_f64; 3]; n_nodes];
        let mut z = vec![[0.0_f64; 3]; n_nodes];
        let mut p = vec![[0.0_f64; 3]; n_nodes];
        let mut q = vec![[0.0_f64; 3]; n_nodes];

        let mut rhs_norm2 = 0.0_f64;
        let mut r_norm2 = 0.0_f64;
        for &nidx in &active {
            let mi = gm[nidx];
            let vi = [self.gvx[nidx], self.gvy[nidx], self.gvz[nidx]];
            let bi = [mi * vi[0], mi * vi[1], mi * vi[2]];
            rhs_norm2 += bi[0] * bi[0] + bi[1] * bi[1] + bi[2] * bi[2];

            let iz = nidx % nz;
            let tmp = nidx / nz;
            let iy = tmp % ny;
            let ix = tmp / ny;

            let mut w_sum = 0.0_f64;
            let mut kv = [0.0_f64; 3];
            let mut accum_nb = |nb: usize| {
                let mj = gm[nb];
                if mj > 1e-18 {
                    let wij = coeff * (2.0 * mi * mj) / (mi + mj);
                    w_sum += wij;
                    kv[0] += wij * (vi[0] - self.gvx[nb]);
                    kv[1] += wij * (vi[1] - self.gvy[nb]);
                    kv[2] += wij * (vi[2] - self.gvz[nb]);
                }
            };
            if ix > 0 { accum_nb(nidx - stride_x); }
            if ix + 1 < nx { accum_nb(nidx + stride_x); }
            if iy > 0 { accum_nb(nidx - stride_y); }
            if iy + 1 < ny { accum_nb(nidx + stride_y); }
            if iz > 0 { accum_nb(nidx - 1); }
            if iz + 1 < nz { accum_nb(nidx + 1); }

            let d = mi + w_sum;
            diag[nidx] = d;
            let ri = [-kv[0], -kv[1], -kv[2]];
            r[nidx] = ri;
            r_norm2 += ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2];
            let inv_d = 1.0 / d;
            let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
            z[nidx] = zi;
            p[nidx] = zi;
        }

        let tol2 = 1e-20 * rhs_norm2.max(1e-24);
        if r_norm2 <= tol2 {
            return;
        }

        let mut rz = 0.0_f64;
        for &nidx in &active {
            rz += r[nidx][0] * z[nidx][0] + r[nidx][1] * z[nidx][1] + r[nidx][2] * z[nidx][2];
        }

        for _ in 0..64 {
            let mut pq = 0.0_f64;
            for &nidx in &active {
                let mi = gm[nidx];
                let pi = p[nidx];
                let iz = nidx % nz;
                let tmp = nidx / nz;
                let iy = tmp % ny;
                let ix = tmp / ny;

                let mut qi = [diag[nidx] * pi[0], diag[nidx] * pi[1], diag[nidx] * pi[2]];
                let mut sub_nb = |nb: usize| {
                    let mj = gm[nb];
                    if mj > 1e-18 {
                        let wij = coeff * (2.0 * mi * mj) / (mi + mj);
                        let pj = p[nb];
                        qi[0] -= wij * pj[0];
                        qi[1] -= wij * pj[1];
                        qi[2] -= wij * pj[2];
                    }
                };
                if ix > 0 { sub_nb(nidx - stride_x); }
                if ix + 1 < nx { sub_nb(nidx + stride_x); }
                if iy > 0 { sub_nb(nidx - stride_y); }
                if iy + 1 < ny { sub_nb(nidx + stride_y); }
                if iz > 0 { sub_nb(nidx - 1); }
                if iz + 1 < nz { sub_nb(nidx + 1); }
                q[nidx] = qi;
                pq += pi[0] * qi[0] + pi[1] * qi[1] + pi[2] * qi[2];
            }

            if pq <= 1e-30 {
                break;
            }
            let alpha_cg = rz / pq;

            let mut r_norm2_new = 0.0_f64;
            let mut rz_new = 0.0_f64;
            for &nidx in &active {
                let pi = p[nidx];
                self.gvx[nidx] += alpha_cg * pi[0];
                self.gvy[nidx] += alpha_cg * pi[1];
                self.gvz[nidx] += alpha_cg * pi[2];

                let qi = q[nidx];
                let ri = [
                    r[nidx][0] - alpha_cg * qi[0],
                    r[nidx][1] - alpha_cg * qi[1],
                    r[nidx][2] - alpha_cg * qi[2],
                ];
                r[nidx] = ri;
                r_norm2_new += ri[0] * ri[0] + ri[1] * ri[1] + ri[2] * ri[2];

                let inv_d = 1.0 / diag[nidx];
                let zi = [ri[0] * inv_d, ri[1] * inv_d, ri[2] * inv_d];
                z[nidx] = zi;
                rz_new += ri[0] * zi[0] + ri[1] * zi[1] + ri[2] * zi[2];
            }

            if r_norm2_new <= tol2 || rz_new <= 1e-30 {
                break;
            }
            let beta_cg = rz_new / rz;
            for &nidx in &active {
                let zi = z[nidx];
                let pi = p[nidx];
                p[nidx] = [
                    zi[0] + beta_cg * pi[0],
                    zi[1] + beta_cg * pi[1],
                    zi[2] + beta_cg * pi[2],
                ];
            }
            rz = rz_new;
        }
    }
}
