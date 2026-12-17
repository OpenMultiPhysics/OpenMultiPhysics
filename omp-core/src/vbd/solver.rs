//! In-process pure-Rust `rayon` CPU solver for Unified Vertex Block Descent (VBD / AVBD).
//!
//! Serves as the in-process CPU backend (`backend = "CPU"`) and zero-setup fallback for
//! `Auto (GPU)` when the standalone `omp-vbd` GPU helper is unavailable or no GPU is present.
//! Shares the exact JSON data structures used by the `omp-vbd` protocol so GPU and CPU execution
//! remain drop-in interchangeable (SI units throughout).
//!
//! References:
//! - A. H. Chen et al., "Vertex Block Descent," ACM Trans. Graph. 43(4), SIGGRAPH 2024.
//! - C. Giles et al., "Augmented Vertex Block Descent," ACM Trans. Graph. 44(4), SIGGRAPH 2025.
//! - B. Smith, F. de Goes, T. Kim, "Stable Neo-Hookean Flesh Simulation," ACM Trans. Graph. 37(2), 2018.
//! - A. Van Gelder, "Approximate Simulation of Elastic Membranes by Triangulated Spring Meshes,"
//!   J. Graphics Tools 3(2), 1998.
//! - E. Grinspun et al., "Discrete Shells," SCA, 2003; R. Bridson et al., SCA, 2003.
//! - M. Li et al., "Incremental Potential Contact," ACM Trans. Graph. 39(4), 2020.
//! - M. Teschner et al., "Optimized Spatial Hashing for Collision Detection of Deformable Objects,"
//!   VMV, 2003.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyKind {
    Cloth,
    SoftTet,
    CableRod,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PinMode {
    TwoCorners,
    TopEdge,
    StartEnd,
    BothEnds,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColliderKind {
    Box = 0,
    Sphere = 1,
    Cylinder = 2,
    Capsule = 3,
}

/// Dynamic Chrono rigid-body collider passed at each co-simulation step.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Collider {
    pub id: i32,
    pub kind: ColliderKind,
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub vel: [f64; 3],
    pub angvel: [f64; 3],
    pub dims: [f64; 3],
    pub friction: f64,
}

fn default_contact_thickness() -> f64 {
    0.008
}

/// Full deformable-body specification (matches `omp-vbd` protocol `init.spec`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VbdConfig {
    pub kind: BodyKind,
    pub dims: [f64; 3],
    pub pos: [f64; 3],
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub rho: f64,
    pub young: f64,
    pub nu: f64,
    pub bending: f64,
    pub damping: f64,
    pub substeps: usize,
    pub iterations: usize,
    pub pin_mode: PinMode,
    pub friction: f64,
    pub floor_z: f64,
    #[serde(default)]
    pub self_collision: bool,
    #[serde(default = "default_contact_thickness")]
    pub contact_thickness: f64,
}

/// Summary telemetry emitted after initialization or stepping.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct VbdStepStats {
    pub vertex_count: usize,
    pub kinetic_energy: f64,
    pub elastic_energy: f64,
    pub com: [f64; 3],
    pub max_disp: f64,
    pub min_det_f: f64,
    /// Step-averaged Rayleigh damping + contact friction dissipation power [W].
    #[serde(default)]
    pub dissipation_power: f64,
}

#[derive(Clone, Debug)]
struct Coloring {
    colors: Vec<Vec<usize>>,
    vert_color: Vec<u32>,
}

fn build_coloring(num_verts: usize, elem_verts: &[&[u32]]) -> Coloring {
    if num_verts == 0 {
        return Coloring { colors: Vec::new(), vert_color: Vec::new() };
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); num_verts];
    for verts in elem_verts {
        for a_idx in 0..verts.len() {
            let va = verts[a_idx] as usize;
            if va >= num_verts {
                continue;
            }
            for b_idx in (a_idx + 1)..verts.len() {
                let vb = verts[b_idx] as usize;
                if vb < num_verts && va != vb {
                    adj[va].push(vb as u32);
                    adj[vb].push(va as u32);
                }
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    let mut order: Vec<usize> = (0..num_verts).collect();
    order.sort_unstable_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then_with(|| a.cmp(&b)));

    let mut vert_color = vec![u32::MAX; num_verts];
    let mut used_stamp = vec![0u32; num_verts + 1];
    let mut stamp = 0u32;
    let mut num_colors = 0usize;

    for v in order {
        stamp += 1;
        for &nb in &adj[v] {
            let c = vert_color[nb as usize];
            if c != u32::MAX {
                let cu = c as usize;
                if cu < used_stamp.len() {
                    used_stamp[cu] = stamp;
                }
            }
        }
        let mut chosen = 0usize;
        while chosen < used_stamp.len() && used_stamp[chosen] == stamp {
            chosen += 1;
        }
        if chosen >= used_stamp.len() {
            used_stamp.resize(chosen + 16, 0);
        }
        vert_color[v] = chosen as u32;
        num_colors = num_colors.max(chosen + 1);
    }

    let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); num_colors];
    for (v, &c) in vert_color.iter().enumerate() {
        buckets[c as usize].push(v);
    }
    Coloring { colors: buckets, vert_color }
}

#[derive(Clone, Copy, Debug)]
struct StretchEdge {
    a: u32,
    b: u32,
    rest_len: f64,
    stiffness: f64,
}

#[derive(Clone, Copy, Debug)]
struct DihedralBend {
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    rest_angle: f64,
    k_bend: f64,
}

#[derive(Clone, Copy, Debug)]
struct TetElement {
    v: [u32; 4],
    rest_vol: f64,
    g: [[f64; 3]; 4],
}

#[derive(Clone, Copy, Debug)]
struct RodBend {
    v: [u32; 3],
    k_bend: f64,
}

#[inline]
fn vadd(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vsub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vscale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn vdot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vnorm2(a: [f64; 3]) -> f64 {
    vdot(a, a)
}

#[inline]
fn vnorm(a: [f64; 3]) -> f64 {
    vnorm2(a).sqrt()
}

#[inline]
fn vcross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn qrot(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let u = [q[1], q[2], q[3]];
    let s = q[0];
    let t = vscale(vcross(u, v), 2.0);
    vadd(vadd(v, vscale(t, s)), vcross(u, t))
}

#[inline]
fn qrot_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    qrot([q[0], -q[1], -q[2], -q[3]], v)
}

#[inline]
fn quat_advance(q: [f64; 4], w: [f64; 3], dt: f64) -> [f64; 4] {
    let wn = vnorm(w);
    let th = wn * dt;
    let dq = if th < 1e-12 {
        [1.0, 0.5 * w[0] * dt, 0.5 * w[1] * dt, 0.5 * w[2] * dt]
    } else {
        let half = 0.5 * th;
        let s = half.sin() / wn;
        [half.cos(), w[0] * s, w[1] * s, w[2] * s]
    };
    let r = [
        dq[0] * q[0] - dq[1] * q[1] - dq[2] * q[2] - dq[3] * q[3],
        dq[0] * q[1] + dq[1] * q[0] + dq[2] * q[3] - dq[3] * q[2],
        dq[0] * q[2] - dq[1] * q[3] + dq[2] * q[0] + dq[3] * q[1],
        dq[0] * q[3] + dq[1] * q[2] - dq[2] * q[1] + dq[3] * q[0],
    ];
    let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
    if n > 0.0 { [r[0] / n, r[1] / n, r[2] / n, r[3] / n] } else { q }
}

#[inline]
fn m3_cols(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3]) -> [[f64; 3]; 3] {
    [[c0[0], c1[0], c2[0]], [c0[1], c1[1], c2[1]], [c0[2], c1[2], c2[2]]]
}

#[inline]
fn m3_det(a: [[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

#[inline]
fn m3_cof(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c0 = vcross([a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]);
    let c1 = vcross([a[0][2], a[1][2], a[2][2]], [a[0][0], a[1][0], a[2][0]]);
    let c2 = vcross([a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]]);
    m3_cols(c0, c1, c2)
}

#[inline]
fn m3_inv(a: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let d = m3_det(a);
    if d.abs() < 1e-18 {
        return None;
    }
    let cof = m3_cof(a);
    let inv = 1.0 / d;
    Some([
        [cof[0][0] * inv, cof[1][0] * inv, cof[2][0] * inv],
        [cof[0][1] * inv, cof[1][1] * inv, cof[2][1] * inv],
        [cof[0][2] * inv, cof[1][2] * inv, cof[2][2] * inv],
    ])
}

#[inline]
fn m3_mv(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

#[inline]
fn m3_mm(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[inline]
fn m3_t_m(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[0][r] * b[0][c] + a[1][r] * b[1][c] + a[2][r] * b[2][c];
        }
    }
    out
}

#[inline]
fn m3_m_mt(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * a[c][0] + a[r][1] * a[c][1] + a[r][2] * a[c][2];
        }
    }
    out
}

#[inline]
fn solve_3x3_ldlt(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let tr = (a[0][0] + a[1][1] + a[2][2]) / 3.0;
    let delta = 1.0e-9 * tr.max(1.0e-12);

    let d0 = a[0][0].max(delta);
    let l10 = a[0][1] / d0;
    let l20 = a[0][2] / d0;

    let d1 = (a[1][1] - l10 * l10 * d0).max(delta);
    let l21 = (a[1][2] - l20 * l10 * d0) / d1;

    let d2 = (a[2][2] - l20 * l20 * d0 - l21 * l21 * d1).max(delta);

    let y0 = b[0];
    let y1 = b[1] - l10 * y0;
    let y2 = b[2] - l20 * y0 - l21 * y1;

    let z2 = y2 / d2;
    let z1 = y1 / d1 - l21 * z2;
    let z0 = y0 / d0 - l10 * z1 - l20 * z2;
    [z0, z1, z2]
}

#[inline]
fn eval_stretch_spring(xa: [f64; 3], xb: [f64; 3], rest_len: f64, k_s: f64) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let d = vsub(xa, xb);
    let l = vnorm(d);
    if l < 1e-12 {
        return (0.5 * k_s * rest_len * rest_len, [0.0; 3], [[0.0; 3]; 3]);
    }
    let n = vscale(d, 1.0 / l);
    let dl = l - rest_len;
    let e = 0.5 * k_s * dl * dl;
    let ga = vscale(n, k_s * dl);
    let c_perp = (1.0 - rest_len / l).max(0.0);
    let mut h = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let eye = if r == c { 1.0 } else { 0.0 };
            let nn = n[r] * n[c];
            h[r][c] = k_s * (nn + c_perp * (eye - nn));
        }
    }
    (e, ga, h)
}

#[inline]
fn eval_dihedral_bend(
    x0: [f64; 3],
    x1: [f64; 3],
    x2: [f64; 3],
    x3: [f64; 3],
    theta0: f64,
    kb: f64,
) -> (f64, [[f64; 3]; 4], [[[f64; 3]; 3]; 4], f64, [[f64; 3]; 4]) {
    let e = vsub(x1, x0);
    let e_len = vnorm(e);
    if e_len < 1e-12 {
        return (0.0, [[0.0; 3]; 4], [[[0.0; 3]; 3]; 4], theta0, [[0.0; 3]; 4]);
    }
    let e_hat = vscale(e, 1.0 / e_len);
    let e02 = vsub(x2, x0);
    let e03 = vsub(x3, x0);
    let e12 = vsub(x2, x1);
    let e13 = vsub(x3, x1);

    let n1 = vcross(e, e02);
    let n2 = vcross(e03, e);
    let n1_len2 = vnorm2(n1);
    let n2_len2 = vnorm2(n2);
    if n1_len2 < 1e-24 || n2_len2 < 1e-24 {
        return (0.0, [[0.0; 3]; 4], [[[0.0; 3]; 3]; 4], theta0, [[0.0; 3]; 4]);
    }
    let n1_len = n1_len2.sqrt();
    let n2_len = n2_len2.sqrt();
    let n1_hat = vscale(n1, 1.0 / n1_len);
    let n2_hat = vscale(n2, 1.0 / n2_len);

    let cos_t = vdot(n1_hat, n2_hat).clamp(-1.0, 1.0);
    let sin_t = vdot(vcross(n2_hat, n1_hat), e_hat);
    let theta = sin_t.atan2(cos_t);

    let u2 = vscale(n1, e_len / n1_len2);
    let u3 = vscale(n2, e_len / n2_len2);
    let u0 = vadd(vscale(n1_hat, vdot(e12, e_hat) / n1_len), vscale(n2_hat, vdot(e13, e_hat) / n2_len));
    let u1 = vadd(vscale(n1_hat, -vdot(e02, e_hat) / n1_len), vscale(n2_hat, -vdot(e03, e_hat) / n2_len));

    let dtheta = theta - theta0;
    let energy = 0.5 * kb * dtheta * dtheta;
    let u = [u0, u1, u2, u3];
    let mut grad = [[0.0; 3]; 4];
    let mut h_gn = [[[0.0; 3]; 3]; 4];
    for k in 0..4 {
        grad[k] = vscale(u[k], kb * dtheta);
        for r in 0..3 {
            for c in 0..3 {
                h_gn[k][r][c] = kb * u[k][r] * u[k][c];
            }
        }
    }
    (energy, grad, h_gn, theta, u)
}

#[inline]
fn eval_rod_bend(
    xm: [f64; 3],
    xi: [f64; 3],
    xp: [f64; 3],
    kb: f64,
) -> (f64, [[f64; 3]; 3], [[[f64; 3]; 3]; 3], [[[f64; 3]; 3]; 3]) {
    let e1 = vsub(xi, xm);
    let e2 = vsub(xp, xi);
    let l1 = vnorm(e1);
    let l2 = vnorm(e2);
    if l1 < 1e-12 || l2 < 1e-12 {
        return (0.0, [[0.0; 3]; 3], [[[0.0; 3]; 3]; 3], [[[0.0; 3]; 3]; 3]);
    }
    let t1 = vscale(e1, 1.0 / l1);
    let t2 = vscale(e2, 1.0 / l2);
    let d = vsub(t2, t1);
    let energy = 0.5 * kb * vnorm2(d);

    let mut p1 = [[0.0; 3]; 3];
    let mut p2 = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let eye = if r == c { 1.0 } else { 0.0 };
            p1[r][c] = (eye - t1[r] * t1[c]) / l1;
            p2[r][c] = (eye - t2[r] * t2[c]) / l2;
        }
    }
    let mut jm = p1;
    let mut jp = p2;
    let mut ji = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            ji[r][c] = -(p1[r][c] + p2[r][c]);
            jm[r][c] = jm[r][c];
            jp[r][c] = jp[r][c];
        }
    }

    let j_all = [jm, ji, jp];
    let mut grad = [[0.0; 3]; 3];
    let mut h_gn = [[[0.0; 3]; 3]; 3];
    for k in 0..3 {
        let j = j_all[k];
        for r in 0..3 {
            grad[k][r] = kb * (j[0][r] * d[0] + j[1][r] * d[1] + j[2][r] * d[2]);
            for c in 0..3 {
                h_gn[k][r][c] = kb * (j[0][r] * j[0][c] + j[1][r] * j[1][c] + j[2][r] * j[2][c]);
            }
        }
    }
    (energy, grad, h_gn, j_all)
}

#[inline]
fn eval_tet_neohookean(
    x: [[f64; 3]; 4],
    rest_vol: f64,
    g_rest: [[f64; 3]; 4],
    mu: f64,
    lam_nh: f64,
) -> (f64, [[f64; 3]; 4], [[[f64; 3]; 3]; 4], f64, [[f64; 3]; 4], [[f64; 3]; 3]) {
    let mut f = [[0.0; 3]; 3];
    for k in 0..4 {
        for r in 0..3 {
            for c in 0..3 {
                f[r][c] += x[k][r] * g_rest[k][c];
            }
        }
    }
    let j = m3_det(f);
    let cof = m3_cof(f);
    let i_c = f[0][0] * f[0][0]
        + f[0][1] * f[0][1]
        + f[0][2] * f[0][2]
        + f[1][0] * f[1][0]
        + f[1][1] * f[1][1]
        + f[1][2] * f[1][2]
        + f[2][0] * f[2][0]
        + f[2][1] * f[2][1]
        + f[2][2] * f[2][2];

    let jm1 = j - 1.0;
    let psi = 0.5 * mu * (i_c - 3.0) - mu * jm1 + 0.5 * lam_nh * jm1 * jm1;
    let energy = rest_vol * psi;

    let alpha = lam_nh * jm1 - mu;
    let mut p = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            p[r][c] = mu * f[r][c] + alpha * cof[r][c];
        }
    }

    let mut grad = [[0.0; 3]; 4];
    let mut w = [[0.0; 3]; 4];
    let mut h_diag = [[[0.0; 3]; 3]; 4];
    for k in 0..4 {
        grad[k] = vscale(m3_mv(p, g_rest[k]), rest_vol);
        let wk = m3_mv(cof, g_rest[k]);
        w[k] = wk;
        let g2 = vnorm2(g_rest[k]);
        for r in 0..3 {
            for c in 0..3 {
                let eye = if r == c { 1.0 } else { 0.0 };
                h_diag[k][r][c] = rest_vol * (mu * g2 * eye + lam_nh * wk[r] * wk[c]);
            }
        }
    }
    (energy, grad, h_diag, j, w, f)
}

#[inline]
fn eval_collider_sdf(c: &Collider, x: [f64; 3]) -> (f64, [f64; 3], [f64; 3]) {
    let r_world = vsub(x, c.pos);
    let v_surf = vadd(c.vel, vcross(c.angvel, r_world));
    let p_loc = qrot_inv(c.quat, r_world);

    let (phi, n_loc) = match c.kind {
        ColliderKind::Box => {
            let hx = 0.5 * c.dims[0].abs().max(1e-6);
            let hy = 0.5 * c.dims[1].abs().max(1e-6);
            let hz = 0.5 * c.dims[2].abs().max(1e-6);
            let qx = p_loc[0].abs() - hx;
            let qy = p_loc[1].abs() - hy;
            let qz = p_loc[2].abs() - hz;
            let ox = qx.max(0.0);
            let oy = qy.max(0.0);
            let oz = qz.max(0.0);
            let out_len = (ox * ox + oy * oy + oz * oz).sqrt();
            if out_len > 1e-12 {
                let n = [
                    p_loc[0].signum() * ox / out_len,
                    p_loc[1].signum() * oy / out_len,
                    p_loc[2].signum() * oz / out_len,
                ];
                (out_len, n)
            } else if qx >= qy && qx >= qz {
                let sx = if p_loc[0] >= 0.0 { 1.0 } else { -1.0 };
                (qx, [sx, 0.0, 0.0])
            } else if qy >= qz {
                let sy = if p_loc[1] >= 0.0 { 1.0 } else { -1.0 };
                (qy, [0.0, sy, 0.0])
            } else {
                let sz = if p_loc[2] >= 0.0 { 1.0 } else { -1.0 };
                (qz, [0.0, 0.0, sz])
            }
        }
        ColliderKind::Sphere => {
            let r = c.dims[0].abs().max(1e-6);
            let d = vnorm(p_loc);
            if d > 1e-12 { (d - r, vscale(p_loc, 1.0 / d)) } else { (-r, [0.0, 0.0, 1.0]) }
        }
        ColliderKind::Cylinder => {
            let r = c.dims[0].abs().max(1e-6);
            let h_half = 0.5 * c.dims[1].abs().max(1e-6);
            let ax = (c.dims[2].round() as i32).clamp(0, 2) as usize;
            let (u, v) = match ax {
                0 => (1, 2),
                1 => (2, 0),
                _ => (0, 1),
            };
            let pr = (p_loc[u] * p_loc[u] + p_loc[v] * p_loc[v]).sqrt();
            let dr = pr - r;
            let dz = p_loc[ax].abs() - h_half;
            if dr > 0.0 && dz > 0.0 {
                let d = (dr * dr + dz * dz).sqrt();
                let mut n = [0.0; 3];
                if pr > 1e-12 {
                    n[u] = (dr / d) * (p_loc[u] / pr);
                    n[v] = (dr / d) * (p_loc[v] / pr);
                }
                n[ax] = (dz / d) * if p_loc[ax] >= 0.0 { 1.0 } else { -1.0 };
                (d, n)
            } else if dr >= dz {
                let mut n = [0.0; 3];
                if pr > 1e-12 {
                    n[u] = p_loc[u] / pr;
                    n[v] = p_loc[v] / pr;
                } else {
                    n[u] = 1.0;
                }
                (dr, n)
            } else {
                let mut n = [0.0; 3];
                n[ax] = if p_loc[ax] >= 0.0 { 1.0 } else { -1.0 };
                (dz, n)
            }
        }
        ColliderKind::Capsule => {
            let r = c.dims[0].abs().max(1e-6);
            let h_half = 0.5 * c.dims[1].abs();
            let ax = (c.dims[2].round() as i32).clamp(0, 2) as usize;
            let mut closest = p_loc;
            closest[ax] = p_loc[ax].clamp(-h_half, h_half);
            let diff = vsub(p_loc, closest);
            let d = vnorm(diff);
            if d > 1e-12 {
                (d - r, vscale(diff, 1.0 / d))
            } else {
                let mut n = [0.0; 3];
                let u = (ax + 1) % 3;
                n[u] = 1.0;
                (-r, n)
            }
        }
    };

    (phi, qrot(c.quat, n_loc), v_surf)
}

#[inline]
fn eval_contact_vertex(
    x_i: [f64; 3],
    x_prev_i: [f64; 3],
    phi: f64,
    n: [f64; 3],
    v_surf: [f64; 3],
    margin: f64,
    k_c: f64,
    lambda_c: f64,
    mu_f: f64,
    h: f64,
    f_acc: &mut [f64; 3],
    h_acc: &mut [[f64; 3]; 3],
) -> Option<(f64, [f64; 3])> {
    let d_pen = margin - phi;
    let fn_mag = lambda_c + k_c * d_pen;
    if fn_mag <= 0.0 {
        return None;
    }
    let mut fc = vscale(n, fn_mag);
    for a in 0..3 {
        f_acc[a] += fn_mag * n[a];
        for b in 0..3 {
            h_acc[a][b] += k_c * n[a] * n[b];
        }
    }

    if mu_f > 0.0 {
        let du = vsub(vsub(x_i, x_prev_i), vscale(v_surf, h));
        let du_n = vdot(du, n);
        let u_t = vsub(du, vscale(n, du_n));
        let ut_norm = vnorm(u_t);
        let eps_u = (1.0e-3 * h).max(1e-9);
        let mut t_mat = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                t_mat[a][b] = (if a == b { 1.0 } else { 0.0 }) - n[a] * n[b];
            }
        }
        let f1_eff = if ut_norm < eps_u { 2.0 / eps_u - ut_norm / (eps_u * eps_u) } else { 1.0 / ut_norm };
        // Exact convex Majorization-Minimization (IRLS) SPD tangent majorizer (Chen et al. 2024):
        // full rank-2 tangent stiffness w_f * T guarantees monotone descent without sliding overshoot.
        let k_tan = mu_f * fn_mag * f1_eff;
        let ft = vscale(u_t, -k_tan);
        fc = vadd(fc, ft);
        for a in 0..3 {
            f_acc[a] += ft[a];
            for b in 0..3 {
                h_acc[a][b] += k_tan * t_mat[a][b];
            }
        }
    }

    Some((d_pen, fc))
}

#[inline]
fn closest_seg_seg(p1: [f64; 3], q1: [f64; 3], p2: [f64; 3], q2: [f64; 3]) -> (f64, f64) {
    let d1 = vsub(q1, p1);
    let d2 = vsub(q2, p2);
    let r = vsub(p1, p2);
    let a = vnorm2(d1);
    let e = vnorm2(d2);
    let f = vdot(d2, r);
    let eps = 1.0e-12;

    if a <= eps && e <= eps {
        return (0.0, 0.0);
    }
    if a <= eps {
        return (0.0, (f / e).clamp(0.0, 1.0));
    }
    let c = vdot(d1, r);
    if e <= eps {
        return ((-c / a).clamp(0.0, 1.0), 0.0);
    }

    let b = vdot(d1, d2);
    let denom = a * e - b * b;
    let mut s = if denom > 1.0e-8 * a * e {
        ((b * f - c * e) / denom).clamp(0.0, 1.0)
    } else {
        let s0 = (-c / a).clamp(0.0, 1.0);
        let s1 = ((b - c) / a).clamp(0.0, 1.0);
        0.5 * (s0 + s1)
    };

    let t_nom = b * s + f;
    let t = if t_nom < 0.0 {
        s = (-c / a).clamp(0.0, 1.0);
        0.0
    } else if t_nom > e {
        s = ((b - c) / a).clamp(0.0, 1.0);
        1.0
    } else {
        t_nom / e
    };

    (s, t)
}

#[inline]
fn seg_seg_distance(p1: [f64; 3], q1: [f64; 3], p2: [f64; 3], q2: [f64; 3]) -> f64 {
    let (s, t) = closest_seg_seg(p1, q1, p2, q2);
    let p = vadd(vscale(p1, 1.0 - s), vscale(q1, s));
    let q = vadd(vscale(p2, 1.0 - t), vscale(q2, t));
    vnorm(vsub(p, q))
}

#[inline]
fn spatial_hash_cell(ix: i32, iy: i32, iz: i32, mask: u32) -> usize {
    let h = (ix as u32).wrapping_mul(73_856_093)
        ^ (iy as u32).wrapping_mul(19_349_663)
        ^ (iz as u32).wrapping_mul(83_492_791);
    (h & mask) as usize
}

#[derive(Clone, Copy, Debug)]
enum SelfContactPair {
    VertexVertex { a: u32, b: u32, sc_mult: u32 },
    SegSeg { v: [u32; 4], sc_mult_packed: u32 },
}

struct SelfContactList {
    pairs: Vec<SelfContactPair>,
    v_off: Vec<u32>,
    v_list: Vec<u32>,
}

impl SelfContactList {
    fn empty(nv: usize) -> Self {
        Self { pairs: Vec::new(), v_off: vec![0; nv + 1], v_list: Vec::new() }
    }
}

#[inline]
fn eval_self_contact_vv(
    x_i: [f64; 3],
    x_j: [f64; 3],
    x_prev_i: [f64; 3],
    x_prev_j: [f64; 3],
    d_hat: f64,
    k_s: f64,
    mu_f: f64,
    h: f64,
    h_scale: f64,
    f_acc: &mut [f64; 3],
    h_acc: &mut [[f64; 3]; 3],
) -> f64 {
    let r = vsub(x_i, x_j);
    let dist = vnorm(r);
    let d_pen = d_hat - dist;
    if d_pen <= 0.0 {
        return 0.0;
    }
    let n = if dist > 1.0e-10 { vscale(r, 1.0 / dist) } else { [0.0, 0.0, 1.0] };

    let fn_mag = k_s * d_pen;
    for a in 0..3 {
        f_acc[a] += fn_mag * n[a];
        for b in 0..3 {
            h_acc[a][b] += h_scale * k_s * n[a] * n[b];
        }
    }

    if mu_f > 0.0 {
        let du = vsub(vsub(x_i, x_prev_i), vsub(x_j, x_prev_j));
        let du_n = vdot(du, n);
        let u_t = vsub(du, vscale(n, du_n));
        let ut_norm = vnorm(u_t);
        let eps_u = (1.0e-3 * h).max(1.0e-9);
        let f1_eff = if ut_norm < eps_u { 2.0 / eps_u - ut_norm / (eps_u * eps_u) } else { 1.0 / ut_norm };
        let w_f = mu_f * fn_mag * f1_eff;
        for a in 0..3 {
            f_acc[a] -= w_f * u_t[a];
            for b in 0..3 {
                let t_ab = (if a == b { 1.0 } else { 0.0 }) - n[a] * n[b];
                h_acc[a][b] += h_scale * w_f * t_ab;
            }
        }
    }
    d_pen
}

#[inline]
fn eval_self_contact_ss(
    x: [[f64; 3]; 4],
    x_prev: [[f64; 3]; 4],
    slot: usize,
    d_hat: f64,
    k_s: f64,
    mu_f: f64,
    h: f64,
    h_scale: f64,
    f_acc: &mut [f64; 3],
    h_acc: &mut [[f64; 3]; 3],
) -> f64 {
    let (s, t) = closest_seg_seg(x[0], x[1], x[2], x[3]);
    let p = vadd(vscale(x[0], 1.0 - s), vscale(x[1], s));
    let q = vadd(vscale(x[2], 1.0 - t), vscale(x[3], t));
    let r = vsub(p, q);
    let dist = vnorm(r);
    let d_pen = d_hat - dist;
    if d_pen <= 0.0 {
        return 0.0;
    }
    let n = if dist > 1.0e-10 {
        vscale(r, 1.0 / dist)
    } else {
        let cr = vcross(vsub(x[1], x[0]), vsub(x[3], x[2]));
        let cn = vnorm(cr);
        if cn > 1.0e-10 { vscale(cr, 1.0 / cn) } else { [0.0, 0.0, 1.0] }
    };

    let alphas = [1.0 - s, s, -(1.0 - t), -t];
    let alpha = alphas[slot];
    if alpha.abs() < 1.0e-12 {
        return d_pen;
    }
    let a2 = alpha * alpha;
    let fn_mag = k_s * d_pen;
    for a in 0..3 {
        f_acc[a] += fn_mag * alpha * n[a];
        for b in 0..3 {
            h_acc[a][b] += h_scale * k_s * a2 * n[a] * n[b];
        }
    }

    if mu_f > 0.0 {
        let mut du = [0.0; 3];
        for k in 0..4 {
            let dxk = vsub(x[k], x_prev[k]);
            du = vadd(du, vscale(dxk, alphas[k]));
        }
        let du_n = vdot(du, n);
        let u_t = vsub(du, vscale(n, du_n));
        let ut_norm = vnorm(u_t);
        let eps_u = (1.0e-3 * h).max(1.0e-9);
        let f1_eff = if ut_norm < eps_u { 2.0 / eps_u - ut_norm / (eps_u * eps_u) } else { 1.0 / ut_norm };
        let w_f = mu_f * fn_mag * f1_eff;
        for a in 0..3 {
            f_acc[a] -= w_f * alpha * u_t[a];
            for b in 0..3 {
                let t_ab = (if a == b { 1.0 } else { 0.0 }) - n[a] * n[b];
                h_acc[a][b] += h_scale * w_f * a2 * t_ab;
            }
        }
    }
    d_pen
}

struct VbdProblem {
    config: VbdConfig,
    rest_pos: Vec<[f64; 3]>,
    masses: Vec<f64>,
    pinned: Vec<bool>,
    edges: Vec<StretchEdge>,
    bends: Vec<DihedralBend>,
    tets: Vec<TetElement>,
    rods: Vec<RodBend>,
    mu: f64,
    lam_nh: f64,
    contact_margin: f64,
    k_pen_base: f64,
    k_pen_max: f64,
    v_to_edges: Vec<Vec<usize>>,
    v_to_bends: Vec<Vec<(usize, u8)>>,
    v_to_tets: Vec<Vec<(usize, u8)>>,
    v_to_rods: Vec<Vec<(usize, u8)>>,
    excl2_off: Vec<u32>,
    excl2_list: Vec<u32>,
    coloring: Coloring,
}

impl VbdProblem {
    fn from_config(cfg: &VbdConfig) -> Result<Self, String> {
        if !cfg.rho.is_finite() || cfg.rho <= 0.0 {
            return Err("density rho must be > 0".into());
        }
        if !cfg.young.is_finite() || cfg.young <= 0.0 {
            return Err("Young's modulus must be > 0".into());
        }
        if !cfg.nu.is_finite() || cfg.nu < 0.0 || cfg.nu >= 0.5 {
            return Err("Poisson's ratio nu must lie in [0, 0.5)".into());
        }
        if !cfg.bending.is_finite() || cfg.bending < 0.0 {
            return Err("bending stiffness must be >= 0".into());
        }
        if !cfg.damping.is_finite() || cfg.damping < 0.0 {
            return Err("damping must be >= 0".into());
        }
        if !cfg.friction.is_finite() || cfg.friction < 0.0 {
            return Err("friction must be >= 0".into());
        }
        if !cfg.contact_thickness.is_finite() || cfg.contact_thickness <= 0.0 {
            return Err("contact_thickness must be finite and > 0 m".into());
        }

        let mu = cfg.young / (2.0 * (1.0 + cfg.nu));
        let lam_lame = cfg.young * cfg.nu / ((1.0 + cfg.nu) * (1.0 - 2.0 * cfg.nu));
        let lam_nh = lam_lame + mu;

        let mut rest_pos: Vec<[f64; 3]> = Vec::new();
        let mut pinned: Vec<bool>;
        let mut edges: Vec<StretchEdge> = Vec::new();
        let mut bends: Vec<DihedralBend> = Vec::new();
        let mut tets: Vec<TetElement> = Vec::new();
        let mut rods: Vec<RodBend> = Vec::new();
        let mut masses: Vec<f64>;

        match cfg.kind {
            BodyKind::Cloth => {
                let nx = cfg.nx.max(1);
                let ny = cfg.ny.max(1);
                let lx = cfg.dims[0].abs().max(1e-4);
                let ly = cfg.dims[1].abs().max(1e-4);
                let th = cfg.dims[2].abs().max(1e-4);
                let nv = (nx + 1) * (ny + 1);
                masses = vec![0.0; nv];
                pinned = vec![false; nv];

                for j in 0..=ny {
                    let y = cfg.pos[1] - 0.5 * ly + (j as f64 / ny as f64) * ly;
                    for i in 0..=nx {
                        let x = cfg.pos[0] - 0.5 * lx + (i as f64 / nx as f64) * lx;
                        rest_pos.push([x, y, cfg.pos[2]]);
                    }
                }

                let idx = |i: usize, j: usize| -> u32 { (j * (nx + 1) + i) as u32 };
                match cfg.pin_mode {
                    PinMode::TwoCorners => {
                        pinned[idx(0, ny) as usize] = true;
                        pinned[idx(nx, ny) as usize] = true;
                    }
                    PinMode::TopEdge => {
                        for i in 0..=nx {
                            pinned[idx(i, ny) as usize] = true;
                        }
                    }
                    PinMode::StartEnd => {
                        for j in 0..=ny {
                            pinned[idx(0, j) as usize] = true;
                        }
                    }
                    PinMode::BothEnds => {
                        for j in 0..=ny {
                            pinned[idx(0, j) as usize] = true;
                            pinned[idx(nx, j) as usize] = true;
                        }
                    }
                    PinMode::None => {}
                }

                let mut tris: Vec<[u32; 3]> = Vec::with_capacity(2 * nx * ny);
                for j in 0..ny {
                    for i in 0..nx {
                        let p00 = idx(i, j);
                        let p10 = idx(i + 1, j);
                        let p01 = idx(i, j + 1);
                        let p11 = idx(i + 1, j + 1);
                        if (i + j) % 2 == 0 {
                            tris.push([p00, p10, p11]);
                            tris.push([p00, p11, p01]);
                        } else {
                            tris.push([p00, p10, p01]);
                            tris.push([p10, p11, p01]);
                        }
                    }
                }

                let mut edge_area: BTreeMap<(u32, u32), f64> = BTreeMap::new();
                let mut edge_tris: BTreeMap<(u32, u32), Vec<(u32, u32, u32)>> = BTreeMap::new();
                for [a, b, c] in tris {
                    let area = 0.5
                        * vnorm(vcross(
                            vsub(rest_pos[b as usize], rest_pos[a as usize]),
                            vsub(rest_pos[c as usize], rest_pos[a as usize]),
                        ));
                    let m_tri = cfg.rho * th * area;
                    masses[a as usize] += m_tri / 3.0;
                    masses[b as usize] += m_tri / 3.0;
                    masses[c as usize] += m_tri / 3.0;
                    for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                        let key = (u.min(v), u.max(v));
                        *edge_area.entry(key).or_insert(0.0) += area;
                        edge_tris.entry(key).or_default().push((u, v, opp));
                    }
                }

                for ((u, v), a_sum) in &edge_area {
                    let l0 = vnorm(vsub(rest_pos[*u as usize], rest_pos[*v as usize]));
                    let ks = cfg.young * th * (*a_sum) / (l0 * l0);
                    edges.push(StretchEdge { a: *u, b: *v, rest_len: l0, stiffness: ks });
                }

                if cfg.bending > 0.0 {
                    for (key, ts) in &edge_tris {
                        if ts.len() == 2 {
                            let (e_a, e_b, wing2) = ts[0];
                            let (_, _, wing3) = ts[1];
                            let e_len = vnorm(vsub(rest_pos[e_b as usize], rest_pos[e_a as usize]));
                            let a_sum = edge_area[key];
                            let kb = cfg.bending * (e_len * e_len) / a_sum.max(1e-12);
                            let (_, _, _, theta0, _) = eval_dihedral_bend(
                                rest_pos[e_a as usize],
                                rest_pos[e_b as usize],
                                rest_pos[wing2 as usize],
                                rest_pos[wing3 as usize],
                                0.0,
                                kb,
                            );
                            bends.push(DihedralBend {
                                v0: e_a,
                                v1: e_b,
                                v2: wing2,
                                v3: wing3,
                                rest_angle: theta0,
                                k_bend: kb,
                            });
                        }
                    }
                }
            }
            BodyKind::SoftTet => {
                let nx = cfg.nx.max(1);
                let ny = cfg.ny.max(1);
                let nz = cfg.nz.max(1);
                let lx = cfg.dims[0].abs().max(1e-4);
                let ly = cfg.dims[1].abs().max(1e-4);
                let lz = cfg.dims[2].abs().max(1e-4);
                let nv = (nx + 1) * (ny + 1) * (nz + 1);
                masses = vec![0.0; nv];
                pinned = vec![false; nv];

                for k in 0..=nz {
                    let z = cfg.pos[2] - 0.5 * lz + (k as f64 / nz as f64) * lz;
                    for j in 0..=ny {
                        let y = cfg.pos[1] - 0.5 * ly + (j as f64 / ny as f64) * ly;
                        for i in 0..=nx {
                            let x = cfg.pos[0] - 0.5 * lx + (i as f64 / nx as f64) * lx;
                            rest_pos.push([x, y, z]);
                        }
                    }
                }

                let idx = |i: usize, j: usize, k: usize| -> u32 { ((k * (ny + 1) + j) * (nx + 1) + i) as u32 };
                match cfg.pin_mode {
                    PinMode::TwoCorners => {
                        pinned[idx(0, ny, nz) as usize] = true;
                        pinned[idx(nx, ny, nz) as usize] = true;
                    }
                    PinMode::TopEdge => {
                        for j in 0..=ny {
                            for i in 0..=nx {
                                pinned[idx(i, j, nz) as usize] = true;
                            }
                        }
                    }
                    PinMode::StartEnd => {
                        for j in 0..=ny {
                            for k in 0..=nz {
                                pinned[idx(0, j, k) as usize] = true;
                            }
                        }
                    }
                    PinMode::BothEnds => {
                        for j in 0..=ny {
                            for k in 0..=nz {
                                pinned[idx(0, j, k) as usize] = true;
                                pinned[idx(nx, j, k) as usize] = true;
                            }
                        }
                    }
                    PinMode::None => {}
                }

                let tet_patterns: [[usize; 4]; 5] =
                    [[0, 1, 3, 5], [0, 3, 2, 6], [0, 5, 4, 6], [3, 5, 6, 7], [0, 3, 5, 6]];
                let tet_patterns_flip: [[usize; 4]; 5] =
                    [[1, 2, 0, 4], [1, 3, 2, 7], [1, 7, 4, 5], [2, 7, 6, 4], [1, 2, 4, 7]];

                for k in 0..nz {
                    for j in 0..ny {
                        for i in 0..nx {
                            let c = [
                                idx(i, j, k),
                                idx(i + 1, j, k),
                                idx(i, j + 1, k),
                                idx(i + 1, j + 1, k),
                                idx(i, j, k + 1),
                                idx(i + 1, j, k + 1),
                                idx(i, j + 1, k + 1),
                                idx(i + 1, j + 1, k + 1),
                            ];
                            let pats = if (i + j + k) % 2 == 0 { &tet_patterns } else { &tet_patterns_flip };
                            for p in pats {
                                let mut v = [c[p[0]], c[p[1]], c[p[2]], c[p[3]]];
                                let dm = m3_cols(
                                    vsub(rest_pos[v[0] as usize], rest_pos[v[3] as usize]),
                                    vsub(rest_pos[v[1] as usize], rest_pos[v[3] as usize]),
                                    vsub(rest_pos[v[2] as usize], rest_pos[v[3] as usize]),
                                );
                                let mut det = m3_det(dm);
                                if det < 0.0 {
                                    v.swap(0, 1);
                                    det = -det;
                                }
                                let dm_pos = m3_cols(
                                    vsub(rest_pos[v[0] as usize], rest_pos[v[3] as usize]),
                                    vsub(rest_pos[v[1] as usize], rest_pos[v[3] as usize]),
                                    vsub(rest_pos[v[2] as usize], rest_pos[v[3] as usize]),
                                );
                                let dm_inv = m3_inv(dm_pos)
                                    .ok_or_else(|| "degenerate tetrahedron in SoftTet grid".to_string())?;
                                let vol = det / 6.0;
                                let m_tet = cfg.rho * vol;
                                for &vi in &v {
                                    masses[vi as usize] += 0.25 * m_tet;
                                }
                                let g0 = [dm_inv[0][0], dm_inv[0][1], dm_inv[0][2]];
                                let g1 = [dm_inv[1][0], dm_inv[1][1], dm_inv[1][2]];
                                let g2 = [dm_inv[2][0], dm_inv[2][1], dm_inv[2][2]];
                                let g3 = [-(g0[0] + g1[0] + g2[0]), -(g0[1] + g1[1] + g2[1]), -(g0[2] + g1[2] + g2[2])];
                                tets.push(TetElement { v, rest_vol: vol, g: [g0, g1, g2, g3] });
                            }
                        }
                    }
                }
            }
            BodyKind::CableRod => {
                let n = cfg.nx.max(2);
                let lx = cfg.dims[0].abs().max(1e-4);
                let radius = cfg.dims[1].abs().max(1e-4);
                let area = std::f64::consts::PI * radius * radius;
                let axis = if cfg.dims[2] >= 1.5 {
                    2usize
                } else if cfg.dims[2] >= 0.5 {
                    1usize
                } else {
                    0usize
                };
                let nv = n + 1;
                masses = vec![0.0; nv];
                pinned = vec![false; nv];

                for i in 0..=n {
                    let s = i as f64 / n as f64;
                    let pt = match axis {
                        0 => [cfg.pos[0] + s * lx, cfg.pos[1], cfg.pos[2]],
                        1 => [cfg.pos[0], cfg.pos[1] + s * lx, cfg.pos[2]],
                        _ => {
                            let eps_xy = 0.05 * radius;
                            let ang = 2.0 * std::f64::consts::PI * s;
                            [
                                cfg.pos[0] + eps_xy * ang.sin(),
                                cfg.pos[1] + eps_xy * (1.0 - ang.cos()),
                                cfg.pos[2] + s * lx,
                            ]
                        }
                    };
                    rest_pos.push(pt);
                }
                match cfg.pin_mode {
                    PinMode::StartEnd => {
                        pinned[0] = true;
                    }
                    PinMode::BothEnds | PinMode::TwoCorners | PinMode::TopEdge => {
                        pinned[0] = true;
                        pinned[n] = true;
                    }
                    PinMode::None => {}
                }

                for i in 0..n {
                    let a = i as u32;
                    let b = (i + 1) as u32;
                    let l0 = vnorm(vsub(rest_pos[b as usize], rest_pos[a as usize]));
                    let m_seg = cfg.rho * area * l0;
                    masses[a as usize] += 0.5 * m_seg;
                    masses[b as usize] += 0.5 * m_seg;
                    edges.push(StretchEdge { a, b, rest_len: l0, stiffness: cfg.young * area / l0 });
                }

                if cfg.bending > 0.0 && n >= 2 {
                    for i in 1..n {
                        let l_avg = 0.5 * (edges[i - 1].rest_len + edges[i].rest_len);
                        rods.push(RodBend {
                            v: [(i - 1) as u32, i as u32, (i + 1) as u32],
                            k_bend: cfg.bending / l_avg.max(1e-12),
                        });
                    }
                }
            }
        }

        let nv = rest_pos.len();
        let avg_mass = masses.iter().sum::<f64>() / (nv.max(1) as f64);
        for m in &mut masses {
            *m = (*m).max(1.0e-4 * avg_mass.max(1e-6));
        }

        let mut elem_slices: Vec<[u32; 4]> = Vec::new();
        let mut elem_lens: Vec<usize> = Vec::new();
        for e in &edges {
            elem_slices.push([e.a, e.b, 0, 0]);
            elem_lens.push(2);
        }
        for b in &bends {
            elem_slices.push([b.v0, b.v1, b.v2, b.v3]);
            elem_lens.push(4);
        }
        for t in &tets {
            elem_slices.push(t.v);
            elem_lens.push(4);
        }
        for r in &rods {
            elem_slices.push([r.v[0], r.v[1], r.v[2], 0]);
            elem_lens.push(3);
        }
        let elem_refs: Vec<&[u32]> = elem_slices.iter().zip(elem_lens.iter()).map(|(arr, &len)| &arr[..len]).collect();
        let coloring = build_coloring(nv, &elem_refs);

        let mut v_to_edges = vec![Vec::new(); nv];
        for (ei, e) in edges.iter().enumerate() {
            v_to_edges[e.a as usize].push(ei);
            v_to_edges[e.b as usize].push(ei);
        }
        let mut v_to_bends = vec![Vec::new(); nv];
        for (bi, b) in bends.iter().enumerate() {
            for (slot, &vi) in [b.v0, b.v1, b.v2, b.v3].iter().enumerate() {
                v_to_bends[vi as usize].push((bi, slot as u8));
            }
        }
        let mut v_to_tets = vec![Vec::new(); nv];
        for (ti, t) in tets.iter().enumerate() {
            for (slot, &vi) in t.v.iter().enumerate() {
                v_to_tets[vi as usize].push((ti, slot as u8));
            }
        }
        let mut v_to_rods = vec![Vec::new(); nv];
        for (ri, r) in rods.iter().enumerate() {
            for (slot, &vi) in r.v.iter().enumerate() {
                v_to_rods[vi as usize].push((ri, slot as u8));
            }
        }

        let char_len = match cfg.kind {
            BodyKind::Cloth => (cfg.dims[0] / cfg.nx.max(1) as f64).min(cfg.dims[1] / cfg.ny.max(1) as f64),
            BodyKind::SoftTet => (cfg.dims[0] / cfg.nx.max(1) as f64)
                .min(cfg.dims[1] / cfg.ny.max(1) as f64)
                .min(cfg.dims[2] / cfg.nz.max(1) as f64),
            BodyKind::CableRod => cfg.dims[0] / cfg.nx.max(2) as f64,
        }
        .max(1e-4);

        let contact_margin = match cfg.kind {
            BodyKind::Cloth => (0.5 * cfg.dims[2].abs().max(cfg.contact_thickness.abs())).clamp(1e-4, 0.25 * char_len),
            BodyKind::CableRod => cfg.dims[1].abs().clamp(1e-4, 0.25 * char_len),
            BodyKind::SoftTet => 0.0,
        };
        let total_mass = masses.iter().sum::<f64>();
        let k_pen_base = (total_mass * 2.0e3 / (nv.max(1) as f64)).max(cfg.young * char_len * 0.05);
        let k_pen_max = k_pen_base * 1.0e3;

        let mut adj1: Vec<Vec<u32>> = (0..nv).map(|i| vec![i as u32]).collect();
        for e in &edges {
            adj1[e.a as usize].push(e.b);
            adj1[e.b as usize].push(e.a);
        }
        for t in &tets {
            for a in 0..4 {
                for b in (a + 1)..4 {
                    let u = t.v[a];
                    let v = t.v[b];
                    adj1[u as usize].push(v);
                    adj1[v as usize].push(u);
                }
            }
        }
        for list in &mut adj1 {
            list.sort_unstable();
            list.dedup();
        }
        let mut adj2: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for i in 0..nv {
            let mut s = adj1[i].clone();
            for &nb in &adj1[i] {
                s.extend_from_slice(&adj1[nb as usize]);
            }
            s.sort_unstable();
            s.dedup();
            adj2[i] = s;
        }
        let pack_csr = |lists: &[Vec<u32>]| -> (Vec<u32>, Vec<u32>) {
            let mut off = Vec::with_capacity(nv + 1);
            let mut flat = Vec::new();
            off.push(0);
            for l in lists {
                flat.extend_from_slice(l);
                off.push(flat.len() as u32);
            }
            (off, flat)
        };
        let (excl2_off, excl2_list) = pack_csr(&adj2);

        Ok(Self {
            config: cfg.clone(),
            rest_pos,
            masses,
            pinned,
            edges,
            bends,
            tets,
            rods,
            mu,
            lam_nh,
            contact_margin,
            k_pen_base,
            k_pen_max,
            v_to_edges,
            v_to_bends,
            v_to_tets,
            v_to_rods,
            excl2_off,
            excl2_list,
            coloring,
        })
    }

    #[inline]
    fn within_2hop(&self, u: u32, v: u32) -> bool {
        let a = self.excl2_off[u as usize] as usize;
        let b = self.excl2_off[u as usize + 1] as usize;
        self.excl2_list[a..b].binary_search(&v).is_ok()
    }
}

#[derive(Default)]
struct SelfContactScratch {
    cell_entries: Vec<(u32, u32)>,
    seg_bounds: Vec<([i32; 3], [i32; 3])>,
    v_cells: Vec<[i32; 3]>,
    counts: Vec<u32>,
    off: Vec<u32>,
    cursor: Vec<u32>,
    bucket_items: Vec<u32>,
    cand: Vec<(u32, u32)>,
    v_counts: Vec<u32>,
    v_cursor: Vec<u32>,
}

fn build_self_contacts_into(
    problem: &VbdProblem,
    pos: &[[f64; 3]],
    scratch: &mut SelfContactScratch,
    out: &mut SelfContactList,
) {
    let nv = problem.rest_pos.len();
    out.pairs.clear();
    out.v_list.clear();
    if !problem.config.self_collision || nv < 2 {
        out.v_off.resize(nv + 1, 0);
        out.v_off.fill(0);
        return;
    }

    let d_hat = problem.config.contact_thickness.max(1e-4);
    let cell_size = 2.0 * d_hat;
    let inv_cell = 1.0 / cell_size;
    let d_detect = 2.0 * d_hat;
    let d_detect2 = d_detect * d_detect;
    let rest_clear = 1.05 * d_hat;

    if problem.config.kind == BodyKind::CableRod && !problem.edges.is_empty() {
        let ne = problem.edges.len();
        let table_size = (4 * ne).next_power_of_two().max(256);
        let mask = (table_size - 1) as u32;
        let pad = 0.5 * d_detect;
        scratch.cell_entries.clear();
        scratch.seg_bounds.clear();
        if scratch.seg_bounds.capacity() < ne {
            scratch.seg_bounds.reserve(ne - scratch.seg_bounds.capacity());
        }

        for (eid, e) in problem.edges.iter().enumerate() {
            let xa = pos[e.a as usize];
            let xb = pos[e.b as usize];
            if !xa.iter().chain(xb.iter()).all(|v| v.is_finite()) {
                scratch.seg_bounds.push(([0; 3], [-1; 3]));
                continue;
            }
            let lo = [
                ((xa[0].min(xb[0]) - pad) * inv_cell).floor() as i32,
                ((xa[1].min(xb[1]) - pad) * inv_cell).floor() as i32,
                ((xa[2].min(xb[2]) - pad) * inv_cell).floor() as i32,
            ];
            let hi = [
                ((xa[0].max(xb[0]) + pad) * inv_cell).floor() as i32,
                ((xa[1].max(xb[1]) + pad) * inv_cell).floor() as i32,
                ((xa[2].max(xb[2]) + pad) * inv_cell).floor() as i32,
            ];
            scratch.seg_bounds.push((lo, hi));

            let span_x = (hi[0] as i64 - lo[0] as i64 + 1).max(1);
            let span_y = (hi[1] as i64 - lo[1] as i64 + 1).max(1);
            let span_z = (hi[2] as i64 - lo[2] as i64 + 1).max(1);
            let aabb_cells = span_x.saturating_mul(span_y).saturating_mul(span_z);
            if aabb_cells <= 64 {
                for iz in lo[2]..=hi[2] {
                    for iy in lo[1]..=hi[1] {
                        for ix in lo[0]..=hi[0] {
                            scratch.cell_entries.push((spatial_hash_cell(ix, iy, iz, mask) as u32, eid as u32));
                        }
                    }
                }
            } else {
                let seg_d = vsub(xb, xa);
                let seg_len = vnorm(seg_d);
                let n_steps = ((seg_len * 2.0 * inv_cell).ceil() as usize).clamp(1, 2048);
                let pad_step = (pad + 0.5 * (seg_len / (n_steps as f64))).min(4.0 * cell_size);
                let mut has_prev = false;
                let mut p_lo = [0i32; 3];
                let mut p_hi = [-1i32; 3];
                for k in 0..=n_steps {
                    let t = (k as f64) / (n_steps as f64);
                    let p = vadd(xa, vscale(seg_d, t));
                    let slo = [
                        ((p[0] - pad_step) * inv_cell).floor() as i32,
                        ((p[1] - pad_step) * inv_cell).floor() as i32,
                        ((p[2] - pad_step) * inv_cell).floor() as i32,
                    ];
                    let shi = [
                        ((p[0] + pad_step) * inv_cell).floor() as i32,
                        ((p[1] + pad_step) * inv_cell).floor() as i32,
                        ((p[2] + pad_step) * inv_cell).floor() as i32,
                    ];
                    for iz in slo[2]..=shi[2] {
                        for iy in slo[1]..=shi[1] {
                            for ix in slo[0]..=shi[0] {
                                if has_prev
                                    && ix >= p_lo[0]
                                    && ix <= p_hi[0]
                                    && iy >= p_lo[1]
                                    && iy <= p_hi[1]
                                    && iz >= p_lo[2]
                                    && iz <= p_hi[2]
                                {
                                    continue;
                                }
                                scratch.cell_entries.push((spatial_hash_cell(ix, iy, iz, mask) as u32, eid as u32));
                            }
                        }
                    }
                    p_lo = slo;
                    p_hi = shi;
                    has_prev = true;
                }
            }
        }

        scratch.counts.clear();
        scratch.counts.resize(table_size, 0);
        for &(b, _) in &scratch.cell_entries {
            scratch.counts[b as usize] += 1;
        }
        scratch.off.clear();
        scratch.off.resize(table_size + 1, 0);
        for i in 0..table_size {
            scratch.off[i + 1] = scratch.off[i] + scratch.counts[i];
        }
        scratch.cursor.clear();
        scratch.cursor.extend_from_slice(&scratch.off[..table_size]);
        scratch.bucket_items.resize(scratch.cell_entries.len(), 0);
        for &(b, eid) in &scratch.cell_entries {
            let p = scratch.cursor[b as usize] as usize;
            scratch.bucket_items[p] = eid;
            scratch.cursor[b as usize] += 1;
        }

        scratch.cand.clear();
        for b in 0..table_size {
            let s0 = scratch.off[b] as usize;
            let s1 = scratch.off[b + 1] as usize;
            if s1 - s0 < 2 {
                continue;
            }
            for idx1 in s0..s1 {
                let e1 = scratch.bucket_items[idx1];
                for idx2 in (idx1 + 1)..s1 {
                    let e2 = scratch.bucket_items[idx2];
                    if e1 == e2 {
                        continue;
                    }
                    let (lo_e, hi_e) = if e1 < e2 { (e1, e2) } else { (e2, e1) };
                    let (a_lo, a_hi) = scratch.seg_bounds[lo_e as usize];
                    let (b_lo, b_hi) = scratch.seg_bounds[hi_e as usize];
                    if a_hi[0] < b_lo[0]
                        || b_hi[0] < a_lo[0]
                        || a_hi[1] < b_lo[1]
                        || b_hi[1] < a_lo[1]
                        || a_hi[2] < b_lo[2]
                        || b_hi[2] < a_lo[2]
                    {
                        continue;
                    }
                    scratch.cand.push((lo_e, hi_e));
                }
            }
        }
        scratch.cand.sort_unstable();
        scratch.cand.dedup();

        for &(e1, e2) in &scratch.cand {
            let s1 = &problem.edges[e1 as usize];
            let s2 = &problem.edges[e2 as usize];
            if s1.a == s2.a || s1.a == s2.b || s1.b == s2.a || s1.b == s2.b {
                continue;
            }
            let dist = seg_seg_distance(pos[s1.a as usize], pos[s1.b as usize], pos[s2.a as usize], pos[s2.b as usize]);
            if dist >= d_detect {
                continue;
            }
            let endpoints_2hop = problem.within_2hop(s1.a, s2.a)
                || problem.within_2hop(s1.a, s2.b)
                || problem.within_2hop(s1.b, s2.a)
                || problem.within_2hop(s1.b, s2.b);
            if endpoints_2hop {
                let d_rest = seg_seg_distance(
                    problem.rest_pos[s1.a as usize],
                    problem.rest_pos[s1.b as usize],
                    problem.rest_pos[s2.a as usize],
                    problem.rest_pos[s2.b as usize],
                );
                if d_rest < rest_clear {
                    continue;
                }
            }
            let vs = [s1.a, s1.b, s2.a, s2.b];
            let cols = [
                problem.coloring.vert_color[vs[0] as usize],
                problem.coloring.vert_color[vs[1] as usize],
                problem.coloring.vert_color[vs[2] as usize],
                problem.coloring.vert_color[vs[3] as usize],
            ];
            let mut sc_mult_packed = 0u32;
            for slot in 0..4 {
                let mut cnt = 0u32;
                for &c in &cols {
                    if c == cols[slot] {
                        cnt += 1;
                    }
                }
                sc_mult_packed |= cnt.clamp(1, 4) << (slot * 4);
            }
            out.pairs.push(SelfContactPair::SegSeg { v: vs, sc_mult_packed });
        }
    } else {
        let table_size = (4 * nv).next_power_of_two().max(64);
        let mask = (table_size - 1) as u32;
        scratch.v_cells.clear();
        if scratch.v_cells.capacity() < nv {
            scratch.v_cells.reserve(nv - scratch.v_cells.capacity());
        }
        scratch.counts.clear();
        scratch.counts.resize(table_size, 0);
        for p in pos {
            let c =
                [(p[0] * inv_cell).floor() as i32, (p[1] * inv_cell).floor() as i32, (p[2] * inv_cell).floor() as i32];
            let b = spatial_hash_cell(c[0], c[1], c[2], mask);
            scratch.counts[b] += 1;
            scratch.v_cells.push(c);
        }
        scratch.off.clear();
        scratch.off.resize(table_size + 1, 0);
        for i in 0..table_size {
            scratch.off[i + 1] = scratch.off[i] + scratch.counts[i];
        }
        scratch.cursor.clear();
        scratch.cursor.extend_from_slice(&scratch.off[..table_size]);
        scratch.bucket_items.resize(nv, 0);
        for (vi, c) in scratch.v_cells.iter().enumerate() {
            let b = spatial_hash_cell(c[0], c[1], c[2], mask);
            let p = scratch.cursor[b] as usize;
            scratch.bucket_items[p] = vi as u32;
            scratch.cursor[b] += 1;
        }

        scratch.cand.clear();
        for i in 0..nv {
            let ci = scratch.v_cells[i];
            let xi = pos[i];
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let b = spatial_hash_cell(ci[0] + dx, ci[1] + dy, ci[2] + dz, mask);
                        let s0 = scratch.off[b] as usize;
                        let s1 = scratch.off[b + 1] as usize;
                        for &j_u32 in &scratch.bucket_items[s0..s1] {
                            let j = j_u32 as usize;
                            if j <= i {
                                continue;
                            }
                            let cj = scratch.v_cells[j];
                            if (cj[0] - ci[0]).abs() > 1 || (cj[1] - ci[1]).abs() > 1 || (cj[2] - ci[2]).abs() > 1 {
                                continue;
                            }
                            if vnorm2(vsub(xi, pos[j])) < d_detect2 && !problem.within_2hop(i as u32, j_u32) {
                                scratch.cand.push((i as u32, j_u32));
                            }
                        }
                    }
                }
            }
        }
        scratch.cand.sort_unstable();
        scratch.cand.dedup();
        for &(a, b) in &scratch.cand {
            let sc_mult = if problem.coloring.vert_color[a as usize] == problem.coloring.vert_color[b as usize] {
                2u32
            } else {
                1u32
            };
            out.pairs.push(SelfContactPair::VertexVertex { a, b, sc_mult });
        }
    }

    scratch.v_counts.clear();
    scratch.v_counts.resize(nv, 0);
    let mut total_entries = 0usize;
    for p in &out.pairs {
        match *p {
            SelfContactPair::VertexVertex { a, b, .. } => {
                scratch.v_counts[a as usize] += 1;
                scratch.v_counts[b as usize] += 1;
                total_entries += 2;
            }
            SelfContactPair::SegSeg { v, .. } => {
                for &vi in &v {
                    scratch.v_counts[vi as usize] += 1;
                }
                total_entries += 4;
            }
        }
    }
    out.v_off.resize(nv + 1, 0);
    out.v_off[0] = 0;
    for i in 0..nv {
        out.v_off[i + 1] = out.v_off[i] + scratch.v_counts[i];
    }
    scratch.v_cursor.clear();
    scratch.v_cursor.extend_from_slice(&out.v_off[..nv]);
    out.v_list.resize(total_entries, 0);
    for (pid, p) in out.pairs.iter().enumerate() {
        let pid_u = pid as u32;
        match *p {
            SelfContactPair::VertexVertex { a, b, .. } => {
                let pa = scratch.v_cursor[a as usize] as usize;
                out.v_list[pa] = pid_u << 3;
                scratch.v_cursor[a as usize] += 1;
                let pb = scratch.v_cursor[b as usize] as usize;
                out.v_list[pb] = (pid_u << 3) | 1;
                scratch.v_cursor[b as usize] += 1;
            }
            SelfContactPair::SegSeg { v, .. } => {
                for (slot, &vi) in v.iter().enumerate() {
                    let pos_idx = scratch.v_cursor[vi as usize] as usize;
                    out.v_list[pos_idx] = (pid_u << 3) | (1 << 2) | (slot as u32);
                    scratch.v_cursor[vi as usize] += 1;
                }
            }
        }
    }
}

const MAX_TET_CACHE: usize = 24;

#[inline]
fn apply_tet_barrier(wk: [f64; 3], j_cur: f64, dx: [f64; 3], alpha: f64) -> f64 {
    let dj = vdot(wk, dx);
    if dj < -1.0e-18 {
        if j_cur <= 0.0 {
            return 0.0;
        }
        let j_target = (0.02_f64).min(0.5 * j_cur);
        if j_cur + dj < j_target {
            let a = (0.9 * (j_cur - j_target) / (-dj)).clamp(0.0, 1.0);
            return alpha.min(a);
        }
    }
    alpha
}

fn eval_and_solve_vertex(
    prob: &VbdProblem,
    pos_slice: &[[f64; 3]],
    pos_prev: &[[f64; 3]],
    y_slice: &[[f64; 3]],
    floor_k_slice: &[f64],
    floor_lam_slice: &[f64],
    self_k_slice: &[f64],
    col_k_slice: &[f64],
    col_lam_slice: &[f64],
    cprev_slice: &[[[f64; 3]; 3]],
    sub_cols: &[Collider],
    sc_ref: &SelfContactList,
    i: usize,
    h: f64,
    h2_inv: f64,
    kd: f64,
    floor_z: f64,
    mu_f_floor: f64,
    margin: f64,
    self_col: bool,
    d_hat: f64,
) -> [f64; 3] {
    let nv = prob.rest_pos.len();
    let mi = prob.masses[i];
    let xi = pos_slice[i];
    let yi = y_slice[i];

    let mut f = vscale(vsub(yi, xi), mi * h2_inv);
    let mut h_mat = [[mi * h2_inv, 0.0, 0.0], [0.0, mi * h2_inv, 0.0], [0.0, 0.0, mi * h2_inv]];

    for &ei in &prob.v_to_edges[i] {
        let e = &prob.edges[ei];
        let other = if e.a as usize == i { e.b as usize } else { e.a as usize };
        let x_other = pos_slice[other];
        let (_, grad, h_e) = eval_stretch_spring(xi, x_other, e.rest_len, e.stiffness);
        for r in 0..3 {
            f[r] -= grad[r];
            for c in 0..3 {
                h_mat[r][c] += h_e[r][c];
            }
        }
        if kd > 0.0 {
            let dv = vsub(vsub(xi, pos_prev[i]), vsub(x_other, pos_prev[other]));
            let dh = kd / h;
            let fd = vscale(m3_mv(h_e, dv), dh);
            f = vsub(f, fd);
            for r in 0..3 {
                for c in 0..3 {
                    h_mat[r][c] += dh * h_e[r][c];
                }
            }
        }
    }

    for &(bi, slot) in &prob.v_to_bends[i] {
        let b = &prob.bends[bi];
        if b.k_bend <= 0.0 {
            continue;
        }
        let x0 = pos_slice[b.v0 as usize];
        let x1 = pos_slice[b.v1 as usize];
        let x2 = pos_slice[b.v2 as usize];
        let x3 = pos_slice[b.v3 as usize];
        let (_, grad, h_e, _, u) = eval_dihedral_bend(x0, x1, x2, x3, b.rest_angle, b.k_bend);
        let s = slot as usize;
        for r in 0..3 {
            f[r] -= grad[s][r];
            for c in 0..3 {
                h_mat[r][c] += h_e[s][r][c];
            }
        }
        if kd > 0.0 {
            let mut dtheta_dt = 0.0;
            let verts = [b.v0, b.v1, b.v2, b.v3];
            for k in 0..4 {
                let vk = verts[k] as usize;
                dtheta_dt += vdot(u[k], vsub(pos_slice[vk], pos_prev[vk])) / h;
            }
            let fd = b.k_bend * kd * dtheta_dt;
            for r in 0..3 {
                f[r] -= fd * u[s][r];
                for c in 0..3 {
                    h_mat[r][c] += (kd / h) * h_e[s][r][c];
                }
            }
        }
    }

    let mut tet_cache = [([0.0_f64; 3], 0.0_f64); MAX_TET_CACHE];
    let mut tet_count = 0usize;
    for &(ti, slot) in &prob.v_to_tets[i] {
        let t = &prob.tets[ti];
        let x = [
            pos_slice[t.v[0] as usize],
            pos_slice[t.v[1] as usize],
            pos_slice[t.v[2] as usize],
            pos_slice[t.v[3] as usize],
        ];
        let (_, grad, h_e, j_det, w_vecs, f_def) = eval_tet_neohookean(x, t.rest_vol, t.g, prob.mu, prob.lam_nh);
        let s = slot as usize;
        if tet_count < MAX_TET_CACHE {
            tet_cache[tet_count] = (w_vecs[s], j_det);
        }
        tet_count += 1;
        for r in 0..3 {
            f[r] -= grad[s][r];
            for c in 0..3 {
                h_mat[r][c] += h_e[s][r][c];
            }
        }
        if kd > 0.0 {
            let c_cur = m3_t_m(f_def, f_def);
            let cp = cprev_slice[ti];
            let mut de = [[0.0; 3]; 3];
            let mut tr_de = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    de[a][b] = 0.5 * (c_cur[a][b] - cp[a][b]);
                }
                tr_de += de[a][a];
            }
            let mut s0 = [[0.0; 3]; 3];
            for a in 0..3 {
                for b in 0..3 {
                    let eye = if a == b { prob.lam_nh * tr_de } else { 0.0 };
                    s0[a][b] = 2.0 * prob.mu * de[a][b] + eye;
                }
            }
            let pd = m3_mm(f_def, s0);
            let dh_v = t.rest_vol * kd / h;
            f = vsub(f, vscale(m3_mv(pd, t.g[s]), dh_v));

            let fg = m3_mv(f_def, t.g[s]);
            let g2 = vnorm2(t.g[s]);
            let fft = m3_m_mt(f_def);
            let s0g = vdot(t.g[s], m3_mv(s0, t.g[s])).max(0.0);
            for r in 0..3 {
                for c in 0..3 {
                    let eye = if r == c { s0g } else { 0.0 };
                    h_mat[r][c] += dh_v * (prob.mu * g2 * fft[r][c] + (prob.mu + prob.lam_nh) * fg[r] * fg[c] + eye);
                }
            }
        }
    }

    for &(ri, slot) in &prob.v_to_rods[i] {
        let rd = &prob.rods[ri];
        if rd.k_bend <= 0.0 {
            continue;
        }
        let (_, grad, h_e, j_mats) = eval_rod_bend(
            pos_slice[rd.v[0] as usize],
            pos_slice[rd.v[1] as usize],
            pos_slice[rd.v[2] as usize],
            rd.k_bend,
        );
        let s = slot as usize;
        for r in 0..3 {
            f[r] -= grad[s][r];
            for c in 0..3 {
                h_mat[r][c] += h_e[s][r][c];
            }
        }
        if kd > 0.0 {
            let mut ddot = [0.0; 3];
            for k in 0..3 {
                let vk = rd.v[k] as usize;
                let v_k = vscale(vsub(pos_slice[vk], pos_prev[vk]), 1.0 / h);
                let contrib = m3_mv(j_mats[k], v_k);
                ddot = vadd(ddot, contrib);
            }
            let jt = &j_mats[s];
            for r in 0..3 {
                let f_damp_r = kd * rd.k_bend * (jt[0][r] * ddot[0] + jt[1][r] * ddot[1] + jt[2][r] * ddot[2]);
                f[r] -= f_damp_r;
                for c in 0..3 {
                    h_mat[r][c] += (kd / h) * h_e[s][r][c];
                }
            }
        }
    }

    if floor_z.is_finite() {
        let phi = xi[2] - floor_z;
        let _ = eval_contact_vertex(
            xi,
            pos_prev[i],
            phi,
            [0.0, 0.0, 1.0],
            [0.0; 3],
            margin,
            floor_k_slice[i],
            floor_lam_slice[i],
            mu_f_floor,
            h,
            &mut f,
            &mut h_mat,
        );
    }
    for (cid, col) in sub_cols.iter().enumerate() {
        let (phi, n, v_surf) = eval_collider_sdf(col, xi);
        let mu_eff = 0.5 * (mu_f_floor + col.friction.max(0.0));
        let slot_idx = cid * nv + i;
        let _ = eval_contact_vertex(
            xi,
            pos_prev[i],
            phi,
            n,
            v_surf,
            margin,
            col_k_slice[slot_idx],
            col_lam_slice[slot_idx],
            mu_eff,
            h,
            &mut f,
            &mut h_mat,
        );
    }

    if self_col && !sc_ref.pairs.is_empty() {
        let sc0 = sc_ref.v_off[i] as usize;
        let sc1 = sc_ref.v_off[i + 1] as usize;
        for &packed in &sc_ref.v_list[sc0..sc1] {
            let pid = (packed >> 3) as usize;
            let slot = (packed & 3) as usize;
            match sc_ref.pairs[pid] {
                SelfContactPair::VertexVertex { a, b, sc_mult } => {
                    let other = if slot == 0 { b } else { a } as usize;
                    let k_s = self_k_slice[i].max(self_k_slice[other]);
                    let _ = eval_self_contact_vv(
                        xi,
                        pos_slice[other],
                        pos_prev[i],
                        pos_prev[other],
                        d_hat,
                        k_s,
                        mu_f_floor,
                        h,
                        sc_mult as f64,
                        &mut f,
                        &mut h_mat,
                    );
                }
                SelfContactPair::SegSeg { v, sc_mult_packed } => {
                    let xs = [
                        pos_slice[v[0] as usize],
                        pos_slice[v[1] as usize],
                        pos_slice[v[2] as usize],
                        pos_slice[v[3] as usize],
                    ];
                    let xps = [
                        pos_prev[v[0] as usize],
                        pos_prev[v[1] as usize],
                        pos_prev[v[2] as usize],
                        pos_prev[v[3] as usize],
                    ];
                    let k_s = self_k_slice[v[0] as usize]
                        .max(self_k_slice[v[1] as usize])
                        .max(self_k_slice[v[2] as usize])
                        .max(self_k_slice[v[3] as usize]);
                    let h_scale = ((sc_mult_packed >> (slot * 4)) & 0xf).max(1) as f64;
                    let _ = eval_self_contact_ss(xs, xps, slot, d_hat, k_s, mu_f_floor, h, h_scale, &mut f, &mut h_mat);
                }
            }
        }
    }

    let dx = solve_3x3_ldlt(h_mat, f);
    if tet_count == 0 {
        return dx;
    }
    let mut alpha = 1.0_f64;
    if tet_count <= MAX_TET_CACHE {
        for &(wk, j_cur) in &tet_cache[..tet_count] {
            alpha = apply_tet_barrier(wk, j_cur, dx, alpha);
        }
    } else {
        for &(ti, slot) in &prob.v_to_tets[i] {
            let t = &prob.tets[ti];
            let mut f_mat = [[0.0; 3]; 3];
            for k in 0..4 {
                let xk = pos_slice[t.v[k] as usize];
                for r in 0..3 {
                    for c in 0..3 {
                        f_mat[r][c] += xk[r] * t.g[k][c];
                    }
                }
            }
            let j_cur = m3_det(f_mat);
            let cof = m3_cof(f_mat);
            let wk = m3_mv(cof, t.g[slot as usize]);
            alpha = apply_tet_barrier(wk, j_cur, dx, alpha);
        }
    }
    vscale(dx, alpha)
}

/// Multi-core `rayon` CPU Unified VBD / AVBD solver instance with per-collider
/// Augmented-Lagrangian dual variables and spatial-hash self-collision.
pub struct CpuVbdSolver {
    problem: VbdProblem,
    pos: Vec<[f64; 3]>,
    pos_prev: Vec<[f64; 3]>,
    vel: Vec<[f64; 3]>,
    accel_prev: Vec<[f64; 3]>,
    y_target: Vec<[f64; 3]>,
    floor_k_pen: Vec<f64>,
    floor_lambda: Vec<f64>,
    self_k_pen: Vec<f64>,
    col_ids: Vec<i32>,
    col_k_pen: Vec<f64>,
    col_lambda: Vec<f64>,
    c_prev: Vec<[[f64; 3]; 3]>,
    updates: Vec<[f64; 3]>,
    sc_scratch: SelfContactScratch,
    sc_list: SelfContactList,
    max_self_pen: Vec<f64>,
    sub_cols: Vec<Collider>,
    base_mu: f64,
    base_lam_nh: f64,
    base_edge_k: Vec<f64>,
    base_bend_k: Vec<f64>,
    base_rod_k: Vec<f64>,
    stiffness_scale: f64,
    last_diss_power: f64,
}

impl CpuVbdSolver {
    pub fn from_config(cfg: &VbdConfig) -> Result<Self, String> {
        let problem = VbdProblem::from_config(cfg)?;
        let nv = problem.rest_pos.len();
        let nt = problem.tets.len();
        let pos = problem.rest_pos.clone();
        let base_mu = problem.mu;
        let base_lam_nh = problem.lam_nh;
        let base_edge_k: Vec<f64> = problem.edges.iter().map(|e| e.stiffness).collect();
        let base_bend_k: Vec<f64> = problem.bends.iter().map(|b| b.k_bend).collect();
        let base_rod_k: Vec<f64> = problem.rods.iter().map(|r| r.k_bend).collect();
        Ok(Self {
            problem,
            pos_prev: pos.clone(),
            pos,
            vel: vec![[0.0; 3]; nv],
            accel_prev: vec![[0.0; 3]; nv],
            y_target: vec![[0.0; 3]; nv],
            floor_k_pen: vec![0.0; nv],
            floor_lambda: vec![0.0; nv],
            self_k_pen: vec![0.0; nv],
            col_ids: Vec::new(),
            col_k_pen: Vec::new(),
            col_lambda: Vec::new(),
            c_prev: vec![[[0.0; 3]; 3]; nt],
            updates: Vec::with_capacity(nv),
            sc_scratch: SelfContactScratch::default(),
            sc_list: SelfContactList::empty(nv),
            max_self_pen: vec![0.0; nv],
            sub_cols: Vec::new(),
            base_mu,
            base_lam_nh,
            base_edge_k,
            base_bend_k,
            base_rod_k,
            stiffness_scale: 1.0,
            last_diss_power: 0.0,
        })
    }

    /// Scales all elastic stiffnesses (Neo-Hookean Lamé moduli, cloth stretch & bending, rod
    /// bending) by `scale = clamp(1 + temp_tc * (T - 293.15 K), 0.05, 10.0)`. No-op when unchanged.
    pub fn set_stiffness_scale(&mut self, scale: f64) {
        if !scale.is_finite() {
            return;
        }
        let s = scale.clamp(0.05, 10.0);
        if (s - self.stiffness_scale).abs() <= 1e-12 {
            return;
        }
        self.stiffness_scale = s;
        self.problem.mu = self.base_mu * s;
        self.problem.lam_nh = self.base_lam_nh * s;
        for (e, &k0) in self.problem.edges.iter_mut().zip(&self.base_edge_k) {
            e.stiffness = k0 * s;
        }
        for (b, &k0) in self.problem.bends.iter_mut().zip(&self.base_bend_k) {
            b.k_bend = k0 * s;
        }
        for (r, &k0) in self.problem.rods.iter_mut().zip(&self.base_rod_k) {
            r.k_bend = k0 * s;
        }
    }

    /// Returns deformed vertex positions paired with displacement magnitude `||x - x0||` [m]
    /// for live 3D `Visual::Mesh` (`NodeSrc::Mp`) streaming.
    pub fn positions_with_disp(&self) -> Vec<[f32; 4]> {
        self.pos
            .iter()
            .zip(self.problem.rest_pos.iter())
            .map(|(p, r)| {
                let d = vnorm(vsub(*p, *r));
                [p[0] as f32, p[1] as f32, p[2] as f32, d as f32]
            })
            .collect()
    }

    fn sync_collider_slots(&mut self, colliders: &[Collider], h: f64) {
        let nv = self.problem.rest_pos.len();
        let nc = colliders.len();
        let same =
            self.col_ids.len() == nc && self.col_ids.iter().zip(colliders.iter()).all(|(&old_id, c)| old_id == c.id);
        if !same {
            let mut new_k = vec![0.0; nc * nv];
            let mut new_lam = vec![0.0; nc * nv];
            for (new_cid, col) in colliders.iter().enumerate() {
                if let Some(old_cid) = self.col_ids.iter().position(|&id| id == col.id) {
                    let src = old_cid * nv..(old_cid + 1) * nv;
                    let dst = new_cid * nv..(new_cid + 1) * nv;
                    new_k[dst.clone()].copy_from_slice(&self.col_k_pen[src.clone()]);
                    new_lam[dst].copy_from_slice(&self.col_lambda[src]);
                } else {
                    for i in 0..nv {
                        new_k[new_cid * nv + i] =
                            (10.0 * self.problem.masses[i] / (h * h)).max(self.problem.k_pen_base);
                    }
                }
            }
            self.col_ids = colliders.iter().map(|c| c.id).collect();
            self.col_k_pen = new_k;
            self.col_lambda = new_lam;
        }
    }

    pub fn stats(&self) -> VbdStepStats {
        let nv = self.problem.rest_pos.len();
        if nv == 0 {
            return VbdStepStats::default();
        }
        let mut ke = 0.0;
        let mut total_m = 0.0;
        let mut com = [0.0; 3];
        let mut max_disp = 0.0_f64;
        for i in 0..nv {
            let m = self.problem.masses[i];
            total_m += m;
            ke += 0.5 * m * vnorm2(self.vel[i]);
            com = vadd(com, vscale(self.pos[i], m));
            max_disp = max_disp.max(vnorm(vsub(self.pos[i], self.problem.rest_pos[i])));
        }
        if total_m > 0.0 {
            com = vscale(com, 1.0 / total_m);
        }

        let mut pe = 0.0;
        for e in &self.problem.edges {
            let (es, _, _) =
                eval_stretch_spring(self.pos[e.a as usize], self.pos[e.b as usize], e.rest_len, e.stiffness);
            pe += es;
        }
        for b in &self.problem.bends {
            let (eb, _, _, _, _) = eval_dihedral_bend(
                self.pos[b.v0 as usize],
                self.pos[b.v1 as usize],
                self.pos[b.v2 as usize],
                b.v3_pos(&self.pos),
                b.rest_angle,
                b.k_bend,
            );
            pe += eb;
        }
        let mut min_det_f = if self.problem.tets.is_empty() { 1.0 } else { f64::INFINITY };
        for t in &self.problem.tets {
            let x = [
                self.pos[t.v[0] as usize],
                self.pos[t.v[1] as usize],
                self.pos[t.v[2] as usize],
                self.pos[t.v[3] as usize],
            ];
            let (et, _, _, j, _, _) = eval_tet_neohookean(x, t.rest_vol, t.g, self.problem.mu, self.problem.lam_nh);
            pe += et;
            min_det_f = min_det_f.min(j);
        }
        for r in &self.problem.rods {
            let (er, _, _, _) = eval_rod_bend(
                self.pos[r.v[0] as usize],
                self.pos[r.v[1] as usize],
                self.pos[r.v[2] as usize],
                r.k_bend,
            );
            pe += er;
        }

        VbdStepStats {
            vertex_count: nv,
            kinetic_energy: ke,
            elastic_energy: pe,
            com,
            max_disp,
            min_det_f,
            dissipation_power: self.last_diss_power,
        }
    }

    pub fn step(
        &mut self,
        dt: f64,
        gravity: [f64; 3],
        colliders: &[Collider],
        substeps_override: Option<usize>,
        iterations_override: Option<usize>,
    ) -> Result<(VbdStepStats, Vec<[f64; 6]>), String> {
        if dt <= 0.0 || !dt.is_finite() {
            self.last_diss_power = 0.0;
            return Ok((self.stats(), vec![[0.0; 6]; colliders.len()]));
        }

        let substeps = substeps_override.unwrap_or(self.problem.config.substeps).max(1);
        let iterations = iterations_override.unwrap_or(self.problem.config.iterations).max(1);
        let h = dt / (substeps as f64);
        let nv = self.problem.rest_pos.len();
        let nc = colliders.len();
        let mut total_wrenches = vec![[0.0; 6]; nc];
        let mut e_diss_total = 0.0_f64;
        self.sync_collider_slots(colliders, h);

        for sub in 0..substeps {
            let t_sub = ((sub + 1) as f64) * h;
            self.sub_cols.clear();
            for c in colliders {
                let mut sc = *c;
                sc.pos = vadd(c.pos, vscale(c.vel, t_sub));
                sc.quat = quat_advance(c.quat, c.angvel, t_sub);
                self.sub_cols.push(sc);
            }

            let gn2 = vnorm2(gravity);
            let gn = gn2.sqrt();
            for i in 0..nv {
                self.pos_prev[i] = self.pos[i];
                if self.problem.pinned[i] {
                    self.y_target[i] = self.pos[i];
                    continue;
                }
                let proj = if gn > 1e-12 { vdot(self.accel_prev[i], gravity) / gn2 } else { 0.0 };
                let scale = proj.clamp(0.0, 1.0);
                let a_star = vscale(gravity, scale);
                let y = vadd(vadd(self.pos[i], vscale(self.vel[i], h)), vscale(gravity, h * h));
                let x_init = vadd(vadd(self.pos[i], vscale(self.vel[i], h)), vscale(a_star, h * h));
                self.y_target[i] = y;
                self.pos[i] = x_init;
                let k_base = (10.0 * self.problem.masses[i] / (h * h)).max(self.problem.k_pen_base);
                let k_self_base = (25.0 * self.problem.masses[i] / (h * h)).max(self.problem.k_pen_base);
                if self.floor_k_pen[i] < k_base {
                    self.floor_k_pen[i] = k_base;
                }
                if self.self_k_pen[i] < k_self_base {
                    self.self_k_pen[i] = k_self_base;
                }
                for cid in 0..nc {
                    let idx = cid * nv + i;
                    if self.col_k_pen[idx] < k_base {
                        self.col_k_pen[idx] = k_base;
                    }
                }
            }

            let pos_prev = &self.pos_prev;
            if self.problem.tets.len() < 512 {
                for (cp, t) in self.c_prev.iter_mut().zip(self.problem.tets.iter()) {
                    let x = [
                        pos_prev[t.v[0] as usize],
                        pos_prev[t.v[1] as usize],
                        pos_prev[t.v[2] as usize],
                        pos_prev[t.v[3] as usize],
                    ];
                    let mut f_prev = [[0.0; 3]; 3];
                    for k in 0..4 {
                        for r in 0..3 {
                            for c in 0..3 {
                                f_prev[r][c] += x[k][r] * t.g[k][c];
                            }
                        }
                    }
                    *cp = m3_t_m(f_prev, f_prev);
                }
            } else {
                self.c_prev.par_iter_mut().with_min_len(128).zip(self.problem.tets.par_iter()).for_each(|(cp, t)| {
                    let x = [
                        pos_prev[t.v[0] as usize],
                        pos_prev[t.v[1] as usize],
                        pos_prev[t.v[2] as usize],
                        pos_prev[t.v[3] as usize],
                    ];
                    let mut f_prev = [[0.0; 3]; 3];
                    for k in 0..4 {
                        for r in 0..3 {
                            for c in 0..3 {
                                f_prev[r][c] += x[k][r] * t.g[k][c];
                            }
                        }
                    }
                    *cp = m3_t_m(f_prev, f_prev);
                });
            }

            let h2_inv = 1.0 / (h * h);
            let kd = self.problem.config.damping;
            let floor_z = self.problem.config.floor_z;
            let mu_f_floor = self.problem.config.friction;
            let margin = self.problem.contact_margin;
            let self_col = self.problem.config.self_collision;
            let d_hat = self.problem.config.contact_thickness.max(1e-4);

            if self_col {
                build_self_contacts_into(&self.problem, &self.pos, &mut self.sc_scratch, &mut self.sc_list);
            } else {
                self.sc_list.pairs.clear();
            }

            for it in 0..iterations {
                if self_col && iterations >= 6 && it == iterations / 2 {
                    build_self_contacts_into(&self.problem, &self.pos, &mut self.sc_scratch, &mut self.sc_list);
                }
                for color_idx in 0..self.problem.coloring.colors.len() {
                    let color_len = self.problem.coloring.colors[color_idx].len();
                    if color_len == 0 {
                        continue;
                    }
                    if color_len < 256 {
                        for k in 0..color_len {
                            let i = self.problem.coloring.colors[color_idx][k];
                            if self.problem.pinned[i] {
                                continue;
                            }
                            let dx = eval_and_solve_vertex(
                                &self.problem,
                                &self.pos,
                                &self.pos_prev,
                                &self.y_target,
                                &self.floor_k_pen,
                                &self.floor_lambda,
                                &self.self_k_pen,
                                &self.col_k_pen,
                                &self.col_lambda,
                                &self.c_prev,
                                &self.sub_cols,
                                &self.sc_list,
                                i,
                                h,
                                h2_inv,
                                kd,
                                floor_z,
                                mu_f_floor,
                                margin,
                                self_col,
                                d_hat,
                            );
                            self.pos[i] = vadd(self.pos[i], dx);
                        }
                    } else {
                        let prob = &self.problem;
                        let color_verts = &prob.coloring.colors[color_idx];
                        let pos_slice = &self.pos;
                        let pos_prev_slice = &self.pos_prev;
                        let y_slice = &self.y_target;
                        let floor_k_slice = &self.floor_k_pen;
                        let floor_lam_slice = &self.floor_lambda;
                        let self_k_slice = &self.self_k_pen;
                        let col_k_slice = &self.col_k_pen;
                        let col_lam_slice = &self.col_lambda;
                        let cprev_slice = &self.c_prev;
                        let cols_slice = &self.sub_cols;
                        let sc_ref = &self.sc_list;

                        self.updates.clear();
                        color_verts
                            .par_iter()
                            .with_min_len(64)
                            .map(|&i| {
                                if prob.pinned[i] {
                                    return [0.0; 3];
                                }
                                eval_and_solve_vertex(
                                    prob,
                                    pos_slice,
                                    pos_prev_slice,
                                    y_slice,
                                    floor_k_slice,
                                    floor_lam_slice,
                                    self_k_slice,
                                    col_k_slice,
                                    col_lam_slice,
                                    cprev_slice,
                                    cols_slice,
                                    sc_ref,
                                    i,
                                    h,
                                    h2_inv,
                                    kd,
                                    floor_z,
                                    mu_f_floor,
                                    margin,
                                    self_col,
                                    d_hat,
                                )
                            })
                            .collect_into_vec(&mut self.updates);

                        for (slot, &vi) in color_verts.iter().enumerate() {
                            if !prob.pinned[vi] {
                                self.pos[vi] = vadd(self.pos[vi], self.updates[slot]);
                            }
                        }
                    }
                }
            }

            let inv_h = 1.0 / h;
            let beta_al = 0.5_f64;
            let pen_thresh = 0.25 * margin.max(1.0e-3);
            let prob = &self.problem;
            // Accumulate stiffness-proportional Rayleigh damping dissipation [J] over substep h.
            if kd > 0.0 {
                for e in &prob.edges {
                    let a = e.a as usize;
                    let b = e.b as usize;
                    let dv = vsub(vsub(self.pos[a], self.pos_prev[a]), vsub(self.pos[b], self.pos_prev[b]));
                    let (_, _, h_e) = eval_stretch_spring(self.pos[a], self.pos[b], e.rest_len, e.stiffness);
                    e_diss_total += ((kd * inv_h) * vdot(dv, m3_mv(h_e, dv))).max(0.0);
                }
                for b in &prob.bends {
                    if b.k_bend <= 0.0 {
                        continue;
                    }
                    let (_, _, _, _, u) = eval_dihedral_bend(
                        self.pos[b.v0 as usize],
                        self.pos[b.v1 as usize],
                        self.pos[b.v2 as usize],
                        self.pos[b.v3 as usize],
                        b.rest_angle,
                        b.k_bend,
                    );
                    let verts = [b.v0, b.v1, b.v2, b.v3];
                    let mut dtheta_dt = 0.0;
                    for k in 0..4 {
                        let vk = verts[k] as usize;
                        dtheta_dt += vdot(u[k], vsub(self.pos[vk], self.pos_prev[vk])) * inv_h;
                    }
                    e_diss_total += (h * b.k_bend * kd * dtheta_dt * dtheta_dt).max(0.0);
                }
                for (ti, t) in prob.tets.iter().enumerate() {
                    let x = [
                        self.pos[t.v[0] as usize],
                        self.pos[t.v[1] as usize],
                        self.pos[t.v[2] as usize],
                        self.pos[t.v[3] as usize],
                    ];
                    let mut f_def = [[0.0; 3]; 3];
                    for k in 0..4 {
                        for r in 0..3 {
                            for c in 0..3 {
                                f_def[r][c] += x[k][r] * t.g[k][c];
                            }
                        }
                    }
                    let c_cur = m3_t_m(f_def, f_def);
                    let cp = self.c_prev[ti];
                    let mut tr_de = 0.0;
                    let mut frob2 = 0.0;
                    for a in 0..3 {
                        for b in 0..3 {
                            let d = 0.5 * (c_cur[a][b] - cp[a][b]);
                            frob2 += d * d;
                            if a == b {
                                tr_de += d;
                            }
                        }
                    }
                    e_diss_total += (t.rest_vol
                        * (kd * inv_h)
                        * (2.0 * prob.mu * frob2 + prob.lam_nh * tr_de * tr_de))
                        .max(0.0);
                }
                for rd in &prob.rods {
                    if rd.k_bend <= 0.0 {
                        continue;
                    }
                    let (_, _, _, j_mats) = eval_rod_bend(
                        self.pos[rd.v[0] as usize],
                        self.pos[rd.v[1] as usize],
                        self.pos[rd.v[2] as usize],
                        rd.k_bend,
                    );
                    let mut ddot = [0.0; 3];
                    for k in 0..3 {
                        let vk = rd.v[k] as usize;
                        let v_k = vscale(vsub(self.pos[vk], self.pos_prev[vk]), inv_h);
                        ddot = vadd(ddot, m3_mv(j_mats[k], v_k));
                    }
                    e_diss_total += (h * kd * rd.k_bend * vnorm2(ddot)).max(0.0);
                }
            }
            for i in 0..nv {
                if prob.pinned[i] {
                    self.vel[i] = [0.0; 3];
                    self.accel_prev[i] = [0.0; 3];
                    continue;
                }
                let v_new = vscale(vsub(self.pos[i], self.pos_prev[i]), inv_h);
                self.accel_prev[i] = vscale(vsub(v_new, self.vel[i]), inv_h);
                self.vel[i] = v_new;

                let xi = self.pos[i];
                let k_base = (10.0 * prob.masses[i] / (h * h)).max(prob.k_pen_base);
                let k_max = (1.0e3 * prob.masses[i] / (h * h)).max(prob.k_pen_max);
                let lam_max = k_max * margin.max(0.01);

                if floor_z.is_finite() {
                    let phi = xi[2] - floor_z;
                    let dp = margin - phi;
                    let fk = self.floor_k_pen[i];
                    let flam = self.floor_lambda[i];
                    if flam + fk * dp > 0.0 {
                        if mu_f_floor > 0.0 {
                            let mut f_tmp = [0.0; 3];
                            let mut h_tmp = [[0.0; 3]; 3];
                            if let Some((_, f_on_v)) = eval_contact_vertex(
                                xi,
                                self.pos_prev[i],
                                phi,
                                [0.0, 0.0, 1.0],
                                [0.0; 3],
                                margin,
                                fk,
                                flam,
                                mu_f_floor,
                                h,
                                &mut f_tmp,
                                &mut h_tmp,
                            ) {
                                let ft = [f_on_v[0], f_on_v[1], 0.0];
                                let vt = [v_new[0], v_new[1], 0.0];
                                e_diss_total += (-vdot(ft, vt) * h).max(0.0);
                            }
                        }
                        self.floor_lambda[i] = (flam + beta_al * fk * dp).clamp(0.0, lam_max);
                        if dp > pen_thresh {
                            self.floor_k_pen[i] = (fk * 1.5).min(k_max);
                        }
                    } else {
                        self.floor_lambda[i] = 0.0;
                        self.floor_k_pen[i] = (fk * 0.8).max(k_base);
                    }
                }
                for (cid, col) in self.sub_cols.iter().enumerate() {
                    let slot_idx = cid * nv + i;
                    let kc = self.col_k_pen[slot_idx];
                    let lam = self.col_lambda[slot_idx];
                    let (phi, n, v_surf) = eval_collider_sdf(col, xi);
                    let mu_eff = 0.5 * (mu_f_floor + col.friction.max(0.0));
                    let mut f_tmp = [0.0; 3];
                    let mut h_tmp = [[0.0; 3]; 3];
                    if let Some((d_pen, f_on_v)) = eval_contact_vertex(
                        xi,
                        self.pos_prev[i],
                        phi,
                        n,
                        v_surf,
                        margin,
                        kc,
                        lam,
                        mu_eff,
                        h,
                        &mut f_tmp,
                        &mut h_tmp,
                    ) {
                        if mu_eff > 0.0 {
                            let ft = vsub(f_on_v, vscale(n, vdot(f_on_v, n)));
                            let v_rel = vsub(v_new, v_surf);
                            let vt = vsub(v_rel, vscale(n, vdot(v_rel, n)));
                            e_diss_total += (-vdot(ft, vt) * h).max(0.0);
                        }
                        let f_on_body = vscale(f_on_v, -1.0);
                        let r_arm = vsub(xi, col.pos);
                        let t_on_body = vcross(r_arm, f_on_body);
                        total_wrenches[cid][0] += f_on_body[0];
                        total_wrenches[cid][1] += f_on_body[1];
                        total_wrenches[cid][2] += f_on_body[2];
                        total_wrenches[cid][3] += t_on_body[0];
                        total_wrenches[cid][4] += t_on_body[1];
                        total_wrenches[cid][5] += t_on_body[2];

                        self.col_lambda[slot_idx] = (lam + beta_al * kc * d_pen).clamp(0.0, lam_max);
                        if d_pen > pen_thresh {
                            self.col_k_pen[slot_idx] = (kc * 1.5).min(k_max);
                        }
                    } else {
                        self.col_lambda[slot_idx] = 0.0;
                        self.col_k_pen[slot_idx] = (kc * 0.8).max(k_base);
                    }
                }
            }

            if self_col && !self.sc_list.pairs.is_empty() {
                self.max_self_pen.resize(nv, 0.0);
                self.max_self_pen.fill(0.0);
                for p in &self.sc_list.pairs {
                    match *p {
                        SelfContactPair::VertexVertex { a, b, .. } => {
                            let dp = d_hat - vnorm(vsub(self.pos[a as usize], self.pos[b as usize]));
                            if dp > 0.0 {
                                self.max_self_pen[a as usize] = self.max_self_pen[a as usize].max(dp);
                                self.max_self_pen[b as usize] = self.max_self_pen[b as usize].max(dp);
                            }
                        }
                        SelfContactPair::SegSeg { v, .. } => {
                            let dist = seg_seg_distance(
                                self.pos[v[0] as usize],
                                self.pos[v[1] as usize],
                                self.pos[v[2] as usize],
                                self.pos[v[3] as usize],
                            );
                            let dp = d_hat - dist;
                            if dp > 0.0 {
                                for &vi in &v {
                                    self.max_self_pen[vi as usize] = self.max_self_pen[vi as usize].max(dp);
                                }
                            }
                        }
                    }
                }
                for i in 0..nv {
                    if prob.pinned[i] {
                        continue;
                    }
                    let k_self_base = (25.0 * prob.masses[i] / (h * h)).max(prob.k_pen_base);
                    let k_self_max = (1.0e3 * prob.masses[i] / (h * h)).max(prob.k_pen_max);
                    let ks = self.self_k_pen[i];
                    if self.max_self_pen[i] > 0.1 * d_hat {
                        self.self_k_pen[i] = (ks * 1.5).min(k_self_max);
                    } else if self.max_self_pen[i] <= 0.0 {
                        self.self_k_pen[i] = (ks * 0.85).max(k_self_base);
                    }
                }
            }
        }

        let inv_sub = 1.0 / (substeps as f64);
        for w in &mut total_wrenches {
            for val in w.iter_mut() {
                *val *= inv_sub;
            }
        }
        self.last_diss_power = if e_diss_total.is_finite() { (e_diss_total / dt).max(0.0) } else { 0.0 };

        Ok((self.stats(), total_wrenches))
    }
}

impl DihedralBend {
    #[inline]
    fn v3_pos(&self, pos: &[[f64; 3]]) -> [f64; 3] {
        pos[self.v3 as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_cloth_drape_and_cube_bounce_succeed() {
        let mut cloth = CpuVbdSolver::from_config(&VbdConfig {
            kind: BodyKind::Cloth,
            dims: [1.0, 1.0, 0.002],
            pos: [0.0, 0.0, 1.0],
            nx: 6,
            ny: 6,
            nz: 1,
            rho: 400.0,
            young: 1.0e5,
            nu: 0.3,
            bending: 1.0e-3,
            damping: 0.05,
            substeps: 4,
            iterations: 10,
            pin_mode: PinMode::BothEnds,
            friction: 0.3,
            floor_z: -10.0,
            self_collision: false,
            contact_thickness: 0.008,
        })
        .unwrap();
        let mut st = cloth.stats();
        for _ in 0..80 {
            st = cloth.step(0.01, [0.0, 0.0, -9.81], &[], None, None).unwrap().0;
        }
        assert!(st.com[2] < 1.0 && st.com[2] > 0.5);
        assert!(st.elastic_energy.is_finite());

        let mut cube = CpuVbdSolver::from_config(&VbdConfig {
            kind: BodyKind::SoftTet,
            dims: [0.2, 0.2, 0.2],
            pos: [0.0, 0.0, 0.25],
            nx: 2,
            ny: 2,
            nz: 2,
            rho: 1000.0,
            young: 2.0e4,
            nu: 0.35,
            bending: 0.0,
            damping: 1.0e-4,
            substeps: 6,
            iterations: 12,
            pin_mode: PinMode::None,
            friction: 0.3,
            floor_z: 0.0,
            self_collision: false,
            contact_thickness: 0.008,
        })
        .unwrap();
        let mut min_det = f64::INFINITY;
        for _ in 0..40 {
            let cst = cube.step(0.01, [0.0, 0.0, -9.81], &[], None, None).unwrap().0;
            min_det = min_det.min(cst.min_det_f);
        }
        assert!(min_det > 0.2);
    }

    #[test]
    fn cpu_vertical_cable_piling_with_self_collision_is_bounded() {
        let mut cable = CpuVbdSolver::from_config(&VbdConfig {
            kind: BodyKind::CableRod,
            dims: [1.0, 0.006, 2.0],
            pos: [0.0, 0.0, 0.03],
            nx: 24,
            ny: 1,
            nz: 1,
            rho: 1200.0,
            young: 2.0e6,
            nu: 0.3,
            bending: 2.5e-3,
            damping: 0.008,
            substeps: 4,
            iterations: 10,
            pin_mode: PinMode::None,
            friction: 0.45,
            floor_z: 0.0,
            self_collision: true,
            contact_thickness: 0.012,
        })
        .unwrap();
        let mut st = cable.stats();
        for _ in 0..200 {
            st = cable.step(0.004, [0.0, 0.0, -9.81], &[], None, None).unwrap().0;
        }
        let snaps = cable.positions_with_disp();
        assert_eq!(snaps.len(), 25);
        assert!(snaps.iter().all(|p| p.iter().all(|v| v.is_finite())));
        let max_z = snaps.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
        let min_z = snaps.iter().map(|p| p[2]).fold(f32::INFINITY, f32::min);
        assert!(st.com[2] > 0.004 && st.com[2] < 0.20, "com_z={}", st.com[2]);
        assert!(min_z > -0.005 && max_z < 0.35, "pile z=[{min_z}, {max_z}]");
        assert!(st.kinetic_energy.is_finite() && st.kinetic_energy < 2.0);
    }

    #[test]
    fn pin_modes_and_softtet_margin_align_with_canonical_problem() {
        let cloth_se = VbdProblem::from_config(&VbdConfig {
            kind: BodyKind::Cloth,
            dims: [1.0, 1.0, 0.002],
            pos: [0.0, 0.0, 1.0],
            nx: 3,
            ny: 3,
            nz: 1,
            rho: 400.0,
            young: 5.0e4,
            nu: 0.3,
            bending: 1.0e-3,
            damping: 0.01,
            substeps: 4,
            iterations: 8,
            pin_mode: PinMode::StartEnd,
            friction: 0.3,
            floor_z: 0.0,
            self_collision: false,
            contact_thickness: 0.008,
        })
        .unwrap();
        assert_eq!(cloth_se.pinned.iter().filter(|&&p| p).count(), 4);

        let tet_tc = VbdProblem::from_config(&VbdConfig {
            kind: BodyKind::SoftTet,
            dims: [0.2, 0.2, 0.2],
            pos: [0.0, 0.0, 0.5],
            nx: 2,
            ny: 2,
            nz: 2,
            rho: 1000.0,
            young: 2.0e4,
            nu: 0.35,
            bending: 0.0,
            damping: 0.01,
            substeps: 4,
            iterations: 8,
            pin_mode: PinMode::TwoCorners,
            friction: 0.3,
            floor_z: 0.0,
            self_collision: false,
            contact_thickness: 0.008,
        })
        .unwrap();
        assert_eq!(tet_tc.contact_margin, 0.0);
        // z == nz (iz=2), y == ny (iy=2), x in {0, 2}: indices 2*9 + 2*3 + 0 = 24, +2 = 26
        assert!(tet_tc.pinned[24] && tet_tc.pinned[26]);
        assert_eq!(tet_tc.pinned.iter().filter(|&&p| p).count(), 2);

        let rod_te = VbdProblem::from_config(&VbdConfig {
            kind: BodyKind::CableRod,
            dims: [1.0, 0.006, 0.0],
            pos: [0.0, 0.0, 0.5],
            nx: 4,
            ny: 1,
            nz: 1,
            rho: 1200.0,
            young: 1.0e6,
            nu: 0.3,
            bending: 1.0e-3,
            damping: 0.01,
            substeps: 4,
            iterations: 8,
            pin_mode: PinMode::TopEdge,
            friction: 0.3,
            floor_z: 0.0,
            self_collision: false,
            contact_thickness: 0.008,
        })
        .unwrap();
        assert!(rod_te.pinned[0] && rod_te.pinned[4]);
    }
}
