//! Vortex identification from the velocity gradient $G_{ij} = \partial u_i / \partial x_j$.
//!
//! With the strain-rate $S = \tfrac12 (G + G^T)$ and rotation-rate $\Omega = \tfrac12 (G - G^T)$ tensors:
//!
//! * **Q-criterion** (Hunt, Wray, Moin 1988): $Q = \tfrac12(\|\Omega\|_F^2 - \|S\|_F^2) = -\tfrac12 G_{ij}G_{ji}$
//!   [1/s²]. A vortex core is a region with $Q > 0$ (rotation dominates strain).
//! * **λ2-criterion** (Jeong, Hussain 1995): $\lambda_2$ is the middle eigenvalue of $S^2 + \Omega^2$
//!   [1/s²]; a vortex core is a connected region with $\lambda_2 < 0$.
//!
//! Analytic references: solid-body rotation $u = \omega \times r$ about z has $Q = \omega^2$ and
//! $\lambda_2 = -\omega^2$; simple shear $u = (\gamma y, 0, 0)$ has $Q = 0$ and $\lambda_2 = 0$; an
//! irrotational vortex has $Q = -\tfrac12\|S\|^2 < 0$. For incompressible flow $Q = -\tfrac12 \mathrm{tr}(G^2)$.
//!
//! On tetrahedral meshes the P1 velocity gives a constant gradient per element, so the element-wise
//! criteria are exact for linear velocity fields; nodal values come from volume-weighted averaging
//! of the element gradients. On grids central differences are used.

use super::{Domain3, TetMesh, V3};

/// Eigenvalues of a symmetric 3x3 matrix (cyclic Jacobi), sorted descending.
pub fn sym_eigvals3(m: [[f64; 3]; 3]) -> [f64; 3] {
    let mut a = m;
    for _ in 0..60 {
        let off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        let dg = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
        if off <= 1e-32 * dg + 1e-300 {
            break;
        }
        for &(p, q) in [(0usize, 1usize), (0, 2), (1, 2)].iter() {
            if a[p][q] == 0.0 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let apk = a[p][k];
                let aqk = a[q][k];
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
        }
    }
    let mut e = [a[0][0], a[1][1], a[2][2]];
    e.sort_by(|x, y| y.partial_cmp(x).unwrap_or(std::cmp::Ordering::Equal));
    e
}

#[inline]
fn mat3(g: &[f64; 9]) -> [[f64; 3]; 3] {
    [[g[0], g[1], g[2]], [g[3], g[4], g[5]], [g[6], g[7], g[8]]]
}

fn matmul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}

/// Strain-rate and rotation-rate tensors of a velocity gradient `G[3*i + j] = du_i/dx_j`.
pub fn strain_rotation(g: &[f64; 9]) -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
    let m = mat3(g);
    let mut s = [[0.0; 3]; 3];
    let mut w = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            s[i][j] = 0.5 * (m[i][j] + m[j][i]);
            w[i][j] = 0.5 * (m[i][j] - m[j][i]);
        }
    }
    (s, w)
}

/// Q-criterion [1/s²].
pub fn q_criterion(g: &[f64; 9]) -> f64 {
    let (s, w) = strain_rotation(g);
    let mut ss = 0.0;
    let mut ww = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            ss += s[i][j] * s[i][j];
            ww += w[i][j] * w[i][j];
        }
    }
    0.5 * (ww - ss)
}

/// Middle eigenvalue λ2 of `S² + Ω²` [1/s²].
pub fn lambda2(g: &[f64; 9]) -> f64 {
    let (s, w) = strain_rotation(g);
    let s2 = matmul3(&s, &s);
    let w2 = matmul3(&w, &w);
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = s2[i][j] + w2[i][j];
        }
    }
    // symmetrize against round-off before the eigen solve
    for i in 0..3 {
        for j in i + 1..3 {
            let v = 0.5 * (m[i][j] + m[j][i]);
            m[i][j] = v;
            m[j][i] = v;
        }
    }
    sym_eigvals3(m)[1]
}

/// Vorticity vector `curl u` [1/s] of a velocity gradient.
pub fn vorticity(g: &[f64; 9]) -> V3 {
    [g[7] - g[5], g[2] - g[6], g[3] - g[1]]
}

/// Velocity gradient `G[3*i + j] = du_i/dx_j` at every point of a domain from the three nodal velocity components.
pub fn velocity_gradient(dom: &dyn Domain3, ux: &[f64], uy: &[f64], uz: &[f64]) -> Vec<[f64; 9]> {
    let gx = dom.grad_scalar(ux);
    let gy = dom.grad_scalar(uy);
    let gz = dom.grad_scalar(uz);
    (0..gx.len())
        .map(|p| [gx[p][0], gx[p][1], gx[p][2], gy[p][0], gy[p][1], gy[p][2], gz[p][0], gz[p][1], gz[p][2]])
        .collect()
}

/// Q, λ2 and vorticity magnitude at the points (or elements) of a domain.
#[derive(Clone, Debug, Default)]
pub struct VortexField {
    pub q: Vec<f64>,
    pub lambda2: Vec<f64>,
    pub vorticity: Vec<f64>,
    /// volume of every point (nodal lumped volume or element volume)
    pub weights: Vec<f64>,
    /// points to ignore (solid cells) are `false`
    pub valid: Vec<bool>,
}

/// Summary of a [`VortexField`].
#[derive(Clone, Debug, PartialEq)]
pub struct VortexSummary {
    pub q_max: f64,
    pub q_min: f64,
    pub lambda2_min: f64,
    pub lambda2_max: f64,
    pub vorticity_max: f64,
    /// points with `Q > q_threshold` and `lambda2 < 0`
    pub n_core: usize,
    pub core_volume: f64,
    pub total_volume: f64,
    pub q_threshold: f64,
}

impl VortexField {
    /// From velocity gradients and the volume of every point.
    pub fn from_gradients(g: &[[f64; 9]], weights: Vec<f64>, valid: Option<&[bool]>) -> VortexField {
        VortexField {
            q: g.iter().map(q_criterion).collect(),
            lambda2: g.iter().map(lambda2).collect(),
            vorticity: g
                .iter()
                .map(|g| {
                    let w = vorticity(g);
                    (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt()
                })
                .collect(),
            weights,
            valid: match valid {
                Some(v) if v.len() == g.len() => v.to_vec(),
                _ => vec![true; g.len()],
            },
        }
    }

    /// Nodal / cell values of a domain (tet nodes with recovered gradients, grid cells).
    pub fn on_domain(dom: &dyn Domain3, u: [&[f64]; 3], valid: Option<&[bool]>) -> VortexField {
        let g = velocity_gradient(dom, u[0], u[1], u[2]);
        VortexField::from_gradients(&g, dom.weights(), valid)
    }

    /// Element-wise criteria of a P1 velocity field on a tet mesh (exact for linear velocities).
    pub fn on_tet_elements(mesh: &TetMesh, u: [&[f64]; 3]) -> VortexField {
        let gx = mesh.element_gradients(u[0]);
        let gy = mesh.element_gradients(u[1]);
        let gz = mesh.element_gradients(u[2]);
        let g: Vec<[f64; 9]> = (0..gx.len())
            .map(|e| [gx[e][0], gx[e][1], gx[e][2], gy[e][0], gy[e][1], gy[e][2], gz[e][0], gz[e][1], gz[e][2]])
            .collect();
        VortexField::from_gradients(&g, mesh.volumes(), None)
    }

    /// Statistics and the core volume for the threshold `q_threshold` [1/s²] (use 0 for the plain
    /// criterion; for noisy CFD data a fraction of the maximum Q is common).
    pub fn summary(&self, q_threshold: f64) -> VortexSummary {
        let mut s = VortexSummary {
            q_max: f64::NEG_INFINITY,
            q_min: f64::INFINITY,
            lambda2_min: f64::INFINITY,
            lambda2_max: f64::NEG_INFINITY,
            vorticity_max: 0.0,
            n_core: 0,
            core_volume: 0.0,
            total_volume: 0.0,
            q_threshold,
        };
        for p in 0..self.q.len() {
            if !self.valid[p] || !self.q[p].is_finite() {
                continue;
            }
            s.q_max = s.q_max.max(self.q[p]);
            s.q_min = s.q_min.min(self.q[p]);
            s.lambda2_min = s.lambda2_min.min(self.lambda2[p]);
            s.lambda2_max = s.lambda2_max.max(self.lambda2[p]);
            s.vorticity_max = s.vorticity_max.max(self.vorticity[p]);
            s.total_volume += self.weights[p];
            if self.q[p] > q_threshold && self.lambda2[p] < 0.0 {
                s.n_core += 1;
                s.core_volume += self.weights[p];
            }
        }
        s
    }

    /// Core indicator (1 inside a vortex core, else 0) for export.
    pub fn core_indicator(&self, q_threshold: f64) -> Vec<f64> {
        (0..self.q.len())
            .map(|p| if self.valid[p] && self.q[p] > q_threshold && self.lambda2[p] < 0.0 { 1.0 } else { 0.0 })
            .collect()
    }
}
