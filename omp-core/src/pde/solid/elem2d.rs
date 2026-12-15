//! Isoparametric Q4 / Q8 element kernels (Zienkiewicz & Taylor 2000, Vol. 1, §8.5 and §9.3).
//!
//! Q8 serendipity shape functions with corner natural coordinates (ξi, ηi) = (±1, ±1):
//! corners N = ¼(1 + ξξi)(1 + ηηi)(ξξi + ηηi − 1); mid-sides on η = ±1: N = ½(1 − ξ²)(1 + ηηi);
//! mid-sides on ξ = ±1: N = ½(1 + ξξi)(1 − η²).

use super::mat::D2;
use super::mesh2d::ElemKind;

const CORNERS: [[f64; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
const MIDS: [[f64; 2]; 4] = [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];

/// Natural coordinates of local node `i`.
pub fn node_natural(i: usize) -> [f64; 2] {
    if i < 4 { CORNERS[i] } else { MIDS[i - 4] }
}

/// Shape functions and their natural derivatives at (ξ, η).
pub fn shape(kind: ElemKind, xi: f64, eta: f64) -> ([f64; 8], [[f64; 2]; 8]) {
    let mut n = [0.0f64; 8];
    let mut d = [[0.0f64; 2]; 8];
    match kind {
        ElemKind::Q4 => {
            for i in 0..4 {
                let (a, b) = (CORNERS[i][0], CORNERS[i][1]);
                n[i] = 0.25 * (1.0 + a * xi) * (1.0 + b * eta);
                d[i] = [0.25 * a * (1.0 + b * eta), 0.25 * b * (1.0 + a * xi)];
            }
        }
        ElemKind::Q8 => {
            for i in 0..4 {
                let (xi_i, eta_i) = (CORNERS[i][0], CORNERS[i][1]);
                let (a, b) = (xi * xi_i, eta * eta_i);
                n[i] = 0.25 * (1.0 + a) * (1.0 + b) * (a + b - 1.0);
                d[i] = [0.25 * xi_i * (1.0 + b) * (2.0 * a + b), 0.25 * eta_i * (1.0 + a) * (a + 2.0 * b)];
            }
            for k in 0..4 {
                let i = 4 + k;
                let (xi_i, eta_i) = (MIDS[k][0], MIDS[k][1]);
                if xi_i == 0.0 {
                    n[i] = 0.5 * (1.0 - xi * xi) * (1.0 + eta * eta_i);
                    d[i] = [-xi * (1.0 + eta * eta_i), 0.5 * (1.0 - xi * xi) * eta_i];
                } else {
                    n[i] = 0.5 * (1.0 + xi * xi_i) * (1.0 - eta * eta);
                    d[i] = [0.5 * xi_i * (1.0 - eta * eta), -eta * (1.0 + xi * xi_i)];
                }
            }
        }
    }
    (n, d)
}

/// Gauss–Legendre points and weights on [−1, 1].
pub fn gauss_1d(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (x, w) = crate::pde::quad::gauss_legendre01(n);
    (x.iter().map(|s| 2.0 * s - 1.0).collect(), w.iter().map(|v| 2.0 * v).collect())
}

/// Evaluation point of an element: shape functions, Cartesian gradients, weight·det J.
#[derive(Clone, Copy, Debug)]
pub struct Gp {
    pub n: [f64; 8],
    pub dndx: [[f64; 2]; 8],
    pub det_j: f64,
    /// quadrature weight times det J (0 for points from [`eval`])
    pub w: f64,
    pub x: [f64; 2],
    pub xi: [f64; 2],
}

/// Shape data at (ξ, η) for element node coordinates `c`. `None` if det J ≤ 0 (collapsed corner).
pub fn eval(kind: ElemKind, c: &[[f64; 2]], xi: f64, eta: f64) -> Option<Gp> {
    let nn = kind.n_nodes();
    let (n, d) = shape(kind, xi, eta);
    let mut j = [[0.0f64; 2]; 2];
    let mut x = [0.0f64; 2];
    for a in 0..nn {
        for r in 0..2 {
            x[r] += n[a] * c[a][r];
            for s in 0..2 {
                j[s][r] += d[a][s] * c[a][r]; // J[s][r] = ∂x_r/∂ξ_s
            }
        }
    }
    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if !(det > 0.0) {
        return None;
    }
    let inv = [[j[1][1] / det, -j[0][1] / det], [-j[1][0] / det, j[0][0] / det]];
    let mut dndx = [[0.0f64; 2]; 8];
    for a in 0..nn {
        // ∂N/∂x_r = Σ_s (J⁻¹)[r][s] ∂N/∂ξ_s
        dndx[a] = [inv[0][0] * d[a][0] + inv[0][1] * d[a][1], inv[1][0] * d[a][0] + inv[1][1] * d[a][1]];
    }
    Some(Gp { n, dndx, det_j: det, w: 0.0, x, xi: [xi, eta] })
}

/// Tensor Gauss points (`order` per direction) of an element.
pub fn gauss_points(kind: ElemKind, c: &[[f64; 2]], order: usize) -> Vec<Gp> {
    let (p, w) = gauss_1d(order);
    let mut out = Vec::with_capacity(order * order);
    for (i, &xi) in p.iter().enumerate() {
        for (j, &eta) in p.iter().enumerate() {
            if let Some(mut g) = eval(kind, c, xi, eta) {
                g.w = w[i] * w[j] * g.det_j;
                out.push(g);
            }
        }
    }
    out
}

/// Strain [εxx, εyy, γxy] at a point from element displacements `ue` (2 per node).
pub fn strain(g: &Gp, nn: usize, ue: &[f64]) -> [f64; 3] {
    let mut e = [0.0f64; 3];
    for a in 0..nn {
        let (ux, uy) = (ue[2 * a], ue[2 * a + 1]);
        e[0] += g.dndx[a][0] * ux;
        e[1] += g.dndx[a][1] * uy;
        e[2] += g.dndx[a][1] * ux + g.dndx[a][0] * uy;
    }
    e
}

/// Displacement gradient H[i][j] = ∂u_i/∂x_j at a point.
pub fn grad_u(g: &Gp, nn: usize, ue: &[f64]) -> [[f64; 2]; 2] {
    let mut h = [[0.0f64; 2]; 2];
    for a in 0..nn {
        for i in 0..2 {
            for j in 0..2 {
                h[i][j] += ue[2 * a + i] * g.dndx[a][j];
            }
        }
    }
    h
}

/// σ = D ε.
pub fn stress(d: &D2, e: &[f64; 3]) -> [f64; 3] {
    let mut s = [0.0f64; 3];
    for i in 0..3 {
        for j in 0..3 {
            s[i] += d[i][j] * e[j];
        }
    }
    s
}

/// Element stiffness (2nn × 2nn, row-major) ∫ Bᵀ D B t dA.
pub fn stiffness(kind: ElemKind, c: &[[f64; 2]], d: &D2, t: f64, order: usize) -> Vec<f64> {
    let nn = kind.n_nodes();
    let nd = 2 * nn;
    let mut k = vec![0.0f64; nd * nd];
    for g in gauss_points(kind, c, order) {
        // B columns: node a → [[dx, 0], [0, dy], [dy, dx]]
        let mut db = vec![[0.0f64; 3]; nd]; // (D B)[:, col]
        for a in 0..nn {
            let (bx, by) = (g.dndx[a][0], g.dndx[a][1]);
            for r in 0..3 {
                db[2 * a][r] = d[r][0] * bx + d[r][2] * by;
                db[2 * a + 1][r] = d[r][1] * by + d[r][2] * bx;
            }
        }
        let wt = g.w * t;
        for a in 0..nn {
            let (bx, by) = (g.dndx[a][0], g.dndx[a][1]);
            for col in 0..nd {
                let v = &db[col];
                k[(2 * a) * nd + col] += wt * (bx * v[0] + by * v[2]);
                k[(2 * a + 1) * nd + col] += wt * (by * v[1] + bx * v[2]);
            }
        }
    }
    k
}

/// Consistent mass matrix (2nn × 2nn) ∫ ρ Nᵀ N t dA.
pub fn mass(kind: ElemKind, c: &[[f64; 2]], rho: f64, t: f64, order: usize) -> Vec<f64> {
    let nn = kind.n_nodes();
    let nd = 2 * nn;
    let mut m = vec![0.0f64; nd * nd];
    for g in gauss_points(kind, c, order) {
        let wt = g.w * t * rho;
        for a in 0..nn {
            for b in 0..nn {
                let v = wt * g.n[a] * g.n[b];
                m[(2 * a) * nd + 2 * b] += v;
                m[(2 * a + 1) * nd + 2 * b + 1] += v;
            }
        }
    }
    m
}

/// Conduction matrix (nn × nn) ∫ ∇Nᵀ k ∇N t dA for a conductivity tensor `k` (W/(m·K) or S/m).
pub fn conduction(kind: ElemKind, c: &[[f64; 2]], k: &[[f64; 2]; 2], t: f64, order: usize) -> Vec<f64> {
    let nn = kind.n_nodes();
    let mut m = vec![0.0f64; nn * nn];
    for g in gauss_points(kind, c, order) {
        for a in 0..nn {
            let kg = [
                k[0][0] * g.dndx[a][0] + k[0][1] * g.dndx[a][1],
                k[1][0] * g.dndx[a][0] + k[1][1] * g.dndx[a][1],
            ];
            for b in 0..nn {
                m[a * nn + b] += g.w * t * (kg[0] * g.dndx[b][0] + kg[1] * g.dndx[b][1]);
            }
        }
    }
    m
}

/// 1D shape functions on an edge with 2 (linear) or 3 (quadratic: a, b, mid) nodes at s ∈ [−1, 1].
pub fn edge_shape(n_nodes: usize, s: f64) -> ([f64; 3], [f64; 3]) {
    if n_nodes == 2 {
        ([0.5 * (1.0 - s), 0.5 * (1.0 + s), 0.0], [-0.5, 0.5, 0.0])
    } else {
        ([0.5 * s * (s - 1.0), 0.5 * s * (s + 1.0), 1.0 - s * s], [s - 0.5, s + 0.5, -2.0 * s])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_of_unity_and_patch_gradient() {
        for kind in [ElemKind::Q4, ElemKind::Q8] {
            let (n, d) = shape(kind, 0.3, -0.7);
            let s: f64 = n.iter().sum();
            let sx: f64 = d.iter().map(|v| v[0]).sum();
            assert!((s - 1.0).abs() < 1e-14 && sx.abs() < 1e-14);
        }
    }
}
