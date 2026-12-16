//! Periodic RVE homogenization on voxel (8-node hexahedral) meshes: effective elastic stiffness from
//! six load cases and effective thermal conductivity from three.
//!
//! Formulation (Suquet 1987; Michel, Moulinec & Suquet 1999, CMAME 172, 109–143; Kanit et al. 2003):
//! u(x) = ε̄ x + ũ(x) with ũ periodic. Periodicity is imposed by master–slave elimination: every node
//! of the (n + 1)³ grid maps to its periodic image in the n³ master grid, so opposite faces, edges and
//! corners share DOFs. One master node is fixed (rigid translation). For each unit macroscopic strain
//! ε̄ (Voigt, engineering shear γ = 1 ⇒ ε̄_ij = ½) the fluctuation solves K̃ ũ = −Σ_e Pᵀ K_e ū_e with
//! ū_e = ε̄ x_e; the effective stiffness column is the volume average σ̄ = (1/V) ∫ C (ε̄ + ε(ũ)) dV, by
//! Hill–Mandel equal to the energy average. Thermal: T = ḡ·x + T̃, q̄ = −k_eff ḡ.
//!
//! Voxels take the phase of their centre or, with `subsamples` > 1, a Voigt mixture of the phase
//! fractions sampled inside the voxel (a "composite voxel"). The Voigt mixture is an upper bound
//! inside each boundary voxel: for high phase contrast (20:1) it over-stiffens the transverse modulus
//! by ~20 % on a 16³ grid, so centre sampling (`subsamples` = 1) with a finer grid is the default
//! recommendation; composite voxels suit low contrast.
//! A single factorization serves all load cases.

use super::mat::C6;
use crate::pde::direct::{DirectSolver, Reduction};

/// Voxel RVE: cube of side `size` (m) divided into n³ voxels with a phase fraction per voxel.
#[derive(Clone, Debug)]
pub struct VoxelRve {
    pub n: usize,
    pub size: f64,
    /// fraction of phase 1 (inclusion) in each voxel, index i + n (j + n k)
    pub frac: Vec<f64>,
}

/// Homogenized properties.
#[derive(Clone, Debug)]
pub struct RveResult {
    /// effective stiffness (Voigt, Pa)
    pub c: C6,
    /// effective conductivity (W/(m·K))
    pub k: [[f64; 3]; 3],
    /// inclusion volume fraction of the voxel model
    pub vf: f64,
    pub n_dof: usize,
}

const HEX: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Cartesian shape-function gradients of a cube voxel of side h at the 2×2×2 Gauss points.
fn hex_grads(h: f64) -> Vec<[[f64; 3]; 8]> {
    let g = 1.0 / 3.0f64.sqrt();
    let mut out = Vec::with_capacity(8);
    for &(a, b, c) in
        &[(-g, -g, -g), (g, -g, -g), (g, g, -g), (-g, g, -g), (-g, -g, g), (g, -g, g), (g, g, g), (-g, g, g)]
    {
        let mut d = [[0.0f64; 3]; 8];
        for (n, x) in HEX.iter().enumerate() {
            let (s0, s1, s2) = (1.0 + x[0] * a, 1.0 + x[1] * b, 1.0 + x[2] * c);
            // ∂N/∂ξ · (2/h)
            d[n] =
                [0.125 * x[0] * s1 * s2 * 2.0 / h, 0.125 * x[1] * s0 * s2 * 2.0 / h, 0.125 * x[2] * s0 * s1 * 2.0 / h];
        }
        out.push(d);
    }
    out
}

/// Strain-displacement matrix B (6 × 24) at one point.
fn b_matrix(d: &[[f64; 3]; 8]) -> [[f64; 24]; 6] {
    let mut b = [[0.0f64; 24]; 6];
    for n in 0..8 {
        let (x, y, z) = (d[n][0], d[n][1], d[n][2]);
        let c = 3 * n;
        b[0][c] = x;
        b[1][c + 1] = y;
        b[2][c + 2] = z;
        b[3][c + 1] = z;
        b[3][c + 2] = y;
        b[4][c] = z;
        b[4][c + 2] = x;
        b[5][c] = y;
        b[5][c + 1] = x;
    }
    b
}

/// Element stiffness (24 × 24) of a voxel with stiffness `c`.
fn hex_stiffness(c: &C6, grads: &[[[f64; 3]; 8]], vol_w: f64) -> Vec<f64> {
    let mut k = vec![0.0f64; 24 * 24];
    for d in grads {
        let b = b_matrix(d);
        let mut cb = [[0.0f64; 24]; 6];
        for i in 0..6 {
            for j in 0..24 {
                let mut s = 0.0f64;
                for m in 0..6 {
                    s += c[i][m] * b[m][j];
                }
                cb[i][j] = s;
            }
        }
        for i in 0..24 {
            for j in 0..24 {
                let mut s = 0.0f64;
                for m in 0..6 {
                    s += b[m][i] * cb[m][j];
                }
                k[i * 24 + j] += s * vol_w;
            }
        }
    }
    k
}

/// Conduction matrix (8 × 8) of a voxel with isotropic conductivity `kc`.
fn hex_conduction(kc: f64, grads: &[[[f64; 3]; 8]], vol_w: f64) -> Vec<f64> {
    let mut k = vec![0.0f64; 64];
    for d in grads {
        for a in 0..8 {
            for b in 0..8 {
                k[a * 8 + b] += kc * (d[a][0] * d[b][0] + d[a][1] * d[b][1] + d[a][2] * d[b][2]) * vol_w;
            }
        }
    }
    k
}

impl VoxelRve {
    /// RVE from an indicator `inside(x)` of the inclusion phase on the unit cell [0, size]³, sampled
    /// with `subsamples`³ points per voxel (1 = voxel centre).
    pub fn from_indicator(n: usize, size: f64, subsamples: usize, inside: &dyn Fn([f64; 3]) -> bool) -> VoxelRve {
        let h = size / n as f64;
        let s = subsamples.max(1);
        let mut frac = vec![0.0f64; n * n * n];
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let mut cnt = 0usize;
                    for c in 0..s {
                        for b in 0..s {
                            for a in 0..s {
                                let x = [
                                    (i as f64 + (a as f64 + 0.5) / s as f64) * h,
                                    (j as f64 + (b as f64 + 0.5) / s as f64) * h,
                                    (k as f64 + (c as f64 + 0.5) / s as f64) * h,
                                ];
                                if inside(x) {
                                    cnt += 1;
                                }
                            }
                        }
                    }
                    frac[i + n * (j + n * k)] = cnt as f64 / (s * s * s) as f64;
                }
            }
        }
        VoxelRve { n, size, frac }
    }

    /// Volume fraction of phase 1.
    pub fn volume_fraction(&self) -> f64 {
        self.frac.iter().sum::<f64>() / self.frac.len() as f64
    }

    /// Master node of grid node (i, j, k), 0 ≤ i, j, k ≤ n.
    fn master(&self, i: usize, j: usize, k: usize) -> usize {
        let n = self.n;
        (i % n) + n * ((j % n) + n * (k % n))
    }

    fn elem_nodes(&self, i: usize, j: usize, k: usize) -> [(usize, [f64; 3]); 8] {
        let h = self.size / self.n as f64;
        let mut out = [(0usize, [0.0f64; 3]); 8];
        for (a, x) in HEX.iter().enumerate() {
            let (ii, jj, kk) = (i + (x[0] > 0.0) as usize, j + (x[1] > 0.0) as usize, k + (x[2] > 0.0) as usize);
            out[a] = (self.master(ii, jj, kk), [ii as f64 * h, jj as f64 * h, kk as f64 * h]);
        }
        out
    }

    /// Effective stiffness and conductivity for matrix (phase 0) and inclusion (phase 1) properties.
    pub fn homogenize(&self, c0: &C6, c1: &C6, k0: f64, k1: f64) -> Result<RveResult, String> {
        let n = self.n;
        let h = self.size / n as f64;
        let vol = self.size.powi(3);
        let grads = hex_grads(h);
        let vw = h * h * h / 8.0;
        let ke0 = hex_stiffness(c0, &grads, vw);
        let ke1 = hex_stiffness(c1, &grads, vw);
        let kt0 = hex_conduction(k0, &grads, vw);
        let kt1 = hex_conduction(k1, &grads, vw);
        let nm = n * n * n;
        // ---- elasticity ----
        let mut trips: Vec<(u32, u32, f64)> = Vec::new();
        let mut elems = Vec::with_capacity(nm);
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    let nodes = self.elem_nodes(i, j, k);
                    let f = self.frac[i + n * (j + n * k)];
                    let dofs: Vec<usize> = nodes.iter().flat_map(|(m, _)| [3 * m, 3 * m + 1, 3 * m + 2]).collect();
                    for r in 0..24 {
                        for c in 0..24 {
                            let v = (1.0 - f) * ke0[r * 24 + c] + f * ke1[r * 24 + c];
                            if v != 0.0 {
                                trips.push((dofs[r] as u32, dofs[c] as u32, v));
                            }
                        }
                    }
                    elems.push((nodes, f, dofs));
                }
            }
        }
        let ndof = 3 * nm;
        let mut fixed = vec![false; ndof];
        fixed[0] = true;
        fixed[1] = true;
        fixed[2] = true;
        let red = Reduction::new(&fixed);
        let solver = DirectSolver::factor(red.n_free(), &red.restrict(&trips), true)?;
        let mut c_eff = [[0.0f64; 6]; 6];
        let cmix = |f: f64| -> C6 {
            let mut c = [[0.0f64; 6]; 6];
            for a in 0..6 {
                for b in 0..6 {
                    c[a][b] = (1.0 - f) * c0[a][b] + f * c1[a][b];
                }
            }
            c
        };
        for case in 0..6 {
            let mut eb = [0.0f64; 6];
            eb[case] = 1.0;
            // tensor strain for the affine field
            let et = [
                [eb[0], 0.5 * eb[5], 0.5 * eb[4]],
                [0.5 * eb[5], eb[1], 0.5 * eb[3]],
                [0.5 * eb[4], 0.5 * eb[3], eb[2]],
            ];
            let mut rhs = vec![0.0f64; ndof];
            for (nodes, f, dofs) in &elems {
                let mut ua = [0.0f64; 24];
                for (a, (_, x)) in nodes.iter().enumerate() {
                    for r in 0..3 {
                        ua[3 * a + r] = et[r][0] * x[0] + et[r][1] * x[1] + et[r][2] * x[2];
                    }
                }
                for r in 0..24 {
                    let mut s = 0.0f64;
                    for c in 0..24 {
                        s += ((1.0 - f) * ke0[r * 24 + c] + f * ke1[r * 24 + c]) * ua[c];
                    }
                    rhs[dofs[r]] -= s;
                }
            }
            let x = solver.solve(&red.gather(&rhs));
            let mut ut = vec![0.0f64; ndof];
            red.scatter(&x, &mut ut);
            let mut sig = [0.0f64; 6];
            for (_, f, dofs) in &elems {
                let c = cmix(*f);
                let ue: Vec<f64> = dofs.iter().map(|&d| ut[d]).collect();
                for d in &grads {
                    let b = b_matrix(d);
                    let mut e = eb;
                    for m in 0..6 {
                        for col in 0..24 {
                            e[m] += b[m][col] * ue[col];
                        }
                    }
                    for a in 0..6 {
                        for m in 0..6 {
                            sig[a] += c[a][m] * e[m] * vw;
                        }
                    }
                }
            }
            for a in 0..6 {
                c_eff[a][case] = sig[a] / vol;
            }
        }
        for a in 0..6 {
            for b in 0..a {
                let v = 0.5 * (c_eff[a][b] + c_eff[b][a]);
                c_eff[a][b] = v;
                c_eff[b][a] = v;
            }
        }
        // ---- conduction ----
        let mut tt: Vec<(u32, u32, f64)> = Vec::new();
        for (nodes, f, _) in &elems {
            for r in 0..8 {
                for c in 0..8 {
                    tt.push((nodes[r].0 as u32, nodes[c].0 as u32, (1.0 - f) * kt0[r * 8 + c] + f * kt1[r * 8 + c]));
                }
            }
        }
        let mut fixed_t = vec![false; nm];
        fixed_t[0] = true;
        let red_t = Reduction::new(&fixed_t);
        let solver_t = DirectSolver::factor(red_t.n_free(), &red_t.restrict(&tt), true)?;
        let mut k_eff = [[0.0f64; 3]; 3];
        for case in 0..3 {
            let mut gb = [0.0f64; 3];
            gb[case] = 1.0;
            let mut rhs = vec![0.0f64; nm];
            for (nodes, f, _) in &elems {
                for r in 0..8 {
                    let mut s = 0.0f64;
                    for c in 0..8 {
                        let x = nodes[c].1;
                        s += ((1.0 - f) * kt0[r * 8 + c] + f * kt1[r * 8 + c])
                            * (gb[0] * x[0] + gb[1] * x[1] + gb[2] * x[2]);
                    }
                    rhs[nodes[r].0] -= s;
                }
            }
            let x = solver_t.solve(&red_t.gather(&rhs));
            let mut tf = vec![0.0f64; nm];
            red_t.scatter(&x, &mut tf);
            let mut q = [0.0f64; 3];
            for (nodes, f, _) in &elems {
                let kc = (1.0 - f) * k0 + f * k1;
                for d in &grads {
                    let mut g = gb;
                    for a in 0..8 {
                        for r in 0..3 {
                            g[r] += d[a][r] * tf[nodes[a].0];
                        }
                    }
                    for r in 0..3 {
                        q[r] += kc * g[r] * vw;
                    }
                }
            }
            for r in 0..3 {
                k_eff[r][case] = q[r] / vol;
            }
        }
        Ok(RveResult { c: c_eff, k: k_eff, vf: self.volume_fraction(), n_dof: red.n_free() })
    }
}
