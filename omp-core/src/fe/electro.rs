//! Electrostatics and electro-quasistatics of scalar-field parts (Tetra 4_P).
//!
//! Chrono solves the potential (`ChElementTetraCorot_4_P` with `ChContinuumElectrostatics`, or
//! `ChContinuumConductiveDielectric` for leaky dielectrics whose relaxation time ε/σ varies between
//! regions). This module holds the same linear-tetrahedron (P1) operators to
//!
//! * classify the part (electrostatic, uniform relaxation time, conductive with several relaxation
//!   times) and tell the assembly which materials, loads and electrode conditions to give Chrono;
//! * compute what Chrono does not expose: the electrode charges as residuals of the electrode rows
//!   (second-order accurate, exactly conservative), the per-element field, the stored energy, the Joule
//!   power, the Maxwell capacitance and conductance matrices (conjugate-gradient solves at assembly),
//!   and the consistent initial field of a transient run;
//! * reduce the part to a circuit port (capacitances and leakage conductances between the electrodes).
//!
//! Units SI: potential V, permittivity F/m, conductivity S/m, charge C, current A, energy J.

use crate::chrono::Sim;
use crate::model::{FnSpec, Study, StudyKind};
use crate::scene::NodeSet;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

/// Vacuum permittivity [F/m] (CODATA 2018).
pub const EPS0: f64 = 8.8541878128e-12;

/// Relative residual of the conjugate-gradient solves.
const PCG_TOL: f64 = 1e-10;
/// Node count at or above which `Core::solve` uses CG + smoothed-aggregation AMG instead of Jacobi-PCG.
const AMG_MIN_NODES: usize = 20_000;
/// Largest number of electrodes for which the full capacitance matrix is extracted.
const MAX_PORTS: usize = 16;
/// Static analysis of a conductive part with insulating regions: the regularizing share of the permittivity
/// matrix, relative to the smallest σ/ε of the conducting regions (error of order 1e-6 in the conduction field).
const ETA_REL: f64 = 1e-6;

// =================================================================================================== P1 operators

/// Linear tetrahedra: shape-function gradients, volumes and the sparsity pattern of the nodal matrices.
#[derive(Clone, Debug)]
pub struct Core {
    pub n: usize,
    pub tets: Vec<[u32; 4]>,
    /// gradients of the four shape functions [1/m]
    pub grad: Vec<[[f64; 3]; 4]>,
    /// element volumes [m³]
    pub vol: Vec<f64>,
    row_ptr: Vec<usize>,
    col: Vec<u32>,
    /// CSR position of entry (a, b) of element e: `pos[e][4 a + b]`
    pos: Vec<[usize; 16]>,
    diag: Vec<usize>,
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Core {
    pub fn new(nodes: &[[f64; 3]], tets: &[[u32; 4]]) -> Result<Core, String> {
        let n = nodes.len();
        let mut grad = Vec::with_capacity(tets.len());
        let mut vol = Vec::with_capacity(tets.len());
        for (ei, t) in tets.iter().enumerate() {
            if t.iter().any(|k| *k as usize >= n) {
                return Err(format!("element {ei} refers to a missing node"));
            }
            let p0 = nodes[t[0] as usize];
            // rows of A: edges from node 0; grad N_k (k = 1..3) = column k of A⁻¹
            let a = [sub3(nodes[t[1] as usize], p0), sub3(nodes[t[2] as usize], p0), sub3(nodes[t[3] as usize], p0)];
            let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
            let scale = dot3(a[0], a[0]).max(dot3(a[1], a[1])).max(dot3(a[2], a[2])).powf(1.5);
            if det.abs() <= 1e-14 * scale {
                return Err(format!("degenerate tetrahedron {ei}"));
            }
            let inv = [
                [
                    (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / det,
                    (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det,
                    (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det,
                ],
                [
                    (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / det,
                    (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det,
                    (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det,
                ],
                [
                    (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / det,
                    (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det,
                    (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det,
                ],
            ];
            let mut g = [[0.0; 3]; 4];
            for k in 0..3 {
                g[k + 1] = [inv[0][k], inv[1][k], inv[2][k]];
            }
            g[0] = [-(g[1][0] + g[2][0] + g[3][0]), -(g[1][1] + g[2][1] + g[3][1]), -(g[1][2] + g[2][2] + g[3][2])];
            grad.push(g);
            vol.push(det.abs() / 6.0);
        }
        // sparsity pattern: sorted neighbour lists
        let mut nb: Vec<Vec<u32>> = vec![vec![]; n];
        for t in tets {
            for a in t {
                for b in t {
                    nb[*a as usize].push(*b);
                }
            }
        }
        let mut row_ptr = Vec::with_capacity(n + 1);
        let mut col = vec![];
        row_ptr.push(0);
        for (i, l) in nb.iter_mut().enumerate() {
            l.push(i as u32);
            l.sort_unstable();
            l.dedup();
            col.extend_from_slice(l);
            row_ptr.push(col.len());
        }
        let find =
            |r: usize, c: u32| -> usize { row_ptr[r] + col[row_ptr[r]..row_ptr[r + 1]].binary_search(&c).unwrap() };
        let pos: Vec<[usize; 16]> = tets
            .iter()
            .map(|t| {
                let mut p = [0usize; 16];
                for a in 0..4 {
                    for b in 0..4 {
                        p[4 * a + b] = find(t[a] as usize, t[b]);
                    }
                }
                p
            })
            .collect();
        let diag = (0..n).map(|i| find(i, i as u32)).collect();
        Ok(Core { n, tets: tets.to_vec(), grad, vol, row_ptr, col, pos, diag })
    }

    /// Recomputes shape-function gradients `grad` and element volumes `vol` in place after nodal coordinates change,
    /// preserving the CSR sparsity pattern.
    pub fn update_coords(&mut self, nodes: &[[f64; 3]]) -> Result<(), String> {
        if nodes.len() != self.n {
            return Err("Core::update_coords node count mismatch".into());
        }
        for (ei, t) in self.tets.iter().enumerate() {
            let p0 = nodes[t[0] as usize];
            let a = [sub3(nodes[t[1] as usize], p0), sub3(nodes[t[2] as usize], p0), sub3(nodes[t[3] as usize], p0)];
            let det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
            let scale = dot3(a[0], a[0]).max(dot3(a[1], a[1])).max(dot3(a[2], a[2])).powf(1.5);
            if det.abs() <= 1e-14 * scale {
                return Err(format!("degenerate tetrahedron {ei} after ALE morphing"));
            }
            let inv = [
                [
                    (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / det,
                    (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det,
                    (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det,
                ],
                [
                    (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / det,
                    (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det,
                    (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det,
                ],
                [
                    (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / det,
                    (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det,
                    (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det,
                ],
            ];
            let mut g = [[0.0; 3]; 4];
            for k in 0..3 {
                g[k + 1] = [inv[0][k], inv[1][k], inv[2][k]];
            }
            g[0] = [-(g[1][0] + g[2][0] + g[3][0]), -(g[1][1] + g[2][1] + g[3][1]), -(g[1][2] + g[2][2] + g[3][2])];
            self.grad[ei] = g;
            self.vol[ei] = det.abs() / 6.0;
        }
        Ok(())
    }

    /// Values of Σ_e c_e ∫ ∇N_a · ∇N_b dV on the CSR pattern (c: one coefficient per element).
    pub fn matrix(&self, c: &[f64]) -> Vec<f64> {
        let mut v = vec![0.0; self.col.len()];
        for (e, g) in self.grad.iter().enumerate() {
            let w = c[e] * self.vol[e];
            if w == 0.0 {
                continue;
            }
            for a in 0..4 {
                for b in 0..4 {
                    v[self.pos[e][4 * a + b]] += w * dot3(g[a], g[b]);
                }
            }
        }
        v
    }

    /// y = K x
    pub fn mul(&self, k: &[f64], x: &[f64], y: &mut [f64]) {
        for i in 0..self.n {
            let mut s = 0.0;
            for j in self.row_ptr[i]..self.row_ptr[i + 1] {
                s += k[j] * x[self.col[j] as usize];
            }
            y[i] = s;
        }
    }

    /// (K x)_i
    pub fn row_dot(&self, k: &[f64], x: &[f64], i: usize) -> f64 {
        (self.row_ptr[i]..self.row_ptr[i + 1]).map(|j| k[j] * x[self.col[j] as usize]).sum()
    }

    /// Solves K x = f on the free rows, x holding the imposed values on the `fixed` rows (Jacobi-preconditioned
    /// conjugate gradients). Returns the iteration count.
    pub fn solve(&self, k: &[f64], fixed: &[bool], f: &[f64], x: &mut [f64]) -> Result<usize, String> {
        if self.n >= AMG_MIN_NODES {
            return self.solve_amg(k, fixed, f, x);
        }
        let n = self.n;
        let mut r = vec![0.0; n];
        self.mul(k, x, &mut r);
        for i in 0..n {
            r[i] = if fixed[i] { 0.0 } else { f[i] - r[i] };
        }
        let minv: Vec<f64> =
            (0..n).map(|i| if fixed[i] || k[self.diag[i]] <= 0.0 { 0.0 } else { 1.0 / k[self.diag[i]] }).collect();
        let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
        // reference: the right-hand side of the free rows including the imposed values
        let r0 = norm(&r).max(1e-300);
        if norm(&r) == 0.0 {
            return Ok(0);
        }
        let mut z: Vec<f64> = r.iter().zip(&minv).map(|(a, m)| a * m).collect();
        let mut p = z.clone();
        let mut ap = vec![0.0; n];
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let max_it = 10 * n + 100;
        for it in 0..max_it {
            self.mul(k, &p, &mut ap);
            for i in 0..n {
                if fixed[i] {
                    ap[i] = 0.0;
                }
            }
            let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
            if pap <= 0.0 {
                return Err("the potential problem is singular (does every region touch an electrode?)".into());
            }
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            if norm(&r) <= PCG_TOL * r0 {
                return Ok(it + 1);
            }
            for i in 0..n {
                z[i] = r[i] * minv[i];
            }
            let rz2: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            let beta = rz2 / rz;
            rz = rz2;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
        }
        Err(format!("the potential solve did not converge in {max_it} iterations"))
    }

    /// Same contract as `solve` (tolerance `PCG_TOL` times the initial free-row residual, values of the `fixed`
    /// rows taken from `x`, returns the iteration count), with CG preconditioned by smoothed-aggregation AMG
    /// (`crate::pde`). Fixed rows and columns are eliminated symmetrically so CG and AMG apply.
    pub fn solve_amg(&self, k: &[f64], fixed: &[bool], f: &[f64], x: &mut [f64]) -> Result<usize, String> {
        use crate::pde::{Amg, AmgOptions, CsrMatrix, SolverOptions, cg};
        let n = self.n;
        let mut r = vec![0.0; n];
        self.mul(k, x, &mut r);
        let r0 = (0..n).filter(|&i| !fixed[i]).map(|i| (f[i] - r[i]).powi(2)).sum::<f64>().sqrt();
        if r0 == 0.0 {
            return Ok(0);
        }
        // Normalize free rows by their mean diagonal (typically O(eps_0 * h) ~ 1e-14) so free and
        // unit-diagonal fixed rows share O(1) scale inside AMG and CG.
        let mut diag_sum = 0.0;
        let mut diag_cnt = 0usize;
        for i in 0..n {
            if !fixed[i] {
                for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                    if self.col[p] as usize == i {
                        diag_sum += k[p].abs();
                        diag_cnt += 1;
                        break;
                    }
                }
            }
        }
        let scale = if diag_cnt > 0 && diag_sum > 0.0 { diag_sum / diag_cnt as f64 } else { 1.0 };
        let inv_scale = 1.0 / scale;
        let mut vals = k.to_vec();
        let mut b = f.to_vec();
        for i in 0..n {
            if fixed[i] {
                for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                    let j = self.col[p] as usize;
                    vals[p] = if i == j { 1.0 } else { 0.0 };
                }
                b[i] = x[i];
            } else {
                for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                    let j = self.col[p] as usize;
                    if fixed[j] {
                        b[i] -= vals[p] * x[j];
                        vals[p] = 0.0;
                    } else {
                        vals[p] *= inv_scale;
                    }
                }
                b[i] *= inv_scale;
            }
        }
        let a = CsrMatrix::new(n, n, self.row_ptr.clone(), self.col.iter().map(|&c| c as usize).collect(), vals)?;
        let amg = Amg::new(&a, &AmgOptions::default())
            .map_err(|e| format!("the potential problem is singular (does every region touch an electrode?): {e}"))?;
        let opts = SolverOptions { rtol: 0.0, atol: PCG_TOL * r0 * inv_scale, max_iter: 10 * n + 100, ..Default::default() };
        let s = cg(&a, &b, x, &amg, &opts);
        if !s.converged {
            return Err(format!(
                "the potential solve did not converge: {:?} after {} iterations",
                s.reason, s.iterations
            ));
        }
        Ok(s.iterations)
    }

    /// Field E = −∇V per element [V/m].
    pub fn field(&self, v: &[f64]) -> Vec<[f64; 3]> {
        self.tets
            .iter()
            .zip(&self.grad)
            .map(|(t, g)| {
                let mut e = [0.0; 3];
                for a in 0..4 {
                    let va = v[t[a] as usize];
                    for d in 0..3 {
                        e[d] -= g[a][d] * va;
                    }
                }
                e
            })
            .collect()
    }

    /// Element-averaged electric potential $V_e = \frac{1}{4}\sum_{a=0}^3 V_{t_e[a]}$ [V].
    pub fn elem_potential(&self, v: &[f64]) -> Vec<f64> {
        self.tets
            .iter()
            .map(|t| 0.25 * (v[t[0] as usize] + v[t[1] as usize] + v[t[2] as usize] + v[t[3] as usize]))
            .collect()
    }

    /// Conduction fields from nodal potential `v` [V] and per-element conductivity `sigma` [S/m]:
    /// returns `(E [V/m], J = σ E [A/m²], q_J = σ |E|² [W/m³], P_J = Σ q_J V_e [W])`.
    pub fn conduction_fields(&self, v: &[f64], sigma: &[f64]) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<f64>, f64) {
        let evec = self.field(v);
        let ne = evec.len();
        let mut jvec = Vec::with_capacity(ne);
        let mut q_joule = Vec::with_capacity(ne);
        let mut total_joule = 0.0;
        for (i, e) in evec.iter().enumerate() {
            let s = sigma.get(i).copied().unwrap_or(0.0);
            jvec.push([s * e[0], s * e[1], s * e[2]]);
            let q = s * dot3(*e, *e);
            q_joule.push(q);
            total_joule += q * self.vol[i];
        }
        (evec, jvec, q_joule, total_joule)
    }

    /// Lumped volume shares ∫N_i dV = V_e/4 of the elements `elems`, per node.
    pub fn node_volumes(&self, elems: &[u32]) -> Vec<(u32, f64)> {
        let mut acc: std::collections::BTreeMap<u32, f64> = Default::default();
        for e in elems {
            for k in self.tets[*e as usize] {
                *acc.entry(k).or_insert(0.0) += self.vol[*e as usize] / 4.0;
            }
        }
        acc.into_iter().collect()
    }
}

// =================================================================================================== time functions

/// Sample grid of a transient study for the tabulated time functions: step, count.
fn grid(t_end: f64, dt: f64, tau: f64) -> (f64, usize) {
    let t_end = t_end.max(1e-12);
    let mut h = dt.max(t_end / 20000.0);
    if tau.is_finite() && tau > 0.0 {
        h = h.min((tau / 20.0).max(t_end / 20000.0));
    }
    h = h.min(t_end / 200.0).max(t_end / 20000.0);
    let n = (1.02 * t_end / h).ceil() as usize + 1;
    (h, n)
}

/// Effective free charge of an injected charge g(t) that relaxes with τ: dh/dt = dg/dt − h/τ, h(0) = g(0).
/// Exact for g piecewise linear between the samples (τ = ∞: h = g; τ → 0: h → τ dg/dt).
pub fn relax_table(g: &FnSpec, tau: f64, t_end: f64, dt: f64) -> Vec<[f64; 2]> {
    let (h, n) = grid(t_end, dt, tau);
    let mut pts = Vec::with_capacity(n);
    let mut gp = g.eval(0.0);
    let mut y = gp;
    pts.push([0.0, y]);
    let decay = if tau.is_finite() { (-h / tau).exp() } else { 1.0 };
    for i in 1..n {
        let t = i as f64 * h;
        let gi = g.eval(t);
        if tau.is_finite() {
            let s = (gi - gp) / h;
            y = s * tau + (y - s * tau) * decay;
        } else {
            y += gi - gp;
        }
        gp = gi;
        pts.push([t, y]);
    }
    pts
}

/// dg/dt sampled on the study grid (central differences, one-sided at the ends).
pub fn rate_table(g: &FnSpec, t_end: f64, dt: f64) -> Vec<[f64; 2]> {
    let (h, n) = grid(t_end, dt, f64::INFINITY);
    let v: Vec<f64> = (0..n).map(|i| g.eval(i as f64 * h)).collect();
    (0..n)
        .map(|i| {
            let d = if n < 2 {
                0.0
            } else if i == 0 {
                (v[1] - v[0]) / h
            } else if i + 1 == n {
                (v[i] - v[i - 1]) / h
            } else {
                (v[i + 1] - v[i - 1]) / (2.0 * h)
            };
            [i as f64 * h, d]
        })
        .collect()
}

// =================================================================================================== part description

/// How a part is solved, by the distribution of its conductivity σ and permittivity ε.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// σ = 0 everywhere: Poisson problem with the free charge as given.
    Electrostatic,
    /// σ/ε the same in every element (τ = ε/σ): electrostatic field of the relaxed free charge, exact.
    Uniform { tau: f64 },
    /// σ/ε differs between regions (Maxwell–Wagner): Chrono's conductive dielectric (consistent rate term).
    Conductive,
}

/// An electrode (`voltage_bc` component) of the part.
#[derive(Clone, Debug)]
pub struct Electrode {
    pub comp: u32,
    pub name: String,
    /// local node ids
    pub nodes: Vec<u32>,
    /// imposed potential [V] (ignored when wired to a circuit pin)
    pub v: FnSpec,
    pub wired: bool,
    /// Chrono function of the potential (filled by `finish`; wired electrodes: a constant set every step)
    pub fid: i32,
}

/// A charge source (`space_charge` volume or `surface_charge` boundary area).
#[derive(Clone, Debug)]
pub struct Source {
    pub name: String,
    /// local node and its share [m³ or m²] of the unit density
    pub shares: Vec<(u32, f64)>,
    /// volume sources: the elements
    pub elems: Vec<u32>,
    /// volume [m³] or area [m²]
    pub size: f64,
    pub surface: bool,
    /// density [C/m³ or C/m²] as a function of time (cumulative injected charge when σ > 0)
    pub g: FnSpec,
}

/// Collects a part, its regions, electrodes and charge sources during assembly.
#[derive(Debug)]
pub struct Builder {
    pub comp_id: u32,
    pub name: String,
    pub part: i32,
    pub first: i32,
    pub nodes: Vec<[f64; 3]>,
    pub tets: Vec<[u32; 4]>,
    /// Boundary triangle faces `(elem_idx, [n0, n1, n2], outward_orient_sign)` pointing out of dielectric.
    pub bfaces: Vec<(u32, [u32; 3], f64)>,
    pub eps: Vec<f64>,
    pub sigma: Vec<f64>,
    /// Linear resistivity temperature coefficient α_T [1/K] in σ(T) = σ_0 / (1 + α_T·(T − T_ref)).
    pub sigma_tc: f64,
    /// Reference temperature T_ref [K] for σ_0.
    pub t_ref: f64,
    /// Enable Maxwell electrostatic surface pressure + ALE deformation coupling.
    pub electro_force: bool,
    pub electrodes: Vec<Electrode>,
    pub sources: Vec<Source>,
    pub regions: Vec<String>,
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn quat_conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quat_to_mat3(q: [f64; 4]) -> [[f64; 3]; 3] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n <= 1e-15 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ]
}

fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn extract_bfaces(nodes: &[[f64; 3]], tets: &[[u32; 4]], mesh: &crate::fe::Mesh) -> Vec<(u32, [u32; 3], f64)> {
    let orient_face = |elem: u32, tri: [u32; 3]| -> f64 {
        let tet = tets[elem as usize];
        let opp = tet.iter().copied().find(|v| !tri.contains(v)).unwrap_or(tet[0]);
        let p0 = nodes[tri[0] as usize];
        let p1 = nodes[tri[1] as usize];
        let p2 = nodes[tri[2] as usize];
        let n = cross3(sub3(p1, p0), sub3(p2, p0));
        if dot3(n, sub3(nodes[opp as usize], p0)) > 0.0 { -1.0 } else { 1.0 }
    };
    if !mesh.bfaces.is_empty() {
        return mesh
            .bfaces
            .iter()
            .filter(|b| b.nodes.len() >= 3 && (b.elem as usize) < tets.len())
            .map(|b| {
                let tri = [b.nodes[0], b.nodes[1], b.nodes[2]];
                (b.elem, tri, orient_face(b.elem, tri))
            })
            .collect();
    }
    let mut map: BTreeMap<[u32; 3], (u32, [u32; 3], usize)> = BTreeMap::new();
    for (ei, tet) in tets.iter().enumerate() {
        for &[i, j, k] in &[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] {
            let tri = [tet[i], tet[j], tet[k]];
            let mut key = tri;
            key.sort_unstable();
            map.entry(key).and_modify(|e| e.2 += 1).or_insert((ei as u32, tri, 1));
        }
    }
    map.into_values()
        .filter(|(_, _, count)| *count == 1)
        .map(|(elem, tri, _)| (elem, tri, orient_face(elem, tri)))
        .collect()
}

impl Builder {
    /// `first`: global id of local node 0; `pid`: Chrono part id; `eps` [F/m], `sigma` [S/m] of the part's material.
    pub fn new(
        name: &str,
        part: i32,
        first: i32,
        mesh: &crate::fe::Mesh,
        eps: f64,
        sigma: f64,
    ) -> Result<Builder, String> {
        let mut tets = Vec::with_capacity(mesh.elems.len());
        for e in &mesh.elems {
            if e.len() != 4 {
                return Err(format!("{name}: electrostatics needs linear tetrahedra (Tetra 4_P)"));
            }
            tets.push([e[0], e[1], e[2], e[3]]);
        }
        if !(eps > 0.0) || sigma < 0.0 {
            return Err(format!("{name}: the permittivity must be positive and the conductivity not negative"));
        }
        let bfaces = extract_bfaces(&mesh.nodes, &tets, mesh);
        let ne = tets.len();
        Ok(Builder {
            comp_id: 0,
            name: name.to_string(),
            part,
            first,
            nodes: mesh.nodes.clone(),
            tets,
            bfaces,
            eps: vec![eps; ne],
            sigma: vec![sigma; ne],
            sigma_tc: 0.0,
            t_ref: 293.15,
            electro_force: false,
            electrodes: vec![],
            sources: vec![],
            regions: vec![],
        })
    }

    /// Attaches component id and temperature-dependent conductivity parameters `sigma_tc` [1/K],
    /// `t_ref` [K] for thermo-electric Joule coupling:
    /// $\sigma(T) = \sigma_0 / \max(1 + \alpha_T (T - T_{\text{ref}}), 10^{-3})$.
    pub fn with_thermal(mut self, comp_id: u32, sigma_tc: f64, t_ref: f64) -> Self {
        self.comp_id = comp_id;
        self.sigma_tc = sigma_tc;
        self.t_ref = t_ref;
        self
    }

    /// Enables two-way Maxwell electrostatic surface pressure and ALE dielectric mesh morphing.
    pub fn with_electro_force(mut self, enable: bool) -> Self {
        self.electro_force = enable;
        self
    }

    /// Whether global node `g` belongs to the part.
    pub fn owns(&self, g: i32) -> bool {
        g >= self.first && ((g - self.first) as usize) < self.nodes.len()
    }

    fn local(&self, g: &[i32]) -> Vec<u32> {
        g.iter().filter(|n| self.owns(**n)).map(|n| (n - self.first) as u32).collect()
    }

    /// Material of the elements `elems` (local element ids, as `NodeSet::elems`) of a `dielectric_region`. Returns the
    /// region volume [m³].
    pub fn set_region(&mut self, name: &str, elems: &[i32], eps: f64, sigma: f64) -> Result<f64, String> {
        if !(eps > 0.0) || sigma < 0.0 {
            return Err(format!("{name}: the permittivity must be positive and the conductivity not negative"));
        }
        if elems.is_empty() {
            return Err(format!("{name}: the region contains no element"));
        }
        let mut volume = 0.0;
        for e in elems {
            let e = *e as usize;
            if e >= self.tets.len() {
                return Err(format!("{name}: element {e} is not in the part"));
            }
            self.eps[e] = eps;
            self.sigma[e] = sigma;
            let t = self.tets[e];
            let p = |k: usize| self.nodes[t[k] as usize];
            let (a, b, c) = (sub3(p(1), p(0)), sub3(p(2), p(0)), sub3(p(3), p(0)));
            volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                .abs()
                / 6.0;
        }
        self.regions.push(format!(
            "{name}: {} elements ({} m³), ε_r = {}, σ = {} S/m",
            elems.len(),
            crate::model::fmt_num(volume),
            crate::model::fmt_num(eps / EPS0),
            crate::model::fmt_num(sigma)
        ));
        Ok(volume)
    }

    /// Electrode on the global nodes `nodes` (a `voltage_bc` component).
    pub fn add_electrode(
        &mut self,
        comp: u32,
        name: &str,
        nodes: &[i32],
        v: FnSpec,
        wired: bool,
    ) -> Result<(), String> {
        let l = self.local(nodes);
        if l.is_empty() {
            return Err(format!("{name}: the electrode area contains no node of the part"));
        }
        self.electrodes.push(Electrode { comp, name: name.to_string(), nodes: l, v, wired, fid: -1 });
        Ok(())
    }

    /// Volume charge density ρ(t) [C/m³] on the elements `elems` (local ids).
    pub fn add_volume_charge(&mut self, name: &str, elems: &[i32], rho: FnSpec) -> Result<(), String> {
        let el: Vec<u32> = elems.iter().filter(|e| (**e as usize) < self.tets.len()).map(|e| *e as u32).collect();
        if el.is_empty() {
            return Err(format!("{name}: the region contains no element"));
        }
        let core_vol = |t: &[u32; 4]| -> f64 {
            let p = |k: usize| self.nodes[t[k] as usize];
            let (a, b, c) = (sub3(p(1), p(0)), sub3(p(2), p(0)), sub3(p(3), p(0)));
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0]))
                .abs()
                / 6.0
        };
        let mut acc: std::collections::BTreeMap<u32, f64> = Default::default();
        let mut size = 0.0;
        for e in &el {
            let t = self.tets[*e as usize];
            let v = core_vol(&t);
            size += v;
            for k in t {
                *acc.entry(k).or_insert(0.0) += v / 4.0;
            }
        }
        self.sources.push(Source {
            name: name.to_string(),
            shares: acc.into_iter().collect(),
            elems: el,
            size,
            surface: false,
            g: rho,
        });
        Ok(())
    }

    /// Surface charge density σ_s(t) [C/m²] on boundary facets (global node ids and area vector, as
    /// `NodeSet::facets`); lumped equally on the facet nodes.
    pub fn add_surface_charge(
        &mut self,
        name: &str,
        facets: &[(Vec<i32>, [f64; 3])],
        sigma_s: FnSpec,
    ) -> Result<(), String> {
        let mut acc: std::collections::BTreeMap<u32, f64> = Default::default();
        let mut size = 0.0;
        for (nodes, a) in facets {
            let l = self.local(nodes);
            if l.is_empty() {
                continue;
            }
            let area = dot3(*a, *a).sqrt();
            size += area;
            for k in &l {
                *acc.entry(*k).or_insert(0.0) += area / l.len() as f64;
            }
        }
        if acc.is_empty() {
            return Err(format!("{name}: the area contains no boundary face of the part"));
        }
        self.sources.push(Source {
            name: name.to_string(),
            shares: acc.into_iter().collect(),
            elems: vec![],
            size,
            surface: true,
            g: sigma_s,
        });
        Ok(())
    }

    /// Mode of the part from its materials.
    pub fn mode(&self) -> Mode {
        if self.sigma.iter().all(|s| *s == 0.0) {
            return Mode::Electrostatic;
        }
        let r0 = self.sigma[0] / self.eps[0];
        if self.sigma.iter().zip(&self.eps).all(|(s, e)| ((s / e) - r0).abs() <= 1e-12 * r0) {
            return Mode::Uniform { tau: 1.0 / r0 };
        }
        Mode::Conductive
    }
}

/// An output channel of the part: component, channel name, unit, quantity.
#[derive(Clone, Debug)]
pub struct ChannelSpec {
    pub comp: String,
    pub name: String,
    pub unit: &'static str,
    pub q: Quantity,
}

/// Quantities of [`Post::eval`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Quantity {
    /// stored energy ½∫ε|E|² [J]
    Energy,
    /// largest element |E| [V/m]
    EMax,
    /// volume mean of |E| [V/m]
    EMean,
    /// volume-weighted mean electric field components Ex, Ey, Ez [V/m]
    EXMean,
    EYMean,
    EZMean,
    /// minimum, maximum, and volume-weighted mean electric potential V [V]
    VMin,
    VMax,
    VMean,
    /// ∫σ|E|² [W]
    Joule,
    /// largest and volume-weighted mean conduction current density |J| = σ|E| [A/m²]
    JMax,
    JMean,
    /// volume-weighted mean conduction current density components Jx, Jy, Jz [A/m²]
    JXMean,
    JYMean,
    JZMean,
    /// largest and volume-weighted mean volumetric Joule power density q_J = σ|E|² [W/m³]
    JouleDensityMax,
    JouleDensityMean,
    /// free charge in the dielectric [C]: injected charge and the interface (Maxwell–Wagner) charge brought by
    /// conduction, from Gauss's law over the part: −Σ_k Q_k
    FreeCharge,
    /// charge of electrode k [C]
    Charge(usize),
    /// current from electrode k into the part (conduction + displacement) [A]
    Current(usize),
    /// conduction current from electrode k into the part [A]
    Conduction(usize),
    /// mean potential of electrode k [V]
    Potential(usize),
    /// potential imposed on electrode k: V(t), or the circuit node voltage of a wired electrode [V]
    Imposed(usize),
    /// Maxwell capacitance matrix entry [F]
    Cap(usize, usize),
    /// two-terminal capacitance −C_01 [F] (instantaneous: the permittivity operator)
    Cap2,
    /// two-terminal relaxed (DC) capacitance [F]: charge of the steady conduction state per volt (conductive parts)
    CapDc2,
    /// charge of electrode 0 per potential difference to electrode 1, Q_0 / (V_0 − V_1) [F] (instantaneous
    /// capacitance while the difference is 0)
    Ratio2,
    /// conductance matrix entry [S]
    Cond(usize, usize),
    /// two-terminal conductance −G_01 [S]
    Cond2,
    /// relaxation time ε/σ (uniform parts) [s]
    Tau,
    /// applied density of source s [C/m³ or C/m²]
    Applied(usize),
    /// effective (relaxed) density of source s
    Effective(usize),
    /// charge of source s [C]
    SourceCharge(usize),
    /// volume-weighted mean effective conductivity σ(T) [S/m]
    ConductivityMean,
    /// volume-weighted mean coupled temperature T [K]
    CoupledTemp,
    /// Maxwell electrostatic force component on active mechanically-coupled electrode [N]
    ActiveForce(usize),
    /// Maxwell electrostatic force component on electrode k [N]
    ElecForce(usize, usize),
    /// Maxwell electrostatic force magnitude on electrode k [N]
    ElecForceMag(usize),
}

/// Metadata of a thermal FE solid part registered during assembly so co-located conducting
/// electrostatic parts can transfer volumetric Joule heat $q''' = \sigma(T) |\mathbf{E}|^2$
/// [W/m³] and read back per-element temperatures $T_e$ [K].
#[derive(Clone, Debug)]
pub struct ThermalFePart {
    pub comp_id: u32,
    pub name: String,
    /// Multiphysics solid handle (`Some(mp_id)`), or `None` for scalar `Tetra 4_P` heat conduction.
    pub mp: Option<i32>,
    /// Global node id of local node 0 (scalar thermal parts; `0` for multiphysics parts).
    pub first: i32,
    pub nodes: Vec<[f64; 3]>,
    pub elems: Vec<Vec<u32>>,
    pub elem_vols: Vec<f64>,
}

/// Volumetric Joule-heat and temperature link between a conducting electrostatic FE part and a
/// co-located thermal FE part (scalar `Tetra 4_P` or multiphysics `ChFEModel*`).
#[derive(Debug)]
pub struct FeThermalLink {
    pub target_name: String,
    pub mp: Option<i32>,
    pub first: i32,
    pub n_nodes: usize,
    /// Thermal element node connectivity (local node indices).
    pub th_elems: Vec<Vec<u32>>,
    /// Volume of each thermal element [m³].
    pub th_elem_vols: Vec<f64>,
    /// For each electrostatic element `e`, index of the co-located thermal element receiving its Joule heat.
    pub electro_to_th_elem: Vec<Option<usize>>,
    /// Multiphysics thermal parts: settable `ChFunctionConst` per active thermal element (`q'''` [W/m³]).
    pub elem_fns: Vec<(usize, i32)>,
    /// Scalar thermal parts: settable `ChFunctionConst` per active thermal node (lumped nodal power `Q_i` [W]).
    pub node_fns: Vec<(usize, i32)>,
    /// Preallocated node index list for `mp_nodes_temp_subset`.
    pub mp_node_ids: Vec<i32>,
    /// Scratch buffer for reading multiphysics nodal temperatures.
    pub temp_buf: Vec<f64>,
}

// =================================================================================================== results

/// Full electrostatic / electro-quasistatic field snapshot at a single time instant:
///
/// * Nodal electric potential $V$ [V] and element-averaged potential $V_e = \frac{1}{4}\sum_a V_{t_a}$ [V].
/// * Per-element electric field $\mathbf{E} = -\nabla V$ [V/m] and magnitude $|\mathbf{E}|$ [V/m].
/// * In conducting regions ($\sigma > 0$), per-element conduction current density
///   $\mathbf{J} = \sigma \mathbf{E}$ [A/m²], volumetric Joule power density
///   $q_J = \sigma |\mathbf{E}|^2$ [W/m³], and total Joule power $P_J = \int \sigma |\mathbf{E}|^2\,dV$ [W].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ElectroFieldSnapshot {
    pub t: f64,
    pub nodal_potential: Vec<f32>,
    pub elem_potential: Vec<f32>,
    pub elem_e: Vec<[f32; 3]>,
    pub elem_e_mag: Vec<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elem_j: Vec<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elem_joule_density: Vec<f32>,
    pub total_joule_power: f64,
    pub stored_energy: f64,
}

#[derive(Debug, Default)]
struct Frame {
    t: f64,
    v: Vec<f64>,
    v_elem: Vec<f64>,
    evec: Vec<[f64; 3]>,
    emag: Vec<f64>,
    jvec: Vec<[f64; 3]>,
    jmag: Vec<f64>,
    q_joule: Vec<f64>,
    energy: f64,
    joule: f64,
    emax: f64,
    emean: f64,
    e_vec_mean: [f64; 3],
    v_min: f64,
    v_max: f64,
    v_mean: f64,
    j_max: f64,
    j_mean: f64,
    j_vec_mean: [f64; 3],
    q_joule_max: f64,
    q_joule_mean: f64,
    q: Vec<f64>,
    cond: Vec<f64>,
    cur: Vec<f64>,
    pot: Vec<f64>,
    elec_forces: Vec<[f64; 3]>,
}

/// Boundary triangle belonging to an electrode (`electro_force` traction integration).
#[derive(Clone, Copy, Debug)]
struct ElectrodeFace {
    elem: usize,
    nodes: [u32; 3],
    sign: f64,
}

/// Mechanical structure target attached to an electrode's `mech` interface.
#[derive(Debug)]
enum MechTarget {
    Ground,
    Body {
        bid: i32,
        pos0: [f64; 3],
        q0: [f64; 4],
        fns: [i32; 6],
    },
    FeSet {
        set: Arc<NodeSet>,
        /// Mapping from local electrode node index (`u32`) to `(struct_idx, weight)`
        node_map: Vec<(u32, Vec<(usize, f64)>)>,
        q0: Vec<[f64; 4]>,
    },
    Node {
        nid: i32,
        pos0: [f64; 3],
    },
}

/// Live ALE-deformed geometry, updated capacitance/permittivity operators, and mechanical loads.
#[derive(Debug)]
struct DynElectroGeom {
    core: Core,
    nodes0: Vec<[f64; 3]>,
    nodes_cur: Vec<[f64; 3]>,
    base_det: Vec<f64>,
    k_lap: Vec<f64>,
    k_eps: Vec<f64>,
    cap: Vec<Vec<f64>>,
    cond: Vec<Vec<f64>>,
    cap_dc: Vec<Vec<f64>>,
    last_u: Vec<[f64; 3]>,
    last_static_nodes: Vec<[f64; 3]>,
    morphed: bool,
    geom_dirty: bool,
    mech_targets: Vec<Option<MechTarget>>,
    active_elec: usize,
    elec_forces: Vec<[f64; 3]>,
    clamped_noted: bool,
}

#[derive(Debug, Default)]
struct State {
    frame: Option<Frame>,
    /// time and Σ(K_ε V) of the electrodes at the previous distinct time (displacement currents)
    prev: Option<(f64, Vec<f64>)>,
    /// per-element temperature [K]
    elem_temp: Vec<f64>,
    /// effective per-element conductivity σ(T) [S/m]
    sigma_cur: Vec<f64>,
    /// effective conduction matrix K_σ(T) on CSR sparsity pattern
    k_sig_cur: Vec<f64>,
    /// true when conductivity changed since `frame` was cached
    sigma_dirty: bool,
    /// volume-weighted mean effective conductivity [S/m] and mean temperature [K]
    sigma_mean: f64,
    temp_mean: f64,
    /// cached conductance matrix G(T) [S] when `sigma_tc != 0`, invalidated when `sigma_cur` changes
    cond_cur: Option<Vec<Vec<f64>>>,
    /// thermal network `Ext` slot when `fe_solid.heat` is wired to a lumped thermal network
    heat_ext: Option<usize>,
    /// co-located thermal FE parts receiving volumetric Joule heat and returning element temperatures
    fe_links: Vec<FeThermalLink>,
    /// Live ALE geometry & mechanical force state when `electro_force` is enabled
    dyn_geom: Option<Box<DynElectroGeom>>,
}

/// Port model for the circuit coupling.
#[derive(Clone, Debug)]
pub struct Port {
    pub electrodes: Vec<Electrode>,
    /// Maxwell capacitance matrix [F]
    pub c: Vec<Vec<f64>>,
    /// conductance matrix [S] (zeros without conduction)
    pub g: Vec<Vec<f64>>,
    /// current drawn by electrode k from the circuit because of the time-varying sources: Q_ρ dg/dt [A]
    pub induced: Vec<Option<FnSpec>>,
    /// relaxation modes of a conductive part with several relaxation times (empty otherwise): with them the port
    /// admittance is Y(s) = s C + G + Σ_m (f_m f_mᵀ / λ_m) s / (s + λ_m), `g` being the DC conductance
    pub modes: Vec<PortMode>,
    /// exact for electrostatic and uniform parts, and for conductive parts with their relaxation modes; without the
    /// modes a conductive part is approximated by C ∥ G
    pub exact: bool,
    /// largest shunt conductance to ground [S] that the circuit may add at the port's nodes (its GMIN regularization)
    /// without changing the port's response: 1e-9 of the smallest admittance the port shows over the run (C_kk / t_end,
    /// the mode conductances f fᵀ/λ). A fixed GMIN of 1 pS would dominate a part of tens of fF that relaxes in seconds.
    pub gmin: f64,
}

/// One relaxation mode of the circuit port of a conductive part: the admittance term
/// (f fᵀ / λ) s / (s + λ), i.e. a series R-C branch of capacitance f fᵀ / λ² and time constant 1/λ seen through the
/// electrode weights f (Σ_k f_k = 0: the mode moves charge between the electrodes).
#[derive(Clone, Debug)]
pub struct PortMode {
    /// relaxation rate λ = 1/τ [1/s]
    pub lambda: f64,
    /// electrode weights f_k [S]
    pub f: Vec<f64>,
    /// faster than a tenth of the time step: stamped as its capacitance alone (relaxed within every step)
    pub lumped: bool,
}

/// Reduced-order port of a conductive part (result of [`reduce_port`]).
#[derive(Clone, Debug, Default)]
pub struct ReducedPort {
    pub modes: Vec<PortMode>,
    /// DC conductance matrix of the reduced model, G_∞ − Σ_m f_m f_mᵀ / λ_m [S]
    pub g_dc: Vec<Vec<f64>>,
    /// relaxed capacitance matrix of the reduced model, C_inst + Σ_m f_m f_mᵀ / λ_m² [F]
    pub c_dc: Vec<Vec<f64>>,
    /// conductance of the instantaneous (electrostatic) potentials, Xᵀ K_σ X [S]
    pub g_inf: Vec<Vec<f64>>,
    /// expansion points, basis vectors and CG iterations
    pub points: usize,
    pub basis: usize,
    pub iterations: usize,
    /// the basis reached its size limit before all expansion points were used (accuracy not guaranteed)
    pub capped: bool,
}

/// Eigenvalues and eigenvectors (columns of the second result) of a symmetric matrix, cyclic Jacobi rotations.
fn sym_eigen(mut a: Vec<Vec<f64>>) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let mut v: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect()).collect();
    for _ in 0..100 {
        let off: f64 = (0..n).flat_map(|p| (p + 1..n).map(move |q| (p, q))).map(|(p, q)| a[p][q] * a[p][q]).sum();
        let all: f64 = a.iter().flatten().map(|x| x * x).sum();
        if off <= 1e-30 * all || off == 0.0 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q] == 0.0 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i][i]).collect(), v)
}

/// Reduced-order circuit port of a conductive part. With the electrostatic unit-potential
/// solutions X (columns `xs`, the instantaneous response), the free-node relaxation w of the field obeys
/// K_ε ẇ + K_σ w = −F u with F = (K_σ X) on the free rows, and the port admittance is
///     Y(s) = s C_inst + G_∞ − Fᵀ (K_σ + s K_ε)⁻¹ F,   C_inst = Xᵀ K_ε X,   G_∞ = Xᵀ K_σ X.
/// The relaxation is projected on the rational Krylov space of (K_σ + s_k K_ε)⁻¹ F at points s_k from the
/// regularization rate η (DC) over [1/(10 t_end), 10/Δt] (two per decade, one with more than four electrodes) and
/// the element rates σ/ε, K_ε-orthonormalized; the congruence keeps the reduced system passive and matches Y and
/// dY/ds at every point. The modes of the reduced pencil give the Foster form
///     Y(s) = s C_inst + G_dc + Σ_m (f_m f_mᵀ / λ_m) s / (s + λ_m).
/// `rates`: distinct element rates σ/ε [1/s].
pub fn reduce_port(
    core: &Core,
    k_eps: &[f64],
    k_sig: &[f64],
    fixed: &[bool],
    xs: &[Vec<f64>],
    rates: &[f64],
    eta: f64,
    dt: f64,
    t_end: f64,
) -> Result<ReducedPort, String> {
    const MAX_BASIS: usize = 160;
    let n = core.n;
    let ne = xs.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    // drive F and the instantaneous conductance
    let mut fcols: Vec<Vec<f64>> = Vec::with_capacity(ne);
    let mut g_inf = vec![vec![0.0; ne]; ne];
    let mut y = vec![0.0; n];
    for j in 0..ne {
        core.mul(k_sig, &xs[j], &mut y);
        for k in 0..ne {
            g_inf[k][j] = dot(&xs[k], &y);
        }
        let mut f = y.clone();
        for i in 0..n {
            if fixed[i] {
                f[i] = 0.0;
            }
        }
        fcols.push(f);
    }
    for k in 0..ne {
        for j in 0..k {
            let m = 0.5 * (g_inf[k][j] + g_inf[j][k]);
            g_inf[k][j] = m;
            g_inf[j][k] = m;
        }
    }
    // expansion points
    let dt = dt.max(1e-300);
    let hi = 10.0 / dt;
    let lo = (1.0 / (10.0 * t_end.max(dt))).min(hi);
    let per_decade = if ne <= 4 { 2.0 } else { 1.0 };
    let k = ((hi / lo).log10() * per_decade).ceil().max(1.0) as usize + 1;
    let mut pts: Vec<f64> = vec![eta];
    for i in 0..k {
        pts.push(if k > 1 { lo * (hi / lo).powf(i as f64 / (k - 1) as f64) } else { lo });
    }
    pts.extend(rates.iter().filter(|r| **r > eta && **r < hi).take(8).copied());
    pts.retain(|p| *p > 0.0 && p.is_finite());
    pts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-6 * b.abs());
    // K_ε-orthonormal basis (two Gram–Schmidt passes, deflation of dependent vectors)
    let mut basis: Vec<Vec<f64>> = vec![];
    let mut kbasis: Vec<Vec<f64>> = vec![];
    let mut its = 0;
    let mut capped = false;
    let mut kz = vec![0.0; n];
    'points: for sp in &pts {
        let ks: Vec<f64> = k_sig.iter().zip(k_eps).map(|(a, b)| a + sp * b).collect();
        for f in &fcols {
            if f.iter().all(|v| *v == 0.0) {
                continue;
            }
            if basis.len() >= MAX_BASIS {
                capped = true;
                break 'points;
            }
            let mut z = vec![0.0; n];
            its += core.solve(&ks, fixed, f, &mut z)?;
            core.mul(k_eps, &z, &mut kz);
            let n0 = dot(&z, &kz).max(0.0).sqrt();
            if n0 == 0.0 {
                continue;
            }
            for _ in 0..2 {
                for (v, kv) in basis.iter().zip(&kbasis) {
                    let c = dot(kv, &z);
                    for i in 0..n {
                        z[i] -= c * v[i];
                    }
                }
            }
            core.mul(k_eps, &z, &mut kz);
            let nz = dot(&z, &kz).max(0.0).sqrt();
            if nz <= 1e-8 * n0 {
                continue;
            }
            for i in 0..n {
                z[i] /= nz;
                kz[i] /= nz;
            }
            basis.push(z);
            kbasis.push(kz.clone());
        }
    }
    let r = basis.len();
    let mut out = ReducedPort {
        g_dc: g_inf.clone(),
        c_dc: vec![],
        g_inf,
        points: pts.len(),
        basis: r,
        iterations: its,
        capped,
        modes: vec![],
    };
    // reduced pencil (K_σ, I) and drive
    let mut a = vec![vec![0.0; r]; r];
    for j in 0..r {
        core.mul(k_sig, &basis[j], &mut kz);
        for i in 0..=j {
            let v = dot(&basis[i], &kz);
            a[i][j] = v;
            a[j][i] = v;
        }
    }
    let fr: Vec<Vec<f64>> = basis.iter().map(|v| fcols.iter().map(|f| dot(v, f)).collect()).collect();
    let (lam, psi) = sym_eigen(a);
    // significance: contribution to the relaxed capacitance or to the high-frequency conductance
    let mut c_inst = vec![vec![0.0; ne]; ne];
    for j in 0..ne {
        core.mul(k_eps, &xs[j], &mut kz);
        for k in 0..ne {
            c_inst[k][j] = dot(&xs[k], &kz);
        }
    }
    let cscale = (0..ne).map(|k| c_inst[k][k]).fold(0.0f64, f64::max);
    let gscale = (0..ne).map(|k| out.g_inf[k][k]).fold(0.0f64, f64::max);
    out.c_dc = c_inst;
    for m in 0..r {
        let l = lam[m];
        if !(l > 1e-12 * hi) {
            continue;
        }
        let f: Vec<f64> = (0..ne).map(|j| (0..r).map(|i| psi[i][m] * fr[i][j]).sum()).collect();
        let ff: f64 = f.iter().map(|x| x * x).sum();
        if ff / (l * l) <= 1e-10 * cscale && ff / l <= 1e-10 * gscale {
            continue;
        }
        for k in 0..ne {
            for j in 0..ne {
                out.g_dc[k][j] -= f[k] * f[j] / l;
                out.c_dc[k][j] += f[k] * f[j] / (l * l);
            }
        }
        out.modes.push(PortMode { lambda: l, f, lumped: 1.0 / l < 0.1 * dt });
    }
    out.modes.sort_by(|a, b| a.lambda.partial_cmp(&b.lambda).unwrap());
    Ok(out)
}

/// Result evaluation of one electrostatics part.
pub struct Post {
    pub comp_id: u32,
    pub name: String,
    pub first: i32,
    pub mode: Mode,
    pub static_study: bool,
    /// transient study: the field starts from a consistent electrostatic solution
    pub transient: bool,
    pub electrodes: Vec<Electrode>,
    pub sources: Vec<Source>,
    core: Core,
    nodes: Vec<[f64; 3]>,
    k_eps: Vec<f64>,
    k_sig: Vec<f64>,
    eps: Vec<f64>,
    sigma: Vec<f64>,
    /// Linear resistivity temperature coefficient α_T [1/K] in σ(T) = σ_0 / (1 + α_T·(T − T_ref)).
    pub sigma_tc: f64,
    /// Reference temperature T_ref [K] at which `sigma` is specified.
    pub t_ref: f64,
    /// True when Maxwell electrostatic surface traction + ALE mesh morphing is enabled.
    pub electro_force: bool,
    /// Boundary triangles owned by each electrode for Maxwell surface traction integration.
    elec_faces: Vec<Vec<ElectrodeFace>>,
    /// node → electrode (the last electrode wins where areas share nodes)
    owner: Vec<Option<usize>>,
    /// per source: effective density tables per relaxation time (bits of τ) for the conductive mode, or one table
    eff: Vec<Vec<(u64, Vec<[f64; 2]>)>>,
    /// element relaxation times (∞ for σ = 0)
    tau_e: Vec<f64>,
    /// node relaxation time: the smallest of its elements (surface sources)
    tau_n: Vec<f64>,
    pub cap: Vec<Vec<f64>>,
    pub cond: Vec<Vec<f64>>,
    /// relaxed (DC) capacitance matrix [F]: electrode charges of the steady conduction state (conductive mode only)
    pub cap_dc: Vec<Vec<f64>>,
    /// reduced-order circuit port of a conductive part wired to a circuit (`reduce_port`): relaxation modes and the
    /// DC conductance of the reduced model
    pub port_modes: Vec<PortMode>,
    pub port_g: Vec<Vec<f64>>,
    /// charges induced on the grounded electrodes by the unit density of each source [C per C/m³ or C/m²]
    pub induced: Vec<Vec<f64>>,
    t_end: f64,
    dt: f64,
    state: Mutex<State>,
}

impl std::fmt::Debug for Post {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "electrostatics part {} ({} nodes, {} elements, {:?})",
            self.name,
            self.core.n,
            self.core.tets.len(),
            self.mode
        )
    }
}

/// What `finish` made: the evaluator, its channels and log lines.
pub struct Finished {
    pub post: Arc<Post>,
    pub channels: Vec<ChannelSpec>,
    pub log: Vec<String>,
}

fn chrono_fn(sim: &mut Sim, f: &FnSpec) -> Result<i32, String> {
    let (k, p) = f.to_chrono();
    sim.function(k, &p)
}

impl Builder {
    /// Sets up Chrono (materials, electrodes, charge loads, initial field) and the result evaluator.
    pub fn finish(mut self, sim: &mut Sim, study: &Study) -> Result<Finished, String> {
        let name = self.name.clone();
        if self.electrodes.is_empty() {
            return Err(format!("{name}: an electrostatics part needs at least one Electrode (Electric Potential)"));
        }
        let core = Core::new(&self.nodes, &self.tets).map_err(|e| format!("{name}: {e}"))?;
        let mode = self.mode();
        let stat = study.kind == StudyKind::Static;
        let transient = study.kind == StudyKind::Transient;
        let mut log = vec![];
        for r in &self.regions {
            log.push(format!("{name}: region {r}"));
        }
        let ne = core.tets.len();
        let tau_e: Vec<f64> =
            (0..ne).map(|e| if self.sigma[e] > 0.0 { self.eps[e] / self.sigma[e] } else { f64::INFINITY }).collect();
        let mut tau_n = vec![f64::INFINITY; core.n];
        for (e, t) in core.tets.iter().enumerate() {
            for k in t {
                tau_n[*k as usize] = tau_n[*k as usize].min(tau_e[e]);
            }
        }
        match mode {
            Mode::Electrostatic => log.push(format!("{name}: electrostatics (no conduction)")),
            Mode::Uniform { tau } => log.push(format!(
                "{name}: leaky dielectric, uniform relaxation time τ = ε/σ = {} s",
                crate::model::fmt_num(tau)
            )),
            Mode::Conductive => {
                let (lo, hi) = tau_e
                    .iter()
                    .fold((f64::INFINITY, 0.0f64), |(a, b), t| (a.min(*t), if t.is_finite() { b.max(*t) } else { b }));
                let n_cond = tau_e.iter().filter(|t| t.is_finite()).count();
                let range = if hi > lo * (1.0 + 1e-9) {
                    format!("{} … {} s", crate::model::fmt_num(lo), crate::model::fmt_num(hi))
                } else {
                    format!("{} s", crate::model::fmt_num(lo))
                };
                log.push(format!(
                    "{name}: conductive dielectric (several materials): ε/σ of the conducting elements {range} ({n_cond} of {ne} elements conduct). \
                     These are local values: the interface (Maxwell–Wagner) charge between materials builds up with the time constants of the \
                     whole arrangement (two layers in series: (ε1 d2 + ε2 d1)/(σ1 d2 + σ2 d1))"
                ));
            }
        }
        let k_eps = core.matrix(&self.eps);
        let k_sig = core.matrix(&self.sigma);

        // ------------------------------------------------------------ Chrono materials
        let eta = match mode {
            Mode::Conductive => {
                ETA_REL * tau_e.iter().filter(|t| t.is_finite()).map(|t| 1.0 / t).fold(f64::INFINITY, f64::min)
            }
            _ => 0.0,
        };
        if mode == Mode::Conductive && stat {
            // DC conduction field; insulating regions keep a small permittivity share so that their potential is the
            // Laplace / Poisson solution between the conductors
            let coef: Vec<f64> = (0..ne).map(|e| self.sigma[e] + eta * self.eps[e]).collect();
            sim.scalar_part_materials(self.part, &coef, &self.sigma, 0).map_err(|e| format!("{name}: {e}"))?;
            log.push(format!(
                "{name}: static analysis = steady conduction field (free charge of the conducting regions relaxed)"
            ));
        } else if mode == Mode::Conductive {
            sim.scalar_part_materials(self.part, &self.eps, &self.sigma, 1).map_err(|e| format!("{name}: {e}"))?;
        } else {
            sim.scalar_part_materials(self.part, &self.eps, &self.sigma, 0).map_err(|e| format!("{name}: {e}"))?;
        }
        if let (Mode::Uniform { .. }, true) = (mode, stat) {
            if !self.sources.is_empty() {
                log.push(format!(
                    "{name}: static analysis = steady state: the free charge has relaxed (space charge omitted)"
                ));
            }
        }

        // ------------------------------------------------------------ electrodes
        let mut owner: Vec<Option<usize>> = vec![None; core.n];
        for (k, el) in self.electrodes.iter().enumerate() {
            for n in &el.nodes {
                if let Some(o) = owner[*n as usize] {
                    if o != k {
                        log.push(format!(
                            "{name}: electrodes '{}' and '{}' share nodes; '{}' imposes them",
                            self.electrodes[o].name, el.name, el.name
                        ));
                    }
                }
                owner[*n as usize] = Some(k);
            }
        }
        for el in self.electrodes.iter_mut() {
            el.fid = if el.wired { sim.function(0, &[0.0])? } else { chrono_fn(sim, &el.v)? };
        }
        for (i, o) in owner.iter().enumerate() {
            if let Some(k) = o {
                sim.node_potential_bc(self.first + i as i32, 1.0, self.electrodes[*k].fid)?;
            }
        }
        let fixed: Vec<bool> = owner.iter().map(|o| o.is_some()).collect();

        // ------------------------------------------------------------ charge sources
        let (t_end, dt) =
            (study.t_end.max(0.0), if study.dt > 0.0 { study.dt } else { study.t_end.max(1e-9) / 1000.0 });
        let mut eff: Vec<Vec<(u64, Vec<[f64; 2]>)>> = vec![];
        for s in &self.sources {
            // distinct relaxation times seen by the source
            let mut taus: Vec<f64> = match mode {
                Mode::Electrostatic => vec![f64::INFINITY],
                Mode::Uniform { tau } => vec![tau],
                Mode::Conductive => {
                    if s.surface {
                        s.shares.iter().map(|(n, _)| tau_n[*n as usize]).collect()
                    } else {
                        s.elems.iter().map(|e| tau_e[*e as usize]).collect()
                    }
                }
            };
            taus.sort_by(|a, b| a.partial_cmp(b).unwrap());
            taus.dedup();
            let tabs = if transient {
                taus.iter().map(|t| (t.to_bits(), relax_table(&s.g, *t, t_end, dt))).collect()
            } else {
                vec![]
            };
            eff.push(tabs);
        }
        for (si, s) in self.sources.iter().enumerate() {
            let sname = &s.name;
            match (mode, stat) {
                (Mode::Electrostatic, _) => {
                    let f = chrono_fn(sim, &s.g)?;
                    for (n, w) in &s.shares {
                        sim.node_scalar_bc(self.first + *n as i32, false, *w, f)?;
                    }
                }
                (Mode::Uniform { .. }, true) => {}
                (Mode::Uniform { .. }, false) => {
                    let f = chrono_fn(sim, &FnSpec::Table { pts: eff[si][0].1.clone() })?;
                    for (n, w) in &s.shares {
                        sim.node_scalar_bc(self.first + *n as i32, false, *w, f)?;
                    }
                }
                (Mode::Conductive, true) => {
                    // charge trapped in the insulating regions, on the scale of the regularized operator
                    let f = chrono_fn(sim, &s.g)?;
                    let shares: Vec<(u32, f64)> = if s.surface {
                        s.shares.iter().filter(|(n, _)| !tau_n[*n as usize].is_finite()).cloned().collect()
                    } else {
                        let ins: Vec<u32> =
                            s.elems.iter().filter(|e| !tau_e[**e as usize].is_finite()).cloned().collect();
                        core.node_volumes(&ins)
                    };
                    for (n, w) in shares {
                        sim.node_scalar_bc(self.first + n as i32, false, eta * w, f)?;
                    }
                }
                (Mode::Conductive, false) => {
                    // injected current: rate of the charge; the charge present at t = 0 is in the initial field
                    let f = chrono_fn(sim, &s.g)?;
                    for (n, w) in &s.shares {
                        sim.node_scalar_rate_load(self.first + *n as i32, *w, f)?;
                    }
                }
            }
            log.push(format!(
                "{name}: {} '{sname}' on {} {}",
                if s.surface { "surface charge" } else { "space charge" },
                crate::model::fmt_num(s.size),
                if s.surface { "m²" } else { "m³" }
            ));
        }

        let vol_tot: f64 = core.vol.iter().sum();
        let sigma_mean0 = if vol_tot > 0.0 {
            self.sigma.iter().zip(&core.vol).map(|(s, v)| s * v).sum::<f64>() / vol_tot
        } else {
            0.0
        };
        let ne_el_init = self.electrodes.len();
        let mut elec_faces = vec![Vec::new(); ne_el_init];
        if self.electro_force {
            for &(elem, tri, sign) in &self.bfaces {
                let o0 = owner[tri[0] as usize];
                if let Some(k) = o0
                    && owner[tri[1] as usize] == Some(k)
                    && owner[tri[2] as usize] == Some(k)
                {
                    elec_faces[k].push(ElectrodeFace { elem: elem as usize, nodes: tri, sign });
                }
            }
        }
        let init_state = State {
            frame: None,
            prev: None,
            elem_temp: vec![self.t_ref; ne],
            sigma_cur: self.sigma.clone(),
            k_sig_cur: k_sig.clone(),
            sigma_dirty: false,
            sigma_mean: sigma_mean0,
            temp_mean: self.t_ref,
            cond_cur: None,
            heat_ext: None,
            fe_links: vec![],
            dyn_geom: None,
        };
        let mut post = Post {
            comp_id: self.comp_id,
            name: name.clone(),
            first: self.first,
            mode,
            static_study: stat,
            transient,
            electrodes: self.electrodes,
            sources: self.sources,
            core,
            nodes: self.nodes,
            k_eps,
            k_sig,
            eps: self.eps,
            sigma: self.sigma,
            sigma_tc: self.sigma_tc,
            t_ref: self.t_ref,
            electro_force: self.electro_force,
            elec_faces,
            owner,
            eff,
            tau_e,
            tau_n,
            cap: vec![],
            cond: vec![],
            cap_dc: vec![],
            port_modes: vec![],
            port_g: vec![],
            induced: vec![],
            t_end,
            dt,
            state: Mutex::new(init_state),
        };

        // ------------------------------------------------------------ port matrices
        let ne_el = post.electrodes.len();
        if ne_el <= MAX_PORTS {
            let (mut c, xs, its) = post.unit_solves(&fixed, &post.k_eps, &[post.k_eps.as_slice()])?;
            post.cap = c.remove(0);
            log.push(format!("{name}: Maxwell capacitance matrix from {ne_el} solves ({its} CG iterations)"));
            post.cond = match mode {
                Mode::Electrostatic => vec![vec![0.0; ne_el]; ne_el],
                Mode::Uniform { tau } => post.cap.iter().map(|r| r.iter().map(|c| c / tau).collect()).collect(),
                Mode::Conductive => {
                    // steady conduction states X_d of the unit potentials (insulating regions: Laplace between the
                    // conductors, through the small permittivity share η ε): conduction currents with σ, and the
                    // relaxed (DC) capacitance X_dᵀ K_ε X_d. The energy form counts the interface charge on a
                    // conductor with the potential of that conductor, i.e. as charge delivered through the electrode
                    // that the conductor touches: the charge the circuit supplies, symmetric, and the s → 0 limit of
                    // the port admittance over s. The electrode node charges alone (K_ε X_d on the electrode rows)
                    // miss the interface charge of an electrode that touches a conducting region.
                    let reg: Vec<f64> = post.k_sig.iter().zip(&post.k_eps).map(|(s, e)| s + eta * e).collect();
                    let (mut m, xd, _) = post.unit_solves(&fixed, &reg, &[post.k_sig.as_slice()])?;
                    let mut kx = vec![0.0; post.core.n];
                    let mut cap_dc = vec![vec![0.0; ne_el]; ne_el];
                    for j in 0..ne_el {
                        post.core.mul(&post.k_eps, &xd[j], &mut kx);
                        for k in 0..ne_el {
                            cap_dc[k][j] = xd[k].iter().zip(&kx).map(|(a, b)| a * b).sum::<f64>();
                        }
                    }
                    for k in 0..ne_el {
                        for j in 0..k {
                            let v = 0.5 * (cap_dc[k][j] + cap_dc[j][k]);
                            cap_dc[k][j] = v;
                            cap_dc[j][k] = v;
                        }
                    }
                    post.cap_dc = cap_dc;
                    m.remove(0)
                }
            };
            if mode == Mode::Conductive && !stat && post.electrodes.iter().any(|e| e.wired) {
                // dynamic circuit port: the interface (Maxwell–Wagner) relaxation as R-C modes
                let mut rates: Vec<f64> =
                    post.tau_e.iter().filter(|t| t.is_finite() && **t > 0.0).map(|t| 1.0 / t).collect();
                rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
                rates.dedup_by(|a, b| (*a - *b).abs() <= 1e-9 * b.abs());
                let red = reduce_port(&post.core, &post.k_eps, &post.k_sig, &fixed, &xs, &rates, eta, dt, t_end)
                    .map_err(|e| format!("{name}: circuit port: {e}"))?;
                // deviations relative to the largest diagonal entry of the reference, or of `alt` (the DC conductance of
                // a part without a conduction path between its electrodes is zero: relative to G_∞)
                let dev = |a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>, alt: &Vec<Vec<f64>>| {
                    let diag = |m: &Vec<Vec<f64>>| m.iter().enumerate().map(|(k, r)| r[k].abs()).fold(0.0f64, f64::max);
                    let scale = diag(b).max(diag(alt)).max(1e-300);
                    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max)
                        / scale
                };
                let taus: Vec<f64> = red.modes.iter().map(|m| 1.0 / m.lambda).collect();
                let n_lumped = red.modes.iter().filter(|m| m.lumped).count();
                log.push(format!(
                    "{name}: circuit port: {} relaxation mode(s){} from {} Krylov vectors at {} frequencies ({} CG iterations); relaxed capacitance and DC conductance within {:.1e} and {:.1e} of the full solves (relative to C_dc and to G_∞)",
                    red.modes.len(),
                    if taus.is_empty() { String::new() } else { format!(" with τ = {} … {} s ({n_lumped} faster than Δt/10, stamped as capacitances)", crate::model::fmt_num(taus[taus.len() - 1]), crate::model::fmt_num(taus[0])) },
                    red.basis,
                    red.points,
                    red.iterations,
                    dev(&red.c_dc, &post.cap_dc, &post.cap_dc),
                    dev(&red.g_dc, &post.cond, &red.g_inf),
                ));
                if red.capped {
                    log.push(format!(
                        "{name}: Warning: the circuit port reduction reached its limit of Krylov vectors before covering all time scales between Δt and the end time; the circuit response of this part may be inaccurate (compare the relaxed capacitance and DC conductance deviations above), use fewer electrodes or a coarser mesh"
                    ));
                }
                post.port_modes = red.modes;
                post.port_g = red.g_dc;
            }
            for s in 0..post.sources.len() {
                let mut x = vec![0.0; post.core.n];
                let mut f = vec![0.0; post.core.n];
                for (n, w) in &post.sources[s].shares {
                    f[*n as usize] += w;
                }
                post.core.solve(&post.k_eps, &fixed, &f, &mut x)?;
                let q = post.residual_charges(&post.k_eps, &x, &f);
                post.induced.push(q);
            }
            for (k, row) in post.cap.iter().enumerate().take(8) {
                log.push(format!(
                    "{name}: C[{}] = [{}] F",
                    post.electrodes[k].name,
                    row.iter().map(|v| format!("{v:.6e}")).collect::<Vec<_>>().join(", ")
                ));
            }
        } else if post.electrodes.iter().any(|e| e.wired) {
            // the circuit sees the part only through its capacitance and conductance matrices
            return Err(format!(
                "{name}: {ne_el} electrodes: a part wired to a circuit can have at most {MAX_PORTS} electrodes (one capacitance matrix solve per electrode)"
            ));
        } else {
            log.push(format!("{name}: {ne_el} electrodes: no capacitance matrix (more than {MAX_PORTS})"));
        }

        // ------------------------------------------------------------ initial field (transient)
        if transient {
            // wired electrodes start at 0 V here; the circuit sets them to its node voltages at t = 0 (`start_wired`)
            let v0 = post.static_field(0.0, &[])?;
            sim.nodes_set_field(post.first, &v0)?;
        } else if stat && mode != Mode::Electrostatic && fixed.iter().any(|&b| b) {
            // Populate the steady conduction field before assembly-time Joule heat coupling reads E = -grad V.
            let v0 = post.steady_static_field(0.0, &[], eta)?;
            sim.nodes_set_field(post.first, &v0)?;
        }

        // ------------------------------------------------------------ channels
        let mut ch = vec![];
        let mut put = |comp: &str, n: &str, unit: &'static str, q: Quantity| {
            ch.push(ChannelSpec { comp: comp.to_string(), name: n.to_string(), unit, q })
        };
        let conducts = mode != Mode::Electrostatic;
        put(&name, "stored energy W", "J", Quantity::Energy);
        put(&name, "electric potential min", "V", Quantity::VMin);
        put(&name, "electric potential max", "V", Quantity::VMax);
        put(&name, "electric potential mean", "V", Quantity::VMean);
        put(&name, "electric field |E| max", "V/m", Quantity::EMax);
        put(&name, "electric field |E| mean", "V/m", Quantity::EMean);
        put(&name, "electric field Ex (mean)", "V/m", Quantity::EXMean);
        put(&name, "electric field Ey (mean)", "V/m", Quantity::EYMean);
        put(&name, "electric field Ez (mean)", "V/m", Quantity::EZMean);
        if !post.sources.is_empty() || mode == Mode::Conductive {
            put(&name, "free charge (total)", "C", Quantity::FreeCharge);
        }
        if conducts {
            put(&name, "Joule power", "W", Quantity::Joule);
            put(&name, "current density |J| max", "A/m²", Quantity::JMax);
            put(&name, "current density |J| mean", "A/m²", Quantity::JMean);
            put(&name, "current density Jx (mean)", "A/m²", Quantity::JXMean);
            put(&name, "current density Jy (mean)", "A/m²", Quantity::JYMean);
            put(&name, "current density Jz (mean)", "A/m²", Quantity::JZMean);
            put(&name, "Joule power density max", "W/m³", Quantity::JouleDensityMax);
            put(&name, "Joule power density mean", "W/m³", Quantity::JouleDensityMean);
            if post.sigma_tc != 0.0 {
                put(&name, "conductivity σ (mean)", "S/m", Quantity::ConductivityMean);
                put(&name, "temperature (coupled)", "K", Quantity::CoupledTemp);
            }
        }
        if let Mode::Uniform { .. } = mode {
            put(&name, "relaxation time τ", "s", Quantity::Tau);
        }
        let have_cap = !post.cap.is_empty();
        if post.electro_force {
            let signed_det = |pts: &[[f64; 3]], t: &[u32; 4]| -> f64 {
                let p0 = pts[t[0] as usize];
                let a = [
                    sub3(pts[t[1] as usize], p0),
                    sub3(pts[t[2] as usize], p0),
                    sub3(pts[t[3] as usize], p0),
                ];
                dot3(a[0], cross3(a[1], a[2]))
            };
            let base_det: Vec<f64> = post.core.tets.iter().map(|t| signed_det(&post.nodes, t)).collect();
            let k_lap = post.core.matrix(&vec![1.0; post.core.tets.len()]);
            let dg = DynElectroGeom {
                core: post.core.clone(),
                nodes0: post.nodes.clone(),
                nodes_cur: post.nodes.clone(),
                base_det,
                k_lap,
                k_eps: post.k_eps.clone(),
                cap: post.cap.clone(),
                cond: post.cond.clone(),
                cap_dc: post.cap_dc.clone(),
                last_u: vec![[0.0; 3]; post.core.n],
                last_static_nodes: post.nodes.clone(),
                morphed: false,
                geom_dirty: false,
                mech_targets: (0..ne_el).map(|_| None).collect(),
                active_elec: ne_el.saturating_sub(1),
                elec_forces: vec![[0.0; 3]; ne_el],
                clamped_noted: false,
            };
            post.state.lock().unwrap().dyn_geom = Some(Box::new(dg));
            if transient {
                let _ = post.init_mech(sim);
            }
        }
        if have_cap && ne_el == 2 {
            put(&name, "capacitance C", "F", Quantity::Cap2);
            if conducts {
                put(&name, "conductance G", "S", Quantity::Cond2);
            }
            if mode == Mode::Conductive {
                // with several relaxation times the electrode charge per volt moves from the instantaneous
                // capacitance to the relaxed one as interface charge builds up
                put(&name, "capacitance C (relaxed, DC)", "F", Quantity::CapDc2);
                put(&name, "charge ratio Q/ΔV", "F", Quantity::Ratio2);
            }
        }
        if post.electro_force {
            put(&name, "capacitance", "F", if ne_el == 2 { Quantity::Cap2 } else { Quantity::Cap(0, 0) });
            put(&name, "electrostatic force x", "N", Quantity::ActiveForce(0));
            put(&name, "electrostatic force y", "N", Quantity::ActiveForce(1));
            put(&name, "electrostatic force z", "N", Quantity::ActiveForce(2));
        }
        for (k, el) in post.electrodes.iter().enumerate() {
            put(&el.name, "imposed potential", "V", Quantity::Imposed(k));
            put(&el.name, "surface potential (mean)", "V", Quantity::Potential(k));
            put(&el.name, "charge Q", "C", Quantity::Charge(k));
            put(&el.name, "current I (into part)", "A", Quantity::Current(k));
            if conducts {
                put(&el.name, "conduction current", "A", Quantity::Conduction(k));
            }
            if post.electro_force {
                put(&el.name, "electrostatic force x", "N", Quantity::ElecForce(k, 0));
                put(&el.name, "electrostatic force y", "N", Quantity::ElecForce(k, 1));
                put(&el.name, "electrostatic force z", "N", Quantity::ElecForce(k, 2));
                put(&el.name, "electrostatic force |F|", "N", Quantity::ElecForceMag(k));
            }
            if have_cap {
                put(&el.name, "self capacitance", "F", Quantity::Cap(k, k));
                if ne_el > 2 {
                    for (j, o) in post.electrodes.iter().enumerate() {
                        if j != k {
                            put(&el.name, &format!("mutual capacitance to {}", o.name), "F", Quantity::Cap(k, j));
                        }
                    }
                }
            }
        }
        for (s, src) in post.sources.iter().enumerate() {
            let u = if src.surface { "C/m²" } else { "C/m³" };
            put(&src.name, "applied charge density", u, Quantity::Applied(s));
            if conducts {
                put(&src.name, "effective charge density", u, Quantity::Effective(s));
            }
            put(&src.name, "total charge", "C", Quantity::SourceCharge(s));
        }
        Ok(Finished { post: Arc::new(post), channels: ch, log })
    }
}

impl Post {
    /// Unit-potential solves of every electrode with the operator `k_solve`; entry (k, j) of matrix r is the residual
    /// charge of electrode k with operator `k_res[r]` for electrode j at 1 V, the others at 0 V.
    /// Also returns the unit solutions.
    fn unit_solves(
        &self,
        fixed: &[bool],
        k_solve: &[f64],
        k_res: &[&[f64]],
    ) -> Result<(Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>, usize), String> {
        let ne = self.electrodes.len();
        let zero = vec![0.0; self.core.n];
        let mut m = vec![vec![vec![0.0; ne]; ne]; k_res.len()];
        let mut xs = Vec::with_capacity(ne);
        let mut its = 0;
        for j in 0..ne {
            let mut x: Vec<f64> = self.owner.iter().map(|o| if *o == Some(j) { 1.0 } else { 0.0 }).collect();
            its += self.core.solve(k_solve, fixed, &zero, &mut x)?;
            for (r, k) in k_res.iter().enumerate() {
                let q = self.residual_charges(k, &x, &zero);
                for i in 0..ne {
                    m[r][i][j] = q[i];
                }
            }
            xs.push(x);
        }
        Ok((m, xs, its))
    }

    /// Σ_{i ∈ electrode k} (K x − f)_i for every electrode, using explicit CSR operator `core` and `k`.
    fn residual_charges_core(
        core: &Core,
        owner: &[Option<usize>],
        ne: usize,
        k: &[f64],
        x: &[f64],
        f: &[f64],
    ) -> Vec<f64> {
        let mut q = vec![0.0; ne];
        for (i, o) in owner.iter().enumerate() {
            if let Some(e) = o {
                q[*e] += core.row_dot(k, x, i) - f[i];
            }
        }
        q
    }

    /// Σ_{i ∈ electrode k} (K x − f)_i for every electrode.
    fn residual_charges(&self, k: &[f64], x: &[f64], f: &[f64]) -> Vec<f64> {
        Self::residual_charges_core(&self.core, &self.owner, self.electrodes.len(), k, x, f)
    }

    fn unit_solves_core(
        core: &Core,
        owner: &[Option<usize>],
        ne: usize,
        fixed: &[bool],
        k_solve: &[f64],
        k_res: &[&[f64]],
    ) -> Result<(Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>, usize), String> {
        let zero = vec![0.0; core.n];
        let mut m = vec![vec![vec![0.0; ne]; ne]; k_res.len()];
        let mut xs = Vec::with_capacity(ne);
        let mut its = 0;
        for j in 0..ne {
            let mut x: Vec<f64> = owner.iter().map(|o| if *o == Some(j) { 1.0 } else { 0.0 }).collect();
            its += core.solve(k_solve, fixed, &zero, &mut x)?;
            for (r, k) in k_res.iter().enumerate() {
                let q = Self::residual_charges_core(core, owner, ne, k, &x, &zero);
                for i in 0..ne {
                    m[r][i][j] = q[i];
                }
            }
            xs.push(x);
        }
        Ok((m, xs, its))
    }

    /// Effective density of source s at element relaxation time `tau` and time t.
    fn weight(&self, s: usize, tau: f64, t: f64) -> f64 {
        let src = &self.sources[s];
        if self.static_study {
            return match self.mode {
                Mode::Electrostatic => src.g.eval(t),
                Mode::Uniform { .. } => 0.0,
                Mode::Conductive => {
                    if tau.is_finite() {
                        0.0
                    } else {
                        src.g.eval(t)
                    }
                }
            };
        }
        if self.mode == Mode::Electrostatic || !tau.is_finite() {
            return src.g.eval(t);
        }
        let key = tau.to_bits();
        match self.eff[s].iter().find(|(k, _)| *k == key) {
            Some((_, pts)) => table_eval(pts, t),
            None => src.g.eval(t),
        }
    }

    /// Nodal free charge [C] at time t using element volumes from `core`.
    fn free_charge_core(&self, core: &Core, t: f64) -> Vec<f64> {
        let mut f = vec![0.0; core.n];
        for (s, src) in self.sources.iter().enumerate() {
            if src.surface {
                for (n, w) in &src.shares {
                    let tau = if self.mode == Mode::Conductive { self.tau_n[*n as usize] } else { self.uniform_tau() };
                    f[*n as usize] += w * self.weight(s, tau, t);
                }
            } else {
                for e in &src.elems {
                    let tau = if self.mode == Mode::Conductive { self.tau_e[*e as usize] } else { self.uniform_tau() };
                    let q = core.vol[*e as usize] / 4.0 * self.weight(s, tau, t);
                    for k in core.tets[*e as usize] {
                        f[k as usize] += q;
                    }
                }
            }
        }
        f
    }

    fn uniform_tau(&self) -> f64 {
        match self.mode {
            Mode::Uniform { tau } => tau,
            _ => f64::INFINITY,
        }
    }

    /// Electrostatic field at time t for the electrode potentials of their functions and the effective free charge:
    /// the consistent initial field of a transient run. Wired electrode k is at `wired[k]` (0 V where not given).
    pub fn static_field(&self, t: f64, wired: &[f64]) -> Result<Vec<f64>, String> {
        let fixed: Vec<bool> = self.owner.iter().map(|o| o.is_some()).collect();
        let pot = |k: usize| {
            if self.electrodes[k].wired { wired.get(k).copied().unwrap_or(0.0) } else { self.electrodes[k].v.eval(t) }
        };
        let mut x: Vec<f64> = self.owner.iter().map(|o| o.map(pot).unwrap_or(0.0)).collect();
        let st = self.state.lock().unwrap();
        if let Some(dg) = &st.dyn_geom {
            let f = self.free_charge_core(&dg.core, t);
            dg.core.solve(&dg.k_eps, &fixed, &f, &mut x)?;
        } else {
            let f = self.free_charge_core(&self.core, t);
            self.core.solve(&self.k_eps, &fixed, &f, &mut x)?;
        }
        Ok(x)
    }

    /// Steady conduction potential field at time t for static coupled studies, matching the
    /// scalar operator `K_sig(T) + eta * K_eps` (with trapped insulating charge scaled by `eta`
    /// for multi-material conductive dielectrics).
    fn steady_static_field(&self, t: f64, wired: &[f64], eta: f64) -> Result<Vec<f64>, String> {
        if self.mode == Mode::Electrostatic {
            return self.static_field(t, wired);
        }
        let fixed: Vec<bool> = self.owner.iter().map(|o| o.is_some()).collect();
        let pot = |k: usize| {
            if self.electrodes[k].wired { wired.get(k).copied().unwrap_or(0.0) } else { self.electrodes[k].v.eval(t) }
        };
        let mut x: Vec<f64> = self.owner.iter().map(|o| o.map(pot).unwrap_or(0.0)).collect();
        let st = self.state.lock().unwrap();
        let (core, k_eps, k_sig) = if let Some(dg) = &st.dyn_geom {
            (&dg.core, &dg.k_eps, &st.k_sig_cur)
        } else {
            (&self.core, &self.k_eps, &st.k_sig_cur)
        };
        let k_solve: Vec<f64> = if eta > 0.0 {
            k_sig.iter().zip(k_eps).map(|(s, e)| s + eta * e).collect()
        } else {
            k_sig.clone()
        };
        let f: Vec<f64> = if eta > 0.0 {
            self.free_charge_core(core, t).into_iter().map(|v| eta * v).collect()
        } else {
            vec![0.0; core.n]
        };
        core.solve(&k_solve, &fixed, &f, &mut x)?;
        Ok(x)
    }

    fn current_static_eta(&self, st: &State) -> f64 {
        if self.mode != Mode::Conductive && st.sigma_cur.iter().all(|&s| s > 0.0) {
            return 0.0;
        }
        let min_rate = st
            .sigma_cur
            .iter()
            .zip(&self.eps)
            .filter(|(s, e)| **s > 0.0 && **e > 0.0)
            .map(|(s, e)| *s / *e)
            .fold(f64::INFINITY, f64::min);
        if min_rate.is_finite() { ETA_REL * min_rate } else { 0.0 }
    }

    /// True when at least one electrode of this part is wired to an electrical circuit node.
    pub fn has_wired_electrodes(&self) -> bool {
        self.electrodes.iter().any(|e| e.wired)
    }

    /// True when this conducting part has temperature-dependent conductivity (`sigma_tc != 0`).
    pub fn has_sigma_tc(&self) -> bool {
        self.mode != Mode::Electrostatic && self.sigma_tc != 0.0
    }

    /// Volume-weighted mean temperature [K] currently applied to this part.
    pub fn mean_temp(&self) -> f64 {
        self.state.lock().unwrap().temp_mean
    }

    /// Re-solves the static potential field with the current electrode potentials (`wired`) and
    /// current element conductivities `sigma_cur(T)` and writes the result into Chrono nodes.
    pub fn sync_static_conduction(&self, sim: &mut Sim, wired: &[f64]) -> Result<(), String> {
        if !self.static_study || !self.owner.iter().any(|o| o.is_some()) {
            return Ok(());
        }
        if self.mode == Mode::Electrostatic {
            let v = self.static_field(0.0, wired)?;
            sim.nodes_set_field(self.first, &v)?;
            self.state.lock().unwrap().frame = None;
            return Ok(());
        }
        let eta = {
            let st = self.state.lock().unwrap();
            self.current_static_eta(&st)
        };
        let v = self.steady_static_field(0.0, wired, eta)?;
        sim.nodes_set_field(self.first, &v)?;
        self.state.lock().unwrap().frame = None;
        Ok(())
    }

    /// Current effective electrode conductance matrix `G(T)` [S], recomputing from `K_sig(T)` via
    /// unit-potential solves when `sigma_tc != 0` and caching on `State` until `sigma_cur` changes.
    pub fn current_cond_matrix(&self) -> Option<Vec<Vec<f64>>> {
        if self.mode == Mode::Electrostatic || self.cond.is_empty() {
            return None;
        }
        if self.sigma_tc == 0.0 {
            return Some(self.cond.clone());
        }
        let mut st = self.state.lock().unwrap();
        if let Some(ref g) = st.cond_cur {
            return Some(g.clone());
        }
        let eta = self.current_static_eta(&st);
        let fixed: Vec<bool> = self.owner.iter().map(|o| o.is_some()).collect();
        let (core, k_eps) = if let Some(dg) = &st.dyn_geom { (&dg.core, &dg.k_eps) } else { (&self.core, &self.k_eps) };
        let k_solve: Vec<f64> = if eta > 0.0 {
            st.k_sig_cur.iter().zip(k_eps).map(|(s, e)| s + eta * e).collect()
        } else {
            st.k_sig_cur.clone()
        };
        let Ok((mut mats, _, _)) =
            Self::unit_solves_core(core, &self.owner, self.electrodes.len(), &fixed, &k_solve, &[st.k_sig_cur.as_slice()])
        else {
            return Some(self.cond.clone());
        };
        let g = mats.remove(0);
        st.cond_cur = Some(g.clone());
        Some(g)
    }

    /// Evaluates Maxwell electrostatic surface traction on every electrode:
    /// $\mathbf{t}_e = \varepsilon_e \left[ \frac{1}{2}|\mathbf{E}_e|^2 \hat{\mathbf{n}}_{\text{out}} - (\mathbf{E}_e\cdot\hat{\mathbf{n}}_{\text{out}})\mathbf{E}_e \right]$,
    /// returning per-electrode resultant `(force, torque_about_centroid)` and local nodal force vectors
    /// (indexed by position in `self.electrodes[k].nodes`).
    fn compute_maxwell_tractions(
        &self,
        core: &Core,
        nodes_cur: &[[f64; 3]],
        evec: &[[f64; 3]],
        ref_pts: Option<&[Option<[f64; 3]>]>,
    ) -> (Vec<[f64; 3]>, Vec<[f64; 3]>, Vec<Vec<[f64; 3]>>) {
        let ne = self.electrodes.len();
        let mut forces = vec![[0.0; 3]; ne];
        let mut centroids = vec![[0.0; 3]; ne];
        let mut areas = vec![0.0; ne];
        let mut nodal_f: Vec<Vec<[f64; 3]>> =
            self.electrodes.iter().map(|el| vec![[0.0; 3]; el.nodes.len()]).collect();
        let mut local_maps: Vec<HashMap<u32, usize>> = Vec::with_capacity(ne);
        for el in &self.electrodes {
            let mut m = HashMap::with_capacity(el.nodes.len());
            for (idx, &nid) in el.nodes.iter().enumerate() {
                m.insert(nid, idx);
            }
            local_maps.push(m);
        }

        let mut tris_out: Vec<(usize, [f64; 3], [f64; 3])> = Vec::new();
        for (k, faces) in self.elec_faces.iter().enumerate() {
            for f in faces {
                let p0 = nodes_cur[f.nodes[0] as usize];
                let p1 = nodes_cur[f.nodes[1] as usize];
                let p2 = nodes_cur[f.nodes[2] as usize];
                let c_vec = cross3(sub3(p1, p0), sub3(p2, p0));
                let twice_a = dot3(c_vec, c_vec).sqrt();
                if twice_a <= 1e-24 {
                    continue;
                }
                let area = 0.5 * twice_a;
                let s = f.sign / twice_a;
                let n_out = [c_vec[0] * s, c_vec[1] * s, c_vec[2] * s];
                let e = evec[f.elem];
                let en = dot3(e, n_out);
                let e2 = dot3(e, e);
                let eps_e = self.eps[f.elem];
                let t_cond = [
                    eps_e * (0.5 * e2 * n_out[0] - en * e[0]),
                    eps_e * (0.5 * e2 * n_out[1] - en * e[1]),
                    eps_e * (0.5 * e2 * n_out[2] - en * e[2]),
                ];
                let df = [area * t_cond[0], area * t_cond[1], area * t_cond[2]];
                let fcen = [
                    (p0[0] + p1[0] + p2[0]) / 3.0,
                    (p0[1] + p1[1] + p2[1]) / 3.0,
                    (p0[2] + p1[2] + p2[2]) / 3.0,
                ];
                for d in 0..3 {
                    forces[k][d] += df[d];
                    centroids[k][d] += area * fcen[d];
                }
                areas[k] += area;
                let df_node = [df[0] / 3.0, df[1] / 3.0, df[2] / 3.0];
                for &nid in &f.nodes {
                    if let Some(&li) = local_maps[k].get(&nid) {
                        for d in 0..3 {
                            nodal_f[k][li][d] += df_node[d];
                        }
                    }
                }
                tris_out.push((k, fcen, df));
            }
        }
        let mut torques = vec![[0.0; 3]; ne];
        for k in 0..ne {
            if let Some(Some(rp)) = ref_pts.and_then(|s| s.get(k)) {
                centroids[k] = *rp;
            } else if areas[k] > 0.0 {
                for d in 0..3 {
                    centroids[k][d] /= areas[k];
                }
            }
        }
        for (k, fcen, df) in tris_out {
            let r = sub3(fcen, centroids[k]);
            let tau = cross3(r, df);
            for d in 0..3 {
                torques[k][d] += tau[d];
            }
        }
        let _ = core;
        (forces, torques, nodal_f)
    }

    fn compute_with(
        &self,
        core: &Core,
        k_eps: &[f64],
        nodes_cur: &[[f64; 3]],
        t: f64,
        v: Vec<f64>,
        prev: &Option<(f64, Vec<f64>)>,
        sigma: &[f64],
        k_sig: &[f64],
    ) -> (Frame, Vec<f64>) {
        let (evec, jvec, q_joule, total_joule) = core.conduction_fields(&v, sigma);
        let v_elem = core.elem_potential(&v);
        let mut fr = Frame { t, ..Default::default() };
        let mut vol_sum = 0.0;
        let mut emean = 0.0;
        let mut e_sum = [0.0; 3];
        let mut v_sum = 0.0;
        let mut j_sum = 0.0;
        let mut j_vec_sum = [0.0; 3];
        let mut qj_sum = 0.0;
        fr.emag = evec.iter().map(|x| dot3(*x, *x).sqrt()).collect();
        fr.jmag = jvec.iter().map(|x| dot3(*x, *x).sqrt()).collect();
        fr.v_min = v.iter().copied().fold(f64::INFINITY, f64::min);
        fr.v_max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !fr.v_min.is_finite() {
            fr.v_min = 0.0;
            fr.v_max = 0.0;
        }
        for i in 0..fr.emag.len() {
            let m = fr.emag[i];
            let jm = fr.jmag[i];
            let qj = q_joule[i];
            let vol = core.vol[i];
            fr.energy += 0.5 * self.eps[i] * m * m * vol;
            fr.emax = fr.emax.max(m);
            fr.j_max = fr.j_max.max(jm);
            fr.q_joule_max = fr.q_joule_max.max(qj);
            emean += m * vol;
            j_sum += jm * vol;
            qj_sum += qj * vol;
            v_sum += v_elem[i] * vol;
            for d in 0..3 {
                e_sum[d] += evec[i][d] * vol;
                j_vec_sum[d] += jvec[i][d] * vol;
            }
            vol_sum += vol;
        }
        fr.joule = total_joule;
        if vol_sum > 0.0 {
            fr.emean = emean / vol_sum;
            fr.v_mean = v_sum / vol_sum;
            fr.j_mean = j_sum / vol_sum;
            fr.q_joule_mean = qj_sum / vol_sum;
            for d in 0..3 {
                fr.e_vec_mean[d] = e_sum[d] / vol_sum;
                fr.j_vec_mean[d] = j_vec_sum[d] / vol_sum;
            }
        }
        let ne = self.electrodes.len();
        if self.electro_force {
            let (elec_forces, _, _) = self.compute_maxwell_tractions(core, nodes_cur, &evec, None);
            fr.elec_forces = elec_forces;
        } else {
            fr.elec_forces = vec![[0.0; 3]; ne];
        }
        fr.v_elem = v_elem;
        fr.evec = evec;
        fr.jvec = jvec;
        fr.q_joule = q_joule;
        let f = self.free_charge_core(core, t);
        let zero = vec![0.0; core.n];
        fr.q = Self::residual_charges_core(core, &self.owner, ne, k_eps, &v, &f);
        let qt = Self::residual_charges_core(core, &self.owner, ne, k_eps, &v, &zero);
        fr.cond = Self::residual_charges_core(core, &self.owner, ne, k_sig, &v, &zero);
        fr.cur = match prev {
            Some((tp, qp)) if t > *tp => {
                qt.iter().zip(qp).zip(&fr.cond).map(|((a, b), c)| (a - b) / (t - tp) + c).collect()
            }
            _ => fr.cond.clone(),
        };
        let mut ps = vec![0.0; ne];
        let mut pc = vec![0usize; ne];
        for (i, o) in self.owner.iter().enumerate() {
            if let Some(k) = o {
                ps[*k] += v[i];
                pc[*k] += 1;
            }
        }
        fr.pot = ps.iter().zip(&pc).map(|(s, c)| if *c > 0 { s / *c as f64 } else { 0.0 }).collect();
        fr.v = v;
        (fr, qt)
    }

    /// Frame of the present Chrono state (cached while time, potentials, geometry and σ(T) are unchanged).
    fn with_frame<R>(&self, sim: &mut Sim, f: impl FnOnce(&Frame, usize) -> R) -> R {
        let v = sim.nodes_field(self.first, self.core.n);
        let t = sim.time();
        let mut st = self.state.lock().unwrap();
        let geom_dirty = st.dyn_geom.as_ref().is_some_and(|dg| dg.geom_dirty);
        let fresh = match &st.frame {
            Some(fr) => !st.sigma_dirty && !geom_dirty && fr.t == t && fr.v == v,
            None => false,
        };
        if !fresh {
            let (fr, qt) = if let Some(dg) = &st.dyn_geom {
                self.compute_with(&dg.core, &dg.k_eps, &dg.nodes_cur, t, v, &st.prev, &st.sigma_cur, &st.k_sig_cur)
            } else {
                self.compute_with(
                    &self.core,
                    &self.k_eps,
                    &self.nodes,
                    t,
                    v,
                    &st.prev,
                    &st.sigma_cur,
                    &st.k_sig_cur,
                )
            };
            st.prev = Some((t, qt));
            st.frame = Some(fr);
            st.sigma_dirty = false;
            let elec_forces = st.frame.as_ref().unwrap().elec_forces.clone();
            if let Some(dg) = st.dyn_geom.as_mut() {
                dg.geom_dirty = false;
                dg.elec_forces = elec_forces;
            }
        }
        let active_idx = st.dyn_geom.as_ref().map(|dg| dg.active_elec).unwrap_or(0);
        f(st.frame.as_ref().unwrap(), active_idx)
    }

    /// Temperature-dependent electrical conductivity:
    /// $\sigma(T) = \sigma_0 / \max(1 + \alpha_T (T - T_{\text{ref}}), 10^{-3})$ [S/m].
    #[inline]
    pub fn sigma_at(sigma0: f64, alpha_t: f64, temp_k: f64, t_ref: f64) -> f64 {
        if sigma0 <= 0.0 {
            return 0.0;
        }
        if alpha_t == 0.0 || !temp_k.is_finite() {
            return sigma0;
        }
        let denom = (1.0 + alpha_t * (temp_k - t_ref)).max(1e-3);
        sigma0 / denom
    }

    /// Registers a thermal network `Ext` slot when `fe_solid.heat` is wired to a lumped thermal node.
    pub fn set_heat_ext(&self, ext_idx: usize) {
        let mut st = self.state.lock().unwrap();
        st.heat_ext = Some(ext_idx);
    }

    /// True when this conducting part is coupled to a thermal network node or a co-located thermal FE part.
    pub fn has_thermal_coupling(&self) -> bool {
        let st = self.state.lock().unwrap();
        st.heat_ext.is_some() || !st.fe_links.is_empty()
    }

    /// Attaches a co-located thermal FE part when its bounding box overlaps this conducting
    /// electrostatic part. Maps every electrostatic element centroid inside the thermal part's
    /// bounding box to its nearest thermal element, allocating settable Chrono functions for
    /// exact volume-conservative volumetric Joule heat transfer $P_J = \sum_e q'''_e V_e$.
    /// Returns `Ok(true)` if overlap was found and a link was created.
    pub fn attach_colocated_thermal_fe(&self, sim: &mut Sim, th: &ThermalFePart) -> Result<bool, String> {
        if self.mode == Mode::Electrostatic || th.elems.is_empty() || th.nodes.is_empty() {
            return Ok(false);
        }
        let bbox = |pts: &[[f64; 3]]| -> ([f64; 3], [f64; 3]) {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for p in pts {
                for d in 0..3 {
                    lo[d] = lo[d].min(p[d]);
                    hi[d] = hi[d].max(p[d]);
                }
            }
            (lo, hi)
        };
        let (elo, ehi) = bbox(&self.nodes);
        let (tlo, thi) = bbox(&th.nodes);
        let diag = ((ehi[0] - elo[0]).powi(2) + (ehi[1] - elo[1]).powi(2) + (ehi[2] - elo[2]).powi(2))
            .sqrt()
            .max(1e-6);
        let tol = 1e-4 * diag;
        for d in 0..3 {
            if ehi[d] < tlo[d] - tol || thi[d] < elo[d] - tol {
                return Ok(false);
            }
        }
        // Compute thermal element centroids
        let th_centroids: Vec<[f64; 3]> = th
            .elems
            .iter()
            .map(|el| {
                let mut c = [0.0; 3];
                let inv = 1.0 / el.len().max(1) as f64;
                for &ni in el {
                    let p = th.nodes[ni as usize];
                    for d in 0..3 {
                        c[d] += p[d] * inv;
                    }
                }
                c
            })
            .collect();
        // Map each electrostatic tet centroid inside thermal bbox to nearest thermal element
        let mut electro_to_th_elem = Vec::with_capacity(self.core.tets.len());
        let mut active_th_elems = std::collections::BTreeSet::new();
        let mut active_th_nodes = std::collections::BTreeSet::new();
        let mut matched = 0usize;
        for t in &self.core.tets {
            let mut c = [0.0; 3];
            for &ni in t {
                let p = self.nodes[ni as usize];
                for d in 0..3 {
                    c[d] += 0.25 * p[d];
                }
            }
            let inside = (0..3).all(|d| c[d] >= tlo[d] - tol && c[d] <= thi[d] + tol);
            if !inside {
                electro_to_th_elem.push(None);
                continue;
            }
            let (best_i, _) = th_centroids
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    let da = sub3(*a.1, c);
                    let db = sub3(*b.1, c);
                    dot3(da, da).partial_cmp(&dot3(db, db)).unwrap()
                })
                .unwrap();
            electro_to_th_elem.push(Some(best_i));
            active_th_elems.insert(best_i);
            for &ni in &th.elems[best_i] {
                active_th_nodes.insert(ni as usize);
            }
            matched += 1;
        }
        if matched == 0 {
            return Ok(false);
        }
        let mut elem_fns = Vec::new();
        let mut node_fns = Vec::new();
        if let Some(mp_id) = th.mp {
            for &ei in &active_th_elems {
                let fid = sim.function(0, &[0.0])?;
                sim.mp_volume_bc(mp_id, &[ei as i32], fid)?;
                elem_fns.push((ei, fid));
            }
        } else {
            for &ni in &active_th_nodes {
                let fid = sim.function(0, &[0.0])?;
                sim.node_scalar_bc(th.first + ni as i32, false, 1.0, fid)?;
                node_fns.push((ni, fid));
            }
        }
        let mp_node_ids: Vec<i32> = (0..th.nodes.len() as i32).collect();
        let link = FeThermalLink {
            target_name: th.name.clone(),
            mp: th.mp,
            first: th.first,
            n_nodes: th.nodes.len(),
            th_elems: th.elems.clone(),
            th_elem_vols: th.elem_vols.clone(),
            electro_to_th_elem,
            elem_fns,
            node_fns,
            mp_node_ids,
            temp_buf: vec![self.t_ref; th.nodes.len()],
        };
        let mut st = self.state.lock().unwrap();
        st.fe_links.push(link);
        Ok(true)
    }

    /// Evaluates volumetric Joule heat $q'''_e = \sigma_e(T_e) |\mathbf{E}_e|^2$ [W/m³] and pushes:
    /// 1. total Joule power $P_J = \sum_e q'''_e V_e$ [W] into the wired thermal network `Ext` node
    ///    (with `q = -P_J` since `Ext::q` is heat leaving the node), and
    /// 2. per-element / lumped nodal Joule heat into any co-located thermal FE parts (preserving
    ///    exact total power $\sum Q = P_J$).
    pub fn push_joule_heat(&self, sim: &mut Sim, thermal: Option<&mut crate::thermal_net::Runtime>) -> f64 {
        if self.mode == Mode::Electrostatic {
            return 0.0;
        }
        let (total_joule, q_joule): (f64, Vec<f64>) = self.with_frame(sim, |fr, _| (fr.joule, fr.q_joule.clone()));
        let st = self.state.lock().unwrap();
        if let (Some(ei), Some(th)) = (st.heat_ext, thermal) {
            let t_k = th.ext_temp(ei);
            // In thermal_net::Runtime, Ext::q is heat leaving the node, so -P_J injects Joule power.
            th.ext_set(ei, 0.0, t_k, -total_joule);
        }
        for link in &st.fe_links {
            if link.mp.is_some() {
                let mut th_q = vec![0.0; link.th_elems.len()];
                for (e, &q_e) in q_joule.iter().enumerate() {
                    if let Some(ti) = link.electro_to_th_elem[e] {
                        let v_th = link.th_elem_vols.get(ti).copied().unwrap_or(0.0);
                        if v_th > 0.0 {
                            th_q[ti] += q_e * self.core.vol[e] / v_th;
                        }
                    }
                }
                for &(ei, fid) in &link.elem_fns {
                    sim.function_set_const(fid, th_q[ei]);
                }
            } else {
                let mut node_q = vec![0.0; link.n_nodes];
                for (e, &q_e) in q_joule.iter().enumerate() {
                    if let Some(ti) = link.electro_to_th_elem[e] {
                        let el = &link.th_elems[ti];
                        let share = q_e * self.core.vol[e] / el.len().max(1) as f64;
                        for &ni in el {
                            node_q[ni as usize] += share;
                        }
                    }
                }
                for &(ni, fid) in &link.node_fns {
                    sim.function_set_const(fid, node_q[ni]);
                }
            }
        }
        total_joule
    }

    /// Pulls updated temperatures from the wired thermal network node and/or co-located thermal FE
    /// parts, updates $\sigma_e(T_e) = \sigma_{0,e} / (1 + \alpha_T (T_e - T_{\text{ref}}))$ and
    /// $K_\sigma(T)$, and — if $\sigma(T)$ varies spatially across elements — refreshes the
    /// steady-conduction potential field in Chrono via `Core::solve`.
    pub fn pull_temperature(&self, sim: &mut Sim, thermal: Option<&crate::thermal_net::Runtime>) -> Result<(), String> {
        self.pull_temperature_relaxed(sim, thermal, 1.0).map(|_| ())
    }

    /// Pulls updated temperatures with optional under-relaxation factor `relax` in `(0, 1]`,
    /// returning the maximum unrelaxed element temperature change `|T_new - T_old|` [K].
    pub fn pull_temperature_relaxed(
        &self,
        sim: &mut Sim,
        thermal: Option<&crate::thermal_net::Runtime>,
        relax: f64,
    ) -> Result<f64, String> {
        if self.mode == Mode::Electrostatic {
            return Ok(0.0);
        }
        let ne = self.core.tets.len();
        let r_fac = relax.clamp(0.01, 1.0);
        let mut st = self.state.lock().unwrap();
        let mut updated = false;
        let mut max_dt = 0.0_f64;

        // 1. Lumped thermal network node temperature (uniform across part unless overridden by FE link)
        if let (Some(ei), Some(th)) = (st.heat_ext, thermal) {
            let t_k = th.ext_temp(ei);
            if t_k.is_finite() && t_k > 0.0 {
                for t_cur in &mut st.elem_temp {
                    max_dt = max_dt.max((t_k - *t_cur).abs());
                    *t_cur = if r_fac < 1.0 { *t_cur + r_fac * (t_k - *t_cur) } else { t_k };
                }
                updated = true;
            }
        }
        // 2. Co-located thermal FE part element temperatures
        for li in 0..st.fe_links.len() {
            let temps_ok = {
                let link = &mut st.fe_links[li];
                if let Some(mp_id) = link.mp {
                    sim.mp_nodes_temp_subset(mp_id, &link.mp_node_ids, &mut link.temp_buf)
                } else {
                    let f = sim.nodes_field(link.first, link.n_nodes);
                    if f.len() == link.n_nodes {
                        link.temp_buf.copy_from_slice(&f);
                        true
                    } else {
                        false
                    }
                }
            };
            if temps_ok {
                for e in 0..ne {
                    if let Some(ti) = st.fe_links[li].electro_to_th_elem[e] {
                        let el = &st.fe_links[li].th_elems[ti];
                        let mut ts = 0.0;
                        for &ni in el {
                            ts += st.fe_links[li].temp_buf[ni as usize];
                        }
                        let te = ts / el.len().max(1) as f64;
                        if te.is_finite() && te > 0.0 {
                            let t_cur = st.elem_temp[e];
                            max_dt = max_dt.max((te - t_cur).abs());
                            st.elem_temp[e] = if r_fac < 1.0 { t_cur + r_fac * (te - t_cur) } else { te };
                            updated = true;
                        }
                    }
                }
            }
        }
        if !updated {
            return Ok(0.0);
        }

        // Update volume-weighted mean temperature
        let vol_tot: f64 = self.core.vol.iter().sum();
        if vol_tot > 0.0 {
            st.temp_mean =
                st.elem_temp.iter().zip(&self.core.vol).map(|(t, v)| t * v).sum::<f64>() / vol_tot;
        }
        if self.sigma_tc == 0.0 {
            return Ok(max_dt);
        }

        // Recompute σ_e(T_e) and check whether spatial conductivity ratio changed non-uniformly
        let mut ratio_min = f64::INFINITY;
        let mut ratio_max = 0.0_f64;
        let mut changed = false;
        for e in 0..ne {
            let s_new = Self::sigma_at(self.sigma[e], self.sigma_tc, st.elem_temp[e], self.t_ref);
            if (s_new - st.sigma_cur[e]).abs() > 1e-12 * st.sigma_cur[e].abs().max(1e-30) {
                changed = true;
            }
            st.sigma_cur[e] = s_new;
            if self.sigma[e] > 0.0 {
                let r = s_new / self.sigma[e];
                ratio_min = ratio_min.min(r);
                ratio_max = ratio_max.max(r);
            }
        }
        if !changed {
            return Ok(max_dt);
        }
        if vol_tot > 0.0 {
            st.sigma_mean =
                st.sigma_cur.iter().zip(&self.core.vol).map(|(s, v)| s * v).sum::<f64>() / vol_tot;
        }
        st.k_sig_cur = self.core.matrix(&st.sigma_cur);
        st.sigma_dirty = true;
        st.cond_cur = None;
        st.frame = None;

        // When temperature varies spatially (non-uniform σ(T)/σ_0), re-solve ∇·(σ(T)∇V) = 0
        // with current electrode potentials so the electric field E = −∇V reflects local resistivity.
        let spatially_nonuniform = ratio_min.is_finite() && (ratio_max - ratio_min) > 1e-6 * ratio_max.max(1e-30);
        if spatially_nonuniform && self.sources.is_empty() {
            let mut v = sim.nodes_field(self.first, self.core.n);
            let fixed: Vec<bool> = self.owner.iter().map(|o| o.is_some()).collect();
            let zero = vec![0.0; self.core.n];
            let eta = self.current_static_eta(&st);
            let k_solve: Vec<f64> = if eta > 0.0 {
                st.k_sig_cur.iter().zip(&self.k_eps).map(|(s, e)| s + eta * e).collect()
            } else {
                st.k_sig_cur.clone()
            };
            if self.core.solve(&k_solve, &fixed, &zero, &mut v).is_ok() {
                sim.nodes_set_field(self.first, &v)?;
            }
        }
        Ok(max_dt)
    }

    /// Value of a quantity on the present Chrono state.
    pub fn eval(&self, sim: &mut Sim, q: Quantity) -> f64 {
        let get = |m: &Vec<Vec<f64>>, k: usize, j: usize| m.get(k).and_then(|r| r.get(j)).copied().unwrap_or(f64::NAN);
        match q {
            Quantity::Cap(k, j) => {
                let st = self.state.lock().unwrap();
                return st.dyn_geom.as_ref().map(|d| get(&d.cap, k, j)).unwrap_or_else(|| get(&self.cap, k, j));
            }
            Quantity::Cap2 => {
                let st = self.state.lock().unwrap();
                return st
                    .dyn_geom
                    .as_ref()
                    .map(|d| -get(&d.cap, 0, 1))
                    .unwrap_or_else(|| -get(&self.cap, 0, 1));
            }
            Quantity::CapDc2 => {
                let st = self.state.lock().unwrap();
                return st
                    .dyn_geom
                    .as_ref()
                    .map(|d| -get(&d.cap_dc, 0, 1))
                    .unwrap_or_else(|| -get(&self.cap_dc, 0, 1));
            }
            Quantity::Cond(k, j) => {
                if self.sigma_tc != 0.0
                    && let Some(g) = self.current_cond_matrix()
                {
                    return get(&g, k, j);
                }
                let st = self.state.lock().unwrap();
                return st.dyn_geom.as_ref().map(|d| get(&d.cond, k, j)).unwrap_or_else(|| get(&self.cond, k, j));
            }
            Quantity::Cond2 => {
                if self.sigma_tc != 0.0
                    && let Some(g) = self.current_cond_matrix()
                {
                    return -get(&g, 0, 1);
                }
                let st = self.state.lock().unwrap();
                return st.dyn_geom.as_ref().map(|d| -get(&d.cond, 0, 1)).unwrap_or_else(|| -get(&self.cond, 0, 1));
            }
            Quantity::ConductivityMean => return self.state.lock().unwrap().sigma_mean,
            Quantity::CoupledTemp => return self.state.lock().unwrap().temp_mean,
            Quantity::Tau => return self.uniform_tau(),
            _ => {}
        }
        let t = sim.time();
        match q {
            Quantity::Imposed(k) if !self.electrodes[k].wired => return self.electrodes[k].v.eval(t),
            Quantity::Applied(s) => return self.sources[s].g.eval(t),
            Quantity::Effective(s) => return self.weight(s, self.uniform_tau_or_first(s), t),
            Quantity::SourceCharge(s) => return self.source_charge(s, t),
            _ => {}
        }
        let cap_fallback = -self.state.lock().unwrap().dyn_geom.as_ref().map(|d| get(&d.cap, 0, 1)).unwrap_or_else(|| get(&self.cap, 0, 1));
        self.with_frame(sim, |fr, active_idx| match q {
            Quantity::Energy => fr.energy,
            Quantity::EMax => fr.emax,
            Quantity::EMean => fr.emean,
            Quantity::EXMean => fr.e_vec_mean[0],
            Quantity::EYMean => fr.e_vec_mean[1],
            Quantity::EZMean => fr.e_vec_mean[2],
            Quantity::VMin => fr.v_min,
            Quantity::VMax => fr.v_max,
            Quantity::VMean => fr.v_mean,
            Quantity::Joule => fr.joule,
            Quantity::JMax => fr.j_max,
            Quantity::JMean => fr.j_mean,
            Quantity::JXMean => fr.j_vec_mean[0],
            Quantity::JYMean => fr.j_vec_mean[1],
            Quantity::JZMean => fr.j_vec_mean[2],
            Quantity::JouleDensityMax => fr.q_joule_max,
            Quantity::JouleDensityMean => fr.q_joule_mean,
            Quantity::Charge(k) => fr.q.get(k).copied().unwrap_or(f64::NAN),
            Quantity::Current(k) => fr.cur.get(k).copied().unwrap_or(f64::NAN),
            Quantity::Conduction(k) => fr.cond.get(k).copied().unwrap_or(f64::NAN),
            Quantity::Potential(k) | Quantity::Imposed(k) => fr.pot.get(k).copied().unwrap_or(f64::NAN),
            Quantity::ActiveForce(d) => fr.elec_forces.get(active_idx).and_then(|v| v.get(d)).copied().unwrap_or(0.0),
            Quantity::ElecForce(k, d) => fr.elec_forces.get(k).and_then(|v| v.get(d)).copied().unwrap_or(0.0),
            Quantity::ElecForceMag(k) => fr
                .elec_forces
                .get(k)
                .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
                .unwrap_or(0.0),
            // Gauss's law over the part (the rows of K_ε sum to zero): the free charge inside balances the
            // electrode charges
            Quantity::FreeCharge => -fr.q.iter().sum::<f64>(),
            Quantity::Ratio2 => match (fr.q.first(), fr.pot.first(), fr.pot.get(1)) {
                (Some(q), Some(a), Some(b)) if a != b => q / (a - b),
                _ => cap_fallback,
            },
            _ => f64::NAN,
        })
    }

    fn uniform_tau_or_first(&self, s: usize) -> f64 {
        match self.mode {
            Mode::Conductive => {
                let src = &self.sources[s];
                if src.surface {
                    src.shares.first().map(|(n, _)| self.tau_n[*n as usize]).unwrap_or(f64::INFINITY)
                } else {
                    src.elems.first().map(|e| self.tau_e[*e as usize]).unwrap_or(f64::INFINITY)
                }
            }
            _ => self.uniform_tau(),
        }
    }

    fn source_charge(&self, s: usize, t: f64) -> f64 {
        let src = &self.sources[s];
        if src.surface {
            src.shares
                .iter()
                .map(|(n, w)| {
                    w * self.weight(
                        s,
                        if self.mode == Mode::Conductive { self.tau_n[*n as usize] } else { self.uniform_tau() },
                        t,
                    )
                })
                .sum()
        } else {
            src.elems
                .iter()
                .map(|e| {
                    self.core.vol[*e as usize]
                        * self.weight(
                            s,
                            if self.mode == Mode::Conductive { self.tau_e[*e as usize] } else { self.uniform_tau() },
                            t,
                        )
                })
                .sum()
        }
    }

    /// |E| per element [V/m] of the present state (3D result view).
    pub fn elem_field(&self, sim: &mut Sim) -> Vec<f32> {
        self.with_frame(sim, |fr, _| fr.emag.iter().map(|v| *v as f32).collect())
    }

    /// Nodal electric potential V [V] of the present state.
    pub fn nodal_potential(&self, sim: &mut Sim) -> Vec<f32> {
        self.with_frame(sim, |fr, _| fr.v.iter().map(|v| *v as f32).collect())
    }

    /// Element-averaged electric potential V_e [V] of the present state.
    pub fn elem_potential(&self, sim: &mut Sim) -> Vec<f32> {
        self.with_frame(sim, |fr, _| fr.v_elem.iter().map(|v| *v as f32).collect())
    }

    /// Per-element electric field vector [Ex, Ey, Ez] [V/m] of the present state.
    pub fn elem_e_vec(&self, sim: &mut Sim) -> Vec<[f32; 3]> {
        self.with_frame(sim, |fr, _| fr.evec.iter().map(|e| [e[0] as f32, e[1] as f32, e[2] as f32]).collect())
    }

    /// Per-element conduction current density vector J = σ E [A/m²] of the present state.
    pub fn elem_j_vec(&self, sim: &mut Sim) -> Vec<[f32; 3]> {
        self.with_frame(sim, |fr, _| fr.jvec.iter().map(|j| [j[0] as f32, j[1] as f32, j[2] as f32]).collect())
    }

    /// Per-element volumetric Joule power density q_J = σ |E|² [W/m³] of the present state.
    pub fn elem_joule_density(&self, sim: &mut Sim) -> Vec<f32> {
        self.with_frame(sim, |fr, _| fr.q_joule.iter().map(|q| *q as f32).collect())
    }

    /// Samples the dielectrophoresis field gradient $\nabla|\mathbf{E}|^2$ [V²/m³] onto a regular
    /// `(dims[0] × dims[1] × dims[2])` cell-centered grid spanning `[lo, lo + size]`, returning a
    /// structure-of-arrays `Vec<f32>` of length `3 * nx * ny * nz` (`[gx..., gy..., gz...]`, with
    /// `gz = 0` when `!dim3`) only when the electrostatic potential signature differs from `prev_sig`.
    ///
    /// Computes volume-weighted nodal $\mathbf{E}_a$ and $s_a = |\mathbf{E}_a|^2$, evaluates
    /// $\nabla s|_e = \sum_{a=0}^3 s_{t_e[a]} \nabla N_a$ on each linear tetrahedron, and samples
    /// each voxel center from its containing tetrahedron (falling back to the nearest centroid).
    pub fn sample_dep_grad_e2_grid_if_changed(
        &self,
        sim: &mut Sim,
        lo: [f64; 3],
        size: [f64; 3],
        dims: [usize; 3],
        dim3: bool,
        prev_sig: Option<u64>,
    ) -> Option<(u64, Vec<f32>)> {
        let [nx, ny, nz] = dims;
        let ne = self.core.tets.len();
        if nx == 0 || ny == 0 || nz == 0 || ne == 0 || self.core.n == 0 {
            return None;
        }
        self.with_frame(sim, |fr, _| {
            // FNV-1a 64-bit signature over f32-quantized nodal potentials (ignores sub-1e-7 noise)
            let mut sig: u64 = 0xcbf2_9ce4_8422_2325;
            for &v in &fr.v {
                let q = if v == 0.0 || !v.is_finite() { 0u32 } else { (v as f32).to_bits() };
                sig ^= q as u64;
                sig = sig.wrapping_mul(0x0000_0100_0000_01b3);
            }
            if prev_sig == Some(sig) {
                return None;
            }

            // Volume-weighted nodal E recovery -> nodal |E|^2
            let nn = self.core.n;
            let mut e_acc = vec![[0.0_f64; 3]; nn];
            let mut v_acc = vec![0.0_f64; nn];
            for (ei, t) in self.core.tets.iter().enumerate() {
                let vol = self.core.vol[ei];
                let ev = fr.evec[ei];
                for &nd in t {
                    let ni = nd as usize;
                    e_acc[ni][0] += vol * ev[0];
                    e_acc[ni][1] += vol * ev[1];
                    e_acc[ni][2] += vol * ev[2];
                    v_acc[ni] += vol;
                }
            }
            let mut e2_node = vec![0.0_f64; nn];
            for ni in 0..nn {
                if v_acc[ni] > 0.0 {
                    let inv = 1.0 / v_acc[ni];
                    let ex = e_acc[ni][0] * inv;
                    let ey = e_acc[ni][1] * inv;
                    let ez = e_acc[ni][2] * inv;
                    e2_node[ni] = ex * ex + ey * ey + ez * ez;
                }
            }

            // Per-tet gradient of |E|^2, AABBs, and centroids
            let mut grad_e2 = Vec::with_capacity(ne);
            let mut bb_lo = Vec::with_capacity(ne);
            let mut bb_hi = Vec::with_capacity(ne);
            let mut cen = Vec::with_capacity(ne);
            for (ei, t) in self.core.tets.iter().enumerate() {
                let g = &self.core.grad[ei];
                let mut ge = [0.0_f64; 3];
                let mut blo = [f64::INFINITY; 3];
                let mut bhi = [f64::NEG_INFINITY; 3];
                let mut c = [0.0_f64; 3];
                for a in 0..4 {
                    let ni = t[a] as usize;
                    let s = e2_node[ni];
                    let p = self.nodes[ni];
                    for d in 0..3 {
                        ge[d] += s * g[a][d];
                        blo[d] = blo[d].min(p[d]);
                        bhi[d] = bhi[d].max(p[d]);
                        c[d] += 0.25 * p[d];
                    }
                }
                for d in 0..3 {
                    if !ge[d].is_finite() {
                        ge[d] = 0.0;
                    }
                }
                grad_e2.push(ge);
                bb_lo.push(blo);
                bb_hi.push(bhi);
                cen.push(c);
            }

            let n_cells = nx * ny * nz;
            let mut out = vec![0.0_f32; 3 * n_cells];
            let dx = size[0] / nx as f64;
            let dy = size[1] / ny as f64;
            let dz = size[2] / nz as f64;
            let eps_b = 1e-6;

            for k in 0..nz {
                let pz = lo[2] + (k as f64 + 0.5) * dz;
                for j in 0..ny {
                    let py = lo[1] + (j as f64 + 0.5) * dy;
                    for i in 0..nx {
                        let px = lo[0] + (i as f64 + 0.5) * dx;
                        let pt = [px, py, pz];
                        let mut hit: Option<usize> = None;
                        let mut best_ei = 0usize;
                        let mut best_d2 = f64::INFINITY;
                        for ei in 0..ne {
                            let blo = bb_lo[ei];
                            let bhi = bb_hi[ei];
                            if px >= blo[0] - 1e-9
                                && px <= bhi[0] + 1e-9
                                && py >= blo[1] - 1e-9
                                && py <= bhi[1] + 1e-9
                                && pz >= blo[2] - 1e-9
                                && pz <= bhi[2] + 1e-9
                            {
                                let p0 = self.nodes[self.core.tets[ei][0] as usize];
                                let dp = sub3(pt, p0);
                                let g = &self.core.grad[ei];
                                let n1 = dot3(g[1], dp);
                                let n2 = dot3(g[2], dp);
                                let n3 = dot3(g[3], dp);
                                let n0 = 1.0 - n1 - n2 - n3;
                                if n0 >= -eps_b && n1 >= -eps_b && n2 >= -eps_b && n3 >= -eps_b {
                                    hit = Some(ei);
                                    break;
                                }
                            }
                            let c = cen[ei];
                            let d2 = (px - c[0]).powi(2) + (py - c[1]).powi(2) + (pz - c[2]).powi(2);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_ei = ei;
                            }
                        }
                        let ge = grad_e2[hit.unwrap_or(best_ei)];
                        let idx = (k * ny + j) * nx + i;
                        out[idx] = ge[0] as f32;
                        out[n_cells + idx] = ge[1] as f32;
                        out[2 * n_cells + idx] = if dim3 { ge[2] as f32 } else { 0.0 };
                    }
                }
            }
            Some((sig, out))
        })
    }

    /// Full field snapshot (nodal/elemental potential, E vector, and in conducting regions J vector
    /// and volumetric Joule power density) of the present Chrono state.
    pub fn field_snapshot(&self, sim: &mut Sim) -> ElectroFieldSnapshot {
        let conducts = self.mode != Mode::Electrostatic;
        self.with_frame(sim, |fr, _| ElectroFieldSnapshot {
            t: fr.t,
            nodal_potential: fr.v.iter().map(|v| *v as f32).collect(),
            elem_potential: fr.v_elem.iter().map(|v| *v as f32).collect(),
            elem_e: fr.evec.iter().map(|e| [e[0] as f32, e[1] as f32, e[2] as f32]).collect(),
            elem_e_mag: fr.emag.iter().map(|v| *v as f32).collect(),
            elem_j: if conducts {
                fr.jvec.iter().map(|j| [j[0] as f32, j[1] as f32, j[2] as f32]).collect()
            } else {
                Vec::new()
            },
            elem_joule_density: if conducts {
                fr.q_joule.iter().map(|q| *q as f32).collect()
            } else {
                Vec::new()
            },
            total_joule_power: fr.joule,
            stored_energy: fr.energy,
        })
    }

    /// Circuit port of the part, if any electrode is wired to a circuit pin.
    pub fn port(&self) -> Option<Port> {
        if !self.electrodes.iter().any(|e| e.wired) || self.cap.is_empty() {
            return None;
        }
        let n = self.electrodes.len();
        let mut induced: Vec<Option<FnSpec>> = vec![None; n];
        for (s, src) in self.sources.iter().enumerate() {
            if matches!(src.g, FnSpec::Const { .. }) {
                continue;
            }
            let rate = rate_table(&src.g, self.t_end, self.dt);
            for k in 0..n {
                let qk = self.induced[s][k];
                if qk == 0.0 {
                    continue;
                }
                let add: Vec<[f64; 2]> = rate.iter().map(|p| [p[0], qk * p[1]]).collect();
                induced[k] = Some(match induced[k].take() {
                    Some(FnSpec::Table { pts }) => {
                        FnSpec::Table { pts: pts.iter().zip(&add).map(|(a, b)| [a[0], a[1] + b[1]]).collect() }
                    }
                    _ => FnSpec::Table { pts: add },
                });
            }
        }
        let dynamic = !self.port_modes.is_empty() || !self.port_g.is_empty();
        Some(Port {
            electrodes: self.electrodes.clone(),
            c: self.cap.clone(),
            g: if dynamic { self.port_g.clone() } else { self.cond.clone() },
            induced,
            modes: self.port_modes.clone(),
            exact: self.mode != Mode::Conductive || dynamic || self.static_study,
            gmin: self.port_gmin(),
        })
    }

    /// Shunt conductance that the circuit may add at the port's nodes, see [`Port::gmin`].
    fn port_gmin(&self) -> f64 {
        let t = self.t_end.max(self.dt).max(1e-300);
        let mut y = (0..self.cap.len()).map(|k| self.cap[k][k].abs() / t).fold(f64::INFINITY, f64::min);
        for m in &self.port_modes {
            let ff: f64 = m.f.iter().map(|x| x * x).sum();
            y = y.min(if m.lumped { ff / (m.lambda * m.lambda * t) } else { ff / m.lambda });
        }
        if y.is_finite() && y > 0.0 { 1e-9 * y } else { 0.0 }
    }

    /// Starts the wired electrodes at the circuit's state of t = 0: `v[k]` is the node voltage of electrode k (entries
    /// of unwired electrodes are ignored). The electrode functions take these voltages and, in a transient study, the
    /// initial field is solved again with them, so that the potentials, the electrode charges and the circuit agree at
    /// t = 0 (no charge step in the first step, no rate jump in the conductive dielectric).
    pub fn start_wired(&self, sim: &mut Sim, v: &[f64]) -> Result<(), String> {
        if !self.electrodes.iter().any(|e| e.wired) {
            return Ok(());
        }
        for (k, e) in self.electrodes.iter().enumerate() {
            if e.wired {
                sim.function_set_const(e.fid, v.get(k).copied().unwrap_or(0.0));
            }
        }
        if self.transient {
            let x = self.static_field(0.0, v)?;
            sim.nodes_set_field(self.first, &x)?;
            if self.electro_force {
                self.init_mech(sim)?;
            }
        } else if self.static_study && self.owner.iter().any(|o| o.is_some()) {
            self.sync_static_conduction(sim, v)?;
        }
        Ok(())
    }

    /// Function ids of the wired electrodes and their component ids: set to the circuit node voltage every step.
    pub fn wired_functions(&self) -> Vec<(u32, i32)> {
        self.electrodes.iter().filter(|e| e.wired).map(|e| (e.comp, e.fid)).collect()
    }

    /// True when two-way Maxwell electrostatic surface pressure / ALE mesh morphing is enabled.
    pub fn has_mech_coupling(&self) -> bool {
        self.electro_force
    }

    /// Attaches a rigid body, FE node set, or FE node from an electrode's `mech` interface so
    /// Maxwell surface forces drive the structure and live structural motion morphs the dielectric mesh.
    pub fn attach_mech(
        &self,
        sim: &mut Sim,
        elec_comp_id: u32,
        frame: Option<crate::chrono::FrameRef>,
        set: Option<Arc<NodeSet>>,
    ) -> Result<bool, String> {
        if !self.electro_force {
            return Ok(false);
        }
        let Some(k) = self.electrodes.iter().position(|e| e.comp == elec_comp_id) else {
            return Ok(false);
        };
        let target = if let Some(s) = set.filter(|s| !s.nodes.is_empty() && !s.scalar) {
            let l_char = {
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for p in &self.nodes {
                    for d in 0..3 {
                        lo[d] = lo[d].min(p[d]);
                        hi[d] = hi[d].max(p[d]);
                    }
                }
                ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2))
                    .sqrt()
                    .max(1e-6)
            };
            let eps2 = (1e-6 * l_char).powi(2);
            let mut node_map = Vec::with_capacity(self.electrodes[k].nodes.len());
            for &ni in &self.electrodes[k].nodes {
                let mp = self.nodes[ni as usize];
                let mut d2s: Vec<(usize, f64)> = s
                    .pos
                    .iter()
                    .enumerate()
                    .map(|(j, sp)| {
                        let d2 = (mp[0] - sp[0]).powi(2) + (mp[1] - sp[1]).powi(2) + (mp[2] - sp[2]).powi(2);
                        (j, d2)
                    })
                    .collect();
                d2s.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                let d_min = d2s[0].1.sqrt();
                if d_min <= 1e-4 * l_char {
                    let tol2 = (1.05 * d_min + 1e-9 * l_char).powi(2);
                    let cols: Vec<usize> = d2s.iter().take_while(|(_, d2)| *d2 <= tol2).map(|(j, _)| *j).collect();
                    let w = 1.0 / (cols.len().max(1) as f64);
                    node_map.push((ni, cols.into_iter().map(|j| (j, w)).collect()));
                } else {
                    let m = d2s.len().min(4);
                    let mut chosen: Vec<(usize, f64)> = d2s[..m].iter().map(|&(j, d2)| (j, 1.0 / (d2 + eps2))).collect();
                    let sw: f64 = chosen.iter().map(|(_, w)| *w).sum();
                    for (_, w) in &mut chosen {
                        *w /= sw.max(1e-30);
                    }
                    node_map.push((ni, chosen));
                }
            }
            let mut q0 = vec![[1.0, 0.0, 0.0, 0.0]; s.nodes.len()];
            if s.mp.is_none() && s.rot {
                let st_nodes = sim.nodes_state(&s.nodes);
                for (j, row) in st_nodes.iter().enumerate() {
                    q0[j] = [row[6], row[7], row[8], row[9]];
                }
            }
            Some(MechTarget::FeSet { set: s, node_map, q0 })
        } else {
            match frame {
                Some(crate::chrono::FrameRef::Body(bid)) => {
                    let b = sim.body_get(bid);
                    let pos0 = [b[0], b[1], b[2]];
                    let q0 = [b[3], b[4], b[5], b[6]];
                    let mut fns = [-1i32; 6];
                    for d in 0..6 {
                        let fid = sim.function(0, &[0.0])?;
                        let mut e = [0.0; 3];
                        e[d % 3] = 1.0;
                        sim.body_load(bid, d >= 3, pos0, e, false, fid)?;
                        fns[d] = fid;
                    }
                    Some(MechTarget::Body { bid, pos0, q0, fns })
                }
                Some(crate::chrono::FrameRef::Node(nid)) => {
                    let n = sim.node_get(nid);
                    Some(MechTarget::Node { nid, pos0: [n[0], n[1], n[2]] })
                }
                Some(crate::chrono::FrameRef::Ground) => Some(MechTarget::Ground),
                None => None,
            }
        };
        if let Some(t) = target {
            let movable = !matches!(t, MechTarget::Ground);
            let mut st = self.state.lock().unwrap();
            if let Some(dg) = st.dyn_geom.as_deref_mut() {
                dg.mech_targets[k] = Some(t);
                if movable {
                    // Prefer the first movable coupled electrode for part-level force channels
                    let already_movable = dg
                        .mech_targets
                        .get(dg.active_elec)
                        .and_then(|o| o.as_ref())
                        .is_some_and(|m| !matches!(m, MechTarget::Ground));
                    if !already_movable || k < dg.active_elec {
                        dg.active_elec = k;
                    }
                }
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Initializes $t = 0$ electrostatic forces and frame on attached mechanical targets.
    pub fn init_mech(&self, sim: &mut Sim) -> Result<(), String> {
        if !self.electro_force {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap();
        let _ = self.solve_mech_step(&mut st, sim, 0.0, true, true)?;
        Ok(())
    }

    /// Pre-Chrono transient step: morphs to current geometry $\mathbf{x}(t_0)$, evaluates
    /// Maxwell surface forces at $V(t_1)$, and pushes loads into Chrono before `chrono_step_with`.
    pub fn sync_mech_pre(&self, sim: &mut Sim, t: f64) -> Result<(), String> {
        if !self.electro_force {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap();
        let _ = self.solve_mech_step(&mut st, sim, t, false, false)?;
        Ok(())
    }

    /// Post-Chrono transient step: reads deformed structural positions $\mathbf{x}(t_1)$, morphs
    /// the dielectric mesh via harmonic ALE smoothing, re-solves $K_\varepsilon(\mathbf{x}_1)V = f$,
    /// writes $V(t_1)$ to Chrono, updates live capacitance $C(\mathbf{x}_1)$, and commits frame.
    pub fn sync_mech_post(&self, sim: &mut Sim, t: f64) -> Result<(), String> {
        if !self.electro_force {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap();
        let _ = self.solve_mech_step(&mut st, sim, t, true, true)?;
        Ok(())
    }

    /// Static Picard step: syncs ALE dielectric geometry from Chrono, solves $K_\varepsilon V = f$,
    /// writes $V$ and Maxwell forces back to Chrono, and returns maximum nodal displacement change.
    pub fn sync_mech_static(&self, sim: &mut Sim, t: f64) -> Result<f64, String> {
        if !self.electro_force {
            return Ok(0.0);
        }
        let mut st = self.state.lock().unwrap();
        self.solve_mech_step(&mut st, sim, t, true, true)
    }

    fn solve_mech_step(
        &self,
        st: &mut State,
        sim: &mut Sim,
        t: f64,
        write_field: bool,
        commit_frame: bool,
    ) -> Result<f64, String> {
        let Some(mut dg) = st.dyn_geom.take() else {
            return Ok(0.0);
        };
        let res = (|| -> Result<f64, String> {
            let nn = dg.nodes0.len();
            let ne_el = self.electrodes.len();
            let fixed_elec: Vec<bool> = self.owner.iter().map(|o| o.is_some()).collect();
            let mut u_presc = vec![[0.0; 3]; nn];
            let mut max_presc = 0.0_f64;
            let mut fe_cur_positions: Vec<Option<Vec<[f64; 3]>>> = vec![None; ne_el];
            let mut ref_pts: Vec<Option<[f64; 3]>> = vec![None; ne_el];

            for (k, tgt) in dg.mech_targets.iter().enumerate() {
                match tgt {
                    Some(MechTarget::Body { bid, pos0, q0, .. }) => {
                        ref_pts[k] = Some(*pos0);
                        let b = sim.body_get(*bid);
                        let cur_p = [b[0], b[1], b[2]];
                        let dr = quat_to_mat3(quat_mul([b[3], b[4], b[5], b[6]], quat_conj(*q0)));
                        let dpos = sub3(cur_p, *pos0);
                        for &ni in &self.electrodes[k].nodes {
                            let i = ni as usize;
                            let r0 = sub3(dg.nodes0[i], *pos0);
                            let rr = mat3_mul_vec(dr, r0);
                            let u = [dpos[0] + rr[0] - r0[0], dpos[1] + rr[1] - r0[1], dpos[2] + rr[2] - r0[2]];
                            u_presc[i] = u;
                            max_presc = max_presc.max(u[0].abs()).max(u[1].abs()).max(u[2].abs());
                        }
                    }
                    Some(MechTarget::FeSet { set, node_map, q0 }) => {
                        let ns = set.nodes.len();
                        let mut cur_s = vec![[0.0; 3]; ns];
                        let mut quats = vec![[1.0, 0.0, 0.0, 0.0]; ns];
                        if let Some(mp_id) = set.mp {
                            let raw = sim.mp_nodes(mp_id);
                            for (j, &nid) in set.nodes.iter().enumerate() {
                                let idx = nid as usize;
                                cur_s[j] = if 4 * idx + 3 < raw.len() {
                                    [raw[4 * idx], raw[4 * idx + 1], raw[4 * idx + 2]]
                                } else {
                                    set.pos[j]
                                };
                            }
                        } else {
                            let sns = sim.nodes_state(&set.nodes);
                            for (j, row) in sns.iter().enumerate() {
                                cur_s[j] = [row[0], row[1], row[2]];
                                if set.rot {
                                    quats[j] = [row[6], row[7], row[8], row[9]];
                                } else if j < q0.len() {
                                    quats[j] = q0[j];
                                }
                            }
                        }
                        let drs: Vec<[[f64; 3]; 3]> = if set.rot {
                            quats.iter().zip(q0).map(|(&qc, &q)| quat_to_mat3(quat_mul(qc, quat_conj(q)))).collect()
                        } else {
                            Vec::new()
                        };
                        for (ni, weights) in node_map {
                            let i = *ni as usize;
                            let mut u = [0.0; 3];
                            for &(j, w) in weights {
                                let uj = sub3(cur_s[j], set.pos[j]);
                                if set.rot {
                                    let lever = sub3(dg.nodes0[i], set.pos[j]);
                                    let rotated = mat3_mul_vec(drs[j], lever);
                                    for d in 0..3 {
                                        u[d] += w * (uj[d] + rotated[d] - lever[d]);
                                    }
                                } else {
                                    for d in 0..3 {
                                        u[d] += w * uj[d];
                                    }
                                }
                            }
                            u_presc[i] = u;
                            max_presc = max_presc.max(u[0].abs()).max(u[1].abs()).max(u[2].abs());
                        }
                        fe_cur_positions[k] = Some(cur_s);
                    }
                    Some(MechTarget::Node { nid, pos0 }) => {
                        let s = sim.node_get(*nid);
                        let u = sub3([s[0], s[1], s[2]], *pos0);
                        for &ni in &self.electrodes[k].nodes {
                            let i = ni as usize;
                            u_presc[i] = u;
                        }
                        max_presc = max_presc.max(u[0].abs()).max(u[1].abs()).max(u[2].abs());
                    }
                    Some(MechTarget::Ground) | None => {}
                }
            }

            // Morph dielectric mesh via harmonic Laplace smoothing with invariant anti-inversion guard
            if max_presc > 1e-14 || dg.morphed {
                let mut u_full = dg.last_u.clone();
                for i in 0..nn {
                    if fixed_elec[i] {
                        u_full[i] = u_presc[i];
                    }
                }
                let zero = vec![0.0; nn];
                let mut comp = vec![0.0; nn];
                for d in 0..3 {
                    for i in 0..nn {
                        comp[i] = u_full[i][d];
                    }
                    dg.core.solve(&dg.k_lap, &fixed_elec, &zero, &mut comp)?;
                    for i in 0..nn {
                        u_full[i][d] = comp[i];
                    }
                }
                let cand_pos = |alpha: f64| -> Vec<[f64; 3]> {
                    (0..nn)
                        .map(|i| {
                            [
                                dg.nodes0[i][0] + alpha * u_full[i][0],
                                dg.nodes0[i][1] + alpha * u_full[i][1],
                                dg.nodes0[i][2] + alpha * u_full[i][2],
                            ]
                        })
                        .collect()
                };
                let valid_alpha = |pts: &[[f64; 3]]| -> bool {
                    for (ei, tet) in dg.core.tets.iter().enumerate() {
                        let d0 = dg.base_det[ei];
                        let p0 = pts[tet[0] as usize];
                        let a = [
                            sub3(pts[tet[1] as usize], p0),
                            sub3(pts[tet[2] as usize], p0),
                            sub3(pts[tet[3] as usize], p0),
                        ];
                        let det = dot3(a[0], cross3(a[1], a[2]));
                        if d0 > 0.0 && det < 0.02 * d0 {
                            return false;
                        }
                        if d0 < 0.0 && det > 0.02 * d0 {
                            return false;
                        }
                    }
                    true
                };
                let mut new_nodes = cand_pos(1.0);
                if !valid_alpha(&new_nodes) {
                    dg.clamped_noted = true;
                    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
                    for _ in 0..24 {
                        let mid = 0.5 * (lo + hi);
                        if valid_alpha(&cand_pos(mid)) {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    new_nodes = cand_pos(lo);
                    for ui in &mut u_full {
                        ui[0] *= lo;
                        ui[1] *= lo;
                        ui[2] *= lo;
                    }
                }
                let mut diff = 0.0_f64;
                for i in 0..nn {
                    for d in 0..3 {
                        diff = diff.max((new_nodes[i][d] - dg.nodes_cur[i][d]).abs());
                    }
                }
                if diff > 1e-13 {
                    dg.core.update_coords(&new_nodes)?;
                    dg.nodes_cur = new_nodes;
                    dg.k_eps = dg.core.matrix(&self.eps);
                    if self.mode != Mode::Electrostatic {
                        st.k_sig_cur = dg.core.matrix(&st.sigma_cur);
                    }
                    if ne_el <= MAX_PORTS {
                        let (mut cm, _, _) =
                            Self::unit_solves_core(&dg.core, &self.owner, ne_el, &fixed_elec, &dg.k_eps, &[dg.k_eps.as_slice()])?;
                        dg.cap = cm.remove(0);
                        if let Mode::Uniform { tau } = self.mode {
                            dg.cond = dg.cap.iter().map(|r| r.iter().map(|c| c / tau).collect()).collect();
                        }
                    }
                    dg.last_u = u_full;
                    dg.morphed = max_presc > 1e-14;
                    dg.geom_dirty = true;
                    st.frame = None;
                }
            }

            // Re-solve electric potential on morphed mesh
            let mut wired_vals = vec![0.0; ne_el];
            if self.electrodes.iter().any(|e| e.wired) {
                let sim_v = sim.nodes_field(self.first, dg.core.n);
                for (k, el) in self.electrodes.iter().enumerate() {
                    if el.wired && let Some(&n0) = el.nodes.first() {
                        wired_vals[k] = sim_v.get(n0 as usize).copied().unwrap_or(0.0);
                    }
                }
            }
            let pot = |k: usize| {
                if self.electrodes[k].wired { wired_vals[k] } else { self.electrodes[k].v.eval(t) }
            };
            let mut v: Vec<f64> = self.owner.iter().map(|o| o.map(pot).unwrap_or(0.0)).collect();
            let f_rhs = self.free_charge_core(&dg.core, t);
            dg.core.solve(&dg.k_eps, &fixed_elec, &f_rhs, &mut v)?;
            if write_field {
                sim.nodes_set_field(self.first, &v)?;
            }

            // Compute Maxwell electrostatic surface tractions & push loads to Chrono
            let evec = dg.core.field(&v);
            let (forces, torques, nodal_f) =
                self.compute_maxwell_tractions(&dg.core, &dg.nodes_cur, &evec, Some(&ref_pts));
            dg.elec_forces = forces.clone();

            let mut fe_forces: HashMap<i32, [f64; 3]> = HashMap::new();
            let add_f = |map: &mut HashMap<i32, [f64; 3]>, nid: i32, vec: [f64; 3]| {
                let e = map.entry(nid).or_insert([0.0; 3]);
                e[0] += vec[0];
                e[1] += vec[1];
                e[2] += vec[2];
            };
            for (k, tgt) in dg.mech_targets.iter().enumerate() {
                match tgt {
                    Some(MechTarget::Body { fns, .. }) => {
                        for d in 0..3 {
                            sim.function_set_const(fns[d], forces[k][d]);
                            sim.function_set_const(fns[3 + d], torques[k][d]);
                        }
                    }
                    Some(MechTarget::FeSet { set, node_map, .. }) => {
                        let cur_s = fe_cur_positions[k].as_deref().unwrap_or(&set.pos);
                        let ns = set.nodes.len();
                        let mut out_f = vec![[0.0; 3]; ns];
                        let mut local_idx = HashMap::with_capacity(self.electrodes[k].nodes.len());
                        for (li, &ni) in self.electrodes[k].nodes.iter().enumerate() {
                            local_idx.insert(ni, li);
                        }
                        for (ni, weights) in node_map {
                            if let Some(&li) = local_idx.get(ni) {
                                let fv = nodal_f[k][li];
                                for &(j, w) in weights {
                                    for d in 0..3 {
                                        out_f[j][d] += w * fv[d];
                                    }
                                }
                            }
                        }
                        // Conservative force + moment match against exact surface resultant on `cur_s`
                        if ns > 0 {
                            let inv_n = 1.0 / (ns as f64);
                            let mut xc = [0.0; 3];
                            for p in cur_s {
                                xc[0] += p[0] * inv_n;
                                xc[1] += p[1] * inv_n;
                                xc[2] += p[2] * inv_n;
                            }
                            let mut f_src = [0.0; 3];
                            let mut m_src = [0.0; 3];
                            for (li, &ni) in self.electrodes[k].nodes.iter().enumerate() {
                                let fv = nodal_f[k][li];
                                let r = sub3(dg.nodes_cur[ni as usize], xc);
                                let m = cross3(r, fv);
                                for d in 0..3 {
                                    f_src[d] += fv[d];
                                    m_src[d] += m[d];
                                }
                            }
                            let mut f_map = [0.0; 3];
                            let mut m_map = [0.0; 3];
                            for (j, fv) in out_f.iter().enumerate() {
                                let m = cross3(sub3(cur_s[j], xc), *fv);
                                for d in 0..3 {
                                    f_map[d] += fv[d];
                                    m_map[d] += m[d];
                                }
                            }
                            let df = sub3(f_src, f_map);
                            let dm = sub3(m_src, m_map);
                            let df_node = [df[0] * inv_n, df[1] * inv_n, df[2] * inv_n];
                            let mut r2_sum = 0.0;
                            for p in cur_s {
                                let r = sub3(*p, xc);
                                r2_sum += dot3(r, r);
                            }
                            for (j, fv) in out_f.iter_mut().enumerate() {
                                let mut tot = [fv[0] + df_node[0], fv[1] + df_node[1], fv[2] + df_node[2]];
                                if r2_sum > 1e-24 {
                                    let c_rot = cross3(dm, sub3(cur_s[j], xc));
                                    let inv_r2 = 1.0 / r2_sum;
                                    for d in 0..3 {
                                        tot[d] += c_rot[d] * inv_r2;
                                    }
                                }
                                *fv = tot;
                                add_f(&mut fe_forces, set.nodes[j], tot);
                            }
                        }
                    }
                    Some(MechTarget::Node { nid, .. }) => {
                        add_f(&mut fe_forces, *nid, forces[k]);
                    }
                    Some(MechTarget::Ground) | None => {}
                }
            }
            if !fe_forces.is_empty() {
                let mut entries: Vec<(i32, [f64; 3])> = fe_forces.into_iter().collect();
                entries.sort_by_key(|&(id, _)| id);
                let ids: Vec<i32> = entries.iter().map(|&(id, _)| id).collect();
                let fs: Vec<[f64; 3]> = entries.iter().map(|&(_, f)| f).collect();
                sim.nodes_ext_force(&ids, &fs)?;
            }

            if commit_frame {
                let (fr, qt) = self.compute_with(
                    &dg.core,
                    &dg.k_eps,
                    &dg.nodes_cur,
                    t,
                    v,
                    &st.prev,
                    &st.sigma_cur,
                    &st.k_sig_cur,
                );
                st.prev = Some((t, qt));
                st.frame = Some(fr);
                st.sigma_dirty = false;
                dg.geom_dirty = false;
            }

            let mut step_du = 0.0_f64;
            for i in 0..nn {
                for d in 0..3 {
                    step_du = step_du.max((dg.nodes_cur[i][d] - dg.last_static_nodes[i][d]).abs());
                }
            }
            dg.last_static_nodes.clone_from(&dg.nodes_cur);
            Ok(step_du)
        })();
        st.dyn_geom = Some(dg);
        res
    }
}

/// Linear interpolation in a table (held constant outside).
fn table_eval(pts: &[[f64; 2]], t: f64) -> f64 {
    if pts.is_empty() {
        return 0.0;
    }
    if t <= pts[0][0] {
        return pts[0][1];
    }
    let last = pts[pts.len() - 1];
    if t >= last[0] {
        return last[1];
    }
    let i = pts.partition_point(|p| p[0] <= t).max(1);
    let (a, b) = (pts[i - 1], pts[i]);
    if b[0] > a[0] { a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0]) } else { b[1] }
}

// =================================================================================================== tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Six Kuhn tetrahedra per cell of a structured grid; `map` places the logical node (i, j, k).
    fn kuhn(
        nx: usize,
        ny: usize,
        nz: usize,
        wrap_y: bool,
        map: impl Fn(usize, usize, usize) -> [f64; 3],
    ) -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
        let nyn = if wrap_y { ny } else { ny + 1 };
        let id = |i: usize, j: usize, k: usize| ((i * nyn + (j % nyn)) * (nz + 1) + k) as u32;
        let mut nodes = vec![];
        for i in 0..=nx {
            for j in 0..nyn {
                for k in 0..=nz {
                    nodes.push(map(i, j, k));
                }
            }
        }
        let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        let mut tets = vec![];
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..nz {
                    for p in perms {
                        let mut c = [0usize; 3];
                        let mut t = [id(i, j, k); 4];
                        for (s, ax) in p.iter().enumerate() {
                            c[*ax] += 1;
                            t[s + 1] = id(i + c[0], j + c[1], k + c[2]);
                        }
                        tets.push(t);
                    }
                }
            }
        }
        (nodes, tets)
    }

    /// Solve with electrodes given as node sets and potentials; returns (core, K_ε, V, charges).
    fn solve(
        nodes: &[[f64; 3]],
        tets: &[[u32; 4]],
        eps: f64,
        sets: &[Vec<usize>],
        v: &[f64],
        rho: f64,
    ) -> (Core, Vec<f64>, Vec<f64>, Vec<f64>) {
        let core = Core::new(nodes, tets).unwrap();
        let k = core.matrix(&vec![eps; tets.len()]);
        let mut fixed = vec![false; core.n];
        let mut x = vec![0.0; core.n];
        for (s, vs) in sets.iter().zip(v) {
            for i in s {
                fixed[*i] = true;
                x[*i] = *vs;
            }
        }
        let all: Vec<u32> = (0..tets.len() as u32).collect();
        let mut f = vec![0.0; core.n];
        for (n, w) in core.node_volumes(&all) {
            f[n as usize] = rho * w;
        }
        core.solve(&k, &fixed, &f, &mut x).unwrap();
        let q = sets.iter().map(|s| s.iter().map(|i| core.row_dot(&k, &x, *i) - f[*i]).sum()).collect();
        (core, k, x, q)
    }

    #[test]
    fn parallel_plate_is_exact() {
        let (d, a, v0, eps) = (0.01, 0.04, 100.0, 4.0 * EPS0);
        let (nodes, tets) =
            kuhn(4, 4, 4, false, |i, j, k| [d * i as f64 / 4.0, a * j as f64 / 4.0, a * k as f64 / 4.0]);
        let s0: Vec<usize> = (0..nodes.len()).filter(|i| nodes[*i][0] == 0.0).collect();
        let s1: Vec<usize> = (0..nodes.len()).filter(|i| (nodes[*i][0] - d).abs() < 1e-12).collect();
        let (core, k, x, q) = solve(&nodes, &tets, eps, &[s0, s1], &[v0, 0.0], 0.0);
        let c = eps * a * a / d;
        assert!((q[0] / v0 / c - 1.0).abs() < 1e-7, "C {}", q[0] / v0);
        assert!((q[0] + q[1]).abs() < 1e-7 * q[0].abs());
        let mut kx = vec![0.0; core.n];
        core.mul(&k, &x, &mut kx);
        let w: f64 = 0.5 * x.iter().zip(&kx).map(|(a, b)| a * b).sum::<f64>();
        assert!((w / (0.5 * c * v0 * v0) - 1.0).abs() < 1e-7);
        for e in core.field(&x) {
            assert!((e[0] / (v0 / d) - 1.0).abs() < 1e-7 && e[1].abs() < 1e-6 && e[2].abs() < 1e-6);
        }
    }

    #[test]
    fn coax_capacitance_converges_at_second_order() {
        let (a, b, lz, eps) = (1e-3f64, 3.5e-3f64, 1e-3f64, 2.25 * EPS0);
        let exact = 2.0 * std::f64::consts::PI * eps * lz / (b / a).ln();
        let mut errs = vec![];
        for (nr, nt) in [(4, 16), (8, 32)] {
            let map = |i: usize, j: usize, k: usize| {
                let r = a * (b / a).powf(i as f64 / nr as f64);
                let th = 2.0 * std::f64::consts::PI * j as f64 / nt as f64;
                [r * th.cos(), r * th.sin(), lz * k as f64]
            };
            let (nodes, tets) = kuhn(nr, nt, 1, true, map);
            let rad = |p: [f64; 3]| (p[0] * p[0] + p[1] * p[1]).sqrt();
            let sa: Vec<usize> = (0..nodes.len()).filter(|i| (rad(nodes[*i]) - a).abs() < 1e-9).collect();
            let sb: Vec<usize> = (0..nodes.len()).filter(|i| (rad(nodes[*i]) - b).abs() < 1e-9).collect();
            let (_, _, _, q) = solve(&nodes, &tets, eps, &[sa, sb], &[1.0, 0.0], 0.0);
            errs.push(q[0] / exact - 1.0);
        }
        // errors of an independent implementation of the same discretisation: +2.132e-2, +5.274e-3
        assert!((errs[0] - 2.132e-2).abs() < 2e-4 && (errs[1] - 5.274e-3).abs() < 1e-4, "{errs:?}");
        assert!(((errs[0] / errs[1]).log2() - 2.0).abs() < 0.1);
    }

    #[test]
    fn space_charge_slab_conserves_charge() {
        let (d, a, v0, eps, rho) = (0.01, 0.004, 50.0, 3.0 * EPS0, 1e-4);
        let n = 8;
        let (nodes, tets) =
            kuhn(n, 2, 2, false, |i, j, k| [d * i as f64 / n as f64, a * j as f64 / 2.0, a * k as f64 / 2.0]);
        let s0: Vec<usize> = (0..nodes.len()).filter(|i| nodes[*i][0] == 0.0).collect();
        let s1: Vec<usize> = (0..nodes.len()).filter(|i| (nodes[*i][0] - d).abs() < 1e-12).collect();
        let (_, _, x, q) = solve(&nodes, &tets, eps, &[s0, s1], &[v0, 0.0], rho);
        let area = a * a;
        assert!(((q[0] + q[1]) / (-rho * area * d) - 1.0).abs() < 1e-7);
        assert!((q[0] / ((eps * v0 / d - rho * d / 2.0) * area) - 1.0).abs() < 1e-7);
        for (p, v) in nodes.iter().zip(&x) {
            let exact = rho * p[0] * (d - p[0]) / (2.0 * eps) + v0 * (1.0 - p[0] / d);
            assert!((v - exact).abs() < 1e-7 * v0, "{v} vs {exact}");
        }
    }

    #[test]
    fn relaxation_table_is_exact_for_piecewise_linear_charge() {
        let (tau, tr) = (0.5, 2.0);
        let g = FnSpec::Table { pts: vec![[0.0, 0.0], [tr, 1.0], [5.0, 1.0]] };
        let tab = relax_table(&g, tau, 5.0, 0.01);
        let exact = |t: f64| {
            if t <= tr {
                (tau / tr) * (1.0 - (-t / tau).exp())
            } else {
                (tau / tr) * (1.0 - (-tr / tau).exp()) * (-(t - tr) / tau).exp()
            }
        };
        for t in [0.5, 1.0, 2.0, 3.0, 4.5] {
            assert!((table_eval(&tab, t) - exact(t)).abs() < 1e-6, "t = {t}");
        }
        // constant initial charge: e^(−t/τ)
        let tab = relax_table(&FnSpec::Const { v: 2.0 }, tau, 3.0, 0.01);
        assert!((table_eval(&tab, 1.0) - 2.0 * (-2.0f64).exp()).abs() < 1e-9);
        // insulator: h = g
        let tab = relax_table(&g, f64::INFINITY, 5.0, 0.01);
        assert!((table_eval(&tab, 1.0) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn maxwell_matrix_is_symmetric_with_zero_row_sums() {
        let (a, b, lz, eps) = (1e-3f64, 3.5e-3f64, 1e-3f64, 2.25 * EPS0);
        let (nr, nt) = (6, 24);
        let map = |i: usize, j: usize, k: usize| {
            let r = a * (b / a).powf(i as f64 / nr as f64);
            let th = 2.0 * std::f64::consts::PI * j as f64 / nt as f64;
            [r * th.cos(), r * th.sin(), lz * k as f64]
        };
        let (nodes, tets) = kuhn(nr, nt, 1, true, map);
        let core = Core::new(&nodes, &tets).unwrap();
        let k = core.matrix(&vec![eps; tets.len()]);
        let rad = |p: [f64; 3]| (p[0] * p[0] + p[1] * p[1]).sqrt();
        let sets: Vec<Vec<usize>> = vec![
            (0..nodes.len()).filter(|i| (rad(nodes[*i]) - a).abs() < 1e-9).collect(),
            (0..nodes.len()).filter(|i| (rad(nodes[*i]) - b).abs() < 1e-9 && nodes[*i][1] >= 0.0).collect(),
            (0..nodes.len()).filter(|i| (rad(nodes[*i]) - b).abs() < 1e-9 && nodes[*i][1] < 0.0).collect(),
        ];
        let mut fixed = vec![false; core.n];
        for s in &sets {
            for i in s {
                fixed[*i] = true;
            }
        }
        let mut c = vec![vec![0.0; 3]; 3];
        for j in 0..3 {
            let mut x = vec![0.0; core.n];
            for i in &sets[j] {
                x[*i] = 1.0;
            }
            core.solve(&k, &fixed, &vec![0.0; core.n], &mut x).unwrap();
            for kk in 0..3 {
                c[kk][j] = sets[kk].iter().map(|i| core.row_dot(&k, &x, *i)).sum();
            }
        }
        let s = c[0][0];
        for i in 0..3 {
            assert!(c[i].iter().sum::<f64>().abs() < 1e-6 * s);
            for j in 0..3 {
                assert!((c[i][j] - c[j][i]).abs() < 1e-6 * s);
                if i != j {
                    assert!(c[i][j] < 0.0);
                }
            }
        }
    }

    #[test]
    fn uniform_relaxation_keeps_the_port_a_parallel_rc() {
        // backward Euler of K_ε dV/dt + K_σ V = 0 (q-formulation) on a slab with an initial charge and a ramped
        // electrode: the electrode current equals C dV/dt + G V
        let (d, a, eps, sig) = (0.01, 0.004, 3.0 * EPS0, 3e-11);
        let tau = eps / sig;
        let n = 8;
        let (nodes, tets) = kuhn(n, 1, 1, false, |i, j, k| [d * i as f64 / n as f64, a * j as f64, a * k as f64]);
        let core = Core::new(&nodes, &tets).unwrap();
        let ke = core.matrix(&vec![eps; tets.len()]);
        let ks = core.matrix(&vec![sig; tets.len()]);
        let s0: Vec<usize> = (0..core.n).filter(|i| nodes[*i][0] == 0.0).collect();
        let s1: Vec<usize> = (0..core.n).filter(|i| (nodes[*i][0] - d).abs() < 1e-12).collect();
        let mut fixed = vec![false; core.n];
        for i in s0.iter().chain(&s1) {
            fixed[*i] = true;
        }
        let all: Vec<u32> = (0..tets.len() as u32).collect();
        let mut q = vec![0.0; core.n];
        for (nn, w) in core.node_volumes(&all) {
            q[nn as usize] = 1e-5 * w;
        }
        let vf = |t: f64| 10.0 * (t / tau).min(1.0);
        let h = tau / 20.0;
        let mut x = vec![0.0; core.n];
        core.solve(&ke, &fixed, &q, &mut x).unwrap();
        let qt = |x: &[f64]| -> f64 { s0.iter().map(|i| core.row_dot(&ke, x, *i)).sum() };
        let mut qprev = qt(&x);
        let a_mat: Vec<f64> = ke.iter().zip(&ks).map(|(e, s)| e + h * s).collect();
        let c = eps * a * a / d;
        let g = sig * a * a / d;
        let mut t = 0.0;
        for _ in 0..40 {
            t += h;
            for i in &s0 {
                x[*i] = vf(t);
            }
            for i in &s1 {
                x[*i] = 0.0;
            }
            core.solve(&a_mat, &fixed, &q, &mut x).unwrap();
            let mut kx = vec![0.0; core.n];
            core.mul(&ks, &x, &mut kx);
            for i in 0..core.n {
                if !fixed[i] {
                    q[i] -= h * kx[i];
                }
            }
            let qn = qt(&x);
            let i_part = (qn - qprev) / h + s0.iter().map(|i| kx[*i]).sum::<f64>();
            qprev = qn;
            let i_rc = c * (vf(t) - vf(t - h)) / h + g * vf(t);
            assert!((i_part - i_rc).abs() < 1e-6 * c * 10.0 / tau, "t = {t}: {i_part} vs {i_rc}");
        }
    }

    #[test]
    fn two_layer_port_has_one_maxwell_wagner_mode() {
        // insulating layer (ε1) in series with a leaky layer (ε2, σ2), equal thicknesses on a node plane: the reduced
        // port has one mode, τ = (ε1 d2 + ε2 d1)/(σ2 d1), and the instantaneous and relaxed capacitances of the
        // layered capacitor (independent implementation of the same reduction)
        let (d, a) = (0.02, 0.005);
        let (e1, e2, s2) = (2.0 * EPS0, 6.0 * EPS0, 1e-10);
        let n = 8;
        let (nodes, tets) = kuhn(n, 1, 1, false, |i, j, k| [d * i as f64 / n as f64, a * j as f64, a * k as f64]);
        let core = Core::new(&nodes, &tets).unwrap();
        let right: Vec<bool> =
            tets.iter().map(|t| t.iter().map(|k| nodes[*k as usize][0]).sum::<f64>() / 4.0 > 0.5 * d).collect();
        let ke = core.matrix(&right.iter().map(|r| if *r { e2 } else { e1 }).collect::<Vec<_>>());
        let ks = core.matrix(&right.iter().map(|r| if *r { s2 } else { 0.0 }).collect::<Vec<_>>());
        let sets: Vec<Vec<usize>> = vec![
            (0..core.n).filter(|i| nodes[*i][0] == 0.0).collect(),
            (0..core.n).filter(|i| (nodes[*i][0] - d).abs() < 1e-12).collect(),
        ];
        let mut fixed = vec![false; core.n];
        for i in sets.iter().flatten() {
            fixed[*i] = true;
        }
        let zero = vec![0.0; core.n];
        let xs: Vec<Vec<f64>> = (0..2)
            .map(|j| {
                let mut x = vec![0.0; core.n];
                for i in &sets[j] {
                    x[*i] = 1.0;
                }
                core.solve(&ke, &fixed, &zero, &mut x).unwrap();
                x
            })
            .collect();
        let tau = (e1 * 0.5 * d + e2 * 0.5 * d) / (s2 * 0.5 * d);
        let eta = 1e-6 * s2 / e2;
        let red = reduce_port(&core, &ke, &ks, &fixed, &xs, &[s2 / e2], eta, tau / 100.0, 5.0 * tau).unwrap();
        assert_eq!(red.modes.len(), 1, "modes {:?}", red.modes);
        let m = &red.modes[0];
        assert!(((1.0 / m.lambda) - tau).abs() < 1e-6 * tau, "τ = {} s, expected {tau} s", 1.0 / m.lambda);
        assert!((m.f[0] + m.f[1]).abs() < 1e-9 * m.f[0].abs(), "weights {:?} do not sum to zero", m.f);
        let area = a * a;
        let c_inst = area / (0.5 * d / e1 + 0.5 * d / e2);
        let c_dc = e1 * area / (0.5 * d);
        let c_mode = m.f[0] * m.f[0] / (m.lambda * m.lambda);
        assert!(
            ((red.c_dc[0][0]) - c_dc).abs() < 1e-6 * c_dc,
            "relaxed C {} F, expected ε1 A/d1 = {c_dc} F",
            red.c_dc[0][0]
        );
        assert!(
            ((red.c_dc[0][0] - c_mode) - c_inst).abs() < 1e-6 * c_dc,
            "instantaneous C {} F, expected {c_inst} F",
            red.c_dc[0][0] - c_mode
        );
        assert!(
            red.g_dc[0][0].abs() < 1e-9 * red.g_inf[0][0],
            "DC conductance {} S through an insulating layer",
            red.g_dc[0][0]
        );
        assert!(!m.lumped);
    }
}
