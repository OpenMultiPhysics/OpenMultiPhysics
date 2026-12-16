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
#[derive(Debug)]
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
        let mut vals = k.to_vec();
        let mut b = f.to_vec();
        for i in 0..n {
            for p in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.col[p] as usize;
                if fixed[i] {
                    vals[p] = if i == j { 1.0 } else { 0.0 };
                } else if fixed[j] {
                    b[i] -= vals[p] * x[j];
                    vals[p] = 0.0;
                }
            }
            if fixed[i] {
                b[i] = x[i];
            }
        }
        let a = CsrMatrix::new(n, n, self.row_ptr.clone(), self.col.iter().map(|&c| c as usize).collect(), vals)?;
        let amg = Amg::new(&a, &AmgOptions::default())
            .map_err(|e| format!("the potential problem is singular (does every region touch an electrode?): {e}"))?;
        let opts = SolverOptions { rtol: 0.0, atol: PCG_TOL * r0, max_iter: 10 * n + 100, ..Default::default() };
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
    pub name: String,
    pub part: i32,
    pub first: i32,
    pub nodes: Vec<[f64; 3]>,
    pub tets: Vec<[u32; 4]>,
    pub eps: Vec<f64>,
    pub sigma: Vec<f64>,
    pub electrodes: Vec<Electrode>,
    pub sources: Vec<Source>,
    pub regions: Vec<String>,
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
        let ne = tets.len();
        Ok(Builder {
            name: name.to_string(),
            part,
            first,
            nodes: mesh.nodes.clone(),
            tets,
            eps: vec![eps; ne],
            sigma: vec![sigma; ne],
            electrodes: vec![],
            sources: vec![],
            regions: vec![],
        })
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
    /// ∫σ|E|² [W]
    Joule,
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
}

// =================================================================================================== results

#[derive(Debug, Default)]
struct Frame {
    t: f64,
    v: Vec<f64>,
    emag: Vec<f64>,
    energy: f64,
    joule: f64,
    emax: f64,
    emean: f64,
    q: Vec<f64>,
    cond: Vec<f64>,
    cur: Vec<f64>,
    pot: Vec<f64>,
}

#[derive(Debug, Default)]
struct State {
    frame: Option<Frame>,
    /// time and Σ(K_ε V) of the electrodes at the previous distinct time (displacement currents)
    prev: Option<(f64, Vec<f64>)>,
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
    pub name: String,
    pub first: i32,
    pub mode: Mode,
    pub static_study: bool,
    /// transient study: the field starts from a consistent electrostatic solution
    pub transient: bool,
    pub electrodes: Vec<Electrode>,
    pub sources: Vec<Source>,
    core: Core,
    k_eps: Vec<f64>,
    k_sig: Vec<f64>,
    eps: Vec<f64>,
    sigma: Vec<f64>,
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

        let mut post = Post {
            name: name.clone(),
            first: self.first,
            mode,
            static_study: stat,
            transient,
            electrodes: self.electrodes,
            sources: self.sources,
            core,
            k_eps,
            k_sig,
            eps: self.eps,
            sigma: self.sigma,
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
            state: Mutex::new(State::default()),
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
        }

        // ------------------------------------------------------------ channels
        let mut ch = vec![];
        let mut put = |comp: &str, n: &str, unit: &'static str, q: Quantity| {
            ch.push(ChannelSpec { comp: comp.to_string(), name: n.to_string(), unit, q })
        };
        let conducts = mode != Mode::Electrostatic;
        put(&name, "stored energy W", "J", Quantity::Energy);
        put(&name, "electric field |E| max", "V/m", Quantity::EMax);
        put(&name, "electric field |E| mean", "V/m", Quantity::EMean);
        if !post.sources.is_empty() || mode == Mode::Conductive {
            put(&name, "free charge (total)", "C", Quantity::FreeCharge);
        }
        if conducts {
            put(&name, "Joule power", "W", Quantity::Joule);
        }
        if let Mode::Uniform { .. } = mode {
            put(&name, "relaxation time τ", "s", Quantity::Tau);
        }
        let have_cap = !post.cap.is_empty();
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
        for (k, el) in post.electrodes.iter().enumerate() {
            put(&el.name, "imposed potential", "V", Quantity::Imposed(k));
            put(&el.name, "surface potential (mean)", "V", Quantity::Potential(k));
            put(&el.name, "charge Q", "C", Quantity::Charge(k));
            put(&el.name, "current I (into part)", "A", Quantity::Current(k));
            if conducts {
                put(&el.name, "conduction current", "A", Quantity::Conduction(k));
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

    /// Σ_{i ∈ electrode k} (K x − f)_i for every electrode.
    fn residual_charges(&self, k: &[f64], x: &[f64], f: &[f64]) -> Vec<f64> {
        let mut q = vec![0.0; self.electrodes.len()];
        for (i, o) in self.owner.iter().enumerate() {
            if let Some(e) = o {
                q[*e] += self.core.row_dot(k, x, i) - f[i];
            }
        }
        q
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

    /// Nodal free charge [C] at time t (the effective densities of all sources).
    fn free_charge(&self, t: f64) -> Vec<f64> {
        let mut f = vec![0.0; self.core.n];
        for (s, src) in self.sources.iter().enumerate() {
            if src.surface {
                for (n, w) in &src.shares {
                    let tau = if self.mode == Mode::Conductive { self.tau_n[*n as usize] } else { self.uniform_tau() };
                    f[*n as usize] += w * self.weight(s, tau, t);
                }
            } else {
                for e in &src.elems {
                    let tau = if self.mode == Mode::Conductive { self.tau_e[*e as usize] } else { self.uniform_tau() };
                    let q = self.core.vol[*e as usize] / 4.0 * self.weight(s, tau, t);
                    for k in self.core.tets[*e as usize] {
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
        let f = self.free_charge(t);
        self.core.solve(&self.k_eps, &fixed, &f, &mut x)?;
        Ok(x)
    }

    fn compute(&self, t: f64, v: Vec<f64>, prev: &Option<(f64, Vec<f64>)>) -> (Frame, Vec<f64>) {
        let e = self.core.field(&v);
        let mut fr = Frame { t, ..Default::default() };
        let mut vol_sum = 0.0;
        let mut emean = 0.0;
        fr.emag = e.iter().map(|x| dot3(*x, *x).sqrt()).collect();
        for (i, m) in fr.emag.iter().enumerate() {
            let vol = self.core.vol[i];
            fr.energy += 0.5 * self.eps[i] * m * m * vol;
            fr.joule += self.sigma[i] * m * m * vol;
            fr.emax = fr.emax.max(*m);
            emean += m * vol;
            vol_sum += vol;
        }
        fr.emean = if vol_sum > 0.0 { emean / vol_sum } else { 0.0 };
        let f = self.free_charge(t);
        let zero = vec![0.0; self.core.n];
        fr.q = self.residual_charges(&self.k_eps, &v, &f);
        let qt = self.residual_charges(&self.k_eps, &v, &zero);
        fr.cond = self.residual_charges(&self.k_sig, &v, &zero);
        fr.cur = match prev {
            Some((tp, qp)) if t > *tp => {
                qt.iter().zip(qp).zip(&fr.cond).map(|((a, b), c)| (a - b) / (t - tp) + c).collect()
            }
            _ => fr.cond.clone(),
        };
        let ne = self.electrodes.len();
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

    /// Frame of the present Chrono state (cached while time and potentials are unchanged).
    fn with_frame<R>(&self, sim: &mut Sim, f: impl FnOnce(&Frame) -> R) -> R {
        let v = sim.nodes_field(self.first, self.core.n);
        let t = sim.time();
        let mut st = self.state.lock().unwrap();
        let fresh = match &st.frame {
            Some(fr) => fr.t == t && fr.v == v,
            None => false,
        };
        if !fresh {
            let (fr, qt) = self.compute(t, v, &st.prev);
            st.prev = Some((t, qt));
            st.frame = Some(fr);
        }
        f(st.frame.as_ref().unwrap())
    }

    /// Value of a quantity on the present Chrono state.
    pub fn eval(&self, sim: &mut Sim, q: Quantity) -> f64 {
        let get = |m: &Vec<Vec<f64>>, k: usize, j: usize| m.get(k).and_then(|r| r.get(j)).copied().unwrap_or(f64::NAN);
        match q {
            Quantity::Cap(k, j) => return get(&self.cap, k, j),
            Quantity::Cap2 => return -get(&self.cap, 0, 1),
            Quantity::CapDc2 => return -get(&self.cap_dc, 0, 1),
            Quantity::Cond(k, j) => return get(&self.cond, k, j),
            Quantity::Cond2 => return -get(&self.cond, 0, 1),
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
        self.with_frame(sim, |fr| match q {
            Quantity::Energy => fr.energy,
            Quantity::EMax => fr.emax,
            Quantity::EMean => fr.emean,
            Quantity::Joule => fr.joule,
            Quantity::Charge(k) => fr.q.get(k).copied().unwrap_or(f64::NAN),
            Quantity::Current(k) => fr.cur.get(k).copied().unwrap_or(f64::NAN),
            Quantity::Conduction(k) => fr.cond.get(k).copied().unwrap_or(f64::NAN),
            Quantity::Potential(k) | Quantity::Imposed(k) => fr.pot.get(k).copied().unwrap_or(f64::NAN),
            // Gauss's law over the part (the rows of K_ε sum to zero): the free charge inside balances the
            // electrode charges
            Quantity::FreeCharge => -fr.q.iter().sum::<f64>(),
            Quantity::Ratio2 => match (fr.q.first(), fr.pot.first(), fr.pot.get(1)) {
                (Some(q), Some(a), Some(b)) if a != b => q / (a - b),
                _ => -get(&self.cap, 0, 1),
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
        self.with_frame(sim, |fr| fr.emag.iter().map(|v| *v as f32).collect())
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
        }
        Ok(())
    }

    /// Function ids of the wired electrodes and their component ids: set to the circuit node voltage every step.
    pub fn wired_functions(&self) -> Vec<(u32, i32)> {
        self.electrodes.iter().filter(|e| e.wired).map(|e| (e.comp, e.fid)).collect()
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
