//! Tier 1 2D Planar Magnetostatics & Magnetoquasistatics ($A_z$) FEM solver on `Tri3` and `Tri6`.
//!
//! Governing strong form in domain $\Omega$ with out-of-plane depth $L_{\text{eff}}$:
//! $$-\nabla\cdot(\nu(|\mathbf{B}|)\,\nabla A_z) + \sigma\frac{\partial A_z}{\partial t} = J_s - \sigma\frac{\partial V_{\text{ext}}}{\partial z} + \nabla\times\mathbf{M}_{\text{eq}}\cdot\hat{\mathbf{z}},$$
//! where $\mathbf{B} = (\partial_y A_z, -\partial_x A_z, 0)$, $|\mathbf{B}| = |\nabla A_z|$, and
//! $\mathbf{M}_{\text{eq}} = \mathbf{B}_r / (\mu_0 \mu_{\text{rec}})$.
//!
//! Supports:
//! * Nonlinear Newton-Raphson with SPD consistent tangent $\nabla\mathbf{N}^T[\nu\mathbf{I} + 2\nu'\mathbf{g}\mathbf{g}^T]\nabla\mathbf{N}$
//!   and Armijo backtracking line search on magnetic energy $\Pi(\mathbf{a})$
//! * Time-harmonic MQS complex sparse solve $(\mathbf{K} + j\omega\mathbf{M}_\sigma)\tilde{\mathbf{a}} = \tilde{\mathbf{f}}$
//! * Implicit transient MQS (Backward Euler, Trapezoidal, BDF2, TR-BDF2 via `Coef`)
//! * Stranded windings and solid massive conductors (current- or voltage-driven)
//! * Dirichlet, Neumann, periodic / anti-periodic, and Kelvin far-field Robin BCs.

use super::linalg::{SparseComplexCache, SparseRealCache};
use super::materials::MagMaterial;
use super::{NU0, sweep_worker_count};
use crate::circuit::engine::Coef;
use crate::fe::{ElemShape, Mesh};
use faer::Mat;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

// ===================================================================================================
// Shared Triangle & 1D Edge Shape Functions and Quadrature Rules
// ===================================================================================================

/// 3-point degree-2 Dunavant quadrature on reference triangle $\{(\xi,\eta): \xi,\eta\ge 0, \xi+\eta\le 1\}$
/// (weights sum to $1/2$).
pub(crate) fn tri3_quad() -> [(f64, f64, f64); 3] {
    [(1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0), (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0), (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)]
}

/// 7-point degree-5 Dunavant symmetric interior quadrature on reference triangle (all weights $> 0$,
/// sum to $1/2$).
pub(crate) fn tri6_quad() -> [(f64, f64, f64); 7] {
    let s15 = 15.0f64.sqrt();
    let a1 = (9.0 - 2.0 * s15) / 21.0;
    let b1 = (6.0 + s15) / 21.0;
    let w1 = (155.0 + s15) / 2400.0;
    let a2 = (9.0 + 2.0 * s15) / 21.0;
    let b2 = (6.0 - s15) / 21.0;
    let w2 = (155.0 - s15) / 2400.0;
    [
        (1.0 / 3.0, 1.0 / 3.0, 9.0 / 80.0),
        (a1, b1, w1),
        (b1, a1, w1),
        (b1, b1, w1),
        (a2, b2, w2),
        (b2, a2, w2),
        (b2, b2, w2),
    ]
}

/// 3-point Gauss-Legendre quadrature on $[0, 1]$ (exact through degree 5, weights sum to $1$).
pub(crate) fn edge1d_quad3() -> [(f64, f64); 3] {
    let d = (3.0f64 / 5.0).sqrt() * 0.5;
    [(0.5 - d, 5.0 / 18.0), (0.5, 8.0 / 18.0), (0.5 + d, 5.0 / 18.0)]
}

/// 5-point Gauss-Legendre quadrature on $[0, 1]$ (exact through degree 9, weights sum to $1$).
pub(crate) fn edge1d_quad5() -> [(f64, f64); 5] {
    let x1 = 0.5 * (5.0 - 2.0 * (10.0f64 / 7.0).sqrt()).sqrt() / 3.0;
    let x2 = 0.5 * (5.0 + 2.0 * (10.0f64 / 7.0).sqrt()).sqrt() / 3.0;
    let w1 = (322.0 + 13.0 * 70.0f64.sqrt()) / 1800.0;
    let w2 = (322.0 - 13.0 * 70.0f64.sqrt()) / 1800.0;
    let w0 = 128.0 / 450.0;
    [(0.5 - x2, w2), (0.5 - x1, w1), (0.5, w0), (0.5 + x1, w1), (0.5 + x2, w2)]
}

#[inline]
pub(crate) fn shape_tri3(xi: f64, eta: f64) -> ([f64; 3], [[f64; 2]; 3]) {
    let n = [1.0 - xi - eta, xi, eta];
    let dn = [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]];
    (n, dn)
}

/// Quadratic `Tri6` shape functions in Chrono node order: corners `0, 1, 2`, mid-edges `3: 01, 4: 12, 5: 20`.
#[inline]
pub(crate) fn shape_tri6(xi: f64, eta: f64) -> ([f64; 6], [[f64; 2]; 6]) {
    let l0 = 1.0 - xi - eta;
    let l1 = xi;
    let l2 = eta;
    let n = [
        l0 * (2.0 * l0 - 1.0),
        l1 * (2.0 * l1 - 1.0),
        l2 * (2.0 * l2 - 1.0),
        4.0 * l0 * l1,
        4.0 * l1 * l2,
        4.0 * l2 * l0,
    ];
    let dn = [
        [-(4.0 * l0 - 1.0), -(4.0 * l0 - 1.0)],
        [4.0 * l1 - 1.0, 0.0],
        [0.0, 4.0 * l2 - 1.0],
        [4.0 * (l0 - l1), -4.0 * l1],
        [4.0 * l2, 4.0 * l1],
        [-4.0 * l2, 4.0 * (l0 - l2)],
    ];
    (n, dn)
}

#[inline]
pub(crate) fn shape_edge2(s: f64) -> ([f64; 2], [f64; 2]) {
    ([1.0 - s, s], [-1.0, 1.0])
}

#[inline]
pub(crate) fn shape_edge3(s: f64) -> ([f64; 3], [f64; 3]) {
    let n = [(1.0 - s) * (1.0 - 2.0 * s), s * (2.0 * s - 1.0), 4.0 * s * (1.0 - s)];
    let dn = [4.0 * s - 3.0, 4.0 * s - 1.0, 4.0 * (1.0 - 2.0 * s)];
    (n, dn)
}

/// Evaluates physical shape values, physical gradients `dN/d(x,y)`, physical position, and $|\det J|$
/// at reference coordinates $(\xi, \eta)$ on either `Tri3` or `Tri6` using fixed stack arrays
/// (indices `0..3` valid for `Tri3`, `0..6` valid for `Tri6`).
pub(crate) fn eval_tri_gp(
    coords: &[[f64; 2]],
    is_tri6: bool,
    xi: f64,
    eta: f64,
) -> Result<([f64; 6], [[f64; 2]; 6], [f64; 2], f64), String> {
    if !is_tri6 {
        let (n3, dn_ref) = shape_tri3(xi, eta);
        let mut j = [[0.0; 2]; 2];
        let mut xq = [0.0; 2];
        for a in 0..3 {
            xq[0] += n3[a] * coords[a][0];
            xq[1] += n3[a] * coords[a][1];
            j[0][0] += coords[a][0] * dn_ref[a][0];
            j[0][1] += coords[a][0] * dn_ref[a][1];
            j[1][0] += coords[a][1] * dn_ref[a][0];
            j[1][1] += coords[a][1] * dn_ref[a][1];
        }
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if det.abs() <= 1e-24 {
            return Err("degenerate Tri3 element (zero area)".into());
        }
        let inv00 = j[1][1] / det;
        let inv01 = -j[0][1] / det;
        let inv10 = -j[1][0] / det;
        let inv11 = j[0][0] / det;
        let mut nv = [0.0; 6];
        let mut dn = [[0.0; 2]; 6];
        for a in 0..3 {
            nv[a] = n3[a];
            dn[a] = [dn_ref[a][0] * inv00 + dn_ref[a][1] * inv10, dn_ref[a][0] * inv01 + dn_ref[a][1] * inv11];
        }
        Ok((nv, dn, xq, det.abs()))
    } else {
        let (nv, dn_ref) = shape_tri6(xi, eta);
        let mut j = [[0.0; 2]; 2];
        let mut xq = [0.0; 2];
        for a in 0..6 {
            xq[0] += nv[a] * coords[a][0];
            xq[1] += nv[a] * coords[a][1];
            j[0][0] += coords[a][0] * dn_ref[a][0];
            j[0][1] += coords[a][0] * dn_ref[a][1];
            j[1][0] += coords[a][1] * dn_ref[a][0];
            j[1][1] += coords[a][1] * dn_ref[a][1];
        }
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if det.abs() <= 1e-24 {
            return Err("degenerate or inverted Tri6 element".into());
        }
        let inv00 = j[1][1] / det;
        let inv01 = -j[0][1] / det;
        let inv10 = -j[1][0] / det;
        let inv11 = j[0][0] / det;
        let mut dn = [[0.0; 2]; 6];
        for a in 0..6 {
            dn[a] = [dn_ref[a][0] * inv00 + dn_ref[a][1] * inv10, dn_ref[a][0] * inv01 + dn_ref[a][1] * inv11];
        }
        Ok((nv, dn, xq, det.abs()))
    }
}

/// Precomputed static quadrature geometry at one Gauss point of a `Tri3`/`Tri6` element.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TriGpGeom {
    pub nv: [f64; 6],
    pub dn: [[f64; 2]; 6],
    pub xq: [f64; 2],
    pub wt: f64,
}

impl Default for TriGpGeom {
    fn default() -> Self {
        Self { nv: [0.0; 6], dn: [[0.0; 2]; 6], xq: [0.0; 2], wt: 0.0 }
    }
}

/// Precomputed static quadrature and centroid geometry for one `Tri3`/`Tri6` element.
#[derive(Clone, Debug)]
pub(crate) struct TriElemGeom {
    pub n_gp: usize,
    pub gps: [TriGpGeom; 7],
    pub nv_c: [f64; 6],
    pub dn_c: [[f64; 2]; 6],
    pub xq_c: [f64; 2],
}

pub(crate) fn build_tri_elem_geoms(
    nodes: &[[f64; 2]],
    elems: &[Vec<usize>],
    is_tri6: bool,
) -> Result<Vec<TriElemGeom>, String> {
    let q3 = tri3_quad();
    let q7 = tri6_quad();
    let qpts: &[(f64, f64, f64)] = if is_tri6 { &q7 } else { &q3 };
    let n_gp = qpts.len();
    let mut out = Vec::with_capacity(elems.len());
    for elem in elems {
        let nloc = elem.len();
        let mut coords = [[0.0; 2]; 6];
        for a in 0..nloc {
            coords[a] = nodes[elem[a]];
        }
        let mut gps = [TriGpGeom::default(); 7];
        for (q, &(xi, eta, wq)) in qpts.iter().enumerate() {
            let (nv, dn, xq, detj) = eval_tri_gp(&coords[..nloc], is_tri6, xi, eta)?;
            gps[q] = TriGpGeom { nv, dn, xq, wt: wq * detj };
        }
        let (nv_c, dn_c, xq_c, _) = eval_tri_gp(&coords[..nloc], is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
        out.push(TriElemGeom { n_gp, gps, nv_c, dn_c, xq_c });
    }
    Ok(out)
}

#[inline]
pub(crate) fn mix_u64(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(27)
}

/// Validates and extracts 2D `[x, y]` node coordinates and element node lists (`Tri3` or `Tri6`).
pub(crate) fn validate_tri_mesh(mesh: &Mesh) -> Result<(Vec<[f64; 2]>, Vec<Vec<usize>>, bool), String> {
    let is_tri6 = match mesh.shape {
        ElemShape::Tri3 => false,
        ElemShape::Tri6 => true,
        other => {
            return Err(format!("2D magnetic FEM supports Tri3 and Tri6 meshes, got {other:?}"));
        }
    };
    let n_expect = if is_tri6 { 6 } else { 3 };
    let nodes: Vec<[f64; 2]> = mesh.nodes.iter().map(|p| [p[0], p[1]]).collect();
    let mut elems = Vec::with_capacity(mesh.elems.len());
    for (ei, e) in mesh.elems.iter().enumerate() {
        if e.len() != n_expect {
            return Err(format!("element {ei} has {} nodes (expected {n_expect})", e.len()));
        }
        let mut idx = Vec::with_capacity(n_expect);
        for &k in e {
            let ku = k as usize;
            if ku >= nodes.len() {
                return Err(format!("element {ei} references out-of-range node {ku}"));
            }
            idx.push(ku);
        }
        elems.push(idx);
    }
    Ok((nodes, elems, is_tri6))
}

// ===================================================================================================
// DOF Elimination Map (Dirichlet + Periodic / Anti-Periodic Master-Slave)
// ===================================================================================================

#[derive(Clone, Debug, Default)]
pub(crate) struct DofMap {
    pub n_nodes: usize,
    pub n_free: usize,
    pub dof: Vec<Option<usize>>,
    pub sgn: Vec<f64>,
    pub fixed_val: Vec<f64>,
}

impl DofMap {
    pub fn build(
        n_nodes: usize,
        dirichlet: &[(usize, f64)],
        periodic_pairs: &[(usize, usize, f64)],
    ) -> Result<Self, String> {
        let mut parent: Vec<usize> = (0..n_nodes).collect();
        let mut parity: Vec<f64> = vec![1.0; n_nodes];

        fn find(parent: &mut [usize], parity: &mut [f64], mut x: usize) -> (usize, f64) {
            let mut s = 1.0;
            while parent[x] != x {
                s *= parity[x];
                x = parent[x];
            }
            (x, s)
        }

        for &(master, slave, rel_sgn) in periodic_pairs {
            if master >= n_nodes || slave >= n_nodes {
                return Err("periodic BC node index out of range".into());
            }
            let (rm, sm) = find(&mut parent, &mut parity, master);
            let (rs, ss) = find(&mut parent, &mut parity, slave);
            if rm != rs {
                // slave = rel_sgn * master => rs * ss = rel_sgn * rm * sm => parity[rs] = sm * ss * rel_sgn
                parent[rs] = rm;
                parity[rs] = sm * ss * rel_sgn;
            } else if (sm * ss * rel_sgn - 1.0).abs() > 1e-6 {
                return Err("conflicting periodic / anti-periodic parity cycle".into());
            }
        }

        let mut root_fixed = vec![false; n_nodes];
        let mut root_val = vec![0.0; n_nodes];
        for &(node, val) in dirichlet {
            if node >= n_nodes {
                return Err("Dirichlet BC node index out of range".into());
            }
            let (r, s) = find(&mut parent, &mut parity, node);
            root_fixed[r] = true;
            root_val[r] = s * val;
        }

        let mut root_dof = vec![None; n_nodes];
        let mut n_free = 0usize;
        for i in 0..n_nodes {
            if parent[i] == i && !root_fixed[i] {
                root_dof[i] = Some(n_free);
                n_free += 1;
            }
        }

        let mut dof = Vec::with_capacity(n_nodes);
        let mut sgn = Vec::with_capacity(n_nodes);
        let mut fixed_val = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            let (r, s) = find(&mut parent, &mut parity, i);
            dof.push(root_dof[r]);
            sgn.push(s);
            fixed_val.push(if root_fixed[r] { s * root_val[r] } else { 0.0 });
        }

        Ok(Self { n_nodes, n_free, dof, sgn, fixed_val })
    }

    #[inline]
    pub fn expand(&self, free_vec: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.n_nodes];
        for i in 0..self.n_nodes {
            out[i] = match self.dof[i] {
                Some(d) => self.sgn[i] * free_vec[d],
                None => self.fixed_val[i],
            };
        }
        out
    }

    #[inline]
    pub fn expand_complex(&self, free_vec: &[C64]) -> Vec<C64> {
        let mut out = vec![C64::new(0.0, 0.0); self.n_nodes];
        for i in 0..self.n_nodes {
            out[i] = match self.dof[i] {
                Some(d) => free_vec[d] * self.sgn[i],
                None => C64::new(self.fixed_val[i], 0.0),
            };
        }
        out
    }
}

// ===================================================================================================
// Public Model, Excitation, Boundary Condition & Solution Types
// ===================================================================================================

/// Region material and source specification in a 2D planar domain.
#[derive(Clone, Debug)]
pub struct RegionProp2D {
    pub mat: MagMaterial,
    /// Optional conductivity override [S/m] (e.g., `Some(0.0)` for laminated steels in 2D planar).
    pub sigma_override: Option<f64>,
    pub temp_c: f64,
    /// Unit magnetization direction `[mx, my]` in the $x$-$y$ plane (for permanent magnets).
    pub pm_dir: Option<[f64; 2]>,
    /// Imposed free current density $J_z$ [A/m²] (when not driven through a `Winding2D`).
    pub j_src: f64,
}

impl Default for RegionProp2D {
    fn default() -> Self {
        Self { mat: MagMaterial::air(), sigma_override: None, temp_c: 25.0, pm_dir: None, j_src: 0.0 }
    }
}

impl RegionProp2D {
    pub fn effective_sigma(&self) -> f64 {
        if let Some(s) = self.sigma_override {
            return s.max(0.0);
        }
        self.mat.sigma_at(self.temp_c)
    }
}

/// Boundary condition for 2D planar $A_z$ FEM.
#[derive(Clone, Debug)]
pub enum Bc2D {
    /// Fixed vector potential $A_z$ [Wb/m] on `nodes`.
    Dirichlet { nodes: Vec<u32>, values: Vec<f64> },
    /// Periodic ($+$) or anti-periodic ($-$) pairing of matched boundary nodes.
    Periodic { master: Vec<u32>, slave: Vec<u32>, anti: bool },
    /// Far-field asymptotic Kelvin/Robin condition $\nu_0 \frac{\partial A_z}{\partial n} + \nu_0 \frac{(\mathbf{x}-\mathbf{c})\cdot\mathbf{n}}{|\mathbf{x}-\mathbf{c}|^2} A_z = 0$
    /// (reduces to $\nu_0/R$ on a circular boundary of radius $R$ centered at `center`).
    /// Edges are `[n0, n1, mid_or_u32max]`.
    KelvinRobin { edges: Vec<[u32; 3]>, center: [f64; 2], radius: Option<f64> },
    /// Prescribed surface tangential magnetic field $H_t$ (`\nu \partial A_z / \partial n = h_t`) [A/m]
    /// along boundary edges `[n0, n1, mid_or_u32max]`.
    Neumann { edges: Vec<[u32; 3]>, h_t: f64 },
}

/// Stranded or solid conductor winding connected across one or more mesh regions.
#[derive(Clone, Debug)]
pub struct Winding2D {
    pub name: String,
    /// `(region_id, polarity_sign)` pairs (`+1.0` or `-1.0`).
    pub arms: Vec<(u32, f64)>,
    /// Total turns per arm (for stranded coils).
    pub turns: f64,
    /// If `true`, resolves eddy current skin/proximity effect inside the conductor cross-section.
    pub solid: bool,
    /// Reference conductivity [S/m] used for solid conductors or resistance scaling.
    pub sigma: f64,
    /// DC resistance of stranded winding at `t_ref` [$\Omega$].
    pub r_dc: f64,
    /// End-turn resistance [$\Omega$].
    pub r_end: f64,
    /// End-turn leakage inductance [H].
    pub l_end: f64,
    pub alpha_r: f64,
    pub t_ref: f64,
    pub temp_c: f64,
}

impl Default for Winding2D {
    fn default() -> Self {
        Self {
            name: "Winding".into(),
            arms: vec![],
            turns: 1.0,
            solid: false,
            sigma: 5.8e7,
            r_dc: 0.0,
            r_end: 0.0,
            l_end: 0.0,
            alpha_r: 0.00393,
            t_ref: 25.0,
            temp_c: 25.0,
        }
    }
}

impl Winding2D {
    pub fn resistance_at_temp(&self) -> f64 {
        let factor = (1.0 + self.alpha_r * (self.temp_c - self.t_ref)).max(0.05);
        if self.solid { self.r_end * factor } else { (self.r_dc + self.r_end) * factor }
    }

    pub fn sigma_at_temp(&self) -> f64 {
        if self.sigma <= 0.0 {
            return 0.0;
        }
        let factor = (1.0 + self.alpha_r * (self.temp_c - self.t_ref)).max(0.05);
        self.sigma / factor
    }
}

/// Excitation of one winding in a transient step.
#[derive(Clone, Copy, Debug)]
pub enum TransientExcitation {
    Current(f64),
    Voltage(f64),
}

/// Excitation of one winding in a time-harmonic MQS solve.
#[derive(Clone, Copy, Debug)]
pub enum HarmonicExcitation {
    Current(C64),
    Voltage(C64),
}

/// Point field sample returned by `eval_field_at`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FieldSample2D {
    pub az: f64,
    pub b: [f64; 2],
    pub h: [f64; 2],
    pub jz: f64,
    pub region: u32,
}

/// Solved static or transient 2D planar field state.
#[derive(Clone, Debug, Default)]
pub struct Fem2dSolution {
    pub az: Vec<f64>,
    /// Element centroid flux density $\mathbf{B} = (B_x, B_y)$ [T].
    pub elem_b: Vec<[f64; 2]>,
    /// Element centroid field strength $\mathbf{H} = (H_x, H_y)$ [A/m].
    pub elem_h: Vec<[f64; 2]>,
    /// Element centroid axial current density $J_z$ [A/m²].
    pub elem_jz: Vec<f64>,
    /// Element eddy Joule loss density [W/m³].
    pub elem_eddy_loss: Vec<f64>,
    /// Per-element permanent-magnet demagnetization margin `100 * (1 + H_par / H_cj)` [%]
    /// (`100.0` for non-magnet elements; `< 0` indicates irreversible demagnetization).
    pub elem_demag_margin_pct: Vec<f64>,
    pub max_b: f64,
    pub total_energy: f64,
    pub total_coenergy: f64,
    pub total_eddy_loss: f64,
    pub winding_currents: Vec<f64>,
    pub winding_voltages: Vec<f64>,
    pub winding_flux_linkage: Vec<f64>,
    pub winding_copper_loss: Vec<f64>,
    pub pm_min_demag_margin_pct: f64,
    pub pm_demagnetized: bool,
    pub newton_iters: usize,
}

/// Solved time-harmonic 2D planar complex MQS state ($\mathbf{A}(\mathbf{x},t) = \operatorname{Re}(\tilde{\mathbf{A}} e^{j\omega t})$).
#[derive(Clone, Debug, Default)]
pub struct Fem2dHarmonicSolution {
    pub omega: f64,
    pub az: Vec<C64>,
    pub elem_b: Vec<[C64; 2]>,
    pub elem_h: Vec<[C64; 2]>,
    pub elem_jz: Vec<C64>,
    /// Time-averaged volumetric eddy Joule loss density $\frac{1}{2}\sigma |E_z|^2$ [W/m³].
    pub elem_eddy_loss: Vec<f64>,
    /// Time-averaged volumetric magnetic hysteresis loss density
    /// $\frac{1}{2}\omega \operatorname{Im}(\tilde{\nu}) |\tilde{\mathbf{B}}|^2$ [W/m³]
    /// (zero when `mu_r_imag == 0`).
    pub elem_hyst_loss: Vec<f64>,
    pub max_b: f64,
    pub total_eddy_loss: f64,
    pub total_hyst_loss: f64,
    pub winding_currents: Vec<C64>,
    pub winding_voltages: Vec<C64>,
    pub winding_flux_linkage: Vec<C64>,
}

/// Precomputed winding arm FE projection data.
#[derive(Clone, Debug)]
pub(crate) struct CompiledWindingArm {
    pub region: u32,
    pub polarity: f64,
    pub area: f64,
    /// Nodal shape vector $c$ (stranded) or $d$ (solid) over all mesh nodes.
    pub vec_full: Vec<f64>,
    /// Reduced vector over free DOFs.
    pub vec_free: Vec<f64>,
    /// Fixed boundary offset $\sum_{i \in \text{fixed}} c_i A_{z,i}$.
    #[allow(dead_code)]
    pub fixed_dot: f64,
    /// Solid DC conductance $\int_{\Omega_m} \sigma_m\, d\Omega$ [S·m].
    pub g_arm: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledWinding {
    pub arms: Vec<CompiledWindingArm>,
}

/// 2D Planar $A_z$ Finite Element Solver.
#[derive(Clone, Debug)]
pub struct Fem2dModel {
    pub mesh: Mesh,
    pub nodes: Vec<[f64; 2]>,
    pub elems: Vec<Vec<usize>>,
    pub is_tri6: bool,
    pub depth: f64,
    pub regions: HashMap<u32, RegionProp2D>,
    pub elem_pm_dir: Vec<Option<[f64; 2]>>,
    pub bcs: Vec<Bc2D>,
    pub windings: Vec<Winding2D>,

    pub(crate) dof_map: DofMap,
    pub(crate) compiled_windings: Vec<CompiledWinding>,
    pub(crate) robin_trips: Vec<(usize, usize, f64)>,
    pub(crate) neumann_rhs: Vec<f64>,
    pub(crate) mass_trips: Vec<(usize, usize, f64)>,
    pub(crate) elem_geom: Vec<TriElemGeom>,

    // Transient history state (nodal + winding)
    pub(crate) a_curr: Vec<f64>,
    pub(crate) a_prev: Vec<f64>,
    pub(crate) a_prev2: Vec<f64>,
    pub(crate) da_dt_prev: Vec<f64>,
    pub(crate) i_curr: Vec<f64>,
    pub(crate) i_prev: Vec<f64>,
    pub(crate) i_prev2: Vec<f64>,
    pub(crate) di_dt_prev: Vec<f64>,
    pub(crate) psi_curr: Vec<f64>,
    pub(crate) psi_prev: Vec<f64>,
    pub(crate) psi_prev2: Vec<f64>,
    pub(crate) dpsi_dt_prev: Vec<f64>,

    cache_real: SparseRealCache,
    cache_ind: SparseRealCache,
    cache_cplx: SparseComplexCache,
    lin_f_mag0: Option<(u64, Vec<f64>)>,
    lin_inductance: Option<(u64, Vec<Vec<f64>>)>,
    pub(crate) rt_newton_tol: Option<f64>,
    pub(crate) epoch: u64,
    pub(crate) prepared: bool,
}

impl Fem2dModel {
    pub fn new(mesh: Mesh, depth: f64) -> Result<Self, String> {
        let (nodes, elems, is_tri6) = validate_tri_mesh(&mesh)?;
        let ne = elems.len();
        let nn = nodes.len();
        Ok(Self {
            mesh,
            nodes,
            elems,
            is_tri6,
            depth: depth.max(1e-9),
            regions: HashMap::new(),
            elem_pm_dir: vec![None; ne],
            bcs: Vec::new(),
            windings: Vec::new(),
            dof_map: DofMap::default(),
            compiled_windings: Vec::new(),
            robin_trips: Vec::new(),
            neumann_rhs: Vec::new(),
            mass_trips: Vec::new(),
            elem_geom: Vec::new(),
            a_curr: vec![0.0; nn],
            a_prev: vec![0.0; nn],
            a_prev2: vec![0.0; nn],
            da_dt_prev: vec![0.0; nn],
            i_curr: Vec::new(),
            i_prev: Vec::new(),
            i_prev2: Vec::new(),
            di_dt_prev: Vec::new(),
            psi_curr: Vec::new(),
            psi_prev: Vec::new(),
            psi_prev2: Vec::new(),
            dpsi_dt_prev: Vec::new(),
            cache_real: SparseRealCache::default(),
            cache_ind: SparseRealCache::default(),
            cache_cplx: SparseComplexCache::default(),
            lin_f_mag0: None,
            lin_inductance: None,
            rt_newton_tol: None,
            epoch: 1,
            prepared: false,
        })
    }

    /// Overrides the Newton-Raphson relative convergence tolerance (`None` restores the strict `1e-11` default).
    /// Intended for real-time fast profiles; regular, static, harmonic, optimization, and MC runs keep `None`.
    pub fn set_rt_newton_tol(&mut self, tol: Option<f64>) {
        self.rt_newton_tol = tol.map(|t| t.clamp(1e-13, 1e-2));
    }

    /// Returns `true` when every region uses a linear reluctivity (constant linear `B(H)` or PM recoil).
    pub fn is_linear(&self) -> bool {
        self.regions.values().all(|r| r.mat.nu_pm().is_some() || r.mat.bh.is_linear())
    }

    pub fn set_region(&mut self, reg: u32, prop: RegionProp2D) {
        self.regions.insert(reg, prop);
        self.prepared = false;
    }

    pub fn set_elem_pm_dirs(&mut self, dirs: Vec<Option<[f64; 2]>>) -> Result<(), String> {
        if dirs.len() != self.elems.len() {
            return Err("elem_pm_dirs length mismatch".into());
        }
        self.elem_pm_dir = dirs;
        self.lin_f_mag0 = None;
        Ok(())
    }

    pub fn add_bc(&mut self, bc: Bc2D) {
        self.bcs.push(bc);
        self.prepared = false;
    }

    pub fn add_winding(&mut self, w: Winding2D) -> usize {
        self.windings.push(w);
        self.i_curr.push(0.0);
        self.i_prev.push(0.0);
        self.i_prev2.push(0.0);
        self.di_dt_prev.push(0.0);
        self.prepared = false;
        self.windings.len() - 1
    }

    pub(crate) fn region_of(&self, ei: usize) -> &RegionProp2D {
        static AIR: std::sync::OnceLock<RegionProp2D> = std::sync::OnceLock::new();
        let rid = self.mesh.elem_region_of(ei);
        self.regions.get(&rid).unwrap_or_else(|| AIR.get_or_init(RegionProp2D::default))
    }

    /// Precomputes `DofMap`, boundary terms (Robin / Neumann), $\mathbf{M}_\sigma$, and winding projection vectors.
    pub fn prepare(&mut self) -> Result<(), String> {
        let nn = self.nodes.len();
        let mut dirichlet = Vec::new();
        let mut periodic = Vec::new();
        for bc in &self.bcs {
            match bc {
                Bc2D::Dirichlet { nodes, values } => {
                    for (k, &nid) in nodes.iter().enumerate() {
                        let v = values.get(k).copied().unwrap_or_else(|| values.first().copied().unwrap_or(0.0));
                        dirichlet.push((nid as usize, v));
                    }
                }
                Bc2D::Periodic { master, slave, anti } => {
                    if master.len() != slave.len() {
                        return Err("periodic BC master and slave node lists differ in length".into());
                    }
                    let sgn = if *anti { -1.0 } else { 1.0 };
                    for (&m, &s) in master.iter().zip(slave) {
                        periodic.push((m as usize, s as usize, sgn));
                    }
                }
                _ => {}
            }
        }
        self.dof_map = DofMap::build(nn, &dirichlet, &periodic)?;

        // Precompute Kelvin Robin and Neumann edge terms
        self.robin_trips.clear();
        self.neumann_rhs = vec![0.0; self.dof_map.n_free];
        let edge_gp = edge1d_quad3();
        for bc in &self.bcs {
            match bc {
                Bc2D::KelvinRobin { edges, center, radius } => {
                    for &ed in edges {
                        let is_q = ed[2] != u32::MAX && self.is_tri6;
                        let idx: Vec<usize> = if is_q {
                            vec![ed[0] as usize, ed[1] as usize, ed[2] as usize]
                        } else {
                            vec![ed[0] as usize, ed[1] as usize]
                        };
                        let pa = self.nodes[idx[0]];
                        let pb = self.nodes[idx[1]];
                        let dx = pb[0] - pa[0];
                        let dy = pb[1] - pa[1];
                        let len = dx.hypot(dy);
                        if len <= 1e-24 {
                            continue;
                        }
                        // Outward unit normal relative to center
                        let mut nx = dy / len;
                        let mut ny = -dx / len;
                        let mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
                        if (mid[0] - center[0]) * nx + (mid[1] - center[1]) * ny < 0.0 {
                            nx = -nx;
                            ny = -ny;
                        }
                        for (s, w) in edge_gp {
                            let (n1, xq): (Vec<f64>, [f64; 2]) = if is_q {
                                let (n, _) = shape_edge3(s);
                                let mut p = [0.0; 2];
                                for a in 0..3 {
                                    p[0] += n[a] * self.nodes[idx[a]][0];
                                    p[1] += n[a] * self.nodes[idx[a]][1];
                                }
                                (n.to_vec(), p)
                            } else {
                                let (n, _) = shape_edge2(s);
                                let p = [n[0] * pa[0] + n[1] * pb[0], n[0] * pa[1] + n[1] * pb[1]];
                                (n.to_vec(), p)
                            };
                            let rx = xq[0] - center[0];
                            let ry = xq[1] - center[1];
                            let r2 = (rx * rx + ry * ry).max(1e-24);
                            let coeff = if let Some(r_fix) = radius {
                                NU0 / r_fix.max(1e-12)
                            } else {
                                NU0 * (rx * nx + ry * ny).max(0.0) / r2
                            };
                            let wt = w * len * coeff;
                            for (a, &na) in idx.iter().enumerate() {
                                if let Some(da) = self.dof_map.dof[na] {
                                    let sa = self.dof_map.sgn[na];
                                    for (b, &nb) in idx.iter().enumerate() {
                                        let val = wt * n1[a] * n1[b];
                                        if let Some(db) = self.dof_map.dof[nb] {
                                            self.robin_trips.push((da, db, sa * self.dof_map.sgn[nb] * val));
                                        } else {
                                            self.neumann_rhs[da] -= sa * val * self.dof_map.fixed_val[nb];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Bc2D::Neumann { edges, h_t } => {
                    for &ed in edges {
                        let is_q = ed[2] != u32::MAX && self.is_tri6;
                        let idx: Vec<usize> = if is_q {
                            vec![ed[0] as usize, ed[1] as usize, ed[2] as usize]
                        } else {
                            vec![ed[0] as usize, ed[1] as usize]
                        };
                        let pa = self.nodes[idx[0]];
                        let pb = self.nodes[idx[1]];
                        let len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
                        for (s, w) in edge_gp {
                            let n1: Vec<f64> = if is_q { shape_edge3(s).0.to_vec() } else { shape_edge2(s).0.to_vec() };
                            let wt = w * len * h_t;
                            for (a, &na) in idx.iter().enumerate() {
                                if let Some(da) = self.dof_map.dof[na] {
                                    self.neumann_rhs[da] += self.dof_map.sgn[na] * wt * n1[a];
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Precompute conductivity mass matrix M_sigma on free DOFs
        self.mass_trips.clear();
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        // Also collect per-region areas for winding arm normalization
        let mut region_area: HashMap<u32, f64> = HashMap::new();
        for (ei, elem) in self.elems.iter().enumerate() {
            let rid = self.mesh.elem_region_of(ei);
            let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
            let sigma = self.region_of(ei).effective_sigma();
            let nloc = elem.len();
            let mut area_e = 0.0;
            for &(xi, eta, w) in qpts {
                let (nv, _, _, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                let wt = w * detj;
                area_e += wt;
                if sigma > 0.0 {
                    for a in 0..nloc {
                        if let Some(da) = self.dof_map.dof[elem[a]] {
                            let sa = self.dof_map.sgn[elem[a]];
                            for b in 0..nloc {
                                if let Some(db) = self.dof_map.dof[elem[b]] {
                                    self.mass_trips.push((
                                        da,
                                        db,
                                        sa * self.dof_map.sgn[elem[b]] * wt * sigma * nv[a] * nv[b],
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            *region_area.entry(rid).or_insert(0.0) += area_e;
        }

        // Compile windings
        self.compiled_windings.clear();
        let mut solid_bars = 0usize;
        for w in &self.windings {
            let mut arms = Vec::with_capacity(w.arms.len());
            let sigma_w = w.sigma_at_temp();
            for &(reg, pol) in &w.arms {
                let area = region_area.get(&reg).copied().unwrap_or(0.0);
                if area <= 0.0 {
                    return Err(format!("winding '{}' region {reg} has zero area", w.name));
                }
                let mut vec_full = vec![0.0; nn];
                let scale = if w.solid { sigma_w } else { pol * w.turns / area };
                for (ei, elem) in self.elems.iter().enumerate() {
                    if self.mesh.elem_region_of(ei) != reg {
                        continue;
                    }
                    let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
                    for &(xi, eta, wq) in qpts {
                        let (nv, _, _, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                        let wt = wq * detj * scale;
                        for (a, &na) in elem.iter().enumerate() {
                            vec_full[na] += wt * nv[a];
                        }
                    }
                }
                let mut vec_free = vec![0.0; self.dof_map.n_free];
                let mut fixed_dot = 0.0;
                for i in 0..nn {
                    if let Some(d) = self.dof_map.dof[i] {
                        vec_free[d] += self.dof_map.sgn[i] * vec_full[i];
                    } else {
                        fixed_dot += vec_full[i] * self.dof_map.fixed_val[i];
                    }
                }
                if w.solid {
                    solid_bars += 1;
                }
                arms.push(CompiledWindingArm {
                    region: reg,
                    polarity: pol,
                    area,
                    vec_full,
                    vec_free,
                    fixed_dot,
                    g_arm: if w.solid { sigma_w * area } else { 0.0 },
                });
            }
            self.compiled_windings.push(CompiledWinding { arms });
        }

        self.psi_curr.resize(solid_bars, 0.0);
        self.psi_prev.resize(solid_bars, 0.0);
        self.psi_prev2.resize(solid_bars, 0.0);
        self.dpsi_dt_prev.resize(solid_bars, 0.0);

        self.elem_geom = build_tri_elem_geoms(&self.nodes, &self.elems, self.is_tri6)?;
        self.lin_f_mag0 = None;
        self.lin_inductance = None;
        self.cache_real.invalidate_numeric();
        self.cache_ind.invalidate_numeric();
        self.epoch += 1;
        self.prepared = true;
        Ok(())
    }

    pub(crate) fn initial_linear_nu(&self) -> Vec<f64> {
        (0..self.elems.len())
            .map(|ei| {
                let p = self.region_of(ei);
                if let Some(np) = p.mat.nu_pm() { np } else { p.mat.bh.eval_nu_dnu(0.0).0 }
            })
            .collect()
    }

    pub(crate) fn assemble_complex_stiffness(
        &self,
        elem_nu: &[f64],
    ) -> Result<(Vec<(usize, usize, C64)>, Vec<C64>), String> {
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        let use_geom = self.elem_geom.len() == self.elems.len();
        let mut trips: Vec<(usize, usize, C64)> =
            self.robin_trips.iter().map(|&(r, c, v)| (r, c, C64::new(v, 0.0))).collect();
        let mut rhs: Vec<C64> = self.neumann_rhs.iter().map(|&v| C64::new(v, 0.0)).collect();

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let nu_c = prop.mat.complex_reluctivity_from_nu(elem_nu[ei]);
            let j_src = prop.j_src;
            let nloc = elem.len();
            let mut coords = [[0.0; 2]; 6];
            if !use_geom {
                for a in 0..nloc {
                    coords[a] = self.nodes[elem[a]];
                }
            }
            let n_gp = if use_geom { self.elem_geom[ei].n_gp } else { qpts.len() };
            for q in 0..n_gp {
                let (nv, dn, wt) = if use_geom {
                    let g = &self.elem_geom[ei].gps[q];
                    (g.nv, g.dn, g.wt)
                } else {
                    let (xi, eta, w) = qpts[q];
                    let (nv, dn, _, detj) = eval_tri_gp(&coords[..nloc], self.is_tri6, xi, eta)?;
                    (nv, dn, w * detj)
                };
                for a in 0..nloc {
                    if let Some(da) = self.dof_map.dof[elem[a]] {
                        let sa = self.dof_map.sgn[elem[a]];
                        if j_src != 0.0 {
                            rhs[da] += C64::new(sa * wt * j_src * nv[a], 0.0);
                        }
                        for b in 0..nloc {
                            let k_ab = nu_c * (wt * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1]));
                            if let Some(db) = self.dof_map.dof[elem[b]] {
                                trips.push((da, db, k_ab * (sa * self.dof_map.sgn[elem[b]])));
                            } else {
                                rhs[da] -= k_ab * (sa * self.dof_map.fixed_val[elem[b]]);
                            }
                        }
                    }
                }
            }
        }
        Ok((trips, rhs))
    }

    pub(crate) fn assemble_linear_stiffness(
        &self,
        elem_nu: &[f64],
    ) -> Result<(Vec<(usize, usize, f64)>, Vec<f64>), String> {
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        let use_geom = self.elem_geom.len() == self.elems.len();
        let mut trips = self.robin_trips.clone();
        let mut rhs = self.neumann_rhs.clone();

        for (ei, elem) in self.elems.iter().enumerate() {
            let nu_e = elem_nu[ei];
            let j_src = self.region_of(ei).j_src;
            let nloc = elem.len();
            let mut coords = [[0.0; 2]; 6];
            if !use_geom {
                for a in 0..nloc {
                    coords[a] = self.nodes[elem[a]];
                }
            }
            let n_gp = if use_geom { self.elem_geom[ei].n_gp } else { qpts.len() };
            for q in 0..n_gp {
                let (nv, dn, wt) = if use_geom {
                    let g = &self.elem_geom[ei].gps[q];
                    (g.nv, g.dn, g.wt)
                } else {
                    let (xi, eta, w) = qpts[q];
                    let (nv, dn, _, detj) = eval_tri_gp(&coords[..nloc], self.is_tri6, xi, eta)?;
                    (nv, dn, w * detj)
                };
                for a in 0..nloc {
                    if let Some(da) = self.dof_map.dof[elem[a]] {
                        let sa = self.dof_map.sgn[elem[a]];
                        if j_src != 0.0 {
                            rhs[da] += sa * wt * j_src * nv[a];
                        }
                        for b in 0..nloc {
                            let k_ab = wt * nu_e * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1]);
                            if let Some(db) = self.dof_map.dof[elem[b]] {
                                trips.push((da, db, sa * self.dof_map.sgn[elem[b]] * k_ab));
                            } else {
                                rhs[da] -= sa * k_ab * self.dof_map.fixed_val[elem[b]];
                            }
                        }
                    }
                }
            }
        }
        Ok((trips, rhs))
    }

    /// Evaluates element residual vectors, optional SPD tangent blocks, and optional energy
    /// contributions across all triangles in parallel (bounded by `crate::run::thread_budget()`).
    pub(crate) fn eval_magnetic_elems(
        &self,
        a_full: &[f64],
        with_tangent: bool,
        with_energy: bool,
    ) -> Result<Vec<([f64; 6], [f64; 36], f64)>, String> {
        let ne = self.elems.len();
        let use_geom = self.elem_geom.len() == ne;
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        let is_tri6 = self.is_tri6;
        let nodes = &self.nodes;
        let elems = &self.elems;
        let elem_geom = &self.elem_geom;
        let elem_pm_dir = &self.elem_pm_dir;

        let eval_one = |ei: usize| -> Result<([f64; 6], [f64; 36], f64), String> {
            let elem = &elems[ei];
            let prop = self.region_of(ei);
            let nloc = elem.len();
            let mut ae = [0.0; 6];
            for a in 0..nloc {
                ae[a] = a_full[elem[a]];
            }
            let mut re = [0.0; 6];
            let mut ke = [0.0; 36];
            let mut pi_e = 0.0;

            // PM magnetization vector M_eq = M_mag * dir
            let m_vec = if let Some(pm) = &prop.mat.pm {
                let dir = elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
                let dlen = dir[0].hypot(dir[1]).max(1e-12);
                let mm = pm.magnetization(prop.temp_c);
                [mm * dir[0] / dlen, mm * dir[1] / dlen]
            } else {
                [0.0, 0.0]
            };
            let nu_pm = prop.mat.nu_pm();

            if !is_tri6 && use_geom {
                // Constant-gradient Tri3: 1 material evaluation equals exact 3-GP quadrature.
                let g = &elem_geom[ei];
                let area = g.gps[0].wt + g.gps[1].wt + g.gps[2].wt;
                let dn = &g.dn_c;
                let gx = dn[0][0] * ae[0] + dn[1][0] * ae[1] + dn[2][0] * ae[2];
                let gy = dn[0][1] * ae[0] + dn[1][1] * ae[1] + dn[2][1] * ae[2];
                let b2 = gx * gx + gy * gy;
                let (nu, dnu, w_dens) = if let Some(np) = nu_pm {
                    (np, 0.0, if with_energy { 0.5 * np * b2 } else { 0.0 })
                } else {
                    let (nuv, dnuv) = prop.mat.bh.eval_nu_dnu(b2);
                    let wd = if with_energy { prop.mat.bh.energy_density(b2.sqrt()) } else { 0.0 };
                    (nuv, dnuv, wd)
                };
                if with_energy {
                    pi_e += area * w_dens;
                }
                let j_third = (area / 3.0) * prop.j_src;
                for a in 0..3 {
                    let pm_rhs = m_vec[0] * dn[a][1] - m_vec[1] * dn[a][0];
                    let g_a = dn[a][0] * gx + dn[a][1] * gy;
                    re[a] = area * (nu * g_a - pm_rhs) - j_third;
                    if with_energy {
                        pi_e -= (area * pm_rhs + j_third) * ae[a];
                    }
                    if with_tangent {
                        for b in 0..3 {
                            let g_b = dn[b][0] * gx + dn[b][1] * gy;
                            let d_ab = nu * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1]) + 2.0 * dnu * g_a * g_b;
                            ke[a * 3 + b] = area * d_ab;
                        }
                    }
                }
            } else {
                let mut coords = [[0.0; 2]; 6];
                if !use_geom {
                    for a in 0..nloc {
                        coords[a] = nodes[elem[a]];
                    }
                }
                let n_gp = if use_geom { elem_geom[ei].n_gp } else { qpts.len() };
                for q in 0..n_gp {
                    let (nv, dn, wt) = if use_geom {
                        let g = &elem_geom[ei].gps[q];
                        (g.nv, g.dn, g.wt)
                    } else {
                        let (xi, eta, w) = qpts[q];
                        let (nv, dn, _, detj) = eval_tri_gp(&coords[..nloc], is_tri6, xi, eta)?;
                        (nv, dn, w * detj)
                    };
                    let mut gx = 0.0;
                    let mut gy = 0.0;
                    for a in 0..nloc {
                        gx += dn[a][0] * ae[a];
                        gy += dn[a][1] * ae[a];
                    }
                    let b2 = gx * gx + gy * gy;
                    let (nu, dnu, w_dens) = if let Some(np) = nu_pm {
                        (np, 0.0, if with_energy { 0.5 * np * b2 } else { 0.0 })
                    } else {
                        let (nuv, dnuv) = prop.mat.bh.eval_nu_dnu(b2);
                        let wd = if with_energy { prop.mat.bh.energy_density(b2.sqrt()) } else { 0.0 };
                        (nuv, dnuv, wd)
                    };
                    if with_energy {
                        pi_e += wt * w_dens;
                    }
                    for a in 0..nloc {
                        let pm_rhs = m_vec[0] * dn[a][1] - m_vec[1] * dn[a][0];
                        let j_rhs = prop.j_src * nv[a];
                        let g_a = dn[a][0] * gx + dn[a][1] * gy;
                        re[a] += wt * (nu * g_a - pm_rhs - j_rhs);
                        if with_energy {
                            pi_e -= wt * (pm_rhs + j_rhs) * ae[a];
                        }
                        if with_tangent {
                            for b in 0..nloc {
                                let d_ab = nu * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1])
                                    + 2.0 * dnu * g_a * (dn[b][0] * gx + dn[b][1] * gy);
                                ke[a * nloc + b] += wt * d_ab;
                            }
                        }
                    }
                }
            }
            Ok((re, ke, pi_e))
        };

        if ne >= 128 && crate::run::thread_budget() > 1 {
            crate::run::run_with_budget(|| (0..ne).into_par_iter().map(eval_one).collect())
        } else {
            (0..ne).map(eval_one).collect()
        }
    }

    /// Assembles element magnetic residual, optional SPD tangent (`with_tangent`), and energy
    /// $\Pi_{\text{mag}}$ (when `with_energy` is `true`) at full nodal vector `a_full`.
    pub(crate) fn assemble_magnetic_opts(
        &self,
        a_full: &[f64],
        with_tangent: bool,
        with_energy: bool,
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>, f64), String> {
        let nf = self.dof_map.n_free;
        let mut res = vec![0.0; nf];
        for (i, &v) in self.neumann_rhs.iter().enumerate() {
            res[i] -= v;
        }
        let mut trips = if with_tangent {
            let nloc_est = if self.is_tri6 { 6 } else { 3 };
            let mut t = Vec::with_capacity(self.robin_trips.len() + self.elems.len() * nloc_est * nloc_est);
            t.extend_from_slice(&self.robin_trips);
            t
        } else {
            Vec::new()
        };
        let mut pi_mag = 0.0;

        // Compute Robin terms from compressed free vector
        let mut a_free = vec![0.0; nf];
        for i in 0..self.nodes.len() {
            if let Some(d) = self.dof_map.dof[i] {
                a_free[d] = self.dof_map.sgn[i] * a_full[i];
            }
        }
        for &(i, j, v) in &self.robin_trips {
            res[i] += v * a_free[j];
            if with_energy {
                pi_mag += 0.5 * v * a_free[i] * a_free[j];
            }
        }
        if with_energy {
            for i in 0..nf {
                pi_mag -= self.neumann_rhs[i] * a_free[i];
            }
        }

        let elem_out = self.eval_magnetic_elems(a_full, with_tangent, with_energy)?;
        // Deterministic ordered scatter preserves floating-point bit-reproducibility across thread budgets.
        for (ei, elem) in self.elems.iter().enumerate() {
            let (re, ke, pi_e) = &elem_out[ei];
            if with_energy {
                pi_mag += *pi_e;
            }
            let nloc = elem.len();
            if with_tangent {
                for a in 0..nloc {
                    if let Some(da) = self.dof_map.dof[elem[a]] {
                        let sa = self.dof_map.sgn[elem[a]];
                        res[da] += sa * re[a];
                        for b in 0..nloc {
                            if let Some(db) = self.dof_map.dof[elem[b]] {
                                trips.push((da, db, sa * self.dof_map.sgn[elem[b]] * ke[a * nloc + b]));
                            }
                        }
                    }
                }
            } else {
                for a in 0..nloc {
                    if let Some(da) = self.dof_map.dof[elem[a]] {
                        res[da] += self.dof_map.sgn[elem[a]] * re[a];
                    }
                }
            }
        }
        Ok((res, trips, pi_mag))
    }

    /// Assembles element magnetic residual, optional SPD tangent (`with_tangent`), and energy
    /// $\Pi_{\text{mag}}$ at full nodal vector `a_full`.
    pub(crate) fn assemble_magnetic(
        &self,
        a_full: &[f64],
        with_tangent: bool,
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>, f64), String> {
        self.assemble_magnetic_opts(a_full, with_tangent, true)
    }

    /// Solves nonlinear 2D magnetostatics for fixed stranded winding currents `winding_currents` [A].
    pub fn solve_static(&mut self, winding_currents: &[f64]) -> Result<Fem2dSolution, String> {
        if !self.prepared {
            self.prepare()?;
        }
        let nf = self.dof_map.n_free;
        let mut a_free = vec![0.0; nf];
        for i in 0..self.nodes.len() {
            if let Some(d) = self.dof_map.dof[i] {
                a_free[d] = self.dof_map.sgn[i] * self.a_curr[i];
            }
        }

        // Stranded winding RHS contribution on free DOFs
        let mut f_wind = vec![0.0; nf];
        for (wk, cw) in self.compiled_windings.iter().enumerate() {
            if self.windings[wk].solid {
                continue;
            }
            let cur = winding_currents.get(wk).copied().unwrap_or(0.0);
            for arm in &cw.arms {
                for d in 0..nf {
                    f_wind[d] += cur * arm.vec_free[d];
                }
            }
        }

        let rel_tol = self.rt_newton_tol.unwrap_or(1e-11);
        let abs_tol = if self.rt_newton_tol.is_some() { rel_tol * 1e-2 } else { 1e-13 };
        let mut static_key = mix_u64(self.epoch, 0x51a7_1c00u64);
        let mut reg_mix = 0u64;
        for (&rid, rp) in &self.regions {
            reg_mix ^= mix_u64(rid as u64, rp.temp_c.to_bits());
        }
        static_key = mix_u64(static_key, reg_mix);

        let mut iters = 0usize;
        let mut scale_ref = 1.0f64;
        let mut cached_res: Option<(Vec<f64>, f64)> = None;
        let mut chord_streak = 0usize;
        for it in 0..40 {
            iters = it + 1;
            // Lazy tangent: evaluate residual + energy first (or reuse post-line-search evaluation).
            let (res_cur, pi_cur) = match cached_res.take() {
                Some(pair) => pair,
                None => {
                    let a_full = self.dof_map.expand(&a_free);
                    let (mut res, _, mut pi) = self.assemble_magnetic_opts(&a_full, false, true)?;
                    for d in 0..nf {
                        res[d] -= f_wind[d];
                        pi -= f_wind[d] * a_free[d];
                    }
                    (res, pi)
                }
            };
            let r_norm: f64 = res_cur.iter().map(|v| v * v).sum::<f64>().sqrt();
            if it == 0 {
                scale_ref = r_norm.max(1.0);
            }
            if r_norm <= rel_tol * scale_ref || r_norm <= abs_tol {
                break;
            }

            // Chord / modified Newton: reuse cached Cholesky/LU factor while contraction stays rapid (< 0.3).
            if chord_streak < 8 && self.cache_real.has_numeric(nf, self.epoch, static_key) {
                let neg_res: Vec<f64> = res_cur.iter().map(|&v| -v).collect();
                if let Some(da) = self.cache_real.solve_cached_numeric_only(nf, self.epoch, static_key, &neg_res) {
                    let try_free: Vec<f64> = a_free.iter().zip(&da).map(|(a, d)| a + d).collect();
                    let try_full = self.dof_map.expand(&try_free);
                    let (mut r_try, _, mut pi_try) = self.assemble_magnetic_opts(&try_full, false, true)?;
                    for d in 0..nf {
                        r_try[d] -= f_wind[d];
                        pi_try -= f_wind[d] * try_free[d];
                    }
                    let r_try_norm: f64 = r_try.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if r_try_norm <= 0.3 * r_norm || r_try_norm <= rel_tol * scale_ref || r_try_norm <= abs_tol {
                        let step_n: f64 = da.iter().map(|d| d * d).sum::<f64>().sqrt();
                        a_free = try_free;
                        chord_streak += 1;
                        let a_n: f64 = a_free.iter().map(|v| v * v).sum::<f64>().sqrt();
                        if r_try_norm <= rel_tol * scale_ref
                            || r_try_norm <= abs_tol
                            || (step_n <= 1e-12 * (1.0 + a_n) && r_try_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref)
                        {
                            break;
                        }
                        cached_res = Some((r_try, pi_try));
                        continue;
                    }
                }
            }

            let a_full = self.dof_map.expand(&a_free);
            let (mut res, trips, mut pi) = self.assemble_magnetic_opts(&a_full, true, true)?;
            for d in 0..nf {
                res[d] -= f_wind[d];
                pi -= f_wind[d] * a_free[d];
            }
            let _ = pi_cur;
            let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
            let da = self.cache_real.solve_and_cache(nf, self.epoch, &trips, &neg_res, true, static_key)?;
            let dir_deriv: f64 = res.iter().zip(&da).map(|(r, d)| r * d).sum();

            // Armijo backtracking on energy functional Pi(a)
            let mut alpha = 1.0;
            let mut accepted = false;
            let mut accepted_state = None;
            for _ in 0..16 {
                let try_free: Vec<f64> = a_free.iter().zip(&da).map(|(a, d)| a + alpha * d).collect();
                let try_full = self.dof_map.expand(&try_free);
                let (mut r_try, _, mut pi_try) = self.assemble_magnetic_opts(&try_full, false, true)?;
                for d in 0..nf {
                    r_try[d] -= f_wind[d];
                    pi_try -= f_wind[d] * try_free[d];
                }
                if pi_try <= pi + 1e-4 * alpha * dir_deriv {
                    a_free = try_free;
                    accepted = true;
                    accepted_state = Some((r_try, pi_try));
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                for d in 0..nf {
                    a_free[d] += alpha * da[d];
                }
            }
            chord_streak = 0;
            let step_n: f64 = da.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
            let a_n: f64 = a_free.iter().map(|v| v * v).sum::<f64>().sqrt();
            if let Some((ref r_acc, _)) = accepted_state {
                let rn: f64 = r_acc.iter().map(|v| v * v).sum::<f64>().sqrt();
                if rn <= rel_tol * scale_ref || rn <= abs_tol {
                    break;
                }
            }
            cached_res = accepted_state;
            if step_n <= 1e-12 * (1.0 + a_n) && r_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref {
                break;
            }
        }

        let a_full = self.dof_map.expand(&a_free);
        self.a_curr = a_full.clone();
        self.a_prev = a_full.clone();
        self.a_prev2 = a_full.clone();
        self.da_dt_prev.fill(0.0);
        for (wk, w) in self.windings.iter().enumerate() {
            let cur = if w.solid { 0.0 } else { winding_currents.get(wk).copied().unwrap_or(0.0) };
            self.i_curr[wk] = cur;
            self.i_prev[wk] = cur;
            self.i_prev2[wk] = cur;
            self.di_dt_prev[wk] = 0.0;
        }
        self.postprocess(&a_full, &self.i_curr.clone(), &vec![0.0; self.windings.len()], None, iters)
    }

    /// Commits current transient state vectors after an accepted time step.
    pub fn commit_step(&mut self, cf: Coef) {
        for i in 0..self.a_curr.len() {
            let da =
                cf.a0 * self.a_curr[i] + cf.a1 * self.a_prev[i] + cf.a2 * self.a_prev2[i] + cf.b1 * self.da_dt_prev[i];
            self.a_prev2[i] = self.a_prev[i];
            self.a_prev[i] = self.a_curr[i];
            self.da_dt_prev[i] = da;
        }
        for k in 0..self.i_curr.len() {
            let di =
                cf.a0 * self.i_curr[k] + cf.a1 * self.i_prev[k] + cf.a2 * self.i_prev2[k] + cf.b1 * self.di_dt_prev[k];
            self.i_prev2[k] = self.i_prev[k];
            self.i_prev[k] = self.i_curr[k];
            self.di_dt_prev[k] = di;
        }
        for k in 0..self.psi_curr.len() {
            let dp = cf.a0 * self.psi_curr[k]
                + cf.a1 * self.psi_prev[k]
                + cf.a2 * self.psi_prev2[k]
                + cf.b1 * self.dpsi_dt_prev[k];
            self.psi_prev2[k] = self.psi_prev[k];
            self.psi_prev[k] = self.psi_curr[k];
            self.dpsi_dt_prev[k] = dp;
        }
    }

    /// Evaluates one implicit transient MQS step (Backward Euler / TR-BDF2 / BDF2 via `Coef`).
    /// Call [`Fem2dModel::commit_step`] once the step is accepted.
    pub fn step_transient(&mut self, cf: Coef, excitations: &[TransientExcitation]) -> Result<Fem2dSolution, String> {
        if !self.prepared {
            self.prepare()?;
        }
        let nf = self.dof_map.n_free;
        // Build history term M_sigma * h_a on free DOFs
        let mut h_a_free = vec![0.0; nf];
        for i in 0..self.nodes.len() {
            if let Some(d) = self.dof_map.dof[i] {
                let ha = cf.a1 * self.a_prev[i] + cf.a2 * self.a_prev2[i] + cf.b1 * self.da_dt_prev[i];
                h_a_free[d] = self.dof_map.sgn[i] * ha;
            }
        }
        let mut mh_free = vec![0.0; nf];
        for &(r, c, v) in &self.mass_trips {
            mh_free[r] += v * h_a_free[c];
        }

        // Unknowns: [a_free (nf), solid_psi (n_solid_arms), volt_currents (n_volt)]
        let n_solid_arms: usize = self
            .windings
            .iter()
            .enumerate()
            .filter(|(_, w)| w.solid)
            .map(|(k, _)| self.compiled_windings[k].arms.len())
            .sum();
        let mut volt_idx = vec![None; self.windings.len()];
        let mut n_volt = 0usize;
        for (wk, _) in self.windings.iter().enumerate() {
            if matches!(excitations.get(wk), Some(TransientExcitation::Voltage(_))) {
                volt_idx[wk] = Some(nf + n_solid_arms + n_volt);
                n_volt += 1;
            }
        }
        let n_tot = nf + n_solid_arms + n_volt;
        let mut x = vec![0.0; n_tot];
        for i in 0..self.nodes.len() {
            if let Some(d) = self.dof_map.dof[i] {
                x[d] = self.dof_map.sgn[i] * self.a_curr[i];
            }
        }
        for (s, &p) in self.psi_curr.iter().enumerate() {
            x[nf + s] = p;
        }
        for (wk, vo) in volt_idx.iter().enumerate() {
            if let Some(idx) = vo {
                x[*idx] = self.i_curr[wk];
            }
        }

        let epoch = self.epoch + 10_000 + (n_volt as u64) * 100;
        let try_spd = n_solid_arms == 0 && n_volt == 0;
        let mut iters = 0usize;

        if self.is_linear() {
            // Linear transient fast-path: J is constant across steps with fixed (epoch, a0, exc_mode, temps).
            // Cache the numeric Llt/Lu factor and static magnetic RHS f_mag0 so steps k >= 1 execute a
            // single linear RHS assembly + triangular backsolve (machine-precision identical to Newton).
            let mut lin_key = mix_u64(epoch, cf.a0.to_bits());
            let mut reg_mix = 0u64;
            for (&rid, rp) in &self.regions {
                let mut rh = mix_u64(rid as u64, rp.temp_c.to_bits());
                rh = mix_u64(rh, rp.j_src.to_bits());
                rh = mix_u64(rh, rp.effective_sigma().to_bits());
                reg_mix ^= rh;
            }
            lin_key = mix_u64(lin_key, reg_mix);
            for (wk, w) in self.windings.iter().enumerate() {
                let is_v = volt_idx[wk].is_some() as u64;
                lin_key = mix_u64(lin_key, (wk as u64) << 1 | is_v);
                if is_v != 0 {
                    lin_key = mix_u64(lin_key, w.resistance_at_temp().to_bits());
                    lin_key = mix_u64(lin_key, w.l_end.to_bits());
                }
            }

            let build_lin_rhs = |f_mag0: &[f64]| -> Vec<f64> {
                let mut rhs = vec![0.0; n_tot];
                for d in 0..nf {
                    rhs[d] = f_mag0[d] - mh_free[d];
                }
                let mut solid_cursor = 0usize;
                for (wk, w) in self.windings.iter().enumerate() {
                    let cw = &self.compiled_windings[wk];
                    let exc = excitations.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
                    if !w.solid {
                        match exc {
                            TransientExcitation::Current(iv) => {
                                if iv != 0.0 {
                                    for arm in &cw.arms {
                                        for d in 0..nf {
                                            if arm.vec_free[d] != 0.0 {
                                                rhs[d] += iv * arm.vec_free[d];
                                            }
                                        }
                                    }
                                }
                            }
                            TransientExcitation::Voltage(v_term) => {
                                let vi = volt_idx[wk].unwrap();
                                let h_i =
                                    cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                                let mut h_flux = 0.0;
                                for arm in &cw.arms {
                                    for d in 0..nf {
                                        if arm.vec_free[d] != 0.0 {
                                            h_flux += self.depth * arm.vec_free[d] * h_a_free[d];
                                        }
                                    }
                                }
                                rhs[vi] = v_term - w.l_end * h_i - h_flux;
                            }
                        }
                    } else {
                        for arm in &cw.arms {
                            let s_idx = nf + solid_cursor;
                            solid_cursor += 1;
                            let mut h_dot = 0.0;
                            for d in 0..nf {
                                if arm.vec_free[d] != 0.0 {
                                    h_dot += arm.vec_free[d] * h_a_free[d];
                                }
                            }
                            rhs[s_idx] = arm.polarity * h_dot
                                + match exc {
                                    TransientExcitation::Current(iv) => iv,
                                    TransientExcitation::Voltage(_) => 0.0,
                                };
                        }
                        if let TransientExcitation::Voltage(v_term) = exc {
                            let vi = volt_idx[wk].unwrap();
                            let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                            rhs[vi] = v_term - w.l_end * h_i;
                        }
                    }
                }
                rhs
            };

            let cache_hit = self.cache_real.has_numeric(n_tot, epoch, lin_key)
                && self.lin_f_mag0.as_ref().is_some_and(|(k, v)| *k == lin_key && v.len() == nf);
            if cache_hit {
                let rhs = build_lin_rhs(&self.lin_f_mag0.as_ref().unwrap().1);
                x = self
                    .cache_real
                    .solve_cached_numeric_only(n_tot, epoch, lin_key, &rhs)
                    .expect("cached numeric factor verified");
            } else {
                let zero_full = self.dof_map.expand(&vec![0.0; nf]);
                let (res_mag0, mut trips, _) = self.assemble_magnetic(&zero_full, true)?;
                let f_mag0: Vec<f64> = res_mag0.into_iter().map(|v| -v).collect();
                for &(r, c, v) in &self.mass_trips {
                    trips.push((r, c, cf.a0 * v));
                }
                let mut solid_cursor = 0usize;
                for (wk, w) in self.windings.iter().enumerate() {
                    let cw = &self.compiled_windings[wk];
                    let exc = excitations.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
                    if !w.solid {
                        if let Some(vi) = volt_idx[wk] {
                            for arm in &cw.arms {
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        trips.push((d, vi, -arm.vec_free[d]));
                                        trips.push((vi, d, cf.a0 * self.depth * arm.vec_free[d]));
                                    }
                                }
                            }
                            let r_t = w.resistance_at_temp();
                            trips.push((vi, vi, r_t + cf.a0 * w.l_end));
                        }
                    } else {
                        for arm in &cw.arms {
                            let s_idx = nf + solid_cursor;
                            solid_cursor += 1;
                            for d in 0..nf {
                                if arm.vec_free[d] != 0.0 {
                                    let coef_arm = arm.polarity * arm.vec_free[d];
                                    trips.push((d, s_idx, -coef_arm));
                                    trips.push((s_idx, d, -cf.a0 * coef_arm));
                                }
                            }
                            trips.push((s_idx, s_idx, arm.g_arm));
                            if let Some(vi) = volt_idx[wk] {
                                trips.push((s_idx, vi, -1.0));
                            }
                        }
                        if matches!(exc, TransientExcitation::Voltage(_)) {
                            let vi = volt_idx[wk].unwrap();
                            let r_end = w.resistance_at_temp();
                            trips.push((vi, vi, r_end + cf.a0 * w.l_end));
                            let base = nf + solid_cursor - cw.arms.len();
                            for m in 0..cw.arms.len() {
                                trips.push((vi, base + m, self.depth));
                            }
                        }
                    }
                }
                let rhs = build_lin_rhs(&f_mag0);
                x = self.cache_real.solve_and_cache(n_tot, epoch, &trips, &rhs, try_spd, lin_key)?;
                self.lin_f_mag0 = Some((lin_key, f_mag0));
            }
            iters = 1;
        } else {
            let rel_tol = self.rt_newton_tol.unwrap_or(1e-11);
            let abs_tol = if self.rt_newton_tol.is_some() { rel_tol * 1e-2 } else { 1e-13 };
            let mut tr_key = mix_u64(epoch, cf.a0.to_bits());
            let mut reg_mix = 0u64;
            for (&rid, rp) in &self.regions {
                let mut rh = mix_u64(rid as u64, rp.temp_c.to_bits());
                rh = mix_u64(rh, rp.effective_sigma().to_bits());
                reg_mix ^= rh;
            }
            tr_key = mix_u64(tr_key, reg_mix);
            for (wk, w) in self.windings.iter().enumerate() {
                let is_v = volt_idx[wk].is_some() as u64;
                tr_key = mix_u64(tr_key, ((wk as u64) << 1) | is_v);
                if is_v != 0 {
                    tr_key = mix_u64(tr_key, w.resistance_at_temp().to_bits());
                    tr_key = mix_u64(tr_key, w.l_end.to_bits());
                }
            }

            let mut scale_ref = 1.0f64;
            let mut cached_res: Option<Vec<f64>> = None;
            let mut chord_streak = 0usize;
            for it in 0..40 {
                iters = it + 1;
                let res_cur = match cached_res.take() {
                    Some(r) => r,
                    None => {
                        self.eval_transient_sys(&x, cf, excitations, &volt_idx, &h_a_free, &mh_free, n_tot, false)?.0
                    }
                };
                let r2_cur: f64 = res_cur.iter().map(|v| v * v).sum();
                let r_norm = r2_cur.sqrt();
                if it == 0 {
                    scale_ref = r_norm.max(1.0);
                }
                if r_norm <= rel_tol * scale_ref || r_norm <= abs_tol {
                    break;
                }

                // Modified / chord Newton: reuse cached factor across iterations and steps while rapid (< 0.3).
                if chord_streak < 8 && self.cache_real.has_numeric(n_tot, epoch, tr_key) {
                    let neg_res: Vec<f64> = res_cur.iter().map(|&v| -v).collect();
                    if let Some(dx) = self.cache_real.solve_cached_numeric_only(n_tot, epoch, tr_key, &neg_res) {
                        let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + di).collect();
                        let (r_try, _) = self.eval_transient_sys(
                            &x_try,
                            cf,
                            excitations,
                            &volt_idx,
                            &h_a_free,
                            &mh_free,
                            n_tot,
                            false,
                        )?;
                        let r_try_norm: f64 = r_try.iter().map(|v| v * v).sum::<f64>().sqrt();
                        if r_try_norm <= 0.3 * r_norm || r_try_norm <= rel_tol * scale_ref || r_try_norm <= abs_tol {
                            let step_n: f64 = dx.iter().map(|d| d * d).sum::<f64>().sqrt();
                            x = x_try;
                            chord_streak += 1;
                            if r_try_norm <= rel_tol * scale_ref
                                || r_try_norm <= abs_tol
                                || (step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                                    && r_try_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref)
                            {
                                break;
                            }
                            cached_res = Some(r_try);
                            continue;
                        }
                    }
                }

                let (res, trips) =
                    self.eval_transient_sys(&x, cf, excitations, &volt_idx, &h_a_free, &mh_free, n_tot, true)?;
                let r2: f64 = res.iter().map(|v| v * v).sum();
                let r_norm = r2.sqrt();
                let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
                let dx = self.cache_real.solve_and_cache(n_tot, epoch, &trips, &neg_res, try_spd, tr_key)?;
                let mut alpha = 1.0;
                let mut accepted = false;
                let mut accepted_r = None;
                for _ in 0..14 {
                    let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                    let (r_try, _) =
                        self.eval_transient_sys(&x_try, cf, excitations, &volt_idx, &h_a_free, &mh_free, n_tot, false)?;
                    let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                    if r2_try <= (1.0 - 1e-4 * alpha) * r2 || r2_try.sqrt() <= abs_tol.max(1e-12) {
                        x = x_try;
                        accepted = true;
                        accepted_r = Some(r_try);
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    for k in 0..n_tot {
                        x[k] += alpha * dx[k];
                    }
                }
                chord_streak = 0;
                let step_n: f64 = dx.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
                if let Some(ref r_acc) = accepted_r {
                    let rn: f64 = r_acc.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if rn <= rel_tol * scale_ref || rn <= abs_tol {
                        break;
                    }
                }
                cached_res = accepted_r;
                if step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                    && r_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref
                {
                    break;
                }
            }
        }

        let a_full = self.dof_map.expand(&x[..nf]);
        self.a_curr = a_full.clone();
        let mut s_cur = 0usize;
        let mut w_cur = vec![0.0; self.windings.len()];
        let mut w_volt = vec![0.0; self.windings.len()];
        for (wk, w) in self.windings.iter().enumerate() {
            let exc = excitations.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
            let cur = match exc {
                TransientExcitation::Current(iv) => iv,
                TransientExcitation::Voltage(_) => x[volt_idx[wk].unwrap()],
            };
            self.i_curr[wk] = cur;
            w_cur[wk] = cur;
            let cw = &self.compiled_windings[wk];
            if w.solid {
                let mut sum_psi = 0.0;
                for _ in &cw.arms {
                    let p = x[nf + s_cur];
                    self.psi_curr[s_cur] = p;
                    sum_psi += p;
                    s_cur += 1;
                }
                let r_end = w.resistance_at_temp();
                let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                w_volt[wk] = match exc {
                    TransientExcitation::Voltage(v) => v,
                    TransientExcitation::Current(_) => {
                        r_end * cur + w.l_end * (cf.a0 * cur + h_i) + self.depth * sum_psi
                    }
                };
            } else {
                let r_t = w.resistance_at_temp();
                let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                let mut dpsi_dt = 0.0;
                for arm in &cw.arms {
                    for i in 0..self.nodes.len() {
                        let da = cf.a0 * a_full[i]
                            + cf.a1 * self.a_prev[i]
                            + cf.a2 * self.a_prev2[i]
                            + cf.b1 * self.da_dt_prev[i];
                        dpsi_dt += self.depth * arm.vec_full[i] * da;
                    }
                }
                w_volt[wk] = match exc {
                    TransientExcitation::Voltage(v) => v,
                    TransientExcitation::Current(_) => r_t * cur + w.l_end * (cf.a0 * cur + h_i) + dpsi_dt,
                };
            }
        }
        self.postprocess(&a_full, &w_cur, &w_volt, Some(cf), iters)
    }

    fn eval_transient_sys(
        &self,
        x_cur: &[f64],
        cf: Coef,
        excitations: &[TransientExcitation],
        volt_idx: &[Option<usize>],
        h_a_free: &[f64],
        mh_free: &[f64],
        n_tot: usize,
        with_tangent: bool,
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>), String> {
        let nf = self.dof_map.n_free;
        let a_free_cur = &x_cur[..nf];
        let a_full = self.dof_map.expand(a_free_cur);
        let (mut res_mag, mut trips, _) = self.assemble_magnetic_opts(&a_full, with_tangent, false)?;
        res_mag.resize(n_tot, 0.0);

        for &(r, c, v) in &self.mass_trips {
            res_mag[r] += cf.a0 * v * a_free_cur[c];
            if with_tangent {
                trips.push((r, c, cf.a0 * v));
            }
        }
        for d in 0..nf {
            res_mag[d] += mh_free[d];
        }

        let mut solid_cursor = 0usize;
        for (wk, w) in self.windings.iter().enumerate() {
            let cw = &self.compiled_windings[wk];
            let exc = excitations.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
            let cur = match exc {
                TransientExcitation::Current(iv) => iv,
                TransientExcitation::Voltage(_) => x_cur[volt_idx[wk].unwrap()],
            };
            if !w.solid {
                for arm in &cw.arms {
                    for d in 0..nf {
                        if arm.vec_free[d] != 0.0 {
                            res_mag[d] -= cur * arm.vec_free[d];
                            if with_tangent && let Some(vi) = volt_idx[wk] {
                                trips.push((d, vi, -arm.vec_free[d]));
                            }
                        }
                    }
                }
                if let TransientExcitation::Voltage(v_term) = exc {
                    let vi = volt_idx[wk].unwrap();
                    let r_t = w.resistance_at_temp();
                    let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                    let di_dt = cf.a0 * cur + h_i;
                    let mut dpsi_dt = 0.0;
                    for arm in &cw.arms {
                        for d in 0..nf {
                            if arm.vec_free[d] != 0.0 {
                                let da = cf.a0 * a_free_cur[d] + h_a_free[d];
                                dpsi_dt += self.depth * arm.vec_free[d] * da;
                                if with_tangent {
                                    trips.push((vi, d, cf.a0 * self.depth * arm.vec_free[d]));
                                }
                            }
                        }
                    }
                    res_mag[vi] = r_t * cur + w.l_end * di_dt + dpsi_dt - v_term;
                    if with_tangent {
                        trips.push((vi, vi, r_t + cf.a0 * w.l_end));
                    }
                }
            } else {
                let mut sum_psi = 0.0;
                for arm in &cw.arms {
                    let s_idx = nf + solid_cursor;
                    solid_cursor += 1;
                    let psi_arm = x_cur[s_idx];
                    sum_psi += psi_arm;
                    for d in 0..nf {
                        if arm.vec_free[d] != 0.0 {
                            let coef_arm = arm.polarity * arm.vec_free[d];
                            res_mag[d] -= coef_arm * psi_arm;
                            if with_tangent {
                                trips.push((d, s_idx, -coef_arm));
                            }
                        }
                    }
                    let mut da_dot_d = 0.0;
                    for d in 0..nf {
                        if arm.vec_free[d] != 0.0 {
                            da_dot_d += arm.vec_free[d] * (cf.a0 * a_free_cur[d] + h_a_free[d]);
                            if with_tangent {
                                trips.push((s_idx, d, -cf.a0 * arm.polarity * arm.vec_free[d]));
                            }
                        }
                    }
                    res_mag[s_idx] = -arm.polarity * da_dot_d + arm.g_arm * psi_arm - cur;
                    if with_tangent {
                        trips.push((s_idx, s_idx, arm.g_arm));
                        if let Some(vi) = volt_idx[wk] {
                            trips.push((s_idx, vi, -1.0));
                        }
                    }
                }
                if let TransientExcitation::Voltage(v_term) = exc {
                    let vi = volt_idx[wk].unwrap();
                    let r_end = w.resistance_at_temp();
                    let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                    let di_dt = cf.a0 * cur + h_i;
                    res_mag[vi] = r_end * cur + w.l_end * di_dt + self.depth * sum_psi - v_term;
                    if with_tangent {
                        trips.push((vi, vi, r_end + cf.a0 * w.l_end));
                        let base = nf + solid_cursor - cw.arms.len();
                        for m in 0..cw.arms.len() {
                            trips.push((vi, base + m, self.depth));
                        }
                    }
                }
            }
        }
        Ok((res_mag, trips))
    }

    /// Complex Time-Harmonic MQS solve $(\mathbf{K} + j\omega \mathbf{M}_\sigma)\tilde{\mathbf{a}} = \tilde{\mathbf{f}}$.
    ///
    /// When `nonlinear_iters > 1`, performs damped effective-reluctivity fixed-point iterations
    /// $\nu_{\text{eff}}(B_{\text{pk}}) = \frac{2}{\pi}\int_0^{\pi/2} \nu(B_{\text{pk}}^2\sin^2\theta)\,2\sin^2\theta\,d\theta$.
    pub fn solve_harmonic(
        &mut self,
        omega: f64,
        excitations: &[HarmonicExcitation],
        nonlinear_iters: usize,
    ) -> Result<Fem2dHarmonicSolution, String> {
        if !self.prepared {
            self.prepare()?;
        }
        let nf = self.dof_map.n_free;
        let n_solid_arms: usize = self
            .windings
            .iter()
            .enumerate()
            .filter(|(_, w)| w.solid)
            .map(|(k, _)| self.compiled_windings[k].arms.len())
            .sum();
        let mut volt_idx = vec![None; self.windings.len()];
        let mut n_volt = 0usize;
        for (wk, _) in self.windings.iter().enumerate() {
            if matches!(excitations.get(wk), Some(HarmonicExcitation::Voltage(_))) {
                volt_idx[wk] = Some(nf + n_solid_arms + n_volt);
                n_volt += 1;
            }
        }
        let n_tot = nf + n_solid_arms + n_volt;
        let epoch = self.epoch + 20_000 + (n_volt as u64) * 100;

        let n_picard = nonlinear_iters.max(1);
        let mut elem_nu = self.initial_linear_nu();

        let mut x_sol = vec![C64::new(0.0, 0.0); n_tot];
        for pic_it in 0..n_picard {
            let mut trips: Vec<(usize, usize, C64)> = Vec::new();
            let mut rhs = vec![C64::new(0.0, 0.0); n_tot];

            let (stiff_trips, stiff_rhs) = self.assemble_complex_stiffness(&elem_nu)?;
            trips.extend(stiff_trips);
            for (d, &v) in stiff_rhs.iter().enumerate() {
                rhs[d] += v;
            }
            // j * omega * M_sigma
            for &(r, c, v) in &self.mass_trips {
                trips.push((r, c, C64::new(0.0, omega * v)));
            }

            // Windings
            let mut s_cur = 0usize;
            for (wk, w) in self.windings.iter().enumerate() {
                let cw = &self.compiled_windings[wk];
                let exc = excitations.get(wk).copied().unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
                if !w.solid {
                    for arm in &cw.arms {
                        match exc {
                            HarmonicExcitation::Current(i_ac) => {
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        rhs[d] += i_ac * arm.vec_free[d];
                                    }
                                }
                            }
                            HarmonicExcitation::Voltage(_) => {
                                let vi = volt_idx[wk].unwrap();
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        trips.push((d, vi, C64::new(-arm.vec_free[d], 0.0)));
                                        trips.push((vi, d, C64::new(0.0, omega * self.depth * arm.vec_free[d])));
                                    }
                                }
                            }
                        }
                    }
                    if let HarmonicExcitation::Voltage(v_ac) = exc {
                        let vi = volt_idx[wk].unwrap();
                        let r_t = w.resistance_at_temp();
                        trips.push((vi, vi, C64::new(r_t, omega * w.l_end)));
                        rhs[vi] = v_ac;
                    }
                } else {
                    for arm in &cw.arms {
                        let s_idx = nf + s_cur;
                        s_cur += 1;
                        for d in 0..nf {
                            if arm.vec_free[d] != 0.0 {
                                let coef = arm.polarity * arm.vec_free[d];
                                trips.push((d, s_idx, C64::new(-coef, 0.0)));
                                trips.push((s_idx, d, C64::new(0.0, -omega * coef)));
                            }
                        }
                        trips.push((s_idx, s_idx, C64::new(arm.g_arm, 0.0)));
                        match exc {
                            HarmonicExcitation::Current(i_ac) => {
                                rhs[s_idx] = i_ac;
                            }
                            HarmonicExcitation::Voltage(_) => {
                                trips.push((s_idx, volt_idx[wk].unwrap(), C64::new(-1.0, 0.0)));
                            }
                        }
                    }
                    if let HarmonicExcitation::Voltage(v_ac) = exc {
                        let vi = volt_idx[wk].unwrap();
                        let r_end = w.resistance_at_temp();
                        trips.push((vi, vi, C64::new(r_end, omega * w.l_end)));
                        let base = nf + s_cur - cw.arms.len();
                        for m in 0..cw.arms.len() {
                            trips.push((vi, base + m, C64::new(self.depth, 0.0)));
                        }
                        rhs[vi] = v_ac;
                    }
                }
            }

            x_sol = self.cache_cplx.solve(n_tot, epoch, &trips, &rhs)?;
            if pic_it + 1 >= n_picard {
                break;
            }
            // Effective cycle-averaged reluctivity update
            let a_full = self.dof_map.expand_complex(&x_sol[..nf]);
            let mut max_rel_chg = 0.0f64;
            let use_geom = self.elem_geom.len() == self.elems.len();
            for (ei, elem) in self.elems.iter().enumerate() {
                let prop = self.region_of(ei);
                if prop.mat.bh.is_linear() || prop.mat.pm.is_some() {
                    continue;
                }
                let dn = if use_geom {
                    self.elem_geom[ei].dn_c
                } else {
                    let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
                    eval_tri_gp(&coords, self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?.1
                };
                let mut gx = C64::new(0.0, 0.0);
                let mut gy = C64::new(0.0, 0.0);
                for (a, &na) in elem.iter().enumerate() {
                    gx += a_full[na] * dn[a][0];
                    gy += a_full[na] * dn[a][1];
                }
                let b_pk2 = gx.norm_sqr() + gy.norm_sqr();
                // 6-point Gauss-Chebyshev energy-preserving fundamental reluctivity average over quarter cycle
                let mut nu_eff = 0.0;
                for m in 0..6 {
                    let th = (m as f64 + 0.5) * (PI / 12.0);
                    let s2 = th.sin().powi(2);
                    let nu_t = prop.mat.bh.eval_nu_dnu(b_pk2 * s2).0;
                    nu_eff += (2.0 / 6.0) * nu_t * s2;
                }
                let nu_new = 0.7 * nu_eff + 0.3 * elem_nu[ei];
                let rel = (nu_new - elem_nu[ei]).abs() / nu_new.max(1e-12);
                max_rel_chg = max_rel_chg.max(rel);
                elem_nu[ei] = nu_new;
            }
            if max_rel_chg < 1e-4 {
                break;
            }
        }

        // Postprocess harmonic solution
        let az = self.dof_map.expand_complex(&x_sol[..nf]);
        let solid_psi_arm: Vec<C64> = (0..n_solid_arms).map(|s| x_sol[nf + s]).collect();
        let mut winding_currents = Vec::with_capacity(self.windings.len());
        let mut winding_voltages = Vec::with_capacity(self.windings.len());
        let mut s_idx = 0usize;
        for (wk, w) in self.windings.iter().enumerate() {
            let cw = &self.compiled_windings[wk];
            let exc = excitations.get(wk).copied().unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
            let cur = match exc {
                HarmonicExcitation::Current(i_ac) => i_ac,
                HarmonicExcitation::Voltage(_) => x_sol[volt_idx[wk].unwrap()],
            };
            winding_currents.push(cur);
            if !w.solid {
                let mut psi_link = C64::new(0.0, 0.0);
                for arm in &cw.arms {
                    for (i, &c) in arm.vec_full.iter().enumerate() {
                        psi_link += az[i] * (self.depth * c);
                    }
                }
                let r_t = w.resistance_at_temp();
                let v = match exc {
                    HarmonicExcitation::Voltage(va) => va,
                    HarmonicExcitation::Current(_) => {
                        cur * C64::new(r_t, omega * w.l_end) + C64::new(0.0, omega) * psi_link
                    }
                };
                winding_voltages.push(v);
            } else {
                let mut sum_psi = C64::new(0.0, 0.0);
                for _ in &cw.arms {
                    sum_psi += solid_psi_arm[s_idx];
                    s_idx += 1;
                }
                let r_end = w.resistance_at_temp();
                let v = match exc {
                    HarmonicExcitation::Voltage(va) => va,
                    HarmonicExcitation::Current(_) => cur * C64::new(r_end, omega * w.l_end) + sum_psi * self.depth,
                };
                winding_voltages.push(v);
            }
        }
        self.postprocess_harmonic(omega, az, winding_currents, winding_voltages, &solid_psi_arm, Some(&elem_nu))
    }

    /// Solves a time-harmonic frequency sweep across `(omegas[k], excitations[k])`, reusing
    /// symbolic sparse factorizations across workers bounded by `performance_cores().min(thread_budget())`
    /// and available memory, using strictly `Par::Seq` inside each worker to prevent nested Rayon contention.
    pub fn solve_harmonic_sweep(
        &mut self,
        omegas: &[f64],
        excitations_per_freq: &[Vec<HarmonicExcitation>],
        nonlinear_iters: usize,
    ) -> Result<Vec<Fem2dHarmonicSolution>, String> {
        if omegas.len() != excitations_per_freq.len() {
            return Err("solve_harmonic_sweep: omegas and excitations lengths differ".into());
        }
        if !self.prepared {
            self.prepare()?;
        }
        let n = omegas.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let est_bytes = self.dof_map.n_free.saturating_mul(2048).max(4 * 1024 * 1024);
        let n_workers = sweep_worker_count(n, est_bytes);
        if n_workers <= 1 {
            let mut out = Vec::with_capacity(n);
            for k in 0..n {
                out.push(self.solve_harmonic(omegas[k], &excitations_per_freq[k], nonlinear_iters)?);
            }
            return Ok(out);
        }
        let chunk = n.div_ceil(n_workers);
        let base_model = &*self;
        let per_chunk: Vec<Result<Vec<(usize, Fem2dHarmonicSolution)>, String>> =
            crate::exec::run_with_threads(n_workers, || {
                (0..n_workers)
                    .into_par_iter()
                    .map(|w| {
                        crate::exec::with_thread_budget(Some(1), || {
                            let start = w * chunk;
                            let end = ((w + 1) * chunk).min(n);
                            if start >= end {
                                return Ok(Vec::new());
                            }
                            let mut local = base_model.clone();
                            let mut res = Vec::with_capacity(end - start);
                            for k in start..end {
                                let sol = local.solve_harmonic(omegas[k], &excitations_per_freq[k], nonlinear_iters)?;
                                res.push((k, sol));
                            }
                            Ok(res)
                        })
                    })
                    .collect()
            });
        let mut ordered: Vec<Option<Fem2dHarmonicSolution>> = vec![None; n];
        for chunk_res in per_chunk {
            for (k, sol) in chunk_res? {
                ordered[k] = Some(sol);
            }
        }
        Ok(ordered.into_iter().map(|s| s.unwrap()).collect())
    }

    pub(crate) fn postprocess_harmonic(
        &self,
        omega: f64,
        az: Vec<C64>,
        winding_currents: Vec<C64>,
        winding_voltages: Vec<C64>,
        solid_psi_arm: &[C64],
        elem_nu: Option<&[f64]>,
    ) -> Result<Fem2dHarmonicSolution, String> {
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };

        let mut reg_psi: HashMap<u32, C64> = HashMap::new();
        let mut s_cur = 0usize;
        for (wk, w) in self.windings.iter().enumerate() {
            if w.solid {
                for arm in &self.compiled_windings[wk].arms {
                    let p = solid_psi_arm.get(s_cur).copied().unwrap_or(C64::new(0.0, 0.0));
                    reg_psi.insert(arm.region, p * arm.polarity);
                    s_cur += 1;
                }
            }
        }

        let ne = self.elems.len();
        let mut elem_b = Vec::with_capacity(ne);
        let mut elem_h = Vec::with_capacity(ne);
        let mut elem_jz = Vec::with_capacity(ne);
        let mut elem_eddy_loss = Vec::with_capacity(ne);
        let mut elem_hyst_loss = Vec::with_capacity(ne);
        let mut max_b = 0.0f64;
        let mut total_eddy_loss = 0.0;
        let mut total_hyst_loss = 0.0;

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let rid = self.mesh.elem_region_of(ei);
            let sigma = prop.effective_sigma();
            let nu_e = elem_nu
                .and_then(|v| v.get(ei).copied())
                .unwrap_or_else(|| if let Some(np) = prop.mat.nu_pm() { np } else { prop.mat.bh.eval_nu_dnu(0.0).0 });
            let nu_c = prop.mat.complex_reluctivity_from_nu(nu_e);
            let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
            let (nv_c, dn, _, _) = eval_tri_gp(&coords, self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
            let mut gx = C64::new(0.0, 0.0);
            let mut gy = C64::new(0.0, 0.0);
            let mut az_c = C64::new(0.0, 0.0);
            for (a, &na) in elem.iter().enumerate() {
                gx += az[na] * dn[a][0];
                gy += az[na] * dn[a][1];
                az_c += az[na] * nv_c[a];
            }
            let bx = gy;
            let by = -gx;
            let b_pk = (bx.norm_sqr() + by.norm_sqr()).sqrt();
            max_b = max_b.max(b_pk);
            elem_b.push([bx, by]);
            elem_h.push([bx * nu_c, by * nu_c]);

            let psi_r = reg_psi.get(&rid).copied().unwrap_or(C64::new(0.0, 0.0));
            let jz_c = C64::new(prop.j_src, 0.0) - C64::new(0.0, omega * sigma) * az_c + psi_r * sigma;
            elem_jz.push(jz_c);

            let mut p_elem = 0.0;
            let mut p_hyst = 0.0;
            let mut area_e = 0.0;
            for &(xi, eta, wq) in qpts {
                let (nv, dn_q, _, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                let mut az_q = C64::new(0.0, 0.0);
                let mut gx_q = C64::new(0.0, 0.0);
                let mut gy_q = C64::new(0.0, 0.0);
                for (a, &na) in elem.iter().enumerate() {
                    az_q += az[na] * nv[a];
                    gx_q += az[na] * dn_q[a][0];
                    gy_q += az[na] * dn_q[a][1];
                }
                let ez_q = C64::new(0.0, -omega) * az_q + psi_r;
                let wt = wq * detj;
                area_e += wt;
                p_elem += wt * 0.5 * sigma * ez_q.norm_sqr();
                if nu_c.im > 0.0 {
                    let b2_q = gx_q.norm_sqr() + gy_q.norm_sqr();
                    p_hyst += wt * 0.5 * omega * nu_c.im * b2_q;
                }
            }
            let dens = if area_e > 0.0 { p_elem / area_e } else { 0.0 };
            let hyst_dens = if area_e > 0.0 { p_hyst / area_e } else { 0.0 };
            elem_eddy_loss.push(dens);
            elem_hyst_loss.push(hyst_dens);
            total_eddy_loss += p_elem * self.depth;
            total_hyst_loss += p_hyst * self.depth;
        }

        let mut winding_flux_linkage = Vec::with_capacity(self.windings.len());
        for (wk, w) in self.windings.iter().enumerate() {
            let mut psi_link = C64::new(0.0, 0.0);
            if !w.solid {
                for arm in &self.compiled_windings[wk].arms {
                    for (i, &c) in arm.vec_full.iter().enumerate() {
                        psi_link += az[i] * (self.depth * c);
                    }
                }
            }
            winding_flux_linkage.push(psi_link);
        }

        Ok(Fem2dHarmonicSolution {
            omega,
            az,
            elem_b,
            elem_h,
            elem_jz,
            elem_eddy_loss,
            elem_hyst_loss,
            max_b,
            total_eddy_loss,
            total_hyst_loss,
            winding_currents,
            winding_voltages,
            winding_flux_linkage,
        })
    }

    pub(crate) fn postprocess(
        &self,
        az: &[f64],
        w_cur: &[f64],
        w_volt: &[f64],
        cf: Option<Coef>,
        iters: usize,
    ) -> Result<Fem2dSolution, String> {
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };

        // Map region -> winding excitation terms for element Jz evaluation
        let mut reg_jz_extra: HashMap<u32, f64> = HashMap::new();
        for (wk, w) in self.windings.iter().enumerate() {
            if !w.solid {
                let cur = w_cur.get(wk).copied().unwrap_or(0.0);
                for arm in &self.compiled_windings[wk].arms {
                    *reg_jz_extra.entry(arm.region).or_insert(0.0) += arm.polarity * w.turns * cur / arm.area;
                }
            }
        }
        let mut reg_psi_solid: HashMap<u32, f64> = HashMap::new();
        let mut s_cur = 0usize;
        for (wk, w) in self.windings.iter().enumerate() {
            if w.solid {
                for arm in &self.compiled_windings[wk].arms {
                    let p = self.psi_curr.get(s_cur).copied().unwrap_or(0.0);
                    reg_psi_solid.insert(arm.region, arm.polarity * p);
                    s_cur += 1;
                }
            }
        }

        let ne = self.elems.len();
        let use_geom = self.elem_geom.len() == ne;
        let is_tri6 = self.is_tri6;
        let nodes = &self.nodes;
        let elems = &self.elems;
        let elem_geom = &self.elem_geom;
        let elem_pm_dir = &self.elem_pm_dir;
        let elem_region = &self.mesh.elem_region;
        let depth = self.depth;
        let a_prev = &self.a_prev;
        let a_prev2 = &self.a_prev2;
        let da_dt_prev = &self.da_dt_prev;

        struct ElemPostOut {
            b: [f64; 2],
            h: [f64; 2],
            jz: f64,
            loss_d: f64,
            b_mag: f64,
            energy: f64,
            coenergy: f64,
            eddy_loss: f64,
            pm_margin: f64,
            pm_demag: bool,
        }

        let eval_post = |ei: usize| -> Result<ElemPostOut, String> {
            let elem = &elems[ei];
            let prop = self.region_of(ei);
            let rid = *elem_region.get(ei).unwrap_or(&0);
            let sigma = prop.effective_sigma();
            let nloc = elem.len();
            let mut coords = [[0.0; 2]; 6];
            if !use_geom {
                for a in 0..nloc {
                    coords[a] = nodes[elem[a]];
                }
            }
            let (nv_c, dn) = if use_geom {
                (elem_geom[ei].nv_c, elem_geom[ei].dn_c)
            } else {
                let (nv_c, dn, _, _) = eval_tri_gp(&coords[..nloc], is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
                (nv_c, dn)
            };
            let mut gx = 0.0;
            let mut gy = 0.0;
            let mut da_c = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gx += dn[a][0] * az[na];
                gy += dn[a][1] * az[na];
                if let Some(coef) = cf {
                    let da = coef.a0 * az[na] + coef.a1 * a_prev[na] + coef.a2 * a_prev2[na] + coef.b1 * da_dt_prev[na];
                    da_c += nv_c[a] * da;
                }
            }
            let bx = gy;
            let by = -gx;
            let b_mag = bx.hypot(by);

            let mut pm_margin = f64::INFINITY;
            let mut pm_demag = false;
            let (h_elem, m_vec, h_mag_c) = if let Some(pm) = &prop.mat.pm {
                let dir = elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
                let dlen = dir[0].hypot(dir[1]).max(1e-12);
                let udir = [dir[0] / dlen, dir[1] / dlen];
                let mm = pm.magnetization(prop.temp_c);
                let np = prop.mat.nu_pm().unwrap();
                let hx = np * bx - mm * udir[0];
                let hy = np * by - mm * udir[1];
                let h_par = hx * udir[0] + hy * udir[1];
                let (margin, demag) = pm.demag_margin(h_par, prop.temp_c);
                pm_margin = margin;
                pm_demag = demag;
                ([hx, hy], Some((mm * udir[0], mm * udir[1], np)), hx.hypot(hy))
            } else {
                let nu = prop.mat.bh.eval_nu_dnu(b_mag * b_mag).0;
                let hx = nu * bx;
                let hy = nu * by;
                ([hx, hy], None, nu * b_mag)
            };

            let psi_r = reg_psi_solid.get(&rid).copied().unwrap_or(0.0);
            let j_extra = reg_jz_extra.get(&rid).copied().unwrap_or(0.0);
            let jz_c = prop.j_src + j_extra - sigma * da_c + sigma * psi_r;

            let mut area_e = 0.0;
            let mut e_sum = 0.0;
            let mut co_sum = 0.0;
            let mut p_eddy = 0.0;

            if !is_tri6 && use_geom {
                let g = &elem_geom[ei];
                area_e = g.gps[0].wt + g.gps[1].wt + g.gps[2].wt;
                if let Some((mx, my, np)) = m_vec {
                    let hx = np * bx - mx;
                    let hy = np * by - my;
                    let w_d = 0.5 * (hx * hx + hy * hy) / np;
                    let wp_exact = bx * hx + by * hy - w_d;
                    e_sum = area_e * depth * w_d;
                    co_sum = area_e * depth * wp_exact;
                } else {
                    let wp_d = prop.mat.bh.coenergy_density(h_mag_c);
                    let w_d = (b_mag * h_mag_c - wp_d).max(0.0);
                    e_sum = area_e * depth * w_d;
                    co_sum = area_e * depth * wp_d;
                }
                if sigma > 0.0
                    && let Some(coef) = cf
                {
                    for q in 0..3 {
                        let gp = &g.gps[q];
                        let mut da_q = 0.0;
                        for (a, &na) in elem.iter().enumerate() {
                            let da = coef.a0 * az[na]
                                + coef.a1 * a_prev[na]
                                + coef.a2 * a_prev2[na]
                                + coef.b1 * da_dt_prev[na];
                            da_q += gp.nv[a] * da;
                        }
                        let ez_q = -da_q + psi_r;
                        p_eddy += gp.wt * sigma * ez_q * ez_q;
                    }
                }
            } else {
                let n_gp = if use_geom { elem_geom[ei].n_gp } else { qpts.len() };
                for q in 0..n_gp {
                    let (nv, dn_q, wt) = if use_geom {
                        let g = &elem_geom[ei].gps[q];
                        (g.nv, g.dn, g.wt)
                    } else {
                        let (xi, eta, wq) = qpts[q];
                        let (nv, dn_q, _, detj) = eval_tri_gp(&coords[..nloc], is_tri6, xi, eta)?;
                        (nv, dn_q, wq * detj)
                    };
                    area_e += wt;
                    let mut gqx = 0.0;
                    let mut gqy = 0.0;
                    let mut da_q = 0.0;
                    for (a, &na) in elem.iter().enumerate() {
                        gqx += dn_q[a][0] * az[na];
                        gqy += dn_q[a][1] * az[na];
                        if let Some(coef) = cf {
                            let da = coef.a0 * az[na]
                                + coef.a1 * a_prev[na]
                                + coef.a2 * a_prev2[na]
                                + coef.b1 * da_dt_prev[na];
                            da_q += nv[a] * da;
                        }
                    }
                    let bqx = gqy;
                    let bqy = -gqx;
                    let bq = bqx.hypot(bqy);
                    if let Some((mx, my, np)) = m_vec {
                        let hx = np * bqx - mx;
                        let hy = np * bqy - my;
                        let hq2 = hx * hx + hy * hy;
                        let w_d = 0.5 * hq2 / np;
                        let wp_exact = bqx * hx + bqy * hy - w_d;
                        e_sum += wt * depth * w_d;
                        co_sum += wt * depth * wp_exact;
                    } else {
                        let hq = prop.mat.bh.h_of_b(bq);
                        let wp_d = prop.mat.bh.coenergy_density(hq);
                        let w_d = (bq * hq - wp_d).max(0.0);
                        e_sum += wt * depth * w_d;
                        co_sum += wt * depth * wp_d;
                    }
                    if sigma > 0.0 && cf.is_some() {
                        let ez_q = -da_q + psi_r;
                        p_eddy += wt * sigma * ez_q * ez_q;
                    }
                }
            }
            let loss_d = if area_e > 0.0 { p_eddy / area_e } else { 0.0 };
            Ok(ElemPostOut {
                b: [bx, by],
                h: h_elem,
                jz: jz_c,
                loss_d,
                b_mag,
                energy: e_sum,
                coenergy: co_sum,
                eddy_loss: p_eddy * depth,
                pm_margin,
                pm_demag,
            })
        };

        let post_outs: Vec<ElemPostOut> = if ne >= 128 && crate::run::thread_budget() > 1 {
            crate::run::run_with_budget(|| (0..ne).into_par_iter().map(eval_post).collect::<Result<Vec<_>, _>>())?
        } else {
            (0..ne).map(eval_post).collect::<Result<Vec<_>, _>>()?
        };

        let mut elem_b = Vec::with_capacity(ne);
        let mut elem_h = Vec::with_capacity(ne);
        let mut elem_jz = Vec::with_capacity(ne);
        let mut elem_eddy_loss = Vec::with_capacity(ne);
        let mut elem_demag_margin_pct = Vec::with_capacity(ne);
        let mut max_b = 0.0f64;
        let mut total_energy = 0.0;
        let mut total_coenergy = 0.0;
        let mut total_eddy_loss = 0.0;
        let mut pm_min_margin = f64::INFINITY;
        let mut pm_demag = false;
        for out in post_outs {
            elem_b.push(out.b);
            elem_h.push(out.h);
            elem_jz.push(out.jz);
            elem_eddy_loss.push(out.loss_d);
            elem_demag_margin_pct.push(if out.pm_margin.is_finite() { out.pm_margin } else { 100.0 });
            max_b = max_b.max(out.b_mag);
            total_energy += out.energy;
            total_coenergy += out.coenergy;
            total_eddy_loss += out.eddy_loss;
            pm_min_margin = pm_min_margin.min(out.pm_margin);
            pm_demag |= out.pm_demag;
        }

        let mut winding_flux_linkage = Vec::with_capacity(self.windings.len());
        let mut winding_copper_loss = Vec::with_capacity(self.windings.len());
        for (wk, w) in self.windings.iter().enumerate() {
            let cur = w_cur.get(wk).copied().unwrap_or(0.0);
            let r_t = w.resistance_at_temp();
            winding_copper_loss.push(r_t * cur * cur);
            let mut psi = 0.0;
            if !w.solid {
                for arm in &self.compiled_windings[wk].arms {
                    for (i, &c) in arm.vec_full.iter().enumerate() {
                        psi += self.depth * c * az[i];
                    }
                }
            }
            winding_flux_linkage.push(psi);
        }

        Ok(Fem2dSolution {
            az: az.to_vec(),
            elem_b,
            elem_h,
            elem_jz,
            elem_eddy_loss,
            elem_demag_margin_pct,
            max_b,
            total_energy,
            total_coenergy,
            total_eddy_loss,
            winding_currents: w_cur.to_vec(),
            winding_voltages: w_volt.to_vec(),
            winding_flux_linkage,
            winding_copper_loss,
            pm_min_demag_margin_pct: if pm_min_margin.is_finite() { pm_min_margin } else { 100.0 },
            pm_demagnetized: pm_demag,
            newton_iters: iters,
        })
    }

    /// Evaluates field at an arbitrary 2D point `[x, y]` using barycentric containment + element shape functions.
    pub fn eval_field_at(&self, sol: &Fem2dSolution, pt: [f64; 2]) -> Option<FieldSample2D> {
        for (ei, elem) in self.elems.iter().enumerate() {
            let p0 = self.nodes[elem[0]];
            let p1 = self.nodes[elem[1]];
            let p2 = self.nodes[elem[2]];
            let det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
            if det.abs() <= 1e-24 {
                continue;
            }
            let xi = ((pt[0] - p0[0]) * (p2[1] - p0[1]) - (pt[1] - p0[1]) * (p2[0] - p0[0])) / det;
            let eta = ((p1[0] - p0[0]) * (pt[1] - p0[1]) - (p1[1] - p0[1]) * (pt[0] - p0[0])) / det;
            let l0 = 1.0 - xi - eta;
            if xi >= -1e-7 && eta >= -1e-7 && l0 >= -1e-7 {
                let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
                let (nv, dn, _, _) =
                    eval_tri_gp(&coords, self.is_tri6, xi.clamp(0.0, 1.0), eta.clamp(0.0, 1.0)).ok()?;
                let mut az_v = 0.0;
                let mut gx = 0.0;
                let mut gy = 0.0;
                for (a, &na) in elem.iter().enumerate() {
                    az_v += nv[a] * sol.az[na];
                    gx += dn[a][0] * sol.az[na];
                    gy += dn[a][1] * sol.az[na];
                }
                let bx = gy;
                let by = -gx;
                let prop = self.region_of(ei);
                let h = if let Some(pm) = &prop.mat.pm {
                    let dir = self.elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
                    let dl = dir[0].hypot(dir[1]).max(1e-12);
                    let mm = pm.magnetization(prop.temp_c);
                    let np = prop.mat.nu_pm().unwrap();
                    [np * bx - mm * dir[0] / dl, np * by - mm * dir[1] / dl]
                } else {
                    let nu = prop.mat.bh.eval_nu_dnu(bx * bx + by * by).0;
                    [nu * bx, nu * by]
                };
                return Some(FieldSample2D {
                    az: az_v,
                    b: [bx, by],
                    h,
                    jz: sol.elem_jz.get(ei).copied().unwrap_or(0.0),
                    region: self.mesh.elem_region_of(ei),
                });
            }
        }
        None
    }

    /// Evaluates complex harmonic magnetic flux density `[Bx, By]` [T] at `[x, y]`.
    pub fn eval_field_at_harmonic(&self, sol: &Fem2dHarmonicSolution, pt: [f64; 2]) -> Option<[C64; 2]> {
        for elem in &self.elems {
            let p0 = self.nodes[elem[0]];
            let p1 = self.nodes[elem[1]];
            let p2 = self.nodes[elem[2]];
            let det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
            if det.abs() <= 1e-24 {
                continue;
            }
            let xi = ((pt[0] - p0[0]) * (p2[1] - p0[1]) - (pt[1] - p0[1]) * (p2[0] - p0[0])) / det;
            let eta = ((p1[0] - p0[0]) * (pt[1] - p0[1]) - (p1[1] - p0[1]) * (pt[0] - p0[0])) / det;
            let l0 = 1.0 - xi - eta;
            if xi >= -1e-7 && eta >= -1e-7 && l0 >= -1e-7 {
                let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
                let (_, dn, _, _) = eval_tri_gp(&coords, self.is_tri6, xi.clamp(0.0, 1.0), eta.clamp(0.0, 1.0)).ok()?;
                let mut gx = C64::new(0.0, 0.0);
                let mut gy = C64::new(0.0, 0.0);
                for (a, &na) in elem.iter().enumerate() {
                    gx += sol.az[na] * dn[a][0];
                    gy += sol.az[na] * dn[a][1];
                }
                return Some([gy, -gx]);
            }
        }
        None
    }

    /// Computes symmetric inductance matrix $L_{ij}$ [H] for stranded windings at operating point `sol`.
    ///
    /// If `incremental == true`, uses differential tangent $\mathbf{K}_T(\mathbf{a})$; otherwise uses secant $\nu(|\mathbf{B}|)$.
    pub fn inductance_matrix(&mut self, sol: &Fem2dSolution, incremental: bool) -> Result<Vec<Vec<f64>>, String> {
        if !self.prepared {
            self.prepare()?;
        }
        let stranded: Vec<usize> = self.windings.iter().enumerate().filter(|(_, w)| !w.solid).map(|(k, _)| k).collect();
        let nw = stranded.len();
        if nw == 0 {
            return Ok(vec![]);
        }
        let is_linear = self.is_linear();
        let linear_key = if is_linear {
            let mut key = mix_u64(self.epoch, self.depth.to_bits());
            let mut reg_mix = 0u64;
            for (&rid, rp) in &self.regions {
                let nu = rp.mat.nu_pm().unwrap_or_else(|| rp.mat.bh.eval_nu_dnu(0.0).0);
                reg_mix ^= mix_u64(rid as u64, nu.to_bits());
            }
            key = mix_u64(key, reg_mix);
            for &wk in &stranded {
                key = mix_u64(key, wk as u64);
                key = mix_u64(key, self.windings[wk].l_end.to_bits());
            }
            if let Some((cached_key, ref lmat)) = self.lin_inductance
                && cached_key == key
            {
                return Ok(lmat.clone());
            }
            Some(key)
        } else {
            None
        };

        let nf = self.dof_map.n_free;
        let nloc_est = if self.is_tri6 { 6 } else { 3 };
        let mut trips = Vec::with_capacity(self.robin_trips.len() + self.elems.len() * nloc_est * nloc_est);
        trips.extend_from_slice(&self.robin_trips);
        let use_geom = self.elem_geom.len() == self.elems.len();
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let nloc = elem.len();
            let mut ke = [0.0; 36];
            let nu_pm = prop.mat.nu_pm();
            if !self.is_tri6 && use_geom {
                let g = &self.elem_geom[ei];
                let area = g.gps[0].wt + g.gps[1].wt + g.gps[2].wt;
                let dn = &g.dn_c;
                let gx = dn[0][0] * sol.az[elem[0]] + dn[1][0] * sol.az[elem[1]] + dn[2][0] * sol.az[elem[2]];
                let gy = dn[0][1] * sol.az[elem[0]] + dn[1][1] * sol.az[elem[1]] + dn[2][1] * sol.az[elem[2]];
                let b2 = gx * gx + gy * gy;
                let (nu, dnu) = if let Some(np) = nu_pm {
                    (np, 0.0)
                } else {
                    let (nuv, dnuv) = prop.mat.bh.eval_nu_dnu(b2);
                    (nuv, if incremental { dnuv } else { 0.0 })
                };
                for a in 0..3 {
                    let g_a = dn[a][0] * gx + dn[a][1] * gy;
                    for b in 0..3 {
                        let d_ab = nu * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1])
                            + 2.0 * dnu * g_a * (dn[b][0] * gx + dn[b][1] * gy);
                        ke[a * 3 + b] = area * d_ab;
                    }
                }
            } else {
                let mut coords = [[0.0; 2]; 6];
                if !use_geom {
                    for a in 0..nloc {
                        coords[a] = self.nodes[elem[a]];
                    }
                }
                let n_gp = if use_geom { self.elem_geom[ei].n_gp } else { qpts.len() };
                for q in 0..n_gp {
                    let (dn, wt) = if use_geom {
                        let g = &self.elem_geom[ei].gps[q];
                        (g.dn, g.wt)
                    } else {
                        let (xi, eta, wq) = qpts[q];
                        let (_, dn, _, detj) = eval_tri_gp(&coords[..nloc], self.is_tri6, xi, eta)?;
                        (dn, wq * detj)
                    };
                    let mut gx = 0.0;
                    let mut gy = 0.0;
                    for (a, &na) in elem.iter().enumerate() {
                        gx += dn[a][0] * sol.az[na];
                        gy += dn[a][1] * sol.az[na];
                    }
                    let b2 = gx * gx + gy * gy;
                    let (nu, dnu) = if let Some(np) = nu_pm {
                        (np, 0.0)
                    } else {
                        let (nuv, dnuv) = prop.mat.bh.eval_nu_dnu(b2);
                        (nuv, if incremental { dnuv } else { 0.0 })
                    };
                    for a in 0..nloc {
                        let g_a = dn[a][0] * gx + dn[a][1] * gy;
                        for b in 0..nloc {
                            let d_ab = nu * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1])
                                + 2.0 * dnu * g_a * (dn[b][0] * gx + dn[b][1] * gy);
                            ke[a * nloc + b] += wt * d_ab;
                        }
                    }
                }
            }
            for a in 0..nloc {
                if let Some(da) = self.dof_map.dof[elem[a]] {
                    let sa = self.dof_map.sgn[elem[a]];
                    for b in 0..nloc {
                        if let Some(db) = self.dof_map.dof[elem[b]] {
                            trips.push((da, db, sa * self.dof_map.sgn[elem[b]] * ke[a * nloc + b]));
                        }
                    }
                }
            }
        }

        let rhs = Mat::<f64>::from_fn(nf, nw, |r, c| {
            let wk = stranded[c];
            self.compiled_windings[wk].arms.iter().map(|arm| arm.vec_free[r]).sum()
        });
        let a_cols = self.cache_ind.solve_multi_spd(nf, self.epoch, &trips, &rhs)?;
        let mut lmat = vec![vec![0.0; nw]; nw];
        for i in 0..nw {
            let wi = stranded[i];
            for j in 0..nw {
                let mut psi = 0.0;
                for arm in &self.compiled_windings[wi].arms {
                    for r in 0..nf {
                        psi += self.depth * arm.vec_free[r] * a_cols[(r, j)];
                    }
                }
                if i == j {
                    psi += self.windings[wi].l_end;
                }
                lmat[i][j] = psi;
            }
        }
        if let Some(key) = linear_key {
            self.lin_inductance = Some((key, lmat.clone()));
        }
        Ok(lmat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_unit_square_tri3(nx: usize, ny: usize) -> (Mesh, Vec<u32>) {
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
        let mut boundary_nodes = Vec::new();
        for j in 0..=ny {
            let y = 0.02 * (j as f64 / ny as f64);
            for i in 0..=nx {
                let x = 0.02 * (i as f64 / nx as f64);
                let idx = nodes.len() as u32;
                nodes.push([x, y, 0.0]);
                if i == 0 || i == nx || j == 0 || j == ny {
                    boundary_nodes.push(idx);
                }
            }
        }
        let mut elems = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let n00 = (j * (nx + 1) + i) as u32;
                let n10 = n00 + 1;
                let n01 = n00 + (nx + 1) as u32;
                let n11 = n01 + 1;
                elems.push(vec![n00, n10, n11]);
                elems.push(vec![n00, n11, n01]);
            }
        }
        let ne = elems.len();
        let mesh = Mesh { nodes, elems, shape: ElemShape::Tri3, elem_region: vec![1; ne], ..Default::default() };
        (mesh, boundary_nodes)
    }

    #[test]
    fn tri3_fast_assembly_matches_unprepared_3gp() {
        let (mesh, bnd) = build_unit_square_tri3(4, 4);
        let mut m_fast = Fem2dModel::new(mesh, 0.05).unwrap();
        let steel = MagMaterial::preset("M19");
        m_fast.set_region(1, RegionProp2D { mat: steel, j_src: 1.5e6, ..Default::default() });
        m_fast.add_bc(Bc2D::Dirichlet { nodes: bnd.clone(), values: vec![0.0; bnd.len()] });
        m_fast.prepare().unwrap();

        let mut a_full = vec![0.0; m_fast.nodes.len()];
        for (i, &p) in m_fast.nodes.iter().enumerate() {
            if !bnd.contains(&(i as u32)) {
                a_full[i] = 0.015 * (p[0] / 0.02) * (1.0 - p[0] / 0.02) + 0.008 * p[1];
            }
        }

        let (r_fast, t_fast, pi_fast) = m_fast.assemble_magnetic_opts(&a_full, true, true).unwrap();
        let mut m_ref = m_fast.clone();
        m_ref.elem_geom.clear();
        let (r_ref, t_ref, pi_ref) = m_ref.assemble_magnetic_opts(&a_full, true, true).unwrap();

        let r_err: f64 = r_fast.iter().zip(&r_ref).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let t_err: f64 = t_fast.iter().zip(&t_ref).map(|(a, b)| (a.2 - b.2).abs()).fold(0.0, f64::max);
        assert!(r_err < 1e-13, "residual diff {r_err}");
        assert!(t_err < 1e-10, "tangent diff {t_err}");
        assert!((pi_fast - pi_ref).abs() <= 1e-13 * pi_ref.abs().max(1.0));
    }

    #[test]
    fn harmonic_sweep_matches_single_and_rt_tol_converges() {
        let (mesh, bnd) = build_unit_square_tri3(6, 6);
        let mut model = Fem2dModel::new(mesh, 0.05).unwrap();
        model.set_region(
            1,
            RegionProp2D {
                mat: MagMaterial::preset("M19"),
                sigma_override: Some(1.0e5),
                j_src: 2.0e6,
                ..Default::default()
            },
        );
        model.add_bc(Bc2D::Dirichlet { nodes: bnd.clone(), values: vec![0.0; bnd.len()] });
        let omegas = [50.0, 200.0, 800.0];
        let excs: Vec<Vec<HarmonicExcitation>> = vec![vec![]; omegas.len()];
        let sweep = model.solve_harmonic_sweep(&omegas, &excs, 3).unwrap();
        for (k, &om) in omegas.iter().enumerate() {
            let single = model.solve_harmonic(om, &excs[k], 3).unwrap();
            let diff: f64 = sweep[k].az.iter().zip(&single.az).map(|(a, b)| (*a - *b).norm()).fold(0.0, f64::max);
            assert!(diff < 1e-12, "harmonic sweep mismatch at {om}: {diff}");
        }

        let strict = model.solve_static(&[]).unwrap();
        let mut rt_m = model.clone();
        rt_m.set_rt_newton_tol(Some(1e-5));
        let rt_sol = rt_m.solve_static(&[]).unwrap();
        assert!(rt_sol.newton_iters <= strict.newton_iters);
    }
}
