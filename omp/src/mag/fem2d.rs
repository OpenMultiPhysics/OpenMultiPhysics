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
use super::NU0;
use crate::circuit::engine::Coef;
use crate::fe::{ElemShape, Mesh};
use faer::Mat;
use num_complex::Complex64 as C64;
use std::collections::HashMap;
use std::f64::consts::PI;

// ===================================================================================================
// Shared Triangle & 1D Edge Shape Functions and Quadrature Rules
// ===================================================================================================

/// 3-point degree-2 Dunavant quadrature on reference triangle $\{(\xi,\eta): \xi,\eta\ge 0, \xi+\eta\le 1\}$
/// (weights sum to $1/2$).
pub(crate) fn tri3_quad() -> [(f64, f64, f64); 3] {
    [
        (1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0),
        (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
        (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
    ]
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
    [
        (0.5 - x2, w2),
        (0.5 - x1, w1),
        (0.5, w0),
        (0.5 + x1, w1),
        (0.5 + x2, w2),
    ]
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
/// at reference coordinates $(\xi, \eta)$ on either `Tri3` or `Tri6`.
pub(crate) fn eval_tri_gp(
    coords: &[[f64; 2]],
    is_tri6: bool,
    xi: f64,
    eta: f64,
) -> Result<(Vec<f64>, Vec<[f64; 2]>, [f64; 2], f64), String> {
    if !is_tri6 {
        let (n, dn_ref) = shape_tri3(xi, eta);
        let mut j = [[0.0; 2]; 2];
        let mut xq = [0.0; 2];
        for a in 0..3 {
            xq[0] += n[a] * coords[a][0];
            xq[1] += n[a] * coords[a][1];
            j[0][0] += coords[a][0] * dn_ref[a][0];
            j[0][1] += coords[a][0] * dn_ref[a][1];
            j[1][0] += coords[a][1] * dn_ref[a][0];
            j[1][1] += coords[a][1] * dn_ref[a][1];
        }
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if det.abs() <= 1e-24 {
            return Err("degenerate Tri3 element (zero area)".into());
        }
        let inv = [
            [j[1][1] / det, -j[0][1] / det],
            [-j[1][0] / det, j[0][0] / det],
        ];
        let mut dn = Vec::with_capacity(3);
        for a in 0..3 {
            dn.push([
                dn_ref[a][0] * inv[0][0] + dn_ref[a][1] * inv[1][0],
                dn_ref[a][0] * inv[0][1] + dn_ref[a][1] * inv[1][1],
            ]);
        }
        Ok((n.to_vec(), dn, xq, det.abs()))
    } else {
        let (n, dn_ref) = shape_tri6(xi, eta);
        let mut j = [[0.0; 2]; 2];
        let mut xq = [0.0; 2];
        for a in 0..6 {
            xq[0] += n[a] * coords[a][0];
            xq[1] += n[a] * coords[a][1];
            j[0][0] += coords[a][0] * dn_ref[a][0];
            j[0][1] += coords[a][0] * dn_ref[a][1];
            j[1][0] += coords[a][1] * dn_ref[a][0];
            j[1][1] += coords[a][1] * dn_ref[a][1];
        }
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if det.abs() <= 1e-24 {
            return Err("degenerate or inverted Tri6 element".into());
        }
        let inv = [
            [j[1][1] / det, -j[0][1] / det],
            [-j[1][0] / det, j[0][0] / det],
        ];
        let mut dn = Vec::with_capacity(6);
        for a in 0..6 {
            dn.push([
                dn_ref[a][0] * inv[0][0] + dn_ref[a][1] * inv[1][0],
                dn_ref[a][0] * inv[0][1] + dn_ref[a][1] * inv[1][1],
            ]);
        }
        Ok((n.to_vec(), dn, xq, det.abs()))
    }
}

/// Validates and extracts 2D `[x, y]` node coordinates and element node lists (`Tri3` or `Tri6`).
pub(crate) fn validate_tri_mesh(mesh: &Mesh) -> Result<(Vec<[f64; 2]>, Vec<Vec<usize>>, bool), String> {
    let is_tri6 = match mesh.shape {
        ElemShape::Tri3 => false,
        ElemShape::Tri6 => true,
        other => {
            return Err(format!(
                "2D magnetic FEM supports Tri3 and Tri6 meshes, got {other:?}"
            ));
        }
    };
    let n_expect = if is_tri6 { 6 } else { 3 };
    let nodes: Vec<[f64; 2]> = mesh.nodes.iter().map(|p| [p[0], p[1]]).collect();
    let mut elems = Vec::with_capacity(mesh.elems.len());
    for (ei, e) in mesh.elems.iter().enumerate() {
        if e.len() != n_expect {
            return Err(format!(
                "element {ei} has {} nodes (expected {n_expect})",
                e.len()
            ));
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

        Ok(Self {
            n_nodes,
            n_free,
            dof,
            sgn,
            fixed_val,
        })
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
        Self {
            mat: MagMaterial::air(),
            sigma_override: None,
            temp_c: 25.0,
            pm_dir: None,
            j_src: 0.0,
        }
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
    Periodic {
        master: Vec<u32>,
        slave: Vec<u32>,
        anti: bool,
    },
    /// Far-field asymptotic Kelvin/Robin condition $\nu_0 \frac{\partial A_z}{\partial n} + \nu_0 \frac{(\mathbf{x}-\mathbf{c})\cdot\mathbf{n}}{|\mathbf{x}-\mathbf{c}|^2} A_z = 0$
    /// (reduces to $\nu_0/R$ on a circular boundary of radius $R$ centered at `center`).
    /// Edges are `[n0, n1, mid_or_u32max]`.
    KelvinRobin {
        edges: Vec<[u32; 3]>,
        center: [f64; 2],
        radius: Option<f64>,
    },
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
        if self.solid {
            self.r_end * factor
        } else {
            (self.r_dc + self.r_end) * factor
        }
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
    pub max_b: f64,
    pub total_eddy_loss: f64,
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
    cache_cplx: SparseComplexCache,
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
            cache_cplx: SparseComplexCache::default(),
            epoch: 1,
            prepared: false,
        })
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
        self.regions
            .get(&rid)
            .unwrap_or_else(|| AIR.get_or_init(RegionProp2D::default))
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
                Bc2D::Periodic {
                    master,
                    slave,
                    anti,
                } => {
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
                Bc2D::KelvinRobin {
                    edges,
                    center,
                    radius,
                } => {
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
                                let p = [
                                    n[0] * pa[0] + n[1] * pb[0],
                                    n[0] * pa[1] + n[1] * pb[1],
                                ];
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
                            let n1: Vec<f64> = if is_q {
                                shape_edge3(s).0.to_vec()
                            } else {
                                shape_edge2(s).0.to_vec()
                            };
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

        self.epoch += 1;
        self.prepared = true;
        Ok(())
    }

    pub(crate) fn initial_linear_nu(&self) -> Vec<f64> {
        (0..self.elems.len())
            .map(|ei| {
                let p = self.region_of(ei);
                if let Some(np) = p.mat.nu_pm() {
                    np
                } else {
                    p.mat.bh.eval_nu_dnu(0.0).0
                }
            })
            .collect()
    }

    pub(crate) fn assemble_linear_stiffness(
        &self,
        elem_nu: &[f64],
    ) -> Result<(Vec<(usize, usize, f64)>, Vec<f64>), String> {
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        let mut trips = self.robin_trips.clone();
        let mut rhs = self.neumann_rhs.clone();

        for (ei, elem) in self.elems.iter().enumerate() {
            let nu_e = elem_nu[ei];
            let j_src = self.region_of(ei).j_src;
            let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
            let nloc = elem.len();
            for &(xi, eta, w) in qpts {
                let (nv, dn, _, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                let wt = w * detj;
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

    /// Assembles element magnetic residual, SPD tangent, energy $\Pi_{\text{mag}}$, and source RHS
    /// at full nodal vector `a_full`.
    pub(crate) fn assemble_magnetic(
        &self,
        a_full: &[f64],
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>, f64), String> {
        let nf = self.dof_map.n_free;
        let mut res = vec![0.0; nf];
        for (i, &v) in self.neumann_rhs.iter().enumerate() {
            res[i] -= v;
        }
        let mut trips = self.robin_trips.clone();
        let mut pi_mag = 0.0;

        // Compute Robin energy cleanly from compressed free vector
        let mut a_free = vec![0.0; nf];
        for i in 0..self.nodes.len() {
            if let Some(d) = self.dof_map.dof[i] {
                a_free[d] = self.dof_map.sgn[i] * a_full[i];
            }
        }
        for &(i, j, v) in &self.robin_trips {
            res[i] += v * a_free[j];
            pi_mag += 0.5 * v * a_free[i] * a_free[j];
        }
        for i in 0..nf {
            pi_mag -= self.neumann_rhs[i] * a_free[i];
        }

        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
            let ae: Vec<f64> = elem.iter().map(|&k| a_full[k]).collect();
            let nloc = elem.len();
            let mut re = vec![0.0; nloc];
            let mut ke = vec![0.0; nloc * nloc];

            // PM magnetization vector M_eq = M_mag * dir
            let m_vec = if let Some(pm) = &prop.mat.pm {
                let dir = self.elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
                let dlen = dir[0].hypot(dir[1]).max(1e-12);
                let mm = pm.magnetization(prop.temp_c);
                [mm * dir[0] / dlen, mm * dir[1] / dlen]
            } else {
                [0.0, 0.0]
            };
            let nu_pm = prop.mat.nu_pm();

            for &(xi, eta, w) in qpts {
                let (nv, dn, _, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                let wt = w * detj;
                let mut gx = 0.0;
                let mut gy = 0.0;
                for a in 0..nloc {
                    gx += dn[a][0] * ae[a];
                    gy += dn[a][1] * ae[a];
                }
                let b2 = gx * gx + gy * gy;
                let (nu, dnu, w_dens) = if let Some(np) = nu_pm {
                    (np, 0.0, 0.5 * np * b2)
                } else {
                    let (nuv, dnuv) = prop.mat.bh.eval_nu_dnu(b2);
                    (nuv, dnuv, prop.mat.bh.energy_density(b2.sqrt()))
                };
                // PM RHS: \int (M_x \partial_y v - M_y \partial_x v) d\Omega
                // Imposed J_src RHS: \int J_src v d\Omega
                pi_mag += wt * w_dens;
                for a in 0..nloc {
                    let pm_rhs = m_vec[0] * dn[a][1] - m_vec[1] * dn[a][0];
                    let j_rhs = prop.j_src * nv[a];
                    let grad_term = nu * (dn[a][0] * gx + dn[a][1] * gy);
                    re[a] += wt * (grad_term - pm_rhs - j_rhs);
                    pi_mag -= wt * (pm_rhs + j_rhs) * ae[a];
                    for b in 0..nloc {
                        let d_ab = nu * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1])
                            + 2.0
                                * dnu
                                * (dn[a][0] * gx + dn[a][1] * gy)
                                * (dn[b][0] * gx + dn[b][1] * gy);
                        ke[a * nloc + b] += wt * d_ab;
                    }
                }
            }

            for a in 0..nloc {
                if let Some(da) = self.dof_map.dof[elem[a]] {
                    let sa = self.dof_map.sgn[elem[a]];
                    res[da] += sa * re[a];
                    for b in 0..nloc {
                        if let Some(db) = self.dof_map.dof[elem[b]] {
                            trips.push((
                                da,
                                db,
                                sa * self.dof_map.sgn[elem[b]] * ke[a * nloc + b],
                            ));
                        }
                    }
                }
            }
        }
        Ok((res, trips, pi_mag))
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

        let mut iters = 0usize;
        let mut scale_ref = 1.0f64;
        for it in 0..40 {
            iters = it + 1;
            let a_full = self.dof_map.expand(&a_free);
            let (mut res, trips, mut pi) = self.assemble_magnetic(&a_full)?;
            for d in 0..nf {
                res[d] -= f_wind[d];
                pi -= f_wind[d] * a_free[d];
            }
            let r_norm: f64 = res.iter().map(|v| v * v).sum::<f64>().sqrt();
            if it == 0 {
                scale_ref = r_norm.max(1.0);
            }
            if r_norm <= 1e-11 * scale_ref || r_norm <= 1e-13 {
                break;
            }
            let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
            let da = self.cache_real.solve(nf, self.epoch, &trips, &neg_res)?;
            let dir_deriv: f64 = res.iter().zip(&da).map(|(r, d)| r * d).sum();

            // Armijo backtracking on energy functional Pi(a)
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..16 {
                let try_free: Vec<f64> = a_free.iter().zip(&da).map(|(a, d)| a + alpha * d).collect();
                let try_full = self.dof_map.expand(&try_free);
                let (_, _, mut pi_try) = self.assemble_magnetic(&try_full)?;
                for d in 0..nf {
                    pi_try -= f_wind[d] * try_free[d];
                }
                if pi_try <= pi + 1e-4 * alpha * dir_deriv {
                    a_free = try_free;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                for d in 0..nf {
                    a_free[d] += alpha * da[d];
                }
            }
            let step_n: f64 = da.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
            let a_n: f64 = a_free.iter().map(|v| v * v).sum::<f64>().sqrt();
            if step_n <= 1e-12 * (1.0 + a_n) && r_norm <= 1e-9 * scale_ref {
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
            let da = cf.a0 * self.a_curr[i]
                + cf.a1 * self.a_prev[i]
                + cf.a2 * self.a_prev2[i]
                + cf.b1 * self.da_dt_prev[i];
            self.a_prev2[i] = self.a_prev[i];
            self.a_prev[i] = self.a_curr[i];
            self.da_dt_prev[i] = da;
        }
        for k in 0..self.i_curr.len() {
            let di = cf.a0 * self.i_curr[k]
                + cf.a1 * self.i_prev[k]
                + cf.a2 * self.i_prev2[k]
                + cf.b1 * self.di_dt_prev[k];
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
    pub fn step_transient(
        &mut self,
        cf: Coef,
        excitations: &[TransientExcitation],
    ) -> Result<Fem2dSolution, String> {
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
        let mut iters = 0usize;
        let mut scale_ref = 1.0f64;

        for it in 0..40 {
            iters = it + 1;
            let (res, trips) = self.eval_transient_sys(
                &x,
                cf,
                excitations,
                &volt_idx,
                &h_a_free,
                &mh_free,
                n_tot,
            )?;
            let r2: f64 = res.iter().map(|v| v * v).sum();
            let r_norm = r2.sqrt();
            if it == 0 {
                scale_ref = r_norm.max(1.0);
            }
            if r_norm <= 1e-11 * scale_ref || r_norm <= 1e-13 {
                break;
            }
            let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
            let dx = self.cache_real.solve(n_tot, epoch, &trips, &neg_res)?;
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..14 {
                let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                let (r_try, _) = self.eval_transient_sys(
                    &x_try,
                    cf,
                    excitations,
                    &volt_idx,
                    &h_a_free,
                    &mh_free,
                    n_tot,
                )?;
                let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                if r2_try <= (1.0 - 1e-4 * alpha) * r2 || r2_try.sqrt() <= 1e-12 {
                    x = x_try;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                for k in 0..n_tot {
                    x[k] += alpha * dx[k];
                }
            }
            let step_n: f64 = dx.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
            if step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                && r_norm <= 1e-9 * scale_ref
            {
                break;
            }
        }

        let a_full = self.dof_map.expand(&x[..nf]);
        self.a_curr = a_full.clone();
        let mut s_cur = 0usize;
        let mut w_cur = vec![0.0; self.windings.len()];
        let mut w_volt = vec![0.0; self.windings.len()];
        for (wk, w) in self.windings.iter().enumerate() {
            let exc = excitations
                .get(wk)
                .copied()
                .unwrap_or(TransientExcitation::Current(0.0));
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
                    TransientExcitation::Current(_) => {
                        r_t * cur + w.l_end * (cf.a0 * cur + h_i) + dpsi_dt
                    }
                };
            }
        }
        self.postprocess(&a_full, &w_cur, &w_volt, Some(cf), iters)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_transient_sys(
        &self,
        x_cur: &[f64],
        cf: Coef,
        excitations: &[TransientExcitation],
        volt_idx: &[Option<usize>],
        h_a_free: &[f64],
        mh_free: &[f64],
        n_tot: usize,
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>), String> {
        let nf = self.dof_map.n_free;
        let a_free_cur = &x_cur[..nf];
        let a_full = self.dof_map.expand(a_free_cur);
        let (mut res_mag, mut trips, _) = self.assemble_magnetic(&a_full)?;
        res_mag.resize(n_tot, 0.0);

        for &(r, c, v) in &self.mass_trips {
            res_mag[r] += cf.a0 * v * a_free_cur[c];
            trips.push((r, c, cf.a0 * v));
        }
        for d in 0..nf {
            res_mag[d] += mh_free[d];
        }

        let mut solid_cursor = 0usize;
        for (wk, w) in self.windings.iter().enumerate() {
            let cw = &self.compiled_windings[wk];
            let exc = excitations
                .get(wk)
                .copied()
                .unwrap_or(TransientExcitation::Current(0.0));
            let cur = match exc {
                TransientExcitation::Current(iv) => iv,
                TransientExcitation::Voltage(_) => x_cur[volt_idx[wk].unwrap()],
            };
            if !w.solid {
                for arm in &cw.arms {
                    for d in 0..nf {
                        if arm.vec_free[d] != 0.0 {
                            res_mag[d] -= cur * arm.vec_free[d];
                            if let Some(vi) = volt_idx[wk] {
                                trips.push((d, vi, -arm.vec_free[d]));
                            }
                        }
                    }
                }
                if let TransientExcitation::Voltage(v_term) = exc {
                    let vi = volt_idx[wk].unwrap();
                    let r_t = w.resistance_at_temp();
                    let h_i = cf.a1 * self.i_prev[wk]
                        + cf.a2 * self.i_prev2[wk]
                        + cf.b1 * self.di_dt_prev[wk];
                    let di_dt = cf.a0 * cur + h_i;
                    let mut dpsi_dt = 0.0;
                    for arm in &cw.arms {
                        for d in 0..nf {
                            if arm.vec_free[d] != 0.0 {
                                let da = cf.a0 * a_free_cur[d] + h_a_free[d];
                                dpsi_dt += self.depth * arm.vec_free[d] * da;
                                trips.push((vi, d, cf.a0 * self.depth * arm.vec_free[d]));
                            }
                        }
                    }
                    res_mag[vi] = r_t * cur + w.l_end * di_dt + dpsi_dt - v_term;
                    trips.push((vi, vi, r_t + cf.a0 * w.l_end));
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
                            trips.push((d, s_idx, -coef_arm));
                        }
                    }
                    let mut da_dot_d = 0.0;
                    for d in 0..nf {
                        if arm.vec_free[d] != 0.0 {
                            da_dot_d += arm.vec_free[d] * (cf.a0 * a_free_cur[d] + h_a_free[d]);
                            trips.push((s_idx, d, -cf.a0 * arm.polarity * arm.vec_free[d]));
                        }
                    }
                    res_mag[s_idx] = -arm.polarity * da_dot_d + arm.g_arm * psi_arm - cur;
                    trips.push((s_idx, s_idx, arm.g_arm));
                    if let Some(vi) = volt_idx[wk] {
                        trips.push((s_idx, vi, -1.0));
                    }
                }
                if let TransientExcitation::Voltage(v_term) = exc {
                    let vi = volt_idx[wk].unwrap();
                    let r_end = w.resistance_at_temp();
                    let h_i = cf.a1 * self.i_prev[wk]
                        + cf.a2 * self.i_prev2[wk]
                        + cf.b1 * self.di_dt_prev[wk];
                    let di_dt = cf.a0 * cur + h_i;
                    res_mag[vi] = r_end * cur + w.l_end * di_dt + self.depth * sum_psi - v_term;
                    trips.push((vi, vi, r_end + cf.a0 * w.l_end));
                    let base = nf + solid_cursor - cw.arms.len();
                    for m in 0..cw.arms.len() {
                        trips.push((vi, base + m, self.depth));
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

            let (stiff_trips, stiff_rhs) = self.assemble_linear_stiffness(&elem_nu)?;
            for (r, c, v) in stiff_trips {
                trips.push((r, c, C64::new(v, 0.0)));
            }
            for (d, &v) in stiff_rhs.iter().enumerate() {
                rhs[d] += C64::new(v, 0.0);
            }
            // j * omega * M_sigma
            for &(r, c, v) in &self.mass_trips {
                trips.push((r, c, C64::new(0.0, omega * v)));
            }

            // Windings
            let mut s_cur = 0usize;
            for (wk, w) in self.windings.iter().enumerate() {
                let cw = &self.compiled_windings[wk];
                let exc = excitations
                    .get(wk)
                    .copied()
                    .unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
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
                                        trips.push((
                                            vi,
                                            d,
                                            C64::new(0.0, omega * self.depth * arm.vec_free[d]),
                                        ));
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
            for (ei, elem) in self.elems.iter().enumerate() {
                let prop = self.region_of(ei);
                if prop.mat.bh.is_linear() || prop.mat.pm.is_some() {
                    continue;
                }
                let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
                let (_, dn, _, _) = eval_tri_gp(&coords, self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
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
            let exc = excitations
                .get(wk)
                .copied()
                .unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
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
                    HarmonicExcitation::Current(_) => {
                        cur * C64::new(r_end, omega * w.l_end) + sum_psi * self.depth
                    }
                };
                winding_voltages.push(v);
            }
        }
        self.postprocess_harmonic(omega, az, winding_currents, winding_voltages, &solid_psi_arm, Some(&elem_nu))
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
        let mut max_b = 0.0f64;
        let mut total_eddy_loss = 0.0;

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let rid = self.mesh.elem_region_of(ei);
            let sigma = prop.effective_sigma();
            let nu_e = elem_nu.and_then(|v| v.get(ei).copied()).unwrap_or_else(|| {
                if let Some(np) = prop.mat.nu_pm() {
                    np
                } else {
                    prop.mat.bh.eval_nu_dnu(0.0).0
                }
            });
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
            elem_h.push([bx * nu_e, by * nu_e]);

            let psi_r = reg_psi.get(&rid).copied().unwrap_or(C64::new(0.0, 0.0));
            let jz_c = C64::new(prop.j_src, 0.0) - C64::new(0.0, omega * sigma) * az_c + psi_r * sigma;
            elem_jz.push(jz_c);

            let mut p_elem = 0.0;
            let mut area_e = 0.0;
            for &(xi, eta, wq) in qpts {
                let (nv, _, _, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                let mut az_q = C64::new(0.0, 0.0);
                for (a, &na) in elem.iter().enumerate() {
                    az_q += az[na] * nv[a];
                }
                let ez_q = C64::new(0.0, -omega) * az_q + psi_r;
                let wt = wq * detj;
                area_e += wt;
                p_elem += wt * 0.5 * sigma * ez_q.norm_sqr();
            }
            let dens = if area_e > 0.0 { p_elem / area_e } else { 0.0 };
            elem_eddy_loss.push(dens);
            total_eddy_loss += p_elem * self.depth;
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
            max_b,
            total_eddy_loss,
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
        let mut elem_b = Vec::with_capacity(ne);
        let mut elem_h = Vec::with_capacity(ne);
        let mut elem_jz = Vec::with_capacity(ne);
        let mut elem_eddy_loss = Vec::with_capacity(ne);
        let mut max_b = 0.0f64;
        let mut total_energy = 0.0;
        let mut total_coenergy = 0.0;
        let mut total_eddy_loss = 0.0;
        let mut pm_min_margin = f64::INFINITY;
        let mut pm_demag = false;

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let rid = self.mesh.elem_region_of(ei);
            let sigma = prop.effective_sigma();
            let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
            let (_, dn, _, _) = eval_tri_gp(&coords, self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
            let (nv_c, _, _, _) = eval_tri_gp(&coords, self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
            let mut gx = 0.0;
            let mut gy = 0.0;
            let mut da_c = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gx += dn[a][0] * az[na];
                gy += dn[a][1] * az[na];
                if let Some(coef) = cf {
                    let da = coef.a0 * az[na]
                        + coef.a1 * self.a_prev[na]
                        + coef.a2 * self.a_prev2[na]
                        + coef.b1 * self.da_dt_prev[na];
                    da_c += nv_c[a] * da;
                }
            }
            let bx = gy;
            let by = -gx;
            let b_mag = bx.hypot(by);
            max_b = max_b.max(b_mag);
            elem_b.push([bx, by]);

            let m_vec = if let Some(pm) = &prop.mat.pm {
                let dir = self.elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
                let dlen = dir[0].hypot(dir[1]).max(1e-12);
                let udir = [dir[0] / dlen, dir[1] / dlen];
                let mm = pm.magnetization(prop.temp_c);
                let np = prop.mat.nu_pm().unwrap();
                let hx = np * bx - mm * udir[0];
                let hy = np * by - mm * udir[1];
                let h_par = hx * udir[0] + hy * udir[1];
                let (margin, demag) = pm.demag_margin(h_par, prop.temp_c);
                pm_min_margin = pm_min_margin.min(margin);
                pm_demag |= demag;
                elem_h.push([hx, hy]);
                Some((mm * udir[0], mm * udir[1], np))
            } else {
                let nu = prop.mat.bh.eval_nu_dnu(b_mag * b_mag).0;
                elem_h.push([nu * bx, nu * by]);
                None
            };

            let psi_r = reg_psi_solid.get(&rid).copied().unwrap_or(0.0);
            let j_extra = reg_jz_extra.get(&rid).copied().unwrap_or(0.0);
            let jz_c = prop.j_src + j_extra - sigma * da_c + sigma * psi_r;
            elem_jz.push(jz_c);

            // Quadrature for energy, co-energy, and eddy loss
            let mut area_e = 0.0;
            let mut p_eddy = 0.0;
            for &(xi, eta, wq) in qpts {
                let (nv, dn_q, _, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                let wt = wq * detj;
                area_e += wt;
                let mut gqx = 0.0;
                let mut gqy = 0.0;
                let mut da_q = 0.0;
                for (a, &na) in elem.iter().enumerate() {
                    gqx += dn_q[a][0] * az[na];
                    gqy += dn_q[a][1] * az[na];
                    if let Some(coef) = cf {
                        let da = coef.a0 * az[na]
                            + coef.a1 * self.a_prev[na]
                            + coef.a2 * self.a_prev2[na]
                            + coef.b1 * self.da_dt_prev[na];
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
                    total_energy += wt * self.depth * w_d;
                    total_coenergy += wt * self.depth * wp_exact;
                } else {
                    let w_d = prop.mat.bh.energy_density(bq);
                    let hq = prop.mat.bh.h_of_b(bq);
                    let wp_d = prop.mat.bh.coenergy_density(hq);
                    total_energy += wt * self.depth * w_d;
                    total_coenergy += wt * self.depth * wp_d;
                }
                if sigma > 0.0 && cf.is_some() {
                    let ez_q = -da_q + psi_r;
                    p_eddy += wt * sigma * ez_q * ez_q;
                }
            }
            let loss_d = if area_e > 0.0 { p_eddy / area_e } else { 0.0 };
            elem_eddy_loss.push(loss_d);
            total_eddy_loss += p_eddy * self.depth;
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
                let (nv, dn, _, _) = eval_tri_gp(&coords, self.is_tri6, xi.clamp(0.0, 1.0), eta.clamp(0.0, 1.0)).ok()?;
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
    pub fn inductance_matrix(
        &mut self,
        sol: &Fem2dSolution,
        incremental: bool,
    ) -> Result<Vec<Vec<f64>>, String> {
        if !self.prepared {
            self.prepare()?;
        }
        let stranded: Vec<usize> = self
            .windings
            .iter()
            .enumerate()
            .filter(|(_, w)| !w.solid)
            .map(|(k, _)| k)
            .collect();
        let nw = stranded.len();
        if nw == 0 {
            return Ok(vec![]);
        }
        let nf = self.dof_map.n_free;
        let mut trips = self.robin_trips.clone();
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
            let nloc = elem.len();
            let mut ke = vec![0.0; nloc * nloc];
            for &(xi, eta, wq) in qpts {
                let (_, dn, _, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                let wt = wq * detj;
                let mut gx = 0.0;
                let mut gy = 0.0;
                for (a, &na) in elem.iter().enumerate() {
                    gx += dn[a][0] * sol.az[na];
                    gy += dn[a][1] * sol.az[na];
                }
                let b2 = gx * gx + gy * gy;
                let (nu, dnu) = if let Some(np) = prop.mat.nu_pm() {
                    (np, 0.0)
                } else {
                    let (nuv, dnuv) = prop.mat.bh.eval_nu_dnu(b2);
                    (nuv, if incremental { dnuv } else { 0.0 })
                };
                for a in 0..nloc {
                    for b in 0..nloc {
                        let d_ab = nu * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1])
                            + 2.0
                                * dnu
                                * (dn[a][0] * gx + dn[a][1] * gy)
                                * (dn[b][0] * gx + dn[b][1] * gy);
                        ke[a * nloc + b] += wt * d_ab;
                    }
                }
            }
            for a in 0..nloc {
                if let Some(da) = self.dof_map.dof[elem[a]] {
                    let sa = self.dof_map.sgn[elem[a]];
                    for b in 0..nloc {
                        if let Some(db) = self.dof_map.dof[elem[b]] {
                            trips.push((
                                da,
                                db,
                                sa * self.dof_map.sgn[elem[b]] * ke[a * nloc + b],
                            ));
                        }
                    }
                }
            }
        }

        let rhs = Mat::<f64>::from_fn(nf, nw, |r, c| {
            let wk = stranded[c];
            self.compiled_windings[wk]
                .arms
                .iter()
                .map(|arm| arm.vec_free[r])
                .sum()
        });
        let a_cols = self
            .cache_real
            .solve_multi(nf, self.epoch + 30_000, &trips, &rhs)?;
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
        Ok(lmat)
    }
}
