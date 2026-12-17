//! 3D magnetostatic scalar potential finite element solver ($\phi_m$, reduced $\phi_r$,
//! and two-potential $\phi_m$–$\phi_r$) on `Tet4` and `Tet10` meshes using `faer` sparse $LL^T$ / $LU$.
//!
//! Formulations:
//! * **Total scalar potential ($\phi_m$):** $\mathbf{H} = -\nabla\phi_m$ in current-free domains,
//!   $-\nabla\cdot(\mu(|\mathbf{H}|)\nabla\phi_m) = -\nabla\cdot\mathbf{B}_r$.
//! * **Reduced scalar potential ($\phi_r$):** $\mathbf{H} = \mathbf{H}_s - \nabla\phi_r$ with
//!   Biot–Savart source $\mathbf{H}_s$ evaluated at Gauss points,
//!   $-\nabla\cdot(\mu(|\mathbf{H}|)\nabla\phi_r) = -\nabla\cdot(\mu\mathbf{H}_s + \mathbf{B}_r)$.
//! * **Two-potential ($\phi_m$–$\phi_r$):** Uses $\phi_m$ inside total-potential regions (high-$\mu$
//!   iron cores, permanent magnets) and $\phi_r$ in air/coil regions, coupled across the conforming
//!   interface $\Gamma_{mr}$ via the path-integrated tangential jump $\psi(\mathbf{x}) = \int \mathbf{H}_s\cdot d\mathbf{l}$
//!   to avoid $\mathbf{H}_s \approx \nabla\phi_r$ cancellation inside high-permeability iron.
//!
//! Nonlinear materials use exact consistent Newton–Raphson tangent
//! $\mathbf{D}_T = \mu(H^2)\mathbf{I}_3 + 2\mu'(H^2)\mathbf{H}\mathbf{H}^T$
//! with Armijo backtracking line search on the convex magnetic co-energy functional.
//!
//! All quantities are in SI units: coordinates [m], $\phi$ [A], $\mathbf{H}$ [A/m], $\mathbf{B}$ [T],
//! $\mu$ [H/m], energy/co-energy [J], force [N], torque [N·m].

use crate::fe::{ElemShape, Mesh};
use crate::mag::MU0;
use crate::mag::biotsavart::BiotSavartField;
use crate::mag::linalg::SparseRealCache;
use crate::mag::materials::MagMaterial;
use faer::sparse::{SparseColMat, Triplet};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};

/// Free-DOF count at or above which the Newton tangent is solved with CG + AMG instead of sparse LL^T / LU.
const AMG_MIN_FREE: usize = 150_000;

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn unit_or_zero3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-30 { scale3(a, 1.0 / n) } else { [0.0; 3] }
}

/// 4-point symmetric positive-weight Hammer/Keast quadrature rule on a tetrahedron (degree 2).
const QUAD4_PTS: [[f64; 4]; 4] = [
    [0.5854101966249685, 0.1381966011250105, 0.1381966011250105, 0.1381966011250105],
    [0.1381966011250105, 0.5854101966249685, 0.1381966011250105, 0.1381966011250105],
    [0.1381966011250105, 0.1381966011250105, 0.5854101966249685, 0.1381966011250105],
    [0.1381966011250105, 0.1381966011250105, 0.1381966011250105, 0.5854101966249685],
];
const QUAD4_WTS: [f64; 4] = [0.25, 0.25, 0.25, 0.25];

/// 14-point strictly-positive-weight degree-4 symmetric quadrature rule on a tetrahedron (Yu 1984 / Shunn–Ham 2012).
/// Orbits: 4 pts (a1, b1, b1, b1), 4 pts (a2, b2, b2, b2), 6 pts (g, g, h, h). Weights sum to 1.
const Q14_A1: f64 = 0.7541162160715187;
const Q14_B1: f64 = 0.08196126130949377;
const Q14_W1: f64 = 0.05741798366097559;
const Q14_A2: f64 = 0.06991435463105211;
const Q14_B2: f64 = 0.31002854845631594;
const Q14_W2: f64 = 0.05559958508176672;
const Q14_G: f64 = 0.41894944912649124;
const Q14_H: f64 = 0.08105055087350876;
const Q14_W3: f64 = 0.0913216208381718;

const QUAD14_PTS: [[f64; 4]; 14] = [
    [Q14_A1, Q14_B1, Q14_B1, Q14_B1],
    [Q14_B1, Q14_A1, Q14_B1, Q14_B1],
    [Q14_B1, Q14_B1, Q14_A1, Q14_B1],
    [Q14_B1, Q14_B1, Q14_B1, Q14_A1],
    [Q14_A2, Q14_B2, Q14_B2, Q14_B2],
    [Q14_B2, Q14_A2, Q14_B2, Q14_B2],
    [Q14_B2, Q14_B2, Q14_A2, Q14_B2],
    [Q14_B2, Q14_B2, Q14_B2, Q14_A2],
    [Q14_G, Q14_G, Q14_H, Q14_H],
    [Q14_G, Q14_H, Q14_G, Q14_H],
    [Q14_G, Q14_H, Q14_H, Q14_G],
    [Q14_H, Q14_G, Q14_G, Q14_H],
    [Q14_H, Q14_G, Q14_H, Q14_G],
    [Q14_H, Q14_H, Q14_G, Q14_G],
];
const QUAD14_WTS: [f64; 14] =
    [Q14_W1, Q14_W1, Q14_W1, Q14_W1, Q14_W2, Q14_W2, Q14_W2, Q14_W2, Q14_W3, Q14_W3, Q14_W3, Q14_W3, Q14_W3, Q14_W3];

/// 4-point Gauss-Legendre rule on `[0, 1]` for line integrals along curved or straight edges.
const GL4_T: [f64; 4] = [0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970262];
const GL4_W: [f64; 4] = [0.17392742256872693, 0.32607257743127307, 0.32607257743127307, 0.17392742256872693];

/// 6-point Dunavant quadrature on a triangle (barycentric coordinates, weights sum to 1), degree 4.
const TRI6_QUAD_PTS: [[f64; 3]; 6] = [
    [0.816847572980459, 0.091576213509771, 0.091576213509771],
    [0.091576213509771, 0.816847572980459, 0.091576213509771],
    [0.091576213509771, 0.091576213509771, 0.816847572980459],
    [0.108103018168070, 0.445948490915965, 0.445948490915965],
    [0.445948490915965, 0.108103018168070, 0.445948490915965],
    [0.445948490915965, 0.445948490915965, 0.108103018168070],
];
const TRI6_QUAD_WTS: [f64; 6] =
    [0.109951743655322, 0.109951743655322, 0.109951743655322, 0.223381589678011, 0.223381589678011, 0.223381589678011];

/// Local mid-edge corner pairs for `Tet10` matching `ElemShape::Tet10.mid_edges()`.
const TET10_MIDS: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];

/// Compute physical barycentric shape gradients and positive volume for a `Tet4` element.
/// Uses the signed Jacobian determinant inside `inv(A)` so gradients remain physically exact
/// regardless of tet orientation.
#[inline]
pub(crate) fn tet4_grad_vol(p: [[f64; 3]; 4]) -> Result<([[f64; 3]; 4], f64), String> {
    let a0 = sub3(p[1], p[0]);
    let a1 = sub3(p[2], p[0]);
    let a2 = sub3(p[3], p[0]);
    // Columns of J are a0, a1, a2.
    let det = a0[0] * (a1[1] * a2[2] - a1[2] * a2[1]) - a1[0] * (a0[1] * a2[2] - a0[2] * a2[1])
        + a2[0] * (a0[1] * a1[2] - a0[2] * a1[1]);
    let scale = dot3(a0, a0).max(dot3(a1, a1)).max(dot3(a2, a2)).powf(1.5);
    if det.abs() <= 1e-14 * scale.max(1e-300) {
        return Err("degenerate tetrahedron in 3D scalar FEM".into());
    }
    let inv_det = 1.0 / det;
    // Columns of J^{-T} give grad lambda_1, grad lambda_2, grad lambda_3.
    let g1 = scale3(cross3(a1, a2), inv_det);
    let g2 = scale3(cross3(a2, a0), inv_det);
    let g3 = scale3(cross3(a0, a1), inv_det);
    let g0 = scale3(add3(add3(g1, g2), g3), -1.0);
    Ok(([g0, g1, g2, g3], det.abs() / 6.0))
}

/// Evaluate quadratic `Tet10` shape functions and reference gradients w.r.t. `(lam1, lam2, lam3)`.
#[inline]
fn tet10_shape_ref(lam: [f64; 4]) -> ([f64; 10], [[f64; 3]; 10]) {
    let mut n = [0.0; 10];
    let mut dn_dlam = [[0.0; 4]; 10];
    for i in 0..4 {
        n[i] = lam[i] * (2.0 * lam[i] - 1.0);
        dn_dlam[i][i] = 4.0 * lam[i] - 1.0;
    }
    for (m, &[a, b]) in TET10_MIDS.iter().enumerate() {
        n[4 + m] = 4.0 * lam[a] * lam[b];
        dn_dlam[4 + m][a] = 4.0 * lam[b];
        dn_dlam[4 + m][b] = 4.0 * lam[a];
    }
    let mut dn_dxi = [[0.0; 3]; 10];
    for i in 0..10 {
        dn_dxi[i][0] = dn_dlam[i][1] - dn_dlam[i][0];
        dn_dxi[i][1] = dn_dlam[i][2] - dn_dlam[i][0];
        dn_dxi[i][2] = dn_dlam[i][3] - dn_dlam[i][0];
    }
    (n, dn_dxi)
}

/// Map `Tet10` reference gradients at barycentric `lam` into physical gradients, physical point `xq`,
/// and physical Jacobian determinant `|det J|`.
#[inline]
fn tet10_physical(xe: &[[f64; 3]; 10], lam: [f64; 4]) -> Result<([f64; 10], [[f64; 3]; 10], [f64; 3], f64), String> {
    let (n, dn_dxi) = tet10_shape_ref(lam);
    let mut xq = [0.0; 3];
    // Columns of J = [dx/dxi, dx/deta, dx/dzeta]
    let mut col0 = [0.0; 3];
    let mut col1 = [0.0; 3];
    let mut col2 = [0.0; 3];
    for i in 0..10 {
        let ni = n[i];
        let g = dn_dxi[i];
        for d in 0..3 {
            xq[d] += ni * xe[i][d];
            col0[d] += xe[i][d] * g[0];
            col1[d] += xe[i][d] * g[1];
            col2[d] += xe[i][d] * g[2];
        }
    }
    let det = dot3(col0, cross3(col1, col2));
    let scale = dot3(col0, col0).max(dot3(col1, col1)).max(dot3(col2, col2)).powf(1.5);
    if det.abs() <= 1e-14 * scale.max(1e-300) {
        return Err("degenerate or inverted Tet10 Jacobian at Gauss point".into());
    }
    let inv_det = 1.0 / det;
    // Columns of J^{-T}:
    let jinvt0 = scale3(cross3(col1, col2), inv_det);
    let jinvt1 = scale3(cross3(col2, col0), inv_det);
    let jinvt2 = scale3(cross3(col0, col1), inv_det);
    let mut grad = [[0.0; 3]; 10];
    for i in 0..10 {
        let g = dn_dxi[i];
        for d in 0..3 {
            grad[i][d] = jinvt0[d] * g[0] + jinvt1[d] * g[1] + jinvt2[d] * g[2];
        }
    }
    Ok((n, grad, xq, det.abs()))
}

/// Scalar magnetic potential formulation choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalarFormulation {
    /// Total scalar potential $\phi_m$ everywhere ($\mathbf{H} = -\nabla\phi_m$, no free currents).
    TotalPhiM,
    /// Reduced scalar potential $\phi_r$ everywhere ($\mathbf{H} = \mathbf{H}_s - \nabla\phi_r$).
    ReducedPhiR,
    /// Coupled two-potential $\phi_m$–$\phi_r$: $\phi_m$ inside regions with `use_total_potential = true`,
    /// $\phi_r$ elsewhere, joined across $\Gamma_{mr}$ by the tangential line integral of $\mathbf{H}_s$.
    TwoPotential,
}

/// Per-region constitutive and potential specification for 3D scalar magnetostatics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarRegionSpec {
    /// Index into `materials: &[MagMaterial]`.
    pub material_idx: usize,
    /// Region temperature [°C] used for permanent magnet `PmSpec::br(temp_c)`.
    pub temp_c: f64,
    /// Unit magnetization direction for permanent magnets (ignored if `material.pm.is_none()`).
    pub pm_dir: [f64; 3],
    /// In `ScalarFormulation::TwoPotential`, true uses $\phi_m$ (e.g. iron/PM), false uses $\phi_r$.
    pub use_total_potential: bool,
}

impl Default for ScalarRegionSpec {
    fn default() -> Self {
        Self { material_idx: 0, temp_c: 25.0, pm_dir: [0.0, 0.0, 1.0], use_total_potential: false }
    }
}

/// Dirichlet scalar potential boundary condition at a mesh node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarDirichletBc {
    pub node: u32,
    pub value: f64,
}

/// Neumann boundary flux facet prescribing outward normal flux density $\mathbf{B}\cdot\mathbf{n}_{\text{out}}$.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalarNeumannFace {
    /// Facet node IDs (3 corners for `Tet4`; 3 corners + 3 mid-edges for `Tet10`, in any mid-edge order).
    pub nodes: Vec<u32>,
    /// Outward normal magnetic flux density $\mathbf{B}\cdot\mathbf{n}_{\text{out}}$ [T].
    pub bn_out: f64,
}

/// Configuration for `solve_scalar_3d`.
pub struct ScalarSolveConfig<'a> {
    pub formulation: ScalarFormulation,
    /// Indexed by `mesh.elem_region_of(ei)` (if shorter or empty, falls back to index 0).
    pub regions: &'a [ScalarRegionSpec],
    pub dirichlet: &'a [ScalarDirichletBc],
    pub neumann: &'a [ScalarNeumannFace],
    /// Biot–Savart coil source field (used by `ReducedPhiR` and `TwoPotential`).
    pub source: Option<&'a BiotSavartField>,
    /// Optional precomputed $\mathbf{H}_s$ at Gauss points (flattened `[elem][qp]`), overriding `source`.
    pub hs_gauss_override: Option<&'a [[f64; 3]]>,
    /// Optional spatial PM direction callback `(elem_region, element_centroid) -> dir`.
    pub pm_dir_fn: Option<&'a dyn Fn(u32, [f64; 3]) -> [f64; 3]>,
    pub max_newton_iters: usize,
    pub rel_tol: f64,
    pub abs_tol: f64,
    /// Pin one node to 0 in any connected mesh component without Dirichlet BCs.
    pub ground_unpinned_components: bool,
    /// Maximum allowed relative loop-closure residual $\oint \mathbf{H}_s\cdot d\mathbf{l}$ on $\Gamma_{mr}$
    /// in `TwoPotential` mode before flagging multiply-connected current enclosure.
    pub two_potential_loop_tol: f64,
}

impl<'a> ScalarSolveConfig<'a> {
    pub fn new(formulation: ScalarFormulation, regions: &'a [ScalarRegionSpec]) -> Self {
        Self {
            formulation,
            regions,
            dirichlet: &[],
            neumann: &[],
            source: None,
            hs_gauss_override: None,
            pm_dir_fn: None,
            max_newton_iters: 30,
            rel_tol: 1e-10,
            abs_tol: 1e-12,
            ground_unpinned_components: true,
            two_potential_loop_tol: 2e-2,
        }
    }
}

/// Output of `solve_scalar_3d`.
#[derive(Clone, Debug)]
pub struct ScalarResult {
    /// Nodal potential [A]. In `TwoPotential` mode, interior $\Omega_m$ nodes store $\phi_m$ while
    /// $\Omega_r$ and interface $\Gamma_{mr}$ nodes store $\phi_r$.
    pub phi: Vec<f64>,
    /// Interface jump values `(node, psi)` on $\Gamma_{mr}$ in `TwoPotential` mode ($\phi_m = \phi_r - \psi$).
    pub interface_psi: Vec<(u32, f64)>,
    /// Element average magnetic field $\mathbf{H}$ [A/m].
    pub elem_h: Vec<[f64; 3]>,
    /// Element average flux density $\mathbf{B}$ [T].
    pub elem_b: Vec<[f64; 3]>,
    /// Volume-weighted nodal recovered $\mathbf{H}$ [A/m].
    pub node_h: Vec<[f64; 3]>,
    /// Volume-weighted nodal recovered $\mathbf{B}$ [T].
    pub node_b: Vec<[f64; 3]>,
    /// Total stored magnetic energy $W$ [J].
    pub energy: f64,
    /// Total magnetic co-energy $W'$ [J].
    pub coenergy: f64,
    /// Peak $|\mathbf{B}|$ over elements [T].
    pub max_b: f64,
    pub newton_iters: usize,
    pub residual_norm: f64,
    /// Max loop-closure error on $\Gamma_{mr}$ in `TwoPotential` mode [A].
    pub interface_loop_residual: f64,
}

struct ElemCache {
    nodes: Vec<usize>,
    n_pts: usize,
    /// Per Gauss point: physical grads (len 4 or 10) and quadrature volume dv.
    q_g: Vec<Vec<[f64; 3]>>,
    q_dv: Vec<f64>,
    vol: f64,
    mat_idx: usize,
    br_vec: [f64; 3],
    use_total: bool,
}

fn eval_mat_mu(mat: &MagMaterial, h2: f64) -> (f64, f64, f64, f64) {
    let (mu_raw, dmu_raw) = mat.bh.eval_mu_dmu(h2);
    let h = h2.max(0.0).sqrt();
    let co_raw = mat.bh.coenergy_density(h);
    let ks = mat.k_stack.clamp(1e-6, 1.0);
    if ks >= 1.0 - 1e-12 {
        (mu_raw, dmu_raw, mu_raw, co_raw)
    } else {
        let mu = ks * mu_raw + (1.0 - ks) * MU0;
        let dmu = ks * dmu_raw;
        let co = ks * co_raw + 0.5 * (1.0 - ks) * MU0 * h2;
        (mu, dmu, mu_raw, co)
    }
}

/// Integrate $\int_u^v \mathbf{H}_s\cdot d\mathbf{l}$ along a straight or quadratic `Tet10` edge via 4-pt Gauss-Legendre.
fn integrate_hs_edge(pu: [f64; 3], pv: [f64; 3], pm: Option<[f64; 3]>, t0: f64, t1: f64, src: &BiotSavartField) -> f64 {
    let dt = t1 - t0;
    let mut sum = 0.0;
    for (&gt, &gw) in GL4_T.iter().zip(GL4_W.iter()) {
        let s = t0 + gt * dt;
        let (x, dx_ds) = match pm {
            None => (add3(scale3(pu, 1.0 - s), scale3(pv, s)), sub3(pv, pu)),
            Some(m) => {
                // Quadratic Lagrange on [0, 1] with nodes at 0, 0.5, 1:
                let n0 = (1.0 - s) * (1.0 - 2.0 * s);
                let nm = 4.0 * s * (1.0 - s);
                let n1 = s * (2.0 * s - 1.0);
                let d0 = -3.0 + 4.0 * s;
                let dm = 4.0 - 8.0 * s;
                let d1 = 4.0 * s - 1.0;
                let x = add3(add3(scale3(pu, n0), scale3(m, nm)), scale3(pv, n1));
                let dx = add3(add3(scale3(pu, d0), scale3(m, dm)), scale3(pv, d1));
                (x, dx)
            }
        };
        let hs = src.eval(x);
        sum += gw * dt * dot3(hs, dx_ds);
    }
    sum
}

/// Build connected components and auto-ground unpinned components so Laplacian systems remain SPD.
fn build_free_map(
    n_nodes: usize,
    elems: &[Vec<u32>],
    dirichlet: &[ScalarDirichletBc],
    ground_unpinned: bool,
) -> Result<(Vec<Option<usize>>, Vec<bool>, Vec<f64>, usize), String> {
    let mut is_dir = vec![false; n_nodes];
    let mut dir_val = vec![0.0; n_nodes];
    for bc in dirichlet {
        let idx = bc.node as usize;
        if idx >= n_nodes {
            return Err(format!("Dirichlet node {idx} out of bounds (n_nodes = {n_nodes})"));
        }
        is_dir[idx] = true;
        dir_val[idx] = bc.value;
    }

    if ground_unpinned {
        let mut parent: Vec<usize> = (0..n_nodes).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let mut active = vec![false; n_nodes];
        for e in elems {
            let r0 = find(&mut parent, e[0] as usize);
            active[e[0] as usize] = true;
            for &nd in &e[1..] {
                let u = nd as usize;
                active[u] = true;
                let ru = find(&mut parent, u);
                if ru != r0 {
                    parent[ru] = r0;
                }
            }
        }
        let mut comp_has_dir: HashMap<usize, bool> = HashMap::new();
        let mut comp_rep: HashMap<usize, usize> = HashMap::new();
        for i in 0..n_nodes {
            if !active[i] {
                is_dir[i] = true; // unused isolated node
                continue;
            }
            let r = find(&mut parent, i);
            comp_rep.entry(r).or_insert(i);
            let entry = comp_has_dir.entry(r).or_insert(false);
            if is_dir[i] {
                *entry = true;
            }
        }
        for (r, has_d) in comp_has_dir {
            if !has_d {
                let pin = comp_rep[&r];
                is_dir[pin] = true;
                dir_val[pin] = 0.0;
            }
        }
    }

    let mut free_map = vec![None; n_nodes];
    let mut n_free = 0usize;
    for i in 0..n_nodes {
        if !is_dir[i] {
            free_map[i] = Some(n_free);
            n_free += 1;
        }
    }
    Ok((free_map, is_dir, dir_val, n_free))
}

/// Assemble Neumann boundary load vector $\int_{\Gamma_N} (\mathbf{B}\cdot\mathbf{n}_{\text{out}}) N_i\, d\Gamma$.
fn assemble_neumann_loads(mesh: &Mesh, faces: &[ScalarNeumannFace], is_tet10: bool) -> Result<Vec<f64>, String> {
    let mut load = vec![0.0; mesh.nodes.len()];
    for nf in faces {
        if nf.bn_out == 0.0 {
            continue;
        }
        if nf.nodes.len() < 3 {
            return Err("Neumann face must have at least 3 corner nodes".into());
        }
        let c = [nf.nodes[0] as usize, nf.nodes[1] as usize, nf.nodes[2] as usize];
        let p = [mesh.nodes[c[0]], mesh.nodes[c[1]], mesh.nodes[c[2]]];
        if !is_tet10 || nf.nodes.len() < 6 {
            let area = 0.5 * norm3(cross3(sub3(p[1], p[0]), sub3(p[2], p[0])));
            let w = nf.bn_out * area / 3.0;
            for &nd in &c {
                load[nd] += w;
            }
        } else {
            // Order the 3 mid-edge nodes to match edges (0-1, 1-2, 2-0) geometrically
            // because Mesh::finalize() pushes mid-edge nodes in Tet10 global mid-edge order.
            let mid_targets =
                [scale3(add3(p[0], p[1]), 0.5), scale3(add3(p[1], p[2]), 0.5), scale3(add3(p[2], p[0]), 0.5)];
            let candidates = [nf.nodes[3] as usize, nf.nodes[4] as usize, nf.nodes[5] as usize];
            let mut m = [0usize; 3];
            let mut used = [false; 3];
            for (ei, target) in mid_targets.iter().enumerate() {
                let mut best_k = 0;
                let mut best_d = f64::INFINITY;
                for (k, &cid) in candidates.iter().enumerate() {
                    if used[k] {
                        continue;
                    }
                    let d = norm3(sub3(mesh.nodes[cid], *target));
                    if d < best_d {
                        best_d = d;
                        best_k = k;
                    }
                }
                used[best_k] = true;
                m[ei] = candidates[best_k];
            }
            let f_nodes = [c[0], c[1], c[2], m[0], m[1], m[2]];
            let fx: [[f64; 3]; 6] = std::array::from_fn(|i| mesh.nodes[f_nodes[i]]);
            for (&[l0, l1, l2], &qw) in TRI6_QUAD_PTS.iter().zip(TRI6_QUAD_WTS.iter()) {
                let n6 = [
                    l0 * (2.0 * l0 - 1.0),
                    l1 * (2.0 * l1 - 1.0),
                    l2 * (2.0 * l2 - 1.0),
                    4.0 * l0 * l1,
                    4.0 * l1 * l2,
                    4.0 * l2 * l0,
                ];
                // Partial derivatives w.r.t. (l1, l2) with l0 = 1 - l1 - l2:
                let dn_dl1 = [-(4.0 * l0 - 1.0), 4.0 * l1 - 1.0, 0.0, 4.0 * (l0 - l1), 4.0 * l2, -4.0 * l2];
                let dn_dl2 = [-(4.0 * l0 - 1.0), 0.0, 4.0 * l2 - 1.0, -4.0 * l1, 4.0 * l1, 4.0 * (l0 - l2)];
                let mut t1 = [0.0; 3];
                let mut t2 = [0.0; 3];
                for i in 0..6 {
                    for d in 0..3 {
                        t1[d] += fx[i][d] * dn_dl1[i];
                        t2[d] += fx[i][d] * dn_dl2[i];
                    }
                }
                let jac_area = norm3(cross3(t1, t2)); // 2 * tri_area on straight face
                let da = 0.5 * qw * jac_area;
                for i in 0..6 {
                    load[f_nodes[i]] += nf.bn_out * da * n6[i];
                }
            }
        }
    }
    Ok(load)
}

/// Compute interface scalar jump $\psi$ on $\Gamma_{mr}$ for `TwoPotential` mode.
fn compute_two_potential_jump(
    mesh: &Mesh,
    is_total_elem: &[bool],
    src: Option<&BiotSavartField>,
    is_tet10: bool,
    loop_tol: f64,
) -> Result<(HashMap<usize, f64>, f64), String> {
    let mut face_map: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    let faces = ElemShape::Tet4.faces();
    for (ei, e) in mesh.elems.iter().enumerate() {
        for f in faces {
            let mut key = [e[f[0]], e[f[1]], e[f[2]]];
            key.sort_unstable();
            face_map.entry(key).or_default().push(ei);
        }
    }

    // Collect unique interface edges (u < v) together with optional Tet10 mid-edge node.
    let mut iface_edges: HashMap<(u32, u32), Option<u32>> = HashMap::new();
    let mut iface_nodes_set: HashSet<usize> = HashSet::new();
    for (tri, list) in &face_map {
        if list.len() == 2 && is_total_elem[list[0]] != is_total_elem[list[1]] {
            let e_ref = &mesh.elems[list[0]];
            for &(a, b) in &[(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                let key = (a.min(b), a.max(b));
                iface_nodes_set.insert(key.0 as usize);
                iface_nodes_set.insert(key.1 as usize);
                iface_edges.entry(key).or_insert_with(|| {
                    if is_tet10 && e_ref.len() >= 10 {
                        for (mi, &[m0, m1]) in TET10_MIDS.iter().enumerate() {
                            let ca = e_ref[m0];
                            let cb = e_ref[m1];
                            if (ca.min(cb), ca.max(cb)) == key {
                                let mid = e_ref[4 + mi];
                                iface_nodes_set.insert(mid as usize);
                                return Some(mid);
                            }
                        }
                    }
                    None
                });
            }
        }
    }

    if iface_edges.is_empty() {
        return Ok((HashMap::new(), 0.0));
    }

    let Some(field) = src else {
        // Zero source field -> zero jump everywhere on interface.
        let psi = iface_nodes_set.into_iter().map(|k| (k, 0.0)).collect();
        return Ok((psi, 0.0));
    };

    let mut adj: HashMap<u32, Vec<(u32, Option<u32>)>> = HashMap::new();
    for (&(u, v), &mid) in &iface_edges {
        adj.entry(u).or_default().push((v, mid));
        adj.entry(v).or_default().push((u, mid));
    }

    let mut psi: HashMap<usize, f64> = HashMap::with_capacity(iface_nodes_set.len());
    let mut corners: Vec<u32> = adj.keys().copied().collect();
    corners.sort_unstable();

    let mut max_abs_jump = 0.0f64;
    for &start in &corners {
        if psi.contains_key(&(start as usize)) {
            continue;
        }
        psi.insert(start as usize, 0.0);
        let mut q = VecDeque::new();
        q.push_back(start);
        while let Some(u) = q.pop_front() {
            let psi_u = psi[&(u as usize)];
            if let Some(nbs) = adj.get(&u) {
                for &(v, mid) in nbs {
                    let pu = mesh.nodes[u as usize];
                    let pv = mesh.nodes[v as usize];
                    let pm = mid.map(|m| mesh.nodes[m as usize]);
                    if let Some(m) = mid
                        && !psi.contains_key(&(m as usize))
                    {
                        let dm = integrate_hs_edge(pu, pv, pm, 0.0, 0.5, field);
                        psi.insert(m as usize, psi_u + dm);
                    }
                    if !psi.contains_key(&(v as usize)) {
                        let dv = integrate_hs_edge(pu, pv, pm, 0.0, 1.0, field);
                        max_abs_jump = max_abs_jump.max(dv.abs());
                        psi.insert(v as usize, psi_u + dv);
                        q.push_back(v);
                    }
                }
            }
        }
    }

    let mut max_loop_res = 0.0f64;
    for (&(u, v), &mid) in &iface_edges {
        let pu = mesh.nodes[u as usize];
        let pv = mesh.nodes[v as usize];
        let pm = mid.map(|m| mesh.nodes[m as usize]);
        let dv = integrate_hs_edge(pu, pv, pm, 0.0, 1.0, field);
        let diff = (psi[&(v as usize)] - psi[&(u as usize)] - dv).abs();
        max_loop_res = max_loop_res.max(diff);
        if let Some(m) = mid {
            let dm = integrate_hs_edge(pu, pv, pm, 0.0, 0.5, field);
            max_loop_res = max_loop_res.max((psi[&(m as usize)] - psi[&(u as usize)] - dm).abs());
        }
    }

    if loop_tol > 0.0 && max_abs_jump > 1e-12 && max_loop_res > loop_tol * max_abs_jump {
        return Err(format!(
            "TwoPotential interface loop integral does not vanish (residual {max_loop_res:.3e} A vs jump scale {max_abs_jump:.3e} A): \
             a total-potential region likely encloses a source coil current; use ReducedPhiR or fem3d_edge"
        ));
    }

    Ok((psi, max_loop_res))
}

#[inline]
fn mix_scalar_u64(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(27)
}

struct ScalarLinearBasis {
    phi_pm: Vec<f64>,
    phi_unit: Vec<Vec<f64>>,
}

struct ScalarWindingCache {
    prep_key: u64,
    unit_sources: Vec<Option<BiotSavartField>>,
    /// Per-winding `H_s` at each element's Gauss points for unit current (`I_w = 1 A`).
    hs_unit: Vec<Vec<Vec<[f64; 3]>>>,
    /// Per-winding two-potential interface jump maps and element tables (when `TwoPotential` is
    /// active and every individual unit winding satisfies loop-closure).
    psi_valid: bool,
    psi_unit_map: Vec<HashMap<usize, f64>>,
    psi_unit_elem: Vec<Vec<Vec<f64>>>,
    loop_res_unit: Vec<f64>,
    /// Pre-solved linear unit-current superposition potentials (`phi_pm` + one `phi_unit[w]` per
    /// winding) for $O(N)$ evaluation on subsequent steps when all materials are linear.
    linear_basis: Option<ScalarLinearBasis>,
}

/// Reusable per-domain cache for repeated 3D scalar-potential magnetostatic solves across steps:
/// caches `Tet4`/`Tet10` element shape gradients & volumes, Gauss coordinates, free-DOF mapping,
/// CSC pattern, symbolic/numeric Cholesky/LU factor, warm-start potential, per-winding unit
/// Biot–Savart fields, and (for linear iron) unit-current superposition potentials.
#[derive(Default)]
pub struct ScalarStaticCache {
    prep_key: u64,
    is_tet10: bool,
    n_nodes: usize,
    n_elems: usize,
    n_en: usize,
    total_qps: usize,
    need_hs: bool,
    elems_cache: Vec<ElemCache>,
    is_total_elem: Vec<bool>,
    q_pts_coords: Vec<[f64; 3]>,
    free_map: Vec<Option<usize>>,
    dir_val: Vec<f64>,
    n_free: usize,
    all_linear: bool,
    has_pm_or_nonzero_dir: bool,
    sparse_cache: SparseRealCache,
    last_phi: Vec<f64>,
    winding_cache: Option<ScalarWindingCache>,
}

impl ScalarStaticCache {
    pub fn invalidate(&mut self) {
        self.prep_key = 0;
        self.elems_cache.clear();
        self.is_total_elem.clear();
        self.q_pts_coords.clear();
        self.free_map.clear();
        self.dir_val.clear();
        self.n_free = 0;
        self.all_linear = false;
        self.has_pm_or_nonzero_dir = false;
        self.sparse_cache.invalidate();
        self.last_phi.clear();
        self.winding_cache = None;
    }

    fn compute_prep_key(mesh: &Mesh, materials: &[MagMaterial], cfg: &ScalarSolveConfig<'_>) -> u64 {
        let mut h = mix_scalar_u64(mesh.nodes.len() as u64, mesh.elems.len() as u64);
        h = mix_scalar_u64(h, mesh.nodes.as_ptr() as usize as u64);
        h = mix_scalar_u64(h, mesh.elems.as_ptr() as usize as u64);
        let ftag = match cfg.formulation {
            ScalarFormulation::TotalPhiM => 0u64,
            ScalarFormulation::ReducedPhiR => 1u64,
            ScalarFormulation::TwoPotential => 2u64,
        };
        h = mix_scalar_u64(h, ftag);
        h = mix_scalar_u64(h, cfg.ground_unpinned_components as u64);
        h = mix_scalar_u64(h, cfg.two_potential_loop_tol.to_bits());
        h = mix_scalar_u64(h, cfg.regions.len() as u64);
        for spec in cfg.regions {
            h = mix_scalar_u64(h, spec.material_idx as u64);
            h = mix_scalar_u64(h, spec.temp_c.to_bits());
            h = mix_scalar_u64(h, spec.use_total_potential as u64);
            for v in spec.pm_dir {
                h = mix_scalar_u64(h, v.to_bits());
            }
        }
        h = mix_scalar_u64(h, materials.len() as u64);
        for mat in materials {
            h = mix_scalar_u64(h, mat.bh.is_linear() as u64);
            h = mix_scalar_u64(h, mat.bh.eval_mu_dmu(0.0).0.to_bits());
            h = mix_scalar_u64(h, mat.k_stack.to_bits());
            h = mix_scalar_u64(h, mat.pm.is_some() as u64);
        }
        h = mix_scalar_u64(h, cfg.dirichlet.len() as u64);
        for bc in cfg.dirichlet {
            h = mix_scalar_u64(h, bc.node as u64);
            h = mix_scalar_u64(h, bc.value.to_bits());
        }
        h
    }

    fn ensure_prepared(
        &mut self,
        mesh: &Mesh,
        materials: &[MagMaterial],
        cfg: &ScalarSolveConfig<'_>,
    ) -> Result<u64, String> {
        let is_tet10 = match mesh.shape {
            ElemShape::Tet4 => false,
            ElemShape::Tet10 => true,
            other => {
                return Err(format!("fem3d_scalar supports Tet4 and Tet10 meshes, got {other:?}"));
            }
        };
        if mesh.elems.is_empty() || mesh.nodes.is_empty() {
            return Err("empty mesh passed to solve_scalar_3d".into());
        }
        if materials.is_empty() {
            return Err("materials slice must not be empty".into());
        }

        let key = Self::compute_prep_key(mesh, materials, cfg);
        let n_nodes = mesh.nodes.len();
        let n_elems = mesh.elems.len();
        if cfg.pm_dir_fn.is_none()
            && self.prep_key == key
            && self.n_nodes == n_nodes
            && self.n_elems == n_elems
            && !self.elems_cache.is_empty()
        {
            return Ok(key);
        }

        let n_en = if is_tet10 { 10 } else { 4 };
        let n_qp = if is_tet10 { 14 } else { 4 };
        let mut elems_cache = Vec::with_capacity(n_elems);
        let mut is_total_elem = vec![false; n_elems];
        let mut total_qps = 0usize;
        let mut q_pts_coords: Vec<[f64; 3]> = Vec::new();
        let mut need_hs = false;

        for ei in 0..n_elems {
            let e = &mesh.elems[ei];
            if e.len() < n_en {
                return Err(format!("element {ei} has {} nodes, expected {n_en}", e.len()));
            }
            let reg = mesh.elem_region_of(ei);
            let spec = cfg.regions.get(reg as usize).or_else(|| cfg.regions.first()).copied().unwrap_or_default();
            if spec.material_idx >= materials.len() {
                return Err(format!(
                    "region {reg} references material index {} out of {}",
                    spec.material_idx,
                    materials.len()
                ));
            }
            let mat = &materials[spec.material_idx];
            let use_total = match cfg.formulation {
                ScalarFormulation::TotalPhiM => true,
                ScalarFormulation::ReducedPhiR => false,
                ScalarFormulation::TwoPotential => spec.use_total_potential,
            };
            is_total_elem[ei] = use_total;
            if !use_total {
                need_hs = true;
            }

            let enodes: Vec<usize> = e[..n_en].iter().map(|&k| k as usize).collect();
            let mut centroid = [0.0; 3];
            for &ni in &enodes[..4] {
                centroid = add3(centroid, mesh.nodes[ni]);
            }
            centroid = scale3(centroid, 0.25);

            let br_vec = if let Some(pm) = &mat.pm {
                let br_mag = pm.br(spec.temp_c);
                let raw_dir = if let Some(f) = cfg.pm_dir_fn { f(reg, centroid) } else { spec.pm_dir };
                scale3(unit_or_zero3(raw_dir), br_mag)
            } else {
                [0.0; 3]
            };

            let mut q_g = Vec::with_capacity(n_qp);
            let mut q_dv = Vec::with_capacity(n_qp);
            let mut vol = 0.0;

            if !is_tet10 {
                let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[enodes[k]]);
                let (g4, v) = tet4_grad_vol(xe)?;
                vol = v;
                for (&lam, &w) in QUAD4_PTS.iter().zip(QUAD4_WTS.iter()) {
                    let mut xq = [0.0; 3];
                    for k in 0..4 {
                        xq = add3(xq, scale3(xe[k], lam[k]));
                    }
                    q_g.push(g4.to_vec());
                    q_dv.push(w * v);
                    if !use_total {
                        q_pts_coords.push(xq);
                    }
                }
            } else {
                let xe: [[f64; 3]; 10] = std::array::from_fn(|k| mesh.nodes[enodes[k]]);
                for (&lam, &w) in QUAD14_PTS.iter().zip(QUAD14_WTS.iter()) {
                    let (_n10, g10, xq, det_j) = tet10_physical(&xe, lam)?;
                    let dv = (w / 6.0) * det_j;
                    vol += dv;
                    q_g.push(g10.to_vec());
                    q_dv.push(dv);
                    if !use_total {
                        q_pts_coords.push(xq);
                    }
                }
            }
            total_qps += n_qp;
            elems_cache.push(ElemCache {
                nodes: enodes,
                n_pts: n_qp,
                q_g,
                q_dv,
                vol,
                mat_idx: spec.material_idx,
                br_vec,
                use_total,
            });
        }

        let (free_map, _is_dir, dir_val, n_free) =
            build_free_map(n_nodes, &mesh.elems, cfg.dirichlet, cfg.ground_unpinned_components)?;
        let all_linear = elems_cache.iter().all(|ec| materials[ec.mat_idx].bh.is_linear());
        let has_pm = elems_cache.iter().any(|ec| dot3(ec.br_vec, ec.br_vec) > 0.0);
        let has_dir = dir_val.iter().any(|&v| v != 0.0);

        self.prep_key = key;
        self.is_tet10 = is_tet10;
        self.n_nodes = n_nodes;
        self.n_elems = n_elems;
        self.n_en = n_en;
        self.total_qps = total_qps;
        self.need_hs = need_hs;
        self.elems_cache = elems_cache;
        self.is_total_elem = is_total_elem;
        self.q_pts_coords = q_pts_coords;
        self.free_map = free_map;
        self.dir_val = dir_val;
        self.n_free = n_free;
        self.all_linear = all_linear;
        self.has_pm_or_nonzero_dir = has_pm || has_dir;
        self.sparse_cache.invalidate();
        self.last_phi.clear();
        self.winding_cache = None;
        Ok(key)
    }
}

fn eval_hs_for_source(
    elems_cache: &[ElemCache],
    q_pts_coords: &[[f64; 3]],
    need_hs: bool,
    src: Option<&BiotSavartField>,
) -> Vec<Vec<[f64; 3]>> {
    let mut hs_per_elem: Vec<Vec<[f64; 3]>> = Vec::with_capacity(elems_cache.len());
    if need_hs && let Some(s) = src {
        let hs_flat = s.eval_batch(q_pts_coords);
        let mut cursor = 0usize;
        for ec in elems_cache {
            if ec.use_total {
                hs_per_elem.push(vec![[0.0; 3]; ec.n_pts]);
            } else {
                hs_per_elem.push(hs_flat[cursor..cursor + ec.n_pts].to_vec());
                cursor += ec.n_pts;
            }
        }
    } else {
        for ec in elems_cache {
            hs_per_elem.push(vec![[0.0; 3]; ec.n_pts]);
        }
    }
    hs_per_elem
}

fn build_elem_psi_table(elems_cache: &[ElemCache], psi_map: &HashMap<usize, f64>) -> Vec<Vec<f64>> {
    elems_cache
        .iter()
        .map(|ec| {
            if ec.use_total && !psi_map.is_empty() {
                ec.nodes.iter().map(|ni| psi_map.get(ni).copied().unwrap_or(0.0)).collect()
            } else {
                vec![0.0; ec.nodes.len()]
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn postprocess_scalar_3d(
    elems_cache: &[ElemCache],
    materials: &[MagMaterial],
    n_nodes: usize,
    phi: Vec<f64>,
    hs_per_elem: &[Vec<[f64; 3]>],
    elem_psi: &[Vec<f64>],
    psi_map: HashMap<usize, f64>,
    iters_done: usize,
    final_res_norm: f64,
    loop_res: f64,
) -> ScalarResult {
    let n_elems = elems_cache.len();
    let mut elem_h = Vec::with_capacity(n_elems);
    let mut elem_b = Vec::with_capacity(n_elems);
    let mut node_h_acc = vec![[0.0; 3]; n_nodes];
    let mut node_b_acc = vec![[0.0; 3]; n_nodes];
    let mut node_vol = vec![0.0; n_nodes];
    let mut energy = 0.0;
    let mut coenergy = 0.0;
    let mut max_b = 0.0f64;

    for (ei, ec) in elems_cache.iter().enumerate() {
        let mat = &materials[ec.mat_idx];
        let m = ec.nodes.len();
        let pe: Vec<f64> = ec.nodes.iter().enumerate().map(|(a, &ni)| phi[ni] - elem_psi[ei][a]).collect();
        let mut h_avg = [0.0; 3];
        let mut b_avg = [0.0; 3];
        let ks = mat.k_stack.clamp(1e-6, 1.0);
        for qp in 0..ec.n_pts {
            let g = &ec.q_g[qp];
            let dv = ec.q_dv[qp];
            let mut grad_p = [0.0; 3];
            for a in 0..m {
                for d in 0..3 {
                    grad_p[d] += pe[a] * g[a][d];
                }
            }
            let h_vec = sub3(hs_per_elem[ei][qp], grad_p);
            let h2 = dot3(h_vec, h_vec);
            let h_mag = h2.sqrt();
            let (mu_eff, _, mu_raw, co_eff) = eval_mat_mu(mat, h2);
            let b_vec = add3(scale3(h_vec, mu_eff), ec.br_vec);
            let w_bh = if ks >= 1.0 - 1e-12 {
                mat.bh.energy_density(mu_raw * h_mag)
            } else {
                ks * mat.bh.energy_density(mu_raw * h_mag) + 0.5 * (1.0 - ks) * MU0 * h2
            };
            energy += dv * w_bh;
            coenergy += dv * (co_eff + dot3(ec.br_vec, h_vec));
            h_avg = add3(h_avg, scale3(h_vec, dv / ec.vol));
            b_avg = add3(b_avg, scale3(b_vec, dv / ec.vol));
            max_b = max_b.max(norm3(b_vec));
        }
        elem_h.push(h_avg);
        elem_b.push(b_avg);
        let w_node = ec.vol / (m as f64);
        for &ni in &ec.nodes {
            node_h_acc[ni] = add3(node_h_acc[ni], scale3(h_avg, w_node));
            node_b_acc[ni] = add3(node_b_acc[ni], scale3(b_avg, w_node));
            node_vol[ni] += w_node;
        }
    }

    let node_h: Vec<[f64; 3]> = (0..n_nodes)
        .map(|i| if node_vol[i] > 0.0 { scale3(node_h_acc[i], 1.0 / node_vol[i]) } else { [0.0; 3] })
        .collect();
    let node_b: Vec<[f64; 3]> = (0..n_nodes)
        .map(|i| if node_vol[i] > 0.0 { scale3(node_b_acc[i], 1.0 / node_vol[i]) } else { [0.0; 3] })
        .collect();

    let mut interface_psi: Vec<(u32, f64)> = psi_map.into_iter().map(|(k, v)| (k as u32, v)).collect();
    interface_psi.sort_unstable_by_key(|a| a.0);

    ScalarResult {
        phi,
        interface_psi,
        elem_h,
        elem_b,
        node_h,
        node_b,
        energy,
        coenergy,
        max_b,
        newton_iters: iters_done,
        residual_norm: final_res_norm,
        interface_loop_residual: loop_res,
    }
}

/// Core cached Newton/linear solve using prepared element caches and sparse factorization cache.
#[allow(clippy::too_many_arguments)]
fn solve_scalar_3d_core(
    prep_key: u64,
    elems_cache: &[ElemCache],
    materials: &[MagMaterial],
    free_map: &[Option<usize>],
    dir_val: &[f64],
    n_nodes: usize,
    n_en: usize,
    n_free: usize,
    all_linear: bool,
    hs_per_elem: &[Vec<[f64; 3]>],
    elem_psi: &[Vec<f64>],
    neumann_load: &[f64],
    cfg: &ScalarSolveConfig<'_>,
    sparse_cache: &mut SparseRealCache,
    last_phi: &mut Vec<f64>,
    use_warm_start: bool,
    include_br: bool,
) -> Result<(Vec<f64>, usize, f64), String> {
    let n_elems = elems_cache.len();
    let mut phi = dir_val.to_vec();
    let mut warm_started = false;
    if use_warm_start && !all_linear && last_phi.len() == n_nodes {
        phi.copy_from_slice(last_phi);
        for (i, fi) in free_map.iter().enumerate() {
            if fi.is_none() {
                phi[i] = dir_val[i];
            }
        }
        warm_started = true;
    }

    let assemble = |phi_cur: &[f64], with_tangent: bool| -> (Vec<f64>, f64, Vec<(usize, usize, f64)>) {
        let mut r_free = vec![0.0; n_free];
        for (i, fi) in free_map.iter().enumerate() {
            if let Some(d) = *fi {
                r_free[d] += neumann_load[i];
            }
        }
        struct ElemOut {
            re: Vec<f64>,
            ke: Vec<f64>,
            pi_e: f64,
        }
        let eval_elem = |ei: usize| -> ElemOut {
            let ec = &elems_cache[ei];
            let mat = &materials[ec.mat_idx];
            let br_vec = if include_br { ec.br_vec } else { [0.0; 3] };
            let m = ec.nodes.len();
            let mut pe = vec![0.0; m];
            for (a, &ni) in ec.nodes.iter().enumerate() {
                pe[a] = phi_cur[ni] - elem_psi[ei][a];
            }
            let mut re = vec![0.0; m];
            let mut ke = if with_tangent { vec![0.0; m * m] } else { Vec::new() };
            let mut pi_e = 0.0;
            for qp in 0..ec.n_pts {
                let g = &ec.q_g[qp];
                let dv = ec.q_dv[qp];
                let mut grad_p = [0.0; 3];
                for a in 0..m {
                    for d in 0..3 {
                        grad_p[d] += pe[a] * g[a][d];
                    }
                }
                let hs = hs_per_elem[ei][qp];
                let h_vec = sub3(hs, grad_p);
                let h2 = dot3(h_vec, h_vec);
                let (mu, dmu, _, co) = eval_mat_mu(mat, h2);
                pi_e += dv * (co + dot3(br_vec, h_vec));
                let flux = sub3(scale3(h_vec, -mu), br_vec);
                for a in 0..m {
                    re[a] += dv * dot3(flux, g[a]);
                }
                if with_tangent {
                    let d_b_dh = mu + 2.0 * h2 * dmu;
                    let dmu_eff = if d_b_dh < 0.1 * MU0 { (0.1 * MU0 - mu) / (2.0 * h2.max(1e-30)) } else { dmu };
                    let dt = [
                        [
                            mu + 2.0 * dmu_eff * h_vec[0] * h_vec[0],
                            2.0 * dmu_eff * h_vec[0] * h_vec[1],
                            2.0 * dmu_eff * h_vec[0] * h_vec[2],
                        ],
                        [
                            2.0 * dmu_eff * h_vec[1] * h_vec[0],
                            mu + 2.0 * dmu_eff * h_vec[1] * h_vec[1],
                            2.0 * dmu_eff * h_vec[1] * h_vec[2],
                        ],
                        [
                            2.0 * dmu_eff * h_vec[2] * h_vec[0],
                            2.0 * dmu_eff * h_vec[2] * h_vec[1],
                            mu + 2.0 * dmu_eff * h_vec[2] * h_vec[2],
                        ],
                    ];
                    for a in 0..m {
                        let ga = g[a];
                        let dga = [
                            dt[0][0] * ga[0] + dt[0][1] * ga[1] + dt[0][2] * ga[2],
                            dt[1][0] * ga[0] + dt[1][1] * ga[1] + dt[1][2] * ga[2],
                            dt[2][0] * ga[0] + dt[2][1] * ga[1] + dt[2][2] * ga[2],
                        ];
                        for b in a..m {
                            let val = dv * dot3(dga, g[b]);
                            ke[a * m + b] += val;
                            if a != b {
                                ke[b * m + a] += val;
                            }
                        }
                    }
                }
            }
            ElemOut { re, ke, pi_e }
        };

        let outs: Vec<ElemOut> = if n_elems >= 256 {
            crate::run::run_with_budget(|| (0..n_elems).into_par_iter().map(eval_elem).collect())
        } else {
            (0..n_elems).map(eval_elem).collect()
        };

        let mut pi_val = 0.0;
        for (i, fi) in free_map.iter().enumerate() {
            if fi.is_some() {
                pi_val += neumann_load[i] * phi_cur[i];
            }
        }
        let mut trips = if with_tangent { Vec::with_capacity(n_elems * n_en * n_en) } else { Vec::new() };
        for (ei, out) in outs.iter().enumerate() {
            pi_val += out.pi_e;
            let ec = &elems_cache[ei];
            let m = ec.nodes.len();
            for (a, &ni) in ec.nodes.iter().enumerate() {
                if let Some(di) = free_map[ni] {
                    r_free[di] += out.re[a];
                    if with_tangent {
                        for (b, &nj) in ec.nodes.iter().enumerate() {
                            if let Some(dj) = free_map[nj] {
                                trips.push((di, dj, out.ke[a * m + b]));
                            }
                        }
                    }
                }
            }
        }
        (r_free, pi_val, trips)
    };

    let mut r0_norm = 0.0;
    let mut final_res_norm = 0.0;
    let mut iters_done = 0usize;

    if n_free > 0 {
        // Linear direct-solver fast path: factor once, reuse numeric factor for O(nnz(L)) backsolve.
        if all_linear && n_free < AMG_MIN_FREE {
            let (r_free, _, _) = assemble(&phi, false);
            let r_norm = r_free.iter().map(|v| v * v).sum::<f64>().sqrt();
            r0_norm = r_norm.max(1e-30);
            if r_norm <= cfg.rel_tol * r0_norm + cfg.abs_tol {
                final_res_norm = r_norm;
                return Ok((phi, 0, final_res_norm));
            }
            let neg_r: Vec<f64> = r_free.iter().map(|v| -v).collect();
            let sol = if let Some(s) = sparse_cache.solve_cached_numeric_only(n_free, prep_key, prep_key, &neg_r) {
                s
            } else {
                let (_, _, trips) = assemble(&phi, true);
                sparse_cache.solve_and_cache(n_free, prep_key, &trips, &neg_r, true, prep_key)?
            };
            for (ni, fi) in free_map.iter().enumerate() {
                if let Some(d) = *fi {
                    phi[ni] += sol[d];
                }
            }
            let (r_check, _, _) = assemble(&phi, false);
            final_res_norm = r_check.iter().map(|v| v * v).sum::<f64>().sqrt();
            iters_done = 1;
            return Ok((phi, iters_done, final_res_norm));
        }

        // General / nonlinear Newton-Raphson with lazy tangent on it == 0, post-line-search
        // residual reuse, and chord-Newton factor reuse when contraction stays rapid (< 0.3).
        let (mut r_free, mut pi_cur, _) = assemble(&phi, false);
        let mut r_norm = r_free.iter().map(|v| v * v).sum::<f64>().sqrt();
        r0_norm = r_norm.max(1e-30);
        final_res_norm = r_norm;
        let mut chord_ok = warm_started;
        let mut chord_streak = 0usize;

        for it in 0..cfg.max_newton_iters.max(1) {
            let tol = cfg.rel_tol * r0_norm + cfg.abs_tol;
            if r_norm <= tol {
                iters_done = it;
                break;
            }
            let neg_r: Vec<f64> = r_free.iter().map(|v| -v).collect();

            // Attempt modified (chord) Newton step with cached numeric factor when allowed.
            let mut accepted_chord = false;
            if n_free < AMG_MIN_FREE
                && chord_ok
                && chord_streak < 8
                && let Some(sol) = sparse_cache.solve_cached_numeric_only(n_free, prep_key, prep_key, &neg_r)
            {
                let mut slope = 0.0;
                let mut dnorm2 = 0.0;
                let mut phi_try = phi.clone();
                for (ni, fi) in free_map.iter().enumerate() {
                    if let Some(d) = *fi {
                        let v = sol[d];
                        phi_try[ni] += v;
                        slope += r_free[d] * v;
                        dnorm2 += v * v;
                    }
                }
                if slope < 0.0 {
                    let (r_t, pi_t, _) = assemble(&phi_try, false);
                    let r_t_norm = r_t.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if r_t_norm <= 0.3 * r_norm || r_t_norm <= tol {
                        let phi_norm = phi.iter().map(|v| v * v).sum::<f64>().sqrt();
                        phi = phi_try;
                        r_free = r_t;
                        pi_cur = pi_t;
                        r_norm = r_t_norm;
                        final_res_norm = r_t_norm;
                        iters_done = it + 1;
                        chord_streak += 1;
                        accepted_chord = true;
                        if dnorm2.sqrt() <= cfg.rel_tol * (phi_norm + 1e-15) || r_norm <= tol {
                            break;
                        }
                    }
                }
            }
            if accepted_chord {
                continue;
            }

            // Full tangent assembly + solve.
            let (_, _, trips) = assemble(&phi, true);
            let sol_vec = if n_free >= AMG_MIN_FREE {
                let t_faer: Vec<Triplet<usize, usize, f64>> =
                    trips.iter().map(|&(i, j, v)| Triplet::new(i, j, v)).collect();
                let k_mat = SparseColMat::<usize, f64>::try_new_from_triplets(n_free, n_free, &t_faer)
                    .map_err(|e| format!("3D scalar tangent sparse assembly failed: {e:?}"))?;
                let a = crate::pde::CsrMatrix::<f64>::from_faer(&k_mat);
                let mut x = vec![0.0; n_free];
                let ls = crate::pde::LinearSolverConfig::default().with_tolerance(1e-10, 500);
                let st = crate::pde::linsolve::solve(&a, &neg_r, &mut x, &ls)?;
                if !st.converged {
                    return Err(format!("scalar potential CG+AMG: {:?} after {} iterations", st.reason, st.iterations));
                }
                x
            } else {
                sparse_cache.solve_and_cache(n_free, prep_key, &trips, &neg_r, true, prep_key)?
            };

            let mut dphi_full = vec![0.0; n_nodes];
            let mut slope = 0.0;
            let mut dnorm2 = 0.0;
            for (ni, fi) in free_map.iter().enumerate() {
                if let Some(d) = *fi {
                    let v = sol_vec[d];
                    dphi_full[ni] = v;
                    slope += r_free[d] * v;
                    dnorm2 += v * v;
                }
            }
            let phi_norm = phi.iter().map(|v| v * v).sum::<f64>().sqrt();
            let dnorm = dnorm2.sqrt();

            // Armijo backtracking on co-energy functional Pi(phi).
            let mut alpha = 1.0;
            let mut phi_next = phi.clone();
            let mut next_r = Vec::new();
            let mut next_pi = pi_cur;
            let mut next_r_norm = r_norm;
            let mut have_next_r = false;
            let near_plateau = slope.abs() <= 1e-13 * (pi_cur.abs() + 1e-30);
            if !near_plateau {
                for _ in 0..16 {
                    for i in 0..n_nodes {
                        phi_next[i] = phi[i] + alpha * dphi_full[i];
                    }
                    let (r_t, pi_t, _) = assemble(&phi_next, false);
                    let r_t_norm = r_t.iter().map(|v| v * v).sum::<f64>().sqrt();
                    next_r = r_t;
                    next_pi = pi_t;
                    next_r_norm = r_t_norm;
                    have_next_r = true;
                    if pi_t <= pi_cur + 1e-4 * alpha * slope || (alpha == 1.0 && r_t_norm <= 0.5 * r_norm) {
                        break;
                    }
                    alpha *= 0.5;
                }
            } else {
                for i in 0..n_nodes {
                    phi_next[i] = phi[i] + dphi_full[i];
                }
            }
            let prev_r_norm = r_norm;
            phi = phi_next;
            iters_done = it + 1;
            if have_next_r {
                r_free = next_r;
                pi_cur = next_pi;
                r_norm = next_r_norm;
            } else {
                let (r_t, pi_t, _) = assemble(&phi, false);
                r_norm = r_t.iter().map(|v| v * v).sum::<f64>().sqrt();
                r_free = r_t;
                pi_cur = pi_t;
            }
            final_res_norm = r_norm;
            chord_streak = 0;
            chord_ok = n_free < AMG_MIN_FREE && alpha == 1.0 && r_norm <= 0.3 * prev_r_norm;

            if dnorm <= cfg.rel_tol * (phi_norm + 1e-15) {
                break;
            }
        }
    }

    if use_warm_start && !all_linear {
        *last_phi = phi.clone();
    }
    Ok((phi, iters_done, final_res_norm))
}

/// Solve 3D nonlinear magnetostatic scalar potential problem on `Tet4` or `Tet10` mesh.
pub fn solve_scalar_3d(
    mesh: &Mesh,
    materials: &[MagMaterial],
    cfg: &ScalarSolveConfig<'_>,
) -> Result<ScalarResult, String> {
    let mut cache = ScalarStaticCache::default();
    solve_scalar_3d_cached(mesh, materials, cfg, &mut cache)
}

/// Cached 3D magnetostatic scalar-potential solve reusing element operators, free-DOF map,
/// CSC pattern, symbolic/numeric Cholesky/LU factorization, and warm-start potential across steps.
pub fn solve_scalar_3d_cached(
    mesh: &Mesh,
    materials: &[MagMaterial],
    cfg: &ScalarSolveConfig<'_>,
    cache: &mut ScalarStaticCache,
) -> Result<ScalarResult, String> {
    let prep_key = cache.ensure_prepared(mesh, materials, cfg)?;

    let hs_per_elem = if let Some(hs_ovr) = cfg.hs_gauss_override {
        if hs_ovr.len() != cache.total_qps {
            return Err(format!(
                "hs_gauss_override length {} does not match total quadrature points {}",
                hs_ovr.len(),
                cache.total_qps
            ));
        }
        let mut hs = Vec::with_capacity(cache.n_elems);
        let mut cursor = 0usize;
        for ec in &cache.elems_cache {
            hs.push(hs_ovr[cursor..cursor + ec.n_pts].to_vec());
            cursor += ec.n_pts;
        }
        hs
    } else {
        eval_hs_for_source(&cache.elems_cache, &cache.q_pts_coords, cache.need_hs, cfg.source)
    };

    let (psi_map, loop_res) = if cfg.formulation == ScalarFormulation::TwoPotential {
        compute_two_potential_jump(mesh, &cache.is_total_elem, cfg.source, cache.is_tet10, cfg.two_potential_loop_tol)?
    } else {
        (HashMap::new(), 0.0)
    };
    let elem_psi = build_elem_psi_table(&cache.elems_cache, &psi_map);
    let neumann_load = assemble_neumann_loads(mesh, cfg.neumann, cache.is_tet10)?;

    let (phi, iters_done, final_res_norm) = solve_scalar_3d_core(
        prep_key,
        &cache.elems_cache,
        materials,
        &cache.free_map,
        &cache.dir_val,
        cache.n_nodes,
        cache.n_en,
        cache.n_free,
        cache.all_linear,
        &hs_per_elem,
        &elem_psi,
        &neumann_load,
        cfg,
        &mut cache.sparse_cache,
        &mut cache.last_phi,
        true,
        true,
    )?;

    Ok(postprocess_scalar_3d(
        &cache.elems_cache,
        materials,
        cache.n_nodes,
        phi,
        &hs_per_elem,
        &elem_psi,
        psi_map,
        iters_done,
        final_res_norm,
        loop_res,
    ))
}

/// Cached 3D magnetostatic scalar-potential solve parameterized by per-winding unit-current
/// Biot–Savart fields (`I_w = 1 A`) and instantaneous winding currents `winding_currents` [A].
///
/// * Evaluates each winding's unit Biot–Savart field (`H_{s,w}`) and two-potential interface jump
///   (`psi_w`) once and combines them linearly in $O(N)$ on subsequent steps.
/// * When all materials are linear (`all_linear`, `n_free < AMG_MIN_FREE`, `neumann.is_empty()`),
///   pre-solves one unit-current basis potential $\phi_w$ per winding (plus $\phi_{\text{PM}}$)
///   using the cached factorization and evaluates subsequent steps by $O(N)$ linear superposition
///   $\phi = \phi_{\text{PM}} + \sum_w I_w \phi_w$.
pub fn solve_scalar_3d_with_windings_cached(
    mesh: &Mesh,
    materials: &[MagMaterial],
    cfg: &ScalarSolveConfig<'_>,
    unit_sources: &[Option<BiotSavartField>],
    winding_currents: &[f64],
    cache: &mut ScalarStaticCache,
) -> Result<ScalarResult, String> {
    if unit_sources.len() != winding_currents.len() || cfg.hs_gauss_override.is_some() {
        return solve_scalar_3d_cached(mesh, materials, cfg, cache);
    }
    let prep_key = cache.ensure_prepared(mesh, materials, cfg)?;

    let rebuild_wc = cache
        .winding_cache
        .as_ref()
        .is_none_or(|wc| wc.prep_key != prep_key || wc.unit_sources.as_slice() != unit_sources);

    if rebuild_wc {
        let nw = unit_sources.len();
        let mut hs_unit = Vec::with_capacity(nw);
        let mut psi_unit_map = Vec::with_capacity(nw);
        let mut psi_unit_elem = Vec::with_capacity(nw);
        let mut loop_res_unit = Vec::with_capacity(nw);
        let mut psi_valid = true;

        for src_opt in unit_sources {
            hs_unit.push(eval_hs_for_source(&cache.elems_cache, &cache.q_pts_coords, cache.need_hs, src_opt.as_ref()));
            if cfg.formulation == ScalarFormulation::TwoPotential {
                match compute_two_potential_jump(
                    mesh,
                    &cache.is_total_elem,
                    src_opt.as_ref(),
                    cache.is_tet10,
                    cfg.two_potential_loop_tol,
                ) {
                    Ok((pmap, lres)) => {
                        let pe = build_elem_psi_table(&cache.elems_cache, &pmap);
                        psi_unit_map.push(pmap);
                        psi_unit_elem.push(pe);
                        loop_res_unit.push(lres);
                    }
                    Err(_) => {
                        psi_valid = false;
                        psi_unit_map.push(HashMap::new());
                        psi_unit_elem.push(Vec::new());
                        loop_res_unit.push(0.0);
                    }
                }
            } else {
                psi_unit_map.push(HashMap::new());
                psi_unit_elem.push(build_elem_psi_table(&cache.elems_cache, &HashMap::new()));
                loop_res_unit.push(0.0);
            }
        }

        let linear_basis = if cache.all_linear
            && cache.n_free < AMG_MIN_FREE
            && cfg.neumann.is_empty()
            && (cfg.formulation != ScalarFormulation::TwoPotential || psi_valid)
        {
            let zero_neu = vec![0.0; cache.n_nodes];
            let zero_hs: Vec<Vec<[f64; 3]>> = cache.elems_cache.iter().map(|ec| vec![[0.0; 3]; ec.n_pts]).collect();
            let zero_psi: Vec<Vec<f64>> = cache.elems_cache.iter().map(|ec| vec![0.0; ec.nodes.len()]).collect();
            let zero_dir = vec![0.0; cache.n_nodes];
            let mut dummy_last = Vec::new();

            let phi_pm = if cache.has_pm_or_nonzero_dir {
                solve_scalar_3d_core(
                    prep_key,
                    &cache.elems_cache,
                    materials,
                    &cache.free_map,
                    &cache.dir_val,
                    cache.n_nodes,
                    cache.n_en,
                    cache.n_free,
                    true,
                    &zero_hs,
                    &zero_psi,
                    &zero_neu,
                    cfg,
                    &mut cache.sparse_cache,
                    &mut dummy_last,
                    false,
                    true,
                )?
                .0
            } else {
                vec![0.0; cache.n_nodes]
            };

            let mut phi_unit = Vec::with_capacity(nw);
            for w in 0..nw {
                if unit_sources[w].is_some() {
                    let (pw, _, _) = solve_scalar_3d_core(
                        prep_key,
                        &cache.elems_cache,
                        materials,
                        &cache.free_map,
                        &zero_dir,
                        cache.n_nodes,
                        cache.n_en,
                        cache.n_free,
                        true,
                        &hs_unit[w],
                        &psi_unit_elem[w],
                        &zero_neu,
                        cfg,
                        &mut cache.sparse_cache,
                        &mut dummy_last,
                        false,
                        false,
                    )?;
                    phi_unit.push(pw);
                } else {
                    phi_unit.push(vec![0.0; cache.n_nodes]);
                }
            }
            Some(ScalarLinearBasis { phi_pm, phi_unit })
        } else {
            None
        };

        cache.winding_cache = Some(ScalarWindingCache {
            prep_key,
            unit_sources: unit_sources.to_vec(),
            hs_unit,
            psi_valid,
            psi_unit_map,
            psi_unit_elem,
            loop_res_unit,
            linear_basis,
        });
    }

    let wc = cache.winding_cache.as_ref().unwrap();
    // Combine per-winding unit H_s linearly in O(N_qp).
    let mut hs_per_elem: Vec<Vec<[f64; 3]>> = cache.elems_cache.iter().map(|ec| vec![[0.0; 3]; ec.n_pts]).collect();
    for (w, &cur) in winding_currents.iter().enumerate() {
        if cur == 0.0 || wc.unit_sources[w].is_none() {
            continue;
        }
        let hsw = &wc.hs_unit[w];
        for (ei, dst_e) in hs_per_elem.iter_mut().enumerate() {
            let src_e = &hsw[ei];
            for qp in 0..dst_e.len() {
                dst_e[qp][0] += cur * src_e[qp][0];
                dst_e[qp][1] += cur * src_e[qp][1];
                dst_e[qp][2] += cur * src_e[qp][2];
            }
        }
    }

    // Combine two-potential interface jump psi linearly (or fall back to combined source).
    let (psi_map, elem_psi, loop_res) = if cfg.formulation == ScalarFormulation::TwoPotential {
        if wc.psi_valid {
            let mut pmap: HashMap<usize, f64> = HashMap::new();
            let mut lres = 0.0f64;
            for (w, &cur) in winding_currents.iter().enumerate() {
                if cur == 0.0 || wc.unit_sources[w].is_none() {
                    continue;
                }
                for (&node, &val) in &wc.psi_unit_map[w] {
                    *pmap.entry(node).or_insert(0.0) += cur * val;
                }
                lres += cur.abs() * wc.loop_res_unit[w];
            }
            let pe = build_elem_psi_table(&cache.elems_cache, &pmap);
            (pmap, pe, lres)
        } else {
            let (pmap, lres) = compute_two_potential_jump(
                mesh,
                &cache.is_total_elem,
                cfg.source,
                cache.is_tet10,
                cfg.two_potential_loop_tol,
            )?;
            let pe = build_elem_psi_table(&cache.elems_cache, &pmap);
            (pmap, pe, lres)
        }
    } else {
        let pe = build_elem_psi_table(&cache.elems_cache, &HashMap::new());
        (HashMap::new(), pe, 0.0)
    };

    // O(N) linear superposition path (zero linear solves).
    if cfg.neumann.is_empty()
        && let Some(basis) = wc.linear_basis.as_ref()
    {
        let mut phi = basis.phi_pm.clone();
        for (w, &cur) in winding_currents.iter().enumerate() {
            if cur == 0.0 {
                continue;
            }
            let pw = &basis.phi_unit[w];
            for i in 0..phi.len() {
                phi[i] += cur * pw[i];
            }
        }
        return Ok(postprocess_scalar_3d(
            &cache.elems_cache,
            materials,
            cache.n_nodes,
            phi,
            &hs_per_elem,
            &elem_psi,
            psi_map,
            1,
            0.0,
            loop_res,
        ));
    }

    // Nonlinear (or Neumann-loaded) cached path reusing cached H_s, element caches, and sparse factor.
    let neumann_load = assemble_neumann_loads(mesh, cfg.neumann, cache.is_tet10)?;
    let (phi, iters_done, final_res_norm) = solve_scalar_3d_core(
        prep_key,
        &cache.elems_cache,
        materials,
        &cache.free_map,
        &cache.dir_val,
        cache.n_nodes,
        cache.n_en,
        cache.n_free,
        cache.all_linear,
        &hs_per_elem,
        &elem_psi,
        &neumann_load,
        cfg,
        &mut cache.sparse_cache,
        &mut cache.last_phi,
        true,
        true,
    )?;

    Ok(postprocess_scalar_3d(
        &cache.elems_cache,
        materials,
        cache.n_nodes,
        phi,
        &hs_per_elem,
        &elem_psi,
        psi_map,
        iters_done,
        final_res_norm,
        loop_res,
    ))
}

/// Maxwell Stress Tensor traction $\mathbf{T}_M(\mathbf{B}) \cdot \mathbf{n} = \nu_0((\mathbf{B}\cdot\mathbf{n})\mathbf{B} - \frac{1}{2}|\mathbf{B}|^2 \mathbf{n})$.
#[inline]
pub(crate) fn mst_traction(b: [f64; 3], n_area: [f64; 3]) -> [f64; 3] {
    let b2 = dot3(b, b);
    let bn = dot3(b, n_area);
    scale3(sub3(scale3(b, bn), scale3(n_area, 0.5 * b2)), 1.0 / MU0)
}

/// Integrate Maxwell Stress Tensor force [N] and torque [N·m] around `origin` on `body_regions`
/// across interface facets shared with `air_regions` (evaluating $\mathbf{B}$ strictly on the air side).
pub fn force_mst_scalar(
    mesh: &Mesh,
    res: &ScalarResult,
    body_regions: &[u32],
    air_regions: &[u32],
    origin: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let body_set: HashSet<u32> = body_regions.iter().copied().collect();
    let air_set: HashSet<u32> = air_regions.iter().copied().collect();
    let mut face_map: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    let faces = ElemShape::Tet4.faces();
    for (ei, e) in mesh.elems.iter().enumerate() {
        for f in faces {
            let mut key = [e[f[0]], e[f[1]], e[f[2]]];
            key.sort_unstable();
            face_map.entry(key).or_default().push(ei);
        }
    }
    let elem_cen = |ei: usize| {
        let e = &mesh.elems[ei];
        scale3(
            add3(
                add3(mesh.nodes[e[0] as usize], mesh.nodes[e[1] as usize]),
                add3(mesh.nodes[e[2] as usize], mesh.nodes[e[3] as usize]),
            ),
            0.25,
        )
    };
    let mut f_tot = [0.0; 3];
    let mut t_tot = [0.0; 3];
    for (tri, list) in face_map {
        if list.len() != 2 {
            continue;
        }
        let r0 = mesh.elem_region_of(list[0]);
        let r1 = mesh.elem_region_of(list[1]);
        let (air_e, body_e) = if air_set.contains(&r0) && body_set.contains(&r1) {
            (list[0], list[1])
        } else if air_set.contains(&r1) && body_set.contains(&r0) {
            (list[1], list[0])
        } else {
            continue;
        };
        let p0 = mesh.nodes[tri[0] as usize];
        let p1 = mesh.nodes[tri[1] as usize];
        let p2 = mesh.nodes[tri[2] as usize];
        let mut n_area = scale3(cross3(sub3(p1, p0), sub3(p2, p0)), 0.5);
        if dot3(n_area, sub3(elem_cen(air_e), elem_cen(body_e))) < 0.0 {
            n_area = scale3(n_area, -1.0);
        }
        let b = res.elem_b[air_e];
        let df = mst_traction(b, n_area);
        let fc = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
        f_tot = add3(f_tot, df);
        t_tot = add3(t_tot, cross3(sub3(fc, origin), df));
    }
    (f_tot, t_tot)
}

/// Coulomb–Eggs virtual work force [N] and torque [N·m] on `body_regions` integrated over the
/// adjacent `air_regions` shell elements: $\mathbf{F} = -\int_{\Omega_{\text{shell}}} \mathbf{T}_M\cdot\nabla s\, d\Omega$.
pub fn force_virtual_work_scalar(
    mesh: &Mesh,
    res: &ScalarResult,
    body_regions: &[u32],
    air_regions: &[u32],
    origin: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let body_set: HashSet<u32> = body_regions.iter().copied().collect();
    let air_set: HashSet<u32> = air_regions.iter().copied().collect();
    let mut body_nodes = vec![false; mesh.nodes.len()];
    for (ei, e) in mesh.elems.iter().enumerate() {
        if body_set.contains(&mesh.elem_region_of(ei)) {
            for &nd in &e[..4] {
                body_nodes[nd as usize] = true;
            }
        }
    }
    let mut f_tot = [0.0; 3];
    let mut t_tot = [0.0; 3];
    for (ei, e) in mesh.elems.iter().enumerate() {
        if !air_set.contains(&mesh.elem_region_of(ei)) {
            continue;
        }
        let s: [f64; 4] = std::array::from_fn(|k| if body_nodes[e[k] as usize] { 1.0 } else { 0.0 });
        let sum_s = s[0] + s[1] + s[2] + s[3];
        if sum_s == 0.0 || sum_s == 4.0 {
            continue;
        }
        let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[e[k] as usize]);
        let Ok((g, vol)) = tet4_grad_vol(xe) else {
            continue;
        };
        let mut grad_s = [0.0; 3];
        for k in 0..4 {
            grad_s = add3(grad_s, scale3(g[k], s[k]));
        }
        let df = scale3(mst_traction(res.elem_b[ei], grad_s), -vol);
        let cen = scale3(add3(add3(xe[0], xe[1]), add3(xe[2], xe[3])), 0.25);
        f_tot = add3(f_tot, df);
        t_tot = add3(t_tot, cross3(sub3(cen, origin), df));
    }
    (f_tot, t_tot)
}
