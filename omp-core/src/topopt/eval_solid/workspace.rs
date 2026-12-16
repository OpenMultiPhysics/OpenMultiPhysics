//! Element shape functions, quadrature, constitutive matrices, `SolidFemWorkspace`, and KS/P-norm helpers.

use rayon::prelude::*;

use crate::fe::{ElemShape, Mesh};
use crate::pde::quad;
use crate::pde::solid::mat::PlaneKind;

// =================================================================================================
// Element Shape Functions, Quadrature, Constitutive Matrices & Workspace
// =================================================================================================

/// Unit-modulus 2D isotropic constitutive matrix $\hat{\mathbf{D}}_2$ (`E = 1`, Voigt `[xx, yy, xy]`).
#[inline]
pub fn unit_constitutive_2d(nu: f64, plane: PlaneKind) -> [[f64; 3]; 3] {
    match plane {
        PlaneKind::Stress => {
            let c = 1.0 / (1.0 - nu * nu);
            [[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, c * 0.5 * (1.0 - nu)]]
        }
        PlaneKind::Strain => {
            let c = 1.0 / ((1.0 + nu) * (1.0 - 2.0 * nu));
            [[c * (1.0 - nu), c * nu, 0.0], [c * nu, c * (1.0 - nu), 0.0], [0.0, 0.0, c * 0.5 * (1.0 - 2.0 * nu)]]
        }
    }
}

/// Unit-modulus 3D isotropic constitutive matrix $\hat{\mathbf{D}}_3$ (`E = 1`, Voigt `[xx, yy, zz, yz, xz, xy]`).
#[inline]
pub fn unit_constitutive_3d(nu: f64) -> [[f64; 6]; 6] {
    let lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = 0.5 / (1.0 + nu);
    let mut c = [[0.0; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = lam;
        }
        c[i][i] = lam + 2.0 * mu;
        c[i + 3][i + 3] = mu;
    }
    c
}

/// Von Mises squared $\sigma_{\text{vM}}^2$ and gradient $\frac{1}{2}\nabla_{\boldsymbol{\sigma}}(\sigma_{\text{vM}}^2) = \mathbf{V}\boldsymbol{\sigma}$
/// for 2D Voigt stress (`Some(PlaneKind)`) or 3D Voigt stress (`None`).
#[inline]
pub fn von_mises_sq_and_grad(sig: &[f64], nu: f64, plane: Option<PlaneKind>) -> (f64, [f64; 6]) {
    match plane {
        Some(PlaneKind::Stress) => {
            let (sx, sy, txy) = (sig[0], sig[1], sig[2]);
            let s2 = (sx * sx - sx * sy + sy * sy + 3.0 * txy * txy).max(0.0);
            let vs = [sx - 0.5 * sy, sy - 0.5 * sx, 3.0 * txy, 0.0, 0.0, 0.0];
            (s2, vs)
        }
        Some(PlaneKind::Strain) => {
            let (sx, sy, txy) = (sig[0], sig[1], sig[2]);
            let a = nu * nu - nu + 1.0;
            let b = nu * nu - nu - 0.5;
            let s2 = (a * (sx * sx + sy * sy) + 2.0 * b * sx * sy + 3.0 * txy * txy).max(0.0);
            let vs = [a * sx + b * sy, b * sx + a * sy, 3.0 * txy, 0.0, 0.0, 0.0];
            (s2, vs)
        }
        None => {
            let (sx, sy, sz) = (sig[0], sig[1], sig[2]);
            let (tyz, txz, txy) = (sig[3], sig[4], sig[5]);
            let s2 = (sx * sx + sy * sy + sz * sz - sx * sy - sy * sz - sz * sx
                + 3.0 * (tyz * tyz + txz * txz + txy * txy))
                .max(0.0);
            let vs =
                [sx - 0.5 * (sy + sz), sy - 0.5 * (sx + sz), sz - 0.5 * (sx + sy), 3.0 * tyz, 3.0 * txz, 3.0 * txy];
            (s2, vs)
        }
    }
}

/// Evaluates scalar Lagrange shape functions and reference gradients at `xi = [xi, eta, zeta]`
/// in Chrono/OMP node ordering (`Tri6` mid-edges `01,12,20`; `Tet10` mid-edges `01,12,20,03,13,23`).
pub fn shape_eval(shape: ElemShape, xi: [f64; 3], n_out: &mut [f64; 10], dn_out: &mut [[f64; 3]; 10]) {
    *n_out = [0.0; 10];
    *dn_out = [[0.0; 3]; 10];
    match shape {
        ElemShape::Tri3 => {
            n_out[0] = 1.0 - xi[0] - xi[1];
            n_out[1] = xi[0];
            n_out[2] = xi[1];
            dn_out[0] = [-1.0, -1.0, 0.0];
            dn_out[1] = [1.0, 0.0, 0.0];
            dn_out[2] = [0.0, 1.0, 0.0];
        }
        ElemShape::Tri6 => {
            let l = [1.0 - xi[0] - xi[1], xi[0], xi[1]];
            let dl = [[-1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
            for i in 0..3 {
                n_out[i] = l[i] * (2.0 * l[i] - 1.0);
                let f = 4.0 * l[i] - 1.0;
                dn_out[i] = [f * dl[i][0], f * dl[i][1], 0.0];
            }
            let edges = [[0usize, 1], [1, 2], [2, 0]];
            for (k, [a, b]) in edges.into_iter().enumerate() {
                n_out[3 + k] = 4.0 * l[a] * l[b];
                dn_out[3 + k] =
                    [4.0 * (l[a] * dl[b][0] + l[b] * dl[a][0]), 4.0 * (l[a] * dl[b][1] + l[b] * dl[a][1]), 0.0];
            }
        }
        ElemShape::Tet4 => {
            n_out[0] = 1.0 - xi[0] - xi[1] - xi[2];
            n_out[1] = xi[0];
            n_out[2] = xi[1];
            n_out[3] = xi[2];
            dn_out[0] = [-1.0, -1.0, -1.0];
            dn_out[1] = [1.0, 0.0, 0.0];
            dn_out[2] = [0.0, 1.0, 0.0];
            dn_out[3] = [0.0, 0.0, 1.0];
        }
        ElemShape::Tet10 => {
            let l = [1.0 - xi[0] - xi[1] - xi[2], xi[0], xi[1], xi[2]];
            let dl = [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            for i in 0..4 {
                n_out[i] = l[i] * (2.0 * l[i] - 1.0);
                let f = 4.0 * l[i] - 1.0;
                dn_out[i] = [f * dl[i][0], f * dl[i][1], f * dl[i][2]];
            }
            let edges = [[0usize, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];
            for (k, [a, b]) in edges.into_iter().enumerate() {
                n_out[4 + k] = 4.0 * l[a] * l[b];
                for j in 0..3 {
                    dn_out[4 + k][j] = 4.0 * (l[a] * dl[b][j] + l[b] * dl[a][j]);
                }
            }
        }
        ElemShape::Quad4 => {
            let corners = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
            for (a, c) in corners.into_iter().enumerate() {
                let sx = 1.0 + c[0] * xi[0];
                let sy = 1.0 + c[1] * xi[1];
                n_out[a] = 0.25 * sx * sy;
                dn_out[a] = [0.25 * c[0] * sy, 0.25 * c[1] * sx, 0.0];
            }
        }
        ElemShape::Hex8 => {
            let corners = [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ];
            for (a, c) in corners.into_iter().enumerate() {
                let sx = 1.0 + c[0] * xi[0];
                let sy = 1.0 + c[1] * xi[1];
                let sz = 1.0 + c[2] * xi[2];
                n_out[a] = 0.125 * sx * sy * sz;
                dn_out[a] = [0.125 * c[0] * sy * sz, 0.125 * c[1] * sx * sz, 0.125 * c[2] * sx * sy];
            }
        }
        other => unreachable!("unsupported element shape {other:?}"),
    }
}

#[inline]
pub(super) fn quad_2x2_rule() -> ([[f64; 3]; 4], [f64; 4]) {
    let g = 1.0 / 3.0_f64.sqrt();
    ([[-g, -g, 0.0], [g, -g, 0.0], [g, g, 0.0], [-g, g, 0.0]], [1.0; 4])
}

#[inline]
pub(super) fn hex_2x2x2_rule() -> ([[f64; 3]; 8], [f64; 8]) {
    let g = 1.0 / 3.0_f64.sqrt();
    let pts = [[-g, -g, -g], [g, -g, -g], [-g, g, -g], [g, g, -g], [-g, -g, g], [g, -g, g], [-g, g, g], [g, g, g]];
    (pts, [1.0; 8])
}

/// 15-point degree-5 positive-weight symmetric quadrature on the reference tetrahedron
/// (Keast 1986, CMAME 55; Stroud 1971 T3:5-1), exact through degree 5 with all weights > 0.
pub(super) fn tet_quad_deg5() -> ([[f64; 3]; 15], [f64; 15]) {
    let s15 = 15.0_f64.sqrt();
    let w0 = 16.0 / 135.0;
    let r1 = (7.0 + s15) / 34.0;
    let s1 = (13.0 - 3.0 * s15) / 34.0;
    let w1 = (2665.0 - 14.0 * s15) / 37800.0;
    let r2 = (7.0 - s15) / 34.0;
    let s2 = (13.0 + 3.0 * s15) / 34.0;
    let w2 = (2665.0 + 14.0 * s15) / 37800.0;
    let u = (5.0 - s15) / 20.0;
    let v = (5.0 + s15) / 20.0;
    let w3 = 10.0 / 189.0;

    let pts = [
        [0.25, 0.25, 0.25],
        [r1, r1, r1],
        [s1, r1, r1],
        [r1, s1, r1],
        [r1, r1, s1],
        [r2, r2, r2],
        [s2, r2, r2],
        [r2, s2, r2],
        [r2, r2, s2],
        [u, u, v],
        [u, v, u],
        [v, u, u],
        [v, v, u],
        [v, u, v],
        [u, v, v],
    ];
    let ws = [
        w0 / 6.0,
        w1 / 6.0,
        w1 / 6.0,
        w1 / 6.0,
        w1 / 6.0,
        w2 / 6.0,
        w2 / 6.0,
        w2 / 6.0,
        w2 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
        w3 / 6.0,
    ];
    (pts, ws)
}

#[inline]
pub(super) fn eval_jacobian_2d(
    shape: ElemShape,
    coords: &[[f64; 3]],
    xi: [f64; 3],
) -> Result<([f64; 10], [[f64; 2]; 10], [f64; 3], f64), String> {
    let nn = shape.n_nodes();
    let mut n = [0.0; 10];
    let mut dn_ref = [[0.0; 3]; 10];
    shape_eval(shape, xi, &mut n, &mut dn_ref);
    let mut j = [[0.0; 2]; 2];
    let mut x = [0.0; 3];
    for a in 0..nn {
        let p = coords[a];
        x[0] += n[a] * p[0];
        x[1] += n[a] * p[1];
        x[2] += n[a] * p[2];
        j[0][0] += p[0] * dn_ref[a][0];
        j[0][1] += p[0] * dn_ref[a][1];
        j[1][0] += p[1] * dn_ref[a][0];
        j[1][1] += p[1] * dn_ref[a][1];
    }
    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if det.abs() <= 1e-24 || !det.is_finite() {
        return Err(format!("degenerate or collapsed 2D element (det J = {det:e})"));
    }
    let inv = [[j[1][1] / det, -j[0][1] / det], [-j[1][0] / det, j[0][0] / det]];
    let mut dn_phys = [[0.0; 2]; 10];
    for a in 0..nn {
        dn_phys[a][0] = dn_ref[a][0] * inv[0][0] + dn_ref[a][1] * inv[1][0];
        dn_phys[a][1] = dn_ref[a][0] * inv[0][1] + dn_ref[a][1] * inv[1][1];
    }
    Ok((n, dn_phys, x, det.abs()))
}

#[inline]
pub(super) fn eval_jacobian_3d(
    shape: ElemShape,
    coords: &[[f64; 3]],
    xi: [f64; 3],
) -> Result<([f64; 10], [[f64; 3]; 10], [f64; 3], f64), String> {
    let nn = shape.n_nodes();
    let mut n = [0.0; 10];
    let mut dn_ref = [[0.0; 3]; 10];
    shape_eval(shape, xi, &mut n, &mut dn_ref);
    let mut j = [[0.0; 3]; 3];
    let mut x = [0.0; 3];
    for a in 0..nn {
        let p = coords[a];
        x[0] += n[a] * p[0];
        x[1] += n[a] * p[1];
        x[2] += n[a] * p[2];
        for r in 0..3 {
            for c in 0..3 {
                j[r][c] += p[r] * dn_ref[a][c];
            }
        }
    }
    let c0 = [
        j[1][1] * j[2][2] - j[1][2] * j[2][1],
        j[2][1] * j[0][2] - j[2][2] * j[0][1],
        j[0][1] * j[1][2] - j[0][2] * j[1][1],
    ];
    let det = j[0][0] * c0[0] + j[1][0] * c0[1] + j[2][0] * c0[2];
    if det.abs() <= 1e-28 || !det.is_finite() {
        return Err(format!("degenerate or collapsed 3D element (det J = {det:e})"));
    }
    let id = 1.0 / det;
    let inv = [
        [c0[0] * id, c0[1] * id, c0[2] * id],
        [
            (j[1][2] * j[2][0] - j[1][0] * j[2][2]) * id,
            (j[0][0] * j[2][2] - j[0][2] * j[2][0]) * id,
            (j[0][2] * j[1][0] - j[0][0] * j[1][2]) * id,
        ],
        [
            (j[1][0] * j[2][1] - j[1][1] * j[2][0]) * id,
            (j[0][1] * j[2][0] - j[0][0] * j[2][1]) * id,
            (j[0][0] * j[1][1] - j[0][1] * j[1][0]) * id,
        ],
    ];
    let mut dn_phys = [[0.0; 3]; 10];
    for a in 0..nn {
        for r in 0..3 {
            dn_phys[a][r] = dn_ref[a][0] * inv[0][r] + dn_ref[a][1] * inv[1][r] + dn_ref[a][2] * inv[2][r];
        }
    }
    Ok((n, dn_phys, x, det.abs()))
}

pub(super) struct PrecomputedElem {
    pub(super) volume: f64,
    pub(super) centroid: [f64; 3],
    pub(super) ke_unit: Vec<f64>,
    pub(super) me_unit: Vec<f64>,
    pub(super) me_lumped_diag: Vec<f64>,
    pub(super) kt_unit: Vec<f64>,
    pub(super) cth_unit: Vec<f64>,
    pub(super) m_scalar_load: Vec<f64>,
    pub(super) gp_b: Vec<Vec<f64>>,
    pub(super) gp_n: Vec<Vec<f64>>,
    pub(super) gp_weights: Vec<f64>,
    pub(super) b_centroid: Vec<f64>,
}

/// Controls which element operator matrices [`SolidFemWorkspace`] precomputes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceNeeds {
    pub mass: bool,
    pub thermal: bool,
    pub thermo_elastic: bool,
}

impl WorkspaceNeeds {
    /// Precomputes stiffness, consistent/lumped mass, thermal conductivity, scalar load, and thermo-elastic coupling.
    pub const ALL: Self = Self { mass: true, thermal: true, thermo_elastic: true };
    /// Precomputes elastic stiffness and strain-displacement kinematics only (skips mass, thermal, and thermo-elastic matrices).
    pub const ELASTIC_ONLY: Self = Self { mass: false, thermal: false, thermo_elastic: false };
}

/// Precomputed unit-property finite element workspace for unstructured `Tri3`, `Tri6`, `Tet4`, or
/// `Tet10` meshes ([`Mesh`]), reused across topology optimization iterations.
#[derive(Clone, Debug)]
pub struct SolidFemWorkspace {
    pub shape: ElemShape,
    pub dim: usize,
    pub dpn: usize,
    pub n_nodes: usize,
    pub n_elems: usize,
    pub n_elem_nodes: usize,
    pub n_edof: usize,
    pub n_voigt: usize,
    pub thickness: f64,
    pub plane: PlaneKind,
    pub nu: f64,
    pub alpha_th: f64,
    pub nodes: Vec<[f64; 3]>,
    pub elems: Vec<Vec<u32>>,
    pub elem_region: Vec<u32>,
    pub elem_volumes: Vec<f64>,
    pub elem_centroids: Vec<[f64; 3]>,
    pub ke_unit: Vec<Vec<f64>>,
    pub me_unit: Vec<Vec<f64>>,
    pub me_lumped_diag: Vec<Vec<f64>>,
    pub kt_unit: Vec<Vec<f64>>,
    pub cth_unit: Vec<Vec<f64>>,
    pub m_scalar_load: Vec<Vec<f64>>,
    pub gp_b: Vec<Vec<Vec<f64>>>,
    pub gp_n: Vec<Vec<Vec<f64>>>,
    pub gp_weights: Vec<Vec<f64>>,
    pub b_centroid: Vec<Vec<f64>>,
    pub(super) elems_hash: u64,
    pub(super) active_elems: Option<Vec<bool>>,
}

impl SolidFemWorkspace {
    /// Precomputes all element kinematics, unit stiffness/mass/conductivity/thermo-elastic
    /// matrices, and Gauss-point $\mathbf{B}$ matrices in parallel on `mesh`.
    pub fn new(mesh: &Mesh, nu: f64, plane: PlaneKind, thickness: f64, alpha_th: f64) -> Result<Self, String> {
        Self::new_with_needs(mesh, nu, plane, thickness, alpha_th, WorkspaceNeeds::ALL, None)
    }

    /// Precomputes elastic stiffness and Gauss-point $\mathbf{B}$ matrices only, skipping mass,
    /// thermal conductivity, scalar heat load, and thermo-elastic coupling precomputation.
    pub fn new_elastic_only(mesh: &Mesh, nu: f64, plane: PlaneKind, thickness: f64) -> Result<Self, String> {
        Self::new_with_needs(mesh, nu, plane, thickness, 0.0, WorkspaceNeeds::ELASTIC_ONLY, None)
    }

    /// Precomputes requested element operators in parallel on `mesh`, optionally skipping
    /// elements where `active_elems[ei] == false`.
    pub fn new_with_needs(
        mesh: &Mesh,
        nu: f64,
        plane: PlaneKind,
        thickness: f64,
        alpha_th: f64,
        needs: WorkspaceNeeds,
        active_elems: Option<&[bool]>,
    ) -> Result<Self, String> {
        let dim = match mesh.shape {
            ElemShape::Tri3 | ElemShape::Tri6 => 2,
            ElemShape::Tet4 | ElemShape::Tet10 | ElemShape::Hex8 => 3,
            other => {
                return Err(format!("SolidFemWorkspace supports Tri3, Tri6, Tet4, Tet10, Hex8 (got {other:?})"));
            }
        };
        if mesh.elems.is_empty() {
            return Err("SolidFemWorkspace: mesh has no elements".into());
        }
        if let Some(mask) = active_elems
            && mask.len() != mesh.elems.len()
        {
            return Err(format!(
                "SolidFemWorkspace active_elems length {} != n_elems {}",
                mask.len(),
                mesh.elems.len()
            ));
        }
        if !(thickness > 0.0) || !thickness.is_finite() {
            return Err(format!("thickness must be positive (got {thickness})"));
        }
        if dim == 2 && plane == PlaneKind::Stress {
            if !(nu > -1.0 && nu < 1.0) {
                return Err(format!("Poisson ratio {nu} invalid for plane stress"));
            }
        } else if !(nu > -1.0 && nu < 0.5) {
            return Err(format!("Poisson ratio {nu} must lie in (-1, 0.5) for plane strain / 3D"));
        }

        let nn = mesh.shape.n_nodes();
        let n_nodes = mesh.nodes.len();
        for (ei, el) in mesh.elems.iter().enumerate() {
            if el.len() != nn {
                return Err(format!("element {ei} has {} nodes (expected {nn})", el.len()));
            }
            if let Some(&bad) = el.iter().find(|&&nd| nd as usize >= n_nodes) {
                return Err(format!("element {ei} references out-of-range node {bad}"));
            }
        }

        let dpn = dim;
        let n_edof = nn * dpn;
        let n_voigt = if dim == 2 { 3 } else { 6 };
        let eff_thick = if dim == 2 { thickness } else { 1.0 };

        let mut elems_hash: u64 = 0xcbf29ce484222325;
        for &val in &[n_nodes as u64, mesh.elems.len() as u64, nn as u64, dpn as u64] {
            elems_hash ^= val;
            elems_hash = elems_hash.wrapping_mul(0x100000001b3);
        }
        for (ei, el) in mesh.elems.iter().enumerate() {
            let act = active_elems.is_none_or(|m| m[ei]);
            elems_hash ^= act as u64;
            elems_hash = elems_hash.wrapping_mul(0x100000001b3);
            for &nd in el {
                elems_hash ^= nd as u64;
                elems_hash = elems_hash.wrapping_mul(0x100000001b3);
            }
        }

        let d2 = unit_constitutive_2d(nu, plane);
        let d3 = unit_constitutive_3d(nu);
        let alpha_fac = if dim == 2 && plane == PlaneKind::Strain { 1.0 + nu } else { 1.0 };
        let d_alpha_2 =
            [(d2[0][0] + d2[0][1]) * alpha_fac, (d2[1][0] + d2[1][1]) * alpha_fac, (d2[2][0] + d2[2][1]) * alpha_fac];
        let d_alpha_3 = [
            d3[0][0] + d3[0][1] + d3[0][2],
            d3[1][0] + d3[1][1] + d3[1][2],
            d3[2][0] + d3[2][1] + d3[2][2],
            0.0,
            0.0,
            0.0,
        ];

        let q_k_tri = match mesh.shape {
            ElemShape::Tri3 => quad::triangle(1),
            ElemShape::Tri6 => quad::triangle(2),
            _ => quad::triangle(1),
        };
        let q_m_tri = match mesh.shape {
            ElemShape::Tri3 => quad::triangle(2),
            ElemShape::Tri6 => quad::triangle(4),
            _ => quad::triangle(2),
        };
        let q_k_tet = match mesh.shape {
            ElemShape::Tet4 => quad::tetrahedron(1),
            ElemShape::Tet10 => quad::tetrahedron(2),
            _ => quad::tetrahedron(1),
        };
        let q_m_tet4 = quad::tetrahedron(2);
        let (q_m_tet10_pts, q_m_tet10_w) = tet_quad_deg5();
        let (q_hex_pts, q_hex_w) = hex_2x2x2_rule();
        let need_scalar_load = needs.thermal || needs.thermo_elastic;
        let need_high_quad_2d = needs.mass || need_scalar_load;
        let need_high_quad_3d =
            mesh.shape != ElemShape::Hex8 && (needs.mass || need_scalar_load || mesh.shape == ElemShape::Tet10);

        let pre_elems: Vec<PrecomputedElem> = (0..mesh.elems.len())
            .into_par_iter()
            .map(|ei| {
                let el = &mesh.elems[ei];
                let mut coords = [[0.0; 3]; 10];
                let mut cen = [0.0; 3];
                for (a, &nd) in el.iter().enumerate() {
                    let p = mesh.nodes[nd as usize];
                    coords[a] = p;
                    cen[0] += p[0];
                    cen[1] += p[1];
                    cen[2] += p[2];
                }
                let inv_nn = 1.0 / nn as f64;
                cen[0] *= inv_nn;
                cen[1] *= inv_nn;
                cen[2] *= inv_nn;

                if let Some(mask) = active_elems
                    && !mask[ei]
                {
                    return Ok(PrecomputedElem {
                        volume: 0.0,
                        centroid: cen,
                        ke_unit: Vec::new(),
                        me_unit: Vec::new(),
                        me_lumped_diag: Vec::new(),
                        kt_unit: Vec::new(),
                        cth_unit: Vec::new(),
                        m_scalar_load: Vec::new(),
                        gp_b: Vec::new(),
                        gp_n: Vec::new(),
                        gp_weights: Vec::new(),
                        b_centroid: Vec::new(),
                    });
                }

                let mut ke = vec![0.0; n_edof * n_edof];
                let mut me = if needs.mass { vec![0.0; n_edof * n_edof] } else { Vec::new() };
                let mut kt = if needs.thermal { vec![0.0; nn * nn] } else { Vec::new() };
                let mut cth = if needs.thermo_elastic { vec![0.0; n_edof * nn] } else { Vec::new() };
                let mut m_sc = if need_scalar_load { vec![0.0; nn] } else { Vec::new() };
                let mut volume = 0.0;

                if dim == 2 {
                    let n_gp = q_k_tri.pts.len();
                    let mut gp_b = Vec::with_capacity(n_gp);
                    let mut gp_n = if needs.thermo_elastic { Vec::with_capacity(n_gp) } else { Vec::new() };
                    let mut gp_weights = Vec::with_capacity(n_gp);

                    for (xi, &w) in q_k_tri.pts.iter().zip(&q_k_tri.w) {
                        let (n, dn, _, det) = eval_jacobian_2d(mesh.shape, &coords[..nn], *xi)?;
                        let wt = w * det * eff_thick;
                        if !need_high_quad_2d {
                            volume += wt;
                        }
                        let mut bmat = vec![0.0; 3 * n_edof];
                        for a in 0..nn {
                            bmat[2 * a] = dn[a][0];
                            bmat[n_edof + 2 * a + 1] = dn[a][1];
                            bmat[2 * n_edof + 2 * a] = dn[a][1];
                            bmat[2 * n_edof + 2 * a + 1] = dn[a][0];
                        }
                        for i in 0..n_edof {
                            let b0i = bmat[i];
                            let b1i = bmat[n_edof + i];
                            let b2i = bmat[2 * n_edof + i];
                            let db0 = d2[0][0] * b0i + d2[0][1] * b1i + d2[0][2] * b2i;
                            let db1 = d2[1][0] * b0i + d2[1][1] * b1i + d2[1][2] * b2i;
                            let db2 = d2[2][0] * b0i + d2[2][1] * b1i + d2[2][2] * b2i;
                            for j in 0..n_edof {
                                ke[i * n_edof + j] +=
                                    wt * (db0 * bmat[j] + db1 * bmat[n_edof + j] + db2 * bmat[2 * n_edof + j]);
                            }
                        }
                        if needs.thermal {
                            for a in 0..nn {
                                for b in 0..nn {
                                    kt[a * nn + b] += wt * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1]);
                                }
                            }
                        }
                        gp_b.push(bmat);
                        if needs.thermo_elastic {
                            gp_n.push(n[..nn].to_vec());
                        }
                        gp_weights.push(wt);
                    }

                    if need_high_quad_2d {
                        for (xi, &w) in q_m_tri.pts.iter().zip(&q_m_tri.w) {
                            let (n, dn, _, det) = eval_jacobian_2d(mesh.shape, &coords[..nn], *xi)?;
                            let wt = w * det * eff_thick;
                            volume += wt;
                            if needs.mass || need_scalar_load {
                                for a in 0..nn {
                                    if need_scalar_load {
                                        m_sc[a] += wt * n[a];
                                    }
                                    if needs.mass {
                                        for b in 0..nn {
                                            let v = wt * n[a] * n[b];
                                            me[(2 * a) * n_edof + 2 * b] += v;
                                            me[(2 * a + 1) * n_edof + 2 * b + 1] += v;
                                        }
                                    }
                                }
                            }
                            if needs.thermo_elastic {
                                // Integrate B^T D_hat 1 N on degree-4 (Tri6) / degree-2 (Tri3) rule
                                // so cubic thermo-elastic coupling is exact.
                                for c in 0..nn {
                                    let (dx, dy) = (dn[c][0], dn[c][1]);
                                    let bt_da_x = dx * d_alpha_2[0] + dy * d_alpha_2[2];
                                    let bt_da_y = dy * d_alpha_2[1] + dx * d_alpha_2[2];
                                    let row_x = (2 * c) * nn;
                                    let row_y = (2 * c + 1) * nn;
                                    for a in 0..nn {
                                        let wna = wt * n[a];
                                        cth[row_x + a] += wna * bt_da_x;
                                        cth[row_y + a] += wna * bt_da_y;
                                    }
                                }
                            }
                        }
                    }

                    let (_, dn_c, _, _) = eval_jacobian_2d(mesh.shape, &coords[..nn], [1.0 / 3.0, 1.0 / 3.0, 0.0])?;
                    let mut b_cen = vec![0.0; 3 * n_edof];
                    for a in 0..nn {
                        b_cen[2 * a] = dn_c[a][0];
                        b_cen[n_edof + 2 * a + 1] = dn_c[a][1];
                        b_cen[2 * n_edof + 2 * a] = dn_c[a][1];
                        b_cen[2 * n_edof + 2 * a + 1] = dn_c[a][0];
                    }

                    let me_lumped_diag = if needs.mass { hrz_lump(&me, n_edof, dpn, volume) } else { Vec::new() };
                    Ok(PrecomputedElem {
                        volume,
                        centroid: cen,
                        ke_unit: ke,
                        me_unit: me,
                        me_lumped_diag,
                        kt_unit: kt,
                        cth_unit: cth,
                        m_scalar_load: m_sc,
                        gp_b,
                        gp_n,
                        gp_weights,
                        b_centroid: b_cen,
                    })
                } else {
                    let is_hex8 = mesh.shape == ElemShape::Hex8;
                    let (q_pts, q_ws): (&[[f64; 3]], &[f64]) =
                        if is_hex8 { (&q_hex_pts, &q_hex_w) } else { (&q_k_tet.pts, &q_k_tet.w) };
                    let n_gp = q_pts.len();
                    let mut gp_b = Vec::with_capacity(n_gp);
                    let mut gp_n = if needs.thermo_elastic { Vec::with_capacity(n_gp) } else { Vec::new() };
                    let mut gp_weights = Vec::with_capacity(n_gp);

                    for (xi, &w) in q_pts.iter().zip(q_ws) {
                        let (n, dn, _, det) = eval_jacobian_3d(mesh.shape, &coords[..nn], *xi)?;
                        let wt = w * det;
                        if is_hex8 || !need_high_quad_3d {
                            volume += wt;
                        }
                        let mut bmat = vec![0.0; 6 * n_edof];
                        for a in 0..nn {
                            let (dx, dy, dz) = (dn[a][0], dn[a][1], dn[a][2]);
                            let col = 3 * a;
                            bmat[col] = dx;
                            bmat[n_edof + col + 1] = dy;
                            bmat[2 * n_edof + col + 2] = dz;
                            bmat[3 * n_edof + col + 1] = dz;
                            bmat[3 * n_edof + col + 2] = dy;
                            bmat[4 * n_edof + col] = dz;
                            bmat[4 * n_edof + col + 2] = dx;
                            bmat[5 * n_edof + col] = dy;
                            bmat[5 * n_edof + col + 1] = dx;
                        }
                        for i in 0..n_edof {
                            let mut db = [0.0; 6];
                            for r in 0..6 {
                                let mut s = 0.0;
                                for c in 0..6 {
                                    s += d3[r][c] * bmat[c * n_edof + i];
                                }
                                db[r] = s;
                            }
                            for j in 0..n_edof {
                                let mut sum = 0.0;
                                for r in 0..6 {
                                    sum += db[r] * bmat[r * n_edof + j];
                                }
                                ke[i * n_edof + j] += wt * sum;
                            }
                        }
                        if needs.thermal {
                            for a in 0..nn {
                                for b in 0..nn {
                                    kt[a * nn + b] +=
                                        wt * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1] + dn[a][2] * dn[b][2]);
                                }
                            }
                        }
                        if is_hex8 {
                            if needs.mass || need_scalar_load {
                                for a in 0..nn {
                                    if need_scalar_load {
                                        m_sc[a] += wt * n[a];
                                    }
                                    if needs.mass {
                                        for b in 0..nn {
                                            let v = wt * n[a] * n[b];
                                            for r in 0..3 {
                                                me[(3 * a + r) * n_edof + 3 * b + r] += v;
                                            }
                                        }
                                    }
                                }
                            }
                            if needs.thermo_elastic {
                                for c in 0..nn {
                                    let (dx, dy, dz) = (dn[c][0], dn[c][1], dn[c][2]);
                                    let bt_da_x = dx * d_alpha_3[0] + dz * d_alpha_3[4] + dy * d_alpha_3[5];
                                    let bt_da_y = dy * d_alpha_3[1] + dz * d_alpha_3[3] + dx * d_alpha_3[5];
                                    let bt_da_z = dz * d_alpha_3[2] + dy * d_alpha_3[3] + dx * d_alpha_3[4];
                                    let row_x = (3 * c) * nn;
                                    let row_y = (3 * c + 1) * nn;
                                    let row_z = (3 * c + 2) * nn;
                                    for a in 0..nn {
                                        let wna = wt * n[a];
                                        cth[row_x + a] += wna * bt_da_x;
                                        cth[row_y + a] += wna * bt_da_y;
                                        cth[row_z + a] += wna * bt_da_z;
                                    }
                                }
                            }
                        }
                        gp_b.push(bmat);
                        if needs.thermo_elastic {
                            gp_n.push(n[..nn].to_vec());
                        }
                        gp_weights.push(wt);
                    }

                    if need_high_quad_3d {
                        let (m_pts, m_ws): (&[[f64; 3]], &[f64]) = if mesh.shape == ElemShape::Tet4 {
                            (&q_m_tet4.pts, &q_m_tet4.w)
                        } else {
                            (&q_m_tet10_pts, &q_m_tet10_w)
                        };
                        for (xi, &w) in m_pts.iter().zip(m_ws) {
                            let (n, dn, _, det) = eval_jacobian_3d(mesh.shape, &coords[..nn], *xi)?;
                            let wt = w * det;
                            volume += wt;
                            if needs.mass || need_scalar_load {
                                for a in 0..nn {
                                    if need_scalar_load {
                                        m_sc[a] += wt * n[a];
                                    }
                                    if needs.mass {
                                        for b in 0..nn {
                                            let v = wt * n[a] * n[b];
                                            for r in 0..3 {
                                                me[(3 * a + r) * n_edof + 3 * b + r] += v;
                                            }
                                        }
                                    }
                                }
                            }
                            if needs.thermo_elastic {
                                // Integrate B^T D_hat 1 N on degree-5 15-pt (Tet10) / degree-2 (Tet4)
                                // rule so cubic thermo-elastic coupling is exact.
                                for c in 0..nn {
                                    let (dx, dy, dz) = (dn[c][0], dn[c][1], dn[c][2]);
                                    let bt_da_x = dx * d_alpha_3[0] + dz * d_alpha_3[4] + dy * d_alpha_3[5];
                                    let bt_da_y = dy * d_alpha_3[1] + dz * d_alpha_3[3] + dx * d_alpha_3[5];
                                    let bt_da_z = dz * d_alpha_3[2] + dy * d_alpha_3[3] + dx * d_alpha_3[4];
                                    let row_x = (3 * c) * nn;
                                    let row_y = (3 * c + 1) * nn;
                                    let row_z = (3 * c + 2) * nn;
                                    for a in 0..nn {
                                        let wna = wt * n[a];
                                        cth[row_x + a] += wna * bt_da_x;
                                        cth[row_y + a] += wna * bt_da_y;
                                        cth[row_z + a] += wna * bt_da_z;
                                    }
                                }
                            }
                        }
                    }

                    let cen_xi = if is_hex8 { [0.0, 0.0, 0.0] } else { [0.25, 0.25, 0.25] };
                    let (_, dn_c, _, _) = eval_jacobian_3d(mesh.shape, &coords[..nn], cen_xi)?;
                    let mut b_cen = vec![0.0; 6 * n_edof];
                    for a in 0..nn {
                        let (dx, dy, dz) = (dn_c[a][0], dn_c[a][1], dn_c[a][2]);
                        let col = 3 * a;
                        b_cen[col] = dx;
                        b_cen[n_edof + col + 1] = dy;
                        b_cen[2 * n_edof + col + 2] = dz;
                        b_cen[3 * n_edof + col + 1] = dz;
                        b_cen[3 * n_edof + col + 2] = dy;
                        b_cen[4 * n_edof + col] = dz;
                        b_cen[4 * n_edof + col + 2] = dx;
                        b_cen[5 * n_edof + col] = dy;
                        b_cen[5 * n_edof + col + 1] = dx;
                    }

                    let me_lumped_diag = if needs.mass { hrz_lump(&me, n_edof, dpn, volume) } else { Vec::new() };
                    Ok(PrecomputedElem {
                        volume,
                        centroid: cen,
                        ke_unit: ke,
                        me_unit: me,
                        me_lumped_diag,
                        kt_unit: kt,
                        cth_unit: cth,
                        m_scalar_load: m_sc,
                        gp_b,
                        gp_n,
                        gp_weights,
                        b_centroid: b_cen,
                    })
                }
            })
            .collect::<Result<Vec<_>, String>>()?;

        let elem_region: Vec<u32> = (0..mesh.elems.len()).map(|ei| mesh.elem_region_of(ei)).collect();
        let n_elems = pre_elems.len();
        let mut elem_volumes = Vec::with_capacity(n_elems);
        let mut elem_centroids = Vec::with_capacity(n_elems);
        let mut ke_unit = Vec::with_capacity(n_elems);
        let mut me_unit = Vec::with_capacity(n_elems);
        let mut me_lumped_diag = Vec::with_capacity(n_elems);
        let mut kt_unit = Vec::with_capacity(n_elems);
        let mut cth_unit = Vec::with_capacity(n_elems);
        let mut m_scalar_load = Vec::with_capacity(n_elems);
        let mut gp_b = Vec::with_capacity(n_elems);
        let mut gp_n = Vec::with_capacity(n_elems);
        let mut gp_weights = Vec::with_capacity(n_elems);
        let mut b_centroid = Vec::with_capacity(n_elems);

        for pe in pre_elems {
            elem_volumes.push(pe.volume);
            elem_centroids.push(pe.centroid);
            ke_unit.push(pe.ke_unit);
            me_unit.push(pe.me_unit);
            me_lumped_diag.push(pe.me_lumped_diag);
            kt_unit.push(pe.kt_unit);
            cth_unit.push(pe.cth_unit);
            m_scalar_load.push(pe.m_scalar_load);
            gp_b.push(pe.gp_b);
            gp_n.push(pe.gp_n);
            gp_weights.push(pe.gp_weights);
            b_centroid.push(pe.b_centroid);
        }

        Ok(Self {
            shape: mesh.shape,
            dim,
            dpn,
            n_nodes,
            n_elems,
            n_elem_nodes: nn,
            n_edof,
            n_voigt,
            thickness: eff_thick,
            plane,
            nu,
            alpha_th,
            nodes: mesh.nodes.clone(),
            elems: mesh.elems.clone(),
            elem_region,
            elem_volumes,
            elem_centroids,
            ke_unit,
            me_unit,
            me_lumped_diag,
            kt_unit,
            cth_unit,
            m_scalar_load,
            gp_b,
            gp_n,
            gp_weights,
            b_centroid,
            elems_hash,
            active_elems: active_elems.map(|m| m.to_vec()),
        })
    }

    #[inline]
    pub fn ndof(&self) -> usize {
        self.n_nodes * self.dpn
    }

    #[inline]
    pub(super) fn elem_dofs(&self, ei: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.n_edof);
        for &nd in &self.elems[ei] {
            let base = nd as usize * self.dpn;
            for c in 0..self.dpn {
                out.push(base + c);
            }
        }
        out
    }

    #[inline]
    pub(super) fn gather_elem_u(&self, ei: usize, u: &[f64], ue: &mut [f64]) {
        let mut p = 0;
        for &nd in &self.elems[ei] {
            let base = nd as usize * self.dpn;
            for c in 0..self.dpn {
                ue[p] = u[base + c];
                p += 1;
            }
        }
    }

    #[inline]
    pub(super) fn scatter_add_elem_u(&self, ei: usize, fe: &[f64], f: &mut [f64]) {
        let mut p = 0;
        for &nd in &self.elems[ei] {
            let base = nd as usize * self.dpn;
            for c in 0..self.dpn {
                f[base + c] += fe[p];
                p += 1;
            }
        }
    }

    #[inline]
    pub(super) fn gather_elem_scalar(&self, ei: usize, s: &[f64], se: &mut [f64]) {
        for (a, &nd) in self.elems[ei].iter().enumerate() {
            se[a] = s[nd as usize];
        }
    }

    #[inline]
    pub(super) fn eval_stress_voigt_with_b(&self, bmat: &[f64], ue: &[f64], e_mod: f64) -> [f64; 6] {
        let mut eps = [0.0; 6];
        for r in 0..self.n_voigt {
            let row = &bmat[r * self.n_edof..(r + 1) * self.n_edof];
            let mut sum = 0.0;
            for j in 0..self.n_edof {
                sum += row[j] * ue[j];
            }
            eps[r] = sum;
        }
        let mut sig = [0.0; 6];
        if self.dim == 2 {
            let d = unit_constitutive_2d(self.nu, self.plane);
            for r in 0..3 {
                sig[r] = e_mod * (d[r][0] * eps[0] + d[r][1] * eps[1] + d[r][2] * eps[2]);
            }
        } else {
            let d = unit_constitutive_3d(self.nu);
            for r in 0..6 {
                let mut s = 0.0;
                for c in 0..6 {
                    s += d[r][c] * eps[c];
                }
                sig[r] = e_mod * s;
            }
        }
        sig
    }

    pub(super) fn assemble_scaled_stiffness_triplets(&self, elem_moduli: &[f64]) -> Vec<(u32, u32, f64)> {
        let per_elem: Vec<Vec<(u32, u32, f64)>> = (0..self.n_elems)
            .into_par_iter()
            .map(|ei| {
                let ke = &self.ke_unit[ei];
                if ke.is_empty() {
                    return Vec::new();
                }
                let mod_e = elem_moduli[ei];
                let dofs = self.elem_dofs(ei);
                let mut local = Vec::with_capacity(self.n_edof * self.n_edof);
                for r in 0..self.n_edof {
                    let dr = dofs[r] as u32;
                    for c in 0..self.n_edof {
                        let v = mod_e * ke[r * self.n_edof + c];
                        local.push((dr, dofs[c] as u32, v));
                    }
                }
                local
            })
            .collect();
        let total: usize = per_elem.iter().map(|v| v.len()).sum();
        let mut out = Vec::with_capacity(total);
        for v in per_elem {
            out.extend(v);
        }
        out
    }

    pub(super) fn assemble_scaled_mass_triplets(&self, elem_densities: &[f64], lumped: bool) -> Vec<(u32, u32, f64)> {
        let per_elem: Vec<Vec<(u32, u32, f64)>> = (0..self.n_elems)
            .into_par_iter()
            .map(|ei| {
                let rho_e = elem_densities[ei];
                if lumped {
                    let md = &self.me_lumped_diag[ei];
                    if md.is_empty() {
                        return Vec::new();
                    }
                    let dofs = self.elem_dofs(ei);
                    let mut local = Vec::with_capacity(self.n_edof);
                    for r in 0..self.n_edof {
                        local.push((dofs[r] as u32, dofs[r] as u32, rho_e * md[r]));
                    }
                    local
                } else {
                    let me = &self.me_unit[ei];
                    if me.is_empty() {
                        return Vec::new();
                    }
                    let dofs = self.elem_dofs(ei);
                    let mut local = Vec::with_capacity(self.n_edof * self.n_edof);
                    for r in 0..self.n_edof {
                        let dr = dofs[r] as u32;
                        for c in 0..self.n_edof {
                            local.push((dr, dofs[c] as u32, rho_e * me[r * self.n_edof + c]));
                        }
                    }
                    local
                }
            })
            .collect();
        let total: usize = per_elem.iter().map(|v| v.len()).sum();
        let mut out = Vec::with_capacity(total);
        for v in per_elem {
            out.extend(v);
        }
        out
    }

    pub(super) fn assemble_scaled_conductivity_triplets(&self, elem_k: &[f64]) -> Vec<(u32, u32, f64)> {
        let nn = self.n_elem_nodes;
        let per_elem: Vec<Vec<(u32, u32, f64)>> = (0..self.n_elems)
            .into_par_iter()
            .map(|ei| {
                let kt = &self.kt_unit[ei];
                if kt.is_empty() {
                    return Vec::new();
                }
                let k_e = elem_k[ei];
                let el = &self.elems[ei];
                let mut local = Vec::with_capacity(nn * nn);
                for r in 0..nn {
                    let dr = el[r];
                    for c in 0..nn {
                        local.push((dr, el[c], k_e * kt[r * nn + c]));
                    }
                }
                local
            })
            .collect();
        let total: usize = per_elem.iter().map(|v| v.len()).sum();
        let mut out = Vec::with_capacity(total);
        for v in per_elem {
            out.extend(v);
        }
        out
    }
}

/// HRZ (Hinton–Rock–Zienkiewicz) positive diagonal mass lumping preserving total element mass per component.
fn hrz_lump(me_unit: &[f64], n_edof: usize, dpn: usize, volume: f64) -> Vec<f64> {
    let mut diag = vec![0.0; n_edof];
    for c in 0..dpn {
        let mut sum_diag = 0.0;
        let mut i = c;
        while i < n_edof {
            sum_diag += me_unit[i * n_edof + i].max(0.0);
            i += dpn;
        }
        let scale = if sum_diag > 0.0 { volume / sum_diag } else { 0.0 };
        let mut j = c;
        while j < n_edof {
            diag[j] = me_unit[j * n_edof + j].max(0.0) * scale;
            j += dpn;
        }
    }
    diag
}

#[inline]
pub(super) fn quad_dot_sym(mat: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    let mut sum = 0.0;
    for i in 0..n {
        let ai = a[i];
        if ai == 0.0 {
            continue;
        }
        let row = &mat[i * n..(i + 1) * n];
        let mut row_s = 0.0;
        for j in 0..n {
            row_s += row[j] * b[j];
        }
        sum += ai * row_s;
    }
    sum
}

/// Overflow-safe KS aggregation of scalar values `s` with reference scale `s_ref` and sharpness `rho_ks`.
pub(super) fn ks_upper_and_weights(values: &[f64], rho_ks: f64, s_ref: f64) -> (f64, Vec<f64>) {
    if values.is_empty() {
        return (0.0, vec![]);
    }
    let sr = s_ref.abs().max(1e-30);
    let rho = rho_ks.max(1e-6);
    let m_hat = values.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b / sr));
    let mut weights = Vec::with_capacity(values.len());
    let mut sum = 0.0;
    for &v in values {
        let e = (rho * (v / sr - m_hat)).exp();
        weights.push(e);
        sum += e;
    }
    let ks = sr * (m_hat + sum.ln() / rho);
    if sum > 0.0 {
        for w in &mut weights {
            *w /= sum;
        }
    }
    (ks, weights)
}

/// Overflow-safe KS soft-min aggregation for maximizing minimum eigenvalues.
pub(super) fn ks_lower_and_weights(values: &[f64], rho_ks: f64, s_ref: f64) -> (f64, Vec<f64>) {
    if values.is_empty() {
        return (0.0, vec![]);
    }
    let sr = s_ref.abs().max(1e-30);
    let rho = rho_ks.max(1e-6);
    let m_hat = values.iter().fold(f64::INFINITY, |a, &b| a.min(b / sr));
    let mut weights = Vec::with_capacity(values.len());
    let mut sum = 0.0;
    for &v in values {
        let e = (-rho * (v / sr - m_hat)).exp();
        weights.push(e);
        sum += e;
    }
    let ks = sr * (m_hat - sum.ln() / rho);
    if sum > 0.0 {
        for w in &mut weights {
            *w /= sum;
        }
    }
    (ks, weights)
}

pub(super) fn pnorm_and_weights(values: &[f64], weights_in: Option<&[f64]>, p_norm: f64) -> (f64, Vec<f64>) {
    let n = values.len();
    if n == 0 {
        return (0.0, vec![]);
    }
    let p = p_norm.max(1.0);
    let m = values.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    if m <= 0.0 {
        return (0.0, vec![0.0; n]);
    }
    let w_tot = weights_in.map_or(1.0, |ws| ws.iter().sum::<f64>().max(1e-300));
    let mut sum_p = 0.0;
    let mut ratios = Vec::with_capacity(n);
    for (i, &v) in values.iter().enumerate() {
        let wi = weights_in.map_or(1.0, |ws| ws[i] / w_tot);
        let r = v.max(0.0) / m;
        ratios.push((wi, r));
        sum_p += wi * r.powf(p);
    }
    if sum_p <= 0.0 {
        return (0.0, vec![0.0; n]);
    }
    let sigma_p = m * sum_p.powf(1.0 / p);
    let factor = sum_p.powf(1.0 / p - 1.0);
    let derivs: Vec<f64> = ratios.into_iter().map(|(wi, r)| wi * r.powf(p - 1.0) * factor).collect();
    (sigma_p, derivs)
}
