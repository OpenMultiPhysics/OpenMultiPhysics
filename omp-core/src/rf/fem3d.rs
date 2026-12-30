//! 3D $H(\text{curl})$ first-order Nédélec (Whitney 1-form) frequency-domain RF electromagnetic
//! solver, lossy cavity eigenfrequency / quality-factor ($Q$) solver, and Slater thermo-elastic
//! cavity detuning calculator on conforming `Tet4` meshes in SI units under the $e^{+j\omega t}$
//! phasor convention.
//!
//! Basis functions on tetrahedron $e$ for local edge $m = (a \to b)$ with canonical orientation
//! sign $s_m \in \{+1, -1\}$:
//! $$\mathbf{N}_m(\mathbf{x}) = s_m \left(\lambda_a \nabla\lambda_b - \lambda_b \nabla\lambda_a\right), \qquad
//!   \nabla\times\mathbf{N}_m = 2 s_m \left(\nabla\lambda_a \times \nabla\lambda_b\right).$$
//!
//! Edge degrees of freedom are circulations $e_k = \int_{u\to v} \mathbf{E}\cdot d\mathbf{l}$ [V],
//! preserving the exact discrete de Rham sequence $\nabla(\text{P1}) \subset \ker(\nabla\times)$
//! so cavity eigenmodes are free of spurious modes when the discrete gradient subspace is deflated.
//!
//! # References
//! - J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley, 2014, Ch. 8–9.
//! - A. Bossavit, *Computational Electromagnetism*, Academic Press, 1998, Ch. 5.
//! - D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 3, 6 & 9.
//! - R. E. Collin, *Foundations for Microwave Engineering*, 2nd ed., Wiley-IEEE, 2001, Ch. 7.
//! - R. F. Harrington, *Time-Harmonic Electromagnetic Fields*, Wiley-IEEE, 2001, Ch. 6.
//! - J. C. Slater, "Microwave electronics", *Rev. Mod. Phys.* 18(4):441–512, 1946.
//! - S. D. Gedney, "An anisotropic perfectly matched layer-absorbing medium for the truncation of
//!   FDTD lattices", *IEEE Trans. Antennas Propag.* 44(12):1630–1639, 1996.
//! - J. Dompierre et al., "How to subdivide pyramids, prisms, and hexahedra into tetrahedra",
//!   *Proc. 8th Int. Meshing Roundtable*, pp. 195–204, 1999.
//! - F. Tisseur & K. Meerbergen, "The quadratic eigenvalue problem", *SIAM Rev.* 43(2):235–286, 2001.
//! - D. Boffi, "Finite element approximation of eigenvalue problems", *Acta Numerica* 19:1–120, 2010.
//! - T. B. A. Senior & J. L. Volakis, *Approximate Boundary Conditions in Electromagnetics*, IEE, 1995.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use faer::sparse::{SparseColMat, Triplet};
use faer::MatMut;
use num_complex::Complex64 as C64;
use rayon::prelude::*;

use crate::exec::{ParSparseLlt, ParSparseLu, ParSymbolicLlt, ParSymbolicLu};
use crate::fe::{ElemShape, Mesh};
use crate::mag::fem3d_scalar::tet4_grad_vol;
use crate::mag::gauge::TET_EDGES;
use crate::math::{
    v3_add as add3, v3_cross as cross3, v3_dot as dot3, v3_norm as norm3, v3_scale as scale3, v3_sub as sub3,
};
use crate::pde::direct::{Csr, DirectSolver};
use crate::pde::eigen::sym_eigs;

use super::materials::{C0, EPS0, ETA0, MU0, RfMaterial, TransitionSheet};

/// Boundary tag for rectangular box face $x = 0$.
pub const FACE_X_MIN: u32 = 1;
/// Boundary tag for rectangular box face $x = L_x$.
pub const FACE_X_MAX: u32 = 2;
/// Boundary tag for rectangular box face $y = 0$.
pub const FACE_Y_MIN: u32 = 3;
/// Boundary tag for rectangular box face $y = L_y$.
pub const FACE_Y_MAX: u32 = 4;
/// Boundary tag for rectangular box face $z = 0$.
pub const FACE_Z_MIN: u32 = 5;
/// Boundary tag for rectangular box face $z = L_z$.
pub const FACE_Z_MAX: u32 = 6;

/// Boundary tag for cylindrical outer side wall ($r = R$).
pub const FACE_CYL_WALL: u32 = 1;
/// Boundary tag for cylindrical bottom cap ($z = 0$).
pub const FACE_CYL_BOTTOM: u32 = 2;
/// Boundary tag for cylindrical top cap ($z = H$).
pub const FACE_CYL_TOP: u32 = 3;

/// Boundary tag for spherical outer shell ($r = R$).
pub const FACE_SPHERE_SHELL: u32 = 1;

/// First positive root of $J_0(x) = 0$ (cylindrical $\text{TM}_{010}$).
const BESSEL_J0_ROOT1: f64 = 2.404_825_557_695_772_8;

/// Smallest positive root of $\frac{d}{dx}[x j_1(x)] = 0$, i.e. $\tan x = \frac{x}{1-x^2}$
/// (spherical $\text{TM}_{011}$ dipole mode).
const SPHERE_TM011_ROOT: f64 = 2.743_707_269_992_269_1;

/// Local vertex triples of the 4 faces of `Tet4` (matching `ElemShape::Tet4.faces()`).
const TET_FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];

/// 6-point degree-4 symmetric Dunavant quadrature on a triangle (barycentric coords, weights sum to 1).
const TRI6_PTS: [[f64; 3]; 6] = [
    [0.816_847_572_980_459, 0.091_576_213_509_771, 0.091_576_213_509_771],
    [0.091_576_213_509_771, 0.816_847_572_980_459, 0.091_576_213_509_771],
    [0.091_576_213_509_771, 0.091_576_213_509_771, 0.816_847_572_980_459],
    [0.108_103_018_168_070, 0.445_948_490_915_965, 0.445_948_490_915_965],
    [0.445_948_490_915_965, 0.108_103_018_168_070, 0.445_948_490_915_965],
    [0.445_948_490_915_965, 0.445_948_490_915_965, 0.108_103_018_168_070],
];
const TRI6_WTS: [f64; 6] = [
    0.109_951_743_655_322,
    0.109_951_743_655_322,
    0.109_951_743_655_322,
    0.223_381_589_678_011,
    0.223_381_589_678_011,
    0.223_381_589_678_011,
];

/// 3-point degree-2 triangle edge-midpoint quadrature (exact for quadratic $|\mathbf{E}|^2$ on `Tri3`).
const TRI3_MID_PTS: [[f64; 3]; 3] = [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]];

/// Minimum element count before switching element-operator precomputation to `rayon`.
const PAR_ELEM_THRESHOLD: usize = 1024;

#[inline]
fn c_zero() -> C64 {
    C64::new(0.0, 0.0)
}

#[inline]
fn c_one() -> C64 {
    C64::new(1.0, 0.0)
}

#[inline]
fn c_j() -> C64 {
    C64::new(0.0, 1.0)
}

#[inline]
fn c_finite(z: C64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

#[inline]
fn dot3_rc(r: [f64; 3], c: [C64; 3]) -> C64 {
    c[0] * r[0] + c[1] * r[1] + c[2] * r[2]
}

#[inline]
fn dot3_conj_cc(a: [C64; 3], b: [C64; 3]) -> C64 {
    a[0].conj() * b[0] + a[1].conj() * b[1] + a[2].conj() * b[2]
}

#[inline]
fn cross3_rc(r: [f64; 3], c: [C64; 3]) -> [C64; 3] {
    [
        c[2] * r[1] - c[1] * r[2],
        c[0] * r[2] - c[2] * r[0],
        c[1] * r[0] - c[0] * r[1],
    ]
}

#[inline]
fn mat3_mul_c(m: [[C64; 3]; 3], v: [C64; 3]) -> [C64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn mat3_mul_r(m: [[C64; 3]; 3], v: [f64; 3]) -> [C64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn dot3_r_mat3_r(u: [f64; 3], m: [[C64; 3]; 3], v: [f64; 3]) -> C64 {
    let mv = mat3_mul_r(m, v);
    mv[0] * u[0] + mv[1] * u[1] + mv[2] * u[2]
}

#[inline]
fn dot3_r_diag_r(u: [f64; 3], d: [C64; 3], v: [f64; 3]) -> C64 {
    d[0] * (u[0] * v[0]) + d[1] * (u[1] * v[1]) + d[2] * (u[2] * v[2])
}

#[inline]
fn unit3_or_err(v: [f64; 3], label: &str) -> Result<[f64; 3], String> {
    let n = norm3(v);
    if !n.is_finite() || n <= 1e-15 {
        return Err(format!("{label} vector must be nonzero and finite"));
    }
    Ok(scale3(v, 1.0 / n))
}

#[inline]
fn orthonormal_uv(u_dir: [f64; 3], v_dir: [f64; 3]) -> Result<([f64; 3], [f64; 3]), String> {
    let u = unit3_or_err(u_dir, "port u_dir")?;
    let v_raw = sub3(v_dir, scale3(u, dot3(v_dir, u)));
    let v = unit3_or_err(v_raw, "port v_dir (orthogonal to u_dir)")?;
    Ok((u, v))
}

/// Exact cofactor inverse of a $3\times 3$ complex matrix (used for $\overline{\overline{\mu}}_r^{-1}$,
/// including gyrotropic Polder ferrite tensors).
pub fn invert_3x3_complex(m: [[C64; 3]; 3]) -> Result<[[C64; 3]; 3], String> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let scale = m
        .iter()
        .flat_map(|r| r.iter())
        .fold(0.0f64, |acc, z| acc.max(z.norm()));
    if !c_finite(det) || det.norm() <= 1e-18 * scale.powi(3).max(1e-300) {
        return Err("singular 3x3 complex permeability tensor".into());
    }
    let inv = c_one() / det;
    Ok([
        [c00 * inv, c10 * inv, c20 * inv],
        [c01 * inv, c11 * inv, c21 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ])
}

/// Canonical directed edge topology (`n0 < n1`) and element-edge incidence for a `Tet4` mesh.
#[derive(Clone, Debug)]
pub struct EdgeTopology {
    /// Canonical undirected edges `[n0, n1]` with `n0 < n1`, sorted lexicographically.
    pub edges: Vec<[u32; 2]>,
    /// Global edge indices for the 6 local edges (`TET_EDGES`) of each tetrahedron.
    pub elem_edges: Vec<[usize; 6]>,
    /// Orientation signs (`+1.0` if local `a -> b` matches `n0 < n1`, `-1.0` otherwise).
    pub elem_edge_signs: Vec<[f64; 6]>,
    /// True for edges lying on at least one exterior boundary face.
    pub boundary_edge_mask: Vec<bool>,
}

impl EdgeTopology {
    /// Build canonical edge numbering, element incidence, orientation signs, and boundary mask.
    pub fn build(tets: &[[u32; 4]], bfaces: &[BoundaryFace]) -> Self {
        let mut unique: Vec<[u32; 2]> = Vec::with_capacity(tets.len() * 2);
        for t in tets {
            for &[la, lb] in &TET_EDGES {
                let a = t[la];
                let b = t[lb];
                unique.push([a.min(b), a.max(b)]);
            }
        }
        unique.sort_unstable();
        unique.dedup();

        let lookup = |u: u32, v: u32| -> (usize, f64) {
            let (key, s) = if u < v { ([u, v], 1.0) } else { ([v, u], -1.0) };
            let idx = unique.binary_search(&key).expect("edge inserted");
            (idx, s)
        };

        let mut elem_edges = Vec::with_capacity(tets.len());
        let mut elem_edge_signs = Vec::with_capacity(tets.len());
        for t in tets {
            let mut ee = [0usize; 6];
            let mut es = [0.0f64; 6];
            for (m, &[la, lb]) in TET_EDGES.iter().enumerate() {
                let (idx, s) = lookup(t[la], t[lb]);
                ee[m] = idx;
                es[m] = s;
            }
            elem_edges.push(ee);
            elem_edge_signs.push(es);
        }

        let mut boundary_edge_mask = vec![false; unique.len()];
        for bf in bfaces {
            for &ei in &bf.edges {
                if ei < boundary_edge_mask.len() {
                    boundary_edge_mask[ei] = true;
                }
            }
        }

        Self { edges: unique, elem_edges, elem_edge_signs, boundary_edge_mask }
    }

    #[inline]
    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }

    /// Look up canonical edge `(u, v)`, returning `(edge_idx, orientation_sign)`.
    #[inline]
    pub fn find_edge(&self, u: u32, v: u32) -> Option<(usize, f64)> {
        let (key, s) = if u < v { ([u, v], 1.0) } else { ([v, u], -1.0) };
        self.edges.binary_search(&key).ok().map(|idx| (idx, s))
    }
}

/// Exterior triangular boundary face of a `Tet4` mesh with outward normal and edge incidence.
#[derive(Clone, Debug)]
pub struct BoundaryFace {
    /// Adjacent tetrahedron index.
    pub elem: usize,
    /// Local face index (`0..4`, matching `ElemShape::Tet4.faces()`).
    pub local_face: u8,
    /// Corner node indices oriented outward.
    pub nodes: [u32; 3],
    /// Boundary condition / port tag.
    pub face_tag: u32,
    /// Unit outward normal vector.
    pub normal: [f64; 3],
    /// Face area [m²].
    pub area: f64,
    /// Face centroid [m].
    pub centroid: [f64; 3],
    /// Local edge indices (`0..6` of `elem`) lying on this face.
    pub local_edges: [usize; 3],
    /// Global canonical edge indices of those 3 edges.
    pub edges: [usize; 3],
}

/// Conforming 3D `Tet4` mesh with region IDs, tagged exterior boundary faces, and canonical
/// Whitney 1-form edge topology.
#[derive(Clone, Debug)]
pub struct RfTetMesh {
    /// Vertex coordinates [m].
    pub nodes: Vec<[f64; 3]>,
    /// Positively oriented tetrahedra (vertex indices).
    pub tets: Vec<[u32; 4]>,
    /// Region identifier per tetrahedron (length equals `tets.len()`).
    pub region_id: Vec<u32>,
    /// Exterior boundary faces with outward normals, tags, and edge indices.
    pub bfaces: Vec<BoundaryFace>,
    /// Canonical edge topology and element-edge incidence.
    pub topology: EdgeTopology,
}

/// Orient tetrahedron corners so `det([p1 - p0, p2 - p0, p3 - p0]) > 0`.
#[inline]
fn orient_tet_positive(nodes: &[[f64; 3]], tet: &mut [u32; 4]) {
    let p0 = nodes[tet[0] as usize];
    let a = sub3(nodes[tet[1] as usize], p0);
    let b = sub3(nodes[tet[2] as usize], p0);
    let c = sub3(nodes[tet[3] as usize], p0);
    if dot3(a, cross3(b, c)) < 0.0 {
        tet.swap(2, 3);
    }
}

/// Dompierre et al. (1999) conforming 3-tetrahedron split of a triangular prism `(b0,b1,b2) -> (t0,t1,t2)`.
/// Rotating to the minimum bottom vertex ID and picking the diagonal by minimum vertex ID ensures
/// shared quadrilateral faces between adjacent prisms split identically.
#[inline]
fn split_prism_conforming(b0: u32, b1: u32, b2: u32, t0: u32, t1: u32, t2: u32) -> [[u32; 4]; 3] {
    let tri = [(b0, t0), (b1, t1), (b2, t2)];
    let mut mi = 0;
    if tri[1].0 < tri[mi].0 {
        mi = 1;
    }
    if tri[2].0 < tri[mi].0 {
        mi = 2;
    }
    let (a0, c0) = tri[mi];
    let (a1, c1) = tri[(mi + 1) % 3];
    let (a2, c2) = tri[(mi + 2) % 3];
    if a1.min(c2) < a2.min(c1) {
        [[a0, a1, a2, c2], [a0, a1, c2, c1], [a0, c1, c2, c0]]
    } else {
        [[a0, a1, a2, c1], [a0, a2, c2, c1], [a0, c1, c2, c0]]
    }
}

/// Extract exterior boundary faces, orient them outward, tag them via `tag_fn(centroid, normal)`,
/// and build canonical edge topology.
fn finalize_mesh<F>(
    nodes: Vec<[f64; 3]>,
    mut tets: Vec<[u32; 4]>,
    region_id: Vec<u32>,
    mut tag_fn: F,
) -> Result<RfTetMesh, String>
where
    F: FnMut([f64; 3], [f64; 3]) -> u32,
{
    if tets.is_empty() {
        return Err("RfTetMesh requires at least one tetrahedron".into());
    }
    if region_id.len() != tets.len() {
        return Err("region_id length must match tetrahedron count".into());
    }
    for t in &mut tets {
        orient_tet_positive(&nodes, t);
    }

    let mut fmap: HashMap<[u32; 3], Vec<(usize, u8, [u32; 3])>> = HashMap::with_capacity(tets.len() * 2);
    for (ei, t) in tets.iter().enumerate() {
        for (fi, &lf) in TET_FACES.iter().enumerate() {
            let vs = [t[lf[0]], t[lf[1]], t[lf[2]]];
            let mut key = vs;
            key.sort_unstable();
            fmap.entry(key).or_default().push((ei, fi as u8, vs));
        }
    }

    let mut raw_bfaces: Vec<BoundaryFace> = Vec::new();
    for (_key, entries) in fmap {
        if entries.len() != 1 {
            continue;
        }
        let (ei, local_face, mut vs) = entries[0];
        let t = tets[ei];
        let p0 = nodes[vs[0] as usize];
        let p1 = nodes[vs[1] as usize];
        let p2 = nodes[vs[2] as usize];
        let centroid = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
        let tet_centroid = scale3(
            add3(add3(nodes[t[0] as usize], nodes[t[1] as usize]), add3(nodes[t[2] as usize], nodes[t[3] as usize])),
            0.25,
        );
        let mut n = cross3(sub3(p1, p0), sub3(p2, p0));
        let dbl_area = norm3(n);
        if dbl_area <= 1e-24 {
            return Err("degenerate boundary face encountered in RfTetMesh".into());
        }
        n = scale3(n, 1.0 / dbl_area);
        if dot3(n, sub3(centroid, tet_centroid)) < 0.0 {
            n = scale3(n, -1.0);
            vs.swap(1, 2);
        }
        let area = 0.5 * dbl_area;
        let face_tag = tag_fn(centroid, n);
        let mut local_edges = [0usize; 3];
        let mut le_count = 0usize;
        for (m, &[la, lb]) in TET_EDGES.iter().enumerate() {
            let na = t[la];
            let nb = t[lb];
            let a_in = na == vs[0] || na == vs[1] || na == vs[2];
            let b_in = nb == vs[0] || nb == vs[1] || nb == vs[2];
            if a_in && b_in && le_count < 3 {
                local_edges[le_count] = m;
                le_count += 1;
            }
        }
        debug_assert_eq!(le_count, 3);
        raw_bfaces.push(BoundaryFace {
            elem: ei,
            local_face,
            nodes: vs,
            face_tag,
            normal: n,
            area,
            centroid,
            local_edges,
            edges: [0; 3],
        });
    }

    // Deterministic ordering by (elem, local_face).
    raw_bfaces.sort_by_key(|f| (f.elem, f.local_face));

    // Build edge topology first (temporarily without face edge indices), then populate face edges & mask.
    let mut topology = EdgeTopology::build(&tets, &[]);
    for bf in &mut raw_bfaces {
        let ee = topology.elem_edges[bf.elem];
        for (k, &le) in bf.local_edges.iter().enumerate() {
            let ge = ee[le];
            bf.edges[k] = ge;
            topology.boundary_edge_mask[ge] = true;
        }
    }

    Ok(RfTetMesh { nodes, tets, region_id, bfaces: raw_bfaces, topology })
}

impl RfTetMesh {
    /// Structured conforming `Tet4` mesh of `[0, lx] x [0, ly] x [0, lz]` obtained by splitting
    /// every brick into 6 Kuhn tetrahedra sharing the main diagonal so all adjacent face diagonals
    /// match identically.
    ///
    /// Boundary face tags: `FACE_X_MIN=1`, `FACE_X_MAX=2`, `FACE_Y_MIN=3`, `FACE_Y_MAX=4`,
    /// `FACE_Z_MIN=5`, `FACE_Z_MAX=6`.
    pub fn rectangular_box(lx: f64, ly: f64, lz: f64, nx: usize, ny: usize, nz: usize) -> Result<Self, String> {
        if !(lx > 0.0 && ly > 0.0 && lz > 0.0) || !lx.is_finite() || !ly.is_finite() || !lz.is_finite() {
            return Err("rectangular_box dimensions must be finite and positive".into());
        }
        if nx == 0 || ny == 0 || nz == 0 {
            return Err("rectangular_box subdivisions (nx, ny, nz) must be >= 1".into());
        }
        let nid = |i: usize, j: usize, k: usize| -> u32 { ((k * (ny + 1) + j) * (nx + 1) + i) as u32 };
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        for k in 0..=nz {
            let z = lz * (k as f64) / (nz as f64);
            for j in 0..=ny {
                let y = ly * (j as f64) / (ny as f64);
                for i in 0..=nx {
                    let x = lx * (i as f64) / (nx as f64);
                    nodes.push([x, y, z]);
                }
            }
        }
        const PERMS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let mut tets = Vec::with_capacity(nx * ny * nz * 6);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    for perm in &PERMS {
                        let mut v = [i, j, k];
                        let mut vs = [0u32; 4];
                        vs[0] = nid(v[0], v[1], v[2]);
                        for (s, &ax) in perm.iter().enumerate() {
                            v[ax] += 1;
                            vs[s + 1] = nid(v[0], v[1], v[2]);
                        }
                        tets.push(vs);
                    }
                }
            }
        }
        let region_id = vec![0u32; tets.len()];
        let tol_x = 1e-9 * lx;
        let tol_y = 1e-9 * ly;
        let tol_z = 1e-9 * lz;
        finalize_mesh(nodes, tets, region_id, |c, _n| {
            if c[0] <= tol_x {
                FACE_X_MIN
            } else if c[0] >= lx - tol_x {
                FACE_X_MAX
            } else if c[1] <= tol_y {
                FACE_Y_MIN
            } else if c[1] >= ly - tol_y {
                FACE_Y_MAX
            } else if c[2] <= tol_z {
                FACE_Z_MIN
            } else if c[2] >= lz - tol_z {
                FACE_Z_MAX
            } else {
                0
            }
        })
    }

    /// Conforming radial-wedge `Tet4` mesh of a circular cylinder centered on the `z`-axis over
    /// `z in [0, height]` with equal-area outer radius scaling so the polygonal cross-section
    /// matches $\pi R^2$ exactly (zero volume error).
    ///
    /// Uses Dompierre et al. (1999) prism-to-3-tet subdivision for guaranteed inter-element
    /// conformity. Boundary tags: `FACE_CYL_WALL=1`, `FACE_CYL_BOTTOM=2`, `FACE_CYL_TOP=3`.
    /// Use `nz >= 2` for accurate $\text{TM}_{010}$ eigenfrequencies.
    pub fn cylinder(radius: f64, height: f64, nr: usize, ntheta: usize, nz: usize) -> Result<Self, String> {
        if !(radius > 0.0 && height > 0.0) || !radius.is_finite() || !height.is_finite() {
            return Err("cylinder radius and height must be finite and positive".into());
        }
        if nr == 0 || ntheta < 6 || nz == 0 {
            return Err("cylinder requires nr >= 1, ntheta >= 6, nz >= 1".into());
        }
        let dth = 2.0 * PI / (ntheta as f64);
        // Scale outer radius so ntheta-gon area (0.5 * ntheta * r_eff^2 * sin(dth)) equals pi * R^2.
        let r_eff = radius * (dth / dth.sin()).sqrt();

        let mut nodes = Vec::with_capacity((nz + 1) * (1 + nr * ntheta));
        // Axis nodes: 0..=nz
        for iz in 0..=nz {
            nodes.push([0.0, 0.0, height * (iz as f64) / (nz as f64)]);
        }
        let ring_start = nz + 1;
        let rid = |ir: usize, it: usize, iz: usize| -> u32 {
            (ring_start + ((ir - 1) * ntheta + (it % ntheta)) * (nz + 1) + iz) as u32
        };
        for ir in 1..=nr {
            let r = r_eff * (ir as f64) / (nr as f64);
            for it in 0..ntheta {
                let th = dth * (it as f64);
                let (st, ct) = th.sin_cos();
                for iz in 0..=nz {
                    nodes.push([r * ct, r * st, height * (iz as f64) / (nz as f64)]);
                }
            }
        }

        let mut tets = Vec::with_capacity(nz * ntheta * (3 + 6 * (nr - 1)));
        for iz in 0..nz {
            for it in 0..ntheta {
                let it1 = (it + 1) % ntheta;
                // Center wedge prism around the axis.
                let tris_in = split_prism_conforming(
                    iz as u32,
                    rid(1, it, iz),
                    rid(1, it1, iz),
                    (iz + 1) as u32,
                    rid(1, it, iz + 1),
                    rid(1, it1, iz + 1),
                );
                tets.extend_from_slice(&tris_in);

                // Annular radial sectors split into two conforming prisms.
                for ir in 1..nr {
                    let p00 = rid(ir, it, iz);
                    let p10 = rid(ir + 1, it, iz);
                    let p11 = rid(ir + 1, it1, iz);
                    let p01 = rid(ir, it1, iz);
                    let q00 = rid(ir, it, iz + 1);
                    let q10 = rid(ir + 1, it, iz + 1);
                    let q11 = rid(ir + 1, it1, iz + 1);
                    let q01 = rid(ir, it1, iz + 1);
                    tets.extend_from_slice(&split_prism_conforming(p00, p10, p11, q00, q10, q11));
                    tets.extend_from_slice(&split_prism_conforming(p00, p11, p01, q00, q11, q01));
                }
            }
        }

        let region_id = vec![0u32; tets.len()];
        let tol_z = 1e-9 * height;
        finalize_mesh(nodes, tets, region_id, |c, _n| {
            if c[2] <= tol_z {
                FACE_CYL_BOTTOM
            } else if c[2] >= height - tol_z {
                FACE_CYL_TOP
            } else {
                FACE_CYL_WALL
            }
        })
    }

    /// Conforming concentric icosphere `Tet4` mesh of radius `radius` centered at the origin,
    /// uniformly scaled so its exact enclosed volume matches $\frac{4}{3}\pi R^3$.
    ///
    /// Uses `n_subdiv` icosahedral triangle subdivisions (`0..=4`; `1` gives 80 surface triangles,
    /// `2` gives 320) and `nr = (n_subdiv + 2).max(2)` concentric radial shells. Boundary tag is
    /// `FACE_SPHERE_SHELL = 1`.
    pub fn sphere(radius: f64, n_subdiv: usize) -> Result<Self, String> {
        let nr = (n_subdiv + 2).max(2);
        Self::sphere_with_shells(radius, n_subdiv, nr)
    }

    /// Same as [`Self::sphere`] with explicit control over the number of concentric radial shells `nr`.
    pub fn sphere_with_shells(radius: f64, n_subdiv: usize, nr: usize) -> Result<Self, String> {
        if !(radius > 0.0) || !radius.is_finite() {
            return Err("sphere radius must be finite and positive".into());
        }
        if n_subdiv > 4 {
            return Err("sphere n_subdiv > 4 exceeds practical Tet4 mesh budget".into());
        }
        if nr == 0 {
            return Err("sphere radial shell count nr must be >= 1".into());
        }

        let phi = 0.5 * (1.0 + 5.0f64.sqrt());
        let mut verts: Vec<[f64; 3]> = vec![
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ];
        for v in &mut verts {
            let n = norm3(*v);
            *v = scale3(*v, 1.0 / n);
        }
        let mut tris: Vec<[usize; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];

        for _ in 0..n_subdiv {
            let mut mid_cache: HashMap<(usize, usize), usize> = HashMap::new();
            let mut get_mid = |a: usize, b: usize, verts: &mut Vec<[f64; 3]>| -> usize {
                let key = (a.min(b), a.max(b));
                if let Some(&idx) = mid_cache.get(&key) {
                    return idx;
                }
                let m = add3(verts[a], verts[b]);
                let mn = norm3(m);
                let idx = verts.len();
                verts.push(scale3(m, 1.0 / mn));
                mid_cache.insert(key, idx);
                idx
            };
            let mut next_tris = Vec::with_capacity(tris.len() * 4);
            for &[a, b, c] in &tris {
                let ab = get_mid(a, b, &mut verts);
                let bc = get_mid(b, c, &mut verts);
                let ca = get_mid(c, a, &mut verts);
                next_tris.push([a, ab, ca]);
                next_tris.push([b, bc, ab]);
                next_tris.push([c, ca, bc]);
                next_tris.push([ab, bc, ca]);
            }
            tris = next_tris;
        }

        let ns = verts.len();
        let mut nodes = Vec::with_capacity(1 + nr * ns);
        nodes.push([0.0, 0.0, 0.0]);
        for ir in 1..=nr {
            let r = radius * (ir as f64) / (nr as f64);
            for &v in &verts {
                nodes.push(scale3(v, r));
            }
        }
        let sid = |ir: usize, iv: usize| -> u32 { (1 + (ir - 1) * ns + iv) as u32 };

        let mut tets = Vec::with_capacity(tris.len() * (1 + 3 * (nr - 1)));
        for &[a, b, c] in &tris {
            tets.push([0u32, sid(1, a), sid(1, b), sid(1, c)]);
            for ir in 1..nr {
                tets.extend_from_slice(&split_prism_conforming(
                    sid(ir, a),
                    sid(ir, b),
                    sid(ir, c),
                    sid(ir + 1, a),
                    sid(ir + 1, b),
                    sid(ir + 1, c),
                ));
            }
        }

        // Uniformly scale vertices to match exact sphere volume (4/3 pi R^3).
        let mut vol_sum = 0.0f64;
        for t in &tets {
            let p0 = nodes[t[0] as usize];
            let a = sub3(nodes[t[1] as usize], p0);
            let b = sub3(nodes[t[2] as usize], p0);
            let c = sub3(nodes[t[3] as usize], p0);
            vol_sum += dot3(a, cross3(b, c)).abs() / 6.0;
        }
        let target_vol = (4.0 / 3.0) * PI * radius.powi(3);
        let scale = (target_vol / vol_sum.max(1e-300)).cbrt();
        for p in &mut nodes {
            *p = scale3(*p, scale);
        }

        let region_id = vec![0u32; tets.len()];
        finalize_mesh(nodes, tets, region_id, |_c, _n| FACE_SPHERE_SHELL)
    }

    /// Adapt an arbitrary `Tet4` (or `Tet10` corner-extracted) [`crate::fe::Mesh`] into an
    /// [`RfTetMesh`], classifying exterior boundary faces using `tag_fn(centroid, outward_normal)`.
    pub fn from_fe_mesh<F>(mesh: &Mesh, tag_fn: F) -> Result<Self, String>
    where
        F: FnMut([f64; 3], [f64; 3]) -> u32,
    {
        match mesh.shape {
            ElemShape::Tet4 | ElemShape::Tet10 => {}
            other => {
                return Err(format!("RfTetMesh::from_fe_mesh requires Tet4 (or Tet10 corner) mesh, got {other:?}"));
            }
        }
        if mesh.elems.is_empty() {
            return Err("cannot build RfTetMesh from an empty fe::Mesh".into());
        }
        let n_nodes = mesh.nodes.len();
        let mut tets = Vec::with_capacity(mesh.elems.len());
        let mut region_id = Vec::with_capacity(mesh.elems.len());
        for (ei, e) in mesh.elems.iter().enumerate() {
            if e.len() < 4 {
                return Err(format!("element {ei} has fewer than 4 corner nodes"));
            }
            for &idx in &e[..4] {
                if idx as usize >= n_nodes {
                    return Err(format!("element {ei} references out-of-range node {idx}"));
                }
            }
            tets.push([e[0], e[1], e[2], e[3]]);
            region_id.push(mesh.elem_region_of(ei));
        }
        finalize_mesh(mesh.nodes.clone(), tets, region_id, tag_fn)
    }

    /// Assign tetrahedron region IDs using `f(elem_idx, centroid)`.
    pub fn set_region_by_fn<F>(&mut self, mut f: F)
    where
        F: FnMut(usize, [f64; 3]) -> u32,
    {
        for (ei, t) in self.tets.iter().enumerate() {
            let c = scale3(
                add3(
                    add3(self.nodes[t[0] as usize], self.nodes[t[1] as usize]),
                    add3(self.nodes[t[2] as usize], self.nodes[t[3] as usize]),
                ),
                0.25,
            );
            self.region_id[ei] = f(ei, c);
        }
    }

    /// Reassign exterior boundary face tags using `f(centroid, outward_normal)`.
    pub fn retag_boundaries<F>(&mut self, mut f: F)
    where
        F: FnMut([f64; 3], [f64; 3]) -> u32,
    {
        for bf in &mut self.bfaces {
            bf.face_tag = f(bf.centroid, bf.normal);
        }
    }

    /// Total enclosed mesh volume [m³].
    pub fn total_volume(&self) -> f64 {
        self.tets
            .iter()
            .map(|t| {
                let p0 = self.nodes[t[0] as usize];
                let a = sub3(self.nodes[t[1] as usize], p0);
                let b = sub3(self.nodes[t[2] as usize], p0);
                let c = sub3(self.nodes[t[3] as usize], p0);
                dot3(a, cross3(b, c)).abs() / 6.0
            })
            .sum()
    }

    /// Total exterior surface area [m²].
    pub fn total_surface_area(&self) -> f64 {
        self.bfaces.iter().map(|f| f.area).sum()
    }

    /// Bounding-box diagonal length [m].
    pub fn bounding_diag(&self) -> f64 {
        if self.nodes.is_empty() {
            return 1.0;
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &self.nodes {
            for d in 0..3 {
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d]);
            }
        }
        let d = sub3(hi, lo);
        norm3(d).max(1e-12)
    }
}

/// Interior conforming face shared between two distinct regions (for thin-sheet TBCs).
struct InteriorFace {
    elem: usize,
    local_edges: [usize; 3],
    edges: [usize; 3],
    normal: [f64; 3],
    area: f64,
}

fn find_interior_interface_faces(mesh: &RfTetMesh, reg_a: u32, reg_b: u32) -> Vec<InteriorFace> {
    let mut fmap: HashMap<[u32; 3], Vec<(usize, [u32; 3])>> = HashMap::new();
    for (ei, t) in mesh.tets.iter().enumerate() {
        let r = mesh.region_id[ei];
        if r != reg_a && r != reg_b {
            continue;
        }
        for &lf in &TET_FACES {
            let vs = [t[lf[0]], t[lf[1]], t[lf[2]]];
            let mut key = vs;
            key.sort_unstable();
            fmap.entry(key).or_default().push((ei, vs));
        }
    }
    let mut out = Vec::new();
    for (_key, entries) in fmap {
        if entries.len() != 2 {
            continue;
        }
        let (e0, vs) = entries[0];
        let (e1, _) = entries[1];
        if mesh.region_id[e0] == mesh.region_id[e1] {
            continue;
        }
        let p0 = mesh.nodes[vs[0] as usize];
        let p1 = mesh.nodes[vs[1] as usize];
        let p2 = mesh.nodes[vs[2] as usize];
        let n_raw = cross3(sub3(p1, p0), sub3(p2, p0));
        let dbl_area = norm3(n_raw);
        if dbl_area <= 1e-24 {
            continue;
        }
        let normal = scale3(n_raw, 1.0 / dbl_area);
        let t = mesh.tets[e0];
        let mut local_edges = [0usize; 3];
        let mut edges = [0usize; 3];
        let mut cnt = 0usize;
        for (m, &[la, lb]) in TET_EDGES.iter().enumerate() {
            let na = t[la];
            let nb = t[lb];
            let a_in = na == vs[0] || na == vs[1] || na == vs[2];
            let b_in = nb == vs[0] || nb == vs[1] || nb == vs[2];
            if a_in && b_in && cnt < 3 {
                local_edges[cnt] = m;
                edges[cnt] = mesh.topology.elem_edges[e0][m];
                cnt += 1;
            }
        }
        if cnt == 3 {
            out.push(InteriorFace { elem: e0, local_edges, edges, normal, area: 0.5 * dbl_area });
        }
    }
    out
}

/// Precomputed geometric quantities for a `Tet4` Whitney 1-form element.
struct ElemGeom {
    grads: [[f64; 3]; 4],
    curls: [[f64; 3]; 6],
    vol: f64,
    edges: [usize; 6],
    signs: [f64; 6],
}

fn precompute_elem_geoms(mesh: &RfTetMesh) -> Result<Vec<ElemGeom>, String> {
    let build_one = |ei: usize| -> Result<ElemGeom, String> {
        let t = mesh.tets[ei];
        let xe = [
            mesh.nodes[t[0] as usize],
            mesh.nodes[t[1] as usize],
            mesh.nodes[t[2] as usize],
            mesh.nodes[t[3] as usize],
        ];
        let (grads, vol) = tet4_grad_vol(xe)?;
        let edges = mesh.topology.elem_edges[ei];
        let signs = mesh.topology.elem_edge_signs[ei];
        let mut curls = [[0.0; 3]; 6];
        for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
            curls[m] = scale3(cross3(grads[ia], grads[ib]), 2.0 * signs[m]);
        }
        Ok(ElemGeom { grads, curls, vol, edges, signs })
    };
    if mesh.tets.len() >= PAR_ELEM_THRESHOLD {
        (0..mesh.tets.len()).into_par_iter().map(build_one).collect()
    } else {
        (0..mesh.tets.len()).map(build_one).collect()
    }
}

/// Exact closed-form Whitney 1-form `Tet4` curl-curl matrix $K_e$ and mass matrix $M_e$
/// for a full $3\times 3$ complex inverse permeability $\overline{\overline{\alpha}} = \overline{\overline{\mu}}^{-1}$
/// and complex diagonal permittivity $\overline{\overline{\beta}} = \operatorname{diag}(\beta_x, \beta_y, \beta_z)$
/// (Jin 2014, §8.3; Bossavit 1998, Ch. 5).
pub fn tet4_nedelec_curl_curl_mass(
    grads: &[[f64; 3]; 4],
    curls: &[[f64; 3]; 6],
    vol: f64,
    signs: &[f64; 6],
    mu_inv_3x3: [[C64; 3]; 3],
    eps_diag: [C64; 3],
) -> ([[C64; 6]; 6], [[C64; 6]; 6]) {
    let mut ke = [[c_zero(); 6]; 6];
    let mut me = [[c_zero(); 6]; 6];
    let v20 = vol / 20.0;
    for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
        let sm = signs[m];
        for (n, &[ic, idd]) in TET_EDGES.iter().enumerate() {
            let sn = signs[n];
            ke[m][n] = dot3_r_mat3_r(curls[m], mu_inv_3x3, curls[n]) * vol;
            if n >= m {
                let t1 = dot3_r_diag_r(grads[ib], eps_diag, grads[idd]) * (if ia == ic { 2.0 } else { 1.0 });
                let t2 = dot3_r_diag_r(grads[ib], eps_diag, grads[ic]) * (if ia == idd { 2.0 } else { 1.0 });
                let t3 = dot3_r_diag_r(grads[ia], eps_diag, grads[idd]) * (if ib == ic { 2.0 } else { 1.0 });
                let t4 = dot3_r_diag_r(grads[ia], eps_diag, grads[ic]) * (if ib == idd { 2.0 } else { 1.0 });
                let val = (t1 - t2 - t3 + t4) * (sm * sn * v20);
                me[m][n] = val;
                me[n][m] = val;
            }
        }
    }
    (ke, me)
}

/// Exact closed-form boundary face tangential mass matrix
/// $B_{f,ij} = \int_f (\hat{\mathbf{n}}\times\mathbf{N}_i)\cdot(\hat{\mathbf{n}}\times\mathbf{N}_j)\,dS$
/// for the 3 local edges of a `Tet4` face (symmetric positive semidefinite).
pub fn face_tangential_mass(
    grads: &[[f64; 3]; 4],
    normal: [f64; 3],
    area: f64,
    local_edges: [usize; 3],
    signs: &[f64; 6],
) -> [[f64; 3]; 3] {
    let mut gt = [[0.0f64; 3]; 4];
    for k in 0..4 {
        gt[k] = cross3(normal, grads[k]);
    }
    let a12 = area / 12.0;
    let mut bf = [[0.0f64; 3]; 3];
    for i in 0..3 {
        let mi = local_edges[i];
        let [ia, ib] = TET_EDGES[mi];
        let si = signs[mi];
        for j in i..3 {
            let mj = local_edges[j];
            let [ic, idd] = TET_EDGES[mj];
            let sj = signs[mj];
            let t1 = (if ia == ic { 2.0 } else { 1.0 }) * dot3(gt[ib], gt[idd]);
            let t2 = (if ia == idd { 2.0 } else { 1.0 }) * dot3(gt[ib], gt[ic]);
            let t3 = (if ib == ic { 2.0 } else { 1.0 }) * dot3(gt[ia], gt[idd]);
            let t4 = (if ib == idd { 2.0 } else { 1.0 }) * dot3(gt[ia], gt[ic]);
            let v = si * sj * a12 * (t1 - t2 - t3 + t4);
            bf[i][j] = v;
            bf[j][i] = v;
        }
    }
    bf
}

/// Evaluate Whitney 1-form basis vector $\mathbf{N}_m$ at barycentric coordinates `lam`.
#[inline]
fn eval_nedelec_basis(grads: &[[f64; 3]; 4], signs: &[f64; 6], local_edge: usize, lam: [f64; 4]) -> [f64; 3] {
    let [ia, ib] = TET_EDGES[local_edge];
    scale3(sub3(scale3(grads[ib], lam[ia]), scale3(grads[ia], lam[ib])), signs[local_edge])
}

/// Evaluate complex phasor $\mathbf{E}$ [V/m] inside a `Tet4` element at barycentric coordinates `lam`.
#[inline]
fn eval_e_tet_c(ge: &ElemGeom, e_edges: &[C64], lam: [f64; 4]) -> [C64; 3] {
    let mut e = [c_zero(); 3];
    for m in 0..6 {
        let nm = eval_nedelec_basis(&ge.grads, &ge.signs, m, lam);
        let coef = e_edges[ge.edges[m]];
        e[0] += coef * nm[0];
        e[1] += coef * nm[1];
        e[2] += coef * nm[2];
    }
    e
}

/// Evaluate real mode $\mathbf{E}$ [V/m] inside a `Tet4` element at barycentric coordinates `lam`.
#[inline]
fn eval_e_tet_r(ge: &ElemGeom, e_edges: &[f64], lam: [f64; 4]) -> [f64; 3] {
    let mut e = [0.0f64; 3];
    for m in 0..6 {
        let nm = eval_nedelec_basis(&ge.grads, &ge.signs, m, lam);
        let coef = e_edges[ge.edges[m]];
        e[0] += coef * nm[0];
        e[1] += coef * nm[1];
        e[2] += coef * nm[2];
    }
    e
}

/// Evaluate constant element $\nabla\times\mathbf{E}$ [V/m²] (complex).
#[inline]
fn eval_curl_e_tet_c(ge: &ElemGeom, e_edges: &[C64]) -> [C64; 3] {
    let mut c = [c_zero(); 3];
    for m in 0..6 {
        let coef = e_edges[ge.edges[m]];
        c[0] += coef * ge.curls[m][0];
        c[1] += coef * ge.curls[m][1];
        c[2] += coef * ge.curls[m][2];
    }
    c
}

/// Evaluate constant element $\nabla\times\mathbf{E}$ [V/m²] (real).
#[inline]
fn eval_curl_e_tet_r(ge: &ElemGeom, e_edges: &[f64]) -> [f64; 3] {
    let mut c = [0.0f64; 3];
    for m in 0..6 {
        let coef = e_edges[ge.edges[m]];
        c[0] += coef * ge.curls[m][0];
        c[1] += coef * ge.curls[m][1];
        c[2] += coef * ge.curls[m][2];
    }
    c
}

/// Backing condition behind an exterior thin-sheet Transition Boundary Condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TbcBacking {
    /// Free space ($Y_0 = 1/\eta_0$) behind side 2.
    FreeSpace,
    /// Perfect electric conductor ($\mathbf{E}_{t,2} = 0$) behind side 2.
    Pec,
    /// Perfect magnetic conductor ($\mathbf{H}_{t,2} = 0$) behind side 2.
    Pmc,
}

/// Incident uniform plane wave $\mathbf{E}^{\text{inc}}(\mathbf{r}) = \mathbf{E}_0 e^{-j k_0 \hat{\mathbf{k}}\cdot\mathbf{r}}$
/// under $e^{+j\omega t}$ phasor convention.
#[derive(Clone, Copy, Debug)]
pub struct PlaneWave {
    /// Complex peak phasor electric field vector $\mathbf{E}_0$ [V/m].
    pub e0: [C64; 3],
    /// Propagation direction vector $\hat{\mathbf{k}}$ (normalized internally).
    pub k_dir: [f64; 3],
}

/// Exterior boundary condition or port excitation assigned to a `face_tag`.
#[derive(Clone, Debug)]
pub enum RfBoundaryBc {
    /// Perfect electric conductor: $\hat{\mathbf{n}}\times\mathbf{E} = 0$.
    Pec,
    /// Perfect magnetic conductor: $\hat{\mathbf{n}}\times\mathbf{H} = 0$ (homogeneous natural Neumann).
    Pmc,
    /// Leontovich surface impedance boundary condition: $\mathbf{E}_t = Z_s (\mathbf{H}\times\hat{\mathbf{n}})$.
    Impedance { z_s: C64 },
    /// 1st-order Silver–Müller absorbing / scattering BC with optional incident plane wave.
    SilverMuller { e_inc: Option<PlaneWave> },
    /// Thin-sheet Transition Boundary Condition (Senior & Volakis 1995; Jin 2014, §9.3).
    Transition { sheet: TransitionSheet, backing: TbcBacking },
    /// Uniform rectangular lumped port of width `width` (along `u_dir`) and gap `height` (along `v_dir`).
    LumpedPort {
        port_id: usize,
        origin: [f64; 3],
        u_dir: [f64; 3],
        v_dir: [f64; 3],
        width: f64,
        height: f64,
        z0: f64,
        v_inc: C64,
    },
    /// Rectangular waveguide $\text{TE}_{10}$ wave port with broad wall `width_a` along `u_dir`
    /// and height `height_b` along `v_dir` ($\mathbf{E}$ polarized along `v_dir`).
    WaveguideTe10Port {
        port_id: usize,
        origin: [f64; 3],
        u_dir: [f64; 3],
        v_dir: [f64; 3],
        width_a: f64,
        height_b: f64,
        eps_r: C64,
        mu_r: C64,
        incident_amp: C64,
    },
}

impl RfBoundaryBc {
    /// Convenience constructor for a Leontovich IBC from an [`RfMaterial`] at `(freq_hz, temp_k)`.
    pub fn impedance_from_material(mat: &RfMaterial, freq_hz: f64, temp_k: f64) -> Self {
        Self::Impedance { z_s: mat.surface_impedance(freq_hz, temp_k) }
    }
}

/// Interior conforming thin-sheet Transition Boundary Condition placed on the shared interface
/// between `region_a` and `region_b` (continuous tangential $\mathbf{E}_t$, jump in $\mathbf{H}_t$).
#[derive(Clone, Debug)]
pub struct InteriorTbc {
    pub region_a: u32,
    pub region_b: u32,
    pub sheet: TransitionSheet,
}

/// Per-region material, temperature, and optional 3D UPML coordinate stretching `[sx, sy, sz]`.
///
/// Under $e^{+j\omega t}$, passive UPML stretching factors take the form
/// $s_i = \kappa_i - j \sigma_i / (\omega \varepsilon_0)$ with $\kappa_i \ge 1, \sigma_i \ge 0$
/// (Gedney 1996; Jin 2014, §9.4.3).
#[derive(Clone, Debug)]
pub struct RfRegionSpec {
    pub material: RfMaterial,
    pub temp_k: f64,
    /// Optional uniaxial PML coordinate stretching `[sx, sy, sz]`.
    pub upml: Option<[C64; 3]>,
}

impl RfRegionSpec {
    pub fn new(material: RfMaterial, temp_k: f64) -> Self {
        Self { material, temp_k, upml: None }
    }

    pub fn vacuum() -> Self {
        Self { material: RfMaterial::vacuum(), temp_k: 293.15, upml: None }
    }
}

/// Polynomial UPML coordinate stretching factor helper (Gedney 1996; Jin 2014, Eq. 9.106).
pub fn upml_stretch_factor(coord: f64, pml_start: f64, thickness: f64, order: u32, kappa_max: f64, sigma_max: f64, omega: f64) -> C64 {
    if thickness <= 0.0 || coord <= pml_start {
        return c_one();
    }
    let u = ((coord - pml_start) / thickness).clamp(0.0, 1.0).powi(order as i32);
    let kappa = 1.0 + (kappa_max - 1.0).max(0.0) * u;
    let sig_term = sigma_max.max(0.0) * u / (omega.max(1.0) * EPS0);
    C64::new(kappa, -sig_term)
}

/// Optimal polynomial-graded PML peak conductivity $\sigma_{\max}$ [S/m] for desired normal-incidence
/// reflection coefficient `r0` (e.g. `1e-4`), thickness `d_m` [m], order `m`, and background `eps_r`
/// (Gedney 1996, Eq. 31).
pub fn upml_sigma_max_optimal(thickness_m: f64, order: u32, r0: f64, eps_r: f64) -> f64 {
    let d = thickness_m.max(1e-9);
    let m = order as f64;
    let r = r0.clamp(1e-12, 0.5);
    -(m + 1.0) * r.ln() / (2.0 * (ETA0 / eps_r.max(1e-6).sqrt()) * d)
}

/// Build the UPML constitutive tensors $(\overline{\overline{\mu}}_{\text{PML}}^{-1}, \overline{\overline{\varepsilon}}_{\text{PML}})$
/// given base complex tensors and coordinate stretching `[sx, sy, sz]`.
fn apply_upml(
    mu_inv: [[C64; 3]; 3],
    eps_diag: [C64; 3],
    stretch: Option<[C64; 3]>,
) -> ([[C64; 3]; 3], [C64; 3]) {
    let Some([sx, sy, sz]) = stretch else {
        return (mu_inv, eps_diag);
    };
    let s = [sx, sy, sz];
    let s_prod = sx * sy * sz;
    let lam = [sy * sz / sx, sz * sx / sy, sx * sy / sz];
    let eps_p = [eps_diag[0] * lam[0], eps_diag[1] * lam[1], eps_diag[2] * lam[2]];
    // Exact complex-coordinate Jacobian pullback: mu_PML^{-1} = (1 / det J) J mu^{-1} J
    let mu_inv_p = [
        [
            mu_inv[0][0] * (s[0] * s[0]) / s_prod,
            mu_inv[0][1] * (s[0] * s[1]) / s_prod,
            mu_inv[0][2] * (s[0] * s[2]) / s_prod,
        ],
        [
            mu_inv[1][0] * (s[1] * s[0]) / s_prod,
            mu_inv[1][1] * (s[1] * s[1]) / s_prod,
            mu_inv[1][2] * (s[1] * s[2]) / s_prod,
        ],
        [
            mu_inv[2][0] * (s[2] * s[0]) / s_prod,
            mu_inv[2][1] * (s[2] * s[1]) / s_prod,
            mu_inv[2][2] * (s[2] * s[2]) / s_prod,
        ],
    ];
    (mu_inv_p, eps_p)
}

/// Effective admittance $Y_{\text{eff}}$ [S] of an exterior thin-sheet TBC.
fn exterior_tbc_admittance(sheet: &TransitionSheet, backing: TbcBacking, freq_hz: f64, temp_k: f64) -> C64 {
    let (ys, yt) = sheet.admittances(freq_hz, temp_k);
    match backing {
        TbcBacking::Pec => ys,
        TbcBacking::Pmc => {
            if ys.norm() > 1e-30 {
                ys - (yt * yt) / ys
            } else {
                c_zero()
            }
        }
        TbcBacking::FreeSpace => {
            let y0 = C64::new(1.0 / ETA0, 0.0);
            let denom = ys + y0;
            if denom.norm() > 1e-30 {
                ys - (yt * yt) / denom
            } else {
                ys
            }
        }
    }
}

/// Build effective real symmetric $\overline{\overline{\mu}}_r^{-1}$ and real diagonal
/// $\operatorname{Re}(\overline{\overline{\varepsilon}}_r)$ for the lossless eigenproblem.
fn region_lossless_tensors(spec: &RfRegionSpec, ref_freq_hz: f64) -> Result<([[f64; 3]; 3], [f64; 3]), String> {
    let er_c = spec.material.eps_r_diag(ref_freq_hz, spec.temp_k);
    let er = [er_c[0].re.max(1e-6), er_c[1].re.max(1e-6), er_c[2].re.max(1e-6)];
    let mu_inv_c = invert_3x3_complex(spec.material.mu_tensor_3x3(ref_freq_hz))?;
    let mut mu_inv = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            mu_inv[i][j] = 0.5 * (mu_inv_c[i][j].re + mu_inv_c[j][i].re);
        }
    }
    Ok((mu_inv, er))
}

/// Options for [`solve_cavity_eigenmodes`].
#[derive(Clone, Debug)]
pub struct CavityOptions {
    /// Number of lowest nonzero physical modes to compute.
    pub n_modes: usize,
    /// Optional target frequency [Hz] for shifted interior mode search (default `None` finds the lowest modes).
    pub target_freq_hz: Option<f64>,
    /// Lossy conductor wall materials keyed by `face_tag` (used for wall-loss $Q_c$ and complex IBC Newton refinement).
    /// Boundary tags absent from both `wall_tags` and `pmc_tags` are treated as lossless PEC.
    pub wall_tags: BTreeMap<u32, RfMaterial>,
    /// Boundary tags assigned homogeneous Neumann PMC ($\hat{\mathbf{n}}\times\mathbf{H} = 0$, e.g. symmetry planes).
    pub pmc_tags: Vec<u32>,
    /// Temperature [K] for material evaluation (default `293.15` K).
    pub temp_k: f64,
    /// Relative residual tolerance for the subspace eigensolver.
    pub tol: f64,
    /// Maximum subspace iterations.
    pub max_iter: usize,
    /// When `true`, refines each mode against the lossy quadratic IBC eigenproblem
    /// $(K + j k \eta_0 B_Y - k^2 M) e = 0$ via complex Newton iteration to obtain exact
    /// $f_{\text{complex}} = f_r + j f_i$ and $Q_{\text{complex}} = f_r / (2 f_i)$.
    pub refine_complex_q: bool,
}

impl Default for CavityOptions {
    fn default() -> Self {
        Self {
            n_modes: 1,
            target_freq_hz: None,
            wall_tags: BTreeMap::new(),
            pmc_tags: Vec::new(),
            temp_k: 293.15,
            tol: 1e-9,
            max_iter: 300,
            refine_complex_q: false,
        }
    }
}

/// One physical resonant cavity mode returned by [`solve_cavity_eigenmodes`].
#[derive(Clone, Debug)]
pub struct CavityMode {
    /// Lossless resonant frequency $f_0 = c_0 k_0 / (2\pi)$ [Hz].
    pub freq_hz: f64,
    /// Free-space resonant wavenumber $k_0$ [rad/m].
    pub k0_rad_m: f64,
    /// Real edge circulation vector over all canonical edges [V], normalized to `stored_energy_j = 1.0`.
    pub e_edges: Vec<f64>,
    /// Total time-averaged stored energy $W_{\text{tot}} = W_e + W_m$ [J].
    pub stored_energy_j: f64,
    /// Time-averaged conductor wall loss power $P_{\text{wall}} = \frac{1}{2} \sum R_s A_f |\mathbf{H}_t|^2$ [W].
    pub p_wall_w: f64,
    /// Time-averaged dielectric/conductive/magnetic volume loss power [W].
    pub p_dielectric_w: f64,
    /// Conductor wall-loss quality factor $Q_c = \omega_0 W_{\text{tot}} / P_{\text{wall}}$ (`inf` if lossless walls).
    pub q_c: f64,
    /// Volume dielectric/magnetic quality factor $Q_d = \omega_0 W_{\text{tot}} / P_d$ (`inf` if lossless volume).
    pub q_d: f64,
    /// Total quality factor $Q = (Q_c^{-1} + Q_d^{-1})^{-1}$.
    pub q_total: f64,
    /// Complex resonant frequency $f_r + j f_i$ [Hz] from Newton refinement (when `refine_complex_q = true`).
    pub complex_freq_hz: Option<C64>,
    /// Complex quality factor $Q_{\text{complex}} = f_r / (2 f_i)$ from Newton refinement.
    pub q_complex: Option<f64>,
    /// Final relative residual of the lossy quadratic eigenproblem after Newton refinement.
    pub complex_residual: Option<f64>,
    /// Lossy complex eigenmode edge vector [V] from Newton refinement.
    pub e_complex_edges: Option<Vec<C64>>,
}

/// Result of [`solve_cavity_eigenmodes`].
#[derive(Clone, Debug)]
pub struct CavityEigenResult {
    pub modes: Vec<CavityMode>,
    pub iterations: usize,
    pub max_residual: f64,
    pub n_free_edges: usize,
    pub n_deflated_vertices: usize,
}

/// Analytic fundamental $\text{TE}_{101}$ frequency [Hz] and copper-style wall-loss $Q_c$ of an
/// air-filled rectangular cavity of dimensions `(a, b, d)` [m] with $\mathbf{E}$ along `b`
/// and wall conductivity `sigma` [S/m] (Pozar 2011, Eq. 6.45).
pub fn analytic_rect_cavity_te101(a: f64, b: f64, d: f64, sigma: f64) -> (f64, f64) {
    let f0 = 0.5 * C0 * (1.0 / (a * a) + 1.0 / (d * d)).sqrt();
    if sigma <= 0.0 {
        return (f0, f64::INFINITY);
    }
    let rs = (PI * f0 * MU0 / sigma).sqrt();
    let a2d2 = a * a + d * d;
    let q = (PI * ETA0 / (2.0 * rs)) * (b * a2d2.powf(1.5)) / (2.0 * b * (a.powi(3) + d.powi(3)) + a * d * a2d2);
    (f0, q)
}

/// Analytic fundamental $\text{TM}_{010}$ frequency [Hz] and wall-loss $Q_c$ of an air-filled
/// circular cylindrical cavity of radius `r` [m], height `h` [m], and wall conductivity `sigma`
/// [S/m] (Pozar 2011, Eq. 6.53).
pub fn analytic_cyl_cavity_tm010(r: f64, h: f64, sigma: f64) -> (f64, f64) {
    let f0 = C0 * BESSEL_J0_ROOT1 / (2.0 * PI * r);
    if sigma <= 0.0 {
        return (f0, f64::INFINITY);
    }
    let rs = (PI * f0 * MU0 / sigma).sqrt();
    let q = BESSEL_J0_ROOT1 * ETA0 / (2.0 * rs * (1.0 + r / h));
    (f0, q)
}

/// Analytic fundamental $\text{TM}_{011}$ (dipole) frequency [Hz] and wall-loss $Q_c$ of an
/// air-filled spherical cavity of radius `r` [m] and wall conductivity `sigma` [S/m]
/// (Harrington 2001, §6-6): $Q_c = (R / \delta_s)(1 - 2 / {x_{11}'}^2)$.
pub fn analytic_sphere_cavity_tm011(r: f64, sigma: f64) -> (f64, f64) {
    let x = SPHERE_TM011_ROOT;
    let f0 = C0 * x / (2.0 * PI * r);
    if sigma <= 0.0 {
        return (f0, f64::INFINITY);
    }
    let delta_s = (1.0 / (PI * f0 * MU0 * sigma)).sqrt();
    let q = (r / delta_s) * (1.0 - 2.0 / (x * x));
    (f0, q)
}

/// Solve the 3D lossless cavity eigenproblem $K e = k_0^2 M e$ with exact discrete gradient deflation
/// $w \leftarrow w - G (G^T M G)^{-1} G^T M w$, evaluate conductor wall-loss $Q_c$ and dielectric $Q_d$,
/// and optionally refine each mode via complex Newton iteration on the lossy quadratic IBC
/// eigenproblem $(K + j k \eta_0 B_Y - k^2 M) e = 0$.
///
/// For gyrotropic Polder ferrites, the initial real eigenproblem uses the symmetric real part of
/// $\overline{\overline{\mu}}_r^{-1}$; enabling `refine_complex_q` includes the full complex
/// gyrotropic tensor.
pub fn solve_cavity_eigenmodes(
    mesh: &RfTetMesh,
    regions: &BTreeMap<u32, RfRegionSpec>,
    opts: &CavityOptions,
) -> Result<CavityEigenResult, String> {
    if opts.n_modes == 0 {
        return Ok(CavityEigenResult {
            modes: Vec::new(),
            iterations: 0,
            max_residual: 0.0,
            n_free_edges: 0,
            n_deflated_vertices: 0,
        });
    }
    let geoms = precompute_elem_geoms(mesh)?;
    let n_edges = mesh.topology.n_edges();
    let n_nodes = mesh.nodes.len();
    let ref_freq = opts.target_freq_hz.unwrap_or_else(|| C0 / (2.0 * mesh.bounding_diag()));
    let default_region = RfRegionSpec { material: RfMaterial::vacuum(), temp_k: opts.temp_k, upml: None };

    // Identify PEC boundary edges and vertices (everything not in pmc_tags).
    let mut edge_fixed = vec![false; n_edges];
    let mut node_pec = vec![false; n_nodes];
    for bf in &mesh.bfaces {
        if opts.pmc_tags.contains(&bf.face_tag) {
            continue;
        }
        for &e in &bf.edges {
            edge_fixed[e] = true;
        }
        for &v in &bf.nodes {
            node_pec[v as usize] = true;
        }
    }

    let mut edge_map = vec![u32::MAX; n_edges];
    let mut n_free = 0u32;
    for (e, &fixed) in edge_fixed.iter().enumerate() {
        if !fixed {
            edge_map[e] = n_free;
            n_free += 1;
        }
    }
    let n_free_usize = n_free as usize;
    if n_free_usize == 0 {
        return Err("no free edges remain after enforcing cavity PEC boundary conditions".into());
    }

    // Track free vertices that touch at least one free edge so G^T M G is strictly SPD.
    let mut node_has_free_edge = vec![false; n_nodes];
    for (e, &[u, v]) in mesh.topology.edges.iter().enumerate() {
        if !edge_fixed[e] {
            node_has_free_edge[u as usize] = true;
            node_has_free_edge[v as usize] = true;
        }
    }
    let mut node_map = vec![u32::MAX; n_nodes];
    let mut n_vf = 0u32;
    for v in 0..n_nodes {
        if !node_pec[v] && node_has_free_edge[v] {
            node_map[v] = n_vf;
            n_vf += 1;
        }
    }
    let n_vf_usize = n_vf as usize;

    // Precompute lossless region tensors.
    let mut reg_lossless: BTreeMap<u32, ([[f64; 3]; 3], [f64; 3])> = BTreeMap::new();
    for &rid in &mesh.region_id {
        if !reg_lossless.contains_key(&rid) {
            let spec = regions.get(&rid).unwrap_or(&default_region);
            reg_lossless.insert(rid, region_lossless_tensors(spec, ref_freq)?);
        }
    }

    // Assemble reduced real symmetric K and M triplets (and track diagonal sums for shift scaling).
    let mut k_trips: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 36);
    let mut m_trips: Vec<(u32, u32, f64)> = Vec::with_capacity(mesh.tets.len() * 36);
    let mut k_diag = vec![0.0f64; n_free_usize];
    let mut m_diag = vec![0.0f64; n_free_usize];
    for (ei, ge) in geoms.iter().enumerate() {
        let (mu_inv, er) = reg_lossless[&mesh.region_id[ei]];
        let mu_inv_c = [
            [C64::new(mu_inv[0][0], 0.0), C64::new(mu_inv[0][1], 0.0), C64::new(mu_inv[0][2], 0.0)],
            [C64::new(mu_inv[1][0], 0.0), C64::new(mu_inv[1][1], 0.0), C64::new(mu_inv[1][2], 0.0)],
            [C64::new(mu_inv[2][0], 0.0), C64::new(mu_inv[2][1], 0.0), C64::new(mu_inv[2][2], 0.0)],
        ];
        let er_c = [C64::new(er[0], 0.0), C64::new(er[1], 0.0), C64::new(er[2], 0.0)];
        let (ke, me) = tet4_nedelec_curl_curl_mass(&ge.grads, &ge.curls, ge.vol, &ge.signs, mu_inv_c, er_c);
        for m in 0..6 {
            let rm = edge_map[ge.edges[m]];
            if rm == u32::MAX {
                continue;
            }
            for n in 0..6 {
                let rn = edge_map[ge.edges[n]];
                if rn == u32::MAX {
                    continue;
                }
                let kv = ke[m][n].re;
                let mv = me[m][n].re;
                k_trips.push((rm, rn, kv));
                m_trips.push((rm, rn, mv));
                if rm == rn {
                    k_diag[rm as usize] += kv;
                    m_diag[rm as usize] += mv;
                }
            }
        }
    }

    // Build discrete gradient deflation operator G (n_free x n_vf) and L = G^T M G.
    let mc = Csr::from_triplets(n_free_usize, &m_trips);
    let mut grad_trips: Vec<(u32, u32, f64)> = Vec::new();
    let mut gt_trips: Vec<(u32, u32, f64)> = Vec::new();
    let mut by_edge: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n_free_usize];
    if n_vf_usize > 0 {
        for (e, &[u, v]) in mesh.topology.edges.iter().enumerate() {
            let re = edge_map[e];
            if re == u32::MAX {
                continue;
            }
            let mu = node_map[u as usize];
            if mu != u32::MAX {
                grad_trips.push((re, mu, -1.0));
                gt_trips.push((mu, re, -1.0));
                by_edge[re as usize].push((mu, -1.0));
            }
            let mv = node_map[v as usize];
            if mv != u32::MAX {
                grad_trips.push((re, mv, 1.0));
                gt_trips.push((mv, re, 1.0));
                by_edge[re as usize].push((mv, 1.0));
            }
        }
    }
    let g_csr = Csr::from_triplets(n_free_usize, &grad_trips);
    let gt_csr = Csr::from_triplets(n_vf_usize, &gt_trips);
    let l_solver = if n_vf_usize > 0 {
        let mut mg_trips: Vec<(u32, u32, f64)> = Vec::new();
        for i in 0..n_free_usize {
            for p in mc.row_ptr[i]..mc.row_ptr[i + 1] {
                let e2 = mc.col[p] as usize;
                let mv = mc.val[p];
                for &(v, s) in &by_edge[e2] {
                    mg_trips.push((i as u32, v, mv * s));
                }
            }
        }
        let mg_csr = Csr::from_triplets(n_free_usize, &mg_trips);
        let mut l_trips: Vec<(u32, u32, f64)> = Vec::new();
        for i in 0..n_free_usize {
            for &(v1, s1) in &by_edge[i] {
                for p in mg_csr.row_ptr[i]..mg_csr.row_ptr[i + 1] {
                    l_trips.push((v1, mg_csr.col[p], s1 * mg_csr.val[p]));
                }
            }
        }
        Some(DirectSolver::factor(n_vf_usize, &l_trips, true)?)
    } else {
        None
    };

    let deflate = |w: &mut [f64]| {
        let Some(ref ls) = l_solver else {
            return;
        };
        let mw = mc.mul(w);
        let rhs = gt_csr.mul(&mw);
        let y = ls.solve(&rhs);
        let gy = g_csr.mul(&y);
        for (wi, gi) in w.iter_mut().zip(gy) {
            *wi -= gi;
        }
    };

    let l_diag = mesh.bounding_diag();
    let sigma = match opts.target_freq_hz {
        Some(f_t) if f_t > 0.0 => {
            let k_t = 2.0 * PI * f_t / C0;
            k_t * k_t
        }
        _ => {
            let raw_scale = k_diag.iter().sum::<f64>() / m_diag.iter().sum::<f64>().max(1e-300);
            let k_geom = (PI / l_diag).powi(2);
            -(1e-3 * raw_scale).max(1e-4 * k_geom)
        }
    };

    let eig = sym_eigs(
        n_free_usize,
        &k_trips,
        &m_trips,
        opts.n_modes,
        sigma,
        l_solver.as_ref().map(|_| &deflate as &dyn Fn(&mut [f64])),
        opts.tol.max(1e-13),
        opts.max_iter.max(50),
    )?;

    // Precompute variational surface-flux operators (B_S, K_bf, M_bf) once for lossy IBC walls.
    // By first-order perturbation of the IBC quadratic eigenproblem (K + j k eta0 Y_s B - k^2 M) e = 0,
    // the exact leading-order surface power loss is P_wall = 0.5 * sum_f R_s,f * (h_f^T B_f h_f)
    // with B_S h_S = g_S = [(K - k0^2 M) e_0]_S / (k0 eta0), matching complex IBC refinement
    // and avoiding the interior shift of piecewise-constant element curl(E) on coarse/curved walls.
    let mut ibc_edge_fixed = vec![false; n_edges];
    let mut has_any_lossy_wall = false;
    for bf in &mesh.bfaces {
        if opts.pmc_tags.contains(&bf.face_tag) {
            continue;
        }
        let is_ibc = opts
            .wall_tags
            .get(&bf.face_tag)
            .is_some_and(|m| m.sigma_at(opts.temp_k) > 0.0);
        if is_ibc {
            has_any_lossy_wall = true;
        } else {
            for &e in &bf.edges {
                ibc_edge_fixed[e] = true;
            }
        }
    }
    let mut ibc_edge_map = vec![usize::MAX; n_edges];
    let mut n_ibc = 0usize;
    if has_any_lossy_wall {
        for bf in &mesh.bfaces {
            let is_ibc = opts
                .wall_tags
                .get(&bf.face_tag)
                .is_some_and(|m| m.sigma_at(opts.temp_k) > 0.0);
            if !is_ibc {
                continue;
            }
            for &e in &bf.edges {
                if edge_fixed[e] && !ibc_edge_fixed[e] && ibc_edge_map[e] == usize::MAX {
                    ibc_edge_map[e] = n_ibc;
                    n_ibc += 1;
                }
            }
        }
    }
    let ibc_flux_op = if has_any_lossy_wall && n_ibc > 0 {
        let mut bs_trips: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        let mut face_bmats: Vec<(usize, [[f64; 3]; 3], [usize; 3])> = Vec::new();
        for (fi, bf) in mesh.bfaces.iter().enumerate() {
            let is_ibc = opts
                .wall_tags
                .get(&bf.face_tag)
                .is_some_and(|m| m.sigma_at(opts.temp_k) > 0.0);
            if !is_ibc {
                continue;
            }
            let ge = &geoms[bf.elem];
            let bmat = face_tangential_mass(&ge.grads, bf.normal, bf.area, bf.local_edges, &ge.signs);
            let local_ibc = [
                ibc_edge_map[bf.edges[0]],
                ibc_edge_map[bf.edges[1]],
                ibc_edge_map[bf.edges[2]],
            ];
            for i in 0..3 {
                let ri = local_ibc[i];
                if ri == usize::MAX {
                    continue;
                }
                for j in 0..3 {
                    let rj = local_ibc[j];
                    if rj == usize::MAX {
                        continue;
                    }
                    *bs_trips.entry((ri, rj)).or_insert(0.0) += bmat[i][j];
                }
            }
            face_bmats.push((fi, bmat, local_ibc));
        }
        let triplets_bs: Vec<Triplet<usize, usize, f64>> = bs_trips
            .into_iter()
            .map(|((r, c), v)| Triplet::new(r, c, v))
            .collect();
        let bs_csc = SparseColMat::<usize, f64>::try_new_from_triplets(n_ibc, n_ibc, &triplets_bs)
            .map_err(|e| format!("cavity IBC surface mass build failed: {e:?}"))?;
        let sym_bs = ParSymbolicLlt::try_new(bs_csc.symbolic(), faer::Side::Lower)
            .map_err(|e| format!("cavity IBC surface mass symbolic Cholesky failed: {e:?}"))?;
        let llt_bs = ParSparseLlt::try_new_with_symbolic(sym_bs, bs_csc.as_ref(), faer::Side::Lower)
            .map_err(|e| format!("cavity IBC surface mass Cholesky failed: {e:?}"))?;

        let mut km_bf: Vec<(usize, usize, f64, f64)> = Vec::new();
        for (ei, ge) in geoms.iter().enumerate() {
            let touches_ibc = ge.edges.iter().any(|&e| ibc_edge_map[e] != usize::MAX);
            if !touches_ibc {
                continue;
            }
            let (mu_inv, er) = reg_lossless[&mesh.region_id[ei]];
            let mu_inv_c = [
                [C64::new(mu_inv[0][0], 0.0), C64::new(mu_inv[0][1], 0.0), C64::new(mu_inv[0][2], 0.0)],
                [C64::new(mu_inv[1][0], 0.0), C64::new(mu_inv[1][1], 0.0), C64::new(mu_inv[1][2], 0.0)],
                [C64::new(mu_inv[2][0], 0.0), C64::new(mu_inv[2][1], 0.0), C64::new(mu_inv[2][2], 0.0)],
            ];
            let er_c = [C64::new(er[0], 0.0), C64::new(er[1], 0.0), C64::new(er[2], 0.0)];
            let (ke, me) = tet4_nedelec_curl_curl_mass(&ge.grads, &ge.curls, ge.vol, &ge.signs, mu_inv_c, er_c);
            for m in 0..6 {
                let rm = ibc_edge_map[ge.edges[m]];
                if rm == usize::MAX {
                    continue;
                }
                for n in 0..6 {
                    let rn = edge_map[ge.edges[n]];
                    if rn == u32::MAX {
                        continue;
                    }
                    km_bf.push((rm, rn as usize, ke[m][n].re, me[m][n].re));
                }
            }
        }
        Some((llt_bs, face_bmats, km_bf))
    } else {
        None
    };

    // Collect nonzero modes (guard against floating-point near-zero modes if disconnected PEC exists).
    let mut modes = Vec::with_capacity(eig.values.len());
    for (lam, vec_free) in eig.values.iter().zip(eig.vectors.iter()) {
        if *lam <= 0.0 || !lam.is_finite() {
            continue;
        }
        let k0 = lam.sqrt();
        let omega0 = C0 * k0;
        let freq_hz = omega0 / (2.0 * PI);

        // Scatter to full edge vector and normalize to stored_energy_j = 1.0 J.
        let mut e_full = vec![0.0f64; n_edges];
        for (e, &rm) in edge_map.iter().enumerate() {
            if rm != u32::MAX {
                e_full[e] = vec_free[rm as usize];
            }
        }
        let mvec = mc.mul(vec_free);
        let e_m_e: f64 = vec_free.iter().zip(&mvec).map(|(a, b)| a * b).sum();
        let raw_w = 0.5 * EPS0 * e_m_e.max(1e-300);
        let scale_e = (1.0 / raw_w).sqrt();
        for x in &mut e_full {
            *x *= scale_e;
        }
        let stored_energy_j = 1.0;

        // Evaluate wall loss P_wall = 0.5 * sum_f R_s,f * (h_f^T B_f h_f) via variational surface flux.
        let mut p_wall_w = 0.0f64;
        let has_lossy_wall = has_any_lossy_wall;
        if let Some((ref llt_bs, ref face_bmats, ref km_bf)) = ibc_flux_op {
            let mut h_s = vec![0.0f64; n_ibc];
            for &(rm, rn, kv, mv) in km_bf {
                h_s[rm] += (kv - *lam * mv) * vec_free[rn];
            }
            let flux_scale = scale_e / (k0 * ETA0);
            for v in &mut h_s {
                *v *= flux_scale;
            }
            llt_bs.solve_in_place(MatMut::from_column_major_slice_mut(&mut h_s, n_ibc, 1));
            for &(fi, ref bmat, local_ibc) in face_bmats {
                let Some(wmat) = opts.wall_tags.get(&mesh.bfaces[fi].face_tag) else {
                    continue;
                };
                let rs = wmat.surface_impedance(freq_hz, opts.temp_k).re.max(0.0);
                let mut quad = 0.0f64;
                for i in 0..3 {
                    let ri = local_ibc[i];
                    if ri == usize::MAX {
                        continue;
                    }
                    let hi = h_s[ri];
                    for j in 0..3 {
                        let rj = local_ibc[j];
                        if rj == usize::MAX {
                            continue;
                        }
                        quad += hi * bmat[i][j] * h_s[rj];
                    }
                }
                p_wall_w += 0.5 * rs * quad.max(0.0);
            }
        }

        // Evaluate volume dielectric + conductive + magnetic losses.
        let mut p_dielectric_w = 0.0f64;
        let mut has_lossy_vol = false;
        for (ei, ge) in geoms.iter().enumerate() {
            let spec = regions.get(&mesh.region_id[ei]).unwrap_or(&default_region);
            let er_eff = spec.material.eps_r_diag(freq_hz, opts.temp_k);
            let mu_t = spec.material.mu_tensor_3x3(freq_hz);
            let eps_dp = [(-er_eff[0].im).max(0.0), (-er_eff[1].im).max(0.0), (-er_eff[2].im).max(0.0)];
            let mu_dp = (-mu_t[0][0].im).max(0.0);
            if eps_dp[0] == 0.0 && eps_dp[1] == 0.0 && eps_dp[2] == 0.0 && mu_dp == 0.0 {
                continue;
            }
            has_lossy_vol = true;
            let eps_dp_c = [C64::new(eps_dp[0], 0.0), C64::new(eps_dp[1], 0.0), C64::new(eps_dp[2], 0.0)];
            let mu_id = [
                [c_one(), c_zero(), c_zero()],
                [c_zero(), c_one(), c_zero()],
                [c_zero(), c_zero(), c_one()],
            ];
            let (_ke, me_dp) = tet4_nedelec_curl_curl_mass(&ge.grads, &ge.curls, ge.vol, &ge.signs, mu_id, eps_dp_c);
            let mut quad_e = 0.0f64;
            for m in 0..6 {
                let em = e_full[ge.edges[m]];
                for n in 0..6 {
                    quad_e += em * me_dp[m][n].re * e_full[ge.edges[n]];
                }
            }
            p_dielectric_w += 0.5 * omega0 * EPS0 * quad_e.max(0.0);

            if mu_dp > 0.0 {
                let (mu_inv, _) = reg_lossless[&mesh.region_id[ei]];
                let curl_e = eval_curl_e_tet_r(ge, &e_full);
                let h = scale3(
                    [
                        mu_inv[0][0] * curl_e[0] + mu_inv[0][1] * curl_e[1] + mu_inv[0][2] * curl_e[2],
                        mu_inv[1][0] * curl_e[0] + mu_inv[1][1] * curl_e[1] + mu_inv[1][2] * curl_e[2],
                        mu_inv[2][0] * curl_e[0] + mu_inv[2][1] * curl_e[1] + mu_inv[2][2] * curl_e[2],
                    ],
                    1.0 / (omega0 * MU0),
                );
                p_dielectric_w += 0.5 * omega0 * MU0 * mu_dp * ge.vol * dot3(h, h);
            }
        }

        let q_c = if p_wall_w > 0.0 { omega0 * stored_energy_j / p_wall_w } else { f64::INFINITY };
        let q_d = if p_dielectric_w > 0.0 { omega0 * stored_energy_j / p_dielectric_w } else { f64::INFINITY };
        let inv_q = (if q_c.is_finite() { 1.0 / q_c } else { 0.0 })
            + (if q_d.is_finite() { 1.0 / q_d } else { 0.0 });
        let q_total = if inv_q > 0.0 { 1.0 / inv_q } else { f64::INFINITY };

        let (complex_freq_hz, q_complex, complex_residual, e_complex_edges) = if opts.refine_complex_q {
            if !has_lossy_wall && !has_lossy_vol {
                (Some(C64::new(freq_hz, 0.0)), Some(f64::INFINITY), Some(0.0), Some(e_full.iter().map(|&v| C64::new(v, 0.0)).collect()))
            } else {
                let (fc, qc, res, ec) = refine_lossy_cavity_mode(
                    mesh,
                    &geoms,
                    regions,
                    &default_region,
                    opts,
                    freq_hz,
                    k0,
                    q_c,
                    q_d,
                    &e_full,
                )?;
                (Some(fc), Some(qc), Some(res), Some(ec))
            }
        } else {
            (None, None, None, None)
        };

        modes.push(CavityMode {
            freq_hz,
            k0_rad_m: k0,
            e_edges: e_full,
            stored_energy_j,
            p_wall_w,
            p_dielectric_w,
            q_c,
            q_d,
            q_total,
            complex_freq_hz,
            q_complex,
            complex_residual,
            e_complex_edges,
        });
    }

    Ok(CavityEigenResult {
        modes,
        iterations: eig.iterations,
        max_residual: eig.residual,
        n_free_edges: n_free_usize,
        n_deflated_vertices: n_vf_usize,
    })
}

/// Complex Newton refinement of the lossy quadratic eigenproblem
/// $T(k) e = (K + j k \eta_0 B_Y - k^2 M) e = 0$ with $T'(k) = j \eta_0 B_Y - 2 k M$
/// (Ruhe 1973; Tisseur & Meerbergen 2001).
fn refine_lossy_cavity_mode(
    mesh: &RfTetMesh,
    geoms: &[ElemGeom],
    regions: &BTreeMap<u32, RfRegionSpec>,
    default_region: &RfRegionSpec,
    opts: &CavityOptions,
    freq0_hz: f64,
    k0: f64,
    q_c: f64,
    q_d: f64,
    e0_full: &[f64],
) -> Result<(C64, f64, f64, Vec<C64>), String> {
    let n_edges = mesh.topology.n_edges();

    // Pure lossless PEC walls (not in wall_tags with sigma > 0 and not in pmc_tags) stay fixed at 0.
    let mut fixed = vec![false; n_edges];
    for bf in &mesh.bfaces {
        if opts.pmc_tags.contains(&bf.face_tag) {
            continue;
        }
        let is_ibc = opts
            .wall_tags
            .get(&bf.face_tag)
            .is_some_and(|m| m.sigma_at(opts.temp_k) > 0.0);
        if !is_ibc {
            for &e in &bf.edges {
                fixed[e] = true;
            }
        }
    }
    let mut dof = vec![usize::MAX; n_edges];
    let mut n_free = 0usize;
    for (e, &f) in fixed.iter().enumerate() {
        if !f {
            dof[e] = n_free;
            n_free += 1;
        }
    }

    // Assemble complex K, M (evaluated at f0), and B_Y = sum Y_s B_f on IBC faces.
    let mut k_map: BTreeMap<(usize, usize), C64> = BTreeMap::new();
    let mut m_map: BTreeMap<(usize, usize), C64> = BTreeMap::new();
    let mut b_map: BTreeMap<(usize, usize), C64> = BTreeMap::new();

    let mut reg_cx: BTreeMap<u32, ([[C64; 3]; 3], [C64; 3])> = BTreeMap::new();
    for &rid in &mesh.region_id {
        if !reg_cx.contains_key(&rid) {
            let spec = regions.get(&rid).unwrap_or(default_region);
            let mu_inv = invert_3x3_complex(spec.material.mu_tensor_3x3(freq0_hz))?;
            let eps = spec.material.eps_r_diag(freq0_hz, opts.temp_k);
            reg_cx.insert(rid, (mu_inv, eps));
        }
    }

    for (ei, ge) in geoms.iter().enumerate() {
        let (mu_inv, eps) = reg_cx[&mesh.region_id[ei]];
        let (ke, me) = tet4_nedelec_curl_curl_mass(&ge.grads, &ge.curls, ge.vol, &ge.signs, mu_inv, eps);
        for m in 0..6 {
            let rm = dof[ge.edges[m]];
            if rm == usize::MAX {
                continue;
            }
            for n in 0..6 {
                let rn = dof[ge.edges[n]];
                if rn == usize::MAX {
                    continue;
                }
                *k_map.entry((rm, rn)).or_insert_with(c_zero) += ke[m][n];
                *m_map.entry((rm, rn)).or_insert_with(c_zero) += me[m][n];
            }
        }
    }

    for bf in &mesh.bfaces {
        let Some(wmat) = opts.wall_tags.get(&bf.face_tag) else {
            continue;
        };
        if wmat.sigma_at(opts.temp_k) <= 0.0 {
            continue;
        }
        let ys = c_one() / wmat.surface_impedance(freq0_hz, opts.temp_k);
        let ge = &geoms[bf.elem];
        let bmat = face_tangential_mass(&ge.grads, bf.normal, bf.area, bf.local_edges, &ge.signs);
        for i in 0..3 {
            let ri = dof[bf.edges[i]];
            if ri == usize::MAX {
                continue;
            }
            for j in 0..3 {
                let rj = dof[bf.edges[j]];
                if rj == usize::MAX {
                    continue;
                }
                *b_map.entry((ri, rj)).or_insert_with(c_zero) += ys * bmat[i][j];
            }
        }
    }

    // Build fixed sparsity union for T(k).
    let mut keys: Vec<(usize, usize)> = k_map.keys().chain(m_map.keys()).chain(b_map.keys()).copied().collect();
    keys.sort_unstable();
    keys.dedup();
    let k_vals: Vec<C64> = keys.iter().map(|key| k_map.get(key).copied().unwrap_or_else(c_zero)).collect();
    let m_vals: Vec<C64> = keys.iter().map(|key| m_map.get(key).copied().unwrap_or_else(c_zero)).collect();
    let b_vals: Vec<C64> = keys.iter().map(|key| b_map.get(key).copied().unwrap_or_else(c_zero)).collect();

    // Helper to build CSC from pre-merged keys.
    let build_csc = |vals: &[C64]| -> Result<SparseColMat<usize, C64>, String> {
        let trips: Vec<Triplet<usize, usize, C64>> = keys
            .iter()
            .zip(vals.iter())
            .map(|(&(r, c), &v)| Triplet::new(r, c, v))
            .collect();
        SparseColMat::<usize, C64>::try_new_from_triplets(n_free, n_free, &trips)
            .map_err(|e| format!("lossy cavity CSC build failed: {e:?}"))
    };

    let k_csc = build_csc(&k_vals)?;
    let m_csc = build_csc(&m_vals)?;
    let b_csc = build_csc(&b_vals)?;
    let sym_lu = ParSymbolicLu::try_new(k_csc.symbolic())
        .map_err(|e| format!("lossy cavity symbolic LU failed: {e:?}"))?;

    // Perturbation initial guess: df_r/f0 = -1/(2 Q_c), df_i/f0 = +1/(2 Q_c) + 1/(2 Q_d).
    let inv_qc = if q_c.is_finite() && q_c > 0.0 { 1.0 / q_c } else { 0.0 };
    let inv_qd = if q_d.is_finite() && q_d > 0.0 { 1.0 / q_d } else { 0.0 };
    let mut k = C64::new(k0 * (1.0 - 0.5 * inv_qc), k0 * 0.5 * (inv_qc + inv_qd));

    let mut e = vec![c_zero(); n_free];
    for (edge_i, &rm) in dof.iter().enumerate() {
        if rm != usize::MAX {
            e[rm] = C64::new(e0_full[edge_i], 0.0);
        }
    }
    let e_nrm = e.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt().max(1e-300);
    for z in &mut e {
        *z = *z / e_nrm;
    }

    let mut t_vals = vec![c_zero(); keys.len()];
    let mut ke = vec![c_zero(); n_free];
    let mut me = vec![c_zero(); n_free];
    let mut be = vec![c_zero(); n_free];
    let mut rhs = vec![c_zero(); n_free];
    let mut final_res;

    for _it in 0..10 {
        let jk_eta = c_j() * k * ETA0;
        let k2 = k * k;
        for i in 0..keys.len() {
            t_vals[i] = k_vals[i] + jk_eta * b_vals[i] - k2 * m_vals[i];
        }
        let t_csc = build_csc(&t_vals)?;
        let lu = ParSparseLu::try_new_with_symbolic(sym_lu.clone(), t_csc.as_ref())
            .map_err(|e| format!("lossy cavity numeric LU failed: {e:?}"))?;

        csc_mul_c64(&k_csc, &e, &mut ke);
        csc_mul_c64(&m_csc, &e, &mut me);
        csc_mul_c64(&b_csc, &e, &mut be);

        // Residual check: ||T(k) e|| / ||K e||
        let mut r_norm2 = 0.0f64;
        let mut k_norm2 = 0.0f64;
        for i in 0..n_free {
            let ri = ke[i] + jk_eta * be[i] - k2 * me[i];
            r_norm2 += ri.norm_sqr();
            k_norm2 += ke[i].norm_sqr();
        }
        final_res = (r_norm2 / k_norm2.max(1e-300)).sqrt();

        // T'(k) e = j eta0 B_Y e - 2 k M e
        let j_eta = c_j() * ETA0;
        let two_k = k * 2.0;
        for i in 0..n_free {
            rhs[i] = j_eta * be[i] - two_k * me[i];
        }
        lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut rhs, n_free, 1));

        // Newton update with normalization c = e^H (so c^H e = 1).
        let mut num = c_zero();
        let mut den = c_zero();
        for i in 0..n_free {
            let ci = e[i].conj();
            num += ci * e[i];
            den += ci * rhs[i];
        }
        if !c_finite(den) || den.norm() <= 1e-300 {
            break;
        }
        let dk = -(num / den);
        if !c_finite(dk) {
            break;
        }
        k += dk;

        let u_nrm = rhs.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt().max(1e-300);
        for i in 0..n_free {
            e[i] = rhs[i] / u_nrm;
        }

        if dk.norm() <= 1e-12 * k.norm().max(1e-30) && final_res <= 1e-10 {
            break;
        }
    }

    // Recompute residual at final (k, e).
    let jk_eta = c_j() * k * ETA0;
    let k2 = k * k;
    csc_mul_c64(&k_csc, &e, &mut ke);
    csc_mul_c64(&m_csc, &e, &mut me);
    csc_mul_c64(&b_csc, &e, &mut be);
    let mut r_norm2 = 0.0f64;
    let mut k_norm2 = 0.0f64;
    for i in 0..n_free {
        let ri = ke[i] + jk_eta * be[i] - k2 * me[i];
        r_norm2 += ri.norm_sqr();
        k_norm2 += ke[i].norm_sqr();
    }
    final_res = (r_norm2 / k_norm2.max(1e-300)).sqrt();

    let fc = k * (C0 / (2.0 * PI));
    let qc = if fc.im > 0.0 { fc.re / (2.0 * fc.im) } else { f64::INFINITY };
    let mut e_out = vec![c_zero(); n_edges];
    for (edge_i, &rm) in dof.iter().enumerate() {
        if rm != usize::MAX {
            e_out[edge_i] = e[rm];
        }
    }
    Ok((fc, qc, final_res, e_out))
}

#[inline]
fn csc_mul_c64(a: &SparseColMat<usize, C64>, x: &[C64], y: &mut [C64]) {
    y.fill(c_zero());
    let sym = a.symbolic();
    let rows = sym.row_idx();
    let vals = a.val();
    for (j, &xj) in x.iter().enumerate() {
        for k in sym.col_range(j) {
            y[rows[k]] += vals[k] * xj;
        }
    }
}

/// Options for the 3D driven frequency-domain solver [`solve_driven_3d`].
#[derive(Clone, Debug)]
pub struct DrivenOptions {
    /// Excitation frequency [Hz].
    pub freq_hz: f64,
    /// Material/temperature/UPML spec per `region_id` (missing regions default to vacuum at 293.15 K).
    pub regions: BTreeMap<u32, RfRegionSpec>,
    /// Boundary conditions keyed by `face_tag` (missing tags default to [`RfBoundaryBc::Pec`]).
    pub bcs: BTreeMap<u32, RfBoundaryBc>,
    /// Optional interior thin-sheet Transition Boundary Conditions across conforming region interfaces.
    pub interior_tbcs: Vec<InteriorTbc>,
    /// Optional impressed electric current density $\mathbf{J}_s$ [A/m²] per tetrahedron.
    pub vol_source: Option<Vec<[C64; 3]>>,
    /// When `true` and ports are present, factors the sparse matrix once and extracts the full
    /// $N_p \times N_p$ power-wave S-parameter matrix.
    pub extract_full_s_matrix: bool,
}

/// Extracted quantities at one lumped or rectangular waveguide port.
#[derive(Clone, Debug)]
pub struct PortResult {
    pub port_id: usize,
    /// Reference impedance [$\Omega$] (`z0` for lumped port, $1 / Y_{\text{TE10}}$ for waveguide port).
    pub z_ref: C64,
    /// Port voltage [V] (lumped) or normalized modal coefficient $c_p$ (waveguide).
    pub voltage: C64,
    /// Net current leaving port into domain [A].
    pub current: C64,
    /// Input impedance $V / I$ [$\Omega$].
    pub z_in: C64,
    /// Reflection coefficient $S_{pp}$ when this port is driven.
    pub s11: C64,
    /// Discrete modal overlap normalization $\alpha_p = \mathbf{r}_p^H \mathbf{B}_p^{-1} \mathbf{r}_p$.
    pub modal_norm_alpha: f64,
}

/// Full result of [`solve_driven_3d`].
#[derive(Clone, Debug)]
pub struct DrivenResult {
    pub freq_hz: f64,
    /// Peak phasor edge circulation vector [V] for the configured excitations.
    pub e_edges: Vec<C64>,
    /// Peak phasor electric field $\mathbf{E}$ at each tet centroid [V/m].
    pub elem_e: Vec<[C64; 3]>,
    /// Peak phasor magnetic field $\mathbf{H}$ (constant per `Tet4`) [A/m].
    pub elem_h: Vec<[C64; 3]>,
    /// Time-averaged volumetric power loss density per tet [W/m³] (zero inside UPML regions).
    pub q_rf_w_m3: Vec<f64>,
    /// Time-averaged surface power loss density per exterior boundary face [W/m²] (nonzero on IBC/TBC faces).
    pub q_s_w_m2: Vec<f64>,
    /// Total time-averaged electric stored energy $W_e$ [J] (physical non-PML domain).
    pub stored_energy_e_j: f64,
    /// Total time-averaged magnetic stored energy $W_m$ [J] (physical non-PML domain).
    pub stored_energy_m_j: f64,
    /// Total volumetric dissipated power [W].
    pub total_vol_loss_w: f64,
    /// Total IBC/TBC surface dissipated power [W].
    pub total_wall_loss_w: f64,
    /// Combined volume + surface dissipated power [W].
    pub total_power_loss_w: f64,
    /// Port diagnostics ordered by `port_id`.
    pub ports: Vec<PortResult>,
    /// Full $N_p \times N_p$ power-wave S-matrix (`s_matrix[q][p]` = $S_{qp}$) when
    /// `extract_full_s_matrix = true`.
    pub s_matrix: Vec<Vec<C64>>,
    /// Relative linear residual $\|A e - b\|_2 / \|b\|_2$ of the configured-excitation solve.
    pub residual: f64,
}

struct AssembledPort {
    port_id: usize,
    is_lumped: bool,
    y_port: C64,
    z_ref: C64,
    /// Incident amplitude scale (`v_inc * w/h` for lumped, `incident_amp` for TE10).
    exc_scale: C64,
    /// Factor multiplying `r_p` on RHS for unit `exc_scale`: `2 j k0 eta0 y_port`.
    rhs_unit_coef: C64,
    /// Lumped geometry factor `w / h` (`1.0` for waveguide).
    geom_w_over_h: f64,
    /// Mode overlap vector on free DOFs.
    r_free: Vec<C64>,
    /// Boundary face mass matrix triplets on this port's free DOFs (for `alpha_p` solve).
    bp_trips: BTreeMap<(usize, usize), f64>,
    /// Discrete modal norm `alpha_p = r^H B_p^{-1} r`.
    alpha: f64,
}

/// Assemble and solve the 3D frequency-domain vector Helmholtz system
/// $(K - k_0^2 M + j k_0 \eta_0 B) e = b$ using `faer` complex sparse LU.
pub fn solve_driven_3d(mesh: &RfTetMesh, opts: &DrivenOptions) -> Result<DrivenResult, String> {
    if !(opts.freq_hz > 0.0) || !opts.freq_hz.is_finite() {
        return Err("driven frequency must be finite and positive".into());
    }
    let omega = 2.0 * PI * opts.freq_hz;
    let k0 = omega / C0;
    let k0_sq = k0 * k0;
    let jk0_eta0 = c_j() * (k0 * ETA0);
    let geoms = precompute_elem_geoms(mesh)?;
    let n_edges = mesh.topology.n_edges();
    let default_region = RfRegionSpec::vacuum();

    // Determine PEC Dirichlet edges (PEC wins over adjacent non-PEC faces).
    let mut fixed = vec![false; n_edges];
    for bf in &mesh.bfaces {
        let bc = opts.bcs.get(&bf.face_tag).unwrap_or(&RfBoundaryBc::Pec);
        if matches!(bc, RfBoundaryBc::Pec) {
            for &e in &bf.edges {
                fixed[e] = true;
            }
        }
    }
    let mut dof = vec![usize::MAX; n_edges];
    let mut n_free = 0usize;
    for (e, &f) in fixed.iter().enumerate() {
        if !f {
            dof[e] = n_free;
            n_free += 1;
        }
    }
    if n_free == 0 {
        return Err("all edges are fixed by PEC boundary conditions".into());
    }

    // Precompute per-region constitutive tensors (with optional UPML).
    let mut reg_tensors: BTreeMap<u32, ([[C64; 3]; 3], [C64; 3], [[C64; 3]; 3], [C64; 3], bool)> = BTreeMap::new();
    for &rid in &mesh.region_id {
        if !reg_tensors.contains_key(&rid) {
            let spec = opts.regions.get(&rid).unwrap_or(&default_region);
            let mu_t = spec.material.mu_tensor_3x3(opts.freq_hz);
            let mu_inv_base = invert_3x3_complex(mu_t)?;
            let eps_base = spec.material.eps_r_diag(opts.freq_hz, spec.temp_k);
            let is_pml = spec.upml.is_some();
            let (mu_inv_eff, eps_eff) = apply_upml(mu_inv_base, eps_base, spec.upml);
            reg_tensors.insert(rid, (mu_inv_eff, eps_eff, mu_t, eps_base, is_pml));
        }
    }

    let mut triplets: Vec<Triplet<usize, usize, C64>> = Vec::with_capacity(mesh.tets.len() * 36 + mesh.bfaces.len() * 9);
    let mut rhs = vec![c_zero(); n_free];

    // Volume assembly: K - k0^2 M.
    for (ei, ge) in geoms.iter().enumerate() {
        let (mu_inv_eff, eps_eff, _, _, _) = reg_tensors[&mesh.region_id[ei]];
        let (ke, me) = tet4_nedelec_curl_curl_mass(&ge.grads, &ge.curls, ge.vol, &ge.signs, mu_inv_eff, eps_eff);
        for m in 0..6 {
            let rm = dof[ge.edges[m]];
            if rm == usize::MAX {
                continue;
            }
            for n in 0..6 {
                let rn = dof[ge.edges[n]];
                if rn == usize::MAX {
                    continue;
                }
                let val = ke[m][n] - me[m][n] * k0_sq;
                triplets.push(Triplet::new(rm, rn, val));
            }
        }
        // Optional impressed volumetric current source: RHS += -j k0 eta0 int_T N_m . J_s dV.
        if let Some(ref js_all) = opts.vol_source {
            if let Some(&js) = js_all.get(ei) {
                if js[0] != c_zero() || js[1] != c_zero() || js[2] != c_zero() {
                    // Linear basis integrated at centroid (lam = 1/4) is exact!
                    let lam = [0.25; 4];
                    for m in 0..6 {
                        let rm = dof[ge.edges[m]];
                        if rm == usize::MAX {
                            continue;
                        }
                        let nm = eval_nedelec_basis(&ge.grads, &ge.signs, m, lam);
                        rhs[rm] -= jk0_eta0 * dot3_rc(nm, js) * ge.vol;
                    }
                }
            }
        }
    }

    // Track port structures keyed by port_id.
    let mut port_map: BTreeMap<usize, AssembledPort> = BTreeMap::new();
    // Track IBC/TBC face admittances for surface loss post-processing.
    let mut face_loss_ys: Vec<Option<f64>> = vec![None; mesh.bfaces.len()];

    // Exterior boundary face assembly.
    for (fi, bf) in mesh.bfaces.iter().enumerate() {
        let bc = opts.bcs.get(&bf.face_tag).unwrap_or(&RfBoundaryBc::Pec);
        let ge = &geoms[bf.elem];
        match bc {
            RfBoundaryBc::Pec | RfBoundaryBc::Pmc => {}
            RfBoundaryBc::Impedance { z_s } => {
                if z_s.norm() <= 1e-30 {
                    return Err("Impedance BC surface impedance z_s must be nonzero".into());
                }
                let ys = c_one() / *z_s;
                face_loss_ys[fi] = Some(ys.re.max(0.0));
                let bmat = face_tangential_mass(&ge.grads, bf.normal, bf.area, bf.local_edges, &ge.signs);
                let coef = jk0_eta0 * ys;
                for i in 0..3 {
                    let ri = dof[bf.edges[i]];
                    if ri == usize::MAX {
                        continue;
                    }
                    for j in 0..3 {
                        let rj = dof[bf.edges[j]];
                        if rj == usize::MAX {
                            continue;
                        }
                        triplets.push(Triplet::new(ri, rj, coef * bmat[i][j]));
                    }
                }
            }
            RfBoundaryBc::Transition { sheet, backing } => {
                let ys = exterior_tbc_admittance(sheet, *backing, opts.freq_hz, default_region.temp_k);
                face_loss_ys[fi] = Some(ys.re.max(0.0));
                let bmat = face_tangential_mass(&ge.grads, bf.normal, bf.area, bf.local_edges, &ge.signs);
                let coef = jk0_eta0 * ys;
                for i in 0..3 {
                    let ri = dof[bf.edges[i]];
                    if ri == usize::MAX {
                        continue;
                    }
                    for j in 0..3 {
                        let rj = dof[bf.edges[j]];
                        if rj == usize::MAX {
                            continue;
                        }
                        triplets.push(Triplet::new(ri, rj, coef * bmat[i][j]));
                    }
                }
            }
            RfBoundaryBc::SilverMuller { e_inc } => {
                let y0 = c_one() / ETA0;
                let bmat = face_tangential_mass(&ge.grads, bf.normal, bf.area, bf.local_edges, &ge.signs);
                let coef = jk0_eta0 * y0;
                for i in 0..3 {
                    let ri = dof[bf.edges[i]];
                    if ri == usize::MAX {
                        continue;
                    }
                    for j in 0..3 {
                        let rj = dof[bf.edges[j]];
                        if rj == usize::MAX {
                            continue;
                        }
                        triplets.push(Triplet::new(ri, rj, coef * bmat[i][j]));
                    }
                }
                if let Some(pw) = e_inc {
                    let k_hat = unit3_or_err(pw.k_dir, "PlaneWave k_dir")?;
                    let floc = face_local_vertices(mesh.tets[bf.elem], bf.nodes)?;
                    let jk0 = c_j() * k0;
                    for (qp, &qw) in TRI6_PTS.iter().zip(&TRI6_WTS) {
                        let mut lam = [0.0f64; 4];
                        let mut pt = [0.0f64; 3];
                        for k in 0..3 {
                            lam[floc[k]] = qp[k];
                            pt = add3(pt, scale3(mesh.nodes[bf.nodes[k] as usize], qp[k]));
                        }
                        let phase = (-k0 * dot3(k_hat, pt)).sin_cos();
                        let exp_f = C64::new(phase.1, phase.0);
                        let ei_pt = [pw.e0[0] * exp_f, pw.e0[1] * exp_f, pw.e0[2] * exp_f];
                        // U_inc = -j k0 [ n x (k_hat x E_inc) + E_inc_t ]; RHS += -int N_t . U_inc dS
                        let k_cross_e = cross3_rc(k_hat, ei_pt);
                        let n_cross = cross3_rc(bf.normal, k_cross_e);
                        let en = dot3_rc(bf.normal, ei_pt);
                        let et = [
                            ei_pt[0] - en * bf.normal[0],
                            ei_pt[1] - en * bf.normal[1],
                            ei_pt[2] - en * bf.normal[2],
                        ];
                        let g_vec = [n_cross[0] + et[0], n_cross[1] + et[1], n_cross[2] + et[2]];
                        let w_area = qw * bf.area;
                        for i in 0..3 {
                            let ri = dof[bf.edges[i]];
                            if ri == usize::MAX {
                                continue;
                            }
                            let nm = eval_nedelec_basis(&ge.grads, &ge.signs, bf.local_edges[i], lam);
                            rhs[ri] += jk0 * dot3_rc(nm, g_vec) * w_area;
                        }
                    }
                }
            }
            RfBoundaryBc::LumpedPort { port_id, origin: _, u_dir, v_dir, width, height, z0, v_inc } => {
                if !(*width > 0.0 && *height > 0.0 && *z0 > 0.0) {
                    return Err(format!("LumpedPort {port_id} requires positive width, height, z0"));
                }
                let (_u_hat, v_hat) = orthonormal_uv(*u_dir, *v_dir)?;
                let ys = C64::new(height / (width * z0), 0.0);
                let rhs_unit = jk0_eta0 * ys;
                let w_over_h = width / height;
                let entry = port_map.entry(*port_id).or_insert_with(|| AssembledPort {
                    port_id: *port_id,
                    is_lumped: true,
                    y_port: ys,
                    z_ref: C64::new(*z0, 0.0),
                    exc_scale: *v_inc * w_over_h,
                    rhs_unit_coef: rhs_unit * 2.0,
                    geom_w_over_h: w_over_h,
                    r_free: vec![c_zero(); n_free],
                    bp_trips: BTreeMap::new(),
                    alpha: 1.0,
                });

                let bmat = face_tangential_mass(&ge.grads, bf.normal, bf.area, bf.local_edges, &ge.signs);
                for i in 0..3 {
                    let ri = dof[bf.edges[i]];
                    if ri == usize::MAX {
                        continue;
                    }
                    for j in 0..3 {
                        let rj = dof[bf.edges[j]];
                        if rj == usize::MAX {
                            continue;
                        }
                        triplets.push(Triplet::new(ri, rj, rhs_unit * bmat[i][j]));
                        *entry.bp_trips.entry((ri, rj)).or_insert(0.0) += bmat[i][j];
                    }
                }

                // Mode vector e_m = (1/w) v_hat -> r_v[i] = int_f N_t,i . (v_hat / w) dS.
                let floc = face_local_vertices(mesh.tets[bf.elem], bf.nodes)?;
                let e_mode = scale3(v_hat, 1.0 / *width);
                for (qp, &qw) in TRI6_PTS.iter().zip(&TRI6_WTS) {
                    let mut lam = [0.0f64; 4];
                    for k in 0..3 {
                        lam[floc[k]] = qp[k];
                    }
                    let w_area = qw * bf.area;
                    for i in 0..3 {
                        let ri = dof[bf.edges[i]];
                        if ri == usize::MAX {
                            continue;
                        }
                        let nm = eval_nedelec_basis(&ge.grads, &ge.signs, bf.local_edges[i], lam);
                        entry.r_free[ri] += C64::new(dot3(nm, e_mode) * w_area, 0.0);
                    }
                }
            }
            RfBoundaryBc::WaveguideTe10Port {
                port_id,
                origin,
                u_dir,
                v_dir,
                width_a,
                height_b,
                eps_r,
                mu_r,
                incident_amp,
            } => {
                if !(*width_a > 0.0 && *height_b > 0.0) {
                    return Err(format!("WaveguideTe10Port {port_id} requires positive width_a and height_b"));
                }
                let (u_hat, v_hat) = orthonormal_uv(*u_dir, *v_dir)?;
                let kc = PI / *width_a;
                let k2_med = (*eps_r) * (*mu_r) * k0_sq;
                // Propagation constant gamma = sqrt(kc^2 - k0^2 eps_r mu_r), enforcing Re(gamma) >= 0, Im(gamma) >= 0.
                let mut gamma = (C64::new(kc * kc, 0.0) - k2_med).sqrt();
                if gamma.re < -1e-12 || (gamma.re.abs() <= 1e-12 && gamma.im < 0.0) {
                    gamma = -gamma;
                }
                let y_te10 = gamma / (c_j() * (*mu_r) * (omega * MU0));
                let z_te10 = if y_te10.norm() > 1e-30 { c_one() / y_te10 } else { C64::new(f64::INFINITY, 0.0) };
                let lhs_coef = jk0_eta0 * y_te10; // equals gamma / mu_r
                let entry = port_map.entry(*port_id).or_insert_with(|| AssembledPort {
                    port_id: *port_id,
                    is_lumped: false,
                    y_port: y_te10,
                    z_ref: z_te10,
                    exc_scale: *incident_amp,
                    rhs_unit_coef: lhs_coef * 2.0,
                    geom_w_over_h: 1.0,
                    r_free: vec![c_zero(); n_free],
                    bp_trips: BTreeMap::new(),
                    alpha: 1.0,
                });

                // Accumulate face mass matrix for modal norm alpha_p = r_p^H B_p^{-1} r_p;
                // the single-mode waveguide port boundary operator is assembled as the rank-1
                // modal projection (lhs_coef / alpha_p) r_p r_p^H below so orthogonal evanescent
                // and discretization residuals do not suffer unphysical resistive damping.
                let bmat = face_tangential_mass(&ge.grads, bf.normal, bf.area, bf.local_edges, &ge.signs);
                for i in 0..3 {
                    let ri = dof[bf.edges[i]];
                    if ri == usize::MAX {
                        continue;
                    }
                    for j in 0..3 {
                        let rj = dof[bf.edges[j]];
                        if rj == usize::MAX {
                            continue;
                        }
                        *entry.bp_trips.entry((ri, rj)).or_insert(0.0) += bmat[i][j];
                    }
                }

                // Unit-L2 TE10 mode: sqrt(2/(ab)) sin(pi (u + a/2) / a) v_hat.
                let mode_amp = (2.0 / (*width_a * *height_b)).sqrt();
                let floc = face_local_vertices(mesh.tets[bf.elem], bf.nodes)?;
                for (qp, &qw) in TRI6_PTS.iter().zip(&TRI6_WTS) {
                    let mut lam = [0.0f64; 4];
                    let mut pt = [0.0f64; 3];
                    for k in 0..3 {
                        lam[floc[k]] = qp[k];
                        pt = add3(pt, scale3(mesh.nodes[bf.nodes[k] as usize], qp[k]));
                    }
                    let u_coord = dot3(sub3(pt, *origin), u_hat);
                    let sin_u = (PI * (u_coord + 0.5 * *width_a) / *width_a).sin();
                    let em = scale3(v_hat, mode_amp * sin_u);
                    let w_area = qw * bf.area;
                    for i in 0..3 {
                        let ri = dof[bf.edges[i]];
                        if ri == usize::MAX {
                            continue;
                        }
                        let nm = eval_nedelec_basis(&ge.grads, &ge.signs, bf.local_edges[i], lam);
                        entry.r_free[ri] += C64::new(dot3(nm, em) * w_area, 0.0);
                    }
                }
            }
        }
    }

    // Interior conforming thin-sheet TBCs: jump n x (H1 - H2) = 2 (Ys - Yt) E_t.
    for itbc in &opts.interior_tbcs {
        let (ys, yt) = itbc.sheet.admittances(opts.freq_hz, default_region.temp_k);
        let coef = jk0_eta0 * ((ys - yt) * 2.0);
        let ifaces = find_interior_interface_faces(mesh, itbc.region_a, itbc.region_b);
        for iface in &ifaces {
            let ge = &geoms[iface.elem];
            let bmat = face_tangential_mass(&ge.grads, iface.normal, iface.area, iface.local_edges, &ge.signs);
            for i in 0..3 {
                let ri = dof[iface.edges[i]];
                if ri == usize::MAX {
                    continue;
                }
                for j in 0..3 {
                    let rj = dof[iface.edges[j]];
                    if rj == usize::MAX {
                        continue;
                    }
                    triplets.push(Triplet::new(ri, rj, coef * bmat[i][j]));
                }
            }
        }
    }

    // Compute exact discrete modal normalization alpha_p = r_p^H B_p^{-1} r_p, assemble
    // rank-1 single-mode waveguide port operators (Jin 2014, §8.3.2), and add excitations to RHS.
    let mut ports: Vec<AssembledPort> = port_map.into_values().collect();
    for port in &mut ports {
        port.alpha = compute_port_alpha(&port.bp_trips, &port.r_free);
        if !port.is_lumped {
            let mut port_dofs: Vec<usize> = port.bp_trips.keys().map(|&(r, _)| r).collect();
            port_dofs.sort_unstable();
            port_dofs.dedup();
            let coef_r1 = (port.rhs_unit_coef * 0.5) / port.alpha.max(1e-300);
            for &ra in &port_dofs {
                let va = port.r_free[ra];
                if va == c_zero() {
                    continue;
                }
                for &rb in &port_dofs {
                    let vb = port.r_free[rb];
                    if vb == c_zero() {
                        continue;
                    }
                    triplets.push(Triplet::new(ra, rb, coef_r1 * va * vb.conj()));
                }
            }
        }
        if port.exc_scale != c_zero() {
            let c = port.rhs_unit_coef * port.exc_scale;
            for i in 0..n_free {
                rhs[i] += c * port.r_free[i];
            }
        }
    }

    // Build sparse complex matrix and factor ONCE with ParSparseLu.
    let a_csc = SparseColMat::<usize, C64>::try_new_from_triplets(n_free, n_free, &triplets)
        .map_err(|e| format!("driven RF sparse assembly failed: {e:?}"))?;
    let sym_lu = ParSymbolicLu::try_new(a_csc.symbolic())
        .map_err(|e| format!("driven RF symbolic LU failed: {e:?}"))?;
    let lu = ParSparseLu::try_new_with_symbolic(sym_lu, a_csc.as_ref())
        .map_err(|e| format!("driven RF numeric LU failed (singular matrix?): {e:?}"))?;

    // Solve configured excitation.
    let mut sol_free = rhs.clone();
    let rhs_norm = rhs.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    if rhs_norm > 0.0 {
        lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut sol_free, n_free, 1));
    } else {
        sol_free.fill(c_zero());
    }
    let mut ax = vec![c_zero(); n_free];
    csc_mul_c64(&a_csc, &sol_free, &mut ax);
    let res_norm = ax
        .iter()
        .zip(&rhs)
        .map(|(a, b)| (*a - *b).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let residual = if rhs_norm > 0.0 { res_norm / rhs_norm } else { 0.0 };

    // Full multi-port S-matrix extraction (reusing the single LU factorization).
    let n_ports = ports.len();
    let s_matrix = if opts.extract_full_s_matrix && n_ports > 0 {
        let mut mat_rhs = vec![c_zero(); n_free * n_ports];
        for (p_idx, port) in ports.iter().enumerate() {
            let col_off = p_idx * n_free;
            let c = port.rhs_unit_coef;
            for i in 0..n_free {
                mat_rhs[col_off + i] = c * port.r_free[i];
            }
        }
        lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut mat_rhs, n_free, n_ports));
        let mut smat = vec![vec![c_zero(); n_ports]; n_ports];
        for (p_idx, pp) in ports.iter().enumerate() {
            let col = &mat_rhs[p_idx * n_free..(p_idx + 1) * n_free];
            let rp_norm = pp.y_port.re.max(0.0) * pp.alpha;
            for (q_idx, pq) in ports.iter().enumerate() {
                let mut dot = c_zero();
                for i in 0..n_free {
                    dot += pq.r_free[i].conj() * col[i];
                }
                let cq = dot / pq.alpha.max(1e-300);
                if p_idx == q_idx {
                    smat[q_idx][p_idx] = cq - c_one();
                } else {
                    let rq_norm = pq.y_port.re.max(0.0) * pq.alpha;
                    let ratio = if rp_norm > 1e-30 && rq_norm > 1e-30 {
                        (rq_norm / rp_norm).sqrt()
                    } else {
                        1.0
                    };
                    smat[q_idx][p_idx] = cq * ratio;
                }
            }
        }
        smat
    } else {
        Vec::new()
    };

    // Extract single-run port diagnostics.
    let mut port_results = Vec::with_capacity(n_ports);
    for (p_idx, port) in ports.iter().enumerate() {
        let mut dot = c_zero();
        for i in 0..n_free {
            dot += port.r_free[i].conj() * sol_free[i];
        }
        let c_p = dot / port.alpha.max(1e-300);
        let (voltage, current, s11) = if port.is_lumped {
            let v_inc = port.exc_scale / port.geom_w_over_h;
            let v_p = c_p / port.geom_w_over_h;
            let i_p = (v_inc * 2.0 - v_p) / port.z_ref;
            let s = if !s_matrix.is_empty() {
                s_matrix[p_idx][p_idx]
            } else if v_inc.norm() > 1e-30 {
                (v_p - v_inc) / v_inc
            } else {
                c_zero()
            };
            (v_p, i_p, s)
        } else {
            let b_p = c_p - port.exc_scale;
            let i_p = port.y_port * (port.exc_scale - b_p);
            let s = if !s_matrix.is_empty() {
                s_matrix[p_idx][p_idx]
            } else if port.exc_scale.norm() > 1e-30 {
                b_p / port.exc_scale
            } else {
                c_zero()
            };
            (c_p, i_p, s)
        };
        let z_in = if current.norm() > 1e-30 {
            voltage / current
        } else {
            C64::new(f64::INFINITY, 0.0)
        };
        port_results.push(PortResult {
            port_id: port.port_id,
            z_ref: port.z_ref,
            voltage,
            current,
            z_in,
            s11,
            modal_norm_alpha: port.alpha,
        });
    }

    // Scatter full edge solution.
    let mut e_edges = vec![c_zero(); n_edges];
    for (edge_i, &rm) in dof.iter().enumerate() {
        if rm != usize::MAX {
            e_edges[edge_i] = sol_free[rm];
        }
    }

    // Post-process element fields, stored energies, and volumetric losses.
    let mut elem_e = Vec::with_capacity(mesh.tets.len());
    let mut elem_h = Vec::with_capacity(mesh.tets.len());
    let mut q_rf_w_m3 = Vec::with_capacity(mesh.tets.len());
    let mut stored_energy_e_j = 0.0f64;
    let mut stored_energy_m_j = 0.0f64;
    let mut total_vol_loss_w = 0.0f64;
    let inv_j_wmu0 = c_j() / (omega * MU0);

    for (ei, ge) in geoms.iter().enumerate() {
        let (_, _, mu_t, eps_base, is_pml) = reg_tensors[&mesh.region_id[ei]];
        let mu_inv_base = invert_3x3_complex(mu_t)?;
        let e_c = eval_e_tet_c(ge, &e_edges, [0.25; 4]);
        let curl_e = eval_curl_e_tet_c(ge, &e_edges);
        let h_raw = mat3_mul_c(mu_inv_base, curl_e);
        let h_c = [h_raw[0] * inv_j_wmu0, h_raw[1] * inv_j_wmu0, h_raw[2] * inv_j_wmu0];
        elem_e.push(e_c);
        elem_h.push(h_c);

        if is_pml {
            q_rf_w_m3.push(0.0);
            continue;
        }

        let er_re = [
            C64::new(eps_base[0].re.max(0.0), 0.0),
            C64::new(eps_base[1].re.max(0.0), 0.0),
            C64::new(eps_base[2].re.max(0.0), 0.0),
        ];
        let eps_dp = [
            C64::new((-eps_base[0].im).max(0.0), 0.0),
            C64::new((-eps_base[1].im).max(0.0), 0.0),
            C64::new((-eps_base[2].im).max(0.0), 0.0),
        ];
        let mu_id = [
            [c_one(), c_zero(), c_zero()],
            [c_zero(), c_one(), c_zero()],
            [c_zero(), c_zero(), c_one()],
        ];
        let (_, me_re) = tet4_nedelec_curl_curl_mass(&ge.grads, &ge.curls, ge.vol, &ge.signs, mu_id, er_re);
        let (_, me_dp) = tet4_nedelec_curl_curl_mass(&ge.grads, &ge.curls, ge.vol, &ge.signs, mu_id, eps_dp);

        let mut e_re_e = 0.0f64;
        let mut e_dp_e = 0.0f64;
        for m in 0..6 {
            let em_conj = e_edges[ge.edges[m]].conj();
            for n in 0..6 {
                let prod = em_conj * e_edges[ge.edges[n]];
                e_re_e += (prod * me_re[m][n]).re;
                e_dp_e += (prod * me_dp[m][n]).re;
            }
        }
        stored_energy_e_j += 0.25 * EPS0 * e_re_e.max(0.0);

        let mu_h = mat3_mul_c(mu_t, h_c);
        let h_mu_h = dot3_conj_cc(h_c, mu_h);
        stored_energy_m_j += 0.25 * MU0 * ge.vol * h_mu_h.re.max(0.0);

        // Magnetic loss: -0.5 * omega * mu0 * V * Im(H^H mu_r H) = 0.5 * omega * mu0 * V * (-h_mu_h.im).
        let p_e = 0.5 * omega * EPS0 * e_dp_e.max(0.0);
        let p_m = 0.5 * omega * MU0 * ge.vol * (-h_mu_h.im).max(0.0);
        let p_tot = p_e + p_m;
        total_vol_loss_w += p_tot;
        q_rf_w_m3.push(p_tot / ge.vol.max(1e-300));
    }

    // Surface wall loss density q_s = 0.5 * Re(Y_s) * (e_f^H B_f e_f) / A_f [W/m²].
    let mut q_s_w_m2 = vec![0.0f64; mesh.bfaces.len()];
    let mut total_wall_loss_w = 0.0f64;
    for (fi, bf) in mesh.bfaces.iter().enumerate() {
        let Some(re_ys) = face_loss_ys[fi] else {
            continue;
        };
        if re_ys <= 0.0 {
            continue;
        }
        let ge = &geoms[bf.elem];
        let bmat = face_tangential_mass(&ge.grads, bf.normal, bf.area, bf.local_edges, &ge.signs);
        let mut eb_e = 0.0f64;
        for i in 0..3 {
            let ei_c = e_edges[bf.edges[i]].conj();
            for j in 0..3 {
                eb_e += (ei_c * e_edges[bf.edges[j]]).re * bmat[i][j];
            }
        }
        let p_face = 0.5 * re_ys * eb_e.max(0.0);
        total_wall_loss_w += p_face;
        q_s_w_m2[fi] = p_face / bf.area.max(1e-300);
    }

    Ok(DrivenResult {
        freq_hz: opts.freq_hz,
        e_edges,
        elem_e,
        elem_h,
        q_rf_w_m3,
        q_s_w_m2,
        stored_energy_e_j,
        stored_energy_m_j,
        total_vol_loss_w,
        total_wall_loss_w,
        total_power_loss_w: total_vol_loss_w + total_wall_loss_w,
        ports: port_results,
        s_matrix,
        residual,
    })
}

/// Extract local tetrahedron vertex indices `[0..4]` matching boundary face corner nodes.
fn face_local_vertices(tet: [u32; 4], f_nodes: [u32; 3]) -> Result<[usize; 3], String> {
    let mut out = [0usize; 3];
    for k in 0..3 {
        let v = f_nodes[k];
        if let Some(pos) = tet.iter().position(|&tv| tv == v) {
            out[k] = pos;
        } else {
            return Err("boundary face node missing from parent tetrahedron".into());
        }
    }
    Ok(out)
}

/// Compute discrete modal normalization $\alpha_p = \mathbf{r}_p^H \mathbf{B}_p^{-1} \mathbf{r}_p$
/// on the subset of free edges touching port `p` (guarantees discrete power conservation on coarse meshes).
fn compute_port_alpha(bp_trips: &BTreeMap<(usize, usize), f64>, r_free: &[C64]) -> f64 {
    let mut local_edges: Vec<usize> = bp_trips.keys().map(|&(r, _)| r).collect();
    local_edges.sort_unstable();
    local_edges.dedup();
    let m = local_edges.len();
    if m == 0 {
        return 1.0;
    }
    let idx_map: HashMap<usize, usize> = local_edges.iter().enumerate().map(|(i, &e)| (e, i)).collect();
    let trips: Vec<Triplet<usize, usize, f64>> = bp_trips
        .iter()
        .map(|(&(r, c), &v)| Triplet::new(idx_map[&r], idx_map[&c], v))
        .collect();
    let Ok(bp_csc) = SparseColMat::<usize, f64>::try_new_from_triplets(m, m, &trips) else {
        return 1.0;
    };
    let Ok(sym) = ParSymbolicLlt::try_new(bp_csc.symbolic(), faer::Side::Lower) else {
        return 1.0;
    };
    let Ok(llt) = ParSparseLlt::try_new_with_symbolic(sym, bp_csc.as_ref(), faer::Side::Lower) else {
        return 1.0;
    };
    let mut r_re: Vec<f64> = local_edges.iter().map(|&e| r_free[e].re).collect();
    let mut r_im: Vec<f64> = local_edges.iter().map(|&e| r_free[e].im).collect();
    let r_re_orig = r_re.clone();
    let r_im_orig = r_im.clone();
    llt.solve_in_place(MatMut::from_column_major_slice_mut(&mut r_re, m, 1));
    llt.solve_in_place(MatMut::from_column_major_slice_mut(&mut r_im, m, 1));
    let alpha: f64 = r_re_orig
        .iter()
        .zip(&r_re)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        + r_im_orig
            .iter()
            .zip(&r_im)
            .map(|(a, b)| a * b)
            .sum::<f64>();
    if alpha.is_finite() && alpha > 1e-30 { alpha } else { 1.0 }
}

/// Boundary deformation prescription for [`slater_cavity_detuning`].
#[derive(Clone, Copy, Debug)]
pub enum CavityDeformation<'a> {
    /// Inward normal displacement $\delta n_f$ [m] per boundary face (in `mesh.bfaces` order).
    /// Positive values move the wall *inward* (shrinking cavity volume).
    NormalDisplacement(&'a [f64]),
    /// Uniform isotropic thermal expansion around `center`:
    /// $\delta n_f = -\alpha_{\text{CTE}} \Delta T ((\mathbf{r}_f - \mathbf{r}_0)\cdot\hat{\mathbf{n}}_f)$.
    UniformThermalExpansion { alpha_cte_1_k: f64, delta_t_k: f64, center: [f64; 3] },
    /// 3D nodal displacement vectors $\mathbf{u}_i$ [m] from structural FEA (length `mesh.nodes.len()`):
    /// $\delta n_f = -\frac{1}{3}(\mathbf{u}_0 + \mathbf{u}_1 + \mathbf{u}_2)\cdot\hat{\mathbf{n}}_f$.
    NodeDisplacement(&'a [[f64; 3]]),
}

/// Result of [`slater_cavity_detuning`].
#[derive(Clone, Debug)]
pub struct SlaterDetuningResult {
    /// Unperturbed resonant frequency $f_0$ [Hz].
    pub f0_hz: f64,
    /// Frequency shift $\Delta f = f_{\text{new}} - f_0$ [Hz].
    pub delta_f_hz: f64,
    /// Fractional shift $\Delta f / f_0$ (dimensionless).
    pub frac_shift: f64,
    /// Perturbed resonant frequency $f_{\text{new}}$ [Hz].
    pub new_freq_hz: f64,
    /// Inductive magnetic contribution $\frac{f_0}{4 W_{\text{tot}}} \int_S \mu |\mathbf{H}|^2 \delta n\,dS$ [Hz].
    pub magnetic_contrib_hz: f64,
    /// Capacitive electric contribution $-\frac{f_0}{4 W_{\text{tot}}} \int_S \varepsilon |\mathbf{E}|^2 \delta n\,dS$ [Hz].
    pub electric_contrib_hz: f64,
    /// Reference wall-loss quality factor $Q_0$ at `temp_ref_k`.
    pub q0: f64,
    /// Shifted wall-loss quality factor $Q_{\text{new}}$ accounting for $\sigma(T)$ and $f_{\text{new}}$.
    pub q_new: f64,
    /// Quality factor shift $\Delta Q = Q_{\text{new}} - Q_0$.
    pub delta_q: f64,
}

/// Compute 3D Slater (1946) cavity resonant frequency perturbation and $\sigma(T)$ wall-loss $Q$
/// shift under boundary deformation (Slater 1946, Eq. 5; Pozar 2011, Eq. 6.72):
/// $$\frac{\Delta f}{f_0} = \frac{\int_S \left(\mu_0 \mu_r |\mathbf{H}|^2 - \varepsilon_0 \varepsilon_r |\mathbf{E}|^2\right)\delta n\,dS}
///   {\int_V \left(\mu_0 \mu_r |\mathbf{H}|^2 + \varepsilon_0 \varepsilon_r |\mathbf{E}|^2\right)dV}.$$
///
/// The denominator equals $4 W_{\text{tot}}$. On each boundary triangle, $|\mathbf{E}|^2$ is
/// integrated exactly via the 3-point degree-2 edge-midpoint rule, while $\mathbf{H}$ is constant
/// on the adjacent `Tet4`.
pub fn slater_cavity_detuning(
    mesh: &RfTetMesh,
    mode: &CavityMode,
    regions: &BTreeMap<u32, RfRegionSpec>,
    wall_material: Option<&RfMaterial>,
    deformation: CavityDeformation<'_>,
    temp_k: f64,
    temp_ref_k: f64,
) -> Result<SlaterDetuningResult, String> {
    if mode.e_edges.len() != mesh.topology.n_edges() {
        return Err("mode e_edges length does not match mesh edge count".into());
    }
    if !(mode.freq_hz > 0.0) || !(mode.stored_energy_j > 0.0) {
        return Err("cavity mode must have positive freq_hz and stored_energy_j".into());
    }
    match deformation {
        CavityDeformation::NormalDisplacement(dn) if dn.len() != mesh.bfaces.len() => {
            return Err("NormalDisplacement slice length must match mesh.bfaces.len()".into());
        }
        CavityDeformation::NodeDisplacement(u) if u.len() != mesh.nodes.len() => {
            return Err("NodeDisplacement slice length must match mesh.nodes.len()".into());
        }
        _ => {}
    }

    let geoms = precompute_elem_geoms(mesh)?;
    let default_region = RfRegionSpec { material: RfMaterial::vacuum(), temp_k: temp_ref_k, upml: None };
    let omega0 = 2.0 * PI * mode.freq_hz;
    let denom = 4.0 * mode.stored_energy_j;

    let (magnetic_contrib_hz, electric_contrib_hz) = match deformation {
        CavityDeformation::NormalDisplacement(slice) => {
            let mut mag_int = 0.0f64;
            let mut elec_int = 0.0f64;
            for (fi, bf) in mesh.bfaces.iter().enumerate() {
                let dn = slice[fi];
                if dn == 0.0 {
                    continue;
                }
                let ge = &geoms[bf.elem];
                let spec = regions.get(&mesh.region_id[bf.elem]).unwrap_or(&default_region);
                let (mu_inv, er) = region_lossless_tensors(spec, mode.freq_hz)?;
                let mu_t = spec.material.mu_tensor_3x3(mode.freq_hz);
                let curl_e = eval_curl_e_tet_r(ge, &mode.e_edges);
                let h = scale3(
                    [
                        mu_inv[0][0] * curl_e[0] + mu_inv[0][1] * curl_e[1] + mu_inv[0][2] * curl_e[2],
                        mu_inv[1][0] * curl_e[0] + mu_inv[1][1] * curl_e[1] + mu_inv[1][2] * curl_e[2],
                        mu_inv[2][0] * curl_e[0] + mu_inv[2][1] * curl_e[1] + mu_inv[2][2] * curl_e[2],
                    ],
                    1.0 / (omega0 * MU0),
                );
                let h_mu_h = h[0] * (mu_t[0][0].re * h[0] + mu_t[0][1].re * h[1] + mu_t[0][2].re * h[2])
                    + h[1] * (mu_t[1][0].re * h[0] + mu_t[1][1].re * h[1] + mu_t[1][2].re * h[2])
                    + h[2] * (mu_t[2][0].re * h[0] + mu_t[2][1].re * h[1] + mu_t[2][2].re * h[2]);
                mag_int += MU0 * h_mu_h.max(0.0) * bf.area * dn;

                let floc = face_local_vertices(mesh.tets[bf.elem], bf.nodes)?;
                let mut e2_surf = 0.0f64;
                for q in &TRI3_MID_PTS {
                    let mut lam = [0.0f64; 4];
                    for k in 0..3 {
                        lam[floc[k]] = q[k];
                    }
                    let e_pt = eval_e_tet_r(ge, &mode.e_edges, lam);
                    let e_eps_e = er[0] * e_pt[0] * e_pt[0] + er[1] * e_pt[1] * e_pt[1] + er[2] * e_pt[2] * e_pt[2];
                    e2_surf += e_eps_e * (bf.area / 3.0);
                }
                elec_int += EPS0 * e2_surf * dn;
            }
            (mode.freq_hz * (mag_int / denom), -mode.freq_hz * (elec_int / denom))
        }
        CavityDeformation::UniformThermalExpansion { .. } | CavityDeformation::NodeDisplacement(_) => {
            // Exact discrete FEM Hellmann-Feynman shape derivative of
            // e^T K(X) e = omega^2 e^T M(X) e for volumetric nodal displacements.
            let u_nodes: Vec<[f64; 3]> = match deformation {
                CavityDeformation::UniformThermalExpansion { alpha_cte_1_k, delta_t_k, center } => mesh
                    .nodes
                    .iter()
                    .map(|&x| scale3(sub3(x, center), alpha_cte_1_k * delta_t_k))
                    .collect(),
                CavityDeformation::NodeDisplacement(u) => u.to_vec(),
                CavityDeformation::NormalDisplacement(_) => unreachable!(),
            };
            let mut bmin = [f64::INFINITY; 3];
            let mut bmax = [f64::NEG_INFINITY; 3];
            for &x in &mesh.nodes {
                for d in 0..3 {
                    bmin[d] = bmin[d].min(x[d]);
                    bmax[d] = bmax[d].max(x[d]);
                }
            }
            let char_len = norm3(sub3(bmax, bmin));
            let max_u = u_nodes.iter().fold(0.0f64, |acc, &u| acc.max(norm3(u)));
            if max_u == 0.0 || char_len == 0.0 {
                (0.0, 0.0)
            } else {
                let tau = 1e-6 * char_len / max_u;
                let quad_km = |s: f64| -> Result<(f64, f64), String> {
                    let mut qk = 0.0f64;
                    let mut qm = 0.0f64;
                    for (ei, &t) in mesh.tets.iter().enumerate() {
                        let xe = [
                            add3(mesh.nodes[t[0] as usize], scale3(u_nodes[t[0] as usize], s)),
                            add3(mesh.nodes[t[1] as usize], scale3(u_nodes[t[1] as usize], s)),
                            add3(mesh.nodes[t[2] as usize], scale3(u_nodes[t[2] as usize], s)),
                            add3(mesh.nodes[t[3] as usize], scale3(u_nodes[t[3] as usize], s)),
                        ];
                        let (grads, vol) = tet4_grad_vol(xe)?;
                        let ge = &geoms[ei];
                        let mut curls = [[0.0; 3]; 6];
                        for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
                            curls[m] = scale3(cross3(grads[ia], grads[ib]), 2.0 * ge.signs[m]);
                        }
                        let spec = regions.get(&mesh.region_id[ei]).unwrap_or(&default_region);
                        let (mu_inv, er) = region_lossless_tensors(spec, mode.freq_hz)?;
                        let mu_c = [
                            [C64::new(mu_inv[0][0], 0.0), C64::new(mu_inv[0][1], 0.0), C64::new(mu_inv[0][2], 0.0)],
                            [C64::new(mu_inv[1][0], 0.0), C64::new(mu_inv[1][1], 0.0), C64::new(mu_inv[1][2], 0.0)],
                            [C64::new(mu_inv[2][0], 0.0), C64::new(mu_inv[2][1], 0.0), C64::new(mu_inv[2][2], 0.0)],
                        ];
                        let er_c = [C64::new(er[0], 0.0), C64::new(er[1], 0.0), C64::new(er[2], 0.0)];
                        let (ke, me) = tet4_nedelec_curl_curl_mass(&grads, &curls, vol, &ge.signs, mu_c, er_c);
                        for m in 0..6 {
                            let em = mode.e_edges[ge.edges[m]];
                            for n in 0..6 {
                                let en = mode.e_edges[ge.edges[n]];
                                qk += em * ke[m][n].re * en;
                                qm += em * me[m][n].re * en;
                            }
                        }
                    }
                    Ok((qk, qm))
                };
                let (qk0, qm0) = quad_km(0.0)?;
                let (qkp, qmp) = quad_km(tau)?;
                let (qkm, qmm) = quad_km(-tau)?;
                let dk_over_k = if qk0.abs() > 0.0 { (qkp - qkm) / (2.0 * tau * qk0) } else { 0.0 };
                let dm_over_m = if qm0.abs() > 0.0 { (qmp - qmm) / (2.0 * tau * qm0) } else { 0.0 };
                (0.5 * mode.freq_hz * dk_over_k, -0.5 * mode.freq_hz * dm_over_m)
            }
        }
    };
    let delta_f_hz = magnetic_contrib_hz + electric_contrib_hz;
    let frac_shift = delta_f_hz / mode.freq_hz;
    let new_freq_hz = (mode.freq_hz + delta_f_hz).max(1.0);

    let q0 = mode.q_c;
    let q_new = match wall_material {
        Some(wm) if q0.is_finite() && wm.sigma_at(temp_k) > 0.0 && wm.sigma_at(temp_ref_k) > 0.0 => {
            let rs_ref = wm.surface_impedance(mode.freq_hz, temp_ref_k).re;
            let rs_new = wm.surface_impedance(new_freq_hz, temp_k).re;
            if rs_new > 0.0 {
                q0 * (rs_ref / rs_new) * (new_freq_hz / mode.freq_hz)
            } else {
                q0
            }
        }
        _ => q0,
    };
    let delta_q = if q0.is_finite() && q_new.is_finite() { q_new - q0 } else { 0.0 };

    Ok(SlaterDetuningResult {
        f0_hz: mode.freq_hz,
        delta_f_hz,
        frac_shift,
        new_freq_hz,
        magnetic_contrib_hz,
        electric_contrib_hz,
        q0,
        q_new,
        delta_q,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count_nonconforming_faces(mesh: &RfTetMesh) -> usize {
        let mut fmap: HashMap<[u32; 3], usize> = HashMap::new();
        for t in &mesh.tets {
            for lf in &TET_FACES {
                let mut key = [t[lf[0]], t[lf[1]], t[lf[2]]];
                key.sort_unstable();
                *fmap.entry(key).or_insert(0) += 1;
            }
        }
        fmap.values().filter(|&&c| c != 1 && c != 2).count()
    }

    #[test]
    fn mesh_builders_conforming_and_volume_accurate() {
        let box_m = RfTetMesh::rectangular_box(0.04, 0.02, 0.03, 3, 2, 3).unwrap();
        assert_eq!(count_nonconforming_faces(&box_m), 0);
        assert!((box_m.total_volume() - 0.04 * 0.02 * 0.03).abs() < 1e-12);
        let expected_area = 2.0 * (0.04 * 0.02 + 0.04 * 0.03 + 0.02 * 0.03);
        assert!((box_m.total_surface_area() - expected_area).abs() < 1e-12);
        let mut tags: Vec<u32> = box_m.bfaces.iter().map(|f| f.face_tag).collect();
        tags.sort_unstable();
        tags.dedup();
        assert_eq!(tags, vec![1, 2, 3, 4, 5, 6]);

        let cyl_m = RfTetMesh::cylinder(0.05, 0.04, 3, 12, 2).unwrap();
        assert_eq!(count_nonconforming_faces(&cyl_m), 0);
        assert!((cyl_m.total_volume() / (PI * 0.05 * 0.05 * 0.04) - 1.0).abs() < 1e-10);
        let mut ctags: Vec<u32> = cyl_m.bfaces.iter().map(|f| f.face_tag).collect();
        ctags.sort_unstable();
        ctags.dedup();
        assert_eq!(ctags, vec![1, 2, 3]);

        let sph_m = RfTetMesh::sphere(0.05, 1).unwrap();
        assert_eq!(count_nonconforming_faces(&sph_m), 0);
        assert!((sph_m.total_volume() / ((4.0 / 3.0) * PI * 0.05f64.powi(3)) - 1.0).abs() < 1e-10);
        assert!(sph_m.bfaces.iter().all(|f| f.face_tag == FACE_SPHERE_SHELL));
    }

    #[test]
    fn analytic_cavity_references_match_textbook() {
        let sig = 5.8e7;
        let a = 0.05;
        let (f_cube, q_cube) = analytic_rect_cavity_te101(a, a, a, sig);
        let rs_cube = (PI * f_cube * MU0 / sig).sqrt();
        assert!((q_cube * rs_cube / ETA0 - PI / (3.0 * 2.0f64.sqrt())).abs() < 1e-12);

        let (r, h) = (0.05, 0.04);
        let (f_cyl, q_cyl) = analytic_cyl_cavity_tm010(r, h, sig);
        let ds_cyl = (1.0 / (PI * f_cyl * MU0 * sig)).sqrt();
        assert!((q_cyl - r * h / (ds_cyl * (r + h))).abs() / q_cyl < 1e-12);

        let (f_sph, q_sph) = analytic_sphere_cavity_tm011(r, sig);
        let ds_sph = (1.0 / (PI * f_sph * MU0 * sig)).sqrt();
        let expected_factor = 1.0 - 2.0 / (SPHERE_TM011_ROOT * SPHERE_TM011_ROOT);
        assert!((q_sph * ds_sph / r - expected_factor).abs() < 1e-12);
    }

    #[test]
    fn rect_cavity_te101_eigen_q_complex_and_slater() {
        let (a, b, d) = (0.04, 0.02, 0.03);
        let sig = 5.8e7;
        let (f_ex, q_ex) = analytic_rect_cavity_te101(a, b, d, sig);
        let mesh = RfTetMesh::rectangular_box(a, b, d, 4, 4, 4).unwrap();
        let mut wall_tags = BTreeMap::new();
        for tag in 1..=6 {
            wall_tags.insert(tag, RfMaterial::copper());
        }
        let opts = CavityOptions {
            n_modes: 1,
            wall_tags,
            refine_complex_q: true,
            ..Default::default()
        };
        let regions = BTreeMap::new();
        let res = solve_cavity_eigenmodes(&mesh, &regions, &opts).unwrap();
        assert_eq!(res.modes.len(), 1);
        let m = &res.modes[0];
        assert!((m.freq_hz / f_ex - 1.0).abs() < 0.02, "f={} vs {}", m.freq_hz, f_ex);
        assert!((m.q_c / q_ex - 1.0).abs() < 0.10, "Qc={} vs {}", m.q_c, q_ex);
        let fc = m.complex_freq_hz.unwrap();
        let qc = m.q_complex.unwrap();
        assert!(fc.re < m.freq_hz, "skin-depth penetration must shift f_r downward");
        assert!(fc.im > 0.0 && (qc / q_ex - 1.0).abs() < 0.10);
        assert!(m.complex_residual.unwrap() < 1e-10);

        // Uniform thermal expansion: df/f0 = -alpha_cte * dT.
        let alpha_cte = 16.5e-6;
        let dt = 60.0;
        let copper = RfMaterial::copper();
        let det = slater_cavity_detuning(
            &mesh,
            m,
            &regions,
            Some(&copper),
            CavityDeformation::UniformThermalExpansion {
                alpha_cte_1_k: alpha_cte,
                delta_t_k: dt,
                center: [0.5 * a, 0.5 * b, 0.5 * d],
            },
            293.15 + dt,
            293.15,
        )
        .unwrap();
        let expected_frac = -alpha_cte * dt;
        assert!((det.frac_shift / expected_frac - 1.0).abs() < 0.15);
        assert!(det.q_new < det.q0, "heating copper lowers conductivity and Q");

        // Inward dimple on top wall (high |E|) lowers f; inward dimple on x-wall (high |H|) raises f.
        let mut dn_top = vec![0.0; mesh.bfaces.len()];
        let mut dn_side = vec![0.0; mesh.bfaces.len()];
        for (i, bf) in mesh.bfaces.iter().enumerate() {
            if bf.face_tag == FACE_Y_MAX && (bf.centroid[0] - 0.5 * a).abs() < 0.25 * a && (bf.centroid[2] - 0.5 * d).abs() < 0.25 * d {
                dn_top[i] = 1e-4;
            }
            if bf.face_tag == FACE_X_MAX && (bf.centroid[2] - 0.5 * d).abs() < 0.25 * d {
                dn_side[i] = 1e-4;
            }
        }
        let d_top = slater_cavity_detuning(&mesh, m, &regions, None, CavityDeformation::NormalDisplacement(&dn_top), 293.15, 293.15).unwrap();
        let d_side = slater_cavity_detuning(&mesh, m, &regions, None, CavityDeformation::NormalDisplacement(&dn_side), 293.15, 293.15).unwrap();
        assert!(d_top.delta_f_hz < 0.0);
        assert!(d_side.delta_f_hz > 0.0);
    }

    #[test]
    fn cylinder_tm010_and_sphere_tm011_eigenmodes() {
        let (r, h) = (0.05, 0.04);
        let cyl = RfTetMesh::cylinder(r, h, 4, 16, 2).unwrap();
        let (f_cyl_ex, _) = analytic_cyl_cavity_tm010(r, h, 5.8e7);
        let res_c = solve_cavity_eigenmodes(&cyl, &BTreeMap::new(), &CavityOptions::default()).unwrap();
        assert!((res_c.modes[0].freq_hz / f_cyl_ex - 1.0).abs() < 0.03);

        let sph = RfTetMesh::sphere(r, 1).unwrap();
        let (f_sph_ex, _) = analytic_sphere_cavity_tm011(r, 5.8e7);
        let opts_s = CavityOptions { n_modes: 3, ..Default::default() };
        let res_s = solve_cavity_eigenmodes(&sph, &BTreeMap::new(), &opts_s).unwrap();
        assert_eq!(res_s.modes.len(), 3);
        for m in &res_s.modes {
            assert!((m.freq_hz / f_sph_ex - 1.0).abs() < 0.02);
        }
    }

    #[test]
    fn driven_wr90_waveguide_te10_s_params() {
        let (a, b, len) = (0.02286, 0.01016, 0.03);
        let freq = 10.0e9;
        let mesh = RfTetMesh::rectangular_box(a, b, len, 4, 2, 5).unwrap();
        let mut bcs = BTreeMap::new();
        bcs.insert(
            FACE_Z_MIN,
            RfBoundaryBc::WaveguideTe10Port {
                port_id: 0,
                origin: [0.5 * a, 0.5 * b, 0.0],
                u_dir: [1.0, 0.0, 0.0],
                v_dir: [0.0, 1.0, 0.0],
                width_a: a,
                height_b: b,
                eps_r: c_one(),
                mu_r: c_one(),
                incident_amp: c_one(),
            },
        );
        bcs.insert(
            FACE_Z_MAX,
            RfBoundaryBc::WaveguideTe10Port {
                port_id: 1,
                origin: [0.5 * a, 0.5 * b, len],
                u_dir: [1.0, 0.0, 0.0],
                v_dir: [0.0, 1.0, 0.0],
                width_a: a,
                height_b: b,
                eps_r: c_one(),
                mu_r: c_one(),
                incident_amp: c_zero(),
            },
        );
        let opts = DrivenOptions {
            freq_hz: freq,
            regions: BTreeMap::new(),
            bcs,
            interior_tbcs: Vec::new(),
            vol_source: None,
            extract_full_s_matrix: true,
        };
        let res = solve_driven_3d(&mesh, &opts).unwrap();
        assert!(res.residual < 1e-12);
        let s11 = res.s_matrix[0][0];
        let s21 = res.s_matrix[1][0];
        let s12 = res.s_matrix[0][1];
        assert!(s11.norm() < 0.08);
        assert!(s21.norm() > 0.97 && s21.norm() <= 1.0001);
        assert!(s11.norm_sqr() + s21.norm_sqr() <= 1.0001);
        assert!((s21 - s12).norm() < 1e-6);

        let k0 = 2.0 * PI * freq / C0;
        let kc = PI / a;
        let beta = (k0 * k0 - kc * kc).sqrt();
        let s21_ex = C64::new((-beta * len).cos(), (-beta * len).sin());
        assert!((s21 / s21_ex).im.abs() < 0.06);
    }

    #[test]
    fn driven_silver_muller_plane_wave_exact() {
        let freq = 3.0e9;
        let k0 = 2.0 * PI * freq / C0;
        let mesh = RfTetMesh::rectangular_box(0.02, 0.02, 0.04, 2, 2, 4).unwrap();
        let pw = PlaneWave { e0: [c_one(), c_zero(), c_zero()], k_dir: [0.0, 0.0, 1.0] };
        let mut bcs = BTreeMap::new();
        for tag in [FACE_X_MIN, FACE_X_MAX, FACE_Y_MIN, FACE_Y_MAX, FACE_Z_MIN, FACE_Z_MAX] {
            bcs.insert(tag, RfBoundaryBc::SilverMuller { e_inc: Some(pw) });
        }
        let opts = DrivenOptions {
            freq_hz: freq,
            regions: BTreeMap::new(),
            bcs,
            interior_tbcs: Vec::new(),
            vol_source: None,
            extract_full_s_matrix: false,
        };
        let res = solve_driven_3d(&mesh, &opts).unwrap();
        assert!(res.residual < 1e-12);
        // Check field at a tet centroid matches E_x(z) = exp(-j k0 z) within coarse Tet4 accuracy.
        let t = mesh.tets[0];
        let cz = 0.25 * (mesh.nodes[t[0] as usize][2] + mesh.nodes[t[1] as usize][2] + mesh.nodes[t[2] as usize][2] + mesh.nodes[t[3] as usize][2]);
        let ex_ex = C64::new((-k0 * cz).cos(), (-k0 * cz).sin());
        assert!((res.elem_e[0][0] - ex_ex).norm() < 0.15);
    }

    #[test]
    fn driven_upml_waveguide_low_reflection() {
        let (a, b, l_air, l_pml) = (0.02286, 0.01016, 0.03, 0.015);
        let freq = 10.0e9;
        let omega = 2.0 * PI * freq;
        let mut mesh = RfTetMesh::rectangular_box(a, b, l_air + l_pml, 4, 2, 8).unwrap();
        let sig_max = upml_sigma_max_optimal(l_pml, 2, 1e-4, 1.0);
        // Assign one region per z-slice inside the UPML.
        let mut regions = BTreeMap::new();
        regions.insert(0, RfRegionSpec::vacuum());
        mesh.set_region_by_fn(|ei, c| {
            if c[2] > l_air {
                1 + (ei as u32)
            } else {
                0
            }
        });
        for (ei, &rid) in mesh.region_id.iter().enumerate() {
            if rid == 0 {
                continue;
            }
            let t = mesh.tets[ei];
            let cz = 0.25 * (mesh.nodes[t[0] as usize][2] + mesh.nodes[t[1] as usize][2] + mesh.nodes[t[2] as usize][2] + mesh.nodes[t[3] as usize][2]);
            let sz = upml_stretch_factor(cz, l_air, l_pml, 2, 1.0, sig_max, omega);
            regions.insert(rid, RfRegionSpec { material: RfMaterial::vacuum(), temp_k: 293.15, upml: Some([c_one(), c_one(), sz]) });
        }
        let mut bcs = BTreeMap::new();
        bcs.insert(
            FACE_Z_MIN,
            RfBoundaryBc::WaveguideTe10Port {
                port_id: 0,
                origin: [0.5 * a, 0.5 * b, 0.0],
                u_dir: [1.0, 0.0, 0.0],
                v_dir: [0.0, 1.0, 0.0],
                width_a: a,
                height_b: b,
                eps_r: c_one(),
                mu_r: c_one(),
                incident_amp: c_one(),
            },
        );
        let opts = DrivenOptions {
            freq_hz: freq,
            regions,
            bcs,
            interior_tbcs: Vec::new(),
            vol_source: None,
            extract_full_s_matrix: true,
        };
        let res = solve_driven_3d(&mesh, &opts).unwrap();
        assert!(res.s_matrix[0][0].norm() < 0.15);
    }

    #[test]
    fn driven_lumped_port_lossy_energy_balance() {
        let (w, h, len) = (0.02, 0.005, 0.02);
        let freq = 2.45e9;
        let mesh = RfTetMesh::rectangular_box(w, h, len, 2, 2, 4).unwrap();
        let mut regions = BTreeMap::new();
        regions.insert(0, RfRegionSpec::new(RfMaterial::dielectric("Lossy", 2.2, 0.05, 1000.0, 1000.0, 1.0), 293.15));
        let mut bcs = BTreeMap::new();
        // Top/bottom plates PEC, left/right PMC (parallel-plate TEM line).
        bcs.insert(FACE_X_MIN, RfBoundaryBc::Pmc);
        bcs.insert(FACE_X_MAX, RfBoundaryBc::Pmc);
        let z0 = ETA0 * (h / w) / 2.2f64.sqrt();
        bcs.insert(
            FACE_Z_MIN,
            RfBoundaryBc::LumpedPort {
                port_id: 0,
                origin: [0.5 * w, 0.5 * h, 0.0],
                u_dir: [1.0, 0.0, 0.0],
                v_dir: [0.0, 1.0, 0.0],
                width: w,
                height: h,
                z0,
                v_inc: c_one(),
            },
        );
        bcs.insert(
            FACE_Z_MAX,
            RfBoundaryBc::LumpedPort {
                port_id: 1,
                origin: [0.5 * w, 0.5 * h, len],
                u_dir: [1.0, 0.0, 0.0],
                v_dir: [0.0, 1.0, 0.0],
                width: w,
                height: h,
                z0,
                v_inc: c_zero(),
            },
        );
        let opts = DrivenOptions {
            freq_hz: freq,
            regions,
            bcs,
            interior_tbcs: Vec::new(),
            vol_source: None,
            extract_full_s_matrix: true,
        };
        let res = solve_driven_3d(&mesh, &opts).unwrap();
        assert!(res.total_vol_loss_w > 0.0);
        assert!(res.q_rf_w_m3.iter().all(|&q| q >= 0.0));
        let p_inc = 0.5 / z0;
        let p_out = p_inc * (res.s_matrix[0][0].norm_sqr() + res.s_matrix[1][0].norm_sqr());
        let p_abs = p_inc - p_out;
        assert!((res.total_vol_loss_w / p_abs - 1.0).abs() < 0.05);
    }
}
