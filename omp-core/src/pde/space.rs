//! Finite-element spaces on simplicial meshes ([`SimplexMesh`]): degrees of freedom, their
//! orientation signs and the basis functions.
//!
//! | space | DOFs | basis | conformity |
//! |---|---|---|---|
//! | Lagrange P1 | vertices | λ_i | H¹ |
//! | Lagrange P2 | vertices + edges | λ_i(2λ_i − 1), 4λ_aλ_b | H¹ |
//! | Nédélec (first kind, lowest order) | edges | λ_a∇λ_b − λ_b∇λ_a (Whitney 1-forms) | H(curl) |
//! | Raviart–Thomas RT0 | facets | (x − x_opp)/(d·\|T\|) | H(div) |
//!
//! λ are the barycentric coordinates of the cell. Sources: Ciarlet (1978, "The Finite Element Method
//! for Elliptic Problems", §2.2) for the Lagrange elements; Whitney (1957), Nédélec (1980,
//! "Mixed finite elements in R³", Numer. Math. 35) and Monk (2003, Eq. 5.34) for the edge
//! elements; Raviart & Thomas (1977) and Brezzi & Fortin (1991, §III.3.1) for RT0.
//!
//! Normalization of the vector spaces: the Nédélec function of an edge has unit circulation
//! ∫_e φ·t ds = 1 along the global edge direction (lower → higher vertex) and zero along the other
//! edges; the RT0 function of a facet has unit flux ∫_f φ·n ds = 1 through it along the global
//! facet normal and zero through the others. A cell uses them with the sign of the global
//! orientation relative to its own (`Space::signs`), which makes tangential (normal) components
//! continuous across cells. Vector spaces use the affine cell map (straight cells).

use super::mesh::SimplexMesh;

/// Kind of finite-element space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceKind {
    /// continuous piecewise linear (Tri3 / Tet4)
    P1,
    /// continuous piecewise quadratic (Tri6 / Tet10)
    P2,
    /// Nédélec edge elements of the first kind, lowest order, H(curl)
    Nedelec1,
    /// Raviart–Thomas lowest order, H(div)
    Rt0,
}

impl SpaceKind {
    pub fn name(self) -> &'static str {
        match self {
            SpaceKind::P1 => "Lagrange P1",
            SpaceKind::P2 => "Lagrange P2",
            SpaceKind::Nedelec1 => "Nédélec (1st kind, lowest order)",
            SpaceKind::Rt0 => "Raviart–Thomas RT0",
        }
    }
    pub fn is_lagrange(self) -> bool {
        matches!(self, SpaceKind::P1 | SpaceKind::P2)
    }
    /// Polynomial order of the Lagrange spaces (1 for the vector spaces).
    pub fn order(self) -> usize {
        if self == SpaceKind::P2 { 2 } else { 1 }
    }
}

/// Barycentric coordinates and their reference gradients at reference point `xi`.
fn bary_ref(dim: usize, xi: [f64; 3]) -> ([f64; 4], [[f64; 3]; 4]) {
    if dim == 2 {
        ([1.0 - xi[0] - xi[1], xi[0], xi[1], 0.0], [[-1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0; 3]])
    } else {
        (
            [1.0 - xi[0] - xi[1] - xi[2], xi[0], xi[1], xi[2]],
            [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
    }
}

/// Lagrange shape functions of order 1 or 2 on the reference triangle (`dim` 2) or tetrahedron
/// (`dim` 3) at reference point `xi`, and their reference gradients. Order: vertices, then
/// (order 2) the local edges ([`super::mesh::TRI_EDGES`] / [`super::mesh::TET_EDGES`]).
pub fn lagrange_ref(dim: usize, order: usize, xi: [f64; 3]) -> ([f64; 10], [[f64; 3]; 10]) {
    let (l, dl) = bary_ref(dim, xi);
    let nv = dim + 1;
    let mut n = [0.0; 10];
    let mut dn = [[0.0; 3]; 10];
    if order <= 1 {
        for i in 0..nv {
            n[i] = l[i];
            dn[i] = dl[i];
        }
        return (n, dn);
    }
    for i in 0..nv {
        n[i] = l[i] * (2.0 * l[i] - 1.0);
        let f = 4.0 * l[i] - 1.0;
        dn[i] = [f * dl[i][0], f * dl[i][1], f * dl[i][2]];
    }
    let edges: &[[usize; 2]] = if dim == 2 { &super::mesh::TRI_EDGES } else { &super::mesh::TET_EDGES };
    for (k, e) in edges.iter().enumerate() {
        let (a, b) = (e[0], e[1]);
        n[nv + k] = 4.0 * l[a] * l[b];
        for j in 0..3 {
            dn[nv + k][j] = 4.0 * (l[a] * dl[b][j] + l[b] * dl[a][j]);
        }
    }
    (n, dn)
}

/// Number of local basis functions of a space on a cell of dimension `dim`.
pub fn local_count(kind: SpaceKind, dim: usize) -> usize {
    match (kind, dim) {
        (SpaceKind::P1, d) => d + 1,
        (SpaceKind::P2, 2) => 6,
        (SpaceKind::P2, _) => 10,
        (SpaceKind::Nedelec1, 2) => 3,
        (SpaceKind::Nedelec1, _) => 6,
        (SpaceKind::Rt0, d) => d + 1,
    }
}

/// A finite-element space on a mesh: the global DOFs of every cell and their orientation signs.
#[derive(Clone, Debug)]
pub struct Space {
    pub kind: SpaceKind,
    pub dim: usize,
    pub ndof: usize,
    /// local basis functions per cell
    pub nloc: usize,
    /// global DOF of local function k of cell c: `dofs[c * nloc + k]`
    pub dofs: Vec<u32>,
    /// orientation sign (±1) of local function k of cell c (1 for Lagrange spaces)
    pub signs: Vec<f64>,
}

impl Space {
    pub fn new(mesh: &SimplexMesh, kind: SpaceKind) -> Space {
        let dim = mesh.dim;
        let nloc = local_count(kind, dim);
        let nc = mesh.n_cells();
        let nv = mesh.nv();
        let mut dofs = Vec::with_capacity(nc * nloc);
        let mut signs = Vec::with_capacity(nc * nloc);
        let ndof = match kind {
            SpaceKind::P1 => mesh.nodes.len(),
            SpaceKind::P2 => mesh.nodes.len() + mesh.edges.len(),
            SpaceKind::Nedelec1 => mesh.edges.len(),
            SpaceKind::Rt0 => mesh.n_facets(),
        };
        for c in 0..nc {
            let cell = mesh.cells[c];
            match kind {
                SpaceKind::P1 | SpaceKind::P2 => {
                    for k in 0..nv {
                        dofs.push(cell[k]);
                        signs.push(1.0);
                    }
                    if kind == SpaceKind::P2 {
                        for k in 0..mesh.ne_local() {
                            dofs.push(mesh.nodes.len() as u32 + mesh.cell_edges[c][k]);
                            signs.push(1.0);
                        }
                    }
                }
                SpaceKind::Nedelec1 => {
                    for (k, e) in mesh.local_edges().iter().enumerate() {
                        dofs.push(mesh.cell_edges[c][k]);
                        signs.push(if cell[e[0]] < cell[e[1]] { 1.0 } else { -1.0 });
                    }
                }
                SpaceKind::Rt0 => {
                    for k in 0..nv {
                        let f = mesh.cell_facet(c, k);
                        dofs.push(f);
                        signs.push(rt_sign(mesh, c, k));
                    }
                }
            }
        }
        Space { kind, dim, ndof, nloc, dofs, signs }
    }

    #[inline]
    pub fn cell_dofs(&self, c: usize) -> &[u32] {
        &self.dofs[c * self.nloc..(c + 1) * self.nloc]
    }
    #[inline]
    pub fn cell_signs(&self, c: usize) -> &[f64] {
        &self.signs[c * self.nloc..(c + 1) * self.nloc]
    }

    /// Position of every DOF: Lagrange nodes (vertices, then edge mid points), edge mid points
    /// (Nédélec), facet centroids (RT0).
    pub fn dof_points(&self, mesh: &SimplexMesh) -> Vec<[f64; 3]> {
        match self.kind {
            SpaceKind::P1 => mesh.nodes.clone(),
            SpaceKind::P2 => mesh.nodes.iter().copied().chain(mesh.edge_mid.iter().copied()).collect(),
            SpaceKind::Nedelec1 => {
                mesh.edges.iter().map(|e| centroid(&[mesh.nodes[e[0] as usize], mesh.nodes[e[1] as usize]])).collect()
            }
            SpaceKind::Rt0 => (0..mesh.n_facets())
                .map(|f| centroid(&mesh.facet_vertices(f).iter().map(|&v| mesh.nodes[v as usize]).collect::<Vec<_>>()))
                .collect(),
        }
    }

    /// DOFs on boundary facets with one of `tags` (all boundary facets when `None`): Lagrange
    /// vertices and edges, Nédélec edges (tangential trace), RT0 facets (normal trace).
    pub fn boundary_dof_mask(&self, mesh: &SimplexMesh, tags: Option<&[u32]>) -> Vec<bool> {
        let mut m = vec![false; self.ndof];
        match self.kind {
            SpaceKind::P1 | SpaceKind::P2 => {
                for (v, &on) in mesh.boundary_vertex_mask(tags).iter().enumerate() {
                    if on {
                        m[v] = true;
                    }
                }
                if self.kind == SpaceKind::P2 {
                    let nv = mesh.nodes.len();
                    for (e, &on) in mesh.boundary_edge_mask(tags).iter().enumerate() {
                        if on {
                            m[nv + e] = true;
                        }
                    }
                }
            }
            SpaceKind::Nedelec1 => {
                for (e, &on) in mesh.boundary_edge_mask(tags).iter().enumerate() {
                    m[e] = on;
                }
            }
            SpaceKind::Rt0 => {
                for b in mesh.boundary_facets(tags) {
                    m[b.facet as usize] = true;
                }
            }
        }
        m
    }

    /// Local Lagrange DOFs (indices into `cell_dofs`) on local facet k of a cell: the facet vertices,
    /// then (P2) its edges.
    pub fn facet_local_dofs(&self, mesh: &SimplexMesh, k: usize) -> Vec<usize> {
        let fv = mesh.facet_local(k);
        let mut out = fv.clone();
        if self.kind == SpaceKind::P2 {
            let nv = mesh.nv();
            for (e, le) in mesh.local_edges().iter().enumerate() {
                if fv.contains(&le[0]) && fv.contains(&le[1]) {
                    out.push(nv + e);
                }
            }
        }
        out
    }
}

fn centroid(p: &[[f64; 3]]) -> [f64; 3] {
    let n = p.len() as f64;
    let mut c = [0.0; 3];
    for q in p {
        for i in 0..3 {
            c[i] += q[i] / n;
        }
    }
    c
}

/// Sign of the global normal of local facet k of cell c relative to the outward normal.
fn rt_sign(mesh: &SimplexMesh, c: usize, k: usize) -> f64 {
    let f = mesh.cell_facet(c, k) as usize;
    let fv: Vec<[f64; 3]> = mesh.facet_vertices(f).iter().map(|&v| mesh.nodes[v as usize]).collect();
    let opp = mesh.nodes[mesh.cells[c][mesh.facet_opposite(k)] as usize];
    let n = if mesh.dim == 2 {
        let t = [fv[1][0] - fv[0][0], fv[1][1] - fv[0][1]];
        [t[1], -t[0], 0.0]
    } else {
        let a = [fv[1][0] - fv[0][0], fv[1][1] - fv[0][1], fv[1][2] - fv[0][2]];
        let b = [fv[2][0] - fv[0][0], fv[2][1] - fv[0][1], fv[2][2] - fv[0][2]];
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let cen = centroid(&fv);
    let d = (cen[0] - opp[0]) * n[0] + (cen[1] - opp[1]) * n[1] + (cen[2] - opp[2]) * n[2];
    if d > 0.0 { 1.0 } else { -1.0 }
}

/// Values of the local basis functions of a vector space on an affine cell at a point with
/// barycentric coordinates `lam` (position `x`): for every local function its value [1/m (Nédélec),
/// 1/m^(d−1) (RT0)] and its curl (Nédélec: 3D vector; 2D: the scalar curl in the z component) or
/// divergence (RT0, in component 0). The cell signs are applied.
pub struct VectorBasis {
    pub val: [[f64; 3]; 6],
    pub dval: [[f64; 3]; 6],
    pub n: usize,
}

/// Whitney edge functions of cell c (barycentric gradients `g` from [`SimplexMesh::bary_grads`]).
pub fn nedelec_basis(mesh: &SimplexMesh, space: &Space, c: usize, lam: [f64; 4], g: &[[f64; 3]; 4]) -> VectorBasis {
    let s = space.cell_signs(c);
    let mut out = VectorBasis { val: [[0.0; 3]; 6], dval: [[0.0; 3]; 6], n: space.nloc };
    for (k, e) in mesh.local_edges().iter().enumerate() {
        let (a, b) = (e[0], e[1]);
        for i in 0..3 {
            out.val[k][i] = s[k] * (lam[a] * g[b][i] - lam[b] * g[a][i]);
        }
        let cr = [
            g[a][1] * g[b][2] - g[a][2] * g[b][1],
            g[a][2] * g[b][0] - g[a][0] * g[b][2],
            g[a][0] * g[b][1] - g[a][1] * g[b][0],
        ];
        out.dval[k] = [2.0 * s[k] * cr[0], 2.0 * s[k] * cr[1], 2.0 * s[k] * cr[2]];
    }
    out
}

/// Raviart–Thomas RT0 functions of cell c at position `x` (cell measure `meas`).
pub fn rt0_basis(mesh: &SimplexMesh, space: &Space, c: usize, x: [f64; 3], meas: f64) -> VectorBasis {
    let s = space.cell_signs(c);
    let d = mesh.dim as f64;
    let mut out = VectorBasis { val: [[0.0; 3]; 6], dval: [[0.0; 3]; 6], n: space.nloc };
    for k in 0..mesh.nv() {
        let p = mesh.nodes[mesh.cells[c][mesh.facet_opposite(k)] as usize];
        let f = s[k] / (d * meas);
        for i in 0..mesh.dim {
            out.val[k][i] = f * (x[i] - p[i]);
        }
        out.dval[k][0] = s[k] / meas;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lagrange_partition_of_unity() {
        for dim in [2, 3] {
            for order in [1, 2] {
                let (n, dn) = lagrange_ref(dim, order, [0.2, 0.3, 0.1]);
                let s: f64 = n.iter().sum();
                assert!((s - 1.0).abs() < 1e-14);
                for j in 0..3 {
                    let d: f64 = dn.iter().map(|g| g[j]).sum();
                    assert!(d.abs() < 1e-13);
                }
            }
        }
    }

    #[test]
    fn nedelec_unit_circulation_on_own_edge() {
        let m = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, 2, 2).unwrap();
        let sp = Space::new(&m, SpaceKind::Nedelec1);
        let (g, _) = m.bary_grads(0);
        for (k, e) in m.local_edges().iter().enumerate() {
            // tangential component at the edge midpoint times the edge length (constant along the edge)
            let mut lam = [0.0; 4];
            lam[e[0]] = 0.5;
            lam[e[1]] = 0.5;
            let b = nedelec_basis(&m, &sp, 0, lam, &g);
            let (pa, pb) = (m.nodes[m.cells[0][e[0]] as usize], m.nodes[m.cells[0][e[1]] as usize]);
            let t = [pb[0] - pa[0], pb[1] - pa[1], 0.0];
            let circ = b.val[k][0] * t[0] + b.val[k][1] * t[1];
            assert!((circ - sp.cell_signs(0)[k]).abs() < 1e-12);
        }
    }
}
