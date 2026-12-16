//! Simplicial meshes (triangles in 2D, tetrahedra in 3D) with the topology the finite-element
//! spaces of [`super::space`] need: global edges and faces with a fixed orientation, the edges and
//! faces of every cell, boundary facets with tags, and (optionally) curved edges.
//!
//! Conventions shared with `fe::ElemShape`:
//! * triangle local edges (0,1) (1,2) (2,0) — the order of the mid-side nodes of `Tri6`;
//! * tetrahedron local edges (0,1) (1,2) (2,0) (0,3) (1,3) (2,3) — the order of `Tet10`;
//! * tetrahedron local face k is the face opposite vertex k; triangle local facet k is local edge k
//!   (opposite vertex [`TRI_OPP`]`[k]`).
//!
//! Global orientation: an edge points from its lower to its higher global vertex index, a face
//! (a < b < c) has the normal (x_b − x_a) × (x_c − x_a). Cells are stored positively oriented
//! (counter-clockwise triangles, tetrahedra of positive volume): the constructor swaps vertices 1
//! and 2 of inverted cells. These orientations make the Nédélec and Raviart–Thomas spaces
//! conforming (tangential resp. normal continuity), see Monk (2003, "Finite Element Methods for
//! Maxwell's Equations", §5.5) and Brezzi & Fortin (1991, §III.3).
//!
//! Curved geometry: `edge_mid` holds the position of the mid point of every edge; when any of them
//! is off the straight midpoint (`curved`), cells are mapped isoparametrically with the quadratic
//! Lagrange map (Tri6 / Tet10 geometry), otherwise affinely.

use std::collections::HashMap;

pub const TRI_EDGES: [[usize; 2]; 3] = [[0, 1], [1, 2], [2, 0]];
pub const TET_EDGES: [[usize; 2]; 6] = [[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]];
/// Face k of a tetrahedron (opposite vertex k).
pub const TET_FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
/// Vertex of a triangle opposite its local edge k.
pub const TRI_OPP: [usize; 3] = [2, 0, 1];
/// Reference vertices of the triangle and the tetrahedron.
pub const REF_TRI: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
pub const REF_TET: [[f64; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// A boundary facet (edge in 2D, face in 3D): global facet index, the cell it belongs to, its local
/// index in that cell and its boundary tag.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BndFacet {
    pub facet: u32,
    pub cell: u32,
    pub local: u8,
    pub tag: u32,
}

/// Geometry of a cell at a reference point: position, Jacobian J[i][j] = ∂x_i/∂ξ_j, its
/// determinant and inverse inv[j][i] = ∂ξ_j/∂x_i (unused rows and columns of a 2D cell are zero).
#[derive(Clone, Copy, Debug)]
pub struct CellMap {
    pub x: [f64; 3],
    pub jac: [[f64; 3]; 3],
    pub det: f64,
    pub inv: [[f64; 3]; 3],
}

impl CellMap {
    /// Physical gradient of a function with reference gradient `g` (∇x = J⁻ᵀ ∇ξ).
    #[inline]
    pub fn grad(&self, g: [f64; 3]) -> [f64; 3] {
        let mut out = [0.0; 3];
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.inv[0][i] * g[0] + self.inv[1][i] * g[1] + self.inv[2][i] * g[2];
        }
        out
    }
    /// J·v (push-forward of a reference direction).
    #[inline]
    pub fn push(&self, v: [f64; 3]) -> [f64; 3] {
        let mut out = [0.0; 3];
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.jac[i][0] * v[0] + self.jac[i][1] * v[1] + self.jac[i][2] * v[2];
        }
        out
    }
}

#[derive(Clone, Debug, Default)]
pub struct SimplexMesh {
    /// 2 (triangles) or 3 (tetrahedra)
    pub dim: usize,
    /// vertex coordinates [m] (z = 0 in 2D)
    pub nodes: Vec<[f64; 3]>,
    /// vertex indices of every cell (triangles use the first three, the fourth is `u32::MAX`)
    pub cells: Vec<[u32; 4]>,
    /// region (material) index of every cell
    pub region: Vec<u32>,
    /// global edges (lower vertex, higher vertex)
    pub edges: Vec<[u32; 2]>,
    /// global edge of every local edge ([`TRI_EDGES`] / [`TET_EDGES`] order)
    pub cell_edges: Vec<[u32; 6]>,
    /// geometric mid point of every edge [m]
    pub edge_mid: Vec<[f64; 3]>,
    /// whether any edge is curved (quadratic cell map)
    pub curved: bool,
    /// 3D: global faces (sorted vertices)
    pub faces: Vec<[u32; 3]>,
    /// 3D: global face of every local face ([`TET_FACES`] order)
    pub cell_faces: Vec<[u32; 4]>,
    /// boundary facets (edges in 2D, faces in 3D)
    pub bnd: Vec<BndFacet>,
    /// names of the boundary tags (index = tag)
    pub tag_names: Vec<String>,
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}
fn mid(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])]
}

/// Inverse and determinant of the leading `dim`×`dim` block of `m` (other entries zero).
pub fn inverse(m: &[[f64; 3]; 3], dim: usize) -> ([[f64; 3]; 3], f64) {
    let mut inv = [[0.0; 3]; 3];
    if dim == 2 {
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let id = 1.0 / det;
        inv[0][0] = m[1][1] * id;
        inv[0][1] = -m[0][1] * id;
        inv[1][0] = -m[1][0] * id;
        inv[1][1] = m[0][0] * id;
        (inv, det)
    } else {
        let c0 = cross(m_col(m, 1), m_col(m, 2));
        let c1 = cross(m_col(m, 2), m_col(m, 0));
        let c2 = cross(m_col(m, 0), m_col(m, 1));
        let det = dot(m_col(m, 0), c0);
        let id = 1.0 / det;
        // rows of the inverse are the scaled cofactor vectors
        inv[0] = [c0[0] * id, c0[1] * id, c0[2] * id];
        inv[1] = [c1[0] * id, c1[1] * id, c1[2] * id];
        inv[2] = [c2[0] * id, c2[1] * id, c2[2] * id];
        (inv, det)
    }
}

fn m_col(m: &[[f64; 3]; 3], j: usize) -> [f64; 3] {
    [m[0][j], m[1][j], m[2][j]]
}

impl SimplexMesh {
    /// Builds the topology of a mesh from its vertices and cells (`dim` 2: the first three entries of
    /// every cell, 3: all four). Inverted cells are reoriented, degenerate ones are an error. All
    /// boundary facets get tag 0 ("boundary"); see [`SimplexMesh::tag_boundary`].
    pub fn new(
        dim: usize,
        nodes: Vec<[f64; 3]>,
        mut cells: Vec<[u32; 4]>,
        region: Vec<u32>,
    ) -> Result<SimplexMesh, String> {
        if dim != 2 && dim != 3 {
            return Err(format!("simplex mesh: dimension {dim} is not 2 or 3"));
        }
        if cells.is_empty() {
            return Err("simplex mesh: no cells".into());
        }
        let nv = dim + 1;
        let region = if region.len() == cells.len() { region } else { vec![0; cells.len()] };
        let n = nodes.len() as u32;
        for (ci, c) in cells.iter_mut().enumerate() {
            if c[..nv].iter().any(|&v| v >= n) {
                return Err(format!("simplex mesh: cell {ci} refers to a missing vertex"));
            }
            let p: Vec<[f64; 3]> = c[..nv].iter().map(|&v| nodes[v as usize]).collect();
            let vol = if dim == 2 {
                let a = sub(p[1], p[0]);
                let b = sub(p[2], p[0]);
                0.5 * (a[0] * b[1] - a[1] * b[0])
            } else {
                dot(sub(p[1], p[0]), cross(sub(p[2], p[0]), sub(p[3], p[0]))) / 6.0
            };
            let scale = norm(sub(p[1], p[0])).max(norm(sub(p[2], p[0])));
            if vol.abs() <= 1e-14 * scale.powi(dim as i32) || !vol.is_finite() {
                return Err(format!("simplex mesh: cell {ci} is degenerate (measure {vol:e})"));
            }
            if vol < 0.0 {
                c.swap(1, 2);
            }
            if dim == 2 {
                c[3] = u32::MAX;
            }
        }
        let mut m = SimplexMesh { dim, nodes, cells, region, ..Default::default() };
        m.build_topology();
        m.edge_mid = m.edges.iter().map(|e| mid(m.nodes[e[0] as usize], m.nodes[e[1] as usize])).collect();
        m.tag_names = vec!["boundary".into()];
        Ok(m)
    }

    fn build_topology(&mut self) {
        let dim = self.dim;
        let mut emap: HashMap<(u32, u32), u32> = HashMap::new();
        let mut fmap: HashMap<[u32; 3], u32> = HashMap::new();
        let mut face_count: Vec<u32> = Vec::new();
        let mut face_owner: Vec<(u32, u8)> = Vec::new();
        let mut edge_count: Vec<u32> = Vec::new();
        let mut edge_owner: Vec<(u32, u8)> = Vec::new();
        self.edges.clear();
        self.cell_edges = Vec::with_capacity(self.cells.len());
        self.faces.clear();
        self.cell_faces = Vec::with_capacity(if dim == 3 { self.cells.len() } else { 0 });
        let loc: &[[usize; 2]] = if dim == 2 { &TRI_EDGES } else { &TET_EDGES };
        for (ci, c) in self.cells.iter().enumerate() {
            let mut ce = [u32::MAX; 6];
            for (k, e) in loc.iter().enumerate() {
                let (a, b) = (c[e[0]], c[e[1]]);
                let key = (a.min(b), a.max(b));
                let id = *emap.entry(key).or_insert_with(|| {
                    self.edges.push([key.0, key.1]);
                    edge_count.push(0);
                    edge_owner.push((ci as u32, k as u8));
                    (self.edges.len() - 1) as u32
                });
                edge_count[id as usize] += 1;
                ce[k] = id;
            }
            self.cell_edges.push(ce);
            if dim == 3 {
                let mut cf = [u32::MAX; 4];
                for (k, f) in TET_FACES.iter().enumerate() {
                    let mut key = [c[f[0]], c[f[1]], c[f[2]]];
                    key.sort_unstable();
                    let id = *fmap.entry(key).or_insert_with(|| {
                        self.faces.push(key);
                        face_count.push(0);
                        face_owner.push((ci as u32, k as u8));
                        (self.faces.len() - 1) as u32
                    });
                    face_count[id as usize] += 1;
                    cf[k] = id;
                }
                self.cell_faces.push(cf);
            }
        }
        self.bnd.clear();
        if dim == 2 {
            for (e, &n) in edge_count.iter().enumerate() {
                if n == 1 {
                    let (cell, local) = edge_owner[e];
                    self.bnd.push(BndFacet { facet: e as u32, cell, local, tag: 0 });
                }
            }
        } else {
            for (f, &n) in face_count.iter().enumerate() {
                if n == 1 {
                    let (cell, local) = face_owner[f];
                    self.bnd.push(BndFacet { facet: f as u32, cell, local, tag: 0 });
                }
            }
        }
    }

    /// Vertices per cell.
    pub fn nv(&self) -> usize {
        self.dim + 1
    }
    /// Local edges per cell.
    pub fn ne_local(&self) -> usize {
        if self.dim == 2 { 3 } else { 6 }
    }
    /// Local edge table of the cell type.
    pub fn local_edges(&self) -> &'static [[usize; 2]] {
        if self.dim == 2 { &TRI_EDGES } else { &TET_EDGES }
    }
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }
    pub fn n_facets(&self) -> usize {
        if self.dim == 2 { self.edges.len() } else { self.faces.len() }
    }
    /// Reference vertices of the cell type.
    pub fn ref_vertices(&self) -> &'static [[f64; 3]] {
        if self.dim == 2 { &REF_TRI } else { &REF_TET }
    }
    /// Local vertices of facet `k` of a cell (edge k in 2D, face k in 3D).
    pub fn facet_local(&self, k: usize) -> Vec<usize> {
        if self.dim == 2 { TRI_EDGES[k].to_vec() } else { TET_FACES[k].to_vec() }
    }
    /// Local vertex opposite local facet k.
    pub fn facet_opposite(&self, k: usize) -> usize {
        if self.dim == 2 { TRI_OPP[k] } else { k }
    }
    /// Global facet of local facet k of cell c.
    pub fn cell_facet(&self, c: usize, k: usize) -> u32 {
        if self.dim == 2 { self.cell_edges[c][k] } else { self.cell_faces[c][k] }
    }
    /// Vertices of global facet f.
    pub fn facet_vertices(&self, f: usize) -> Vec<u32> {
        if self.dim == 2 { self.edges[f].to_vec() } else { self.faces[f].to_vec() }
    }

    /// Vertex coordinates of cell c.
    pub fn cell_points(&self, c: usize) -> [[f64; 3]; 4] {
        let mut p = [[0.0; 3]; 4];
        for k in 0..self.nv() {
            p[k] = self.nodes[self.cells[c][k] as usize];
        }
        p
    }

    /// Affine (straight-sided) cell: gradients of the barycentric coordinates [1/m] and the measure
    /// (area [m²] / volume [m³]).
    pub fn bary_grads(&self, c: usize) -> ([[f64; 3]; 4], f64) {
        let p = self.cell_points(c);
        let mut jac = [[0.0; 3]; 3];
        for j in 0..self.dim {
            let d = sub(p[j + 1], p[0]);
            for i in 0..self.dim {
                jac[i][j] = d[i];
            }
        }
        let (inv, det) = inverse(&jac, self.dim);
        let mut g = [[0.0; 3]; 4];
        // λ_{j+1} = ξ_j → ∇λ_{j+1} = row j of J⁻¹; λ_0 = 1 − Σ ξ_j
        for j in 0..self.dim {
            g[j + 1] = [inv[j][0], inv[j][1], inv[j][2]];
            for i in 0..3 {
                g[0][i] -= inv[j][i];
            }
        }
        let fact = if self.dim == 2 { 0.5 } else { 1.0 / 6.0 };
        (g, det.abs() * fact)
    }

    /// Measure of the cell with the affine map.
    pub fn measure(&self, c: usize) -> f64 {
        self.bary_grads(c).1
    }

    /// Geometry nodes of cell c: vertices, then (curved meshes) the edge mid points.
    pub fn geometry_nodes(&self, c: usize) -> ([[f64; 3]; 10], usize) {
        let mut g = [[0.0; 3]; 10];
        let nv = self.nv();
        for k in 0..nv {
            g[k] = self.nodes[self.cells[c][k] as usize];
        }
        if !self.curved {
            return (g, nv);
        }
        let ne = self.ne_local();
        for k in 0..ne {
            g[nv + k] = self.edge_mid[self.cell_edges[c][k] as usize];
        }
        (g, nv + ne)
    }

    /// Cell map at reference point `xi` (affine, or quadratic on curved meshes).
    pub fn map(&self, c: usize, xi: [f64; 3]) -> CellMap {
        let (g, ng) = self.geometry_nodes(c);
        let order = if ng > self.nv() { 2 } else { 1 };
        let (n, dn) = super::space::lagrange_ref(self.dim, order, xi);
        let mut x = [0.0; 3];
        let mut jac = [[0.0; 3]; 3];
        for k in 0..ng {
            for i in 0..3 {
                x[i] += n[k] * g[k][i];
            }
            for i in 0..self.dim {
                for j in 0..self.dim {
                    jac[i][j] += g[k][i] * dn[k][j];
                }
            }
        }
        let (inv, det) = inverse(&jac, self.dim);
        CellMap { x, jac, det, inv }
    }

    /// Defines the boundary tags: `names[tag]`, and `f(facet centroid, outward unit normal)` gives
    /// the tag of every boundary facet.
    pub fn tag_boundary(&mut self, names: Vec<String>, f: impl Fn([f64; 3], [f64; 3]) -> u32) {
        let tags: Vec<u32> = self
            .bnd
            .iter()
            .map(|b| {
                let (c, n, _) = self.facet_geometry(b);
                f(c, n)
            })
            .collect();
        for (b, t) in self.bnd.iter_mut().zip(tags) {
            b.tag = t;
        }
        self.tag_names = names;
    }

    /// Straight-facet centroid, outward unit normal and measure (length / area) of a boundary facet.
    pub fn facet_geometry(&self, b: &BndFacet) -> ([f64; 3], [f64; 3], f64) {
        let c = b.cell as usize;
        let k = b.local as usize;
        let lv = self.facet_local(k);
        let pts: Vec<[f64; 3]> = lv.iter().map(|&v| self.nodes[self.cells[c][v] as usize]).collect();
        let opp = self.nodes[self.cells[c][self.facet_opposite(k)] as usize];
        let nf = pts.len() as f64;
        let mut cen = [0.0; 3];
        for p in &pts {
            for i in 0..3 {
                cen[i] += p[i] / nf;
            }
        }
        if self.curved && self.dim == 2 {
            // centroid of the curved edge ≈ its mid node
            cen = self.edge_mid[b.facet as usize];
        }
        let (mut n, meas) = if self.dim == 2 {
            let t = sub(pts[1], pts[0]);
            let l = norm(t);
            ([t[1] / l, -t[0] / l, 0.0], l)
        } else {
            let a = cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]));
            let l = norm(a);
            ([a[0] / l, a[1] / l, a[2] / l], 0.5 * l)
        };
        if dot(n, sub(cen, opp)) < 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        (cen, n, meas)
    }

    /// Moves the mid point of every edge to `f(edge vertex a, edge vertex b, straight midpoint)`
    /// (e.g. onto an arc); the mesh becomes curved when any point moves.
    pub fn set_edge_mid(&mut self, f: impl Fn(usize, usize, [f64; 3]) -> [f64; 3]) {
        let mut curved = false;
        for (e, ed) in self.edges.iter().enumerate() {
            let (a, b) = (ed[0] as usize, ed[1] as usize);
            let m0 = mid(self.nodes[a], self.nodes[b]);
            let m = f(a, b, m0);
            let l = norm(sub(self.nodes[a], self.nodes[b]));
            if norm(sub(m, m0)) > 1e-12 * l {
                curved = true;
            }
            self.edge_mid[e] = m;
        }
        self.curved = curved;
    }

    /// Boundary facets with one of `tags` (all when `None`).
    pub fn boundary_facets(&self, tags: Option<&[u32]>) -> impl Iterator<Item = &BndFacet> {
        self.bnd.iter().filter(move |b| tags.is_none_or(|t| t.contains(&b.tag)))
    }

    /// Whether each vertex lies on a boundary facet with one of `tags` (all when `None`).
    pub fn boundary_vertex_mask(&self, tags: Option<&[u32]>) -> Vec<bool> {
        let mut m = vec![false; self.nodes.len()];
        for b in self.boundary_facets(tags) {
            for v in self.facet_vertices(b.facet as usize) {
                m[v as usize] = true;
            }
        }
        m
    }

    /// Whether each edge lies on a boundary facet with one of `tags` (all when `None`).
    pub fn boundary_edge_mask(&self, tags: Option<&[u32]>) -> Vec<bool> {
        let mut m = vec![false; self.edges.len()];
        for b in self.boundary_facets(tags) {
            if self.dim == 2 {
                m[b.facet as usize] = true;
            } else {
                let c = b.cell as usize;
                let fl = TET_FACES[b.local as usize];
                for (k, e) in TET_EDGES.iter().enumerate() {
                    if fl.contains(&e[0]) && fl.contains(&e[1]) {
                        m[self.cell_edges[c][k] as usize] = true;
                    }
                }
            }
        }
        m
    }

    /// Total measure of the domain (area / volume, with the cell maps of a curved mesh).
    pub fn total_measure(&self) -> f64 {
        let q = super::quad::simplex(self.dim, if self.curved { 4 } else { 1 });
        (0..self.n_cells())
            .map(|c| q.pts.iter().zip(&q.w).map(|(x, w)| w * self.map(c, *x).det.abs()).sum::<f64>())
            .sum()
    }

    // ------------------------------------------------------------------------------- generators

    /// Rectangle [x0, x0 + lx] × [y0, y0 + ly] in nx × ny squares, each split into two triangles
    /// along alternating diagonals (no preferred direction). Tags: 0 left, 1 right, 2 bottom, 3 top.
    pub fn rectangle(x0: f64, y0: f64, lx: f64, ly: f64, nx: usize, ny: usize) -> Result<SimplexMesh, String> {
        if !(lx > 0.0 && ly > 0.0) {
            return Err(format!("rectangle mesh: the sides must be positive (lx = {lx}, ly = {ly})"));
        }
        let (nx, ny) = (nx.max(1), ny.max(1));
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                nodes.push([x0 + lx * i as f64 / nx as f64, y0 + ly * j as f64 / ny as f64, 0.0]);
            }
        }
        let mut cells = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let a = (j * (nx + 1) + i) as u32;
                let b = a + 1;
                let c = a + nx as u32 + 1;
                let d = c + 1;
                if (i + j) % 2 == 0 {
                    cells.push([a, b, d, u32::MAX]);
                    cells.push([a, d, c, u32::MAX]);
                } else {
                    cells.push([a, b, c, u32::MAX]);
                    cells.push([b, d, c, u32::MAX]);
                }
            }
        }
        let n = cells.len();
        let mut m = SimplexMesh::new(2, nodes, cells, vec![0; n])?;
        let tol = 1e-9 * lx.max(ly);
        m.tag_boundary(vec!["left".into(), "right".into(), "bottom".into(), "top".into()], |c, _| {
            if (c[0] - x0).abs() < tol {
                0
            } else if (c[0] - x0 - lx).abs() < tol {
                1
            } else if (c[1] - y0).abs() < tol {
                2
            } else {
                3
            }
        });
        Ok(m)
    }

    /// Annulus r_in ≤ r ≤ r_out around (cx, cy) with nr rings and nt sectors; the edge mid points
    /// lie on the polar map (`curved`), so P2 elements see the exact circles. Tags: 0 inner, 1 outer.
    pub fn annulus(cx: f64, cy: f64, r_in: f64, r_out: f64, nr: usize, nt: usize) -> Result<SimplexMesh, String> {
        if !(r_in > 0.0 && r_out > r_in) {
            return Err(format!("annulus mesh: needs 0 < r_in < r_out (r_in = {r_in}, r_out = {r_out})"));
        }
        let (nr, nt) = (nr.max(1), nt.max(6));
        let mut nodes = Vec::with_capacity((nr + 1) * nt);
        let mut polar = Vec::with_capacity((nr + 1) * nt);
        for i in 0..=nr {
            let r = r_in + (r_out - r_in) * i as f64 / nr as f64;
            for j in 0..nt {
                let t = 2.0 * std::f64::consts::PI * j as f64 / nt as f64;
                nodes.push([cx + r * t.cos(), cy + r * t.sin(), 0.0]);
                polar.push((r, t));
            }
        }
        let mut cells = Vec::with_capacity(2 * nr * nt);
        for i in 0..nr {
            for j in 0..nt {
                let a = (i * nt + j) as u32;
                let b = (i * nt + (j + 1) % nt) as u32;
                let c = a + nt as u32;
                let d = b + nt as u32;
                if (i + j) % 2 == 0 {
                    cells.push([a, b, d, u32::MAX]);
                    cells.push([a, d, c, u32::MAX]);
                } else {
                    cells.push([a, b, c, u32::MAX]);
                    cells.push([b, d, c, u32::MAX]);
                }
            }
        }
        let n = cells.len();
        let mut m = SimplexMesh::new(2, nodes, cells, vec![0; n])?;
        m.set_edge_mid(|a, b, _| {
            let (ra, ta) = polar[a];
            let (rb, tb) = polar[b];
            let pi = std::f64::consts::PI;
            let dt = (tb - ta + pi).rem_euclid(2.0 * pi) - pi;
            let (r, t) = (0.5 * (ra + rb), ta + 0.5 * dt);
            [cx + r * t.cos(), cy + r * t.sin(), 0.0]
        });
        let rm = 0.5 * (r_in + r_out);
        m.tag_boundary(vec!["inner".into(), "outer".into()], |c, _| {
            if ((c[0] - cx).powi(2) + (c[1] - cy).powi(2)).sqrt() < rm { 0 } else { 1 }
        });
        Ok(m)
    }

    /// Box [lo, hi] in n[0] × n[1] × n[2] cubes, each split into six tetrahedra around its main
    /// diagonal (Kuhn triangulation, conforming across cubes). Tags: 0 x0, 1 x1, 2 y0, 3 y1, 4 z0, 5 z1.
    pub fn brick(lo: [f64; 3], hi: [f64; 3], n: [usize; 3]) -> Result<SimplexMesh, String> {
        let n = [n[0].max(1), n[1].max(1), n[2].max(1)];
        let size = sub(hi, lo);
        if size.iter().any(|&s| s <= 0.0) {
            return Err("box mesh: hi must exceed lo in every direction".into());
        }
        let id = |i: usize, j: usize, k: usize| ((k * (n[1] + 1) + j) * (n[0] + 1) + i) as u32;
        let mut nodes = Vec::new();
        for k in 0..=n[2] {
            for j in 0..=n[1] {
                for i in 0..=n[0] {
                    nodes.push([
                        lo[0] + size[0] * i as f64 / n[0] as f64,
                        lo[1] + size[1] * j as f64 / n[1] as f64,
                        lo[2] + size[2] * k as f64 / n[2] as f64,
                    ]);
                }
            }
        }
        let mut cells = Vec::new();
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    // v[b] with b = dx + 2 dy + 4 dz
                    let v: Vec<u32> = (0..8).map(|b| id(i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1))).collect();
                    for path in [[1, 3], [1, 5], [2, 3], [2, 6], [4, 5], [4, 6]] {
                        cells.push([v[0], v[path[0]], v[path[1]], v[7]]);
                    }
                }
            }
        }
        let nc = cells.len();
        let mut m = SimplexMesh::new(3, nodes, cells, vec![0; nc])?;
        let tol = 1e-9 * size.iter().cloned().fold(0.0, f64::max);
        let names = ["x0", "x1", "y0", "y1", "z0", "z1"].iter().map(|s| s.to_string()).collect();
        m.tag_boundary(names, |c, _| {
            for d in 0..3 {
                if (c[d] - lo[d]).abs() < tol {
                    return 2 * d as u32;
                }
                if (c[d] - hi[d]).abs() < tol {
                    return 2 * d as u32 + 1;
                }
            }
            0
        });
        Ok(m)
    }

    /// From a mesh of the FE mesher (`fe::Mesh` with Tri3 / Tri6 or Tet4 / Tet10 elements): the
    /// corner nodes become the vertices, mid-side nodes the edge mid points (curved boundaries of
    /// quadratic meshes are kept). `to_local` maps node positions into the coordinates of the PDE
    /// (for a 2D part: the part plane, z = 0).
    pub fn from_fe_mesh(fm: &crate::fe::Mesh, to_local: impl Fn([f64; 3]) -> [f64; 3]) -> Result<SimplexMesh, String> {
        use crate::fe::ElemShape;
        let (dim, quad) = match fm.shape {
            ElemShape::Tri3 => (2, false),
            ElemShape::Tri6 => (2, true),
            ElemShape::Tet4 => (3, false),
            ElemShape::Tet10 => (3, true),
            s => return Err(format!("PDE meshes need triangles or tetrahedra (got {s:?})")),
        };
        let nv = dim + 1;
        let mut vmap: Vec<u32> = vec![u32::MAX; fm.nodes.len()];
        let mut nodes = Vec::new();
        let mut cells = Vec::with_capacity(fm.elems.len());
        for (ei, e) in fm.elems.iter().enumerate() {
            if e.len() < nv {
                return Err(format!("mesh element {ei} has {} nodes", e.len()));
            }
            let mut c = [u32::MAX; 4];
            for k in 0..nv {
                let g = e[k] as usize;
                if g >= fm.nodes.len() {
                    return Err(format!("mesh element {ei} refers to a missing node"));
                }
                if vmap[g] == u32::MAX {
                    vmap[g] = nodes.len() as u32;
                    nodes.push(to_local(fm.nodes[g]));
                }
                c[k] = vmap[g];
            }
            cells.push(c);
        }
        let region =
            if fm.elem_region.len() == fm.elems.len() { fm.elem_region.clone() } else { vec![0; fm.elems.len()] };
        let mut m = SimplexMesh::new(dim, nodes, cells, region)?;
        if quad {
            let loc: &[[usize; 2]] = if dim == 2 { &TRI_EDGES } else { &TET_EDGES };
            let mut mids: HashMap<(u32, u32), [f64; 3]> = HashMap::new();
            for e in &fm.elems {
                if e.len() < nv + loc.len() {
                    continue;
                }
                for (k, le) in loc.iter().enumerate() {
                    let (a, b) = (vmap[e[le[0]] as usize], vmap[e[le[1]] as usize]);
                    mids.insert((a.min(b), a.max(b)), to_local(fm.nodes[e[nv + k] as usize]));
                }
            }
            m.set_edge_mid(|a, b, m0| mids.get(&(a.min(b) as u32, a.max(b) as u32)).copied().unwrap_or(m0));
        }
        Ok(m)
    }

    /// Outline edges of a 2D mesh as segments (for drawing), curved edges as two segments.
    pub fn outline_segments(&self) -> Vec<[[f64; 2]; 2]> {
        let mut out = Vec::new();
        for b in &self.bnd {
            let vs = self.facet_vertices(b.facet as usize);
            let (pa, pb) = (self.nodes[vs[0] as usize], self.nodes[vs[1] as usize]);
            if self.dim != 2 {
                continue;
            }
            if self.curved {
                let m = self.edge_mid[b.facet as usize];
                out.push([[pa[0], pa[1]], [m[0], m[1]]]);
                out.push([[m[0], m[1]], [pb[0], pb[1]]]);
            } else {
                out.push([[pa[0], pa[1]], [pb[0], pb[1]]]);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangle_topology_counts() {
        let m = SimplexMesh::rectangle(0.0, 0.0, 2.0, 1.0, 4, 3).unwrap();
        assert_eq!(m.cells.len(), 24);
        assert_eq!(m.nodes.len(), 20);
        // Euler: V − E + F = 1
        assert_eq!(m.nodes.len() as i64 - m.edges.len() as i64 + m.cells.len() as i64, 1);
        assert_eq!(m.bnd.len(), 2 * (4 + 3));
        assert!((m.total_measure() - 2.0).abs() < 1e-12);
    }

    #[test]
    fn annulus_area_is_exact_with_curved_edges() {
        let m = SimplexMesh::annulus(0.0, 0.0, 0.5, 1.0, 4, 16).unwrap();
        assert!(m.curved);
        let exact = std::f64::consts::PI * (1.0 - 0.25);
        assert!((m.total_measure() - exact).abs() / exact < 2e-4);
    }

    #[test]
    fn brick_volume_and_faces() {
        let m = SimplexMesh::brick([0.0; 3], [1.0, 2.0, 1.0], [2, 2, 2]).unwrap();
        assert_eq!(m.cells.len(), 48);
        assert!((m.total_measure() - 2.0).abs() < 1e-12);
        assert_eq!(m.bnd.len(), 6 * 2 * 4);
    }
}
