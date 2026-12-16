//! 3D field post-processing between meshes (pure Rust, no Chrono needed):
//!
//! * [`mapper`] — non-conformal field mapping between unstructured tetrahedral meshes: nearest node,
//!   consistent (shape-function) interpolation, and **conservative** mapping through a *supermesh*
//!   (exact tet-tet intersection volumes found with an AABB tree) for volume fields, and
//!   triangle-triangle overlap areas for surface fluxes / forces. Conservative maps preserve the
//!   integrated quantity to round-off (about 1e-14 relative).
//! * [`clip`] — tetrahedron / half-space / tetrahedron clipping used by the supermesh and clip planes.
//! * [`rbf`] — radial basis function interpolation of scattered data (Wendland C2 / C0 / C4,
//!   Gaussian, polyharmonic kernels) with polynomial augmentation.
//! * [`field_calc`] — expression language over nodal fields: `+ - * / ^`, `grad`, `div`, `curl`,
//!   `mag`, `dot`, `cross`, component access (`u.x`, `T.xy`), tensor invariants, `qcrit`, `lambda2`.
//! * [`vortex`] — Q-criterion and lambda-2 vortex identification from velocity gradients.
//! * [`probes`] — point probes, line probes (sampled and exact piecewise-linear integrals) and
//!   clip planes / plane sections of tetrahedral meshes.
//! * [`case_diff`] — field difference between two cases on the same or on different meshes.
//! * [`grid`] — uniform cell-centered grids (CFD volume frames) with the same gradient / sampling API.
//! * [`vtu`] — ASCII VTU reader / writer so the tools work on exported results.
//! * [`tools`] — JSON front ends for the MCP tools (`map_field`, `field_calculator`, `vortex_cores`,
//!   `probe_line`, `diff_cases`) and for the CLI.
//! * [`workflow`] — thermal-field-to-structural-mesh workflow (mapped temperatures, equivalent
//!   nodal thermal loads) used by the example and the tests.
//!
//! # Conventions
//!
//! SI units throughout. Tetrahedra are stored with positive orientation
//! (`det[b-a, c-a, d-a] > 0`); boundary triangles are oriented with outward normals. Nodal fields
//! are piecewise linear (P1). Vectors are `[f64; 3]`, tensors `[f64; 9]` row-major with
//! `T[3*i + j] = d u_i / d x_j` for a velocity gradient.

pub mod case_diff;
pub mod clip;
pub mod field_calc;
pub mod grid;
pub mod mapper;
pub mod probes;
pub mod rbf;
pub mod tools;
pub mod vortex;
pub mod vtu;
pub mod workflow;

pub use crate::fe::geom::{V3, add, cross, dot, norm, scale, sub};

use std::collections::HashMap;

/// Signed volume of the tetrahedron `(a, b, c, d)`.
#[inline]
pub fn signed_volume(a: V3, b: V3, c: V3, d: V3) -> f64 {
    dot(cross(sub(b, a), sub(c, a)), sub(d, a)) / 6.0
}

/// Barycentric map of a tetrahedron: `lambda_{1..3} = inv * (x - a)`, `lambda_0 = 1 - sum`.
#[derive(Clone, Copy, Debug)]
pub struct BaryMap {
    pub origin: V3,
    pub inv: [[f64; 3]; 3],
    /// the tetrahedron is degenerate (zero volume): `inv` is zero
    pub degenerate: bool,
}

impl BaryMap {
    pub fn new(p: &[V3; 4]) -> BaryMap {
        let e1 = sub(p[1], p[0]);
        let e2 = sub(p[2], p[0]);
        let e3 = sub(p[3], p[0]);
        // columns of M are e1, e2, e3; inverse via cofactors
        let c1 = cross(e2, e3);
        let c2 = cross(e3, e1);
        let c3 = cross(e1, e2);
        let det = dot(e1, c1);
        if det.abs() < 1e-300 {
            return BaryMap { origin: p[0], inv: [[0.0; 3]; 3], degenerate: true };
        }
        let id = 1.0 / det;
        // rows of the inverse are c1, c2, c3 divided by det
        BaryMap { origin: p[0], inv: [scale(c1, id), scale(c2, id), scale(c3, id)], degenerate: false }
    }

    /// Barycentric coordinates `[l0, l1, l2, l3]` of `x`.
    #[inline]
    pub fn eval(&self, x: V3) -> [f64; 4] {
        let d = sub(x, self.origin);
        let l1 = dot(self.inv[0], d);
        let l2 = dot(self.inv[1], d);
        let l3 = dot(self.inv[2], d);
        [1.0 - l1 - l2 - l3, l1, l2, l3]
    }

    /// Gradients of the four linear shape functions (constant in the element).
    pub fn grads(&self) -> [V3; 4] {
        let g1 = self.inv[0];
        let g2 = self.inv[1];
        let g3 = self.inv[2];
        [[-(g1[0] + g2[0] + g3[0]), -(g1[1] + g2[1] + g3[1]), -(g1[2] + g2[2] + g3[2])], g1, g2, g3]
    }
}

/// Unstructured tetrahedral mesh (all tetrahedra positively oriented).
#[derive(Clone, Debug, Default)]
pub struct TetMesh {
    pub nodes: Vec<V3>,
    pub tets: Vec<[u32; 4]>,
}

/// Faces of a positively oriented tet `(a, b, c, d)` with outward orientation, as local indices.
pub const TET_FACES: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];

impl TetMesh {
    /// Builds a mesh from nodes and tetrahedra; negatively oriented tets are flipped, indices checked.
    pub fn new(nodes: Vec<V3>, mut tets: Vec<[u32; 4]>) -> Result<TetMesh, String> {
        let n = nodes.len() as u32;
        for (e, t) in tets.iter_mut().enumerate() {
            if t.iter().any(|i| *i >= n) {
                return Err(format!("tetrahedron {e} references a node beyond the {n} nodes"));
            }
            let v =
                signed_volume(nodes[t[0] as usize], nodes[t[1] as usize], nodes[t[2] as usize], nodes[t[3] as usize]);
            if v < 0.0 {
                t.swap(2, 3);
            }
        }
        Ok(TetMesh { nodes, tets })
    }

    /// Converts a finite element mesh: Tet4 and Tet10 (corner nodes), Hex8 and Hex20 (corners, split
    /// into 6 tetrahedra around the diagonal 0-6). Other element shapes are an error.
    pub fn from_fe(mesh: &crate::fe::Mesh) -> Result<TetMesh, String> {
        use crate::fe::ElemShape;
        let mut tets: Vec<[u32; 4]> = Vec::with_capacity(mesh.elems.len());
        match mesh.shape {
            ElemShape::Tet4 | ElemShape::Tet10 => {
                for e in &mesh.elems {
                    if e.len() < 4 {
                        return Err("tetrahedron with fewer than 4 nodes".into());
                    }
                    tets.push([e[0], e[1], e[2], e[3]]);
                }
            }
            ElemShape::Hex8 | ElemShape::Hex20 => {
                const SPLIT: [[usize; 4]; 6] =
                    [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]];
                for e in &mesh.elems {
                    if e.len() < 8 {
                        return Err("hexahedron with fewer than 8 nodes".into());
                    }
                    for s in SPLIT.iter() {
                        tets.push([e[s[0]], e[s[1]], e[s[2]], e[s[3]]]);
                    }
                }
            }
            other => return Err(format!("post3d needs a solid mesh (Tet4/Tet10/Hex8/Hex20), got {other:?}")),
        }
        TetMesh::new(mesh.nodes.clone(), tets)
    }

    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }
    pub fn n_tets(&self) -> usize {
        self.tets.len()
    }

    #[inline]
    pub fn tet_points(&self, e: usize) -> [V3; 4] {
        let t = self.tets[e];
        [self.nodes[t[0] as usize], self.nodes[t[1] as usize], self.nodes[t[2] as usize], self.nodes[t[3] as usize]]
    }

    /// Volume of every tetrahedron.
    pub fn volumes(&self) -> Vec<f64> {
        (0..self.tets.len())
            .map(|e| {
                let p = self.tet_points(e);
                signed_volume(p[0], p[1], p[2], p[3]).abs()
            })
            .collect()
    }

    pub fn volume(&self) -> f64 {
        self.volumes().iter().sum()
    }

    /// Lumped nodal weights `int phi_a dV` (one quarter of the volume of every adjacent tet).
    pub fn lumped_mass(&self) -> Vec<f64> {
        let mut m = vec![0.0; self.nodes.len()];
        for (e, v) in self.volumes().iter().enumerate() {
            for &a in &self.tets[e] {
                m[a as usize] += 0.25 * v;
            }
        }
        m
    }

    /// Integral of a piecewise linear nodal field over the mesh (exact for P1 data).
    pub fn integrate_nodal(&self, f: &[f64]) -> f64 {
        let mut s = 0.0;
        for (e, v) in self.volumes().iter().enumerate() {
            let t = self.tets[e];
            s += v * 0.25 * (f[t[0] as usize] + f[t[1] as usize] + f[t[2] as usize] + f[t[3] as usize]);
        }
        s
    }

    pub fn element_centroids(&self) -> Vec<V3> {
        (0..self.tets.len())
            .map(|e| {
                let p = self.tet_points(e);
                scale(add(add(p[0], p[1]), add(p[2], p[3])), 0.25)
            })
            .collect()
    }

    pub fn bbox(&self) -> (V3, V3) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &self.nodes {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        (lo, hi)
    }

    /// Boundary triangles (faces that belong to one tetrahedron) with outward orientation.
    pub fn boundary_tris(&self) -> Vec<[u32; 3]> {
        let mut count: HashMap<[u32; 3], (u32, [u32; 3])> = HashMap::new();
        for t in &self.tets {
            for f in TET_FACES.iter() {
                let tri = [t[f[0]], t[f[1]], t[f[2]]];
                let mut key = tri;
                key.sort_unstable();
                let ent = count.entry(key).or_insert((0, tri));
                ent.0 += 1;
            }
        }
        let mut out: Vec<[u32; 3]> = count.values().filter(|(c, _)| *c == 1).map(|(_, t)| *t).collect();
        out.sort_unstable();
        out
    }

    /// Structured box `[lo, hi]` with `n` cells per axis, every cell split into 6 tetrahedra along a
    /// body diagonal (conforming). `flip` mirrors the split diagonals so two meshes of the same box
    /// do not share faces. Interior nodes are moved by up to `jitter * h` (deterministic in `seed`),
    /// the boundary stays planar so the mesh fills the box exactly.
    pub fn box_mesh(n: [usize; 3], lo: V3, hi: V3, jitter: f64, seed: u64, flip: bool) -> TetMesh {
        let np = [n[0] + 1, n[1] + 1, n[2] + 1];
        let h = [(hi[0] - lo[0]) / n[0] as f64, (hi[1] - lo[1]) / n[1] as f64, (hi[2] - lo[2]) / n[2] as f64];
        let idx = |i: usize, j: usize, k: usize| ((k * np[1] + j) * np[0] + i) as u32;
        let mut nodes: Vec<V3> = Vec::with_capacity(np[0] * np[1] * np[2]);
        for k in 0..np[2] {
            for j in 0..np[1] {
                for i in 0..np[0] {
                    let mut p = [lo[0] + i as f64 * h[0], lo[1] + j as f64 * h[1], lo[2] + k as f64 * h[2]];
                    let interior = i > 0 && i < n[0] && j > 0 && j < n[1] && k > 0 && k < n[2];
                    if interior && jitter > 0.0 {
                        let id = idx(i, j, k) as u64;
                        for c in 0..3 {
                            p[c] += jitter * h[c] * (unit_hash(seed, id, c as u64) - 0.5) * 2.0;
                        }
                    }
                    nodes.push(p);
                }
            }
        }
        const PERMS: [[usize; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        let mut tets: Vec<[u32; 4]> = Vec::with_capacity(6 * n[0] * n[1] * n[2]);
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    for perm in PERMS.iter() {
                        let mut c = [0usize; 3];
                        let mut v = [0u32; 4];
                        for s in 0..4 {
                            if s > 0 {
                                c[perm[s - 1]] = 1;
                            }
                            let a = if flip { 1 - c[0] } else { c[0] };
                            v[s] = idx(i + a, j + c[1], k + c[2]);
                        }
                        tets.push(v);
                    }
                }
            }
        }
        TetMesh::new(nodes, tets).expect("box mesh indices are valid")
    }
}

/// Deterministic hash to [0, 1) (splitmix64).
pub fn unit_hash(seed: u64, a: u64, b: u64) -> f64 {
    let mut z = seed
        .wrapping_add(a.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(b.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x94D0_49BB_1331_11EB);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

// ------------------------------------------------------------------------------------------ AABB tree

/// Axis-aligned bounding box tree over a set of boxes (items are identified by their index).
#[derive(Clone, Debug, Default)]
pub struct Bvh {
    nodes: Vec<BvhNode>,
    idx: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    lo: V3,
    hi: V3,
    /// children (internal node) or first item (leaf)
    a: u32,
    b: u32,
    /// number of items of a leaf, 0 for an internal node
    count: u32,
}

const LEAF_SIZE: usize = 4;

impl Bvh {
    /// Builds a tree over `boxes` (`(lo, hi)` per item).
    pub fn build(boxes: &[(V3, V3)]) -> Bvh {
        let mut idx: Vec<u32> = (0..boxes.len() as u32).collect();
        let mut nodes: Vec<BvhNode> = Vec::new();
        if !boxes.is_empty() {
            let n = idx.len();
            Self::build_rec(boxes, &mut idx, 0, n, &mut nodes);
        }
        Bvh { nodes, idx }
    }

    fn build_rec(boxes: &[(V3, V3)], idx: &mut [u32], s: usize, e: usize, nodes: &mut Vec<BvhNode>) -> u32 {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut clo = [f64::INFINITY; 3];
        let mut chi = [f64::NEG_INFINITY; 3];
        for &i in &idx[s..e] {
            let b = &boxes[i as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(b.0[k]);
                hi[k] = hi[k].max(b.1[k]);
                let c = 0.5 * (b.0[k] + b.1[k]);
                clo[k] = clo[k].min(c);
                chi[k] = chi[k].max(c);
            }
        }
        let me = nodes.len() as u32;
        if e - s <= LEAF_SIZE {
            nodes.push(BvhNode { lo, hi, a: s as u32, b: 0, count: (e - s) as u32 });
            return me;
        }
        nodes.push(BvhNode { lo, hi, a: 0, b: 0, count: 0 });
        let mut axis = 0;
        for k in 1..3 {
            if chi[k] - clo[k] > chi[axis] - clo[axis] {
                axis = k;
            }
        }
        idx[s..e].sort_by(|&p, &q| {
            let cp = boxes[p as usize].0[axis] + boxes[p as usize].1[axis];
            let cq = boxes[q as usize].0[axis] + boxes[q as usize].1[axis];
            cp.partial_cmp(&cq).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mid = s + (e - s) / 2;
        let l = Self::build_rec(boxes, idx, s, mid, nodes);
        let r = Self::build_rec(boxes, idx, mid, e, nodes);
        nodes[me as usize].a = l;
        nodes[me as usize].b = r;
        me
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Appends the items whose box overlaps `[lo, hi]` to `out`.
    pub fn query_box(&self, lo: V3, hi: V3, boxes: &[(V3, V3)], out: &mut Vec<u32>) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack: Vec<u32> = vec![0];
        while let Some(ni) = stack.pop() {
            let n = &self.nodes[ni as usize];
            if (0..3).any(|k| n.hi[k] < lo[k] || n.lo[k] > hi[k]) {
                continue;
            }
            if n.count > 0 {
                for q in n.a..n.a + n.count {
                    let it = self.idx[q as usize];
                    let b = &boxes[it as usize];
                    if (0..3).all(|k| b.1[k] >= lo[k] && b.0[k] <= hi[k]) {
                        out.push(it);
                    }
                }
            } else {
                stack.push(n.a);
                stack.push(n.b);
            }
        }
    }

    /// Nearest item to `p`: `dist(item, p)` is the exact distance to the item, which must not be less
    /// than the distance of `p` to the item's box. Returns `(item, distance)`.
    pub fn nearest(&self, p: V3, dist: &dyn Fn(u32, V3) -> f64) -> Option<(u32, f64)> {
        if self.nodes.is_empty() {
            return None;
        }
        let mut best: Option<(u32, f64)> = None;
        let mut stack: Vec<(u32, f64)> = vec![(0, 0.0)];
        while let Some((ni, d0)) = stack.pop() {
            if let Some((_, bd)) = best {
                if d0 >= bd {
                    continue;
                }
            }
            let n = &self.nodes[ni as usize];
            if n.count > 0 {
                for q in n.a..n.a + n.count {
                    let it = self.idx[q as usize];
                    let d = dist(it, p);
                    if best.map_or(true, |(_, bd)| d < bd) {
                        best = Some((it, d));
                    }
                }
            } else {
                let da = box_dist(&self.nodes[n.a as usize], p);
                let db = box_dist(&self.nodes[n.b as usize], p);
                // visit the nearer child first (pushed last)
                if da < db {
                    stack.push((n.b, db));
                    stack.push((n.a, da));
                } else {
                    stack.push((n.a, da));
                    stack.push((n.b, db));
                }
            }
        }
        best
    }
}

fn box_dist(n: &BvhNode, p: V3) -> f64 {
    let mut s = 0.0;
    for k in 0..3 {
        let d = (n.lo[k] - p[k]).max(0.0).max(p[k] - n.hi[k]);
        s += d * d;
    }
    s.sqrt()
}

/// Bounding boxes of all tetrahedra of a mesh, padded by `pad`.
pub fn tet_boxes(m: &TetMesh, pad: f64) -> Vec<(V3, V3)> {
    (0..m.tets.len())
        .map(|e| {
            let p = m.tet_points(e);
            let mut lo = p[0];
            let mut hi = p[0];
            for q in &p[1..] {
                for k in 0..3 {
                    lo[k] = lo[k].min(q[k]);
                    hi[k] = hi[k].max(q[k]);
                }
            }
            ([lo[0] - pad, lo[1] - pad, lo[2] - pad], [hi[0] + pad, hi[1] + pad, hi[2] + pad])
        })
        .collect()
}

/// Locates points in the tetrahedra of a mesh (AABB tree plus barycentric tests).
pub struct TetLocator<'a> {
    pub mesh: &'a TetMesh,
    boxes: Vec<(V3, V3)>,
    bvh: Bvh,
    bary: Vec<BaryMap>,
    /// tolerance on barycentric coordinates for "inside"
    pub tol: f64,
}

impl<'a> TetLocator<'a> {
    pub fn new(mesh: &'a TetMesh) -> TetLocator<'a> {
        let (lo, hi) = mesh.bbox();
        let size = norm(sub(hi, lo)).max(1e-300);
        let boxes = tet_boxes(mesh, 1e-9 * size);
        let bvh = Bvh::build(&boxes);
        let bary: Vec<BaryMap> = (0..mesh.tets.len()).map(|e| BaryMap::new(&mesh.tet_points(e))).collect();
        TetLocator { mesh, boxes, bvh, bary, tol: 1e-9 }
    }

    /// Tetrahedron containing `x` (the one with the largest smallest barycentric coordinate when
    /// the point is on a shared face) and its barycentric coordinates.
    pub fn locate(&self, x: V3) -> Option<(usize, [f64; 4])> {
        let mut cand: Vec<u32> = Vec::new();
        self.bvh.query_box(x, x, &self.boxes, &mut cand);
        let mut best: Option<(usize, [f64; 4], f64)> = None;
        for &c in &cand {
            let m = &self.bary[c as usize];
            if m.degenerate {
                continue;
            }
            let l = m.eval(x);
            let mn = l.iter().cloned().fold(f64::INFINITY, f64::min);
            if mn >= -self.tol && best.as_ref().map_or(true, |b| mn > b.2) {
                best = Some((c as usize, l, mn));
            }
        }
        best.map(|(e, l, _)| (e, l))
    }

    /// Value of the nodal field `f` at `x` (None outside the mesh).
    pub fn sample(&self, f: &[f64], x: V3) -> Option<f64> {
        let (e, l) = self.locate(x)?;
        let t = self.mesh.tets[e];
        Some(l[0] * f[t[0] as usize] + l[1] * f[t[1] as usize] + l[2] * f[t[2] as usize] + l[3] * f[t[3] as usize])
    }

    pub fn bary_map(&self, e: usize) -> &BaryMap {
        &self.bary[e]
    }
    pub fn boxes(&self) -> &[(V3, V3)] {
        &self.boxes
    }
    pub fn bvh(&self) -> &Bvh {
        &self.bvh
    }
}

/// Domain a field lives on: points, gradient operator, quadrature weights.
pub trait Domain3: Sync {
    fn n_points(&self) -> usize;
    fn point(&self, i: usize) -> V3;
    /// Gradient of a scalar field at every point (exact for linear fields).
    fn grad_scalar(&self, f: &[f64]) -> Vec<V3>;
    /// Volume associated with every point (sums to the domain volume).
    fn weights(&self) -> Vec<f64>;
}

impl Domain3 for TetMesh {
    fn n_points(&self) -> usize {
        self.nodes.len()
    }
    fn point(&self, i: usize) -> V3 {
        self.nodes[i]
    }

    /// P1 gradient per element, recovered to the nodes by volume-weighted averaging.
    fn grad_scalar(&self, f: &[f64]) -> Vec<V3> {
        let ge = self.element_gradients(f);
        let vol = self.volumes();
        let mut g = vec![[0.0; 3]; self.nodes.len()];
        let mut w = vec![0.0; self.nodes.len()];
        for (e, t) in self.tets.iter().enumerate() {
            for &a in t {
                let a = a as usize;
                for k in 0..3 {
                    g[a][k] += vol[e] * ge[e][k];
                }
                w[a] += vol[e];
            }
        }
        for a in 0..g.len() {
            if w[a] > 0.0 {
                g[a] = scale(g[a], 1.0 / w[a]);
            }
        }
        g
    }

    fn weights(&self) -> Vec<f64> {
        self.lumped_mass()
    }
}

impl TetMesh {
    /// Constant gradient of the P1 field `f` in every tetrahedron.
    pub fn element_gradients(&self, f: &[f64]) -> Vec<V3> {
        (0..self.tets.len())
            .map(|e| {
                let m = BaryMap::new(&self.tet_points(e));
                if m.degenerate {
                    return [0.0; 3];
                }
                let gr = m.grads();
                let t = self.tets[e];
                let mut g = [0.0; 3];
                for a in 0..4 {
                    let fa = f[t[a] as usize];
                    for k in 0..3 {
                        g[k] += fa * gr[a][k];
                    }
                }
                g
            })
            .collect()
    }

    /// Volume-weighted nodal average of an element field.
    pub fn element_to_nodal(&self, fe: &[f64]) -> Vec<f64> {
        let vol = self.volumes();
        let mut s = vec![0.0; self.nodes.len()];
        let mut w = vec![0.0; self.nodes.len()];
        for (e, t) in self.tets.iter().enumerate() {
            for &a in t {
                s[a as usize] += vol[e] * fe[e];
                w[a as usize] += vol[e];
            }
        }
        for a in 0..s.len() {
            if w[a] > 0.0 {
                s[a] /= w[a];
            }
        }
        s
    }
}

/// Anything a field can be sampled on at arbitrary points (tet meshes, grids).
pub trait Sample3 {
    /// Value of the point field `f` at `x`, `None` outside the domain.
    fn sample(&self, f: &[f64], x: V3) -> Option<f64>;
}

impl<'a> Sample3 for TetLocator<'a> {
    fn sample(&self, f: &[f64], x: V3) -> Option<f64> {
        TetLocator::sample(self, f, x)
    }
}
