//! Geometry for finite element parts: constructive solid geometry (CSG) of primitives in 3D
//! and in the plane, closed triangle surface meshes (STL / OBJ) and their signed distance
//! functions (negative inside), used by the meshers.

use super::cache::KeyedOnce;
use super::patch::PatchInfo;
use super::{BoolOp, Feature, Shape};
use std::sync::{Arc, OnceLock};
pub use crate::math::{
    m3_mul_v as mat_vec, v3_add as add, v3_cross as cross, v3_dot as dot, v3_norm as norm, v3_scale as scale, v3_sub as sub,
};

pub type V3 = [f64; 3];

pub fn unit(a: V3) -> V3 {
    let l = norm(a);
    if l < 1e-300 { [0.0, 0.0, 1.0] } else { scale(a, 1.0 / l) }
}
pub fn dist(a: V3, b: V3) -> f64 {
    norm(sub(a, b))
}

/// Rotation matrix (rows) from Euler angles in degrees, applied X then Y then Z (absolute).
pub fn rot_matrix(deg: V3) -> [[f64; 3]; 3] {
    let (sx, cx) = deg[0].to_radians().sin_cos();
    let (sy, cy) = deg[1].to_radians().sin_cos();
    let (sz, cz) = deg[2].to_radians().sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    matmul(rz, matmul(ry, rx))
}

pub fn matmul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}
pub fn mat_t_vec(m: [[f64; 3]; 3], v: V3) -> V3 {
    [
        m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2],
        m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2],
        m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2],
    ]
}

/// Axis-aligned box.
#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub lo: V3,
    pub hi: V3,
}

impl Aabb {
    pub fn empty() -> Aabb {
        Aabb { lo: [f64::INFINITY; 3], hi: [f64::NEG_INFINITY; 3] }
    }
    pub fn add(&mut self, p: V3) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(p[k]);
            self.hi[k] = self.hi[k].max(p[k]);
        }
    }
    pub fn merge(&mut self, o: &Aabb) {
        self.add(o.lo);
        self.add(o.hi);
    }
    pub fn pad(&self, d: f64) -> Aabb {
        Aabb {
            lo: [self.lo[0] - d, self.lo[1] - d, self.lo[2] - d],
            hi: [self.hi[0] + d, self.hi[1] + d, self.hi[2] + d],
        }
    }
    pub fn is_valid(&self) -> bool {
        (0..3).all(|k| self.lo[k] <= self.hi[k])
    }
    pub fn diag(&self) -> f64 {
        dist(self.lo, self.hi)
    }
    pub fn center(&self) -> V3 {
        scale(add(self.lo, self.hi), 0.5)
    }
}

// ------------------------------------------------------------------ triangle surface meshes

/// Closed triangle surface mesh with a bounding volume hierarchy for distance queries and
/// ray-parity inside tests.
#[derive(Debug)]
pub struct TriSurface {
    pub verts: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
    pub bbox: Aabb,
    /// surface patch of each triangle for an import (B-rep face, group or smooth region, see
    /// [`patch`](super::patch)); empty for surfaces built in code
    pub face_of: Vec<u32>,
    /// description of every patch, indexed by patch number
    pub patches: Vec<PatchInfo>,
    /// implicit description of every patch for the hexahedral mesher, built when first needed
    fit: std::sync::OnceLock<Vec<PatchFit>>,
    /// unit normal of each triangle (zero for a degenerate one)
    tri_n: Vec<V3>,
    bvh: Bvh,
}

/// Bounding volume hierarchy of a set of triangles: a binary tree in depth-first order, split at
/// the median of the triangle centres along the longest axis of their bounds.
#[derive(Debug, Default)]
pub(crate) struct Bvh {
    nodes: Vec<BvhNode>,
    /// triangle numbers; the triangles of a leaf are a range of it
    order: Vec<u32>,
    /// padding of the boxes for ray tests (round-off at the borders of flat boxes)
    pad: f64,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    lo: V3,
    hi: V3,
    /// inner node: index of the right child (the left one follows the node); leaf: first position
    /// in `order`
    a: u32,
    /// number of triangles of a leaf, 0 for an inner node
    n: u32,
}

/// Triangles per leaf of the hierarchy.
const BVH_LEAF: usize = 4;

/// Squared distance of `p` from the box `[lo, hi]`.
pub(crate) fn box_dist2(lo: V3, hi: V3, p: V3) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        let e = (lo[k] - p[k]).max(p[k] - hi[k]).max(0.0);
        d2 += e * e;
    }
    d2
}

impl Bvh {
    /// Approximate heap footprint [bytes] of the BVH nodes and triangle index ordering.
    pub(crate) fn approx_bytes(&self) -> usize {
        self.nodes.capacity() * std::mem::size_of::<BvhNode>()
            + self.order.capacity() * std::mem::size_of::<u32>()
    }

    /// Hierarchy of the triangles `ids` of a surface.
    pub(crate) fn build(verts: &[V3], tris: &[[u32; 3]], ids: Vec<u32>, diag: f64) -> Bvh {
        if ids.is_empty() {
            return Bvh::default();
        }
        // box and centre of each of the triangles, by position in `ids`
        let boxes: Vec<(V3, V3, V3)> = ids
            .iter()
            .map(|t| {
                let mut b = Aabb::empty();
                for k in tris[*t as usize] {
                    b.add(verts[k as usize]);
                }
                (b.lo, b.hi, scale(add(b.lo, b.hi), 0.5))
            })
            .collect();
        let mut at: Vec<u32> = (0..ids.len() as u32).collect();
        let mut nodes = Vec::with_capacity(ids.len() / 2 + 1);
        Bvh::split(&mut nodes, &boxes, &mut at, 0);
        Bvh { nodes, order: at.iter().map(|i| ids[*i as usize]).collect(), pad: 1e-9 * diag }
    }

    fn split(nodes: &mut Vec<BvhNode>, boxes: &[(V3, V3, V3)], order: &mut [u32], offset: usize) -> usize {
        let id = nodes.len();
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        let (mut clo, mut chi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for t in order.iter() {
            let b = &boxes[*t as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(b.0[k]);
                hi[k] = hi[k].max(b.1[k]);
                clo[k] = clo[k].min(b.2[k]);
                chi[k] = chi[k].max(b.2[k]);
            }
        }
        nodes.push(BvhNode { lo, hi, a: offset as u32, n: order.len() as u32 });
        if order.len() <= BVH_LEAF {
            return id;
        }
        let axis = (0..3)
            .max_by(|a, b| (chi[*a] - clo[*a]).partial_cmp(&(chi[*b] - clo[*b])).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0);
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |x, y| {
            boxes[*x as usize].2[axis]
                .partial_cmp(&boxes[*y as usize].2[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.cmp(y))
        });
        let (l, r) = order.split_at_mut(mid);
        Bvh::split(nodes, boxes, l, offset);
        let right = Bvh::split(nodes, boxes, r, offset + mid);
        nodes[id].a = right as u32;
        nodes[id].n = 0;
        id
    }

    /// Nearest triangle to `p`: the closest point, its distance and the triangle (`usize::MAX` if
    /// there is none).
    pub(crate) fn closest(&self, verts: &[V3], tris: &[[u32; 3]], p: V3) -> (V3, f64, usize) {
        let mut best = (p, f64::INFINITY, usize::MAX);
        if self.nodes.is_empty() {
            return best;
        }
        let mut best2 = f64::INFINITY;
        let mut stack = [0u32; 128];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let id = stack[sp] as usize;
            let nd = &self.nodes[id];
            if box_dist2(nd.lo, nd.hi, p) >= best2 {
                continue;
            }
            if nd.n > 0 {
                for k in 0..nd.n {
                    let ti = self.order[(nd.a + k) as usize];
                    let t = tris[ti as usize];
                    let q = closest_on_tri(p, verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
                    let d2 = dot(sub(p, q), sub(p, q));
                    if d2 < best2 {
                        best2 = d2;
                        best = (q, d2.sqrt(), ti as usize);
                    }
                }
            } else {
                // the nearer child is visited first
                let (l, r) = (id + 1, nd.a as usize);
                let (dl, dr) = (
                    box_dist2(self.nodes[l].lo, self.nodes[l].hi, p),
                    box_dist2(self.nodes[r].lo, self.nodes[r].hi, p),
                );
                let (first, second) = if dl <= dr { (l, r) } else { (r, l) };
                stack[sp] = second as u32;
                stack[sp + 1] = first as u32;
                sp += 2;
            }
        }
        best
    }

    /// Calls `f` with the number of every triangle whose closest point to `p` is within `tol`.
    pub(crate) fn near(&self, verts: &[V3], tris: &[[u32; 3]], p: V3, tol: f64, f: &mut impl FnMut(usize)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 128];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let id = stack[sp] as usize;
            let nd = &self.nodes[id];
            if box_dist2(nd.lo, nd.hi, p) > tol * tol {
                continue;
            }
            if nd.n > 0 {
                for k in 0..nd.n {
                    let ti = self.order[(nd.a + k) as usize];
                    let t = tris[ti as usize];
                    if dist(closest_on_tri(p, verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]), p)
                        <= tol
                    {
                        f(ti as usize);
                    }
                }
            } else {
                stack[sp] = id as u32 + 1;
                stack[sp + 1] = nd.a;
                sp += 2;
            }
        }
    }

    /// Number of triangles the ray `o + t·d`, `t > 0` crosses.
    pub(crate) fn crossings(&self, verts: &[V3], tris: &[[u32; 3]], o: V3, d: V3) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        let mut n = 0;
        let mut stack = [0u32; 128];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let id = stack[sp] as usize;
            let nd = &self.nodes[id];
            // slab test of the ray against the box
            let (mut t0, mut t1) = (0.0f64, f64::INFINITY);
            for k in 0..3 {
                let (a, b) = ((nd.lo[k] - self.pad - o[k]) * inv[k], (nd.hi[k] + self.pad - o[k]) * inv[k]);
                t0 = t0.max(a.min(b));
                t1 = t1.min(a.max(b));
            }
            if t0 > t1 {
                continue;
            }
            if nd.n > 0 {
                for k in 0..nd.n {
                    let t = tris[self.order[(nd.a + k) as usize] as usize];
                    if ray_tri(o, d, verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]) {
                        n += 1;
                    }
                }
            } else {
                stack[sp] = id as u32 + 1;
                stack[sp + 1] = nd.a;
                sp += 2;
            }
        }
        n
    }
}

impl TriSurface {
    pub fn new(verts: Vec<V3>, tris: Vec<[u32; 3]>) -> Result<TriSurface, String> {
        if tris.is_empty() {
            return Err("surface mesh has no triangles".into());
        }
        let mut bbox = Aabb::empty();
        for v in &verts {
            bbox.add(*v);
        }
        let tri_n = tris
            .iter()
            .map(|t| {
                let c = cross(
                    sub(verts[t[1] as usize], verts[t[0] as usize]),
                    sub(verts[t[2] as usize], verts[t[0] as usize]),
                );
                let l = norm(c);
                if l > 1e-300 { scale(c, 1.0 / l) } else { [0.0; 3] }
            })
            .collect();
        let bvh = Bvh::build(&verts, &tris, (0..tris.len() as u32).collect(), bbox.diag());
        Ok(TriSurface {
            verts,
            tris,
            bbox,
            face_of: vec![],
            patches: vec![],
            fit: std::sync::OnceLock::new(),
            tri_n,
            bvh,
        })
    }

    /// Closest point on the surface and its distance.
    pub fn closest(&self, p: V3) -> (V3, f64) {
        let (q, d, _) = self.closest_tri(p);
        (q, d)
    }

    /// Closest point on the surface, its distance and the triangle it lies on (`usize::MAX` if
    /// the surface is empty).
    pub fn closest_tri(&self, p: V3) -> (V3, f64, usize) {
        self.bvh.closest(&self.verts, &self.tris, p)
    }

    /// Ray-parity inside test (majority of three rays).
    pub fn contains(&self, p: V3) -> bool {
        for k in 0..3 {
            if p[k] < self.bbox.lo[k] || p[k] > self.bbox.hi[k] {
                return false;
            }
        }
        // near-axis rays: slightly tilted, so that they do not run along an edge of a mesh aligned
        // with the axes
        let mut votes = 0;
        for axis in 0..3 {
            let mut d = [0.0; 3];
            d[axis] = 1.0;
            d[(axis + 1) % 3] = 1.37e-4;
            d[(axis + 2) % 3] = 0.91e-4;
            if self.bvh.crossings(&self.verts, &self.tris, p, d) % 2 == 1 {
                votes += 1;
            }
        }
        votes >= 2
    }

    pub fn sdf(&self, p: V3) -> f64 {
        let (_, d) = self.closest(p);
        if self.contains(p) { -d } else { d }
    }

    /// Attaches the surface patches of an import (the patch of each triangle and the description
    /// of every patch). The implicit functions `patch_value` evaluates are fitted when first needed.
    pub fn set_patches(&mut self, face_of: Vec<u32>, patches: Vec<PatchInfo>) {
        self.face_of = face_of;
        self.patches = patches;
        self.fit = std::sync::OnceLock::new();
    }

    /// Number of surface patches (patch numbers without triangles included).
    pub fn n_patches(&self) -> usize {
        self.patches.len()
    }

    fn fit(&self) -> &[PatchFit] {
        self.fit.get_or_init(|| self.fit_patches())
    }

    /// Implicit function of surface patch `k`, positive outside the solid and zero on the patch and
    /// on its smooth extension beyond its edges: the signed distance to the plane of a planar patch,
    /// otherwise the distance to the tangent plane of the nearest triangle of the patch (exact on
    /// the patch, and continuing the boundary triangles of the patch past its edges, so that the
    /// patch meets its neighbours at the sharp edges of the part). Infinite for an empty patch.
    pub fn patch_value(&self, k: usize, p: V3) -> f64 {
        let Some(f) = self.fit().get(k) else { return self.sdf(p) };
        if let Some((n, d)) = f.plane {
            return dot(n, p) - d;
        }
        let Some(b) = &f.bvh else { return f64::INFINITY };
        let (q, _, ti) = b.closest(&self.verts, &self.tris, p);
        if ti == usize::MAX {
            return f64::INFINITY;
        }
        f.sign * dot(sub(p, q), self.tri_n[ti])
    }

    /// Outward unit normal of surface patch `k` at `p`, matching [`patch_value`](Self::patch_value)
    /// without finite-difference BVH calls.
    fn patch_normal(&self, k: usize, p: V3) -> Option<V3> {
        let f = self.fit().get(k)?;
        if let Some((n, _)) = f.plane {
            return Some(n);
        }
        let b = f.bvh.as_ref()?;
        let (_, _, ti) = b.closest(&self.verts, &self.tris, p);
        if ti == usize::MAX {
            return None;
        }
        let tn = self.tri_n[ti];
        (tn != [0.0; 3]).then(|| scale(tn, f.sign))
    }

    /// Exact single-step projection onto patch `k` (plane projection for planar patches, closest
    /// point on the patch triangles for curved patches).
    fn project_patch(&self, k: usize, p: V3) -> Option<V3> {
        let f = self.fit().get(k)?;
        if let Some((n, d)) = f.plane {
            return Some(sub(p, scale(n, dot(n, p) - d)));
        }
        let b = f.bvh.as_ref()?;
        let (q, _, ti) = b.closest(&self.verts, &self.tris, p);
        (ti != usize::MAX).then_some(q)
    }

    /// `patch_value` of a merged patch made of the patches `members`: the distance to the tangent
    /// plane of the nearest triangle of any of them.
    fn group_value(&self, members: &[u32], p: V3) -> f64 {
        if let [k] = members {
            return self.patch_value(*k as usize, p);
        }
        let mut best = (f64::INFINITY, f64::INFINITY);
        for k in members {
            let Some(f) = self.fit().get(*k as usize) else { continue };
            let Some(b) = &f.bvh else { continue };
            let (q, d, ti) = b.closest(&self.verts, &self.tris, p);
            if ti != usize::MAX && d < best.0 {
                best = (d, f.sign * dot(sub(p, q), self.tri_n[ti]));
            }
        }
        best.1
    }

    /// Outward unit normal of the nearest triangle across merged patch `members`.
    fn group_normal(&self, members: &[u32], p: V3) -> Option<V3> {
        if let [k] = members {
            return self.patch_normal(*k as usize, p);
        }
        let mut best = (f64::INFINITY, None);
        for k in members {
            let Some(f) = self.fit().get(*k as usize) else { continue };
            let Some(b) = &f.bvh else { continue };
            let (_, d, ti) = b.closest(&self.verts, &self.tris, p);
            if ti != usize::MAX && d < best.0 && self.tri_n[ti] != [0.0; 3] {
                best = (d, Some(scale(self.tri_n[ti], f.sign)));
            }
        }
        best.1
    }

    /// Closest point on the triangles of merged patch `members` (or plane projection for a single
    /// planar patch).
    fn project_group(&self, members: &[u32], p: V3) -> Option<V3> {
        if let [k] = members {
            return self.project_patch(*k as usize, p);
        }
        let mut best = (f64::INFINITY, None);
        for k in members {
            let Some(f) = self.fit().get(*k as usize) else { continue };
            let Some(b) = &f.bvh else { continue };
            let (q, d, ti) = b.closest(&self.verts, &self.tris, p);
            if ti != usize::MAX && d < best.0 {
                best = (d, Some(q));
            }
        }
        best.1
    }

    /// Joins every patch with an area below `min_area` to the neighbouring patch it shares the
    /// longest boundary with (counted in shared vertex positions), smallest first; the merged patch
    /// counts its members' areas. Patches without a neighbour stay.
    fn merge_small_patches(&self, min_area: f64) -> PatchGroups {
        let np = self.patches.len();
        let q = 1e-7 * self.bbox.diag().max(1e-300);
        let mut at: std::collections::HashMap<[i64; 3], Vec<u32>> = std::collections::HashMap::new();
        for (i, t) in self.tris.iter().enumerate() {
            let Some(k) = self.face_of.get(i) else { continue };
            for v in t {
                let e = at.entry(self.verts[*v as usize].map(|c| (c / q).round() as i64)).or_default();
                if !e.contains(k) {
                    e.push(*k);
                }
            }
        }
        // shared vertex positions of every pair of patches
        let mut adj: Vec<std::collections::BTreeMap<u32, u32>> = vec![Default::default(); np];
        for v in at.values() {
            for a in v {
                for b in v {
                    if a != b {
                        *adj[*a as usize].entry(*b).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut area: Vec<f64> = (0..np).map(|k| self.patches.get(k).map_or(0.0, |p| p.area)).collect();
        let mut rep: Vec<u32> = (0..np as u32).collect();
        loop {
            // the smallest patch below the limit that still has a neighbour
            let Some(a) = (0..np)
                .filter(|k| rep[*k] == *k as u32 && area[*k] < min_area && !adj[*k].is_empty())
                .min_by(|x, y| area[*x].partial_cmp(&area[*y]).unwrap_or(std::cmp::Ordering::Equal).then(x.cmp(y)))
            else {
                break;
            };
            let nb = std::mem::take(&mut adj[a]);
            let best = nb
                .iter()
                .max_by(|x, y| {
                    x.1.cmp(y.1)
                        .then(
                            area[*x.0 as usize].partial_cmp(&area[*y.0 as usize]).unwrap_or(std::cmp::Ordering::Equal),
                        )
                        .then(y.0.cmp(x.0))
                })
                .map(|(b, _)| *b as usize)
                .unwrap_or(a);
            area[best] += area[a];
            rep[a] = best as u32;
            adj[best].remove(&(a as u32));
            for (c, n) in nb {
                if c as usize == best {
                    continue;
                }
                adj[c as usize].remove(&(a as u32));
                *adj[c as usize].entry(best as u32).or_insert(0) += n;
                *adj[best].entry(c).or_insert(0) += n;
            }
        }
        let root = |mut k: u32| {
            while rep[k as usize] != k {
                k = rep[k as usize];
            }
            k
        };
        let mut id = vec![u32::MAX; np];
        let mut members: Vec<Vec<u32>> = vec![];
        for k in 0..np as u32 {
            if root(k) == k {
                id[k as usize] = members.len() as u32;
                members.push(vec![]);
            }
        }
        let mut of = vec![0u32; np];
        for k in 0..np as u32 {
            let g = id[root(k) as usize];
            of[k as usize] = g;
            members[g as usize].push(k);
        }
        PatchGroups { members, of }
    }

    /// Patches with a triangle within `tol` of `p`, ascending.
    pub fn patches_near(&self, p: V3, tol: f64) -> Vec<u32> {
        let mut out: Vec<u32> = vec![];
        self.bvh.near(&self.verts, &self.tris, p, tol, &mut |ti| {
            let k = self.face_of[ti];
            if !out.contains(&k) {
                out.push(k);
            }
        });
        out.sort_unstable();
        out
    }

    /// Planes of the planar patches and the orientation of every patch (see `PatchFit`).
    fn fit_patches(&self) -> Vec<PatchFit> {
        let np = self.patches.len();
        let mut members: Vec<Vec<u32>> = vec![vec![]; np];
        for (i, k) in self.face_of.iter().enumerate().take(self.tris.len()) {
            if (*k as usize) < np {
                members[*k as usize].push(i as u32);
            }
        }
        let diag = self.bbox.diag().max(1e-300);
        let area = |i: u32| {
            let t = self.tris[i as usize];
            0.5 * norm(cross(
                sub(self.verts[t[1] as usize], self.verts[t[0] as usize]),
                sub(self.verts[t[2] as usize], self.verts[t[0] as usize]),
            ))
        };
        let mut fit = Vec::with_capacity(np);
        for idx in &members {
            let live: Vec<u32> = idx.iter().copied().filter(|i| self.tri_n[*i as usize] != [0.0; 3]).collect();
            if live.is_empty() {
                fit.push(PatchFit { plane: None, sign: 1.0, bvh: None });
                continue;
            }
            // outward or inward: the side of the surface the normal of the largest triangles points to
            let mut big = live.clone();
            big.sort_by(|a, b| area(*b).partial_cmp(&area(*a)).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b)));
            let mut vote = 0i32;
            for i in big.iter().take(5) {
                let t = self.tris[*i as usize];
                let c = scale(
                    add(add(self.verts[t[0] as usize], self.verts[t[1] as usize]), self.verts[t[2] as usize]),
                    1.0 / 3.0,
                );
                vote += if self.contains(add(c, scale(self.tri_n[*i as usize], 1e-4 * diag))) { -1 } else { 1 };
            }
            let sign = if vote >= 0 { 1.0 } else { -1.0 };
            // planar patch: all triangle normals equal and all vertices on one plane
            let (mut nsum, mut csum, mut atot) = ([0.0; 3], [0.0; 3], 0.0);
            for i in &live {
                let a = area(*i);
                let t = self.tris[*i as usize];
                nsum = add(nsum, scale(self.tri_n[*i as usize], a));
                csum = add(
                    csum,
                    scale(
                        scale(
                            add(add(self.verts[t[0] as usize], self.verts[t[1] as usize]), self.verts[t[2] as usize]),
                            1.0 / 3.0,
                        ),
                        a,
                    ),
                );
                atot += a;
            }
            let mut plane = None;
            if atot > 0.0 && norm(nsum) > 0.0 {
                let n = scale(nsum, 1.0 / norm(nsum));
                let c = scale(csum, 1.0 / atot);
                let tol = 1e-10 * diag;
                if live.iter().all(|i| {
                    let t = self.tris[*i as usize];
                    dot(self.tri_n[*i as usize], n) >= 1.0 - 1e-12
                        && t.iter().all(|k| dot(n, sub(self.verts[*k as usize], c)).abs() <= tol)
                }) {
                    let n = scale(n, sign);
                    plane = Some((n, dot(n, c)));
                }
            }
            fit.push(PatchFit { plane, sign, bvh: Some(Bvh::build(&self.verts, &self.tris, live, diag)) });
        }
        fit
    }
}

/// Implicit description of one surface patch of an import (`TriSurface::patch_value`).
#[derive(Debug)]
struct PatchFit {
    /// unit normal pointing out of the solid and offset `d` with `n·x = d` on a planar patch
    plane: Option<(V3, f64)>,
    /// +1 if the triangle normals of the patch point out of the solid, −1 if into it
    sign: f64,
    /// hierarchy of the (non-degenerate) triangles of the patch; none for an empty patch
    bvh: Option<Bvh>,
}

fn ray_tri(o: V3, d: V3, a: V3, b: V3, c: V3) -> bool {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let h = cross(d, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-14 {
        return false;
    }
    let f = 1.0 / det;
    let s = sub(o, a);
    let u = f * dot(s, h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = cross(s, e1);
    let v = f * dot(d, q);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    f * dot(e2, q) > 1e-12
}

/// Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5).
pub fn closest_on_tri(p: V3, a: V3, b: V3, c: V3) -> V3 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return add(a, scale(ab, d1 / (d1 - d3)));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return add(a, scale(ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return add(b, scale(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let denom = 1.0 / (va + vb + vc);
    add(a, add(scale(ab, vb * denom), scale(ac, vc * denom)))
}

impl TriSurface {
    /// Approximate heap footprint [bytes] of this imported triangle surface and its BVH.
    pub fn approx_bytes(&self) -> usize {
        std::mem::size_of::<TriSurface>()
            + self.verts.capacity() * std::mem::size_of::<V3>()
            + self.tris.capacity() * std::mem::size_of::<[u32; 3]>()
            + self.face_of.capacity() * std::mem::size_of::<u32>()
            + self.patches.capacity() * std::mem::size_of::<PatchInfo>()
            + self.tri_n.capacity() * std::mem::size_of::<V3>()
            + self.bvh.approx_bytes()
            + self.fit.get().map_or(0, |v| v.capacity() * std::mem::size_of::<PatchFit>())
    }
}

/// Loaded surface meshes with their surface patches, cached by (path, scale, offset, crease angle).
/// `crease` (deg) cuts STL / OBJ surfaces into patches (see [`patch`](super::patch)); CAD files have
/// their B-rep faces and ignore it.
pub fn load_surface(path: &str, sc: f64, offset: V3, crease: f64) -> Result<Arc<TriSurface>, String> {
    static CACHE: OnceLock<KeyedOnce<Arc<TriSurface>>> = OnceLock::new();
    let crease = if super::io::is_cad(path) { 0.0 } else { crease };
    let key = format!("{path}|{sc}|{offset:?}|{crease}");
    CACHE
        .get_or_init(|| {
            KeyedOnce::with_byte_budget(32, super::mesh_cache_byte_budget(), |s: &Arc<TriSurface>| s.approx_bytes())
        })
        .try_get(&key, || {
        let r = super::io::read_surface_patches(path, crease)?;
        let v: Vec<V3> = r.verts.into_iter().map(|p| add(scale(p, sc), offset)).collect();
        let patches = super::patch::describe(&v, &r.tris, &r.patch_of, &r.origin);
        let mut s = TriSurface::new(v, r.tris)?;
        s.set_patches(r.patch_of, patches);
        Ok(Arc::new(s))
    })
}

// ------------------------------------------------------------------ 3D CSG

/// Evaluable CSG solid (signed distance, negative inside).
#[derive(Clone)]
pub struct Solid {
    items: Vec<(BoolOp, Prim3)>,
}

#[derive(Clone)]
enum Prim3 {
    Box {
        c: V3,
        h: V3,
        r: [[f64; 3]; 3],
    },
    Sphere {
        c: V3,
        r: f64,
    },
    Cyl {
        a: V3,
        b: V3,
        r: f64,
    },
    Cone {
        a: V3,
        b: V3,
        ra: f64,
        rb: f64,
    },
    Torus {
        c: V3,
        r: [[f64; 3]; 3],
        big: f64,
        small: f64,
    },
    Ellipsoid {
        c: V3,
        s: V3,
    },
    /// triangle surface; with patch groups its surface patches are the patches of the solid
    /// (sharp edges are kept), otherwise it is one patch
    Mesh(Arc<TriSurface>, Option<Arc<PatchGroups>>),
}

/// Most surface patches of an imported surface that are handed to the mesher (a part with more
/// faces is meshed as one patch).
pub const MAX_IMPORT_PATCHES: usize = 5000;

/// Patches of an imported surface merged to those the mesher works with: patches much smaller than
/// the elements are joined to their neighbours (see `TriSurface::merge_small_patches`).
#[derive(Debug)]
pub struct PatchGroups {
    /// patches of the import in each group, ascending
    members: Vec<Vec<u32>>,
    /// group of each patch of the import
    of: Vec<u32>,
}

/// Frame whose Z axis is `z`.
pub fn frame_z(z: V3) -> [[f64; 3]; 3] {
    let z = unit(z);
    let h = if z[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let y = unit(cross(z, h));
    let x = cross(y, z);
    // rows = local axes expressed in world, so local = R * world
    [x, y, z]
}

impl Prim3 {
    fn sdf(&self, p: V3) -> f64 {
        match self {
            Prim3::Box { c, h, r } => {
                let q = mat_vec(*r, sub(p, *c));
                let d = [q[0].abs() - h[0], q[1].abs() - h[1], q[2].abs() - h[2]];
                let o = [d[0].max(0.0), d[1].max(0.0), d[2].max(0.0)];
                norm(o) + d[0].max(d[1]).max(d[2]).min(0.0)
            }
            Prim3::Sphere { c, r } => dist(p, *c) - r,
            Prim3::Cyl { a, b, r } => {
                let ba = sub(*b, *a);
                let pa = sub(p, *a);
                let baba = dot(ba, ba);
                let paba = dot(pa, ba);
                let x = norm(sub(scale(pa, baba), scale(ba, paba))) - r * baba;
                let y = (paba - baba * 0.5).abs() - baba * 0.5;
                let x2 = x * x;
                let y2 = y * y * baba;
                let d = if x.max(y) < 0.0 {
                    -x2.min(y2)
                } else {
                    (if x > 0.0 { x2 } else { 0.0 }) + (if y > 0.0 { y2 } else { 0.0 })
                };
                d.signum() * d.abs().sqrt() / baba
            }
            Prim3::Cone { a, b, ra, rb } => {
                // capped cone (Inigo Quilez)
                let rba = rb - ra;
                let baba = dot(sub(*b, *a), sub(*b, *a));
                let papa = dot(sub(p, *a), sub(p, *a));
                let paba = dot(sub(p, *a), sub(*b, *a)) / baba;
                let x = (papa - paba * paba * baba).max(0.0).sqrt();
                let cax = (x - if paba < 0.5 { *ra } else { *rb }).max(0.0);
                let cay = (paba - 0.5).abs() - 0.5;
                let k = rba * rba + baba;
                let f = ((rba * (x - ra) + paba * baba) / k).clamp(0.0, 1.0);
                let cbx = x - ra - f * rba;
                let cby = paba - f;
                let s = if cbx < 0.0 && cay < 0.0 { -1.0 } else { 1.0 };
                s * (cax * cax + cay * cay * baba).min(cbx * cbx + cby * cby * baba).sqrt()
            }
            Prim3::Torus { c, r, big, small } => {
                let q = mat_vec(*r, sub(p, *c));
                let xy = (q[0] * q[0] + q[1] * q[1]).sqrt() - big;
                (xy * xy + q[2] * q[2]).sqrt() - small
            }
            Prim3::Ellipsoid { c, s } => {
                let q = sub(p, *c);
                let k0 = norm([q[0] / s[0], q[1] / s[1], q[2] / s[2]]);
                let k1 = norm([q[0] / (s[0] * s[0]), q[1] / (s[1] * s[1]), q[2] / (s[2] * s[2])]);
                if k1 < 1e-300 { -s[0].min(s[1]).min(s[2]) } else { k0 * (k0 - 1.0) / k1 }
            }
            Prim3::Mesh(m, _) => m.sdf(p),
        }
    }

    /// Number of smooth surface patches: faces of a box, side and caps of a cylinder or cone, the
    /// patches of an imported surface when they are used (see `Solid::with_import_patches`), the
    /// whole surface of the other primitives.
    fn n_patches(&self) -> usize {
        match self {
            Prim3::Box { .. } => 6,
            Prim3::Cyl { .. } | Prim3::Cone { .. } => 3,
            Prim3::Mesh(_, Some(g)) => g.members.len(),
            _ => 1,
        }
    }

    /// Implicit function (zero on the surface, positive outside) of patch `k`, extended beyond
    /// the edges of the patch (planes of box faces and caps, infinite cylinders and cones).
    fn patch(&self, k: usize, p: V3) -> f64 {
        match self {
            Prim3::Box { c, h, r } => {
                let q = mat_vec(*r, sub(p, *c));
                let ax = k / 2;
                if k % 2 == 0 { -q[ax] - h[ax] } else { q[ax] - h[ax] }
            }
            Prim3::Cyl { a, b, r } => {
                let l = dist(*a, *b);
                let ax = scale(sub(*b, *a), 1.0 / l);
                let pa = sub(p, *a);
                let t = dot(pa, ax);
                match k {
                    0 => norm(sub(pa, scale(ax, t))) - r,
                    1 => -t,
                    _ => t - l,
                }
            }
            Prim3::Cone { a, b, ra, rb } => {
                let l = dist(*a, *b);
                let ax = scale(sub(*b, *a), 1.0 / l);
                let pa = sub(p, *a);
                let t = dot(pa, ax);
                match k {
                    0 => {
                        let s = (rb - ra) / l;
                        (norm(sub(pa, scale(ax, t))) - (ra + s * t)) / (1.0 + s * s).sqrt()
                    }
                    1 => -t,
                    _ => t - l,
                }
            }
            Prim3::Mesh(m, Some(g)) => m.group_value(&g.members[k], p),
            _ => self.sdf(p),
        }
    }

    /// Outward unit normal of patch `k` at `p`, using exact analytic formulas for primitives and
    /// direct triangle/plane normals for imported patches (`None` falls back to finite differences).
    fn patch_normal(&self, k: usize, p: V3) -> Option<V3> {
        match self {
            Prim3::Box { r, .. } => {
                let ax = k / 2;
                let s = if k % 2 == 0 { -1.0 } else { 1.0 };
                Some([s * r[ax][0], s * r[ax][1], s * r[ax][2]])
            }
            Prim3::Sphere { c, .. } => {
                let d = sub(p, *c);
                let l = norm(d);
                (l > 1e-300).then(|| scale(d, 1.0 / l))
            }
            Prim3::Cyl { a, b, .. } => {
                let l = dist(*a, *b);
                if l <= 1e-300 {
                    return None;
                }
                let ax = scale(sub(*b, *a), 1.0 / l);
                match k {
                    0 => {
                        let pa = sub(p, *a);
                        let rad = sub(pa, scale(ax, dot(pa, ax)));
                        let rl = norm(rad);
                        (rl > 1e-12 * l).then(|| scale(rad, 1.0 / rl))
                    }
                    1 => Some(scale(ax, -1.0)),
                    _ => Some(ax),
                }
            }
            Prim3::Cone { a, b, ra, rb } => {
                let l = dist(*a, *b);
                if l <= 1e-300 {
                    return None;
                }
                let ax = scale(sub(*b, *a), 1.0 / l);
                match k {
                    0 => {
                        let pa = sub(p, *a);
                        let rad = sub(pa, scale(ax, dot(pa, ax)));
                        let rl = norm(rad);
                        if rl <= 1e-12 * l {
                            return None;
                        }
                        let s = (rb - ra) / l;
                        let g = sub(scale(rad, 1.0 / rl), scale(ax, s));
                        let gl = norm(g);
                        (gl > 1e-300).then(|| scale(g, 1.0 / gl))
                    }
                    1 => Some(scale(ax, -1.0)),
                    _ => Some(ax),
                }
            }
            Prim3::Torus { c, r, big, .. } => {
                let q = mat_vec(*r, sub(p, *c));
                let rho = q[0].hypot(q[1]);
                if rho <= 1e-12 * big.max(1e-300) {
                    return None;
                }
                let f = (rho - big) / rho;
                let w = [q[0] * f, q[1] * f, q[2]];
                let wl = norm(w);
                (wl > 1e-300).then(|| mat_t_vec(*r, scale(w, 1.0 / wl)))
            }
            Prim3::Ellipsoid { c, s } => {
                let q = sub(p, *c);
                let g = [q[0] / (s[0] * s[0]), q[1] / (s[1] * s[1]), q[2] / (s[2] * s[2])];
                let gl = norm(g);
                (gl > 1e-300).then(|| scale(g, 1.0 / gl))
            }
            Prim3::Mesh(m, Some(g)) => m.group_normal(&g.members[k], p),
            Prim3::Mesh(_, None) => None,
        }
    }

    /// Exact single-step closest-point projection onto patch `k` when available.
    fn project_single_patch(&self, k: usize, p: V3) -> Option<V3> {
        match self {
            Prim3::Box { .. } => {
                let n = self.patch_normal(k, p)?;
                Some(sub(p, scale(n, self.patch(k, p))))
            }
            Prim3::Sphere { c, r } => {
                let d = sub(p, *c);
                let l = norm(d);
                (l > 1e-300).then(|| add(*c, scale(d, *r / l)))
            }
            Prim3::Cyl { a, b, r } => {
                let l = dist(*a, *b);
                if l <= 1e-300 {
                    return None;
                }
                let ax = scale(sub(*b, *a), 1.0 / l);
                let pa = sub(p, *a);
                let t = dot(pa, ax);
                match k {
                    0 => {
                        let rad = sub(pa, scale(ax, t));
                        let rl = norm(rad);
                        (rl > 1e-12 * l).then(|| add(*a, add(scale(ax, t), scale(rad, *r / rl))))
                    }
                    1 => Some(sub(p, scale(ax, t))),
                    _ => Some(sub(p, scale(ax, t - l))),
                }
            }
            Prim3::Cone { a, b, ra, rb } => {
                let l = dist(*a, *b);
                if l <= 1e-300 {
                    return None;
                }
                let ax = scale(sub(*b, *a), 1.0 / l);
                let pa = sub(p, *a);
                let t = dot(pa, ax);
                match k {
                    0 => {
                        let rad = sub(pa, scale(ax, t));
                        let rl = norm(rad);
                        if rl <= 1e-12 * l {
                            return None;
                        }
                        let s = (rb - ra) / l;
                        let inv = 1.0 / (1.0 + s * s).sqrt();
                        let d = (rl - (ra + s * t)) * inv;
                        let n = scale(sub(scale(rad, 1.0 / rl), scale(ax, s)), inv);
                        // Guard against stepping across the cone axis/apex.
                        let z = sub(p, scale(n, d));
                        let pz = sub(z, *a);
                        let tz = dot(pz, ax);
                        (ra + s * tz >= 0.0).then_some(z)
                    }
                    1 => Some(sub(p, scale(ax, t))),
                    _ => Some(sub(p, scale(ax, t - l))),
                }
            }
            Prim3::Torus { c, r, big, small } => {
                let q = mat_vec(*r, sub(p, *c));
                let rho = q[0].hypot(q[1]);
                if rho <= 1e-12 * big.max(1e-300) {
                    return None;
                }
                let ring = [q[0] * (big / rho), q[1] * (big / rho), 0.0];
                let d = sub(q, ring);
                let dl = norm(d);
                if dl <= 1e-300 {
                    return None;
                }
                let ql = add(ring, scale(d, *small / dl));
                Some(add(*c, mat_t_vec(*r, ql)))
            }
            Prim3::Mesh(m, Some(g)) => m.project_group(&g.members[k], p),
            Prim3::Mesh(m, None) => {
                let (q, _, ti) = m.closest_tri(p);
                (ti != usize::MAX).then_some(q)
            }
            Prim3::Ellipsoid { .. } => None,
        }
    }

    fn bbox(&self) -> Aabb {
        let mut b = Aabb::empty();
        match self {
            Prim3::Box { c, h, r } => {
                for sx in [-1.0, 1.0] {
                    for sy in [-1.0, 1.0] {
                        for sz in [-1.0, 1.0] {
                            b.add(add(*c, mat_t_vec(*r, [sx * h[0], sy * h[1], sz * h[2]])));
                        }
                    }
                }
            }
            Prim3::Sphere { c, r } => {
                b.add(sub(*c, [*r; 3]));
                b.add(add(*c, [*r; 3]));
            }
            Prim3::Cyl { a, b: bb, r } => {
                for p in [*a, *bb] {
                    b.add(sub(p, [*r; 3]));
                    b.add(add(p, [*r; 3]));
                }
            }
            Prim3::Cone { a, b: bb, ra, rb } => {
                let r = ra.max(*rb);
                for p in [*a, *bb] {
                    b.add(sub(p, [r; 3]));
                    b.add(add(p, [r; 3]));
                }
            }
            Prim3::Torus { c, big, small, .. } => {
                let r = big + small;
                b.add(sub(*c, [r; 3]));
                b.add(add(*c, [r; 3]));
            }
            Prim3::Ellipsoid { c, s } => {
                b.add(sub(*c, *s));
                b.add(add(*c, *s));
            }
            Prim3::Mesh(m, _) => b = m.bbox,
        }
        b
    }
}

impl Solid {
    pub fn new(features: &[Feature]) -> Result<Solid, String> {
        Solid::build(features, None)
    }

    /// `new`, with the surface patches of imported surfaces (B-rep faces, groups, smooth regions,
    /// see [`patch`](super::patch)) as the surface patches of the solid, like the faces of a box: the
    /// tetrahedral and hexahedral meshers keep the edges and corners between them. Patches whose area is below
    /// (0.75·`h`)² (`h` the element size) are merged into their neighbours: faces that small have no
    /// element of their own.
    pub fn with_import_patches(features: &[Feature], h: f64) -> Result<Solid, String> {
        Solid::build(features, Some(h))
    }

    fn build(features: &[Feature], import_patches: Option<f64>) -> Result<Solid, String> {
        let mut items = vec![];
        for f in features {
            let p = match &f.shape {
                Shape::Box { center, size, rot } => {
                    Prim3::Box { c: *center, h: scale(*size, 0.5), r: transpose(rot_matrix(*rot)) }
                }
                Shape::Sphere { center, r } => Prim3::Sphere { c: *center, r: *r },
                Shape::Cylinder { a, b, r } => Prim3::Cyl { a: *a, b: *b, r: *r },
                Shape::Cone { a, b, ra, rb } => Prim3::Cone { a: *a, b: *b, ra: *ra, rb: *rb },
                Shape::Torus { center, axis, major, minor } => {
                    Prim3::Torus { c: *center, r: frame_z(*axis), big: *major, small: *minor }
                }
                Shape::Ellipsoid { center, semi } => Prim3::Ellipsoid { c: *center, s: *semi },
                Shape::SurfaceMesh { path, scale: sc, offset, crease } => {
                    let m = load_surface(path, *sc, *offset, *crease)?;
                    let groups = import_patches
                        .filter(|_| m.n_patches() > 1 && m.n_patches() <= MAX_IMPORT_PATCHES)
                        .map(|h| m.merge_small_patches(0.5625 * h * h))
                        .filter(|g| g.members.len() > 1)
                        .map(Arc::new);
                    Prim3::Mesh(m, groups)
                }
                _ => continue,
            };
            items.push((f.op, p));
        }
        if items.is_empty() {
            return Err("the part has no solid primitive or surface mesh".into());
        }
        if items[0].0 != BoolOp::Union {
            return Err("the first feature of a part must be a Union (add material first)".into());
        }
        Ok(Solid { items })
    }

    pub fn sdf(&self, p: V3) -> f64 {
        let mut d = f64::INFINITY;
        for (op, prim) in &self.items {
            let s = prim.sdf(p);
            d = match op {
                BoolOp::Union => d.min(s),
                BoolOp::Subtract => d.max(-s),
                BoolOp::Intersect => d.max(s),
            };
        }
        d
    }

    pub fn grad(&self, p: V3, h: f64) -> V3 {
        let mut g = [0.0; 3];
        for k in 0..3 {
            let mut a = p;
            let mut b = p;
            a[k] += h;
            b[k] -= h;
            g[k] = (self.sdf(a) - self.sdf(b)) / (2.0 * h);
        }
        g
    }

    /// Projects p onto the zero level set (single BVH query for an imported mesh, otherwise a few
    /// Newton steps along the gradient).
    pub fn project(&self, p: V3, h: f64) -> V3 {
        if self.items.len() == 1
            && let (BoolOp::Union, Prim3::Mesh(m, _)) = &self.items[0]
        {
            let (q, _, ti) = m.closest_tri(p);
            if ti != usize::MAX {
                return q;
            }
        }
        let mut x = p;
        for _ in 0..6 {
            let d = self.sdf(x);
            if d.abs() < 1e-9 * (1.0 + h) {
                break;
            }
            let g = self.grad(x, h * 1e-3);
            let gg = dot(g, g);
            if gg < 1e-20 {
                break;
            }
            x = sub(x, scale(g, d / gg));
        }
        x
    }

    pub fn bbox(&self) -> Aabb {
        let mut b = Aabb::empty();
        for (op, p) in &self.items {
            if *op == BoolOp::Union {
                b.merge(&p.bbox());
            }
        }
        // intersections can only shrink the box
        for (op, p) in &self.items {
            if *op == BoolOp::Intersect {
                let q = p.bbox();
                for k in 0..3 {
                    b.lo[k] = b.lo[k].max(q.lo[k]);
                    b.hi[k] = b.hi[k].min(q.hi[k]);
                }
            }
        }
        b
    }

    /// Number of smooth surface patches of all primitives (see `patches_at`).
    pub fn n_patches(&self) -> usize {
        self.items.iter().map(|(_, p)| p.n_patches()).sum()
    }

    fn patch_ref(&self, k: usize) -> (&Prim3, usize) {
        let mut k = k;
        for (_, p) in &self.items {
            if k < p.n_patches() {
                return (p, k);
            }
            k -= p.n_patches();
        }
        panic!("patch index out of range")
    }

    /// Implicit function of surface patch `k` (zero on the patch and on its smooth extension).
    pub fn patch_value(&self, k: usize, p: V3) -> f64 {
        let (prim, j) = self.patch_ref(k);
        prim.patch(j, p)
    }

    /// Unit normal of patch `k` at `p` (analytic for primitives, direct triangle/plane normal for
    /// imported patches, central differences with step `h` only at singularities).
    pub fn patch_normal(&self, k: usize, p: V3, h: f64) -> V3 {
        let (prim, j) = self.patch_ref(k);
        if let Some(n) = prim.patch_normal(j, p) {
            return n;
        }
        let mut g = [0.0; 3];
        for i in 0..3 {
            let mut a = p;
            let mut b = p;
            a[i] += h;
            b[i] -= h;
            g[i] = (prim.patch(j, a) - prim.patch(j, b)) / (2.0 * h);
        }
        unit(g)
    }

    /// Surface patches through `p` (a point on the surface of a primitive within `tol`), sorted.
    /// A point on an edge or a corner of the solid lies on two or three patches.
    pub fn patches_at(&self, p: V3, tol: f64) -> Vec<u16> {
        let mut out = vec![];
        let mut base = 0;
        for (_, prim) in &self.items {
            let n = prim.n_patches();
            if let Prim3::Mesh(m, Some(g)) = prim {
                let mut near: Vec<u32> = m.patches_near(p, tol).into_iter().map(|k| g.of[k as usize]).collect();
                near.sort_unstable();
                near.dedup();
                out.extend(near.into_iter().map(|j| (base + j as usize) as u16));
            } else if prim.sdf(p).abs() <= tol {
                for j in 0..n {
                    if n == 1 || prim.patch(j, p).abs() <= tol {
                        out.push((base + j) as u16);
                    }
                }
            }
            base += n;
        }
        out
    }

    /// Point nearest to `p` on the intersection of the patches `ks` (a surface, a curve or a
    /// point; Gauss–Newton with minimum-norm steps, `h` the length scale). Coincident patches
    /// count once. None if the patches do not meet near `p`.
    pub fn project_patches(&self, ks: &[u16], p: V3, h: f64) -> Option<V3> {
        if ks.is_empty() {
            return Some(p);
        }
        if let [k] = ks {
            let (prim, j) = self.patch_ref(*k as usize);
            if let Some(x) = prim.project_single_patch(j, p) {
                return Some(x);
            }
        }
        let step = 1e-7 * h;
        let tol = 1e-11 * h;
        let mut x = p;
        for _ in 0..40 {
            let f: Vec<f64> = ks.iter().map(|k| self.patch_value(*k as usize, x)).collect();
            if f.iter().all(|v| v.abs() <= tol) {
                return Some(x);
            }
            let r2: f64 = f.iter().map(|v| v * v).sum();
            // independent constraints (Gram–Schmidt on the normals)
            let mut rows: Vec<(V3, f64)> = vec![];
            let mut basis: Vec<V3> = vec![];
            for (i, k) in ks.iter().enumerate() {
                let g = self.patch_normal(*k as usize, x, step);
                let mut o = g;
                for b in &basis {
                    o = sub(o, scale(*b, dot(o, *b)));
                }
                if norm(o) > 1e-6 && basis.len() < 3 {
                    basis.push(unit(o));
                    rows.push((g, f[i]));
                }
            }
            // dx = -Gᵀ (G Gᵀ)⁻¹ f
            let m = rows.len();
            if m == 0 {
                return None;
            }
            let mut a = [[0.0; 4]; 3];
            for i in 0..m {
                for j in 0..m {
                    a[i][j] = dot(rows[i].0, rows[j].0);
                }
                a[i][3] = rows[i].1;
            }
            for c in 0..m {
                let piv = (c..m).max_by(|i, j| a[*i][c].abs().partial_cmp(&a[*j][c].abs()).unwrap()).unwrap();
                a.swap(c, piv);
                if a[c][c].abs() < 1e-14 {
                    return None;
                }
                for r in 0..m {
                    if r != c {
                        let fct = a[r][c] / a[c][c];
                        for j in c..4 {
                            a[r][j] -= fct * a[c][j];
                        }
                    }
                }
            }
            let mut dx = [0.0; 3];
            for i in 0..m {
                dx = sub(dx, scale(rows[i].0, a[i][3] / a[i][i]));
            }
            let dl = norm(dx);
            let max_step = 10.0 * h.max(1e-30);
            if dl > max_step {
                dx = scale(dx, max_step / dl);
            }
            // Backtracking keeps steps stable across piecewise-flat CAD/STL facet seams.
            let mut next = add(x, dx);
            if ks.len() >= 2 {
                let mut accepted = false;
                for alpha in [1.0, 0.5, 0.25, 0.125] {
                    let cand = add(x, scale(dx, alpha));
                    let c2: f64 = ks.iter().map(|k| self.patch_value(*k as usize, cand)).map(|v| v * v).sum();
                    if c2.is_finite() && (c2 < r2 || alpha == 0.125) {
                        next = cand;
                        accepted = true;
                        break;
                    }
                }
                if !accepted {
                    return None;
                }
            }
            x = next;
            if dist(x, p) > 1e3 * h {
                return None;
            }
        }
        let ok = ks.iter().all(|k| self.patch_value(*k as usize, x).abs() <= 1e3 * tol);
        if ok { Some(x) } else { None }
    }

    /// If the solid is a single unrotated box, its extent (structured meshes fit it exactly).
    pub fn single_box(&self) -> Option<Aabb> {
        if self.items.len() != 1 {
            return None;
        }
        match &self.items[0].1 {
            Prim3::Box { c, h, r } if (0..3).all(|i| (r[i][i] - 1.0).abs() < 1e-12) => {
                Some(Aabb { lo: sub(*c, *h), hi: add(*c, *h) })
            }
            _ => None,
        }
    }

    /// If this solid is a single oriented box, returns `(center, half_extents, world_to_local_rot)`.
    pub fn single_oriented_box(&self) -> Option<(V3, V3, [[f64; 3]; 3])> {
        if self.items.len() == 1
            && let (BoolOp::Union, Prim3::Box { c, h, r }) = &self.items[0]
        {
            Some((*c, *h, *r))
        } else {
            None
        }
    }
}

pub fn transpose(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]]
}

// ------------------------------------------------------------------ 2D CSG (part plane)

pub type V2 = [f64; 2];

#[derive(Clone)]
pub struct Region {
    items: Vec<(BoolOp, Prim2)>,
}

#[derive(Clone)]
enum Prim2 {
    Rect { c: V2, h: V2, cs: (f64, f64) },
    Circle { c: V2, r: f64 },
    Ellipse { c: V2, s: V2, cs: (f64, f64) },
    Polygon(Vec<V2>),
}

fn seg_dist2(p: V2, a: V2, b: V2) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ap = [p[0] - a[0], p[1] - a[1]];
    let l2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if l2 > 0.0 { ((ap[0] * ab[0] + ap[1] * ab[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let d = [ap[0] - t * ab[0], ap[1] - t * ab[1]];
    d[0] * d[0] + d[1] * d[1]
}

impl Prim2 {
    fn sdf(&self, p: V2) -> f64 {
        match self {
            Prim2::Rect { c, h, cs } => {
                let x = p[0] - c[0];
                let y = p[1] - c[1];
                let q = [cs.1 * x + cs.0 * y, -cs.0 * x + cs.1 * y];
                let d = [q[0].abs() - h[0], q[1].abs() - h[1]];
                (d[0].max(0.0).powi(2) + d[1].max(0.0).powi(2)).sqrt() + d[0].max(d[1]).min(0.0)
            }
            Prim2::Circle { c, r } => ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt() - r,
            Prim2::Ellipse { c, s, cs } => {
                let x = p[0] - c[0];
                let y = p[1] - c[1];
                let q = [cs.1 * x + cs.0 * y, -cs.0 * x + cs.1 * y];
                let k0 = ((q[0] / s[0]).powi(2) + (q[1] / s[1]).powi(2)).sqrt();
                let k1 = ((q[0] / (s[0] * s[0])).powi(2) + (q[1] / (s[1] * s[1])).powi(2)).sqrt();
                if k1 < 1e-300 { -s[0].min(s[1]) } else { k0 * (k0 - 1.0) / k1 }
            }
            Prim2::Polygon(v) => {
                let n = v.len();
                let mut d = f64::INFINITY;
                let mut inside = false;
                for i in 0..n {
                    let a = v[i];
                    let b = v[(i + 1) % n];
                    d = d.min(seg_dist2(p, a, b));
                    if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
                        inside = !inside;
                    }
                }
                if inside { -d.sqrt() } else { d.sqrt() }
            }
        }
    }
    /// Number of smooth outline pieces: sides of a rectangle or polygon, the whole circle or ellipse.
    fn n_patches(&self) -> usize {
        match self {
            Prim2::Rect { .. } => 4,
            Prim2::Polygon(v) => v.len(),
            _ => 1,
        }
    }

    /// Implicit function of outline piece `k` (zero on it and on its extension: the line of a
    /// side, the whole circle).
    fn patch(&self, k: usize, p: V2) -> f64 {
        match self {
            Prim2::Rect { c, h, cs } => {
                let x = p[0] - c[0];
                let y = p[1] - c[1];
                let q = [cs.1 * x + cs.0 * y, -cs.0 * x + cs.1 * y];
                let ax = k / 2;
                if k % 2 == 0 { -q[ax] - h[ax] } else { q[ax] - h[ax] }
            }
            Prim2::Polygon(v) => {
                let (a, b) = (v[k], v[(k + 1) % v.len()]);
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l = (dx * dx + dy * dy).sqrt().max(1e-300);
                (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / l
            }
            _ => self.sdf(p),
        }
    }

    fn bbox(&self) -> (V2, V2) {
        match self {
            Prim2::Rect { c, h, cs } => {
                let (s, co) = (cs.0.abs(), cs.1.abs());
                let ex = co * h[0] + s * h[1];
                let ey = s * h[0] + co * h[1];
                ([c[0] - ex, c[1] - ey], [c[0] + ex, c[1] + ey])
            }
            Prim2::Circle { c, r } => ([c[0] - r, c[1] - r], [c[0] + r, c[1] + r]),
            Prim2::Ellipse { c, s, .. } => {
                let r = s[0].max(s[1]);
                ([c[0] - r, c[1] - r], [c[0] + r, c[1] + r])
            }
            Prim2::Polygon(v) => {
                let mut lo = [f64::INFINITY; 2];
                let mut hi = [f64::NEG_INFINITY; 2];
                for p in v {
                    for k in 0..2 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                (lo, hi)
            }
        }
    }
}

impl Region {
    pub fn new(features: &[Feature]) -> Result<Region, String> {
        let mut items = vec![];
        for f in features {
            let p = match &f.shape {
                Shape::Rect { center, size, angle } => {
                    Prim2::Rect { c: *center, h: [size[0] * 0.5, size[1] * 0.5], cs: angle.to_radians().sin_cos() }
                }
                Shape::Circle { center, r } => Prim2::Circle { c: *center, r: *r },
                Shape::Ellipse { center, semi, angle } => {
                    Prim2::Ellipse { c: *center, s: *semi, cs: angle.to_radians().sin_cos() }
                }
                Shape::Polygon { pts } => {
                    if pts.len() < 3 {
                        return Err("a polygon needs at least 3 points".into());
                    }
                    Prim2::Polygon(pts.clone())
                }
                _ => continue,
            };
            items.push((f.op, p));
        }
        if items.is_empty() {
            return Err("the shell has no planar shape (rectangle, circle, ellipse, polygon)".into());
        }
        if items[0].0 != BoolOp::Union {
            return Err("the first feature of a part must be a Union (add material first)".into());
        }
        Ok(Region { items })
    }
    pub fn sdf(&self, p: V2) -> f64 {
        let mut d = f64::INFINITY;
        for (op, prim) in &self.items {
            let s = prim.sdf(p);
            d = match op {
                BoolOp::Union => d.min(s),
                BoolOp::Subtract => d.max(-s),
                BoolOp::Intersect => d.max(s),
            };
        }
        d
    }
    pub fn project(&self, p: V2, h: f64) -> V2 {
        let mut x = p;
        let e = h * 1e-3;
        for _ in 0..6 {
            let d = self.sdf(x);
            if d.abs() < 1e-10 * (1.0 + h) {
                break;
            }
            let g = [
                (self.sdf([x[0] + e, x[1]]) - self.sdf([x[0] - e, x[1]])) / (2.0 * e),
                (self.sdf([x[0], x[1] + e]) - self.sdf([x[0], x[1] - e])) / (2.0 * e),
            ];
            let gg = g[0] * g[0] + g[1] * g[1];
            if gg < 1e-20 {
                break;
            }
            x = [x[0] - g[0] * d / gg, x[1] - g[1] * d / gg];
        }
        x
    }
    pub fn bbox(&self) -> (V2, V2) {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for (op, p) in &self.items {
            if *op == BoolOp::Union {
                let (a, b) = p.bbox();
                for k in 0..2 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
            }
        }
        (lo, hi)
    }
    fn patch_ref(&self, k: usize) -> (&Prim2, usize) {
        let mut k = k;
        for (_, p) in &self.items {
            if k < p.n_patches() {
                return (p, k);
            }
            k -= p.n_patches();
        }
        panic!("outline piece index out of range")
    }

    /// Implicit function of outline piece `k` (sides, circles, ellipses of all primitives).
    pub fn patch_value(&self, k: usize, p: V2) -> f64 {
        let (prim, j) = self.patch_ref(k);
        prim.patch(j, p)
    }

    /// Unit normal of outline piece `k` at `p` (central differences with step `h`).
    pub fn patch_normal(&self, k: usize, p: V2, h: f64) -> V2 {
        let g = [
            (self.patch_value(k, [p[0] + h, p[1]]) - self.patch_value(k, [p[0] - h, p[1]])) / (2.0 * h),
            (self.patch_value(k, [p[0], p[1] + h]) - self.patch_value(k, [p[0], p[1] - h])) / (2.0 * h),
        ];
        let n = (g[0] * g[0] + g[1] * g[1]).sqrt();
        if n < 1e-300 { [1.0, 0.0] } else { [g[0] / n, g[1] / n] }
    }

    /// Outline pieces through `p` (a point on the outline of a primitive within `tol`), sorted. A
    /// corner of the region lies on two.
    pub fn patches_at(&self, p: V2, tol: f64) -> Vec<u16> {
        let mut out = vec![];
        let mut base = 0;
        for (_, prim) in &self.items {
            let n = prim.n_patches();
            if prim.sdf(p).abs() <= tol {
                for j in 0..n {
                    if n == 1 || prim.patch(j, p).abs() <= tol {
                        // a polygon side only between its end points
                        let on_seg = match prim {
                            Prim2::Polygon(v) => seg_dist2(p, v[j], v[(j + 1) % v.len()]).sqrt() <= tol,
                            _ => true,
                        };
                        if on_seg {
                            out.push((base + j) as u16);
                        }
                    }
                }
            }
            base += n;
        }
        out
    }

    /// Point nearest to `p` on the outline pieces `ks` (one piece: its curve; two: their
    /// intersection, a corner); Gauss–Newton, `h` the length scale. None if they do not meet near
    /// `p`.
    pub fn project_patches(&self, ks: &[u16], p: V2, h: f64) -> Option<V2> {
        if ks.is_empty() {
            return Some(p);
        }
        let step = 1e-7 * h;
        let tol = 1e-11 * h;
        let mut x = p;
        for _ in 0..40 {
            let f: Vec<f64> = ks.iter().map(|k| self.patch_value(*k as usize, x)).collect();
            if f.iter().all(|v| v.abs() <= tol) {
                return Some(x);
            }
            // independent constraints (at most two in the plane)
            let mut rows: Vec<(V2, f64)> = vec![];
            for (i, k) in ks.iter().enumerate() {
                let g = self.patch_normal(*k as usize, x, step);
                if rows.is_empty() || (rows.len() == 1 && (rows[0].0[0] * g[1] - rows[0].0[1] * g[0]).abs() > 1e-6) {
                    rows.push((g, f[i]));
                }
            }
            x = if rows.len() == 1 {
                [x[0] - rows[0].0[0] * rows[0].1, x[1] - rows[0].0[1] * rows[0].1]
            } else {
                // solve [g0; g1] dx = -f
                let (a, b) = (rows[0].0, rows[1].0);
                let det = a[0] * b[1] - a[1] * b[0];
                let dx = (-rows[0].1 * b[1] + rows[1].1 * a[1]) / det;
                let dy = (-a[0] * rows[1].1 + b[0] * rows[0].1) / det;
                [x[0] + dx, x[1] + dy]
            };
            if ((x[0] - p[0]).powi(2) + (x[1] - p[1]).powi(2)).sqrt() > 1e3 * h {
                return None;
            }
        }
        let ok = ks.iter().all(|k| self.patch_value(*k as usize, x).abs() <= 1e3 * tol);
        if ok { Some(x) } else { None }
    }

    pub fn single_rect(&self) -> Option<(V2, V2)> {
        if self.items.len() != 1 {
            return None;
        }
        match &self.items[0].1 {
            Prim2::Rect { c, h, cs } if cs.0.abs() < 1e-12 => {
                Some(([c[0] - h[0], c[1] - h[1]], [c[0] + h[0], c[1] + h[1]]))
            }
            _ => None,
        }
    }
}

// ------------------------------------------------------------------ multi-region priority domain

/// Signed distance evaluator over coordinates `P` (2D [`V2`] for [`Region`], 3D [`V3`] for [`Solid`]).
pub(crate) trait SdfEval<P: Copy>: Sync {
    fn eval_sdf(&self, p: P) -> f64;
}

impl SdfEval<V2> for Region {
    fn eval_sdf(&self, p: V2) -> f64 {
        self.sdf(p)
    }
}

impl SdfEval<V3> for Solid {
    fn eval_sdf(&self, p: V3) -> f64 {
        self.sdf(p)
    }
}

/// Priority-ordered multi-region implicit domain over `M` regions (later regions override earlier
/// ones: $\tilde\phi_k(p) = \max(\phi_k(p), \max_{j > k} (-\phi_j(p)))$, label $M$ is exterior).
pub(crate) struct MultiDomain<'a, S, P> {
    pub(crate) regions: &'a [(u32, S)],
    pub(crate) m: usize,
    _marker: std::marker::PhantomData<fn(P) -> P>,
}

impl<'a, S: SdfEval<P>, P: Copy> MultiDomain<'a, S, P> {
    pub(crate) fn new(regions: &'a [(u32, S)]) -> Self {
        Self { regions, m: regions.len(), _marker: std::marker::PhantomData }
    }

    /// Union signed distance $d_{\cup}(p) = \min_{k=0}^{M-1} \phi_k(p)$ (negative inside).
    pub(crate) fn union_sdf(&self, p: P) -> f64 {
        let mut d = f64::INFINITY;
        for (_, r) in self.regions {
            d = d.min(r.eval_sdf(p));
        }
        d
    }

    /// Single-pass evaluation returning `(union_sdf(p), iface_dist(p))` where `iface_dist` is
    /// $\frac{1}{2}(\psi_{(1)} - \psi_{(0)}) \ge 0$ across $\{\tilde\phi_0, \dots, \tilde\phi_{M-1}, -\min_k \tilde\phi_k\}$.
    pub(crate) fn union_and_iface_dist(&self, p: P) -> (f64, f64) {
        if self.m == 0 {
            return (f64::INFINITY, f64::INFINITY);
        }
        let mut union_d = f64::INFINITY;
        let mut suf = f64::NEG_INFINITY;
        let (mut s0, mut s1) = (f64::INFINITY, f64::INFINITY);
        for i in (0..self.m).rev() {
            let r = self.regions[i].1.eval_sdf(p);
            union_d = union_d.min(r);
            let v = r.max(suf);
            if v < s0 {
                s1 = s0;
                s0 = v;
            } else if v < s1 {
                s1 = v;
            }
            suf = suf.max(-r);
        }
        let v_ext = -s0;
        let (first, second) = if v_ext < s0 {
            (v_ext, s0)
        } else if v_ext < s1 {
            (s0, v_ext)
        } else {
            (s0, s1)
        };
        (union_d, 0.5 * (second - first))
    }

    /// Effective signed distances $\tilde\phi_k(p)$ (or $-\min_i \tilde\phi_i(p)$ when `id >= m`)
    /// for a fixed-size subset `ids`, evaluated in a single O(M) reverse scan with zero heap
    /// allocations.
    pub(crate) fn psi_subset<const K: usize>(&self, ids: [usize; K], p: P) -> [f64; K] {
        let mut out = [0.0; K];
        if K == 0 || self.m == 0 {
            return out;
        }
        let need_all = ids.iter().any(|&id| id >= self.m);
        let start = if need_all { 0 } else { *ids.iter().min().unwrap() };
        let mut suf = f64::NEG_INFINITY;
        let mut min_eff = f64::INFINITY;
        for i in (start..self.m).rev() {
            let r = self.regions[i].1.eval_sdf(p);
            let v = r.max(suf);
            if v < min_eff {
                min_eff = v;
            }
            for (slot, &id) in out.iter_mut().zip(ids.iter()) {
                if id == i {
                    *slot = v;
                }
            }
            suf = suf.max(-r);
        }
        if need_all {
            for (slot, &id) in out.iter_mut().zip(ids.iter()) {
                if id >= self.m {
                    *slot = -min_eff;
                }
            }
        }
        out
    }

    /// Material label $L(p) \in \{0, \dots, M-1\}$ or $M$ for exterior.
    pub(crate) fn label(&self, p: P) -> usize {
        self.label_dist(p).0
    }

    /// Returns `(L(p), |psi[L(p)]|)` in a single O(M) reverse scan with zero allocations.
    pub(crate) fn label_dist(&self, p: P) -> (usize, f64) {
        let mut suf = f64::NEG_INFINITY;
        let mut best_i = self.m;
        let mut best_v = f64::INFINITY;
        for i in (0..self.m).rev() {
            let r = self.regions[i].1.eval_sdf(p);
            let v = r.max(suf);
            // Non-strict <= in reverse order matches forward strict < tie-breaking (lowest index wins).
            if v <= best_v {
                best_v = v;
                best_i = i;
            }
            suf = suf.max(-r);
        }
        if best_v <= 0.0 { (best_i, best_v.abs()) } else { (self.m, best_v.abs()) }
    }

    /// Implicit interface function between distinct labels `a` and `b` ($f_{ab}(p) = 0$ on seam).
    pub(crate) fn interface_fn(&self, a: usize, b: usize, p: P) -> f64 {
        if a == b {
            return 0.0;
        }
        if b == self.m {
            return self.union_sdf(p);
        }
        if a == self.m {
            return -self.union_sdf(p);
        }
        let [pa, pb] = self.psi_subset([a, b], p);
        pa - pb
    }
}

#[cfg(test)]
mod tests {
    use super::super::patch::fixtures::{circle, cube, prism, stl_solid, tmp_file};
    use super::super::patch::{MIN_PATCH_AREA_FRACTION, PatchOrigin, describe, segment_triangles};
    use super::*;

    /// Deterministic points in a box.
    fn points(n: usize, lo: V3, hi: V3) -> Vec<V3> {
        let mut s = 12345u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                [lo[0] + (hi[0] - lo[0]) * next(), lo[1] + (hi[1] - lo[1]) * next(), lo[2] + (hi[2] - lo[2]) * next()]
            })
            .collect()
    }

    /// Surface with its smooth regions as patches.
    fn surface((v, t): (Vec<V3>, Vec<[u32; 3]>)) -> TriSurface {
        let p = segment_triangles(&v, &t, 30.0, MIN_PATCH_AREA_FRACTION);
        let info = describe(&v, &t, &p, &PatchOrigin::Segmented);
        let mut s = TriSurface::new(v, t).unwrap();
        s.set_patches(p, info);
        s
    }

    /// The hierarchy gives the same nearest distance and inside test as a loop over all triangles.
    #[test]
    fn hierarchy_agrees_with_brute_force() {
        for s in [surface(cube()), surface(prism(&circle(24, 0.5), 1.0))] {
            for p in points(400, [-1.0; 3], [2.0; 3]) {
                let (q, d, _) = s.closest_tri(p);
                let dmin = s
                    .tris
                    .iter()
                    .map(|t| {
                        dist(
                            p,
                            closest_on_tri(p, s.verts[t[0] as usize], s.verts[t[1] as usize], s.verts[t[2] as usize]),
                        )
                    })
                    .fold(f64::INFINITY, f64::min);
                assert!((d - dmin).abs() < 1e-12 && (dist(p, q) - d).abs() < 1e-12, "{p:?}: {d} against {dmin}");
                if (0..3).all(|k| p[k] >= s.bbox.lo[k] && p[k] <= s.bbox.hi[k]) {
                    let mut votes = 0;
                    for axis in 0..3 {
                        let mut dir = [0.0; 3];
                        dir[axis] = 1.0;
                        dir[(axis + 1) % 3] = 1.37e-4;
                        dir[(axis + 2) % 3] = 0.91e-4;
                        let n = s
                            .tris
                            .iter()
                            .filter(|t| {
                                ray_tri(p, dir, s.verts[t[0] as usize], s.verts[t[1] as usize], s.verts[t[2] as usize])
                            })
                            .count();
                        votes += n % 2;
                    }
                    assert_eq!(s.contains(p), votes >= 2, "{p:?}");
                } else {
                    assert!(!s.contains(p));
                }
            }
        }
    }

    /// The faces of a cube are planar patches: the value is the signed distance to the plane of
    /// the face (positive outside), also beyond the edges of the face; points of an edge or a
    /// corner belong to two or three patches.
    #[test]
    fn cube_patches_are_planes() {
        let s = surface(cube());
        assert_eq!(s.n_patches(), 6);
        for k in 0..6 {
            assert!(s.fit()[k].plane.is_some());
            let c = s.patches[k].centroid;
            assert!(s.patch_value(k, c).abs() < 1e-12);
            // 0.1 away from the cube along the face normal
            let n = sub(c, [0.5; 3]);
            assert!((s.patch_value(k, add(c, scale(n, 0.2))) - 0.1).abs() < 1e-12);
            assert!((s.patch_value(k, sub(c, scale(n, 0.2))) + 0.1).abs() < 1e-12);
            // the plane goes on past the edges of the face
            let mut t = n;
            t.rotate_left(1);
            assert!(s.patch_value(k, add(c, scale(t, 6.0))).abs() < 1e-12);
        }
        assert_eq!(s.patches_near([0.5, 0.5, 0.0], 1e-9).len(), 1);
        assert_eq!(s.patches_near([0.5, 0.0, 0.0], 1e-9).len(), 2);
        assert_eq!(s.patches_near([0.0, 0.0, 0.0], 1e-9).len(), 3);
        assert!(s.patches_near([0.5, 0.5, 0.2], 1e-9).is_empty());
    }

    /// A curved patch is described by the tangent plane of its nearest triangle, whichever way
    /// its triangles are oriented.
    #[test]
    fn curved_patch_value_is_the_distance_along_the_normal() {
        let (v, t0) = prism(&circle(24, 0.5), 1.0);
        for flip in [false, true] {
            let mut t = t0.clone();
            if flip {
                for tr in t.iter_mut() {
                    tr.swap(1, 2);
                }
            }
            let s = surface((v.clone(), t));
            // the largest patch is the side wall
            let side =
                (0..s.n_patches()).max_by(|a, b| s.patches[*a].area.partial_cmp(&s.patches[*b].area).unwrap()).unwrap();
            assert!(s.fit()[side].plane.is_none());
            // centre of a wall triangle and the outward normal there
            let (_, _, ti) = s.closest_tri([0.5, 0.0, 0.5]);
            let tr = s.tris[ti];
            let c =
                scale(add(add(s.verts[tr[0] as usize], s.verts[tr[1] as usize]), s.verts[tr[2] as usize]), 1.0 / 3.0);
            let n = scale(s.tri_n[ti], if flip { -1.0 } else { 1.0 });
            assert!(dot(n, [c[0], c[1], 0.0]) > 0.0);
            assert!(s.patch_value(side, c).abs() < 1e-12);
            assert!((s.patch_value(side, add(c, scale(n, 0.1))) - 0.1).abs() < 1e-9, "flipped {flip}");
            assert!((s.patch_value(side, sub(c, scale(n, 0.1))) + 0.1).abs() < 1e-9, "flipped {flip}");
        }
    }

    /// Small patches are joined to the neighbour they share the longest boundary with, and a solid
    /// made of an imported surface has the patches of the import.
    #[test]
    fn small_patches_merge_into_neighbours() {
        let s = surface(cube());
        assert_eq!(s.merge_small_patches(0.0).members.len(), 6);
        // each face has an area of 1
        assert_eq!(s.merge_small_patches(0.5).members.len(), 6);
        let all = s.merge_small_patches(10.0);
        assert_eq!(all.members.len(), 1);
        assert_eq!(all.members[0], (0..6).collect::<Vec<u32>>());
        assert!(all.of.iter().all(|g| *g == 0));
        let (v, t) = cube();
        let path = tmp_file("geom_cube", "stl", stl_solid("cube", &v, &t).as_bytes());
        let f = vec![Feature {
            op: BoolOp::Union,
            shape: Shape::SurfaceMesh { path, scale: 1.0, offset: [0.0; 3], crease: 30.0 },
        }];
        assert_eq!(Solid::with_import_patches(&f, 0.1).unwrap().n_patches(), 6);
        assert_eq!(Solid::new(&f).unwrap().n_patches(), 1);
    }

    #[test]
    fn multidomain_reverse_scan_matches_definition() {
        let r0 = Region::new(&[Feature {
            op: BoolOp::Union,
            shape: Shape::Rect { center: [0.0, 0.0], size: [0.6, 0.6], angle: 0.0 },
        }])
        .unwrap();
        let r1 = Region::new(&[Feature { op: BoolOp::Union, shape: Shape::Circle { center: [0.0, 0.0], r: 0.15 } }])
            .unwrap();
        let r2 = Region::new(&[Feature {
            op: BoolOp::Union,
            shape: Shape::Rect { center: [0.25, 0.0], size: [0.2, 0.2], angle: 0.0 },
        }])
        .unwrap();
        let regs = [(0, r0), (1, r1), (2, r2)];
        let dom = MultiDomain::new(&regs);

        let brute = |p: [f64; 2]| -> Vec<f64> {
            let raw: Vec<f64> = regs.iter().map(|(_, r)| r.sdf(p)).collect();
            let mut eff = Vec::with_capacity(regs.len() + 1);
            let mut min_e = f64::INFINITY;
            for i in 0..regs.len() {
                let mut v = raw[i];
                for &rj in &raw[(i + 1)..] {
                    v = v.max(-rj);
                }
                min_e = min_e.min(v);
                eff.push(v);
            }
            eff.push(-min_e);
            eff
        };

        for p in [[0.0, 0.0], [0.15, 0.0], [0.2, 0.0], [0.28, 0.0], [0.35, 0.0], [0.5, 0.5]] {
            let ps = brute(p);
            assert_eq!(dom.psi_subset([0, 1, 2, 3], p), [ps[0], ps[1], ps[2], ps[3]]);
            let (ud, sd) = dom.union_and_iface_dist(p);
            let mut sp = ps.clone();
            sp.sort_by(|a, b| a.total_cmp(b));
            assert!((ud - dom.union_sdf(p)).abs() < 1e-15);
            assert!((sd - 0.5 * (sp[1] - sp[0])).abs() < 1e-14);
            let (lbl, ldist) = dom.label_dist(p);
            assert_eq!(lbl, dom.label(p));
            assert!((ldist - ps[lbl].abs()).abs() < 1e-15);
            assert!((dom.interface_fn(0, 1, p) - (ps[0] - ps[1])).abs() < 1e-15);
            assert!((dom.interface_fn(1, 3, p) - dom.union_sdf(p)).abs() < 1e-15);
            assert!((dom.interface_fn(3, 1, p) + dom.union_sdf(p)).abs() < 1e-15);
        }
    }
}
