//! Acceleration structure of the path tracer (tier T1): a binary BVH built on the CPU with `obvhs` (PLOC,
//! Meister & Bittner 2018, + reinsertion, Bittner et al. 2013), flattened to a 32-byte depth-first node layout, and a CPU
//! reference intersector for tests.
//!
//! Layout. `BvhNode` is 32 bytes. Nodes are in depth-first pre-order: the left child of an interior node `i` is
//! `i + 1`, the right child is stored in `a`. A leaf has `b` = primitive count (1..=15) and `a` = index of its
//! first primitive in **leaf order**: the primitive arrays given to the GPU are reordered to match, so traversal
//! needs no index indirection (`FlatBvh::order[slot]` is the original index of the primitive in a slot).
//!
//! Depth cap. The WGSL traversal keeps a 32-entry stack (16 for instances), so a leaf may be at most
//! [`MAX_DEPTH`] levels below the root. PLOC trees can be deeper on degenerate input; a subtree that would exceed
//! the cap is rebuilt by median splits at the first node where that is still possible (`stats.rebuilt_subtrees`).
//!
//! Primitives: triangles ([`GpuTriangle`]), spheres ([`GpuSphere`]) and capsules ([`GpuCapsule`]).
//! Everything is `f32` (the GPU has no `f64`); positions are expected in render space (`RenderSpace`).

use bytemuck::{Pod, Zeroable};
use obvhs::{BvhBuildParams, aabb::Aabb, bvh2::Bvh2, bvh2::builder::build_bvh2};
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

/// Deepest allowed leaf (root = depth 0): bounds the private traversal stack of the shader.
pub const MAX_DEPTH: u32 = 32;
/// Primitives per leaf of the built tree (the node format allows 15).
pub const MAX_LEAF_PRIMS: u32 = 4;
/// Balanced rebuilds start where `depth + balanced height` reaches this value (leaves 2 levels of margin).
const REBUILD_TRIGGER: u32 = MAX_DEPTH - 2;

// ------------------------------------------------------------------------------------------------ GPU records

/// BVH node, 32 bytes: `vec3<f32>` + `u32` + `vec3<f32>` + `u32`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct BvhNode {
    pub bmin: [f32; 3],
    /// Interior: index of the right child (the left child is the next node). Leaf: first primitive (leaf order).
    pub a: u32,
    pub bmax: [f32; 3],
    /// 0 = interior; 1..=15 = number of primitives of a leaf.
    pub b: u32,
}

/// Triangle record, 48 bytes (`struct Tri { v0: vec3<f32>, i0: u32, ... }` in WGSL): positions in render space and
/// the mesh vertex indices for the per-vertex attributes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuTriangle {
    pub v0: [f32; 3],
    pub i0: u32,
    pub v1: [f32; 3],
    pub i1: u32,
    pub v2: [f32; 3],
    pub i2: u32,
}

/// Sphere record, 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuSphere {
    pub center: [f32; 3],
    pub radius: f32,
}

/// Capsule record, 32 bytes: segment `pa`-`pb` swept by `radius`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuCapsule {
    pub pa: [f32; 3],
    pub radius: f32,
    pub pb: [f32; 3],
    pub material: u32,
}

const _: () = assert!(std::mem::size_of::<BvhNode>() == 32);
const _: () = assert!(std::mem::size_of::<GpuTriangle>() == 48);
const _: () = assert!(std::mem::size_of::<GpuSphere>() == 16);
const _: () = assert!(std::mem::size_of::<GpuCapsule>() == 32);

/// A primitive the BVH can be built over.
pub trait Primitive: Copy {
    /// Axis-aligned bounds `(min, max)`.
    fn bounds(&self) -> ([f32; 3], [f32; 3]);
}

fn finite(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

impl Primitive for GpuTriangle {
    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for v in [self.v0, self.v1, self.v2] {
            for k in 0..3 {
                let x = finite(v[k]);
                lo[k] = lo[k].min(x);
                hi[k] = hi[k].max(x);
            }
        }
        (lo, hi)
    }
}

impl Primitive for GpuSphere {
    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let r = finite(self.radius).abs();
        let c = self.center.map(finite);
        ([c[0] - r, c[1] - r, c[2] - r], [c[0] + r, c[1] + r, c[2] + r])
    }
}

impl Primitive for GpuCapsule {
    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let r = finite(self.radius).abs();
        let (a, b) = (self.pa.map(finite), self.pb.map(finite));
        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for k in 0..3 {
            lo[k] = a[k].min(b[k]) - r;
            hi[k] = a[k].max(b[k]) + r;
        }
        (lo, hi)
    }
}

// ------------------------------------------------------------------------------------------------ render space

/// The render space: `x_r = (x - center) / radius`, so that the fixed constants of the
/// ray offset hold for scenes from millimetres to kilometres. Computed in `f64` from the scene bounds.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct RenderSpace {
    pub center: [f64; 3],
    pub radius: f64,
}

impl RenderSpace {
    /// The space of the bounding box of `points` (radius of its bounding sphere about the box center, at least 1e-9).
    pub fn from_points<'a>(points: impl IntoIterator<Item = &'a [f32; 3]>) -> Self {
        let mut lo = [f64::MAX; 3];
        let mut hi = [f64::MIN; 3];
        let mut any = false;
        for p in points {
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            any = true;
            for k in 0..3 {
                lo[k] = lo[k].min(p[k] as f64);
                hi[k] = hi[k].max(p[k] as f64);
            }
        }
        if !any {
            return Self { center: [0.0; 3], radius: 1.0 };
        }
        let center = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
        let h = [(hi[0] - lo[0]) * 0.5, (hi[1] - lo[1]) * 0.5, (hi[2] - lo[2]) * 0.5];
        let radius = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt().max(1e-9);
        Self { center, radius }
    }

    pub fn to_render(&self, p: [f32; 3]) -> [f32; 3] {
        [
            ((p[0] as f64 - self.center[0]) / self.radius) as f32,
            ((p[1] as f64 - self.center[1]) / self.radius) as f32,
            ((p[2] as f64 - self.center[2]) / self.radius) as f32,
        ]
    }

    pub fn to_world(&self, p: [f32; 3]) -> [f64; 3] {
        [
            p[0] as f64 * self.radius + self.center[0],
            p[1] as f64 * self.radius + self.center[1],
            p[2] as f64 * self.radius + self.center[2],
        ]
    }
}

// ------------------------------------------------------------------------------------------------ build

/// Build effort of the CPU builder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BuildQuality {
    /// PLOC with search distance 6 and 2 % reinsertion (rebuilds of deforming meshes).
    Fast,
    /// PLOC with search distance 14, 5 % reinsertion and a second pass after the leaf collapse (the default).
    Medium,
    /// PLOC with search distance 24 and 20 % reinsertion.
    High,
}

impl BuildQuality {
    fn params(self) -> BvhBuildParams {
        let mut p = match self {
            Self::Fast => BvhBuildParams::fast_build(),
            Self::Medium => BvhBuildParams::medium_build(),
            Self::High => BvhBuildParams::slow_build(),
        };
        p.pre_split = false; // primitives must appear in exactly one leaf
        p.max_prims_per_leaf = MAX_LEAF_PRIMS;
        p
    }
}

/// Numbers about a built tree.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BvhStats {
    pub primitives: usize,
    pub nodes: usize,
    pub leaves: usize,
    /// Depth of the deepest leaf (root = 0), after the cap.
    pub max_depth: u32,
    /// Depth of the deepest leaf of the obvhs tree, before the cap.
    pub max_depth_before_cap: u32,
    /// Subtrees rebuilt with median splits to respect [`MAX_DEPTH`].
    pub rebuilt_subtrees: usize,
    pub avg_leaf_prims: f32,
    /// Surface-area-heuristic cost relative to the root (`C_t = C_i = 1`).
    pub sah_cost: f32,
    /// Time of the obvhs build (PLOC, reinsertion, collapse) [ms].
    pub build_ms: f64,
    /// Time of the flattening, cap and primitive reordering [ms].
    pub flatten_ms: f64,
}

/// A flattened BVH: nodes in depth-first order and the primitive order of its leaves.
#[derive(Clone, Debug, Default)]
pub struct FlatBvh {
    pub nodes: Vec<BvhNode>,
    /// `order[slot]` = original index of the primitive that sits in leaf slot `slot`.
    pub order: Vec<u32>,
    pub stats: BvhStats,
}

fn aabb_of<P: Primitive>(p: &P) -> Aabb {
    let (lo, hi) = p.bounds();
    // `Aabb` is `Pod`: two `Vec3A` (16 bytes each, w unused)
    bytemuck::cast::<[f32; 8], Aabb>([lo[0], lo[1], lo[2], 0.0, hi[0], hi[1], hi[2], 0.0])
}

fn half_area(lo: [f32; 3], hi: [f32; 3]) -> f32 {
    let d = [(hi[0] - lo[0]).max(0.0), (hi[1] - lo[1]).max(0.0), (hi[2] - lo[2]).max(0.0)];
    d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
}

/// Height (in edges) of a balanced median tree over `n` primitives with leaves of at most [`MAX_LEAF_PRIMS`].
fn balanced_height(mut n: u32) -> u32 {
    let mut h = 0;
    while n > MAX_LEAF_PRIMS {
        n = n.div_ceil(2);
        h += 1;
    }
    h
}

struct Flattener<'a> {
    bvh: &'a Bvh2,
    /// bounds of the primitives by original index
    prim_lo: &'a [[f32; 3]],
    prim_hi: &'a [[f32; 3]],
    height: Vec<u32>,
    count: Vec<u32>,
    out: Vec<BvhNode>,
    order: Vec<u32>,
    rebuilt: usize,
}

impl Flattener<'_> {
    /// Bottom-up height and primitive count of every node (recursion depth = tree depth).
    fn measure(&mut self, i: usize) {
        let n = self.bvh.nodes[i];
        if n.prim_count > 0 {
            self.height[i] = 0;
            self.count[i] = n.prim_count;
            return;
        }
        let (l, r) = (n.first_index as usize, n.first_index as usize + 1);
        self.measure(l);
        self.measure(r);
        self.height[i] = 1 + self.height[l].max(self.height[r]);
        self.count[i] = self.count[l] + self.count[r];
    }

    fn node_bounds(&self, i: usize) -> ([f32; 3], [f32; 3]) {
        let a = self.bvh.nodes[i].aabb();
        ([a.min.x, a.min.y, a.min.z], [a.max.x, a.max.y, a.max.z])
    }

    fn push_leaf(&mut self, lo: [f32; 3], hi: [f32; 3], prims: &[u32]) -> u32 {
        let idx = self.out.len() as u32;
        self.out.push(BvhNode { bmin: lo, a: self.order.len() as u32, bmax: hi, b: prims.len() as u32 });
        self.order.extend_from_slice(prims);
        idx
    }

    fn emit(&mut self, i: usize, depth: u32) -> u32 {
        let n = self.bvh.nodes[i];
        let (lo, hi) = self.node_bounds(i);
        if n.prim_count > 0 {
            let first = n.first_index as usize;
            let prims: Vec<u32> = self.bvh.primitive_indices[first..first + n.prim_count as usize].to_vec();
            return self.push_leaf(lo, hi, &prims);
        }
        if depth + self.height[i] > MAX_DEPTH && depth + balanced_height(self.count[i]) >= REBUILD_TRIGGER {
            // too deep: rebuild this subtree balanced, at the first node on the path where that still fits
            let mut prims = Vec::with_capacity(self.count[i] as usize);
            self.collect(i, &mut prims);
            self.rebuilt += 1;
            return self.emit_balanced(&mut prims, depth);
        }
        let idx = self.out.len() as u32;
        self.out.push(BvhNode { bmin: lo, a: 0, bmax: hi, b: 0 });
        let l = n.first_index as usize;
        self.emit(l, depth + 1);
        let right = self.emit(l + 1, depth + 1);
        self.out[idx as usize].a = right;
        idx
    }

    fn collect(&self, i: usize, out: &mut Vec<u32>) {
        let n = self.bvh.nodes[i];
        if n.prim_count > 0 {
            let first = n.first_index as usize;
            out.extend_from_slice(&self.bvh.primitive_indices[first..first + n.prim_count as usize]);
        } else {
            self.collect(n.first_index as usize, out);
            self.collect(n.first_index as usize + 1, out);
        }
    }

    /// Median split of `prims` on the axis of largest centroid extent (stable under ties through the index).
    fn emit_balanced(&mut self, prims: &mut [u32], depth: u32) -> u32 {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        let mut clo = [f32::MAX; 3];
        let mut chi = [f32::MIN; 3];
        for &p in prims.iter() {
            for k in 0..3 {
                let (a, b) = (self.prim_lo[p as usize][k], self.prim_hi[p as usize][k]);
                lo[k] = lo[k].min(a);
                hi[k] = hi[k].max(b);
                let c = 0.5 * (a + b);
                clo[k] = clo[k].min(c);
                chi[k] = chi[k].max(c);
            }
        }
        if prims.len() as u32 <= MAX_LEAF_PRIMS {
            return self.push_leaf(lo, hi, prims);
        }
        let axis = (0..3).max_by(|&a, &b| (chi[a] - clo[a]).total_cmp(&(chi[b] - clo[b]))).unwrap_or(0);
        let (pl, ph) = (self.prim_lo, self.prim_hi);
        let key = |p: &u32| 0.5 * (pl[*p as usize][axis] + ph[*p as usize][axis]);
        let mid = prims.len() / 2;
        prims.select_nth_unstable_by(mid, |a, b| key(a).total_cmp(&key(b)).then(a.cmp(b)));
        let idx = self.out.len() as u32;
        self.out.push(BvhNode { bmin: lo, a: 0, bmax: hi, b: 0 });
        let (left, right_half) = prims.split_at_mut(mid);
        self.emit_balanced(left, depth + 1);
        let right = self.emit_balanced(right_half, depth + 1);
        self.out[idx as usize].a = right;
        idx
    }
}

/// Builds the BVH of `prims` and flattens it. `prims` are not reordered; use `FlatBvh::order` to reorder them
/// (see [`reorder`]).
pub fn build_flat_bvh<P: Primitive>(prims: &[P], quality: BuildQuality) -> FlatBvh {
    let n = prims.len();
    let mut stats = BvhStats { primitives: n, ..Default::default() };
    if n == 0 {
        return FlatBvh { nodes: Vec::new(), order: Vec::new(), stats };
    }
    let aabbs: Vec<Aabb> = prims.iter().map(aabb_of).collect();
    let prim_lo: Vec<[f32; 3]> = aabbs.iter().map(|a| [a.min.x, a.min.y, a.min.z]).collect();
    let prim_hi: Vec<[f32; 3]> = aabbs.iter().map(|a| [a.max.x, a.max.y, a.max.z]).collect();

    let t_build = Instant::now();
    let bvh = if n == 1 {
        // a single leaf; the builders need at least two primitives to pair
        let mut b = Bvh2::zeroed(1);
        b.nodes[0] = obvhs::bvh2::node::Bvh2Node::new(aabbs[0], 1, 0);
        b.primitive_indices[0] = 0;
        b
    } else {
        let mut core = Duration::default();
        build_bvh2(&aabbs, quality.params(), &mut core)
    };
    stats.build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    let t_flat = Instant::now();
    let nn = bvh.nodes.len();
    let mut f = Flattener {
        bvh: &bvh,
        prim_lo: &prim_lo,
        prim_hi: &prim_hi,
        height: vec![0; nn],
        count: vec![0; nn],
        out: Vec::with_capacity(nn),
        order: Vec::with_capacity(n),
        rebuilt: 0,
    };
    f.measure(0);
    stats.max_depth_before_cap = f.height[0];
    f.emit(0, 0);
    let (nodes, order, rebuilt) = (f.out, f.order, f.rebuilt);
    debug_assert_eq!(order.len(), n, "every primitive must be in exactly one leaf");
    stats.rebuilt_subtrees = rebuilt;
    stats.flatten_ms = t_flat.elapsed().as_secs_f64() * 1e3;
    let mut out = FlatBvh { nodes, order, stats };
    out.update_stats();
    out
}

/// `items` in leaf order: `result[slot] = items[order[slot]]`.
pub fn reorder<T: Copy>(items: &[T], order: &[u32]) -> Vec<T> {
    order.iter().map(|&i| items[i as usize]).collect()
}

impl FlatBvh {
    /// Recomputes depth, leaf and SAH statistics from the nodes.
    fn update_stats(&mut self) {
        let mut leaves = 0usize;
        let mut leaf_prims = 0usize;
        let mut max_depth = 0u32;
        let root_area = self.nodes.first().map(|n| half_area(n.bmin, n.bmax)).unwrap_or(0.0).max(1e-30);
        let mut cost = 0.0f32;
        let mut stack: Vec<(u32, u32)> = vec![(0, 0)];
        while let Some((i, d)) = stack.pop() {
            let n = self.nodes[i as usize];
            let area = half_area(n.bmin, n.bmax) / root_area;
            if n.b != 0 {
                leaves += 1;
                leaf_prims += n.b as usize;
                max_depth = max_depth.max(d);
                cost += area * n.b as f32;
            } else {
                cost += area;
                stack.push((i + 1, d + 1));
                stack.push((n.a, d + 1));
            }
        }
        self.stats.nodes = self.nodes.len();
        self.stats.leaves = leaves;
        self.stats.max_depth = max_depth;
        self.stats.avg_leaf_prims = if leaves > 0 { leaf_prims as f32 / leaves as f32 } else { 0.0 };
        self.stats.sah_cost = cost;
    }

    /// Refits the boxes after the primitives moved (same topology). `bounds(slot)` gives the new bounds of the
    /// primitive in leaf slot `slot`. Children have larger indices than their parents (depth-first layout), so top
    /// subtrees split cleanly in parallel and small subtrees use one reverse post-order sweep.
    pub fn refit(&mut self, bounds: impl Fn(usize) -> ([f32; 3], [f32; 3]) + Sync) {
        fn refit_linear(nodes: &mut [BvhNode], base: usize, bounds: &(impl Fn(usize) -> ([f32; 3], [f32; 3]) + Sync)) {
            for i in (0..nodes.len()).rev() {
                let n = nodes[i];
                let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
                if n.b != 0 {
                    for s in n.a as usize..(n.a + n.b) as usize {
                        let (a, b) = bounds(s);
                        for k in 0..3 {
                            lo[k] = lo[k].min(a[k]);
                            hi[k] = hi[k].max(b[k]);
                        }
                    }
                } else {
                    let r = n.a as usize - base;
                    for c in [i + 1, r] {
                        for k in 0..3 {
                            lo[k] = lo[k].min(nodes[c].bmin[k]);
                            hi[k] = hi[k].max(nodes[c].bmax[k]);
                        }
                    }
                }
                nodes[i].bmin = lo;
                nodes[i].bmax = hi;
            }
        }
        fn refit_subtree(
            nodes: &mut [BvhNode],
            base: usize,
            bounds: &(impl Fn(usize) -> ([f32; 3], [f32; 3]) + Sync),
        ) {
            if nodes.len() < 2048 || nodes[0].b != 0 {
                refit_linear(nodes, base, bounds);
                return;
            }
            let r_rel = nodes[0].a as usize - base;
            if r_rel <= 1 || r_rel >= nodes.len() {
                refit_linear(nodes, base, bounds);
                return;
            }
            let (root_sl, rest) = nodes.split_at_mut(1);
            let (left_sl, right_sl) = rest.split_at_mut(r_rel - 1);
            rayon::join(
                || refit_subtree(left_sl, base + 1, bounds),
                || refit_subtree(right_sl, base + r_rel, bounds),
            );
            let (l, r) = (&left_sl[0], &right_sl[0]);
            for k in 0..3 {
                root_sl[0].bmin[k] = l.bmin[k].min(r.bmin[k]);
                root_sl[0].bmax[k] = l.bmax[k].max(r.bmax[k]);
            }
        }
        if self.nodes.is_empty() {
            return;
        }
        refit_subtree(&mut self.nodes, 0, &bounds);
        self.update_stats();
    }
}

// ------------------------------------------------------------------------------------------------ typed builders

/// A triangle mesh BVH: nodes plus the triangles in leaf order.
#[derive(Clone, Debug, Default)]
pub struct TriBvh {
    pub bvh: FlatBvh,
    pub tris: Vec<GpuTriangle>,
}

/// Builds the BVH of an indexed triangle mesh (`positions` in render space). Triangles with a non-finite vertex or an
/// index out of range are dropped; the dropped count is `tris.len() - triangles.len()` of the input.
pub fn build_triangle_bvh(positions: &[[f32; 3]], triangles: &[[u32; 3]], quality: BuildQuality) -> TriBvh {
    let n = positions.len() as u32;
    let recs: Vec<GpuTriangle> = triangles
        .iter()
        .filter(|t| t.iter().all(|&i| i < n) && t.iter().all(|&i| positions[i as usize].iter().all(|v| v.is_finite())))
        .map(|t| GpuTriangle {
            v0: positions[t[0] as usize],
            i0: t[0],
            v1: positions[t[1] as usize],
            i1: t[1],
            v2: positions[t[2] as usize],
            i2: t[2],
        })
        .collect();
    let bvh = build_flat_bvh(&recs, quality);
    let tris = reorder(&recs, &bvh.order);
    TriBvh { bvh, tris }
}

/// Builds the BVH of spheres; returns it with the spheres in leaf order.
pub fn build_sphere_bvh(spheres: &[GpuSphere], quality: BuildQuality) -> (FlatBvh, Vec<GpuSphere>) {
    let bvh = build_flat_bvh(spheres, quality);
    let s = reorder(spheres, &bvh.order);
    (bvh, s)
}

/// Builds the BVH of capsules; returns it with the capsules in leaf order.
pub fn build_capsule_bvh(capsules: &[GpuCapsule], quality: BuildQuality) -> (FlatBvh, Vec<GpuCapsule>) {
    let bvh = build_flat_bvh(capsules, quality);
    let c = reorder(capsules, &bvh.order);
    (bvh, c)
}

// ------------------------------------------------------------------------------------------------ CPU reference

/// CPU reference intersection in `f32` with the formulas of the WGSL functions, used by
/// the tests and by the spike's self check. No BVH is needed for the brute-force functions.
pub mod reference {
    use super::*;

    fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    /// Closest hit: distance along the ray and the primitive slot; `u`, `v` are the barycentrics of vertices 1 and 2
    /// for triangles (0 for the analytic primitives).
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Hit {
        pub t: f32,
        pub prim: u32,
        pub u: f32,
        pub v: f32,
    }

    /// Per-ray constants of the watertight triangle test (Woop, Benthin, Wald 2013).
    #[derive(Clone, Copy, Debug)]
    pub struct WatertightRay {
        pub o: [f32; 3],
        pub kx: usize,
        pub ky: usize,
        pub kz: usize,
        pub sx: f32,
        pub sy: f32,
        pub sz: f32,
    }

    impl WatertightRay {
        pub fn new(o: [f32; 3], d: [f32; 3]) -> Self {
            let ad = [d[0].abs(), d[1].abs(), d[2].abs()];
            let mut kz = 0;
            if ad[1] > ad[0] {
                kz = 1;
            }
            if ad[2] > ad[kz] {
                kz = 2;
            }
            let mut kx = (kz + 1) % 3;
            let mut ky = (kx + 1) % 3;
            if d[kz] < 0.0 {
                std::mem::swap(&mut kx, &mut ky);
            }
            Self { o, kx, ky, kz, sx: d[kx] / d[kz], sy: d[ky] / d[kz], sz: 1.0 / d[kz] }
        }
    }

    /// Relative rounding band of an edge function (4 f32 epsilons).
    const EDGE_TOL: f32 = 4.8e-7;

    /// Watertight ray-triangle test. Returns `(t, b0, b1, b2)` in `(t_min, t_max)`; the sign test is inclusive, so an
    /// exact edge hit is reported by both neighbors.
    pub fn hit_tri(
        r: &WatertightRay,
        v0: [f32; 3],
        v1: [f32; 3],
        v2: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<[f32; 4]> {
        let (a, b, c) = (sub(v0, r.o), sub(v1, r.o), sub(v2, r.o));
        let ax = a[r.kx] - r.sx * a[r.kz];
        let ay = a[r.ky] - r.sy * a[r.kz];
        let bx = b[r.kx] - r.sx * b[r.kz];
        let by = b[r.ky] - r.sy * b[r.kz];
        let cx = c[r.kx] - r.sx * c[r.kz];
        let cy = c[r.ky] - r.sy * c[r.kz];
        let u = cx * by - cy * bx;
        let v = ax * cy - ay * cx;
        let w = bx * ay - by * ax;
        // an edge function within its rounding error of zero counts as inside on both sides (see `hit_tri` in `pt_geom.wgsl`)
        let (eu, ev, ew) = (
            EDGE_TOL * ((cx * by).abs() + (cy * bx).abs()),
            EDGE_TOL * ((ax * cy).abs() + (ay * cx).abs()),
            EDGE_TOL * ((bx * ay).abs() + (by * ax).abs()),
        );
        if (u < -eu || v < -ev || w < -ew) && (u > eu || v > ev || w > ew) {
            return None;
        }
        let det = u + v + w;
        if det == 0.0 {
            return None;
        }
        let t_scaled = u * (r.sz * a[r.kz]) + v * (r.sz * b[r.kz]) + w * (r.sz * c[r.kz]);
        let inv = 1.0 / det;
        let t = t_scaled * inv;
        if t <= t_min || t >= t_max {
            return None;
        }
        Some([t, u * inv, v * inv, w * inv])
    }

    /// Nearest root of a ray (unit `d`) and a sphere in `(t_min, t_max)`; precise discriminant (Haines et al. 2019).
    pub fn hit_sphere(o: [f32; 3], d: [f32; 3], c: [f32; 3], r: f32, t_min: f32, t_max: f32) -> Option<f32> {
        let f = sub(o, c);
        let b = -dot(f, d);
        let l = [f[0] + b * d[0], f[1] + b * d[1], f[2] + b * d[2]];
        let disc = r * r - dot(l, l);
        if disc < 0.0 {
            return None;
        }
        let cc = dot(f, f) - r * r;
        let q = b + if b >= 0.0 { 1.0 } else { -1.0 } * disc.sqrt();
        let (ta, tb) = (cc / q, q);
        let (t0, t1) = (ta.min(tb), ta.max(tb));
        if t0 > t_min && t0 < t_max {
            Some(t0)
        } else if t1 > t_min && t1 < t_max {
            Some(t1)
        } else {
            None
        }
    }

    fn enter_sphere(o: [f32; 3], d: [f32; 3], c: [f32; 3], r: f32, t_min: f32, t_max: f32) -> Option<f32> {
        let f = sub(o, c);
        let b = -dot(f, d);
        let l = [f[0] + b * d[0], f[1] + b * d[1], f[2] + b * d[2]];
        let disc = r * r - dot(l, l);
        if disc < 0.0 {
            return None;
        }
        let cc = dot(f, f) - r * r;
        let q = b + if b >= 0.0 { 1.0 } else { -1.0 } * disc.sqrt();
        let t0 = (cc / q).min(q);
        (t0 > t_min && t0 < t_max).then_some(t0)
    }

    /// Entering hit of a capsule (cylinder with two end spheres), `d` unit length. The cylinder is solved in the plane
    /// perpendicular to the axis with the precise discriminant `A r^2 - (n . (oa x d))^2` (see `hit_capsule` in `pt_geom.wgsl`).
    pub fn hit_capsule(
        o: [f32; 3],
        d: [f32; 3],
        pa: [f32; 3],
        pb: [f32; 3],
        r: f32,
        t_min: f32,
        t_max: f32,
    ) -> Option<f32> {
        let ba = sub(pb, pa);
        let len = dot(ba, ba).sqrt();
        let mut t = f32::MAX;
        if len > 1e-20 {
            let n = [ba[0] / len, ba[1] / len, ba[2] / len];
            let oa = sub(o, pa);
            let dn = dot(d, n);
            let on = dot(oa, n);
            let dp = [d[0] - dn * n[0], d[1] - dn * n[1], d[2] - dn * n[2]];
            let op = [oa[0] - on * n[0], oa[1] - on * n[1], oa[2] - on * n[2]];
            let a = dot(dp, dp);
            if a > 1e-12 {
                let cr = [oa[1] * d[2] - oa[2] * d[1], oa[2] * d[0] - oa[0] * d[2], oa[0] * d[1] - oa[1] * d[0]];
                let disc = a * r * r - dot(n, cr) * dot(n, cr);
                if disc < 0.0 {
                    return None;
                }
                let bp = -dot(op, dp);
                let c = dot(op, op) - r * r;
                let q = bp + if bp >= 0.0 { 1.0 } else { -1.0 } * disc.sqrt();
                let tc = if q != 0.0 { (q / a).min(c / q) } else { bp / a };
                let y = on + tc * dn;
                if y > 0.0 && y < len && tc > t_min && tc < t_max {
                    t = tc;
                }
            }
        }
        if let Some(ta) = enter_sphere(o, d, pa, r, t_min, t.min(t_max)) {
            t = ta;
        }
        if let Some(tb) = enter_sphere(o, d, pb, r, t_min, t.min(t_max)) {
            t = tb;
        }
        (t < f32::MAX).then_some(t)
    }

    /// Closest hit over all triangles, without a BVH (`prim` = index in `tris`).
    pub fn brute_force_triangles(
        tris: &[GpuTriangle],
        o: [f32; 3],
        d: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<Hit> {
        let wr = WatertightRay::new(o, d);
        let mut best: Option<Hit> = None;
        let mut tmax = t_max;
        for (i, t) in tris.iter().enumerate() {
            if let Some(h) = hit_tri(&wr, t.v0, t.v1, t.v2, t_min, tmax) {
                tmax = h[0];
                best = Some(Hit { t: h[0], prim: i as u32, u: h[2], v: h[3] });
            }
        }
        best
    }

    pub fn brute_force_spheres(spheres: &[GpuSphere], o: [f32; 3], d: [f32; 3], t_min: f32, t_max: f32) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut tmax = t_max;
        for (i, s) in spheres.iter().enumerate() {
            if let Some(t) = hit_sphere(o, d, s.center, s.radius, t_min, tmax) {
                tmax = t;
                best = Some(Hit { t, prim: i as u32, u: 0.0, v: 0.0 });
            }
        }
        best
    }

    pub fn brute_force_capsules(caps: &[GpuCapsule], o: [f32; 3], d: [f32; 3], t_min: f32, t_max: f32) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut tmax = t_max;
        for (i, c) in caps.iter().enumerate() {
            if let Some(t) = hit_capsule(o, d, c.pa, c.pb, c.radius, t_min, tmax) {
                tmax = t;
                best = Some(Hit { t, prim: i as u32, u: 0.0, v: 0.0 });
            }
        }
        best
    }

    fn hit_aabb(bmin: [f32; 3], bmax: [f32; 3], o: [f32; 3], inv_d: [f32; 3], t_max: f32) -> Option<f32> {
        let mut t_enter = 0.0f32;
        let mut t_exit = t_max;
        for k in 0..3 {
            let t0 = (bmin[k] - o[k]) * inv_d[k];
            let t1 = (bmax[k] - o[k]) * inv_d[k];
            t_enter = t_enter.max(t0.min(t1));
            t_exit = t_exit.min(t0.max(t1));
        }
        (t_enter <= t_exit * 1.000_000_36).then_some(t_enter)
    }

    /// Closest hit through the flattened BVH, mirroring the WGSL traversal (near-first, 32-entry stack): the
    /// function that the GPU result is compared with. `tris` are in leaf order. Returns `None` on a miss.
    pub fn traverse_triangles(
        bvh: &FlatBvh,
        tris: &[GpuTriangle],
        o: [f32; 3],
        d: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<Hit> {
        if bvh.nodes.is_empty() {
            return None;
        }
        let inv_d = d.map(|x| 1.0 / (if x >= 0.0 { 1.0 } else { -1.0 } * x.abs().max(1e-20)));
        let wr = WatertightRay::new(o, d);
        let mut best: Option<Hit> = None;
        let mut tmax = t_max;
        let mut stack = [0u32; MAX_DEPTH as usize];
        let mut sp = 0usize;
        let root = &bvh.nodes[0];
        if hit_aabb(root.bmin, root.bmax, o, inv_d, tmax).is_none() {
            return None;
        }
        let mut ni = 0u32;
        loop {
            let n = bvh.nodes[ni as usize];
            if n.b != 0 {
                for s in n.a..n.a + n.b {
                    let t = &tris[s as usize];
                    if let Some(h) = hit_tri(&wr, t.v0, t.v1, t.v2, t_min, tmax) {
                        tmax = h[0];
                        best = Some(Hit { t: h[0], prim: s, u: h[2], v: h[3] });
                    }
                }
                if sp == 0 {
                    break;
                }
                sp -= 1;
                ni = stack[sp];
                continue;
            }
            let (l, r) = (ni + 1, n.a);
            let tl = hit_aabb(bvh.nodes[l as usize].bmin, bvh.nodes[l as usize].bmax, o, inv_d, tmax);
            let tr = hit_aabb(bvh.nodes[r as usize].bmin, bvh.nodes[r as usize].bmax, o, inv_d, tmax);
            match (tl, tr) {
                (Some(a), Some(b)) => {
                    let (near, far) = if a <= b { (l, r) } else { (r, l) };
                    stack[sp] = far;
                    sp += 1;
                    ni = near;
                }
                (Some(_), None) => ni = l,
                (None, Some(_)) => ni = r,
                (None, None) => {
                    if sp == 0 {
                        break;
                    }
                    sp -= 1;
                    ni = stack[sp];
                }
            }
        }
        best
    }
}
