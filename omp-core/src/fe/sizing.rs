//! Size fields for meshing and adaptive refinement: curvature-, proximity-, point- and
//! corner-singularity-based target element sizes, evaluated anywhere in space.
//!
//! The field is the pointwise minimum of
//!
//! * `h_max`,
//! * faces `(F_i, h_i)` that the user wants finer: `h_i + (g − 1) d(x, F_i)`, with `d` the distance to the face,
//! * point sources `(p_i, h_i)` graded outwards with the growth rate `g`:
//!   `h_i + (g − 1) |x − p_i|` (the sources are the boundary nodes with a small curvature or
//!   proximity size, user points, ...), and
//! * singularity sources `(p, β, h_tip)`: `max(h_tip, h_max (r / L)^β)`, `r = |x − p|`, `L` the
//!   length over which the size grows to `h_max`.
//!
//! **Curvature size.** At an edge of the boundary with length `l` between facets whose normals
//! enclose the angle `θ` the radius of curvature is `R = l / (2 sin(θ/2))` (exact for a regular
//! polygon inscribed in a circle and for the chords of a sphere or cylinder). The curvature size
//! is `h_c = R Δθ`, i.e. one element per normal angle `Δθ` (the normal-angle criterion of curvature-based sizing).
//! Edges that turn by more than the crease angle are sharp features, not curvature.
//!
//! **Proximity size.** Two opposing boundary facets at the gap `d` (the nearest facet in front of
//! a boundary node, against the outward normal, that faces it) ask for `h_p = d / n_gap`:
//! `n_gap` elements across the gap.
//!
//! **Singularity size.** Near a re-entrant corner of interior angle `α > π` the solution of the
//! Laplace equation behaves like `r^μ`, `μ = π / α` (`α = 3π/2`: `μ = 2/3`). For linear
//! elements the local energy error of an element of size `h` at distance `r` is
//! `e² ≈ h² · h² r^(2μ−4)`; equidistributing it gives `h ∝ r^(1 − μ/2)`, so `β = 1 − μ/2`
//! (`β = 2/3` for the L-shape) and the adapted mesh has the optimal rate `N^(−1/2)` of the
//! energy error although `u ∉ H²`.

use super::Mesh;
use super::geom::{V3, box_dist2, closest_on_tri, cross, dist, dot, norm, sub, unit};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Bounding-volume hierarchy node used to accelerate gap queries and size-field evaluation.
#[derive(Clone, Copy, Debug)]
struct SizeBvhNode {
    lo: V3,
    hi: V3,
    min_h: f64,
    /// Inner node: right child index (left is `id + 1`). Leaf: start offset in `order`.
    a: u32,
    /// Item count for a leaf; 0 for an inner node.
    n: u32,
}

#[derive(Clone, Debug, Default)]
struct SizeBvh {
    nodes: Vec<SizeBvhNode>,
    order: Vec<u32>,
}

const SIZE_BVH_LEAF: usize = 8;

impl SizeBvh {
    fn build(items: &[(V3, V3, f64)]) -> SizeBvh {
        if items.is_empty() {
            return SizeBvh::default();
        }
        let mut order: Vec<u32> = (0..items.len() as u32).collect();
        let mut nodes = Vec::with_capacity(items.len() / 4 + 1);
        SizeBvh::split(&mut nodes, items, &mut order, 0);
        SizeBvh { nodes, order }
    }

    fn split(nodes: &mut Vec<SizeBvhNode>, items: &[(V3, V3, f64)], order: &mut [u32], offset: usize) -> usize {
        let id = nodes.len();
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        let (mut clo, mut chi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        let mut min_h = f64::INFINITY;
        for &idx in order.iter() {
            let (ilo, ihi, ih) = items[idx as usize];
            min_h = min_h.min(ih);
            for k in 0..3 {
                lo[k] = lo[k].min(ilo[k]);
                hi[k] = hi[k].max(ihi[k]);
                let c = 0.5 * (ilo[k] + ihi[k]);
                clo[k] = clo[k].min(c);
                chi[k] = chi[k].max(c);
            }
        }
        nodes.push(SizeBvhNode { lo, hi, min_h, a: offset as u32, n: order.len() as u32 });
        if order.len() <= SIZE_BVH_LEAF {
            return id;
        }
        let axis = (0..3)
            .max_by(|a, b| (chi[*a] - clo[*a]).partial_cmp(&(chi[*b] - clo[*b])).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or(0);
        let mid = order.len() / 2;
        order.select_nth_unstable_by(mid, |&x, &y| {
            let cx = 0.5 * (items[x as usize].0[axis] + items[x as usize].1[axis]);
            let cy = 0.5 * (items[y as usize].0[axis] + items[y as usize].1[axis]);
            cx.partial_cmp(&cy).unwrap_or(std::cmp::Ordering::Equal).then(x.cmp(&y))
        });
        let (l, r) = order.split_at_mut(mid);
        SizeBvh::split(nodes, items, l, offset);
        let right = SizeBvh::split(nodes, items, r, offset + mid);
        nodes[id].a = right as u32;
        nodes[id].n = 0;
        id
    }

    /// Visits every leaf item whose bounding box lies within `bound(nd) < *best`, updating
    /// `best` via `visit(idx, best)`.
    fn query_size(&self, x: V3, g: f64, best: &mut f64, mut visit: impl FnMut(usize, &mut f64)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 128];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let id = stack[sp] as usize;
            let nd = &self.nodes[id];
            if nd.min_h + g * box_dist2(nd.lo, nd.hi, x).sqrt() >= *best {
                continue;
            }
            if nd.n > 0 {
                for k in 0..nd.n {
                    visit(self.order[(nd.a + k) as usize] as usize, best);
                }
            } else {
                let (l, r) = (id + 1, nd.a as usize);
                let l_lb = self.nodes[l].min_h + g * box_dist2(self.nodes[l].lo, self.nodes[l].hi, x).sqrt();
                let r_lb = self.nodes[r].min_h + g * box_dist2(self.nodes[r].lo, self.nodes[r].hi, x).sqrt();
                if l_lb <= r_lb {
                    if r_lb < *best {
                        stack[sp] = r as u32;
                        sp += 1;
                    }
                    if l_lb < *best {
                        stack[sp] = l as u32;
                        sp += 1;
                    }
                } else {
                    if l_lb < *best {
                        stack[sp] = l as u32;
                        sp += 1;
                    }
                    if r_lb < *best {
                        stack[sp] = r as u32;
                        sp += 1;
                    }
                }
            }
        }
    }

    /// Visits every item whose bounding box is closer than `radius` to `x` (updated dynamically).
    fn query_within(&self, x: V3, radius: &mut f64, mut visit: impl FnMut(usize, &mut f64)) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0u32; 128];
        let mut sp = 1;
        while sp > 0 {
            sp -= 1;
            let id = stack[sp] as usize;
            let nd = &self.nodes[id];
            if box_dist2(nd.lo, nd.hi, x) > *radius * *radius {
                continue;
            }
            if nd.n > 0 {
                for k in 0..nd.n {
                    visit(self.order[(nd.a + k) as usize] as usize, radius);
                }
            } else {
                let (l, r) = (id + 1, nd.a as usize);
                let dl = box_dist2(self.nodes[l].lo, self.nodes[l].hi, x);
                let dr = box_dist2(self.nodes[r].lo, self.nodes[r].hi, x);
                let r2 = *radius * *radius;
                if dl <= dr {
                    if dr <= r2 {
                        stack[sp] = r as u32;
                        sp += 1;
                    }
                    if dl <= r2 {
                        stack[sp] = l as u32;
                        sp += 1;
                    }
                } else {
                    if dl <= r2 {
                        stack[sp] = l as u32;
                        sp += 1;
                    }
                    if dr <= r2 {
                        stack[sp] = r as u32;
                        sp += 1;
                    }
                }
            }
        }
    }
}

/// Facets (segments in 2D, triangles in 3D) of the boundary of a mesh with outward unit normals.
#[derive(Clone, Debug, Default)]
pub struct BoundaryGeom {
    pub pts: Vec<V3>,
    /// facet corner nodes: 2 (2D) or 3 (3D)
    pub facets: Vec<Vec<u32>>,
    /// outward unit normal of every facet
    pub normals: Vec<V3>,
    /// 2 or 3
    pub dim: usize,
    /// 2D: normal of the plane (the interior lies to the left of every facet seen against it)
    pub ref_n: V3,
}

impl BoundaryGeom {
    /// Boundary of a linear 2D or 3D mesh (`None` for line meshes).
    pub fn from_mesh(mesh: &Mesh) -> Option<BoundaryGeom> {
        let dim = mesh.shape.dim();
        if dim < 2 {
            return None;
        }
        let mut bg =
            BoundaryGeom { pts: mesh.nodes.clone(), facets: vec![], normals: vec![], dim, ref_n: [0.0, 0.0, 1.0] };
        if dim == 2 {
            let nc = mesh.shape.n_corners();
            let mut s = [0.0; 3];
            for e in &mesh.elems {
                if e.len() < nc {
                    continue;
                }
                let p = |k: usize| mesh.nodes[e[k] as usize];
                let a = if nc == 3 {
                    cross(sub(p(1), p(0)), sub(p(2), p(0)))
                } else {
                    cross(sub(p(2), p(0)), sub(p(3), p(1)))
                };
                s = [s[0] + a[0], s[1] + a[1], s[2] + a[2]];
            }
            bg.ref_n = unit(s);
            for f in &mesh.bfaces {
                let (a, b) = (f.nodes[0], f.nodes[1]);
                let t = sub(bg.pts[b as usize], bg.pts[a as usize]);
                bg.facets.push(vec![a, b]);
                bg.normals.push(unit(cross(t, bg.ref_n)));
            }
        } else {
            for f in &mesh.bfaces {
                let tris: Vec<[u32; 3]> = if f.nodes.len() >= 4 && mesh.facet_corners() == 4 {
                    vec![[f.nodes[0], f.nodes[1], f.nodes[2]], [f.nodes[0], f.nodes[2], f.nodes[3]]]
                } else {
                    vec![[f.nodes[0], f.nodes[1], f.nodes[2]]]
                };
                for t in tris {
                    let n = unit(cross(
                        sub(bg.pts[t[1] as usize], bg.pts[t[0] as usize]),
                        sub(bg.pts[t[2] as usize], bg.pts[t[0] as usize]),
                    ));
                    bg.facets.push(t.to_vec());
                    bg.normals.push(n);
                }
            }
        }
        Some(bg)
    }

    /// Closed (or open) counter-clockwise polyline in the plane with normal +z: the boundary of a
    /// 2D region (interior on the left).
    pub fn from_polyline(pts: &[V3], closed: bool) -> BoundaryGeom {
        let n = pts.len();
        let m = if closed { n } else { n.saturating_sub(1) };
        let mut bg =
            BoundaryGeom { pts: pts.to_vec(), facets: vec![], normals: vec![], dim: 2, ref_n: [0.0, 0.0, 1.0] };
        for i in 0..m {
            let (a, b) = (i as u32, ((i + 1) % n) as u32);
            let t = sub(pts[b as usize], pts[a as usize]);
            bg.facets.push(vec![a, b]);
            bg.normals.push(unit(cross(t, bg.ref_n)));
        }
        bg
    }

    fn facets_of_nodes(&self) -> Vec<Vec<u32>> {
        let mut inc: Vec<Vec<u32>> = vec![vec![]; self.pts.len()];
        for (fi, f) in self.facets.iter().enumerate() {
            for n in f {
                inc[*n as usize].push(fi as u32);
            }
        }
        inc
    }

    /// Radius of curvature at every node (infinite where the boundary is flat or the turn exceeds
    /// `crease_deg`: sharp features are not curvature).
    pub fn curvature_radii(&self, crease_deg: f64) -> Vec<f64> {
        let mut r = vec![f64::INFINITY; self.pts.len()];
        let crease = crease_deg.to_radians();
        if self.dim == 2 {
            let inc = self.facets_of_nodes();
            for (i, fl) in inc.iter().enumerate() {
                if fl.len() != 2 {
                    continue;
                }
                let other = |fi: u32| -> u32 {
                    let f = &self.facets[fi as usize];
                    if f[0] as usize == i { f[1] } else { f[0] }
                };
                let (a, b) = (other(fl[0]), other(fl[1]));
                let (pa, px, pb) = (self.pts[a as usize], self.pts[i], self.pts[b as usize]);
                let (u, v) = (sub(px, pa), sub(pb, px));
                let (lu, lv) = (norm(u), norm(v));
                if lu < 1e-300 || lv < 1e-300 {
                    continue;
                }
                let th = (dot(u, v) / (lu * lv)).clamp(-1.0, 1.0).acos();
                if th > 1e-9 && th <= crease {
                    r[i] = 0.5 * (lu + lv) / (2.0 * (0.5 * th).sin());
                }
            }
        } else {
            for (_, (a, b, th, l, opp)) in self.edge_turns() {
                if th > 1e-9 && th <= crease {
                    // For triangle facets, project the two opposite vertices into the plane normal
                    // to the shared edge and take their circumradius: exact on cylinders of any
                    // axial strip aspect ratio and on spheres, instead of using edge length `l`
                    // which overestimates cylinder radii by L / chord_width.
                    let re = if let Some((o1, o2)) = opp {
                        let pa = self.pts[a as usize];
                        let e = sub(self.pts[b as usize], pa);
                        let el = norm(e);
                        if el <= 1e-300 {
                            continue;
                        }
                        let eu = [e[0] / el, e[1] / el, e[2] / el];
                        let proj = |p: V3| -> V3 {
                            let d = sub(p, pa);
                            let s = dot(d, eu);
                            [d[0] - s * eu[0], d[1] - s * eu[1], d[2] - s * eu[2]]
                        };
                        let p1 = proj(self.pts[o1 as usize]);
                        let p2 = proj(self.pts[o2 as usize]);
                        let l1 = norm(p1);
                        let l2 = norm(p2);
                        let l12 = norm(sub(p2, p1));
                        let ar2 = norm(cross(p1, p2));
                        if l1 <= 1e-9 * el || l2 <= 1e-9 * el || ar2 <= 1e-12 * l1 * l2 {
                            continue;
                        }
                        (l1 * l2 * l12) / (2.0 * ar2)
                    } else {
                        l / (2.0 * (0.5 * th).sin())
                    };
                    r[a as usize] = r[a as usize].min(re);
                    r[b as usize] = r[b as usize].min(re);
                }
            }
        }
        r
    }

    /// 3D: boundary edges shared by two facets with the angle between their normals, the edge
    /// length, and the two opposite vertices when both facets are triangles. Key: the sorted node pair.
    fn edge_turns(&self) -> Vec<((u32, u32), (u32, u32, f64, f64, Option<(u32, u32)>))> {
        let mut em: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (fi, f) in self.facets.iter().enumerate() {
            let m = f.len();
            for k in 0..m {
                let (a, b) = (f[k], f[(k + 1) % m]);
                em.entry((a.min(b), a.max(b))).or_default().push(fi as u32);
            }
        }
        let mut keys: Vec<(u32, u32)> = em.keys().copied().collect();
        keys.sort();
        let mut out = vec![];
        for k in keys {
            let l = &em[&k];
            if l.len() != 2 {
                continue;
            }
            let f0 = &self.facets[l[0] as usize];
            let f1 = &self.facets[l[1] as usize];
            let opp = if f0.len() == 3 && f1.len() == 3 {
                match (f0.iter().find(|&&v| v != k.0 && v != k.1), f1.iter().find(|&&v| v != k.0 && v != k.1)) {
                    (Some(&o0), Some(&o1)) => Some((o0, o1)),
                    _ => None,
                }
            } else {
                None
            };
            let th = dot(self.normals[l[0] as usize], self.normals[l[1] as usize]).clamp(-1.0, 1.0).acos();
            out.push((k, (k.0, k.1, th, dist(self.pts[k.0 as usize], self.pts[k.1 as usize]), opp)));
        }
        out
    }

    /// Re-entrant corners (2D nodes) or edges (3D, one entry per node of the edge): position and
    /// the exponent `μ = π / α` of the singular solution `r^μ`, `α` the interior angle. Turns below
    /// `min_turn_deg` are ignored (noise on curved boundaries); `μ` is at most 1.
    pub fn reentrant_corners(&self, min_turn_deg: f64) -> Vec<(V3, f64)> {
        let min_turn = min_turn_deg.to_radians();
        let mut out: Vec<(V3, f64)> = vec![];
        if self.dim == 2 {
            let mut first_of: HashMap<u32, u32> = HashMap::new();
            let mut second_of: HashMap<u32, u32> = HashMap::new();
            for f in &self.facets {
                first_of.insert(f[0], f[1]);
                second_of.insert(f[1], f[0]);
            }
            let mut ids: Vec<u32> = first_of.keys().copied().collect();
            ids.sort();
            for x in ids {
                let (Some(b), Some(a)) = (first_of.get(&x), second_of.get(&x)) else { continue };
                let (px, pa, pb) = (self.pts[x as usize], self.pts[*a as usize], self.pts[*b as usize]);
                let (t1, t2) = (sub(px, pa), sub(pb, px));
                let (l1, l2) = (norm(t1), norm(t2));
                if l1 < 1e-300 || l2 < 1e-300 {
                    continue;
                }
                let th = (dot(t1, t2) / (l1 * l2)).clamp(-1.0, 1.0).acos();
                // right turn seen against the plane normal: the interior angle exceeds π
                if dot(cross(t1, t2), self.ref_n) < 0.0 && th >= min_turn {
                    let alpha = std::f64::consts::PI + th;
                    out.push((px, (std::f64::consts::PI / alpha).min(1.0)));
                }
            }
        } else {
            let mut em: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
            for (fi, f) in self.facets.iter().enumerate() {
                for k in 0..3 {
                    let (a, b) = (f[k], f[(k + 1) % 3]);
                    em.entry((a.min(b), a.max(b))).or_default().push(fi as u32);
                }
            }
            let mut keys: Vec<(u32, u32)> = em.keys().copied().collect();
            keys.sort();
            let mut done: HashMap<u32, f64> = HashMap::new();
            for k in keys {
                let l = &em[&k];
                if l.len() != 2 {
                    continue;
                }
                let f2 = &self.facets[l[1] as usize];
                let (n1, n2) = (self.normals[l[0] as usize], self.normals[l[1] as usize]);
                let th = dot(n1, n2).clamp(-1.0, 1.0).acos();
                if th < min_turn {
                    continue;
                }
                let Some(v) = f2.iter().find(|x| **x != k.0 && **x != k.1) else { continue };
                let a = self.pts[k.0 as usize];
                let rel = dot(sub(self.pts[*v as usize], a), n1);
                let l_edge = dist(a, self.pts[k.1 as usize]);
                if rel > 1e-9 * l_edge.max(1e-300) {
                    let mu = (std::f64::consts::PI / (std::f64::consts::PI + th)).min(1.0);
                    for n in [k.0, k.1] {
                        let e = done.entry(n).or_insert(1.0);
                        *e = e.min(mu);
                    }
                }
            }
            let mut ids: Vec<u32> = done.keys().copied().collect();
            ids.sort();
            for n in ids {
                out.push((self.pts[n as usize], done[&n]));
            }
        }
        out
    }

    /// Gap size per node: the distance to the nearest facet in front of the node against its
    /// outward normal that faces it, up to `max_gap` (infinite if none).
    pub fn gaps(&self, max_gap: f64) -> Vec<f64> {
        let inc = self.facets_of_nodes();
        // node normals: mean of the facet normals
        let nn: Vec<V3> = inc
            .iter()
            .map(|fl| {
                let mut s = [0.0; 3];
                for f in fl {
                    let n = self.normals[*f as usize];
                    s = [s[0] + n[0], s[1] + n[1], s[2] + n[2]];
                }
                unit(s)
            })
            .collect();
        // bounding volume hierarchy of the facets
        let boxes: Vec<(V3, V3, f64)> = self
            .facets
            .iter()
            .map(|f| {
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for n in f {
                    let p = self.pts[*n as usize];
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                (lo, hi, 0.0)
            })
            .collect();
        let bvh = SizeBvh::build(&boxes);
        let used: Vec<bool> = inc.iter().map(|l| !l.is_empty()).collect();
        (0..self.pts.len())
            .into_par_iter()
            .map(|i| {
                if !used[i] {
                    return f64::INFINITY;
                }
                let x = self.pts[i];
                let n = nn[i];
                let mut best = f64::INFINITY;
                let mut lim = max_gap;
                bvh.query_within(x, &mut lim, |fi, lim| {
                    let f = &self.facets[fi];
                    if f.iter().any(|v| *v as usize == i) {
                        return;
                    }
                    let q = if f.len() == 3 {
                        closest_on_tri(x, self.pts[f[0] as usize], self.pts[f[1] as usize], self.pts[f[2] as usize])
                    } else {
                        let (a, b) = (self.pts[f[0] as usize], self.pts[f[1] as usize]);
                        let ab = sub(b, a);
                        let t = (dot(sub(x, a), ab) / dot(ab, ab).max(1e-300)).clamp(0.0, 1.0);
                        [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]]
                    };
                    let d = dist(x, q);
                    if d < 1e-12 || d >= best || d > max_gap {
                        return;
                    }
                    let dir = unit(sub(q, x));
                    // the facet lies inside the material side of the node (against the outward
                    // normal) and faces the node
                    if dot(dir, n) < -0.5 && dot(self.normals[fi], n) < -0.2 {
                        best = d;
                        *lim = d.min(max_gap);
                    }
                });
                best
            })
            .collect()
    }
}

/// A singularity source of the size field: size `max(h_tip, h_max (r/L)^β)` around `p`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Singular {
    pub p: V3,
    pub beta: f64,
    pub h_tip: f64,
}

/// Target element size as a function of position.
#[derive(Clone, Debug)]
pub struct SizeField {
    pub h_max: f64,
    pub growth: f64,
    /// length over which singularity sources grow to `h_max`
    pub l_ref: f64,
    pts: Vec<V3>,
    hs: Vec<f64>,
    sing: Vec<Singular>,
    faces: Vec<(Vec<[V3; 3]>, f64)>,
    pt_bvh: Option<SizeBvh>,
    face_tris: Vec<([V3; 3], f64)>,
    face_bvh: Option<SizeBvh>,
}

impl SizeField {
    pub fn new(h_max: f64, growth: f64) -> SizeField {
        SizeField {
            h_max,
            growth: growth.max(1.0001),
            l_ref: 1.0,
            pts: vec![],
            hs: vec![],
            sing: vec![],
            faces: vec![],
            pt_bvh: None,
            face_tris: vec![],
            face_bvh: None,
        }
    }
    /// Adds a point source: size `h` at `p`, growing with the growth rate away from it.
    pub fn add_point(&mut self, p: V3, h: f64) {
        if h < self.h_max {
            self.pts.push(p);
            self.hs.push(h.max(1e-12));
            self.pt_bvh = None;
        }
    }
    pub fn add_singular(&mut self, s: Singular) {
        self.sing.push(s);
    }
    /// Adds a face source: size `h` on the triangles `tris`, growing with the growth rate away from them.
    pub fn add_face(&mut self, tris: Vec<[V3; 3]>, h: f64) {
        if h < self.h_max && !tris.is_empty() {
            self.faces.push((tris, h.max(1e-12)));
            self.face_bvh = None;
        }
    }
    /// Builds spatial BVH acceleration structures for exact `eval` queries on large source sets.
    pub fn build_accel(&mut self) {
        if self.pts.len() >= 32 {
            let items: Vec<(V3, V3, f64)> =
                self.pts.iter().zip(&self.hs).map(|(&p, &h)| (p, p, h)).collect();
            self.pt_bvh = Some(SizeBvh::build(&items));
        } else {
            self.pt_bvh = None;
        }
        let n_tris: usize = self.faces.iter().map(|(t, _)| t.len()).sum();
        if n_tris >= 32 {
            let mut tris = Vec::with_capacity(n_tris);
            let mut boxes = Vec::with_capacity(n_tris);
            for (list, hs) in &self.faces {
                for &t in list {
                    let mut lo = [f64::INFINITY; 3];
                    let mut hi = [f64::NEG_INFINITY; 3];
                    for p in &t {
                        for k in 0..3 {
                            lo[k] = lo[k].min(p[k]);
                            hi[k] = hi[k].max(p[k]);
                        }
                    }
                    tris.push((t, *hs));
                    boxes.push((lo, hi, *hs));
                }
            }
            self.face_bvh = Some(SizeBvh::build(&boxes));
            self.face_tris = tris;
        } else {
            self.face_tris.clear();
            self.face_bvh = None;
        }
    }
    pub fn n_sources(&self) -> usize {
        self.pts.len() + self.sing.len() + self.faces.len()
    }
    /// Target size at `x`.
    pub fn eval(&self, x: V3) -> f64 {
        let g = self.growth - 1.0;
        let mut h = self.h_max;
        if let Some(bvh) = &self.pt_bvh {
            bvh.query_size(x, g, &mut h, |i, best| {
                let v = self.hs[i] + g * dist(x, self.pts[i]);
                if v < *best {
                    *best = v;
                }
            });
        } else {
            for (p, hs) in self.pts.iter().zip(&self.hs) {
                let v = hs + g * dist(x, *p);
                if v < h {
                    h = v;
                }
            }
        }
        if let Some(bvh) = &self.face_bvh {
            bvh.query_size(x, g, &mut h, |i, best| {
                let (t, hs) = &self.face_tris[i];
                if *hs < *best {
                    let v = hs + g * dist(x, closest_on_tri(x, t[0], t[1], t[2]));
                    if v < *best {
                        *best = v;
                    }
                }
            });
        } else {
            for (tris, hs) in &self.faces {
                for t in tris {
                    if *hs < h {
                        h = h.min(hs + g * dist(x, closest_on_tri(x, t[0], t[1], t[2])));
                    }
                }
            }
        }
        for s in &self.sing {
            let r = dist(x, s.p) / self.l_ref.max(1e-300);
            let v = (self.h_max * r.powf(s.beta)).max(s.h_tip);
            if v < h {
                h = v;
            }
        }
        h
    }
}

/// A face of a geometry on which the mesh is finer than elsewhere.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceSize {
    /// the face
    pub face: crate::geom::GeomSelector,
    /// element size on the face [m]
    pub size: f64,
    /// triangles of the face in the mesh that is refined (filled in while meshing)
    #[serde(skip)]
    pub tris: Vec<[V3; 3]>,
}

/// Parameters of a size field built from a mesh boundary (serialized in the mesh settings).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SizingSpec {
    /// largest size [m]; 0 takes the element size of the mesh
    #[serde(default)]
    pub h_max: f64,
    /// smallest size [m]; 0: `h_max / 64`
    #[serde(default)]
    pub h_min: f64,
    /// growth rate away from small-size sources
    #[serde(default = "default_growth")]
    pub growth: f64,
    /// curvature: one element per this normal angle [deg]; 0 switches it off
    #[serde(default)]
    pub curvature_angle_deg: f64,
    /// turns above this angle [deg] are sharp features, not curvature
    #[serde(default = "default_crease")]
    pub crease_deg: f64,
    /// proximity: this many elements across a gap between opposing faces; 0 switches it off
    #[serde(default)]
    pub proximity_cells: f64,
    /// grade towards re-entrant corners / edges by the exponent of their singularity
    #[serde(default)]
    pub singular_corners: bool,
    /// size at the singular corner [m]; 0: `h_max / 32`
    #[serde(default)]
    pub singular_h_tip: f64,
    /// refinement sweeps of the bisection towards the field (each halves the edges at most once)
    #[serde(default = "default_passes")]
    pub max_passes: u32,
    /// faces with a size of their own
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub faces: Vec<FaceSize>,
}

fn default_growth() -> f64 {
    1.3
}
fn default_crease() -> f64 {
    60.0
}
fn default_passes() -> u32 {
    8
}

impl SizingSpec {
    /// Finer elements at curved surfaces and in narrow gaps.
    pub fn automatic() -> Self {
        SizingSpec { curvature_angle_deg: 15.0, proximity_cells: 2.0, ..SizingSpec::default() }
    }

    /// Whether anything but the sizes of single faces is set.
    pub fn is_field(&self) -> bool {
        *self != SizingSpec { faces: self.faces.clone(), ..SizingSpec::default() }
    }
}

impl Default for SizingSpec {
    fn default() -> Self {
        SizingSpec {
            h_max: 0.0,
            h_min: 0.0,
            growth: default_growth(),
            curvature_angle_deg: 0.0,
            crease_deg: default_crease(),
            proximity_cells: 0.0,
            singular_corners: false,
            singular_h_tip: 0.0,
            max_passes: default_passes(),
            faces: vec![],
        }
    }
}

/// Builds the size field of a mesh boundary. `h_default` is used where the spec has no `h_max`.
pub fn build_size_field(bg: &BoundaryGeom, spec: &SizingSpec, h_default: f64) -> SizeField {
    let h_max = if spec.h_max > 0.0 { spec.h_max } else { h_default };
    let h_min = if spec.h_min > 0.0 { spec.h_min } else { h_max / 64.0 };
    let mut f = SizeField::new(h_max, spec.growth);
    // length scale of the domain (for the singular grading)
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for f_ in &bg.facets {
        for n in f_ {
            let p = bg.pts[*n as usize];
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    if lo[0].is_finite() {
        f.l_ref = dist(lo, hi).max(1e-12);
    }
    for fs in &spec.faces {
        // the size of a face may be below the smallest size that curvature and gaps ask for
        f.add_face(fs.tris.clone(), if fs.size > 0.0 { fs.size } else { 0.25 * h_max });
    }
    if spec.curvature_angle_deg > 0.0 {
        let dth = spec.curvature_angle_deg.to_radians();
        let radii = bg.curvature_radii(spec.crease_deg);
        for (i, r) in radii.iter().enumerate() {
            if r.is_finite() {
                f.add_point(bg.pts[i], (r * dth).clamp(h_min, h_max));
            }
        }
    }
    if spec.proximity_cells > 0.0 {
        let gaps = bg.gaps(spec.proximity_cells * h_max);
        for (i, g) in gaps.iter().enumerate() {
            if g.is_finite() {
                f.add_point(bg.pts[i], (g / spec.proximity_cells).clamp(h_min, h_max));
            }
        }
    }
    if spec.singular_corners {
        let tip = if spec.singular_h_tip > 0.0 { spec.singular_h_tip } else { h_max / 32.0 };
        for (p, mu) in bg.reentrant_corners(20.0) {
            if mu < 0.999 {
                f.add_singular(Singular { p, beta: 1.0 - 0.5 * mu, h_tip: tip.max(h_min) });
            }
        }
    }
    f.build_accel();
    f
}

/// Distributes nodes along a polyline so that the segment lengths follow `size`: the number of
/// segments is `⌈∫ ds / h(x(s))⌉` and the nodes are equally spaced in `∫ ds / h` (ends kept). For
/// a constant size `h` this is `⌈L / h⌉` equal segments.
pub fn resample_curve(pts: &[V3], size: &dyn Fn(V3) -> f64) -> Vec<V3> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    // cumulative arc length and cumulative ∫ ds / h on a fine sampling (trapezoid per sub-step)
    let mut w = vec![0.0];
    let mut seg_pts: Vec<V3> = vec![pts[0]];
    for k in 1..pts.len() {
        let (a, b) = (pts[k - 1], pts[k]);
        let l = dist(a, b);
        let sub_n = 8usize;
        for j in 1..=sub_n {
            let t0 = (j - 1) as f64 / sub_n as f64;
            let t1 = j as f64 / sub_n as f64;
            let p0 = [a[0] + t0 * (b[0] - a[0]), a[1] + t0 * (b[1] - a[1]), a[2] + t0 * (b[2] - a[2])];
            let p1 = [a[0] + t1 * (b[0] - a[0]), a[1] + t1 * (b[1] - a[1]), a[2] + t1 * (b[2] - a[2])];
            let dl = l / sub_n as f64;
            let inv = 0.5 * (1.0 / size(p0).max(1e-300) + 1.0 / size(p1).max(1e-300));
            w.push(w.last().unwrap() + dl * inv);
            seg_pts.push(p1);
        }
    }
    let total = *w.last().unwrap();
    let n = ((total * (1.0 - 1e-9)).ceil() as usize).max(1);
    let mut out = vec![pts[0]];
    let mut k = 1usize;
    for i in 1..n {
        let target = total * i as f64 / n as f64;
        while k < w.len() - 1 && w[k] < target {
            k += 1;
        }
        let (w0, w1) = (w[k - 1], w[k]);
        let t = if w1 > w0 { (target - w0) / (w1 - w0) } else { 0.0 };
        let (p0, p1) = (seg_pts[k - 1], seg_pts[k]);
        out.push([p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), p0[2] + t * (p1[2] - p0[2])]);
    }
    out.push(*pts.last().unwrap());
    out
}
