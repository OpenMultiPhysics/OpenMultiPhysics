//! Conforming h-adaptive refinement of triangle and tetrahedron meshes by Rivara longest-edge
//! bisection, error indicators (Zienkiewicz–Zhu and Kelly) with Dörfler marking, refinement towards a
//! size field, and a P1 reference solver for adaptive studies.
//!
//! **Bisection.** To refine an element its longest edge is bisected at the midpoint, together with
//! *every* element that shares the edge, which keeps the mesh conforming (no hanging nodes). If
//! an element sharing the edge has a longer edge of its own, that edge is bisected first
//! (longest-edge propagation path); edges are compared by length and, for ties, by node numbers,
//! so the order is strict and the propagation terminates. In 2D the smallest angle of the refined
//! mesh is at least half the smallest angle of the initial mesh (Rosenberg–Stenger); the tetrahedron
//! version (Rivara / Plaza) terminates and keeps the quality of the initial mesh in practice, but has
//! no such proven bound.
//!
//! **Indicators** (P1 solution `u`, constant element gradient `g_K`):
//!
//! * ZZ: nodal gradients `G_i = Σ_K |K| g_K / Σ_K |K|` (area-weighted patch average), element
//!   indicator `η_K² = ∫_K |G_h − g_K|²` with the exact integral of the quadratic over the simplex
//!   `|K| / ((d+1)(d+2)) (Σ_i |δ_i|² + |Σ_i δ_i|²)`, `δ_i = G_i − g_K`.
//! * Kelly: `η_K² = ½ Σ_{F ⊂ ∂K, interior} h_F |F| [[∂_n u]]²` with the jump of the normal derivative
//!   of the neighbours' gradients across the face `F`.
//!
//! Dörfler (bulk) marking takes the elements of largest indicator whose squares sum to at least
//! `θ Σ η²`.

use super::geom::{V3, add, closest_on_tri, cross, dist, dot, norm, scale, sub, unit};
use super::{CadFaceId, ElemShape, Mesh, tet_volume};
use std::collections::HashMap;

/// Smooth curved-surface edge-midpoint projector (Vlachos et al. 2001 cubic PN-triangles on smooth
/// patches, 1D cubic Hermite interpolation on sharp crease chains, and pinned corners).
///
/// Built from an initial triangle surface mesh and crease angle `[deg]`. On planar faces the
/// projected midpoint equals the straight chord midpoint identically; on cylinders, cones and
/// spheres it recovers the true radius to fourth order `O(h⁴)` while keeping sharp rims crisp.
#[derive(Clone, Debug)]
pub struct SurfaceProjector {
    cos_crease: f64,
    /// Per-vertex smooth normal fans (1: smooth interior, 2: crease edge, ≥3: corner).
    fans: Vec<Vec<V3>>,
    /// Per-edge smooth normal pair or crease flag, keyed by sorted vertex pair.
    edges: HashMap<(u32, u32), EdgeKind>,
    /// Per-vertex oriented unit tangent along a smooth crease chain (`None` at corners / smooth).
    crease_tangent: Vec<Option<V3>>,
}

#[derive(Clone, Copy, Debug)]
enum EdgeKind {
    Smooth(V3),
    Crease,
}

impl SurfaceProjector {
    /// Builds a surface projector from triangle connectivity and vertex positions.
    /// Edges whose dihedral angle exceeds `crease_deg` (or non-manifold edges) are treated as
    /// sharp creases; vertices at branching junctions or sharp crease turns are pinned as corners.
    pub fn from_tris(verts: &[V3], tris: &[[u32; 3]], crease_deg: f64) -> Self {
        let nv = verts.len();
        let cos_crease = crease_deg.clamp(1.0, 179.0).to_radians().cos();
        let mut fnrm = Vec::with_capacity(tris.len());
        let mut farea = Vec::with_capacity(tris.len());
        let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        let mut v_tris: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for (ti, t) in tris.iter().enumerate() {
            let c = cross(
                sub(verts[t[1] as usize], verts[t[0] as usize]),
                sub(verts[t[2] as usize], verts[t[0] as usize]),
            );
            let l = norm(c);
            if l > 1e-300 {
                farea.push(0.5 * l);
                fnrm.push(scale(c, 1.0 / l));
            } else {
                farea.push(0.0);
                fnrm.push([0.0; 3]);
            }
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                edge_tris.entry(ek(a, b)).or_default().push(ti);
                v_tris[a as usize].push(ti);
            }
        }
        let mut edges: HashMap<(u32, u32), EdgeKind> = HashMap::with_capacity(edge_tris.len());
        let mut crease_nbrs: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for (&(a, b), list) in &edge_tris {
            if list.len() == 2 && farea[list[0]] > 0.0 && farea[list[1]] > 0.0 {
                let d = dot(fnrm[list[0]], fnrm[list[1]]);
                if d >= cos_crease {
                    let avg = unit(add(fnrm[list[0]], fnrm[list[1]]));
                    edges.insert((a, b), EdgeKind::Smooth(avg));
                    continue;
                }
            }
            edges.insert((a, b), EdgeKind::Crease);
            crease_nbrs[a as usize].push(b);
            crease_nbrs[b as usize].push(a);
        }
        // Group incident triangles at each vertex into smooth normal fans separated by creases.
        let mut fans: Vec<Vec<V3>> = vec![Vec::new(); nv];
        for v in 0..nv {
            let inc = &v_tris[v];
            if inc.is_empty() {
                continue;
            }
            let mut visited = vec![false; inc.len()];
            for start in 0..inc.len() {
                if visited[start] || farea[inc[start]] <= 0.0 {
                    continue;
                }
                let mut stack = vec![start];
                visited[start] = true;
                let mut nsum = [0.0; 3];
                while let Some(loc) = stack.pop() {
                    let ti = inc[loc];
                    nsum = add(nsum, scale(fnrm[ti], farea[ti]));
                    let t = tris[ti];
                    for k in 0..3 {
                        let (a, b) = (t[k], t[(k + 1) % 3]);
                        if a as usize != v && b as usize != v {
                            continue;
                        }
                        if !matches!(edges.get(&ek(a, b)), Some(EdgeKind::Smooth(_))) {
                            continue;
                        }
                        for &nti in &edge_tris[&ek(a, b)] {
                            if nti != ti
                                && let Some(nloc) = inc.iter().position(|&x| x == nti)
                                && !visited[nloc]
                                && farea[nti] > 0.0
                            {
                                visited[nloc] = true;
                                stack.push(nloc);
                            }
                        }
                    }
                }
                if norm(nsum) > 1e-300 {
                    fans[v].push(unit(nsum));
                }
            }
        }
        // Smooth crease tangents only at valence-2 crease vertices with turn <= crease_deg.
        let mut crease_tangent = vec![None; nv];
        for v in 0..nv {
            let nbrs = &mut crease_nbrs[v];
            nbrs.sort_unstable();
            nbrs.dedup();
            if nbrs.len() != 2 {
                continue;
            }
            let d0 = sub(verts[v], verts[nbrs[0] as usize]);
            let d1 = sub(verts[nbrs[1] as usize], verts[v]);
            let (l0, l1) = (norm(d0), norm(d1));
            if l0 <= 1e-300 || l1 <= 1e-300 {
                continue;
            }
            let u0 = scale(d0, 1.0 / l0);
            let u1 = scale(d1, 1.0 / l1);
            if dot(u0, u1) >= cos_crease {
                let t = add(u0, u1);
                if norm(t) > 1e-12 {
                    crease_tangent[v] = Some(unit(t));
                }
            }
        }
        Self { cos_crease, fans, edges, crease_tangent }
    }

    /// Computes a smooth curved midpoint on edge `(a, b)` and registers the new vertex `m` so
    /// subsequent refinement passes keep smooth normals and crease tangents.
    pub fn split_midpoint(&mut self, a: u32, b: u32, pa: V3, pb: V3) -> Option<V3> {
        let key = ek(a, b);
        let kind = *self.edges.get(&key)?;
        let d = sub(pb, pa);
        let l = norm(d);
        if l <= 1e-300 {
            return None;
        }
        let chord = scale(add(pa, pb), 0.5);
        let u = scale(d, 1.0 / l);
        let orient_pos = |t: V3| if dot(t, u) >= 0.0 { t } else { scale(t, -1.0) };
        let (mid, new_fans, new_tan) = match kind {
            EdgeKind::Crease => {
                let ta = self.crease_tangent.get(a as usize).copied().flatten().map(orient_pos);
                let tb = self.crease_tangent.get(b as usize).copied().flatten().map(orient_pos);
                let (m, tm) = match (ta, tb) {
                    (Some(ta), Some(tb)) if dot(ta, tb) >= self.cos_crease => {
                        // Cubic Hermite midpoint (exact O(h^4) on circular rims, zero on lines).
                        let m = add(chord, scale(sub(ta, tb), 0.125 * l));
                        let deriv = sub(scale(u, 1.5), scale(add(ta, tb), 0.25));
                        let tm = (norm(deriv) > 1e-12).then(|| unit(deriv));
                        (m, tm)
                    }
                    (Some(ta), None) => {
                        // One-sided quadratic arc shift away from a pinned corner.
                        let perp = sub(ta, scale(u, dot(ta, u)));
                        let m = add(chord, scale(perp, 0.25 * l));
                        (m, (norm(u) > 1e-12).then_some(u))
                    }
                    (None, Some(tb)) => {
                        let perp = sub(tb, scale(u, dot(tb, u)));
                        let m = sub(chord, scale(perp, 0.25 * l));
                        (m, (norm(u) > 1e-12).then_some(u))
                    }
                    _ => (chord, None),
                };
                let mut f = self.fans.get(a as usize).cloned().unwrap_or_default();
                if let Some(fb) = self.fans.get(b as usize) {
                    for &n in fb {
                        if !f.iter().any(|&x| dot(x, n) > 0.999) {
                            f.push(n);
                        }
                    }
                }
                (m, f, tm)
            }
            EdgeKind::Smooth(n_edge) => {
                let pick = |v: u32| -> Option<V3> {
                    self.fans.get(v as usize)?.iter().copied().max_by(|x, y| {
                        dot(*x, n_edge).partial_cmp(&dot(*y, n_edge)).unwrap_or(std::cmp::Ordering::Equal)
                    })
                };
                let (Some(na), Some(nb)) = (pick(a), pick(b)) else {
                    return None;
                };
                if dot(na, nb) < 0.2 {
                    return None;
                }
                // Vlachos et al. (2001) cubic PN-triangle edge midpoint (exact O(h^4) on arcs).
                let shift = sub(scale(nb, dot(d, nb)), scale(na, dot(d, na)));
                let m = add(chord, scale(shift, 0.125));
                let nm = unit(add(na, nb));
                (m, vec![nm], None)
            }
        };
        if dist(mid, chord) > 0.2 * l {
            return None;
        }
        let m_id = self.fans.len() as u32;
        self.fans.push(new_fans);
        self.crease_tangent.push(new_tan);
        match kind {
            EdgeKind::Crease => {
                self.edges.insert(ek(a, m_id), EdgeKind::Crease);
                self.edges.insert(ek(m_id, b), EdgeKind::Crease);
            }
            EdgeKind::Smooth(n_edge) => {
                let nm = self.fans[m_id as usize].first().copied().unwrap_or(n_edge);
                self.edges.insert(ek(a, m_id), EdgeKind::Smooth(nm));
                self.edges.insert(ek(m_id, b), EdgeKind::Smooth(nm));
            }
        }
        Some(mid)
    }

    /// Evaluates the curved midpoint of edge `(a, b)` without mutating the projector state (e.g.
    /// for quadratic `Tet10` / `Tri6` mid-edge node placement).
    pub fn edge_midpoint(&self, a: u32, b: u32, pa: V3, pb: V3) -> Option<V3> {
        let key = ek(a, b);
        let kind = *self.edges.get(&key)?;
        let d = sub(pb, pa);
        let l = norm(d);
        if l <= 1e-300 {
            return None;
        }
        let chord = scale(add(pa, pb), 0.5);
        let u = scale(d, 1.0 / l);
        let orient_pos = |t: V3| if dot(t, u) >= 0.0 { t } else { scale(t, -1.0) };
        let mid = match kind {
            EdgeKind::Crease => {
                let ta = self.crease_tangent.get(a as usize).copied().flatten().map(orient_pos);
                let tb = self.crease_tangent.get(b as usize).copied().flatten().map(orient_pos);
                match (ta, tb) {
                    (Some(ta), Some(tb)) if dot(ta, tb) >= self.cos_crease => add(chord, scale(sub(ta, tb), 0.125 * l)),
                    (Some(ta), None) => add(chord, scale(sub(ta, scale(u, dot(ta, u))), 0.25 * l)),
                    (None, Some(tb)) => sub(chord, scale(sub(tb, scale(u, dot(tb, u))), 0.25 * l)),
                    _ => chord,
                }
            }
            EdgeKind::Smooth(n_edge) => {
                let pick = |v: u32| -> Option<V3> {
                    self.fans.get(v as usize)?.iter().copied().max_by(|x, y| {
                        dot(*x, n_edge).partial_cmp(&dot(*y, n_edge)).unwrap_or(std::cmp::Ordering::Equal)
                    })
                };
                let (Some(na), Some(nb)) = (pick(a), pick(b)) else {
                    return None;
                };
                if dot(na, nb) < 0.2 {
                    return None;
                }
                add(chord, scale(sub(scale(nb, dot(d, nb)), scale(na, dot(d, na))), 0.125))
            }
        };
        (dist(mid, chord) <= 0.2 * l).then_some(mid)
    }

    /// Registers an interior or unprojected midpoint vertex with no surface fan so vertex IDs
    /// remain synchronized with a growing mesh array.
    pub fn push_empty(&mut self) {
        self.fans.push(Vec::new());
        self.crease_tangent.push(None);
    }

    /// Records the triangle connectivity created during a 1→4 shell subdivision step so newly
    /// inserted interior edges across curved triangles inherit smooth normals.
    pub fn register_smooth_edge(&mut self, a: u32, b: u32, n: V3) {
        self.edges.entry(ek(a, b)).or_insert(EdgeKind::Smooth(n));
    }
}

const NONE: u32 = u32::MAX;
const TRI_E: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
const TET_E: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
const TET_F: [[usize; 3]; 4] = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]];

fn ek(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

fn fkey(a: u32, b: u32, c: u32) -> [u32; 3] {
    let mut k = [a, b, c];
    k.sort_unstable();
    k
}

/// Boundary facets (tracked through the refinement) with their surface patch and CAD face.
type BoundaryTags = HashMap<[u32; 3], (u32, Option<CadFaceId>)>;

struct Bisector {
    dim: usize,
    nodes: Vec<V3>,
    elems: Vec<Vec<u32>>,
    alive: Vec<bool>,
    region: Vec<u32>,
    /// shells: CAD face per element
    cad: Vec<Option<CadFaceId>>,
    star: HashMap<(u32, u32), Vec<u32>>,
    bnd: BoundaryTags,
    n_split: usize,
}

impl Bisector {
    fn edges_of(&self, id: u32) -> Vec<(u32, u32)> {
        let e = &self.elems[id as usize];
        if self.dim == 2 {
            TRI_E.iter().map(|(a, b)| ek(e[*a], e[*b])).collect()
        } else {
            TET_E.iter().map(|(a, b)| ek(e[*a], e[*b])).collect()
        }
    }

    fn add(&mut self, nodes: Vec<u32>, region: u32, cad: Option<CadFaceId>, with_cad: bool) -> u32 {
        let id = self.elems.len() as u32;
        self.elems.push(nodes);
        self.alive.push(true);
        self.region.push(region);
        if with_cad {
            self.cad.push(cad);
        }
        for e in self.edges_of(id) {
            self.star.entry(e).or_default().push(id);
        }
        id
    }

    fn kill(&mut self, id: u32) {
        self.alive[id as usize] = false;
        for e in self.edges_of(id) {
            if let Some(l) = self.star.get_mut(&e) {
                l.retain(|x| *x != id);
            }
        }
    }

    /// Is `x` a longer edge than `y` (by length, ties by node numbers: a strict total order)?
    fn longer(&self, x: (u32, u32), y: (u32, u32)) -> bool {
        let lx = dist(self.nodes[x.0 as usize], self.nodes[x.1 as usize]);
        let ly = dist(self.nodes[y.0 as usize], self.nodes[y.1 as usize]);
        if lx != ly { lx > ly } else { x > y }
    }

    fn longest(&self, id: u32) -> (u32, u32) {
        let es = self.edges_of(id);
        let mut best = es[0];
        for e in es.into_iter().skip(1) {
            if self.longer(e, best) {
                best = e;
            }
        }
        best
    }

    /// Bisects the edge `e0` and, first, the longer edges that keep it from being the longest
    /// edge of an element that shares it.
    fn bisect(&mut self, e0: (u32, u32), snap: Option<&dyn Fn(V3) -> Option<V3>>) {
        let mut stack = vec![e0];
        let mut guard = 0usize;
        while let Some(&e) = stack.last() {
            guard += 1;
            if guard > 20_000_000 {
                break;
            }
            let ts: Vec<u32> = self.star.get(&e).cloned().unwrap_or_default();
            if ts.is_empty() {
                stack.pop();
                continue;
            }
            let mut next = None;
            for t in &ts {
                let l = self.longest(*t);
                if l != e {
                    next = Some(l);
                    break;
                }
            }
            if let Some(l) = next {
                stack.push(l);
                continue;
            }
            self.split(e, &ts, snap);
            stack.pop();
        }
    }

    fn split(&mut self, e: (u32, u32), ts: &[u32], snap: Option<&dyn Fn(V3) -> Option<V3>>) {
        let (a, b) = e;
        // boundary edge or face?
        let on_bnd = if self.dim == 2 {
            self.bnd.contains_key(&fkey(a, b, NONE))
        } else {
            ts.iter().any(|t| {
                self.elems[*t as usize]
                    .iter()
                    .filter(|o| **o != a && **o != b)
                    .any(|o| self.bnd.contains_key(&fkey(a, b, *o)))
            })
        };
        let (pa, pb) = (self.nodes[a as usize], self.nodes[b as usize]);
        let mut p = scale(add(pa, pb), 0.5);
        if on_bnd
            && let Some(f) = snap
            && let Some(q) = f(p)
            && dist(p, q) < 0.25 * dist(pa, pb)
        {
            // Accept the snapped midpoint only if every resulting simplex stays positively oriented.
            let ok = ts.iter().all(|&t| {
                let old = &self.elems[t as usize];
                let x = |k: u32| if k == b { q } else { self.nodes[k as usize] };
                let y = |k: u32| if k == a { q } else { self.nodes[k as usize] };
                if self.dim == 2 {
                    let s0 = norm(cross(
                        sub(self.nodes[old[1] as usize], self.nodes[old[0] as usize]),
                        sub(self.nodes[old[2] as usize], self.nodes[old[0] as usize]),
                    ));
                    if s0 <= 1e-300 {
                        return true;
                    }
                    let n0 = cross(
                        sub(self.nodes[old[1] as usize], self.nodes[old[0] as usize]),
                        sub(self.nodes[old[2] as usize], self.nodes[old[0] as usize]),
                    );
                    let nx = cross(sub(x(old[1]), x(old[0])), sub(x(old[2]), x(old[0])));
                    let ny = cross(sub(y(old[1]), y(old[0])), sub(y(old[2]), y(old[0])));
                    dot(nx, n0) > 1e-12 * s0 * s0 && dot(ny, n0) > 1e-12 * s0 * s0
                } else {
                    let v0 = tet_volume(
                        self.nodes[old[0] as usize],
                        self.nodes[old[1] as usize],
                        self.nodes[old[2] as usize],
                        self.nodes[old[3] as usize],
                    );
                    if v0 <= 0.0 {
                        return true;
                    }
                    tet_volume(x(old[0]), x(old[1]), x(old[2]), x(old[3])) > 1e-12 * v0
                        && tet_volume(y(old[0]), y(old[1]), y(old[2]), y(old[3])) > 1e-12 * v0
                }
            });
            if ok {
                p = q;
            }
        }
        let m = self.nodes.len() as u32;
        self.nodes.push(p);
        let with_cad = self.dim == 2 && !self.cad.is_empty();
        if self.dim == 2 {
            if let Some(v) = self.bnd.remove(&fkey(a, b, NONE)) {
                self.bnd.insert(fkey(a, m, NONE), v);
                self.bnd.insert(fkey(m, b, NONE), v);
            }
        }
        for t in ts {
            let old = self.elems[*t as usize].clone();
            let reg = self.region[*t as usize];
            let cad = if with_cad { self.cad[*t as usize] } else { None };
            if self.dim == 3 {
                for o in old.iter().filter(|o| **o != a && **o != b) {
                    if let Some(v) = self.bnd.remove(&fkey(a, b, *o)) {
                        self.bnd.insert(fkey(a, m, *o), v);
                        self.bnd.insert(fkey(m, b, *o), v);
                    }
                }
            }
            let x: Vec<u32> = old.iter().map(|k| if *k == b { m } else { *k }).collect();
            let y: Vec<u32> = old.iter().map(|k| if *k == a { m } else { *k }).collect();
            self.kill(*t);
            self.add(x, reg, cad, with_cad);
            self.add(y, reg, cad, with_cad);
        }
        self.n_split += 1;
    }
}

/// Counts of a refinement.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RefineStats {
    pub n_marked: usize,
    pub n_before: usize,
    pub n_after: usize,
    pub nodes_added: usize,
    /// edges bisected (marked ones and those the conformity needs)
    pub n_bisections: usize,
    pub passes: usize,
}

/// Refines the elements flagged in `marked` (one flag per element) by Rivara longest-edge
/// bisection (see the module description). The mesh must be linear (Tri3 or Tet4) or a quadratic
/// version of them (Tri6, Tet10: refined on the corner nodes, mid nodes re-created without
/// projection, surface patches lost). Boundary midpoints may be moved with `snap` (e.g. onto a
/// curved boundary; moves of more than a quarter of the edge are ignored). Regions, surface patches
/// and CAD faces of the elements and boundary facets are inherited.
pub fn refine_marked(
    mesh: &mut Mesh,
    marked: &[bool],
    snap: Option<&dyn Fn(V3) -> Option<V3>>,
) -> Result<RefineStats, String> {
    let target = mesh.shape;
    let lin = target.linear();
    if lin != ElemShape::Tri3 && lin != ElemShape::Tet4 {
        return Err(format!("longest-edge bisection needs triangles or tetrahedra, not {:?}", target));
    }
    if marked.len() != mesh.elems.len() {
        return Err("one marker per element is needed".into());
    }
    if target != lin {
        for e in mesh.elems.iter_mut() {
            e.truncate(lin.n_nodes());
        }
        mesh.shape = lin;
        mesh.face_patch.clear();
        mesh.cad_face.clear();
        mesh.compact();
        mesh.finalize();
    }
    let dim = if lin == ElemShape::Tri3 { 2 } else { 3 };
    let nc = dim; // corners per boundary facet: 2 or 3
    if mesh.bfaces.is_empty() && !mesh.elems.is_empty() {
        mesh.finalize();
    }
    let keep_patch = mesh.face_patch.len() == mesh.bfaces.len();
    let cad_solid = dim == 3 && mesh.cad_face.len() == mesh.bfaces.len();
    let cad_shell = dim == 2 && mesh.cad_face.len() == mesh.elems.len();
    let mut bnd: BoundaryTags = HashMap::new();
    for (i, f) in mesh.bfaces.iter().enumerate() {
        let k = if dim == 2 { fkey(f.nodes[0], f.nodes[1], NONE) } else { fkey(f.nodes[0], f.nodes[1], f.nodes[2]) };
        let patch = if keep_patch { mesh.face_patch[i] } else { NONE };
        let cad = if cad_solid { mesh.cad_face[i] } else { None };
        bnd.insert(k, (patch, cad));
    }
    let n_before = mesh.elems.len();
    let n_nodes0 = mesh.nodes.len();
    let region =
        if mesh.elem_region.len() == mesh.elems.len() { mesh.elem_region.clone() } else { vec![0; mesh.elems.len()] };
    let mut bs = Bisector {
        dim,
        nodes: mesh.nodes.clone(),
        elems: vec![],
        alive: vec![],
        region: vec![],
        cad: vec![],
        star: HashMap::new(),
        bnd,
        n_split: 0,
    };
    for (i, e) in mesh.elems.iter().enumerate() {
        let cad = if cad_shell { mesh.cad_face[i] } else { None };
        bs.add(e.clone(), region[i], cad, cad_shell);
    }
    let mut n_marked = 0usize;
    for (i, m) in marked.iter().enumerate() {
        if *m {
            n_marked += 1;
            if bs.alive[i] {
                let e = bs.longest(i as u32);
                bs.bisect(e, snap);
            }
        }
    }
    // rebuild the mesh
    let mut elems = vec![];
    let mut reg = vec![];
    let mut cads = vec![];
    for i in 0..bs.elems.len() {
        if bs.alive[i] {
            elems.push(bs.elems[i].clone());
            reg.push(bs.region[i]);
            if cad_shell {
                cads.push(bs.cad[i]);
            }
        }
    }
    mesh.nodes = bs.nodes;
    mesh.elems = elems;
    mesh.elem_region = reg;
    mesh.finalize();
    let key = |f: &super::BFace| {
        if dim == 2 { fkey(f.nodes[0], f.nodes[1], NONE) } else { fkey(f.nodes[0], f.nodes[1], f.nodes[nc - 1]) }
    };
    if keep_patch {
        mesh.face_patch = mesh.bfaces.iter().map(|f| bs.bnd.get(&key(f)).map(|v| v.0).unwrap_or(NONE)).collect();
    }
    if cad_solid {
        mesh.cad_face = mesh.bfaces.iter().map(|f| bs.bnd.get(&key(f)).and_then(|v| v.1)).collect();
    }
    if cad_shell {
        mesh.cad_face = cads;
    }
    let stats = RefineStats {
        n_marked,
        n_before,
        n_after: mesh.elems.len(),
        nodes_added: mesh.nodes.len() - n_nodes0,
        n_bisections: bs.n_split,
        passes: 1,
    };
    if target != lin {
        mesh.to_quadratic(target, &|_| None);
    }
    Ok(stats)
}

/// Longest corner edge of every element.
pub fn longest_edges(mesh: &Mesh) -> Vec<f64> {
    let lin = mesh.shape.linear();
    let pairs: &[(usize, usize)] = match lin {
        ElemShape::Tri3 => &TRI_E,
        ElemShape::Tet4 => &TET_E,
        ElemShape::Quad4 => &[(0, 1), (1, 2), (2, 3), (3, 0)],
        ElemShape::Hex8 => {
            &[(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
        }
        _ => &[(0, 1)],
    };
    mesh.elems
        .iter()
        .map(|e| {
            pairs
                .iter()
                .filter(|(a, b)| *a < e.len() && *b < e.len())
                .map(|(a, b)| dist(mesh.nodes[e[*a] as usize], mesh.nodes[e[*b] as usize]))
                .fold(0.0, f64::max)
        })
        .collect()
}

fn elem_centroid(mesh: &Mesh, e: &[u32]) -> V3 {
    let nc = mesh.shape.n_corners().min(e.len());
    let mut c = [0.0; 3];
    for k in &e[..nc] {
        c = add(c, mesh.nodes[*k as usize]);
    }
    scale(c, 1.0 / nc as f64)
}

/// Bisects until every element's longest edge is at most `ratio` times the size `h(centroid)`, at
/// most `max_passes` sweeps (each sweep marks the offending elements once). Returns the totals.
pub fn refine_to_size(
    mesh: &mut Mesh,
    h: &dyn Fn(V3) -> f64,
    ratio: f64,
    max_passes: usize,
    snap: Option<&dyn Fn(V3) -> Option<V3>>,
) -> Result<RefineStats, String> {
    let mut total = RefineStats { n_before: mesh.elems.len(), ..Default::default() };
    for _ in 0..max_passes {
        let l = longest_edges(mesh);
        let marked: Vec<bool> =
            mesh.elems.iter().zip(&l).map(|(e, l)| *l > ratio * h(elem_centroid(mesh, e))).collect();
        let n = marked.iter().filter(|m| **m).count();
        if n == 0 {
            break;
        }
        let s = refine_marked(mesh, &marked, snap)?;
        total.n_marked += n;
        total.nodes_added += s.nodes_added;
        total.n_bisections += s.n_bisections;
        total.passes += 1;
    }
    total.n_after = mesh.elems.len();
    Ok(total)
}

// ------------------------------------------------------------------ P1 gradients, indicators, marking

/// Gradients of the P1 shape functions (one vector per corner) and the measure (area or volume)
/// of every element of a Tri3 / Tet4 mesh. Triangles in space use the gradient in their plane.
pub fn simplex_grads(mesh: &Mesh) -> Result<(Vec<Vec<V3>>, Vec<f64>), String> {
    let lin = mesh.shape.linear();
    if lin != ElemShape::Tri3 && lin != ElemShape::Tet4 {
        return Err("P1 gradients need triangles or tetrahedra".into());
    }
    let mut grads = Vec::with_capacity(mesh.elems.len());
    let mut meas = Vec::with_capacity(mesh.elems.len());
    for e in &mesh.elems {
        let p = |k: usize| mesh.nodes[e[k] as usize];
        if lin == ElemShape::Tri3 {
            let c = cross(sub(p(1), p(0)), sub(p(2), p(0)));
            let a2 = norm(c);
            if a2 <= 1e-300 {
                grads.push(vec![[0.0; 3]; 3]);
                meas.push(0.0);
                continue;
            }
            let n = scale(c, 1.0 / a2);
            grads.push(vec![
                scale(cross(n, sub(p(2), p(1))), 1.0 / a2),
                scale(cross(n, sub(p(0), p(2))), 1.0 / a2),
                scale(cross(n, sub(p(1), p(0))), 1.0 / a2),
            ]);
            meas.push(0.5 * a2);
        } else {
            let v = tet_volume(p(0), p(1), p(2), p(3));
            if v.abs() <= 1e-300 {
                grads.push(vec![[0.0; 3]; 4]);
                meas.push(0.0);
                continue;
            }
            let g: Vec<V3> = TET_F
                .iter()
                .map(|f| {
                    let s = scale(cross(sub(p(f[1]), p(f[0])), sub(p(f[2]), p(f[0]))), 0.5);
                    scale(s, -1.0 / (3.0 * v))
                })
                .collect();
            grads.push(g);
            meas.push(v);
        }
    }
    Ok((grads, meas))
}

fn element_gradients(mesh: &Mesh, u: &[f64]) -> Result<(Vec<V3>, Vec<Vec<V3>>, Vec<f64>), String> {
    if u.len() != mesh.nodes.len() {
        return Err("one solution value per node is needed".into());
    }
    let (grads, meas) = simplex_grads(mesh)?;
    let g: Vec<V3> = mesh
        .elems
        .iter()
        .zip(&grads)
        .map(|(e, gr)| e.iter().zip(gr).fold([0.0; 3], |acc, (k, gk)| add(acc, scale(*gk, u[*k as usize]))))
        .collect();
    Ok((g, grads, meas))
}

/// Zienkiewicz–Zhu error indicator `η_K` of the P1 field `u` (see the module description).
pub fn zz_indicator(mesh: &Mesh, u: &[f64]) -> Result<Vec<f64>, String> {
    let (g, _, meas) = element_gradients(mesh, u)?;
    let nn = mesh.nodes.len();
    let mut acc = vec![[0.0; 3]; nn];
    let mut w = vec![0.0; nn];
    for (ei, e) in mesh.elems.iter().enumerate() {
        let m = meas[ei].abs();
        for k in e {
            acc[*k as usize] = add(acc[*k as usize], scale(g[ei], m));
            w[*k as usize] += m;
        }
    }
    let rec: Vec<V3> = acc.iter().zip(&w).map(|(a, w)| if *w > 0.0 { scale(*a, 1.0 / *w) } else { [0.0; 3] }).collect();
    let d = if mesh.shape.linear() == ElemShape::Tri3 { 2.0 } else { 3.0 };
    Ok(mesh
        .elems
        .iter()
        .enumerate()
        .map(|(ei, e)| {
            let mut s2 = 0.0;
            let mut sum = [0.0; 3];
            for k in e {
                let dl = sub(rec[*k as usize], g[ei]);
                s2 += dot(dl, dl);
                sum = add(sum, dl);
            }
            (meas[ei].abs() / ((d + 1.0) * (d + 2.0)) * (s2 + dot(sum, sum))).max(0.0).sqrt()
        })
        .collect())
}

/// Kelly (gradient-jump) error indicator `η_K` of the P1 field `u`; faces on the boundary count
/// no jump.
pub fn kelly_indicator(mesh: &Mesh, u: &[f64]) -> Result<Vec<f64>, String> {
    let (g, _, _) = element_gradients(mesh, u)?;
    let lin = mesh.shape.linear();
    let two_d = lin == ElemShape::Tri3;
    let faces: Vec<Vec<usize>> = if two_d {
        TRI_E.iter().map(|(a, b)| vec![*a, *b]).collect()
    } else {
        TET_F.iter().map(|f| f.to_vec()).collect()
    };
    let mut fm: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    let key = |e: &Vec<u32>, f: &Vec<usize>| {
        if two_d { fkey(e[f[0]], e[f[1]], NONE) } else { fkey(e[f[0]], e[f[1]], e[f[2]]) }
    };
    for (ei, e) in mesh.elems.iter().enumerate() {
        for f in &faces {
            fm.entry(key(e, f)).or_default().push(ei as u32);
        }
    }
    let mut eta2 = vec![0.0; mesh.elems.len()];
    for (ei, e) in mesh.elems.iter().enumerate() {
        let c = elem_centroid(mesh, e);
        for f in &faces {
            let l = &fm[&key(e, f)];
            let Some(other) = l.iter().find(|x| **x as usize != ei) else { continue };
            let p: Vec<V3> = f.iter().map(|k| mesh.nodes[e[*k] as usize]).collect();
            let (nrm, area, hf) = if two_d {
                let t = sub(p[1], p[0]);
                let el_n = unit(cross(
                    sub(mesh.nodes[e[1] as usize], mesh.nodes[e[0] as usize]),
                    sub(mesh.nodes[e[2] as usize], mesh.nodes[e[0] as usize]),
                ));
                (unit(cross(t, el_n)), norm(t), norm(t))
            } else {
                let a = scale(cross(sub(p[1], p[0]), sub(p[2], p[0])), 0.5);
                let hf = dist(p[0], p[1]).max(dist(p[1], p[2])).max(dist(p[2], p[0]));
                (unit(a), norm(a), hf)
            };
            // outward orientation from the cell centroid
            let mid = scale(p.iter().fold([0.0; 3], |a, x| add(a, *x)), 1.0 / p.len() as f64);
            let nrm = if dot(nrm, sub(mid, c)) < 0.0 { scale(nrm, -1.0) } else { nrm };
            let jump = dot(sub(g[ei], g[*other as usize]), nrm);
            eta2[ei] += 0.5 * hf * area * jump * jump;
        }
    }
    Ok(eta2.into_iter().map(f64::sqrt).collect())
}

/// Dörfler (bulk) marking: the elements of largest indicator whose squares sum to at least
/// `theta` of the total.
pub fn dorfler_mark(eta: &[f64], theta: f64) -> Vec<bool> {
    let total: f64 = eta.iter().map(|e| e * e).sum();
    let mut order: Vec<usize> = (0..eta.len()).collect();
    order.sort_by(|a, b| eta[*b].partial_cmp(&eta[*a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b)));
    let mut marked = vec![false; eta.len()];
    let mut acc = 0.0;
    for i in order {
        if acc >= theta * total {
            break;
        }
        marked[i] = true;
        acc += eta[i] * eta[i];
    }
    marked
}

/// One adaptive step: ZZ indicator of `u`, Dörfler marking with `theta`, bisection.
pub fn adapt_zz(
    mesh: &mut Mesh,
    u: &[f64],
    theta: f64,
    snap: Option<&dyn Fn(V3) -> Option<V3>>,
) -> Result<RefineStats, String> {
    let eta = zz_indicator(mesh, u)?;
    let marked = dorfler_mark(&eta, theta);
    refine_marked(mesh, &marked, snap)
}

// ------------------------------------------------------------------ conformity check

/// Number of nodes that lie on a facet (face of a tetrahedron, edge of a triangle) with only one
/// adjacent element without being one of its corners: hanging nodes of a non-conforming mesh
/// (0 for a conforming mesh). Quadratic meshes are checked on their corners.
pub fn hanging_nodes(mesh: &Mesh) -> usize {
    let lin = mesh.shape.linear();
    let two_d = lin == ElemShape::Tri3 || lin == ElemShape::Quad4;
    let (faces, nc): (Vec<Vec<usize>>, usize) = match lin {
        ElemShape::Tri3 => (TRI_E.iter().map(|(a, b)| vec![*a, *b]).collect(), 3),
        ElemShape::Quad4 => ([(0usize, 1usize), (1, 2), (2, 3), (3, 0)].iter().map(|(a, b)| vec![*a, *b]).collect(), 4),
        ElemShape::Tet4 => (TET_F.iter().map(|f| f.to_vec()).collect(), 4),
        _ => return 0,
    };
    let mut count: HashMap<Vec<u32>, usize> = HashMap::new();
    for e in &mesh.elems {
        for f in &faces {
            let mut k: Vec<u32> = f.iter().map(|i| e[*i]).collect();
            k.sort_unstable();
            *count.entry(k).or_insert(0) += 1;
        }
    }
    let _ = nc;
    let free: Vec<Vec<u32>> = count.into_iter().filter(|(_, c)| *c == 1).map(|(k, _)| k).collect();
    // candidate nodes: those on some single-element facet
    let mut cand = vec![false; mesh.nodes.len()];
    for f in &free {
        for n in f {
            cand[*n as usize] = true;
        }
    }
    let mut bad = vec![false; mesh.nodes.len()];
    if !two_d {
        let ftris: Vec<[u32; 3]> = free.iter().map(|f| [f[0], f[1], f[2]]).collect();
        let diag = {
            let bb = mesh.bbox();
            norm(sub(bb.hi, bb.lo)).max(1e-300)
        };
        let bvh = super::geom::Bvh::build(&mesh.nodes, &ftris, (0..ftris.len() as u32).collect(), diag);
        let fsize: Vec<f64> = ftris
            .iter()
            .map(|f| {
                let (p0, p1, p2) = (mesh.nodes[f[0] as usize], mesh.nodes[f[1] as usize], mesh.nodes[f[2] as usize]);
                dist(p0, p1).max(dist(p1, p2)).max(dist(p2, p0))
            })
            .collect();
        let max_tol = 1e-9 * fsize.iter().copied().fold(0.0f64, f64::max).max(1e-300);
        for (i, &x) in mesh.nodes.iter().enumerate() {
            if !cand[i] {
                continue;
            }
            let iu = i as u32;
            let mut hit = false;
            bvh.near(&mesh.nodes, &ftris, x, max_tol, &mut |fi| {
                if hit {
                    return;
                }
                let f = ftris[fi];
                if f.contains(&iu) {
                    return;
                }
                let tol = 1e-9 * fsize[fi].max(1e-300);
                let d = dist(x, closest_on_tri(x, mesh.nodes[f[0] as usize], mesh.nodes[f[1] as usize], mesh.nodes[f[2] as usize]));
                if d <= tol {
                    hit = true;
                }
            });
            if hit {
                bad[i] = true;
            }
        }
    } else {
        for f in &free {
            let p0 = mesh.nodes[f[0] as usize];
            let p1 = mesh.nodes[f[1] as usize];
            let size = dist(p0, p1);
            let tol = 1e-9 * size.max(1e-300);
            let (mut lo, mut hi) = ([0.0; 3], [0.0; 3]);
            for k in 0..3 {
                lo[k] = p0[k].min(p1[k]) - tol;
                hi[k] = p0[k].max(p1[k]) + tol;
            }
            let ab = sub(p1, p0);
            let ab2 = dot(ab, ab).max(1e-300);
            for (i, x) in mesh.nodes.iter().enumerate() {
                if !cand[i] || f.contains(&(i as u32)) {
                    continue;
                }
                if x[0] < lo[0] || x[0] > hi[0] || x[1] < lo[1] || x[1] > hi[1] || x[2] < lo[2] || x[2] > hi[2] {
                    continue;
                }
                let t = (dot(sub(*x, p0), ab) / ab2).clamp(0.0, 1.0);
                if dist(*x, add(p0, scale(ab, t))) <= tol {
                    bad[i] = true;
                }
            }
        }
    }
    bad.iter().filter(|b| **b).count()
}

// ------------------------------------------------------------------ P1 reference solver

/// Solves `−Δu = f` on a Tri3 / Tet4 mesh with P1 elements by Jacobi-preconditioned conjugate
/// gradients. `fixed(x)` gives the Dirichlet value at boundary nodes (`None`: natural boundary
/// condition). `source(x)` is evaluated at the element centroids. Returns the nodal values.
pub fn p1_poisson(
    mesh: &Mesh,
    source: &dyn Fn(V3) -> f64,
    fixed: &dyn Fn(V3) -> Option<f64>,
) -> Result<Vec<f64>, String> {
    let (grads, meas) = simplex_grads(mesh)?;
    let nn = mesh.nodes.len();
    let nl = mesh.shape.linear().n_nodes();
    let mut u = vec![0.0; nn];
    let mut is_fixed = vec![false; nn];
    for i in 0..nn {
        if mesh.boundary.get(i).copied().unwrap_or(false)
            && let Some(g) = fixed(mesh.nodes[i])
        {
            u[i] = g;
            is_fixed[i] = true;
        }
    }
    let mut b = vec![0.0; nn];
    for (ei, e) in mesh.elems.iter().enumerate() {
        let f = source(elem_centroid(mesh, e)) * meas[ei].abs() / nl as f64;
        for k in e {
            b[*k as usize] += f;
        }
    }
    let apply = |x: &[f64], y: &mut Vec<f64>| {
        for v in y.iter_mut() {
            *v = 0.0;
        }
        for (ei, e) in mesh.elems.iter().enumerate() {
            let m = meas[ei].abs();
            for i in 0..nl {
                let mut s = 0.0;
                for j in 0..nl {
                    s += dot(grads[ei][i], grads[ei][j]) * x[e[j] as usize];
                }
                y[e[i] as usize] += m * s;
            }
        }
    };
    let mut diag = vec![0.0; nn];
    for (ei, e) in mesh.elems.iter().enumerate() {
        for i in 0..nl {
            diag[e[i] as usize] += meas[ei].abs() * dot(grads[ei][i], grads[ei][i]);
        }
    }
    let mut au = vec![0.0; nn];
    apply(&u, &mut au);
    let mut r: Vec<f64> = (0..nn).map(|i| if is_fixed[i] { 0.0 } else { b[i] - au[i] }).collect();
    let z0: Vec<f64> = (0..nn).map(|i| if is_fixed[i] || diag[i] <= 0.0 { 0.0 } else { r[i] / diag[i] }).collect();
    let mut p = z0.clone();
    let mut rz: f64 = r.iter().zip(&z0).map(|(a, b)| a * b).sum();
    let r0 = r.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-300);
    let mut ap = vec![0.0; nn];
    let mut du = vec![0.0; nn];
    for _ in 0..(20 * nn).max(200) {
        apply(&p, &mut ap);
        for i in 0..nn {
            if is_fixed[i] {
                ap[i] = 0.0;
            }
        }
        let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
        if pap.abs() <= 1e-300 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..nn {
            du[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if r.iter().map(|x| x * x).sum::<f64>().sqrt() <= 1e-12 * r0 {
            break;
        }
        let z: Vec<f64> = (0..nn).map(|i| if is_fixed[i] || diag[i] <= 0.0 { 0.0 } else { r[i] / diag[i] }).collect();
        let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..nn {
            p[i] = z[i] + beta * p[i];
        }
    }
    for i in 0..nn {
        u[i] += du[i];
    }
    Ok(u)
}
