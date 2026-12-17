//! Selection of connection-area nodes by surface topology: tangent chains and CAD faces.
//!
//! * [`Selector::Tangent`]: the surface facets reachable from the facet nearest to a seed point
//!   across shared edges, as long as the normals of two neighbouring facets differ by less than
//!   `angle` (flood fill on the facet adjacency). Solids use the boundary facets (`bfaces`),
//!   shells their elements. The test compares each facet with its neighbour, not with the seed, so
//!   a chain follows a smooth, curved surface (a fillet, a cylinder) and stops at a crease.
//! * [`Selector::TangentEdge`]: the same for edges: the chain of mesh edges from the edge nearest
//!   to the seed, continued at every end node with the edge that turns by the smallest angle, as
//!   long as it turns by less than `angle`. Line parts use their elements, shells their outline,
//!   solids their crease edges (surface edges whose two facets meet at more than `crease`) and
//!   the boundary edges of an open surface.
//! * [`Selector::CadFace`]: all facets that lie on one surface patch of an imported solid: a B-rep
//!   face of a STEP / IGES / BREP file, a group of an OBJ / STL file, or a smooth region of other
//!   STL / OBJ files (see [`patch`](super::patch)).
//!
//! All three store a seed point or a patch number, never node numbers, so a selection survives
//! remeshing: the chain is evaluated again on the new mesh. A patch is known per triangle of the
//! import (`TriSurface::face_of`); each facet of the mesh takes the patch of the imported triangle
//! nearest to its centre (`tag_cad_faces`), if the centre lies within 0.75 element sizes of the
//! imported surface. Facets on surfaces created by other primitives (subtracted holes, ...) carry
//! no patch. The patch numbers belong to the import, not to the mesh, so they do not change with
//! the element size, the element type or the position of the part.

use super::cache::KeyedOnce;
use super::geom::{self, V3, add, cross, dist, dot, scale, sub};
use super::patch::PatchInfo;
use super::{Area, BFace, FePart, Mesh, PartDim, Selector, Shape};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, OnceLock};

/// Default maximum angle (deg) between neighbouring facets (or edges) of a tangent chain.
pub const DEFAULT_TANGENT_ANGLE: f64 = 20.0;
/// Default dihedral angle (deg) above which an edge between two facets counts as a crease.
pub const DEFAULT_CREASE_ANGLE: f64 = 30.0;

/// Fraction of the area of an imported patch that a brush, box or sphere must cover for the whole
/// patch to be selected.
pub const WHOLE_PATCH_COVER: f64 = 0.85;

/// `Mesh::face_patch` values from this one up are patches of an imported surface (below: patches
/// of CSG primitives); see [`import_patch_code`].
pub const IMPORT_PATCH_BASE: u32 = 0x8000_0000;

/// One surface patch of an imported shape: the index of the `SurfaceMesh` / `ShellMesh` feature in
/// the part and the patch number of the import (for a CAD file the B-rep face, numbered in the order
/// OpenCASCADE returns them, `TopExp_Explorer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CadFaceId {
    pub feature: u32,
    pub face: u32,
}

/// `Mesh::face_patch` value of an imported patch (feature < 128, patch number < 2^24); None beyond.
pub fn import_patch_code(id: CadFaceId) -> Option<u32> {
    (id.feature < 128 && id.face < (1 << 24)).then(|| IMPORT_PATCH_BASE | (id.feature << 24) | id.face)
}

/// Result of a topological selection: nodes (all nodes of the picked facets, mid nodes included)
/// and, for solids, the picked boundary facets (indices into `Mesh::bfaces`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Picked {
    pub nodes: Vec<u32>,
    pub facets: Vec<usize>,
}

/// Surface facets of a mesh with their adjacency (solids: boundary facets, shells: elements).
#[derive(Debug, Default)]
pub struct SurfaceGraph {
    /// corner nodes of each facet
    pub corners: Vec<Vec<u32>>,
    /// unit outward normal (zero for a degenerate facet)
    pub normal: Vec<V3>,
    /// facets sharing an edge with each facet
    pub nbr: Vec<Vec<u32>>,
    /// edges (sorted corner pair) and the facets on them, sorted by the pair
    pub edges: Vec<([u32; 2], Vec<u32>)>,
    /// normals are oriented consistently (solid boundary); shell normals are compared as lines
    pub signed: bool,
}

/// Cached surface graph and selection results of a mesh (empty after a clone or `finalize`).
#[derive(Default)]
pub struct SelCache {
    graph: OnceLock<Arc<SurfaceGraph>>,
    /// one slot per selector: a selection is computed once, also when several cases ask at once
    results: KeyedOnce<Arc<Picked>>,
}

impl SelCache {
    /// Approximate heap footprint [bytes] of the cached surface graph (if built).
    pub(crate) fn approx_bytes(&self) -> usize {
        let mut bytes = 0usize;
        if let Some(g) = self.graph.get() {
            bytes += std::mem::size_of::<SurfaceGraph>();
            bytes += g.corners.capacity() * std::mem::size_of::<Vec<u32>>();
            bytes += g.corners.iter().map(|c| c.capacity() * std::mem::size_of::<u32>()).sum::<usize>();
            bytes += g.normal.capacity() * std::mem::size_of::<V3>();
            bytes += g.nbr.capacity() * std::mem::size_of::<Vec<u32>>();
            bytes += g.nbr.iter().map(|n| n.capacity() * std::mem::size_of::<u32>()).sum::<usize>();
            bytes += g.edges.capacity() * std::mem::size_of::<([u32; 2], Vec<u32>)>();
            bytes += g.edges.iter().map(|(_, v)| v.capacity() * std::mem::size_of::<u32>()).sum::<usize>();
        }
        bytes
    }
}

impl Clone for SelCache {
    fn clone(&self) -> Self {
        SelCache::default()
    }
}

impl fmt::Debug for SelCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SelCache")
    }
}

fn normalized(a: V3) -> V3 {
    let l = geom::norm(a);
    if l < 1e-300 { [0.0; 3] } else { scale(a, 1.0 / l) }
}

fn cos_of(deg: f64) -> f64 {
    deg.clamp(0.0, 180.0).to_radians().cos()
}

/// Squared distance of `x` from the segment `a`–`b`.
fn seg_dist(x: V3, a: V3, b: V3) -> f64 {
    let ab = sub(b, a);
    let t = (dot(sub(x, a), ab) / dot(ab, ab).max(1e-300)).clamp(0.0, 1.0);
    dist(x, add(a, scale(ab, t)))
}

impl Mesh {
    /// Surface graph of the mesh (built once): solids, shells; empty for lines.
    pub fn surface_graph(&self) -> Arc<SurfaceGraph> {
        self.cache.graph.get_or_init(|| Arc::new(self.build_graph())).clone()
    }

    fn build_graph(&self) -> SurfaceGraph {
        let mut g = SurfaceGraph::default();
        match self.shape.dim() {
            3 => {
                let nc = self.facet_corners();
                g.signed = true;
                for f in &self.bfaces {
                    g.corners.push(f.nodes[..nc].to_vec());
                    g.normal.push(normalized(self.facet_area(f)));
                }
            }
            2 => {
                let nc = self.shape.n_corners();
                for e in &self.elems {
                    let c: Vec<V3> = e[..nc].iter().map(|k| self.nodes[*k as usize]).collect();
                    let a = if nc == 3 {
                        cross(sub(c[1], c[0]), sub(c[2], c[0]))
                    } else {
                        cross(sub(c[2], c[0]), sub(c[3], c[1]))
                    };
                    g.corners.push(e[..nc].to_vec());
                    g.normal.push(normalized(a));
                }
            }
            _ => return g,
        }
        let mut by_edge: HashMap<[u32; 2], Vec<u32>> = HashMap::new();
        for (i, c) in g.corners.iter().enumerate() {
            for k in 0..c.len() {
                let (a, b) = (c[k], c[(k + 1) % c.len()]);
                by_edge.entry([a.min(b), a.max(b)]).or_default().push(i as u32);
            }
        }
        g.nbr = vec![vec![]; g.corners.len()];
        for (_, fs) in &by_edge {
            for &i in fs {
                for &j in fs {
                    if i != j {
                        g.nbr[i as usize].push(j);
                    }
                }
            }
        }
        g.edges = by_edge.into_iter().collect();
        g.edges.sort_by_key(|(k, _)| *k);
        g
    }

    /// Nodes of surface facet `i` of the graph (all nodes of the boundary facet or element).
    fn facet_nodes(&self, i: usize) -> &[u32] {
        if self.shape.dim() == 3 { &self.bfaces[i].nodes } else { &self.elems[i] }
    }

    fn graph_facet_dist(&self, g: &SurfaceGraph, i: usize, x: V3) -> f64 {
        if self.shape.dim() == 3 {
            return self.facet_dist(&self.bfaces[i], x);
        }
        let p = |k: usize| self.nodes[g.corners[i][k] as usize];
        let t = |a: usize, b: usize, c: usize| dist(x, geom::closest_on_tri(x, p(a), p(b), p(c)));
        if g.corners[i].len() == 3 { t(0, 1, 2) } else { t(0, 1, 2).min(t(0, 2, 3)) }
    }

    /// The surface facet nearest to `x` (index into `bfaces` for solids, into `elems` for shells).
    pub fn nearest_surface_facet(&self, x: V3) -> Option<usize> {
        let g = self.surface_graph();
        (0..g.corners.len())
            .map(|i| (i, self.graph_facet_dist(&g, i, x)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
    }

    /// CAD face of the surface facet nearest to `x`, if the mesh was made from an imported CAD
    /// shape and that facet lies on one of its faces.
    pub fn cad_face_at(&self, x: V3) -> Option<CadFaceId> {
        if self.cad_face.is_empty() {
            return None;
        }
        self.cad_face.get(self.nearest_surface_facet(x)?).copied().flatten()
    }

    /// Facets reachable from `seed` with neighbouring normals within `angle` degrees.
    fn flood(g: &SurfaceGraph, seed: usize, angle: f64) -> Vec<usize> {
        let c = cos_of(angle) - 1e-12;
        let mut seen = vec![false; g.corners.len()];
        let mut out = vec![];
        let mut stack = vec![seed];
        seen[seed] = true;
        while let Some(i) = stack.pop() {
            out.push(i);
            for &j in &g.nbr[i] {
                let j = j as usize;
                if seen[j] {
                    continue;
                }
                let d = dot(g.normal[i], g.normal[j]);
                let d = if g.signed { d } else { d.abs() };
                let degenerate = dot(g.normal[i], g.normal[i]) < 0.5 || dot(g.normal[j], g.normal[j]) < 0.5;
                if degenerate || d >= c {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        out.sort_unstable();
        out
    }

    fn picked_from_facets(&self, facets: &[usize]) -> Picked {
        let mut mark = vec![false; self.nodes.len()];
        for &i in facets {
            for n in self.facet_nodes(i) {
                mark[*n as usize] = true;
            }
        }
        Picked {
            nodes: mark.iter().enumerate().filter(|(_, v)| **v).map(|(i, _)| i as u32).collect(),
            facets: if self.shape.dim() == 3 { facets.to_vec() } else { vec![] },
        }
    }

    /// Edges `[a, b]` (corner nodes, with the mid nodes of the adjacent facets) of the part that a
    /// [`Selector::TangentEdge`] follows.
    fn edge_set(&self, g: &SurfaceGraph, crease: f64) -> Vec<([u32; 2], Vec<u32>)> {
        let nc = self.facet_corners();
        match self.shape.dim() {
            1 => self.elems.iter().map(|e| ([e[0], e[1]], e[2..].to_vec())).collect(),
            2 => self.bfaces.iter().map(|f: &BFace| ([f.nodes[0], f.nodes[1]], f.nodes[2..].to_vec())).collect(),
            _ => {
                let cc = cos_of(crease);
                let mids = |fs: &[u32]| -> Vec<u32> {
                    fs.iter().flat_map(|i| self.bfaces[*i as usize].nodes[nc..].iter().copied()).collect()
                };
                g.edges
                    .iter()
                    .filter(|(_, fs)| fs.len() != 2 || dot(g.normal[fs[0] as usize], g.normal[fs[1] as usize]) < cc)
                    .map(|(k, fs)| (*k, mids(fs)))
                    .collect()
            }
        }
    }

    /// Distance of `x` from the nearest edge a [`Selector::TangentEdge`] would follow
    /// (`f64::INFINITY` if the mesh has none).
    pub fn edge_distance(&self, x: V3, crease: f64) -> f64 {
        let g = self.surface_graph();
        self.edge_set(&g, crease)
            .iter()
            .map(|(k, _)| seg_dist(x, self.nodes[k[0] as usize], self.nodes[k[1] as usize]))
            .fold(f64::INFINITY, f64::min)
    }

    /// Chain of edges from the edge nearest to `seed`; nodes of the chain (mid nodes included).
    fn edge_chain(&self, seed: V3, angle: f64, crease: f64) -> Picked {
        let g = self.surface_graph();
        let es = self.edge_set(&g, crease);
        let Some((s, _)) = es
            .iter()
            .enumerate()
            .map(|(i, (k, _))| (i, seg_dist(seed, self.nodes[k[0] as usize], self.nodes[k[1] as usize])))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        else {
            return Picked::default();
        };
        let mut at: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, (k, _)) in es.iter().enumerate() {
            at.entry(k[0]).or_default().push(i);
            at.entry(k[1]).or_default().push(i);
        }
        let c = cos_of(angle) - 1e-12;
        let pos = |n: u32| self.nodes[n as usize];
        let mut seen = vec![false; es.len()];
        let mut stack = vec![s];
        seen[s] = true;
        let mut chain = vec![];
        while let Some(e) = stack.pop() {
            chain.push(e);
            for end in 0..2 {
                let (v, o) = (es[e].0[end], es[e].0[1 - end]);
                let d_in = normalized(sub(pos(v), pos(o)));
                // the edge continuing most straight at v
                let mut best: Option<(usize, f64)> = None;
                for &q in &at[&v] {
                    if q == e {
                        continue;
                    }
                    let w = if es[q].0[0] == v { es[q].0[1] } else { es[q].0[0] };
                    let cs = dot(d_in, normalized(sub(pos(w), pos(v))));
                    if best.is_none_or(|b| cs > b.1) {
                        best = Some((q, cs));
                    }
                }
                if let Some((q, cs)) = best
                    && cs >= c
                    && !seen[q]
                {
                    seen[q] = true;
                    stack.push(q);
                }
            }
        }
        let mut mark = vec![false; self.nodes.len()];
        for &e in &chain {
            let (k, mids) = &es[e];
            for n in k {
                mark[*n as usize] = true;
            }
            // mid nodes of the chain edge: those of the adjacent facets nearest to its middle
            if !mids.is_empty() {
                let (a, b) = (pos(k[0]), pos(k[1]));
                let m = scale(add(a, b), 0.5);
                let tol = 0.35 * dist(a, b);
                for n in mids {
                    if dist(pos(*n), m) <= tol {
                        mark[*n as usize] = true;
                    }
                }
            }
        }
        Picked { nodes: mark.iter().enumerate().filter(|(_, v)| **v).map(|(i, _)| i as u32).collect(), facets: vec![] }
    }

    /// Topological selection of one selector ([`Selector::Tangent`], [`Selector::TangentEdge`],
    /// [`Selector::CadFace`]); None for the position-based selectors. Cached per mesh.
    pub fn topology_select(&self, s: &Selector) -> Option<Arc<Picked>> {
        if !matches!(s, Selector::Tangent { .. } | Selector::TangentEdge { .. } | Selector::CadFace { .. }) {
            return None;
        }
        Some(self.cache.results.get(&format!("{s:?}"), || Arc::new(self.compute_topology(s))))
    }

    fn compute_topology(&self, s: &Selector) -> Picked {
        match s {
            Selector::Tangent { seed, angle } => {
                let g = self.surface_graph();
                match self.nearest_surface_facet(*seed) {
                    Some(i) => self.picked_from_facets(&Mesh::flood(&g, i, *angle)),
                    None => Picked::default(),
                }
            }
            Selector::TangentEdge { seed, angle, crease } => self.edge_chain(*seed, *angle, *crease),
            Selector::CadFace { feature, face } => {
                let want = CadFaceId { feature: *feature, face: *face };
                let facets: Vec<usize> =
                    self.cad_face.iter().enumerate().filter(|(_, f)| **f == Some(want)).map(|(i, _)| i).collect();
                self.picked_from_facets(&facets)
            }
            _ => Picked::default(),
        }
    }

    /// The imported patches an area selector covers entirely, as [`Selector::CadFace`] selectors:
    /// Some if `sel` (a brush, box or sphere on a solid made from an imported surface) selects
    /// exactly the facets of one or more whole patches and nothing else, None otherwise (also for
    /// other selector kinds and meshes without patches). Lets the editor store a painted face as the
    /// face.
    pub fn paint_to_patches(&self, sel: &Selector, dim: PartDim) -> Option<Vec<Selector>> {
        if self.cad_face.is_empty()
            || dim != PartDim::Solid
            || !matches!(sel, Selector::Paint { .. } | Selector::Box { .. } | Selector::Sphere { .. })
        {
            return None;
        }
        let area = Area { name: String::new(), sel: vec![sel.clone()], surface_only: true };
        let (_, facets) = self.select_area(&area, dim);
        if facets.is_empty() {
            return None;
        }
        let mut picked: HashMap<CadFaceId, usize> = HashMap::new();
        for f in &facets {
            *picked.entry(self.cad_face.get(*f).copied().flatten()?).or_insert(0) += 1;
        }
        let mut total: HashMap<CadFaceId, usize> = HashMap::new();
        for id in self.cad_face.iter().flatten() {
            *total.entry(*id).or_insert(0) += 1;
        }
        if picked.iter().any(|(id, n)| total.get(id) != Some(n)) {
            return None;
        }
        let mut ids: Vec<CadFaceId> = picked.into_keys().collect();
        ids.sort();
        Some(ids.into_iter().map(|id| Selector::CadFace { feature: id.feature, face: id.face }).collect())
    }

    pub(super) fn reset_selection_cache(&mut self) {
        self.cache = SelCache::default();
    }
}

/// Surfaces of the imported features of a part (`SurfaceMesh` for solids, `ShellMesh` for shells):
/// the feature index, the loaded surface with its patches. Features whose file cannot be read are
/// left out (the mesher reports that).
fn import_surfaces(part: &FePart) -> Vec<(u32, Arc<geom::TriSurface>)> {
    let mut out = vec![];
    for (fi, f) in part.features.iter().enumerate() {
        let (path, sc, off, crease) = match (&f.shape, part.dim) {
            (Shape::SurfaceMesh { path, scale, offset, crease }, PartDim::Solid) => (path, *scale, *offset, *crease),
            (Shape::ShellMesh { path, scale, offset }, PartDim::Shell) => (path, *scale, *offset, DEFAULT_CREASE_ANGLE),
            _ => continue,
        };
        if path.is_empty() {
            continue;
        }
        if let Ok(s) = geom::load_surface(path, sc, off, crease)
            && !s.face_of.is_empty()
        {
            out.push((fi as u32, s));
        }
    }
    out
}

/// The surface patches of the imported features of a part, by (feature, patch number): what a
/// [`Selector::CadFace`] can refer to. Empty for parts made from primitives only.
pub fn import_patches(part: &FePart) -> Vec<(CadFaceId, PatchInfo)> {
    let mut out = vec![];
    for (fi, s) in import_surfaces(part) {
        for p in &s.patches {
            if p.tris > 0 {
                out.push((CadFaceId { feature: fi, face: p.id }, p.clone()));
            }
        }
    }
    out
}

/// Model-check messages for the area selectors of a part that refer to a patch which the imported
/// surface does not have (a file replaced by another, a different crease angle): such a selector
/// selects nothing.
pub fn check_patch_selectors(part: &FePart) -> Vec<String> {
    let mut out = vec![];
    if !part.areas.iter().any(|a| a.sel.iter().any(|s| matches!(s, Selector::CadFace { .. }))) {
        return out;
    }
    let have: std::collections::HashSet<CadFaceId> = import_patches(part).into_iter().map(|(id, _)| id).collect();
    for a in &part.areas {
        for s in &a.sel {
            if let Selector::CadFace { feature, face } = s
                && !have.contains(&CadFaceId { feature: *feature, face: *face })
            {
                out.push(format!("connection area '{}' selects patch {face} of feature {feature}, which the imported surface does not have (it has {} patches): the selection is empty", a.name, have.iter().filter(|i| i.feature == *feature).count()));
            }
        }
    }
    out
}

/// Gives every surface facet of a solid or shell mesh the patch of the imported surface it lies on
/// (`Mesh::cad_face`); a mesh without an imported surface keeps an empty list. For a solid the patch
/// of each tagged facet also goes into `face_patch` (as `IMPORT_PATCH_BASE` + feature and patch), so
/// that painted and boxed selections work on whole patches.
pub(super) fn tag_cad_faces(m: &mut Mesh, part: &FePart) {
    m.cad_face.clear();
    let surfaces = import_surfaces(part);
    if surfaces.is_empty() || !matches!(m.shape.dim(), 2 | 3) {
        return;
    }
    let g = m.surface_graph();
    let mut tags = Vec::with_capacity(g.corners.len());
    for c in g.corners.iter() {
        let p = |k: u32| m.nodes[k as usize];
        let centre = scale(c.iter().fold([0.0; 3], |a, k| add(a, p(*k))), 1.0 / c.len() as f64);
        let size =
            c.iter().flat_map(|a| c.iter().map(move |b| (*a, *b))).map(|(a, b)| dist(p(a), p(b))).fold(0.0, f64::max);
        let mut best: Option<(f64, CadFaceId)> = None;
        for (fi, s) in &surfaces {
            let (_, d, ti) = s.closest_tri(centre);
            if ti != usize::MAX && best.is_none_or(|b| d < b.0) {
                best = Some((d, CadFaceId { feature: *fi, face: s.face_of[ti] }));
            }
        }
        tags.push(best.filter(|b| b.0 <= 0.75 * size + 1e-12).map(|b| b.1));
    }
    if m.shape.dim() == 3 {
        let mut fp =
            if m.face_patch.len() == m.bfaces.len() { m.face_patch.clone() } else { vec![u32::MAX; m.bfaces.len()] };
        for (i, t) in tags.iter().enumerate() {
            if let Some(code) = t.and_then(import_patch_code) {
                fp[i] = code;
            }
        }
        m.face_patch = fp;
    }
    m.cad_face = tags;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fe::{Area, ElemShape};

    /// Annulus (r 0.5 … 1) split into `n` Hex8 sectors, one layer of height `h`.
    fn ring(n: usize, h: f64) -> Mesh {
        let mut nodes = vec![];
        for lvl in 0..2 {
            for i in 0..n {
                let t = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                for r in [0.5, 1.0] {
                    nodes.push([r * t.cos(), r * t.sin(), h * lvl as f64]);
                }
            }
        }
        // node id: level * 2n + 2 i + (0 inner, 1 outer)
        let id = |lvl: usize, i: usize, o: usize| (lvl * 2 * n + 2 * (i % n) + o) as u32;
        let elems = (0..n)
            .map(|i| {
                vec![
                    id(0, i, 0),
                    id(0, i, 1),
                    id(0, i + 1, 1),
                    id(0, i + 1, 0),
                    id(1, i, 0),
                    id(1, i, 1),
                    id(1, i + 1, 1),
                    id(1, i + 1, 0),
                ]
            })
            .collect();
        let mut m = Mesh { nodes, elems, shape: ElemShape::Hex8, ..Default::default() };
        m.finalize();
        m
    }

    /// 2 × 2 × 2 Hex8 cube of side 2.
    fn cube() -> Mesh {
        let id = |i: usize, j: usize, k: usize| (i + 3 * j + 9 * k) as u32;
        let mut nodes = vec![];
        for k in 0..3 {
            for j in 0..3 {
                for i in 0..3 {
                    nodes.push([i as f64, j as f64, k as f64]);
                }
            }
        }
        let mut elems = vec![];
        for k in 0..2 {
            for j in 0..2 {
                for i in 0..2 {
                    elems.push(vec![
                        id(i, j, k),
                        id(i + 1, j, k),
                        id(i + 1, j + 1, k),
                        id(i, j + 1, k),
                        id(i, j, k + 1),
                        id(i + 1, j, k + 1),
                        id(i + 1, j + 1, k + 1),
                        id(i, j + 1, k + 1),
                    ]);
                }
            }
        }
        let mut m = Mesh { nodes, elems, shape: ElemShape::Hex8, ..Default::default() };
        m.finalize();
        m
    }

    /// Open tube of `n` Quad4 around z, two layers.
    fn tube(n: usize) -> Mesh {
        let mut nodes = vec![];
        for k in 0..3 {
            for i in 0..n {
                let t = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                nodes.push([t.cos(), t.sin(), k as f64]);
            }
        }
        let id = |k: usize, i: usize| (k * n + i % n) as u32;
        let mut elems = vec![];
        for k in 0..2 {
            for i in 0..n {
                elems.push(vec![id(k, i), id(k, i + 1), id(k + 1, i + 1), id(k + 1, i)]);
            }
        }
        let mut m = Mesh { nodes, elems, shape: ElemShape::Quad4, ..Default::default() };
        m.finalize();
        m
    }

    fn area(s: Selector) -> Area {
        Area { name: "a".into(), sel: vec![s], surface_only: true }
    }

    #[test]
    fn tangent_chain_stops_at_cube_edges() {
        let m = cube();
        // centre of the face z = 0
        let (nodes, facets) =
            m.select_area(&area(Selector::Tangent { seed: [1.0, 1.0, 0.0], angle: 20.0 }), PartDim::Solid);
        assert_eq!(facets.len(), 4);
        assert_eq!(nodes.len(), 9);
        assert!(nodes.iter().all(|n| m.nodes[*n as usize][2] == 0.0));
        // with an angle above 90 degrees the chain wraps around the whole surface
        let (_, all) = m.select_area(&area(Selector::Tangent { seed: [1.0, 1.0, 0.0], angle: 95.0 }), PartDim::Solid);
        assert_eq!(all.len(), m.bfaces.len());
    }

    #[test]
    fn tangent_chain_follows_a_cylinder_side() {
        let m = ring(24, 1.0);
        // outer side: 24 quads at 15 degrees from each other; caps and bore are 90 degrees away
        let (nodes, facets) =
            m.select_area(&area(Selector::Tangent { seed: [1.0, 0.0, 0.5], angle: 20.0 }), PartDim::Solid);
        assert_eq!(facets.len(), 24);
        for f in &facets {
            let c = m.facet_centroid(&m.bfaces[*f]);
            assert!(((c[0] * c[0] + c[1] * c[1]).sqrt() - 1.0).abs() < 0.05);
        }
        assert_eq!(nodes.len(), 48);
        // a threshold below the facet-to-facet angle leaves the seed facet alone
        let (_, one) = m.select_area(&area(Selector::Tangent { seed: [1.0, 0.0, 0.5], angle: 10.0 }), PartDim::Solid);
        assert_eq!(one.len(), 1);
    }

    #[test]
    fn tangent_chain_on_a_shell() {
        let m = tube(24);
        let (nodes, _) = m.select_area(&area(Selector::Tangent { seed: [1.0, 0.0, 0.5], angle: 20.0 }), PartDim::Shell);
        assert_eq!(nodes.len(), m.nodes.len());
        // below 15 degrees: the two elements of the seed column
        let (nodes, _) = m.select_area(&area(Selector::Tangent { seed: [1.0, 0.0, 0.5], angle: 10.0 }), PartDim::Shell);
        assert_eq!(nodes.len(), 6);
    }

    #[test]
    fn edge_chain_follows_a_cube_edge_and_stops_at_the_corner() {
        let m = cube();
        // the edge y = 0, z = 0 has 3 nodes; the 90 degree corners stop the chain
        let (nodes, facets) = m.select_area(
            &area(Selector::TangentEdge { seed: [0.5, 0.0, 0.0], angle: 20.0, crease: 30.0 }),
            PartDim::Solid,
        );
        assert!(facets.is_empty());
        assert_eq!(nodes.len(), 3);
        assert!(nodes.iter().all(|n| m.nodes[*n as usize][1] == 0.0 && m.nodes[*n as usize][2] == 0.0));
    }

    #[test]
    fn edge_chain_follows_a_circle_of_the_ring() {
        let m = ring(24, 1.0);
        // the outer rim at z = 0: 24 nodes, turning by 15 degrees at each
        let (nodes, _) = m.select_area(
            &area(Selector::TangentEdge { seed: [1.0, 0.0, 0.0], angle: 20.0, crease: 30.0 }),
            PartDim::Solid,
        );
        assert_eq!(nodes.len(), 24);
        assert!(nodes.iter().all(|n| m.nodes[*n as usize][2] == 0.0
            && (m.nodes[*n as usize][0].hypot(m.nodes[*n as usize][1]) - 1.0).abs() < 1e-12));
    }

    #[test]
    fn cad_face_selector_uses_the_tags() {
        let mut m = cube();
        // tag the facets by the plane they lie on: z = 0 -> face 0, other -> none
        m.cad_face = m
            .bfaces
            .iter()
            .map(|f| {
                if f.nodes.iter().all(|n| m.nodes[*n as usize][2] == 0.0) {
                    Some(CadFaceId { feature: 0, face: 0 })
                } else {
                    None
                }
            })
            .collect();
        let (nodes, facets) = m.select_area(&area(Selector::CadFace { feature: 0, face: 0 }), PartDim::Solid);
        assert_eq!((facets.len(), nodes.len()), (4, 9));
        assert_eq!(m.cad_face_at([0.5, 0.5, 0.0]), Some(CadFaceId { feature: 0, face: 0 }));
        assert_eq!(m.cad_face_at([0.5, 0.5, 2.0]), None);
        let (nodes, _) = m.select_area(&area(Selector::CadFace { feature: 1, face: 0 }), PartDim::Solid);
        assert!(nodes.is_empty());
    }

    #[test]
    fn cad_face_ids_group_the_triangles_of_a_face() {
        // two quads (4 vertices each, not shared) and a third sharing vertices with the second
        let tris = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [7, 6, 8]];
        assert_eq!(crate::fe::io::cad_face_ids(&tris, 9), vec![0, 0, 1, 1, 1]);
    }

    /// n × n × n Hex8 cube of side 1 with every boundary facet tagged by the face it lies on
    /// (x = 0, x = 1, y = 0, y = 1, z = 0, z = 1 → patches 0 … 5) and `face_patch` set as
    /// `tag_cad_faces` does.
    fn tagged_cube(n: usize) -> Mesh {
        let id = |i: usize, j: usize, k: usize| (i + (n + 1) * j + (n + 1) * (n + 1) * k) as u32;
        let mut nodes = vec![];
        for k in 0..=n {
            for j in 0..=n {
                for i in 0..=n {
                    nodes.push([i as f64 / n as f64, j as f64 / n as f64, k as f64 / n as f64]);
                }
            }
        }
        let mut elems = vec![];
        for k in 0..n {
            for j in 0..n {
                for i in 0..n {
                    elems.push(vec![
                        id(i, j, k),
                        id(i + 1, j, k),
                        id(i + 1, j + 1, k),
                        id(i, j + 1, k),
                        id(i, j, k + 1),
                        id(i + 1, j, k + 1),
                        id(i + 1, j + 1, k + 1),
                        id(i, j + 1, k + 1),
                    ]);
                }
            }
        }
        let mut m = Mesh { nodes, elems, shape: ElemShape::Hex8, ..Default::default() };
        m.finalize();
        let face = |f: &BFace| -> Option<u32> {
            for a in 0..3 {
                for (s, v) in [0.0, 1.0].into_iter().enumerate() {
                    if f.nodes.iter().all(|k| (m.nodes[*k as usize][a] - v).abs() < 1e-12) {
                        return Some((2 * a + s) as u32);
                    }
                }
            }
            None
        };
        let tags: Vec<Option<CadFaceId>> =
            m.bfaces.iter().map(|f| face(f).map(|k| CadFaceId { feature: 0, face: k })).collect();
        m.face_patch = tags.iter().map(|t| t.and_then(import_patch_code).unwrap_or(u32::MAX)).collect();
        m.cad_face = tags;
        m
    }

    fn paint_of(m: &Mesh, facets: &[usize]) -> Selector {
        Selector::Paint { pts: facets.iter().map(|f| m.facet_centroid(&m.bfaces[*f])).collect(), radius: 0.01 }
    }

    #[test]
    fn import_patch_codes_do_not_collide_with_primitive_patches() {
        let c = import_patch_code(CadFaceId { feature: 2, face: 77 }).unwrap();
        assert!(c >= IMPORT_PATCH_BASE && c != u32::MAX);
        assert_eq!(import_patch_code(CadFaceId { feature: 200, face: 0 }), None);
        assert_ne!(
            import_patch_code(CadFaceId { feature: 0, face: 1 }),
            import_patch_code(CadFaceId { feature: 1, face: 0 })
        );
    }

    #[test]
    fn a_brush_covering_most_of_a_patch_selects_the_whole_patch() {
        let m = tagged_cube(6);
        let on_z0: Vec<usize> =
            (0..m.bfaces.len()).filter(|i| m.cad_face[*i] == Some(CadFaceId { feature: 0, face: 4 })).collect();
        assert_eq!(on_z0.len(), 36);
        // 33 of 36 facets painted (92 % of the area): the face is selected whole
        let most: Vec<usize> = on_z0.iter().copied().skip(3).collect();
        let (_, facets) = m.select_area(&area(paint_of(&m, &most)), PartDim::Solid);
        assert_eq!(facets.len(), 36);
        // 25 of 36 (69 %): only the painted facets
        let some: Vec<usize> = on_z0.iter().copied().skip(11).collect();
        assert_eq!(some.len(), 25);
        let (_, facets) = m.select_area(&area(paint_of(&m, &some)), PartDim::Solid);
        assert_eq!(facets.len(), 25);
    }

    #[test]
    fn whole_patch_paint_converts_to_patch_selectors() {
        let m = tagged_cube(6);
        let on = |face: u32| -> Vec<usize> {
            (0..m.bfaces.len()).filter(|i| m.cad_face[*i] == Some(CadFaceId { feature: 0, face })).collect()
        };
        let mut both = on(4);
        both.extend(on(5));
        let sel = m.paint_to_patches(&paint_of(&m, &both), PartDim::Solid).unwrap();
        assert_eq!(sel, vec![Selector::CadFace { feature: 0, face: 4 }, Selector::CadFace { feature: 0, face: 5 }]);
        // the patch selectors pick the same facets as the paint
        let (n1, f1) = m.select_area(&area(paint_of(&m, &both)), PartDim::Solid);
        let (n2, f2) = m.select_area(&Area { name: "p".into(), sel, surface_only: true }, PartDim::Solid);
        assert_eq!((n1, f1), (n2, f2));
        // half a face does not convert, nor do other selector kinds
        let half: Vec<usize> = on(4).into_iter().take(18).collect();
        assert_eq!(m.paint_to_patches(&paint_of(&m, &half), PartDim::Solid), None);
        assert_eq!(m.paint_to_patches(&Selector::All, PartDim::Solid), None);
    }

    /// Cube STL (side 1) as the only feature of a solid part.
    fn stl_cube_part(tag: &str, crease: f64) -> FePart {
        use crate::fe::patch::fixtures::{cube, stl_solid, tmp_file};
        use crate::fe::{BoolOp, Feature, Plane};
        let (v, t) = cube();
        let path = tmp_file(tag, "stl", stl_solid("cube", &v, &t).as_bytes());
        FePart {
            dim: PartDim::Solid,
            features: vec![Feature {
                op: BoolOp::Union,
                shape: Shape::SurfaceMesh { path, scale: 1.0, offset: [0.0; 3], crease },
            }],
            plane: Plane::default(),
            areas: vec![],
        }
    }

    #[test]
    fn stl_patches_are_listed_and_stable_under_remeshing() {
        use crate::fe::MeshParams;
        let part = stl_cube_part("sel_cube", 30.0);
        let list = import_patches(&part);
        assert_eq!(list.len(), 6);
        assert!(list.iter().all(|(id, p)| id.feature == 0 && id.face == p.id && p.name.ends_with("(plane)")));
        // the patch whose centroid is at each face centre
        let centres =
            [[0.0, 0.5, 0.5], [1.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 0.0], [0.5, 0.5, 1.0]];
        let id_at = |c: V3| list.iter().find(|(_, p)| dist(p.centroid, c) < 1e-9).map(|(id, _)| *id).unwrap();
        let mut seen = vec![];
        for size in [0.2, 0.125] {
            let m = crate::fe::mesh(&part, &MeshParams { shape: ElemShape::Tet4, size, min_size: size, growth: 1.3 })
                .unwrap();
            assert!(!m.cad_face.is_empty());
            for c in centres {
                assert_eq!(m.cad_face_at(c), Some(id_at(c)), "size {size} at {c:?}");
            }
            seen.push(centres.map(|c| m.cad_face_at(c)));
        }
        assert_eq!(seen[0], seen[1]);
        // a selector by patch picks only nodes on that face
        let m = crate::fe::mesh(&part, &MeshParams { shape: ElemShape::Tet4, size: 0.2, min_size: 0.2, growth: 1.3 })
            .unwrap();
        let id = id_at([0.5, 0.5, 0.0]);
        let (nodes, facets) =
            m.select_area(&area(Selector::CadFace { feature: id.feature, face: id.face }), PartDim::Solid);
        assert!(!facets.is_empty());
        // the nodes lie on that face (a facet cut across the edge may bring a few from the next one)
        let near = nodes.iter().filter(|n| m.nodes[**n as usize][2].abs() < 1e-3).count();
        assert!(near * 10 >= nodes.len() * 8, "{near} of {} nodes on the face", nodes.len());
    }

    #[test]
    fn a_patch_selector_that_no_longer_matches_is_reported() {
        let mut part = stl_cube_part("sel_check", 30.0);
        part.areas = vec![
            Area { name: "ok".into(), sel: vec![Selector::CadFace { feature: 0, face: 5 }], surface_only: true },
            Area { name: "gone".into(), sel: vec![Selector::CadFace { feature: 0, face: 9 }], surface_only: true },
        ];
        let w = check_patch_selectors(&part);
        assert_eq!(w.len(), 1);
        assert!(w[0].contains("'gone'") && w[0].contains("patch 9"));
        part.areas.truncate(1);
        assert!(check_patch_selectors(&part).is_empty());
    }

    #[test]
    fn concurrent_meshing_of_one_part_runs_once() {
        use crate::fe::MeshParams;
        let part = stl_cube_part("sel_conc", 30.0);
        let p = MeshParams { shape: ElemShape::Tet4, size: 0.3, min_size: 0.3, growth: 1.3 };
        let got: Vec<Arc<Mesh>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..4).map(|_| s.spawn(|| crate::fe::mesh(&part, &p).unwrap())).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert!(got.iter().all(|m| Arc::ptr_eq(m, &got[0])));
    }
}
