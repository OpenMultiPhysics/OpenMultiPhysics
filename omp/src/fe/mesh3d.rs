//! Solid meshing.
//!
//! * Tetrahedra: a Kuhn lattice (6 tetrahedra per cube) of spacing `size`, offset by irrational
//!   fractions of `size` so its planes do not coincide with faces of the part, is refined by
//!   Rivara longest-edge bisection (LEPP, always conforming) wherever the size field
//!   `h(x) = min(size, min_size + (growth − 1)·d(x))` is smaller than the element, with `d` the
//!   distance to the boundary. The lattice is then fitted to the surface by isosurface stuffing
//!   (Labelle & Shewchuk 2007): vertices close to the surface move onto it, the tetrahedra still
//!   crossing it are cut along it, so every boundary vertex lies on the exact surface. Sharp
//!   edges and corners of the solid are recovered until no boundary face spans two surface
//!   patches (box faces, cylinder sides and caps, ...): boundary vertices move onto them, mesh
//!   edges across them are removed (boundary edge flips) or split on them, and faces cutting a
//!   corner off are split at the corner. Edges much shorter than their surroundings are
//!   collapsed, and the elements are improved by smoothing (interior vertices freely, boundary
//!   vertices within their patch or along their edge); no operation may lower the worst
//!   adjacent element quality below a small bound.
//! * Hexahedra (uniform, size `size`): a core of grid cells well inside the solid and a boundary
//!   layer to the surface (pillowing). The surface faces are labelled with the surface patch they
//!   lie on, charts whose staircase outline would put three corners of a face on one edge curve
//!   get a sheet of hexahedra under them, surface nodes go onto their patch, edge curve or corner,
//!   and the layer is relaxed by a regularized untangling and smoothing of the corner and Gauss
//!   point Jacobians (see `hex_pillow` and docs/design/hex_mesher.md). A part that is a single
//!   unrotated box gets an exact structured grid.
//! * Quadratic elements add mid-edge nodes. On the boundary they are placed on the patches shared
//!   by both end nodes (on the curve for an edge along an edge of the solid); an edge whose
//!   curving would nearly fold an element (det J < 2 % at a node or, for hexahedra, at a Gauss
//!   point) stays straight and is reported.

use super::geom::{Aabb, Solid, V3, add, cross, dist, dot, norm, scale, sub, unit};
use super::{ElemShape, FePart, Mesh, MeshParams, Shape, tet_volume};
use std::collections::HashMap;

pub fn mesh(part: &FePart, p: &MeshParams) -> Result<Mesh, String> {
    // imported volume mesh replaces the mesher
    if let Some(f) = part.features.iter().find(|f| matches!(f.shape, Shape::VolumeMesh { .. })) {
        let Shape::VolumeMesh { path, scale: sc, offset } = &f.shape else { unreachable!() };
        if path.is_empty() {
            return Err("choose a volume mesh file (.msh, .inp, .node/.ele)".into());
        }
        let mut m = super::io::read_volume_mesh(path)?;
        for n in m.nodes.iter_mut() {
            *n = add(scale(*n, *sc), *offset);
        }
        return convert(m, p.shape);
    }
    let hex = p.shape.linear() == ElemShape::Hex8;
    // hexahedra follow the surface patches of an import (B-rep faces, groups, smooth regions), so
    // that its sharp edges and corners are kept like those of a box
    let solid = if hex { Solid::with_import_patches(&part.features, p.size)? } else { Solid::new(&part.features)? };
    let build = |p: &MeshParams| -> Result<Mesh, String> {
        let mut m = if hex { hex_mesh(&solid, p)? } else { tet_mesh(&solid, p)? };
        m.to_quadratic(p.shape, &|_| None);
        place_mid_nodes(&mut m, &solid);
        m.finalize();
        Ok(m)
    };
    // A boundary that is too coarse for the geometry (small holes, thin walls, sharp curvature)
    // leaves surface nodes off the true surface: a jagged, spiky boundary. Tetrahedral meshes are
    // then refined towards the boundary automatically (minimum size halved, up to three times,
    // within an element budget); what remains jagged is reported with a suggested size.
    let mut pp = *p;
    let mut m = build(&pp)?;
    let mut q = jaggedness(&m, &solid);
    // each refinement multiplies the elements, and the time, by about 8: another pass is tried
    // only if it can be expected to stay below about 200 000 elements (minutes of meshing)
    let mut last = m.elems.len();
    let first_min = p.min_size.min(p.size);
    let mut tries = 0;
    let mut trial = pp;
    let mut used_min = first_min;
    // (a few faces across a sharp edge alone are worth refining only on small meshes: refining
    // rarely removes them, and each pass multiplies the elements)
    let refine = |q: &Jaggedness, m: &Mesh| q.frac > JAGGED_FRACTION || q.missed > 0 || (q.spanning > 0 && m.elems.len() < 20_000);
    while !hex && refine(&q, &m) && tries < 3 && m.elems.len() < 150_000 && last <= 25_000 {
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        trial.min_size = trial.min_size.min(trial.size) * 0.5;
        // too many elements: keep the best mesh so far (reported below if still jagged)
        let Ok(m2) = build(&trial) else { break };
        let q2 = jaggedness(&m2, &solid);
        last = m2.elems.len();
        if std::env::var("OMP_MESH_VERBOSE").is_ok() {
            eprintln!("mesh refinement: min size {} → jagged {:.4} ({} of {} outside, {} missed, {} elements)", trial.min_size, q2.frac, q2.outside, q2.jagged, q2.missed, m2.elems.len());
        }
        tries += 1;
        // worth its extra elements only if it clearly improves the boundary
        let (lost, lost2) = (q.missed + q.spanning, q2.missed + q2.spanning);
        if lost2 < lost || (lost2 == lost && q2.frac < 0.7 * q.frac) {
            m = m2;
            q = q2;
            used_min = trial.min_size;
        }
    }
    pp.min_size = used_min;
    if used_min < first_min {
        m.warnings.push(format!(
            "the boundary was refined automatically to follow the geometry: minimum element size {} → {} (set the minimum size to keep this mesh without the extra passes)",
            crate::model::fmt_num(first_min),
            crate::model::fmt_num(pp.min_size)
        ));
    }
    if q.bad() {
        let at = q.worst.map(|w| format!(" (worst near ({}, {}, {}))", crate::model::fmt_num(w[0]), crate::model::fmt_num(w[1]), crate::model::fmt_num(w[2]))).unwrap_or_default();
        let suggest = crate::model::fmt_num(pp.min_size.min(pp.size) * 0.4);
        let mut what: Vec<String> = vec![];
        if q.jagged > 0 {
            what.push(format!("{} of {} surface nodes and faces lie off the true surface by up to {:.0} % of the local element size", q.jagged, q.boundary, 100.0 * q.max_dev));
        }
        if q.missed > 0 {
            what.push(format!("{} parts of the surface have no mesh boundary near them (a hole or gap narrower than the elements)", q.missed));
        }
        if q.spanning > 0 {
            what.push(format!("{} boundary faces cut across a sharp edge of the solid", q.spanning));
        }
        m.warnings.push(format!(
            "jagged boundary{at}: {}. The elements are too large for small features of the geometry (holes, fillets, thin walls, edges meeting at a small angle). {}",
            what.join("; "),
            if hex { format!("Hexahedra are uniform: reduce the element size (e.g. ≤ {}) or use tetrahedra, which refine towards the boundary.", crate::model::fmt_num(pp.size * 0.4)) } else { format!("Reduce the minimum size (e.g. ≤ {suggest}) and the growth rate, or the element size.") }
        ));
    }
    m.jagged = q.frac;
    if !q.face_patch.is_empty() {
        m.face_patch = q.face_patch.clone();
    }
    Ok(m)
}

/// Fraction of surface nodes (tetrahedra: and faces) off the surface above which a mesh counts
/// as jagged.
pub const JAGGED_FRACTION: f64 = 0.04;

/// How far the mesh boundary is from the true surface.
#[derive(Clone, Debug, Default)]
pub struct Jaggedness {
    /// surface nodes, and those off the surface: outside by more than 20 % of their local element
    /// size (spikes) or inside by more than 50 % (notches)
    pub boundary: usize,
    pub jagged: usize,
    pub frac: f64,
    /// jagged nodes outside the solid (spikes; the others are inside: voids or steps)
    pub outside: usize,
    /// largest distance / local element size
    pub max_dev: f64,
    pub worst: Option<V3>,
    /// tetrahedra: points of the true surface with no boundary node within about one element
    /// size (features narrower than the elements, missing from the mesh)
    pub missed: usize,
    /// boundary faces cutting across a sharp edge of the solid (on no single surface patch; faces
    /// across a tangent junction, a round meeting a plane, are on the patch they follow)
    pub spanning: usize,
    /// surface patch of each boundary face (`Mesh::face_patch`)
    pub face_patch: Vec<u32>,
}

impl Jaggedness {
    /// Too far from the true geometry (refined automatically, or reported).
    pub fn bad(&self) -> bool {
        self.frac > JAGGED_FRACTION || self.missed > 0 || self.spanning > 0
    }
}

/// Distance of the boundary nodes (tetrahedra: also of the boundary faces, and elements over
/// voids) from the true surface, relative to the local element size.
pub fn jaggedness(m: &Mesh, solid: &Solid) -> Jaggedness {
    let corners = match m.shape.linear() {
        ElemShape::Hex8 => 8,
        _ => 4,
    };
    let mut hloc = vec![f64::INFINITY; m.nodes.len()];
    for e in &m.elems {
        let c = &e[..corners.min(e.len())];
        for i in 0..c.len() {
            for j in i + 1..c.len() {
                let l = dist(m.nodes[c[i] as usize], m.nodes[c[j] as usize]);
                hloc[c[i] as usize] = hloc[c[i] as usize].min(l);
                hloc[c[j] as usize] = hloc[c[j] as usize].min(l);
            }
        }
    }
    let mut q = Jaggedness::default();
    for (i, b) in m.boundary.iter().enumerate() {
        if !*b || !hloc[i].is_finite() {
            continue;
        }
        q.boundary += 1;
        let sd = solid.sdf(m.nodes[i]);
        let dev = sd.abs() / hloc[i];
        // spikes: nodes outside the solid; notches: nodes deep inside (shallow steps at concave
        // edges between primitives are the normal approximation error of the lattice mesher)
        if (sd > 0.0 && dev > 0.2) || (sd < 0.0 && dev > 0.5) {
            q.jagged += 1;
            if sd > 0.0 {
                q.outside += 1;
            }
        }
        if dev > q.max_dev {
            q.max_dev = dev;
            q.worst = Some(m.nodes[i]);
        }
    }
    // every boundary face on one surface patch (not across a sharp edge)
    let (fp, spanning, at) = face_patches(m, solid);
    q.face_patch = fp;
    q.spanning = spanning;
    if spanning > 0 && q.max_dev < 1.0 {
        q.max_dev = 1.0;
        q.worst = at;
    }
    if corners == 4 {
        // tetrahedra: the boundary nodes lie on the surface, but faces far from it (chords of a
        // curvature too strong for the element size, faces bridging a narrow gap) and elements
        // covering a void (a hole narrower than the elements) show an unresolved geometry
        let size = |c: &[u32]| {
            let mut s = 0.0;
            let mut n = 0;
            for i in 0..c.len() {
                for j in i + 1..c.len() {
                    s += dist(m.nodes[c[i] as usize], m.nodes[c[j] as usize]);
                    n += 1;
                }
            }
            s / n as f64
        };
        let centroid = |c: &[u32]| scale(c.iter().fold([0.0; 3], |a, k| add(a, m.nodes[*k as usize])), 1.0 / c.len() as f64);
        for f in &m.bfaces {
            let c = &f.nodes[..3];
            let x = centroid(c);
            let dev = solid.sdf(x).abs() / size(c);
            q.boundary += 1;
            if dev > 0.1 {
                q.jagged += 1;
            }
            if dev > q.max_dev {
                q.max_dev = dev;
                q.worst = Some(x);
            }
        }
        // points of the true surface next to an element must be close to the boundary faces of the
        // mesh (a hole between the nodes of the lattice leaves no boundary near it at all)
        let cell = m.mean_edge().max(1e-12);
        let key = |x: V3| x.map(|c| (c / cell).floor() as i64);
        let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
        let mut fmax = 0.0f64;
        for (i, f) in m.bfaces.iter().enumerate() {
            let c = &f.nodes[..3];
            grid.entry(key(centroid(c))).or_default().push(i);
            fmax = fmax.max(size(c));
        }
        let near = |x: V3, r: f64| {
            let c = key(x);
            let n = ((r + fmax) / cell).ceil() as i64;
            (-n..=n).any(|i| {
                (-n..=n).any(|j| {
                    (-n..=n).any(|k| {
                        grid.get(&[c[0] + i, c[1] + j, c[2] + k]).is_some_and(|l| {
                            l.iter().any(|fi| {
                                let p = |k: usize| m.nodes[m.bfaces[*fi].nodes[k] as usize];
                                dist(super::geom::closest_on_tri(x, p(0), p(1), p(2)), x) <= r
                            })
                        })
                    })
                })
            })
        };
        for e in &m.elems {
            let c = &e[..4];
            let x = centroid(c);
            let sd = solid.sdf(x);
            if sd > 0.1 * size(c) {
                q.jagged += 1;
                q.outside += 1;
                if sd / size(c) > q.max_dev {
                    q.max_dev = sd / size(c);
                    q.worst = Some(x);
                }
            }
            let l = size(c);
            if sd.abs() < l {
                let p = solid.project(x, l);
                // a point of the surface that bounds the solid (outside on one side, inside on the
                // other), not of a face buried in it: two primitives that meet face to face, like a
                // boss on a flange, have a zero of the distance on their common face
                let bounds = || {
                    let n = unit(solid.grad(p, 1e-3 * l));
                    (solid.sdf(add(p, scale(n, 0.05 * l))) > 0.0) != (solid.sdf(sub(p, scale(n, 0.05 * l))) > 0.0)
                };
                if solid.sdf(p).abs() < 1e-6 * l && !near(p, 0.25 * l) && bounds() {
                    q.missed += 1;
                    if q.max_dev < 1.0 {
                        q.max_dev = 1.0;
                        q.worst = Some(p);
                    }
                }
            }
        }
    }
    q.frac = q.jagged as f64 / q.boundary.max(1) as f64;
    q
}

/// Surface patch of every boundary face of a solid mesh (`u32::MAX` for a face that cuts across a
/// sharp edge of the solid or has a corner off the surface), the number of such faces and the
/// centre of one of them. A face whose corners share no patch but which follows the patches at
/// each corner within 15° (the tangent junction of a round and a plane) is on the patch closest
/// to its own orientation.
pub(crate) fn face_patches(m: &Mesh, solid: &Solid) -> (Vec<u32>, usize, Option<V3>) {
    let nc = if m.shape.linear() == ElemShape::Hex8 { 4 } else { 3 };
    let mut on: HashMap<u32, Vec<u16>> = HashMap::new();
    let mut out = Vec::with_capacity(m.bfaces.len());
    let (mut bad, mut worst) = (0, None);
    let cos = 15f64.to_radians().cos();
    for f in &m.bfaces {
        let c = &f.nodes[..nc];
        let p: Vec<V3> = c.iter().map(|k| m.nodes[*k as usize]).collect();
        let h = (0..nc).map(|i| dist(p[i], p[(i + 1) % nc])).sum::<f64>() / nc as f64;
        let sets: Vec<Vec<u16>> = c.iter().map(|k| on.entry(*k).or_insert_with(|| bpatches(solid, m.nodes[*k as usize], h)).clone()).collect();
        let cen = scale(p.iter().fold([0.0; 3], |a, x| add(a, *x)), 1.0 / nc as f64);
        let nf = unit(if nc == 3 { cross(sub(p[1], p[0]), sub(p[2], p[0])) } else { cross(sub(p[2], p[0]), sub(p[3], p[1])) });
        let align = |k: u16, x: V3| {
            let a = dot(solid.patch_normal(k as usize, x, 1e-7 * h), nf).abs();
            if a.is_finite() { a } else { 0.0 }
        };
        let pick = |cands: &[u16]| cands.iter().copied().max_by(|a, b| align(*a, cen).partial_cmp(&align(*b, cen)).unwrap_or(std::cmp::Ordering::Equal));
        let mut shared = sets[0].clone();
        for s in &sets[1..] {
            shared = common(&shared, s);
        }
        let k = if !shared.is_empty() {
            pick(&shared)
        } else if (0..nc).all(|i| sets[i].iter().any(|k| align(*k, p[i]) > cos)) {
            let all = sets.iter().fold(vec![], |a, s| union_of(&a, s));
            pick(&all)
        } else {
            None
        };
        match k {
            Some(k) => out.push(k as u32),
            None => {
                out.push(u32::MAX);
                bad += 1;
                worst = Some(cen);
            }
        }
    }
    (out, bad, worst)
}

/// Converts an imported mesh to the requested element shape where possible.
fn convert(mut m: Mesh, target: ElemShape) -> Result<Mesh, String> {
    if m.shape.dim() != 3 {
        return Err(format!("the imported mesh contains {:?} elements, not solid elements", m.shape));
    }
    if m.shape.linear() != target.linear() {
        return Err(format!("the imported mesh has {:?} elements but the part uses {:?} elements", m.shape, target));
    }
    if m.shape != target {
        if target == target.linear() {
            // drop mid nodes
            let nc = target.n_nodes();
            for e in m.elems.iter_mut() {
                e.truncate(nc);
            }
            m.shape = target;
            m.compact();
        } else {
            m.to_quadratic(target, &|_| None);
        }
    }
    orient(&mut m);
    m.finalize();
    Ok(m)
}

/// Makes every element positively oriented.
fn orient(m: &mut Mesh) {
    let lin = m.shape.linear();
    for e in m.elems.iter_mut() {
        let p = |k: usize| m.nodes[e[k] as usize];
        let v = match lin {
            ElemShape::Tet4 => tet_volume(p(0), p(1), p(2), p(3)),
            ElemShape::Hex8 => tet_volume(p(0), p(1), p(3), p(4)),
            _ => 1.0,
        };
        if v < 0.0 {
            match m.shape {
                ElemShape::Tet4 => e.swap(1, 2),
                ElemShape::Tet10 => {
                    // swap corners 1,2: edges 01<->02, 13<->23, 12 stays
                    e.swap(1, 2);
                    e.swap(4, 6);
                    e.swap(8, 9);
                }
                ElemShape::Hex8 => {
                    e.swap(1, 3);
                    e.swap(5, 7);
                }
                ElemShape::Hex20 => {
                    // mirror corner order (0 3 2 1 / 4 7 6 5)
                    let old = e.clone();
                    let corner = [0, 3, 2, 1, 4, 7, 6, 5];
                    for k in 0..8 {
                        e[k] = old[corner[k]];
                    }
                    // new edge k joins mirrored corners: 01→30, 12→23, 23→12, 30→01, 45→74, 56→67,
                    // 67→56, 74→45, 04→04, 15→37, 26→26, 37→15 (old edge indices below)
                    let edge = [3, 2, 1, 0, 7, 6, 5, 4, 8, 11, 10, 9];
                    for k in 0..12 {
                        e[8 + k] = old[8 + edge[k]];
                    }
                }
                _ => {}
            }
        }
    }
}

// ------------------------------------------------------------------ tetrahedra

struct TetMesh {
    v: Vec<V3>,
    t: Vec<[u32; 4]>,
    alive: Vec<bool>,
    edge_tets: HashMap<(u32, u32), Vec<u32>>,
}

fn ek(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

const TET_EDGES: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];

impl TetMesh {
    fn add_tet(&mut self, t: [u32; 4]) {
        let id = self.t.len() as u32;
        self.t.push(t);
        self.alive.push(true);
        for e in TET_EDGES {
            self.edge_tets.entry(ek(t[e[0]], t[e[1]])).or_default().push(id);
        }
    }
    fn kill(&mut self, id: u32) {
        self.alive[id as usize] = false;
        let t = self.t[id as usize];
        for e in TET_EDGES {
            if let Some(l) = self.edge_tets.get_mut(&ek(t[e[0]], t[e[1]])) {
                l.retain(|x| *x != id);
            }
        }
    }
    fn longest(&self, id: u32) -> (u32, u32) {
        let t = self.t[id as usize];
        let mut best = (f64::NEG_INFINITY, (0, 0));
        for e in TET_EDGES {
            let k = ek(t[e[0]], t[e[1]]);
            let l = dist(self.v[k.0 as usize], self.v[k.1 as usize]);
            // deterministic tie break on vertex ids
            if l > best.0 * (1.0 + 1e-9) || ((l - best.0).abs() <= best.0 * 1e-9 && k > best.1) {
                best = (l, k);
            }
        }
        best.1
    }
    fn longest_len(&self, id: u32) -> f64 {
        let e = self.longest(id);
        dist(self.v[e.0 as usize], self.v[e.1 as usize])
    }
    fn centroid(&self, id: u32) -> V3 {
        let t = self.t[id as usize];
        let mut c = [0.0; 3];
        for k in t {
            c = add(c, self.v[k as usize]);
        }
        scale(c, 0.25)
    }
    /// Rivara longest-edge propagation: bisects edge `e0` (and whatever is needed to keep the
    /// mesh conforming with longest-edge bisections only).
    fn refine_edge(&mut self, e0: (u32, u32)) {
        let mut stack = vec![e0];
        let mut guard = 0;
        while let Some(&e) = stack.last() {
            guard += 1;
            if guard > 1_000_000 {
                break;
            }
            let ts: Vec<u32> = self.edge_tets.get(&e).cloned().unwrap_or_default();
            if ts.is_empty() {
                stack.pop();
                continue;
            }
            if let Some(&t) = ts.iter().find(|t| self.longest(**t) != e) {
                let l = self.longest(t);
                if stack.contains(&l) {
                    // cannot happen for strictly increasing lengths; bisect anyway
                } else {
                    stack.push(l);
                    continue;
                }
            }
            // bisect e in every tet around it
            let m = self.v.len() as u32;
            self.v.push(scale(add(self.v[e.0 as usize], self.v[e.1 as usize]), 0.5));
            for t in ts {
                let old = self.t[t as usize];
                self.kill(t);
                let mut a = old;
                let mut b = old;
                for k in 0..4 {
                    if old[k] == e.1 {
                        a[k] = m;
                    }
                    if old[k] == e.0 {
                        b[k] = m;
                    }
                }
                self.add_tet(a);
                self.add_tet(b);
            }
            stack.pop();
        }
    }
}

fn lattice(lo: V3, hi: V3, h: f64, exact: bool) -> ([usize; 3], V3, V3) {
    let mut n = [0usize; 3];
    let mut o = lo;
    let mut d = [h; 3];
    for k in 0..3 {
        let len = hi[k] - lo[k];
        if exact {
            n[k] = ((len / h).round() as usize).max(1);
            d[k] = len / n[k] as f64;
        } else {
            n[k] = ((len / h).ceil() as usize + 2).max(1);
            o[k] = lo[k] - 0.5 * (n[k] as f64 * h - len);
        }
    }
    (n, o, d)
}

fn tet_mesh(solid: &Solid, p: &MeshParams) -> Result<Mesh, String> {
    let bb = solid.bbox();
    if !bb.is_valid() {
        return Err("empty geometry".into());
    }
    let h = p.size;
    let exact = solid.single_box();
    let (lo, hi) = match exact {
        Some(b) => (b.lo, b.hi),
        None => (bb.lo, bb.hi),
    };
    let (mut n, mut o, d) = lattice(lo, hi, h, exact.is_some());
    if exact.is_none() {
        // shift the lattice by irrational fractions of the spacing, so that its planes do not
        // coincide with faces of the part (whole planes of vertices on the surface up to
        // round-off would count as inside or outside at random)
        for (k, f) in [0.2763932, 0.1458980, 0.3819660].into_iter().enumerate() {
            o[k] -= f * h;
            n[k] += 1;
        }
    }
    let total = (n[0] + 1) * (n[1] + 1) * (n[2] + 1);
    if total > 3_000_000 {
        return Err(format!("element size {h} is too small for the part (≈{total} lattice nodes)"));
    }
    let vid = |i: usize, j: usize, k: usize| ((i * (n[1] + 1) + j) * (n[2] + 1) + k) as u32;
    let mut tm = TetMesh { v: vec![[0.0; 3]; total], t: vec![], alive: vec![], edge_tets: HashMap::new() };
    for i in 0..=n[0] {
        for j in 0..=n[1] {
            for k in 0..=n[2] {
                tm.v[vid(i, j, k) as usize] = [o[0] + i as f64 * d[0], o[1] + j as f64 * d[1], o[2] + k as f64 * d[2]];
            }
        }
    }
    let diag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let c = [o[0] + (i as f64 + 0.5) * d[0], o[1] + (j as f64 + 0.5) * d[1], o[2] + (k as f64 + 0.5) * d[2]];
                if exact.is_none() && solid.sdf(c) > diag {
                    continue;
                }
                for pm in perms {
                    let mut cur = [i, j, k];
                    let mut t = [vid(i, j, k), 0, 0, 0];
                    for s in 0..3 {
                        cur[pm[s]] += 1;
                        t[s + 1] = vid(cur[0], cur[1], cur[2]);
                    }
                    tm.add_tet(t);
                }
            }
        }
    }
    // graded refinement towards the boundary
    let hmin = p.min_size.clamp(h * 0.02, h);
    let g = p.growth.max(1.0);
    if hmin < h * 0.99 {
        let target = |_x: V3, sd: f64| -> f64 { (hmin + (g - 1.0) * sd.abs()).min(h) };
        for _pass in 0..12 {
            if super::cancelled() {
                return Err(super::CANCELLED.into());
            }
            let mut todo = vec![];
            for id in 0..tm.t.len() as u32 {
                if !tm.alive[id as usize] {
                    continue;
                }
                let c = tm.centroid(id);
                let sd = solid.sdf(c);
                let l = tm.longest_len(id);
                if sd > l {
                    continue;
                }
                // Kuhn tets have longest edge √3·h at size h
                if l > 1.8 * target(c, sd) {
                    todo.push(tm.longest(id));
                }
            }
            if todo.is_empty() {
                break;
            }
            for e in todo {
                tm.refine_edge(e);
            }
            if tm.t.len() > 4_000_000 {
                return Err("graded mesh too large: increase the minimum size or the growth rate".into());
            }
        }
    }
    // keep tets touching the solid
    let alive: Vec<u32> = (0..tm.t.len() as u32).filter(|i| tm.alive[*i as usize]).collect();
    let mut phi: Vec<f64> = vec![f64::NAN; tm.v.len()];
    let mut cand: Vec<[u32; 4]> = vec![];
    for id in alive {
        let t = tm.t[id as usize];
        let mut any_in = false;
        for k in t {
            if phi[k as usize].is_nan() {
                phi[k as usize] = if exact.is_some() { -1.0 } else { solid.sdf(tm.v[k as usize]) };
            }
            any_in |= phi[k as usize] < 0.0;
        }
        if any_in {
            let mut t = t;
            if tet_volume(tm.v[t[0] as usize], tm.v[t[1] as usize], tm.v[t[2] as usize], tm.v[t[3] as usize]) < 0.0 {
                t.swap(1, 2);
            }
            cand.push(t);
        }
    }
    let mut verts = tm.v;
    let tets = if exact.is_some() {
        cand
    } else {
        let mut tets = stuff(&mut verts, &cand, &mut phi, solid);
        conform_features(&mut verts, &tets, solid);
        split_feature_edges(&mut verts, &mut tets, solid);
        collapse_short_edges(&verts, &mut tets, solid);
        smooth(&mut verts, &tets, solid);
        tets
    };
    let keep: Vec<Vec<u32>> = tets.iter().map(|t| t.to_vec()).collect();
    let mut m = Mesh { nodes: verts, elems: keep, shape: ElemShape::Tet4, ..Default::default() };
    m.compact();
    m.finalize();
    Ok(m)
}

/// Mean-ratio style quality of a tetrahedron: 6√2·V / l_rms³ (1 for the regular tetrahedron,
/// ≤ 0 for a flat or inverted one).
pub fn tet_quality(a: V3, b: V3, c: V3, d: V3) -> f64 {
    let v = tet_volume(a, b, c, d);
    let p = [a, b, c, d];
    let mut s = 0.0;
    for e in TET_EDGES {
        let l = dist(p[e[0]], p[e[1]]);
        s += l * l;
    }
    let lr = (s / 6.0).sqrt();
    if lr <= 0.0 { 0.0 } else { 6.0 * std::f64::consts::SQRT_2 * v / (lr * lr * lr) }
}

/// Cut points closer than this fraction of the edge length to a lattice vertex move the vertex
/// onto the surface instead (no slivers between the cut and the vertex).
const WARP: f64 = 0.3;

/// A vertex is not moved onto the surface if a tetrahedron around it would then have all its
/// vertices on the surface (and be dropped) although its centre lies deeper inside than this
/// fraction of its size (a layer about one lattice cell thick).
const DEPTH: f64 = 0.1;

/// Point where the segment a→b (signed distances fa < 0 < fb or the reverse) crosses the
/// surface (Illinois regula falsi on the exact signed distance).
fn edge_root(solid: &Solid, a: V3, fa: f64, b: V3, fb: f64) -> V3 {
    let l = dist(a, b);
    let at = |t: f64| add(a, scale(sub(b, a), t));
    let (mut t0, mut f0, mut t1, mut f1) = (0.0, fa, 1.0, fb);
    let mut side = 0;
    let mut t = 0.5;
    for _ in 0..80 {
        t = if (f1 - f0).abs() > 0.0 { (t0 * f1 - t1 * f0) / (f1 - f0) } else { 0.5 * (t0 + t1) };
        if !(t > t0 && t < t1) {
            t = 0.5 * (t0 + t1);
        }
        let f = solid.sdf(at(t));
        if f.abs() <= 1e-13 * l || (t1 - t0) <= 1e-14 {
            break;
        }
        if (f < 0.0) == (f0 < 0.0) {
            t0 = t;
            f0 = f;
            if side == 1 {
                f1 *= 0.5;
            }
            side = 1;
        } else {
            t1 = t;
            f1 = f;
            if side == -1 {
                f0 *= 0.5;
            }
            side = -1;
        }
    }
    at(t)
}

/// Isosurface stuffing (after Labelle & Shewchuk, 2007) on the graded lattice: every vertex
/// with a crossing of the surface on one of its edges close to it is moved onto the surface,
/// then the tetrahedra still crossing the surface are cut along it with fixed stencils (quads
/// split along the diagonal through their lowest vertex number, so neighbours conform). Every
/// boundary vertex of the result lies on the surface.
fn stuff(verts: &mut Vec<V3>, tets: &[[u32; 4]], phi: &mut Vec<f64>, solid: &Solid) -> Vec<[u32; 4]> {
    let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut nb: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, t) in tets.iter().enumerate() {
        for k in t {
            vt.entry(*k).or_default().push(i);
        }
        for e in TET_EDGES {
            nb.entry(t[e[0]]).or_default().push(t[e[1]]);
            nb.entry(t[e[1]]).or_default().push(t[e[0]]);
        }
    }
    for l in nb.values_mut() {
        l.sort_unstable();
        l.dedup();
    }
    let mut roots: HashMap<(u32, u32), V3> = HashMap::new();
    let mut root = |verts: &[V3], phi: &[f64], a: u32, b: u32| -> V3 {
        *roots.entry(ek(a, b)).or_insert_with(|| {
            let (i, j) = ek(a, b);
            edge_root(solid, verts[i as usize], phi[i as usize], verts[j as usize], phi[j as usize])
        })
    };
    // warp vertices onto nearby cut points, nearest to the surface first
    let mut order: Vec<u32> = nb.keys().copied().collect();
    order.sort_unstable();
    order.sort_by(|a, b| phi[*a as usize].abs().partial_cmp(&phi[*b as usize].abs()).unwrap_or(std::cmp::Ordering::Equal));
    for v in order {
        let f = phi[v as usize];
        if f == 0.0 {
            continue;
        }
        let x0 = verts[v as usize];
        let mut best: Option<(f64, V3)> = None;
        for &w in &nb[&v] {
            let g = phi[w as usize];
            if !(f * g < 0.0) {
                continue;
            }
            let c = root(verts, phi, v, w);
            let frac = dist(c, x0) / dist(verts[w as usize], x0).max(1e-300);
            if frac < WARP && best.is_none_or(|b| frac < b.0) {
                best = Some((frac, c));
            }
        }
        let Some((_, c)) = best else { continue };
        verts[v as usize] = c;
        // the tetrahedra that will be kept (any other vertex inside) must stay positive
        let ok = vt[&v].iter().all(|&ti| {
            let t = tets[ti];
            if !t.iter().any(|k| *k != v && phi[*k as usize] < 0.0) {
                // all its other vertices on the surface or outside: if none is outside and its centre
                // is well inside (a layer about one cell thick) the tetrahedron would be lost
                if t.iter().all(|k| *k == v || phi[*k as usize] == 0.0) {
                    let p = t.map(|k| verts[k as usize]);
                    let size = TET_EDGES.iter().map(|e| dist(p[e[0]], p[e[1]])).sum::<f64>() / 6.0;
                    return solid.sdf(scale(add(add(p[0], p[1]), add(p[2], p[3])), 0.25)) >= -DEPTH * size;
                }
                return true;
            }
            let p = t.map(|k| verts[k as usize]);
            tet_quality(p[0], p[1], p[2], p[3]) > 1e-3
        });
        if ok {
            phi[v as usize] = 0.0;
        } else {
            verts[v as usize] = x0;
        }
    }
    // cut along the surface
    let mut cuts: HashMap<(u32, u32), u32> = HashMap::new();
    let mut out: Vec<[u32; 4]> = vec![];
    for t in tets {
        let (mut neg, mut zer, mut pos) = (vec![], vec![], vec![]);
        for &k in t {
            let f = phi[k as usize];
            if f < 0.0 {
                neg.push(k);
            } else if f > 0.0 {
                pos.push(k);
            } else {
                zer.push(k);
            }
        }
        if pos.is_empty() {
            // (all four on the surface: a cap over an edge of the solid, dropped; the moves above keep
            // a vertex inside where that would drop material deep inside)
            if !neg.is_empty() {
                out.push(*t);
            }
            continue;
        }
        if neg.is_empty() {
            continue;
        }
        let mut cut = |verts: &mut Vec<V3>, phi: &mut Vec<f64>, a: u32, b: u32| -> u32 {
            if let Some(id) = cuts.get(&ek(a, b)) {
                return *id;
            }
            let c = root(verts, phi, a, b);
            let id = verts.len() as u32;
            verts.push(c);
            phi.push(0.0);
            cuts.insert(ek(a, b), id);
            id
        };
        let mut pieces: Vec<[u32; 4]> = vec![];
        match (neg.len(), zer.len(), pos.len()) {
            (3, 0, 1) => {
                let d = pos[0];
                let q = [cut(verts, phi, neg[0], d), cut(verts, phi, neg[1], d), cut(verts, phi, neg[2], d)];
                prism([neg[0], neg[1], neg[2]], q, &mut pieces);
            }
            (2, 0, 2) => {
                let (a, b) = (neg[0], neg[1]);
                let pa = [a, cut(verts, phi, a, pos[0]), cut(verts, phi, a, pos[1])];
                let pb = [b, cut(verts, phi, b, pos[0]), cut(verts, phi, b, pos[1])];
                prism(pa, pb, &mut pieces);
            }
            (1, 0, 3) => {
                let a = neg[0];
                pieces.push([a, cut(verts, phi, a, pos[0]), cut(verts, phi, a, pos[1]), cut(verts, phi, a, pos[2])]);
            }
            (2, 1, 1) => {
                let (a, b, d) = (neg[0], neg[1], pos[0]);
                let quad = [a, b, cut(verts, phi, b, d), cut(verts, phi, a, d)];
                pyramid(zer[0], quad, &mut pieces);
            }
            (1, 1, 2) => {
                let a = neg[0];
                pieces.push([a, zer[0], cut(verts, phi, a, pos[0]), cut(verts, phi, a, pos[1])]);
            }
            (1, 2, 1) => {
                let a = neg[0];
                pieces.push([a, zer[0], zer[1], cut(verts, phi, a, pos[0])]);
            }
            _ => {}
        }
        for mut pc in pieces {
            let p = pc.map(|k| verts[k as usize]);
            if tet_volume(p[0], p[1], p[2], p[3]) < 0.0 {
                pc.swap(1, 2);
            }
            out.push(pc);
        }
    }
    // degenerate pieces (cuts through a vertex whose warp was refused) carry no volume
    out.retain(|t| {
        let p = t.map(|k| verts[k as usize]);
        tet_quality(p[0], p[1], p[2], p[3]) > 1e-6
    });
    out
}

/// Splits the pyramid with apex `z` over the quad `q` (cyclic) along the quad diagonal through
/// its lowest vertex number.
fn pyramid(z: u32, q: [u32; 4], out: &mut Vec<[u32; 4]>) {
    let m = *q.iter().min().unwrap();
    if m == q[0] || m == q[2] {
        out.push([z, q[0], q[1], q[2]]);
        out.push([z, q[0], q[2], q[3]]);
    } else {
        out.push([z, q[1], q[2], q[3]]);
        out.push([z, q[1], q[3], q[0]]);
    }
}

/// Splits the prism with triangles `p`, `q` (edges p[i]–q[i]) into three tetrahedra whose quad
/// diagonals run through the lowest vertex number of each quad (always possible, conforming).
fn prism(p: [u32; 3], q: [u32; 3], out: &mut Vec<[u32; 4]>) {
    let all = [p[0], p[1], p[2], q[0], q[1], q[2]];
    let im = (0..6).min_by_key(|i| all[*i]).unwrap();
    let (p, q) = if im < 3 { (p, q) } else { (q, p) };
    let r = im % 3;
    let (p0, p1, p2) = (p[r], p[(r + 1) % 3], p[(r + 2) % 3]);
    let (q0, q1, q2) = (q[r], q[(r + 1) % 3], q[(r + 2) % 3]);
    out.push([p0, q0, q1, q2]);
    pyramid(p0, [p1, p2, q2, q1], out);
}

/// Boundary faces (faces of one tetrahedron only).
fn boundary_faces(tets: &[[u32; 4]]) -> Vec<[u32; 3]> {
    let mut faces: HashMap<[u32; 3], u32> = HashMap::new();
    for t in tets {
        for f in [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]] {
            let mut k = f;
            k.sort_unstable();
            *faces.entry(k).or_insert(0) += 1;
        }
    }
    let mut out: Vec<[u32; 3]> = faces.into_iter().filter(|(_, c)| *c == 1).map(|(f, _)| f).collect();
    out.sort_unstable();
    out
}

/// Smallest quality of the tetrahedra around a vertex.
fn star_quality(verts: &[V3], tets: &[[u32; 4]], star: &[usize]) -> f64 {
    star.iter()
        .map(|&ti| {
            let p = tets[ti].map(|k| verts[k as usize]);
            tet_quality(p[0], p[1], p[2], p[3])
        })
        .fold(f64::INFINITY, f64::min)
}

fn common(a: &[u16], b: &[u16]) -> Vec<u16> {
    a.iter().filter(|x| b.contains(x)).copied().collect()
}

fn union_of(a: &[u16], b: &[u16]) -> Vec<u16> {
    let mut u = a.to_vec();
    for x in b {
        if !u.contains(x) {
            u.push(*x);
        }
    }
    u.sort_unstable();
    u
}

/// Is patch `b` a boundary of the solid near the point `x` on it, apart from the patches `on`
/// (a true edge between `on` and `b`, not the seam of two coplanar faces or a face buried in
/// the solid)?
fn genuine(solid: &Solid, b: u16, x: V3, on: &[u16], h: f64) -> bool {
    let eps = 0.1 * h;
    let n = solid.patch_normal(b as usize, x, 1e-7 * h);
    let u = unit(cross(n, if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
    let w = cross(n, u);
    (0..8).any(|j| {
        let th = j as f64 * std::f64::consts::FRAC_PI_4;
        let y0 = add(x, add(scale(u, eps * th.cos()), scale(w, eps * th.sin())));
        let Some(y) = solid.project_patches(&[b], y0, h) else { return false };
        solid.sdf(y).abs() < 1e-6 * h && on.iter().all(|a| solid.patch_value(*a as usize, y).abs() > 0.05 * eps)
    })
}

/// Surface patches through the boundary point `x` that bound the solid near it (`h` the local
/// element size): a patch buried in the solid (the face of a subtracted box filled again by a
/// union) or meeting `x` only at its edge is left out; coincident patches are all kept.
fn bpatches(solid: &Solid, x: V3, h: f64) -> Vec<u16> {
    let all = solid.patches_at(x, 1e-6 * h);
    if all.len() < 2 {
        return all;
    }
    let n: Vec<V3> = all.iter().map(|k| solid.patch_normal(*k as usize, x, 1e-7 * h)).collect();
    let real: Vec<u16> = (0..all.len())
        .filter(|&i| {
            let others: Vec<u16> = (0..all.len()).filter(|&j| j != i && dot(n[i], n[j]).abs() < 0.999).map(|j| all[j]).collect();
            genuine(solid, all[i], x, &others, h)
        })
        .map(|i| all[i])
        .collect();
    if real.is_empty() { all } else { real }
}

/// Sharp edges and corners: boundary vertices close to an edge (corner) of the solid are moved
/// onto it, and every boundary face is made to lie on one surface patch (no face spans an edge
/// of the solid, so the faces of a cylinder bore or of a flat face are exactly those whose
/// vertices all lie on it).
fn conform_features(verts: &mut [V3], tets: &[[u32; 4]], solid: &Solid) {
    let faces = boundary_faces(tets);
    let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut hsum: HashMap<u32, (f64, u32)> = HashMap::new();
    for (i, t) in tets.iter().enumerate() {
        for k in t {
            vt.entry(*k).or_default().push(i);
        }
        for e in TET_EDGES {
            let l = dist(verts[t[e[0]] as usize], verts[t[e[1]] as usize]);
            for k in [t[e[0]], t[e[1]]] {
                let s = hsum.entry(k).or_insert((0.0, 0));
                s.0 += l;
                s.1 += 1;
            }
        }
    }
    let hl = |v: u32| hsum[&v].0 / hsum[&v].1 as f64;
    let mut bnb: HashMap<u32, Vec<u32>> = HashMap::new();
    for f in &faces {
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    bnb.entry(f[i]).or_default().push(f[j]);
                }
            }
        }
    }
    let mut bv: Vec<u32> = bnb.keys().copied().collect();
    bv.sort_unstable();
    for l in bnb.values_mut() {
        l.sort_unstable();
        l.dedup();
    }
    let mut on: HashMap<u32, Vec<u16>> = bv.iter().map(|&v| (v, bpatches(solid, verts[v as usize], hl(v)))).collect();
    // a move must keep every tetrahedron around the vertex reasonably shaped
    let try_move = |verts: &mut [V3], v: u32, x: V3| -> bool {
        let x0 = verts[v as usize];
        let q0 = star_quality(verts, tets, &vt[&v]);
        verts[v as usize] = x;
        let q = star_quality(verts, tets, &vt[&v]);
        if q > 0.02f64.min(0.5 * q0) {
            true
        } else {
            verts[v as usize] = x0;
            false
        }
    };
    // (1) vertices near an edge or a corner onto it
    for _pass in 0..2 {
        for &v in &bv {
            let pv = on[&v].clone();
            if pv.is_empty() || pv.len() >= 3 {
                continue;
            }
            let h = hl(v);
            let x0 = verts[v as usize];
            let mut cands: Vec<u16> = vec![];
            for w in &bnb[&v] {
                for b in &on[w] {
                    if !pv.contains(b) && !cands.contains(b) {
                        cands.push(*b);
                    }
                }
            }
            let mut opts: Vec<(f64, V3)> = vec![];
            for b in cands {
                let ks = union_of(&pv, &[b]);
                let Some(x) = solid.project_patches(&ks, x0, h) else { continue };
                let d = dist(x, x0);
                if d < 1e-9 * h || d > 0.35 * h || solid.sdf(x).abs() > 1e-6 * h || !genuine(solid, b, x, &pv, h) {
                    continue;
                }
                opts.push((d, x));
            }
            opts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            for (_, x) in opts {
                if try_move(verts, v, x) {
                    on.insert(v, bpatches(solid, x, h));
                    break;
                }
            }
        }
    }
    // (2) faces spanning an edge: move one vertex onto the edge
    for _pass in 0..6 {
        let mut changed = false;
        for f in &faces {
            if !common(&common(&on[&f[0]], &on[&f[1]]), &on[&f[2]]).is_empty() {
                continue;
            }
            let mut opts: Vec<(f64, u32, V3)> = vec![];
            for i in 0..3 {
                let v = f[i];
                let (w1, w2) = (f[(i + 1) % 3], f[(i + 2) % 3]);
                let mut shared = common(&on[&w1], &on[&w2]);
                if shared.is_empty() {
                    shared = union_of(&on[&w1], &on[&w2]);
                }
                let h = hl(v);
                let x0 = verts[v as usize];
                for b in shared {
                    let ks = union_of(&on[&v], &[b]);
                    if ks.len() > 3 || on[&v].contains(&b) {
                        continue;
                    }
                    let Some(x) = solid.project_patches(&ks, x0, h) else { continue };
                    let d = dist(x, x0);
                    if d > 0.7 * h || solid.sdf(x).abs() > 1e-6 * h {
                        continue;
                    }
                    opts.push((d / h, v, x));
                }
            }
            opts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            for (_, v, x) in opts {
                if try_move(verts, v, x) {
                    let h = hl(v);
                    on.insert(v, bpatches(solid, x, h));
                    changed = true;
                    break;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// The four faces of a tetrahedron (sorted vertex numbers).
fn tet_faces(t: [u32; 4]) -> [[u32; 3]; 4] {
    [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]].map(|mut f| {
        f.sort_unstable();
        f
    })
}

/// The ring of vertices around the boundary edge a–b, in order from one boundary face to the
/// other (None if the tetrahedra around it do not form one open chain).
fn ring_chain(tets: &[[u32; 4]], around: &[usize], a: u32, b: u32) -> Option<Vec<u32>> {
    if around.len() < 2 || around.len() > 4 {
        return None;
    }
    let links: Vec<(u32, u32)> = around
        .iter()
        .map(|ti| {
            let o: Vec<u32> = tets[*ti].iter().copied().filter(|k| *k != a && *k != b).collect();
            (o[0], o[1])
        })
        .collect();
    let mut deg: HashMap<u32, usize> = HashMap::new();
    for (u, v) in &links {
        *deg.entry(*u).or_default() += 1;
        *deg.entry(*v).or_default() += 1;
    }
    let ends: Vec<u32> = deg.iter().filter(|(_, d)| **d == 1).map(|(k, _)| *k).collect();
    if ends.len() != 2 || deg.values().any(|d| *d > 2) {
        return None;
    }
    let mut chain = vec![ends[0].min(ends[1])];
    let mut used = vec![false; links.len()];
    while chain.len() <= links.len() {
        let c = *chain.last().unwrap();
        let i = (0..links.len()).find(|i| !used[*i] && (links[*i].0 == c || links[*i].1 == c))?;
        used[i] = true;
        chain.push(if links[i].0 == c { links[i].1 } else { links[i].0 });
    }
    Some(chain)
}

/// Removes the boundary edge a–b: its ring chain c0 … ck is triangulated (a fan) and coned to a
/// and to b, so the new boundary faces are a c0 ck and b c0 ck. Every new tetrahedron must be
/// reasonably shaped, new inner faces must not exist yet, a new boundary face may only close
/// against a boundary face of the tetrahedron behind it, and the volume may only change by
/// the tetrahedron a b c0 ck (nothing overlaps). The best fan is returned.
#[allow(clippy::too_many_arguments)]
fn remove_edge(tets: &[[u32; 4]], around: &[usize], faces_of: &HashMap<[u32; 3], Vec<usize>>, verts: &[V3], a: u32, b: u32, chain: &[u32]) -> Option<Vec<[u32; 4]>> {
    let key = |mut f: [u32; 3]| {
        f.sort_unstable();
        f
    };
    let vol = |t: [u32; 4]| tet_volume(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize], verts[t[3] as usize]);
    let old: f64 = around.iter().map(|ti| vol(tets[*ti]).abs()).sum();
    let (p, q) = (chain[0], chain[chain.len() - 1]);
    let cap = vol([a, b, p, q]).abs();
    let n = chain.len();
    let mut best: Option<(f64, Vec<[u32; 4]>)> = None;
    for apex in 0..n {
        // fan of the closed polygon c0 … ck from c_apex
        let tris: Vec<[u32; 3]> = (0..n).filter(|i| *i != apex && (i + 1) % n != apex).map(|i| [chain[apex], chain[i], chain[(i + 1) % n]]).collect();
        let mut new = vec![];
        let mut ok = true;
        for tri in &tris {
            // the triangle is inner (between the a and the b tetrahedron): must be new
            if faces_of.get(&key(*tri)).is_some_and(|l| !l.is_empty()) {
                ok = false;
            }
            for s in [a, b] {
                let mut t = [s, tri[0], tri[1], tri[2]];
                if vol(t) < 0.0 {
                    t.swap(2, 3);
                }
                new.push(t);
            }
        }
        // new boundary faces s p q
        for s in [a, b] {
            if let Some(l) = faces_of.get(&key([s, p, q])).filter(|l| !l.is_empty()) {
                let inner = new.iter().find(|t| t.contains(&s) && t.contains(&p) && t.contains(&q)).and_then(|t| t.iter().copied().find(|k| *k != s && *k != p && *k != q));
                let other = tets[l[0]].iter().copied().find(|k| *k != s && *k != p && *k != q);
                match (l.len(), inner, other) {
                    (1, Some(x), Some(y)) => {
                        let (ps, pp, pq) = (verts[s as usize], verts[p as usize], verts[q as usize]);
                        if tet_volume(ps, pp, pq, verts[x as usize]) * tet_volume(ps, pp, pq, verts[y as usize]) >= 0.0 {
                            ok = false;
                        }
                    }
                    _ => ok = false,
                }
            }
        }
        if !ok {
            continue;
        }
        let total: f64 = new.iter().map(|t| vol(*t)).sum();
        if (total - (old + cap)).abs() > 1e-9 * old && (total - (old - cap)).abs() > 1e-9 * old {
            continue;
        }
        let qmin = new
            .iter()
            .map(|t| {
                let v = t.map(|k| verts[k as usize]);
                tet_quality(v[0], v[1], v[2], v[3])
            })
            .fold(f64::INFINITY, f64::min);
        if qmin > 0.02 && best.as_ref().is_none_or(|b| qmin > b.0) {
            best = Some((qmin, new));
        }
    }
    best.map(|b| b.1)
}

/// Boundary faces still spanning an edge of the solid (where no vertex could be moved onto the
/// edge without flattening an element): a mesh edge crossing the edge of the solid is removed
/// if the ends of its ring of tetrahedra lie on the edge, otherwise split at the point of the edge
/// nearest to its middle in every tetrahedron around it; a face cutting a corner off is split at
/// the corner. The new faces each lie on one patch.
fn split_feature_edges(verts: &mut Vec<V3>, tets: &mut Vec<[u32; 4]>, solid: &Solid) {
    let mut on: HashMap<u32, Vec<u16>> = HashMap::new();
    let mut patches = |verts: &[V3], v: u32, h: f64| -> Vec<u16> { on.entry(v).or_insert_with(|| bpatches(solid, verts[v as usize], h)).clone() };
    let spans = |p: &[Vec<u16>; 3]| common(&common(&p[0], &p[1]), &p[2]).is_empty();
    let mut left = 0;
    for _round in 0..4 {
        let faces = boundary_faces(tets);
        // edges to split and the patch sets their new vertex must lie on
        let mut cross: Vec<((u32, u32), Vec<u16>)> = vec![];
        let mut corners: Vec<([u32; 3], V3)> = vec![];
        left = 0;
        for f in &faces {
            let h = (dist(verts[f[0] as usize], verts[f[1] as usize]) + dist(verts[f[1] as usize], verts[f[2] as usize]) + dist(verts[f[2] as usize], verts[f[0] as usize])) / 3.0;
            let p = [patches(verts, f[0], h), patches(verts, f[1], h), patches(verts, f[2], h)];
            if !spans(&p) {
                continue;
            }
            left += 1;
            let mut any = false;
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                if common(&p[i], &p[j]).is_empty() {
                    any = true;
                    for ka in &p[i] {
                        for kb in &p[j] {
                            cross.push((ek(f[i], f[j]), union_of(&[*ka], &[*kb])));
                        }
                    }
                }
            }
            if !any {
                // every pair of vertices shares a patch but not all three: the face cuts a
                // corner off: its tetrahedron is split at the corner (which lies above the face)
                let ks = union_of(&union_of(&p[0], &p[1]), &p[2]);
                let c = scale(add(add(verts[f[0] as usize], verts[f[1] as usize]), verts[f[2] as usize]), 1.0 / 3.0);
                if let Some(x) = solid.project_patches(&ks, c, h)
                    && solid.sdf(x).abs() < 1e-6 * h
                    && dist(x, c) < h
                {
                    corners.push((*f, x));
                }
            }
        }
        if cross.is_empty() && corners.is_empty() {
            break;
        }
        cross.sort();
        cross.dedup();
        let mut sets: Vec<((u32, u32), Vec<Vec<u16>>)> = vec![];
        for (e, ks) in cross {
            match sets.last_mut() {
                Some((e0, l)) if *e0 == e => l.push(ks),
                _ => sets.push((e, vec![ks])),
            }
        }
        let mut et: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for (i, t) in tets.iter().enumerate() {
            for e in TET_EDGES {
                et.entry(ek(t[e[0]], t[e[1]])).or_default().push(i);
            }
        }
        let mut faces_of: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
        for (i, t) in tets.iter().enumerate() {
            for f in tet_faces(*t) {
                faces_of.entry(f).or_default().push(i);
            }
        }
        let mut touched = vec![false; tets.len()];
        // new vertices must not coincide with existing ones (that would open a crack)
        let cell = 1e-6 * verts.iter().fold(Aabb::empty(), |mut b, p| { b.add(*p); b }).diag().max(1e-300);
        let key = |x: V3| x.map(|c| (c / cell).floor() as i64);
        let mut grid: HashMap<[i64; 3], Vec<u32>> = HashMap::new();
        for t in tets.iter() {
            for k in t {
                grid.entry(key(verts[*k as usize])).or_default().push(*k);
            }
        }
        let taken = |grid: &HashMap<[i64; 3], Vec<u32>>, verts: &[V3], x: V3| {
            let c = key(x);
            (-1..=1).any(|i| (-1..=1).any(|j| (-1..=1).any(|k| grid.get(&[c[0] + i, c[1] + j, c[2] + k]).is_some_and(|l| l.iter().any(|v| dist(verts[*v as usize], x) < cell)))))
        };
        let mut split = 0;
        for ((a, b), cands) in sets {
            let Some(around) = et.get(&(a, b)) else { continue };
            if around.iter().any(|ti| touched[*ti]) {
                continue;
            }
            // a boundary edge whose ring of tetrahedra ends in vertices p, q on the edge of the solid:
            // remove it (faces a p q and b p q then each lie on one patch)
            if let Some(chain) = ring_chain(tets, around, a, b) {
                let (p, q) = (chain[0], chain[chain.len() - 1]);
                let l = dist(verts[a as usize], verts[b as usize]);
                let (pp, pq, pa, pb) = (patches(verts, p, l), patches(verts, q, l), patches(verts, a, l), patches(verts, b, l));
                let pq_ = common(&pp, &pq);
                if !common(&pq_, &pa).is_empty()
                    && !common(&pq_, &pb).is_empty()
                    && let Some(new) = remove_edge(tets, around, &faces_of, verts, a, b, &chain)
                {
                    let mut slots: Vec<usize> = around.clone();
                    for (i, t) in new.into_iter().enumerate() {
                        let ti = if i < slots.len() {
                            slots[i]
                        } else {
                            tets.push([0; 4]);
                            slots.push(tets.len() - 1);
                            tets.len() - 1
                        };
                        if i < around.len() {
                            for f in tet_faces(tets[ti]) {
                                if let Some(l) = faces_of.get_mut(&f) {
                                    l.retain(|k| *k != ti);
                                }
                            }
                        }
                        for f in tet_faces(t) {
                            faces_of.entry(f).or_default().push(ti);
                        }
                        tets[ti] = t;
                        if ti >= touched.len() {
                            touched.resize(ti + 1, true);
                        }
                        touched[ti] = true;
                    }
                    split += 1;
                    continue;
                }
            }
            let l = dist(verts[a as usize], verts[b as usize]);
            let mid = scale(add(verts[a as usize], verts[b as usize]), 0.5);
            let mut best: Option<(f64, V3)> = None;
            for ks in &cands {
                let Some(x) = solid.project_patches(ks, mid, l) else { continue };
                let d = dist(x, mid);
                if d < 0.75 * l && solid.sdf(x).abs() < 1e-6 * l && best.is_none_or(|b| d < b.0) {
                    best = Some((d, x));
                }
            }
            let Some((_, x)) = best else { continue };
            if taken(&grid, verts, x) {
                continue;
            }
            // both halves of every tetrahedron around the edge must be reasonably shaped
            let mut new: Vec<(usize, [u32; 4], [u32; 4])> = vec![];
            let m = verts.len() as u32;
            verts.push(x);
            let ok = around.iter().all(|&ti| {
                let t = tets[ti];
                let t1 = t.map(|k| if k == b { m } else { k });
                let t2 = t.map(|k| if k == a { m } else { k });
                let q = |t: [u32; 4]| {
                    let p = t.map(|k| verts[k as usize]);
                    tet_quality(p[0], p[1], p[2], p[3])
                };
                new.push((ti, t1, t2));
                q(t1) > 0.02 && q(t2) > 0.02
            });
            if !ok {
                verts.pop();
                continue;
            }
            grid.entry(key(x)).or_default().push(m);
            for (ti, t1, t2) in new {
                tets[ti] = t1;
                tets.push(t2);
                touched[ti] = true;
            }
            split += 1;
        }
        // corners: the tetrahedron of the face becomes three with the corner as apex
        let mut ft: HashMap<[u32; 3], usize> = HashMap::new();
        for (i, t) in tets.iter().enumerate() {
            for f in [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]] {
                let mut k = f;
                k.sort_unstable();
                ft.insert(k, i);
            }
        }
        for (f, x) in corners {
            let Some(&ti) = ft.get(&f) else { continue };
            if taken(&grid, verts, x) {
                continue;
            }
            if touched.get(ti).copied().unwrap_or(true) {
                continue;
            }
            let t = tets[ti];
            let m = verts.len() as u32;
            verts.push(x);
            let new: Vec<[u32; 4]> = f.iter().map(|v| t.map(|k| if k == *v { m } else { k })).collect();
            let ok = new.iter().all(|t| {
                let p = t.map(|k| verts[k as usize]);
                tet_quality(p[0], p[1], p[2], p[3]) > 0.02
            });
            if !ok {
                verts.pop();
                continue;
            }
            grid.entry(key(x)).or_default().push(m);
            tets[ti] = new[0];
            tets.push(new[1]);
            tets.push(new[2]);
            touched[ti] = true;
            split += 1;
        }
        if split == 0 {
            break;
        }
    }
    if std::env::var("OMP_MESH_VERBOSE").is_ok() {
        eprintln!("mesh features: {left} boundary faces still span an edge of the solid");
    }
}

/// Collapses edges much shorter than their surroundings (left by cuts and splits next to an
/// existing vertex): vertex v merges into its neighbour w if v lies on no patch that w is not
/// on (boundary faces stay on their patches), a boundary pair is joined by a boundary edge, the
/// link condition holds and the worst tetrahedron around them gets better.
fn collapse_short_edges(verts: &[V3], tets: &mut Vec<[u32; 4]>, solid: &Solid) {
    for _pass in 0..3 {
        let faces = boundary_faces(tets);
        let mut bedge: std::collections::HashSet<(u32, u32)> = std::collections::HashSet::new();
        for f in &faces {
            for (i, j) in [(0, 1), (1, 2), (2, 0)] {
                bedge.insert(ek(f[i], f[j]));
            }
        }
        let bset: std::collections::HashSet<u32> = faces.iter().flatten().copied().collect();
        let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut nb: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut hs: HashMap<u32, (f64, u32)> = HashMap::new();
        for (i, t) in tets.iter().enumerate() {
            for k in t {
                vt.entry(*k).or_default().push(i);
            }
            for e in TET_EDGES {
                let l = dist(verts[t[e[0]] as usize], verts[t[e[1]] as usize]);
                for (a, b) in [(t[e[0]], t[e[1]]), (t[e[1]], t[e[0]])] {
                    nb.entry(a).or_default().push(b);
                    let s = hs.entry(a).or_insert((0.0, 0));
                    s.0 += l;
                    s.1 += 1;
                }
            }
        }
        for l in nb.values_mut() {
            l.sort_unstable();
            l.dedup();
        }
        let mean = |v: u32| hs[&v].0 / hs[&v].1 as f64;
        let mut edges: Vec<(f64, u32, u32)> = vec![];
        for (&a, l) in &nb {
            for &b in l {
                if a < b {
                    let d = dist(verts[a as usize], verts[b as usize]);
                    if d < 0.3 * 0.5 * (mean(a) + mean(b)) {
                        edges.push((d, a, b));
                    }
                }
            }
        }
        // and the edges of poorly shaped tetrahedra (three vertices along a curved edge of the solid)
        for t in tets.iter() {
            let p = t.map(|k| verts[k as usize]);
            if tet_quality(p[0], p[1], p[2], p[3]) < 0.15 {
                for e in TET_EDGES {
                    let (a, b) = ek(t[e[0]], t[e[1]]);
                    edges.push((dist(p[e[0]], p[e[1]]), a, b));
                }
            }
        }
        edges.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap().then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        edges.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2);
        let mut on: HashMap<u32, Vec<u16>> = HashMap::new();
        let mut dead = vec![false; tets.len()];
        let mut busy: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut done = 0;
        for (_, a, b) in edges {
            // one collapse per neighbourhood and pass (the adjacency above stays valid)
            if busy.contains(&a) || busy.contains(&b) {
                continue;
            }
            if bset.contains(&a) && bset.contains(&b) && !bedge.contains(&ek(a, b)) {
                continue;
            }
            let shared: Vec<u32> = nb[&a].iter().copied().filter(|k| nb[&b].contains(k)).collect();
            let mut ring: Vec<u32> = vt[&a].iter().filter(|ti| tets[**ti].contains(&b)).flat_map(|ti| tets[*ti]).filter(|k| *k != a && *k != b).collect();
            ring.sort_unstable();
            ring.dedup();
            if shared != ring {
                continue;
            }
            let mut pat = |v: u32| -> Vec<u16> {
                if !bset.contains(&v) {
                    return vec![];
                }
                on.entry(v).or_insert_with(|| bpatches(solid, verts[v as usize], mean(v))).clone()
            };
            let (pa, pb) = (pat(a), pat(b));
            let mut best: Option<(f64, u32, u32)> = None;
            for (v, w, pv, pw) in [(a, b, &pa, &pb), (b, a, &pb, &pa)] {
                if (bset.contains(&v) && !bset.contains(&w)) || !pv.iter().all(|k| pw.contains(k)) {
                    continue;
                }
                let mut q_old = f64::INFINITY;
                let mut q_new = f64::INFINITY;
                for &ti in &vt[&v] {
                    let t = tets[ti];
                    let p = t.map(|k| verts[k as usize]);
                    q_old = q_old.min(tet_quality(p[0], p[1], p[2], p[3]));
                    if t.contains(&w) {
                        continue;
                    }
                    let p = t.map(|k| verts[if k == v { w } else { k } as usize]);
                    q_new = q_new.min(tet_quality(p[0], p[1], p[2], p[3]));
                }
                if q_new > q_old && q_new > 0.02 && best.is_none_or(|bq| q_new > bq.0) {
                    best = Some((q_new, v, w));
                }
            }
            let Some((_, v, w)) = best else { continue };
            for &ti in &vt[&v] {
                if tets[ti].contains(&w) {
                    dead[ti] = true;
                } else {
                    tets[ti] = tets[ti].map(|k| if k == v { w } else { k });
                }
            }
            for k in nb[&v].iter().chain(nb[&w].iter()) {
                busy.insert(*k);
            }
            busy.insert(v);
            busy.insert(w);
            done += 1;
        }
        let mut i = 0;
        tets.retain(|_| {
            i += 1;
            !dead[i - 1]
        });
        if done == 0 {
            break;
        }
    }
}

/// Improves the tetrahedra: interior vertices move towards the centroid of their neighbours,
/// boundary vertices the same way within their surface patch (or along their edge), each move
/// kept only if the worst tetrahedron around the vertex gets better.
fn smooth(verts: &mut [V3], tets: &[[u32; 4]], solid: &Solid) {
    let faces = boundary_faces(tets);
    let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut nb: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, t) in tets.iter().enumerate() {
        for k in t {
            vt.entry(*k).or_default().push(i);
        }
        for e in TET_EDGES {
            nb.entry(t[e[0]]).or_default().push(t[e[1]]);
            nb.entry(t[e[1]]).or_default().push(t[e[0]]);
        }
    }
    let mut bnb: HashMap<u32, Vec<u32>> = HashMap::new();
    for f in &faces {
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    bnb.entry(f[i]).or_default().push(f[j]);
                }
            }
        }
    }
    for l in nb.values_mut().chain(bnb.values_mut()) {
        l.sort_unstable();
        l.dedup();
    }
    let mut ids: Vec<u32> = nb.keys().copied().collect();
    ids.sort_unstable();
    let hl = |verts: &[V3], v: u32| nb[&v].iter().map(|w| dist(verts[*w as usize], verts[v as usize])).sum::<f64>() / nb[&v].len() as f64;
    let mut on: HashMap<u32, Vec<u16>> = HashMap::new();
    for v in bnb.keys() {
        on.insert(*v, bpatches(solid, verts[*v as usize], hl(verts, *v)));
    }
    for _sweep in 0..4 {
        for &v in &ids {
            let x0 = verts[v as usize];
            let target = if let Some(pv) = on.get(&v) {
                // boundary: corners stay, edge and face vertices slide within their patches
                if pv.is_empty() || pv.len() >= 3 {
                    continue;
                }
                let same: Vec<u32> = bnb[&v].iter().copied().filter(|w| pv.iter().all(|k| on[w].contains(k))).collect();
                if same.len() < 2 {
                    continue;
                }
                let c = scale(same.iter().fold([0.0; 3], |a, w| add(a, verts[*w as usize])), 1.0 / same.len() as f64);
                let h = hl(verts, v);
                let Some(x) = solid.project_patches(pv, c, h) else { continue };
                if solid.sdf(x).abs() > 1e-6 * h || dist(x, x0) > 0.5 * h || bpatches(solid, x, h).len() != pv.len() {
                    continue;
                }
                x
            } else {
                scale(nb[&v].iter().fold([0.0; 3], |a, w| add(a, verts[*w as usize])), 1.0 / nb[&v].len() as f64)
            };
            let q0 = star_quality(verts, tets, &vt[&v]);
            verts[v as usize] = target;
            if star_quality(verts, tets, &vt[&v]) <= q0 {
                verts[v as usize] = x0;
            }
        }
    }
}

/// Places the mid-edge nodes of boundary edges of a quadratic tetrahedral mesh on the surface
/// patches shared by both end nodes (on the curve for an edge along a sharp edge of the solid).
fn place_mid_nodes(m: &mut Mesh, solid: &Solid) {
    let mids = m.shape.mid_edges();
    if mids.is_empty() {
        return;
    }
    let nc = m.shape.n_corners();
    let mut on: HashMap<u32, Vec<u16>> = HashMap::new();
    let mut done = vec![false; m.nodes.len()];
    for ei in 0..m.elems.len() {
        for (mi, me) in mids.iter().enumerate() {
            let e = &m.elems[ei];
            let (a, b, c) = (e[me[0]], e[me[1]], e[nc + mi]);
            if done[c as usize] || !m.boundary[c as usize] {
                continue;
            }
            done[c as usize] = true;
            let l = dist(m.nodes[a as usize], m.nodes[b as usize]);
            for k in [a, b] {
                if !on.contains_key(&k) {
                    on.insert(k, bpatches(solid, m.nodes[k as usize], l));
                }
            }
            let ks = common(&on[&a], &on[&b]);
            if ks.is_empty() {
                continue;
            }
            let x0 = m.nodes[c as usize];
            if let Some(x) = solid.project_patches(&ks, x0, l)
                && dist(x, x0) < 0.25 * l
                && solid.sdf(x).abs() < 1e-6 * l
            {
                m.nodes[c as usize] = x;
            }
        }
    }
    // a curved edge must not (nearly) fold an element: det J at every node above 2 % of the
    // straight element, else the edges of that element stay straight
    let mut moved: HashMap<u32, V3> = HashMap::new();
    for e in &m.elems {
        for (mi, me) in mids.iter().enumerate() {
            let c = e[nc + mi];
            let chord = scale(add(m.nodes[e[me[0]] as usize], m.nodes[e[me[1]] as usize]), 0.5);
            if dist(chord, m.nodes[c as usize]) > 0.0 {
                moved.insert(c, chord);
            }
        }
    }
    let mut straight = 0;
    for _ in 0..4 {
        let mut any = false;
        for e in &m.elems {
            let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
            if quad_min_jacobian(&x) > 0.02 {
                continue;
            }
            for mi in 0..mids.len() {
                if let Some(ch) = moved.remove(&e[nc + mi]) {
                    m.nodes[e[nc + mi] as usize] = ch;
                    straight += 1;
                    any = true;
                }
            }
        }
        if !any {
            break;
        }
    }
    if straight > 0 {
        m.warnings.push(format!("{straight} curved boundary edges were left straight: curving them would nearly fold quadratic elements (det J below 2 % of the straight element); refine the mesh near the curved surfaces"));
    }
}

/// Smallest det J of a 10-node tetrahedron at its nodes and centroid, relative to 6·V of its
/// straight-sided corner tetrahedron (1 everywhere for straight edges).
fn tet10_min_jacobian(x: &[V3]) -> f64 {
    let v6 = 6.0 * tet_volume(x[0], x[1], x[2], x[3]);
    if v6 <= 0.0 {
        return 0.0;
    }
    let mut pts: Vec<[f64; 4]> = vec![];
    for i in 0..4 {
        let mut l = [0.0; 4];
        l[i] = 1.0;
        pts.push(l);
    }
    for e in ElemShape::Tet10.mid_edges() {
        let mut l = [0.0; 4];
        l[e[0]] = 0.5;
        l[e[1]] = 0.5;
        pts.push(l);
    }
    pts.push([0.25; 4]);
    let mut worst = f64::INFINITY;
    for l in pts {
        // dN/dL per node, Jacobian columns d x / d L_c − d x / d L_0 (c = 1..3)
        let mut dn = [[0.0f64; 4]; 10];
        for i in 0..4 {
            dn[i][i] = 4.0 * l[i] - 1.0;
        }
        for (k, e) in ElemShape::Tet10.mid_edges().iter().enumerate() {
            dn[4 + k][e[0]] = 4.0 * l[e[1]];
            dn[4 + k][e[1]] = 4.0 * l[e[0]];
        }
        let mut j = [[0.0f64; 3]; 3];
        for n in 0..10 {
            for c in 0..3 {
                let d = dn[n][c + 1] - dn[n][0];
                for r in 0..3 {
                    j[r][c] += x[n][r] * d;
                }
            }
        }
        let det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0]) + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
        worst = worst.min(det / v6);
    }
    worst
}

// ------------------------------------------------------------------ hexahedra

fn hex_mesh(solid: &Solid, p: &MeshParams) -> Result<Mesh, String> {
    let Some(b) = solid.single_box() else { return hex_pillow(solid, p) };
    // a single unrotated box: the exact structured grid
    let h = p.size;
    let (n, o, d) = lattice(b.lo, b.hi, h, true);
    let total = (n[0] + 1) * (n[1] + 1) * (n[2] + 1);
    if total > 3_000_000 {
        return Err(format!("element size {h} is too small for the part (≈{total} grid nodes)"));
    }
    let vid = |i: usize, j: usize, k: usize| ((i * (n[1] + 1) + j) * (n[2] + 1) + k) as u32;
    let mut verts = vec![[0.0; 3]; total];
    for i in 0..=n[0] {
        for j in 0..=n[1] {
            for k in 0..=n[2] {
                verts[vid(i, j, k) as usize] = [o[0] + i as f64 * d[0], o[1] + j as f64 * d[1], o[2] + k as f64 * d[2]];
            }
        }
    }
    let mut elems: Vec<Vec<u32>> = vec![];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                elems.push(vec![vid(i, j, k), vid(i + 1, j, k), vid(i + 1, j + 1, k), vid(i, j + 1, k), vid(i, j, k + 1), vid(i + 1, j, k + 1), vid(i + 1, j + 1, k + 1), vid(i, j + 1, k + 1)]);
            }
        }
    }
    let mut m = Mesh { nodes: verts, elems, shape: ElemShape::Hex8, ..Default::default() };
    m.compact();
    m.finalize();
    Ok(m)
}

/// Corner neighbours of the 8 corners of a hexahedron (Chrono order), right-handed.
const HEX_CORNERS: [[usize; 4]; 8] = [[0, 1, 3, 4], [1, 2, 0, 5], [2, 3, 1, 6], [3, 0, 2, 7], [4, 7, 5, 0], [5, 4, 6, 1], [6, 5, 7, 2], [7, 6, 4, 3]];

/// Smallest scaled Jacobian of a hexahedron: det of the three unit edge vectors at each corner
/// (1 for a cube, ≤ 0 for an inverted corner).
pub fn hex_scaled_jacobian(p: &[V3]) -> f64 {
    HEX_CORNERS
        .iter()
        .map(|c| {
            let (e1, e2, e3) = (sub(p[c[1]], p[c[0]]), sub(p[c[2]], p[c[0]]), sub(p[c[3]], p[c[0]]));
            let l = super::geom::norm(e1) * super::geom::norm(e2) * super::geom::norm(e3);
            if l <= 0.0 { -1.0 } else { dot(e1, cross(e2, e3)) / l }
        })
        .fold(f64::INFINITY, f64::min)
}

/// Smallest det J of a trilinear hexahedron at its 2×2×2 Gauss points relative to the mean (1 for a
/// parallelepiped, ≤ 0 if the element is invalid for integration).
pub fn hex_gauss_jacobian(p: &[V3]) -> f64 {
    let c = [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0f64]];
    let g = 1.0 / 3f64.sqrt();
    let mut dets = [0.0f64; 8];
    for (gi, det) in dets.iter_mut().enumerate() {
        let r = [if gi & 1 == 0 { -g } else { g }, if gi & 2 == 0 { -g } else { g }, if gi & 4 == 0 { -g } else { g }];
        let mut j = [[0.0f64; 3]; 3];
        for n in 0..8 {
            let s = c[n];
            let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
            for k in 0..3 {
                let d = 0.125 * s[k] * f[(k + 1) % 3] * f[(k + 2) % 3];
                for rr in 0..3 {
                    j[rr][k] += p[n][rr] * d;
                }
            }
        }
        *det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0]) + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
    }
    let mean = dets.iter().sum::<f64>() / 8.0;
    if mean <= 0.0 { -1.0 } else { dets.iter().fold(f64::INFINITY, |a, d| a.min(*d)) / mean }
}

/// Faces of a hexahedron (corner indices, outward), as `ElemShape::Hex8.faces()`.
const HEX_FACES: [[usize; 4]; 6] = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];

/// Element quality used by the hexahedral mesher: the smaller of the corner scaled Jacobian and
/// the Gauss-point Jacobian ratio (≤ 0: inverted or flat).
fn hex_quality(x: &[V3]) -> f64 {
    let q = hex_scaled_jacobian(x).min(hex_gauss_jacobian(x));
    if q <= 0.0 { q } else { q.min(hex_gauss27_jacobian(x)) }
}

/// Smallest det J of a trilinear hexahedron at the 3×3×3 Gauss points (the rule of 20-node
/// elements) relative to its mean.
fn hex_gauss27_jacobian(p: &[V3]) -> f64 {
    let c = [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0f64]];
    let g = 0.6f64.sqrt();
    let w = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
    let (mut m, mut vol) = (f64::INFINITY, 0.0);
    for (ia, a) in [-g, 0.0, g].into_iter().enumerate() {
        for (ib, bb) in [-g, 0.0, g].into_iter().enumerate() {
            for (ie, e) in [-g, 0.0, g].into_iter().enumerate() {
                let r = [a, bb, e];
                let mut j = [[0.0f64; 3]; 3];
                for n in 0..8 {
                    let s = c[n];
                    let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
                    for k in 0..3 {
                        let d = 0.125 * s[k] * f[(k + 1) % 3] * f[(k + 2) % 3];
                        for rr in 0..3 {
                            j[rr][k] += p[n][rr] * d;
                        }
                    }
                }
                let det = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0]) + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
                m = m.min(det);
                vol += w[ia] * w[ib] * w[ie] * det;
            }
        }
    }
    if vol <= 0.0 { -1.0 } else { m / (vol / 8.0) }
}

/// Evaluates `f(i)` for `i` in `0..n` on all cores; every result lands at its own index, so the
/// output does not depend on the number of threads.
fn par_map<T: Send + Clone + Default, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism().map(|t| t.get()).unwrap_or(1).min(16);
    if threads <= 1 || n < 2048 {
        return (0..n).map(f).collect();
    }
    let mut out = vec![T::default(); n];
    let chunk = n.div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, part) in out.chunks_mut(chunk).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (k, o) in part.iter_mut().enumerate() {
                    *o = f(ci * chunk + k);
                }
            });
        }
    });
    out
}

/// Compressed adjacency lists: `row(i)` lists the values paired with key `i`, in input order.
struct Csr {
    off: Vec<u32>,
    val: Vec<u32>,
}

impl Csr {
    fn new(n: usize, pairs: &[(u32, u32)]) -> Csr {
        let mut off = vec![0u32; n + 1];
        for (k, _) in pairs {
            off[*k as usize + 1] += 1;
        }
        for i in 0..n {
            off[i + 1] += off[i];
        }
        let mut fill = off.clone();
        let mut val = vec![0u32; pairs.len()];
        for (k, v) in pairs {
            val[fill[*k as usize] as usize] = *v;
            fill[*k as usize] += 1;
        }
        Csr { off, val }
    }
    fn row(&self, i: usize) -> &[u32] {
        &self.val[self.off[i] as usize..self.off[i + 1] as usize]
    }
}

/// The background grid of the hexahedral mesher.
struct Grid {
    n: [usize; 3],
    o: V3,
    d: V3,
}

impl Grid {
    fn vid(&self, i: usize, j: usize, k: usize) -> usize {
        (i * (self.n[1] + 1) + j) * (self.n[2] + 1) + k
    }
    fn cid(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.n[1] + j) * self.n[2] + k
    }
    fn vijk(&self, v: usize) -> [usize; 3] {
        let k = v % (self.n[2] + 1);
        let j = (v / (self.n[2] + 1)) % (self.n[1] + 1);
        [v / ((self.n[1] + 1) * (self.n[2] + 1)), j, k]
    }
    fn cijk(&self, c: usize) -> [usize; 3] {
        [c / (self.n[1] * self.n[2]), (c / self.n[2]) % self.n[1], c % self.n[2]]
    }
    fn at(&self, i: usize, j: usize, k: usize) -> V3 {
        [self.o[0] + i as f64 * self.d[0], self.o[1] + j as f64 * self.d[1], self.o[2] + k as f64 * self.d[2]]
    }
    /// grid vertex of corner `c` (Chrono hexahedron order) of cell (i, j, k)
    fn corner(&self, i: usize, j: usize, k: usize, c: usize) -> usize {
        let (di, dj, dk) = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)][c];
        self.vid(i + di, j + dj, k + dk)
    }
    fn is(&self, core: &[bool], i: i64, j: i64, k: i64) -> bool {
        i >= 0 && j >= 0 && k >= 0 && (i as usize) < self.n[0] && (j as usize) < self.n[1] && (k as usize) < self.n[2] && core[self.cid(i as usize, j as usize, k as usize)]
    }
}

/// Makes the set of core cells manifold: no two cells meeting only along an edge or at a corner,
/// every grid vertex with one face-connected set of core cells and one of other cells around it.
/// The shallowest core cell at an offending vertex is dropped until none is left; only vertices
/// of dropped cells are checked again.
fn manifold_core(g: &Grid, core: &mut [bool], csdf: &[f64]) {
    let nv = (g.n[0] + 1) * (g.n[1] + 1) * (g.n[2] + 1);
    let mut todo: Vec<usize> = (0..nv).collect();
    for _round in 0..200 {
        let mut drop: Vec<usize> = vec![];
        for &v in &todo {
            let [i, j, k] = g.vijk(v).map(|x| x as i64);
            // the 8 cells around grid vertex (i, j, k): bit b = (dx, dy, dz)
            let cells: [(i64, i64, i64); 8] = std::array::from_fn(|b| (i - 1 + (b & 1) as i64, j - 1 + ((b >> 1) & 1) as i64, k - 1 + ((b >> 2) & 1) as i64));
            let inn: [bool; 8] = std::array::from_fn(|b| g.is(core, cells[b].0, cells[b].1, cells[b].2));
            let cnt = inn.iter().filter(|x| **x).count();
            if cnt == 0 || cnt == 8 {
                continue;
            }
            let comps = |want: bool| -> usize {
                let mut seen = [false; 8];
                let mut c = 0;
                for s in 0..8 {
                    if inn[s] != want || seen[s] {
                        continue;
                    }
                    c += 1;
                    let mut st = [0usize; 8];
                    let mut top = 1;
                    st[0] = s;
                    seen[s] = true;
                    while top > 0 {
                        top -= 1;
                        let x = st[top];
                        for bit in [1, 2, 4] {
                            let y = x ^ bit;
                            if inn[y] == want && !seen[y] {
                                seen[y] = true;
                                st[top] = y;
                                top += 1;
                            }
                        }
                    }
                }
                c
            };
            if comps(true) > 1 || comps(false) > 1 {
                // drop the shallowest core cell around the vertex
                let cid = |c: (i64, i64, i64)| g.cid(c.0 as usize, c.1 as usize, c.2 as usize);
                if let Some(s) = (0..8).filter(|s| inn[*s]).max_by(|a, b| csdf[cid(cells[*a])].partial_cmp(&csdf[cid(cells[*b])]).unwrap_or(std::cmp::Ordering::Equal)) {
                    drop.push(cid(cells[s]));
                }
            }
        }
        if drop.is_empty() {
            break;
        }
        drop.sort_unstable();
        drop.dedup();
        todo.clear();
        for &c in &drop {
            core[c] = false;
            let [i, j, k] = g.cijk(c);
            for q in 0..8 {
                todo.push(g.corner(i, j, k, q));
            }
        }
        todo.sort_unstable();
        todo.dedup();
    }
}

/// First point where the ray `x + t·n` (from `x` inside the solid) leaves it, for `t ≤ tmax`:
/// sphere tracing on the signed distance (a lower bound of the distance to the surface for CSG
/// of exact primitive distances), then regula falsi on the crossing.
fn ray_exit(solid: &Solid, x: V3, n: V3, h: f64, tmax: f64) -> Option<V3> {
    let (mut t0, mut f0) = (0.0, solid.sdf(x));
    if f0 >= 0.0 {
        return Some(x);
    }
    while t0 < tmax {
        let t1 = (t0 + (0.9 * -f0).max(0.02 * h)).min(tmax);
        let y = add(x, scale(n, t1));
        let f1 = solid.sdf(y);
        if f1 >= 0.0 {
            return Some(edge_root(solid, add(x, scale(n, t0)), f0, y, f1));
        }
        t0 = t1;
        f0 = f1;
    }
    None
}

/// Surface patch through the boundary point `y` whose normal is closest to the direction `n`; of
/// coincident patches (one plane carrying faces of two primitives) the lowest number, so that
/// neighbouring faces on that plane get the same label.
fn facing_patch(solid: &Solid, y: V3, n: V3, h: f64) -> Option<u16> {
    let ps = solid.patches_at(y, 1e-6 * h);
    let nk: Vec<V3> = ps.iter().map(|k| solid.patch_normal(*k as usize, y, 1e-7 * h)).collect();
    let best = (0..ps.len()).max_by(|a, b| dot(nk[*a], n).abs().partial_cmp(&dot(nk[*b], n).abs()).unwrap_or(std::cmp::Ordering::Equal))?;
    (0..ps.len()).filter(|i| dot(nk[*i], nk[best]).abs() > 0.999).map(|i| ps[i]).min()
}

/// Surface points nearest to `x` (inside the solid) along the 26 directions of the grid (faces,
/// edges and corners of a cube) within `tmax`: (distance, point). A robust stand-in for the closest
/// surface point, which the signed distance of a CSG union does not give inside (it follows the
/// nearest surface of one primitive, which may be buried in another).
fn ray_star(solid: &Solid, x: V3, h: f64, tmax: f64) -> Vec<(f64, V3)> {
    let mut out = vec![];
    for i in -1..=1i32 {
        for j in -1..=1i32 {
            for k in -1..=1i32 {
                if i == 0 && j == 0 && k == 0 {
                    continue;
                }
                let n = unit([i as f64, j as f64, k as f64]);
                if let Some(y) = ray_exit(solid, x, n, h, tmax) {
                    out.push((dist(x, y), y));
                }
            }
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    out
}

/// Surface patch for the boundary face of the core with centre `c` and outward normal `n`: the
/// patch hit by the ray along `n` (within 2.5·`h`), else of the patches hit by rays in the grid
/// directions the one whose normal is closest to `n` and that is near (score
/// |n_k·n| − 0.5·distance/`h`). Coincident patches count as the lowest numbered.
fn face_label(solid: &Solid, c: V3, n: V3, h: f64) -> u16 {
    if let Some(y) = ray_exit(solid, c, n, h, 2.5 * h)
        && let Some(k) = facing_patch(solid, y, n, h)
    {
        return k;
    }
    let mut best: Option<(f64, u16)> = None;
    let mut hits = ray_star(solid, c, h, 4.0 * h);
    if hits.is_empty() {
        hits = ray_star(solid, c, h, 100.0 * h);
    }
    for (dy, y) in hits {
        for k in solid.patches_at(y, 1e-6 * h) {
            let sc = dot(solid.patch_normal(k as usize, y, 1e-7 * h), n).abs() - 0.5 * dy / h;
            if best.is_none_or(|bb| sc > bb.0 + 1e-9) {
                // coincident patches: the lowest number
                let nk = solid.patch_normal(k as usize, y, 1e-7 * h);
                let kk = solid.patches_at(y, 1e-6 * h).into_iter().filter(|j| dot(solid.patch_normal(*j as usize, y, 1e-7 * h), nk).abs() > 0.999).min().unwrap_or(k);
                best = Some((sc, kk));
            }
        }
    }
    best.map(|b| b.1).unwrap_or(0)
}

/// Do patches `a` and `b` meet smoothly near `x` (a tangent junction, a round meeting a plane, or
/// coincident patches: normals within 15°), so that a node on both is a surface node, not an
/// edge node?
fn smooth_join(solid: &Solid, a: u16, b: u16, x: V3, h: f64) -> bool {
    let Some(pa) = solid.project_patches(&[a], x, h) else { return false };
    if dist(pa, x) > 3.0 * h || solid.patch_value(b as usize, pa).abs() > 0.25 * h {
        return false;
    }
    let (na, nb) = (solid.patch_normal(a as usize, pa, 1e-7 * h), solid.patch_normal(b as usize, pa, 1e-7 * h));
    dot(na, nb).abs() > 15f64.to_radians().cos()
}

/// Surface patches `ls` (sorted) of the faces around a boundary node at `x`, grouped into smooth
/// surfaces (`smooth_join`).
fn patch_groups(solid: &Solid, x: V3, ls: &[u16], h: f64) -> Vec<Vec<u16>> {
    let mut grp: Vec<Vec<u16>> = vec![];
    for &a in ls {
        let hit: Vec<usize> = (0..grp.len()).filter(|gi| grp[*gi].iter().any(|b| smooth_join(solid, a, *b, x, h))).collect();
        if hit.is_empty() {
            grp.push(vec![a]);
        } else {
            let mut g = vec![a];
            for gi in hit.iter().rev() {
                g.extend(grp.remove(*gi));
            }
            g.sort_unstable();
            grp.push(g);
        }
    }
    grp.sort();
    grp
}

/// Where a boundary node of the hexahedral mesh may be: anywhere (interior), on one smooth
/// surface (one patch, or patches meeting smoothly), on the curve where two such surfaces meet
/// (a sharp edge of the solid), or fixed (a corner of the solid).
#[derive(Clone, Debug, Default, PartialEq)]
enum Ent {
    #[default]
    Free,
    Surf(Vec<u16>),
    Curve(Vec<u16>, Vec<u16>),
    Fixed,
}

/// Point of the entity nearest to `y` (Gauss–Newton projection onto the patches), on the true
/// surface and within 2·`h` of `y`; None if there is none.
fn place(solid: &Solid, h: f64, ent: &Ent, y: V3) -> Option<V3> {
    place_on(solid, h, ent, y, false)
}

/// `place`, and an edge node only where both patches bound the solid near the point (not where
/// one of them runs on buried inside the solid, past a tangent junction).
fn place_strict(solid: &Solid, h: f64, ent: &Ent, y: V3) -> Option<V3> {
    place_on(solid, h, ent, y, true)
}

fn place_on(solid: &Solid, h: f64, ent: &Ent, y: V3, strict: bool) -> Option<V3> {
    // on the true surface, and on the part of each patch that belongs to its primitive (not on
    // the extension of a face plane or of an intersection curve)
    let ok = |z: V3, ks: &[u16]| {
        solid.sdf(z).abs() <= 1e-6 * h && dist(z, y) <= 2.0 * h && {
            let at = solid.patches_at(z, 1e-6 * h);
            ks.iter().all(|k| at.contains(k))
        }
    };
    match ent {
        Ent::Free => Some(y),
        Ent::Fixed => None,
        Ent::Surf(g) => {
            if g.len() == 1 {
                let z = solid.project_patches(g, y, h)?;
                ok(z, g).then_some(z)
            } else {
                let z = solid.project(y, h);
                ok(z, &[]).then_some(z)
            }
        }
        Ent::Curve(g1, g2) => {
            let mut best: Option<(f64, V3)> = None;
            for a in g1 {
                for b in g2 {
                    let ks = if a < b { [*a, *b] } else { [*b, *a] };
                    let Some(z0) = solid.project_patches(&ks, y, h) else { continue };
                    // past the end of the edge (the intersection curve goes on beyond a corner
                    // of the solid): along the curve back onto the edge
                    let t = unit(cross(solid.patch_normal(ks[0] as usize, z0, 1e-7 * h), solid.patch_normal(ks[1] as usize, z0, 1e-7 * h)));
                    for s in [0.0, 0.1, -0.1, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0] {
                        if let Some(z) = if s == 0.0 { Some(z0) } else { solid.project_patches(&ks, add(z0, scale(t, s * h)), h) }
                            && ok(z, &ks)
                            && (!strict || (genuine(solid, ks[0], z, &ks[1..], h) && genuine(solid, ks[1], z, &ks[..1], h)))
                        {
                            if best.is_none_or(|bb| dist(z, y) < bb.0) {
                                best = Some((dist(z, y), z));
                            }
                            break;
                        }
                    }
                }
            }
            best.map(|b| b.1)
        }
    }
}

/// Corner of the solid where three of the smooth surfaces `groups` meet, nearest to `y`.
fn corner_point(solid: &Solid, h: f64, groups: &[Vec<u16>], y: V3) -> Option<V3> {
    let mut best: Option<(f64, V3)> = None;
    for i in 0..groups.len() {
        for j in i + 1..groups.len() {
            for k in j + 1..groups.len() {
                for a in &groups[i] {
                    for b in &groups[j] {
                        for c in &groups[k] {
                            let mut ks = [*a, *b, *c];
                            ks.sort_unstable();
                            if let Some(z) = solid.project_patches(&ks, y, h)
                                && solid.sdf(z).abs() <= 1e-6 * h
                                && dist(z, y) <= 2.0 * h
                                && {
                                    let at = solid.patches_at(z, 1e-6 * h);
                                    ks.iter().all(|k| at.contains(k))
                                }
                                && (0..3).all(|i| genuine(solid, ks[i], z, &[ks[(i + 1) % 3], ks[(i + 2) % 3]], h))
                                && best.is_none_or(|bb| dist(z, y) < bb.0)
                            {
                                best = Some((dist(z, y), z));
                            }
                        }
                    }
                }
            }
        }
    }
    best.map(|b| b.1)
}

/// Directions in which a node on `ent` at `x` may move (orthonormal).
fn ent_basis(solid: &Solid, h: f64, ent: &Ent, x: V3) -> Vec<V3> {
    let plane = |n: V3| {
        let u = unit(cross(n, if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
        vec![u, cross(n, u)]
    };
    match ent {
        Ent::Free => vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        Ent::Fixed => vec![],
        Ent::Surf(g) => plane(if g.len() == 1 { solid.patch_normal(g[0] as usize, x, 1e-7 * h) } else { unit(solid.grad(x, 1e-4 * h)) }),
        Ent::Curve(g1, g2) => {
            for a in g1 {
                for b in g2 {
                    if solid.patch_value(*a as usize, x).abs() <= 1e-5 * h && solid.patch_value(*b as usize, x).abs() <= 1e-5 * h {
                        let t = cross(solid.patch_normal(*a as usize, x, 1e-7 * h), solid.patch_normal(*b as usize, x, 1e-7 * h));
                        if norm(t) > 1e-3 {
                            return vec![unit(t)];
                        }
                    }
                }
            }
            vec![]
        }
    }
}

/// Hexahedral mesh under construction: nodes, elements, and the boundary faces (element, face
/// of `HEX_FACES`) with the surface patch each lies on.
#[derive(Clone)]
struct HexBuild {
    nodes: Vec<V3>,
    elems: Vec<[u32; 8]>,
    outer: Vec<(u32, u8)>,
    label: Vec<u16>,
    /// patches near each boundary face of the pillow layer (the labels it may take)
    cand: Vec<Vec<u16>>,
}

impl HexBuild {
    fn quad(&self, i: usize) -> [u32; 4] {
        let (e, f) = self.outer[i];
        HEX_FACES[f as usize].map(|c| self.elems[e as usize][c])
    }
    /// boundary faces around every node
    fn node_quads(&self) -> Csr {
        let mut pairs = Vec::with_capacity(4 * self.outer.len());
        for i in 0..self.outer.len() {
            for v in self.quad(i) {
                pairs.push((v, i as u32));
            }
        }
        Csr::new(self.nodes.len(), &pairs)
    }
    /// the two boundary faces on each boundary edge (sorted node pair)
    fn edge_quads(&self) -> HashMap<(u32, u32), [u32; 2]> {
        let mut m: HashMap<(u32, u32), [u32; 2]> = HashMap::with_capacity(2 * self.outer.len());
        for i in 0..self.outer.len() {
            let q = self.quad(i);
            for k in 0..4 {
                let e = ek(q[k], q[(k + 1) % 4]);
                m.entry(e).and_modify(|x| x[1] = i as u32).or_insert([i as u32, u32::MAX]);
            }
        }
        m
    }
    /// elements around every node
    fn node_elems(&self) -> Csr {
        let mut pairs = Vec::with_capacity(8 * self.elems.len());
        for (ei, e) in self.elems.iter().enumerate() {
            for v in e {
                pairs.push((*v, ei as u32));
            }
        }
        Csr::new(self.nodes.len(), &pairs)
    }
    /// boundary nodes, sorted
    fn surface_nodes(&self) -> Vec<u32> {
        let mut s: Vec<u32> = (0..self.outer.len()).flat_map(|i| self.quad(i)).collect();
        s.sort_unstable();
        s.dedup();
        s
    }
    fn elem_x(&self, e: usize) -> [V3; 8] {
        self.elems[e].map(|k| self.nodes[k as usize])
    }
}

/// Topology of the surface patches around a boundary node: the patch groups (smooth surfaces) of
/// its faces, the group of each face around it, and the number of boundary edges at the node that
/// separate two groups (a node on a sharp edge has 2, a corner of the solid 3; more means the
/// groups do not form one fan each around the node).
struct NodePatches {
    groups: Vec<Vec<u16>>,
    quads: Vec<(u32, usize)>,
    trans: usize,
}

fn node_patches(b: &HexBuild, nq: &Csr, eq: &HashMap<(u32, u32), [u32; 2]>, solid: &Solid, h: f64, v: u32) -> NodePatches {
    let row = nq.row(v as usize);
    let mut ls: Vec<u16> = row.iter().map(|q| b.label[*q as usize]).collect();
    ls.sort_unstable();
    ls.dedup();
    let groups = if ls.len() == 1 { vec![ls] } else { patch_groups(solid, b.nodes[v as usize], &ls, h) };
    let gi = |l: u16| groups.iter().position(|g| g.contains(&l)).unwrap_or(0);
    let quads: Vec<(u32, usize)> = row.iter().map(|q| (*q, gi(b.label[*q as usize]))).collect();
    let mut trans = 0;
    if groups.len() > 1 {
        for &q in row {
            let c = b.quad(q as usize);
            let k = c.iter().position(|x| *x == v).unwrap_or(0);
            // count each boundary edge at v once: from the first of its two faces
            for w in [c[(k + 1) % 4], c[(k + 3) % 4]] {
                if let Some(pq) = eq.get(&ek(v, w))
                    && pq[0] == q
                    && pq[1] != u32::MAX
                    && gi(b.label[pq[0] as usize]) != gi(b.label[pq[1] as usize])
                {
                    trans += 1;
                }
            }
        }
    }
    NodePatches { groups, quads, trans }
}

/// The boundary faces sharing an edge with face `qi`.
fn quad_neighbours(b: &HexBuild, eq: &HashMap<(u32, u32), [u32; 2]>, qi: usize) -> [u32; 4] {
    let c = b.quad(qi);
    std::array::from_fn(|k| {
        eq.get(&ek(c[k], c[(k + 1) % 4])).map(|pq| if pq[0] as usize == qi { pq[1] } else { pq[0] }).unwrap_or(u32::MAX)
    })
}

/// Makes the patch labels of the boundary faces consistent: no face surrounded on three sides
/// by one other patch, and around every node the faces of each smooth surface form one fan, with
/// the sharp edge (corner) where they meet near the node. Offending faces take the label of their
/// neighbours. Returns the number of nodes still in conflict.
fn fix_labels(b: &mut HexBuild, solid: &Solid, h: f64) -> usize {
    let nq = b.node_quads();
    let eq = b.edge_quads();
    let sv = b.surface_nodes();
    let mut conflicts = 0;
    // every face may change its label a few times only (no runaway relabelling)
    let mut flips = vec![0u8; b.outer.len()];
    let lim = 4u8;
    for _it in 0..40 {
        let mut changed = false;
        for qi in 0..b.outer.len() {
            let nb = quad_neighbours(b, &eq, qi);
            let mut best: Option<(usize, u16)> = None;
            for &x in &nb {
                if x == u32::MAX {
                    continue;
                }
                let l = b.label[x as usize];
                let c = nb.iter().filter(|y| **y != u32::MAX && b.label[**y as usize] == l).count();
                if l != b.label[qi] && c >= 3 && best.is_none_or(|bb| c > bb.0 || (c == bb.0 && l < bb.1)) {
                    best = Some((c, l));
                }
            }
            if let Some((_, l)) = best
                && flips[qi] < lim
                && b.cand[qi].contains(&l)
            {
                b.label[qi] = l;
                flips[qi] += 1;
                changed = true;
            }
        }
        conflicts = 0;
        for &v in &sv {
            let np = node_patches(b, &nq, &eq, solid, h, v);
            let ng = np.groups.len();
            if ng < 2 {
                continue;
            }
            let x = b.nodes[v as usize];
            let placeable = if ng == 2 { place_strict(solid, h, &Ent::Curve(np.groups[0].clone(), np.groups[1].clone()), x).is_some() } else { corner_point(solid, h, &np.groups, x).is_some() };
            if np.trans == ng && placeable {
                continue;
            }
            conflicts += 1;
            // the least frequent label around the node gives way
            let mut cnt: Vec<(usize, u16)> = vec![];
            for (q, _) in &np.quads {
                let l = b.label[*q as usize];
                match cnt.iter_mut().find(|c| c.1 == l) {
                    Some(c) => c.0 += 1,
                    None => cnt.push((1, l)),
                }
            }
            cnt.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
            let m = cnt[0].1;
            let major = cnt.last().map(|c| c.1).unwrap_or(m);
            for (q, _) in &np.quads {
                if b.label[*q as usize] != m || flips[*q as usize] >= lim {
                    continue;
                }
                let nb = quad_neighbours(b, &eq, *q as usize);
                let mut tally: Vec<(usize, u16)> = vec![];
                for y in nb.iter().filter(|y| **y != u32::MAX) {
                    let l = b.label[*y as usize];
                    if l == m {
                        continue;
                    }
                    match tally.iter_mut().find(|c| c.1 == l) {
                        Some(c) => c.0 += 1,
                        None => tally.push((1, l)),
                    }
                }
                tally.retain(|t| b.cand[*q as usize].contains(&t.1));
                tally.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                let nl = tally.first().map(|t| t.1).unwrap_or(major);
                if !b.cand[*q as usize].contains(&nl) {
                    continue;
                }
                b.label[*q as usize] = nl;
                flips[*q as usize] += 1;
                changed = true;
            }
        }
        // edges with both ends on one edge curve of the solid must separate its two surfaces (a
        // face between two such edges of the same surface would be flat)
        let groups: HashMap<u32, Vec<Vec<u16>>> = sv.iter().map(|v| (*v, node_patches(b, &nq, &eq, solid, h, *v).groups)).collect();
        let mut edges: Vec<((u32, u32), [u32; 2])> = eq.iter().map(|(k, v)| (*k, *v)).collect();
        edges.sort_unstable();
        for ((u, w), pq) in edges {
            if pq[1] == u32::MAX {
                continue;
            }
            let (gu, gw) = (&groups[&u], &groups[&w]);
            if gu.len() < 2 || gw.len() < 2 {
                continue;
            }
            let shared: Vec<&Vec<u16>> = gu.iter().filter(|g| gw.iter().any(|x| x.iter().any(|l| g.contains(l)))).collect();
            if shared.len() < 2 {
                continue;
            }
            let (l1, l2) = (b.label[pq[0] as usize], b.label[pq[1] as usize]);
            let g1 = shared.iter().position(|g| g.contains(&l1));
            let g2 = shared.iter().position(|g| g.contains(&l2));
            if g1.is_none() || g1 != g2 {
                continue;
            }
            // both faces (a strip along the curve, or a face folded onto it) go to the other
            // surface; the faces of a strip flip together
            let Some(other) = shared.iter().find(|g| !g.contains(&l1)) else { continue };
            for q in pq {
                if flips[q as usize] >= lim {
                    continue;
                }
                let nb = quad_neighbours(b, &eq, q as usize);
                let Some(pick) = other.iter().copied().filter(|l| b.cand[q as usize].contains(l)).max_by_key(|l| (nb.iter().filter(|y| **y != u32::MAX && b.label[**y as usize] == *l).count(), std::cmp::Reverse(*l))) else { continue };
                b.label[q as usize] = pick;
                flips[q as usize] += 1;
                changed = true;
            }
            conflicts += 1;
        }
        if !changed {
            break;
        }
    }
    conflicts
}

/// Angle that patch `g` spans around the corner `p` of the solid between its edges with patches
/// `a` and `b` (in (0, 2π): above π at a reflex corner); None if an edge is not found.
fn sector_angle(solid: &Solid, h: f64, p: V3, g: u16, a: u16, b: u16) -> Option<f64> {
    let eps = 0.1 * h;
    let on = |z: V3, ks: &[u16]| solid.sdf(z).abs() <= 1e-6 * h && {
        let at = solid.patches_at(z, 1e-6 * h);
        ks.iter().all(|k| at.contains(k))
    };
    let ng = solid.patch_normal(g as usize, p, 1e-7 * h);
    // direction of the edge between g and o leaving the corner
    let edge = |o: u16| -> Option<V3> {
        let t = cross(ng, solid.patch_normal(o as usize, p, 1e-7 * h));
        if norm(t) < 1e-6 {
            return None;
        }
        let t = unit(t);
        let ks = if g < o { [g, o] } else { [o, g] };
        [t, scale(t, -1.0)].into_iter().find(|d| solid.project_patches(&ks, add(p, scale(*d, eps)), h).is_some_and(|z| on(z, &ks)))
    };
    let (t1, t2) = (edge(a)?, edge(b)?);
    let th0 = dot(t1, t2).clamp(-1.0, 1.0).acos();
    let m = if norm(add(t1, t2)) > 1e-6 { unit(add(t1, t2)) } else { unit(cross(ng, t1)) };
    // the patch covers the bisector of the two edges: the smaller angle, else the reflex one
    let inside = [m, scale(m, -1.0)].map(|d| solid.project_patches(&[g], add(p, scale(d, eps)), h).is_some_and(|z| on(z, &[g])));
    Some(if inside[0] && !inside[1] { th0.max(1e-3) } else if inside[1] && !inside[0] { 2.0 * std::f64::consts::PI - th0 } else { th0.max(std::f64::consts::PI) })
}

/// Labels whose chart (faces of one smooth surface) has a single face at a node on a sharp edge:
/// that face has three corners on the edge curve, an angle of nearly 180°, and its hexahedron a
/// flat corner. A sheet of hexahedra inserted under the chart (`insert_sheet`) gives every node of
/// its boundary two faces of the chart.
fn deficient_labels(b: &HexBuild, solid: &Solid, h: f64) -> Vec<u16> {
    let nq = b.node_quads();
    let eq = b.edge_quads();
    let mut out: Vec<u16> = vec![];
    for v in b.surface_nodes() {
        let np = node_patches(b, &nq, &eq, solid, h, v);
        let ng = np.groups.len();
        if ng < 2 || np.trans != ng {
            continue;
        }
        for g in 0..ng {
            let qs: Vec<u32> = np.quads.iter().filter(|q| q.1 == g).map(|q| q.0).collect();
            if qs.len() != 1 {
                continue;
            }
            if ng >= 3 {
                // a corner of the solid: one face is enough unless the surface spans more than
                // 150° around it there (a reflex corner, or a corner on a smooth edge)
                let q = qs[0] as usize;
                let c = b.quad(q);
                let k = c.iter().position(|x| *x == v).unwrap_or(0);
                let other = |w: u32| -> Option<u16> {
                    let pq = eq.get(&ek(v, w))?;
                    let o = if pq[0] as usize == q { pq[1] } else { pq[0] };
                    (o != u32::MAX).then(|| b.label[o as usize])
                };
                let (Some(la), Some(lz)) = (other(c[(k + 3) % 4]), other(c[(k + 1) % 4])) else { continue };
                let p = corner_point(solid, h, &np.groups, b.nodes[v as usize]).unwrap_or(b.nodes[v as usize]);
                let th = sector_angle(solid, h, p, b.label[q], la, lz).unwrap_or(0.0);
                if th < 150f64.to_radians() {
                    continue;
                }
            }
            out.push(b.label[qs[0] as usize]);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Pillowing (Mitchell & Tautges 1995) of the shrink set of hexahedra with a boundary face
/// labelled `lab`: the nodes on the faces between the set and the other hexahedra are duplicated
/// (the copies, moved a little into the set, go to the set), and every such face becomes a new
/// hexahedron between the copies and the originals. Its faces on the surface (along the boundary
/// of the chart) are labelled `lab`.
fn insert_sheet(b: &mut HexBuild, lab: u16) {
    let ne = b.elems.len();
    let mut in_s = vec![false; ne];
    for (i, (e, _)) in b.outer.iter().enumerate() {
        if b.label[i] == lab {
            in_s[*e as usize] = true;
        }
    }
    let ns = b.node_elems();
    let key = |f: [u32; 4]| {
        let mut k = f;
        k.sort_unstable();
        k
    };
    // faces of the set shared with a hexahedron outside it
    let mut iface: Vec<(u32, u8)> = vec![];
    for e in 0..ne {
        if !in_s[e] {
            continue;
        }
        for (fi, f) in HEX_FACES.iter().enumerate() {
            let fv = f.map(|c| b.elems[e][c]);
            let k = key(fv);
            let other = ns.row(fv[0] as usize).iter().copied().find(|&e2| e2 as usize != e && HEX_FACES.iter().any(|g| key(g.map(|c| b.elems[e2 as usize][c])) == k));
            if let Some(e2) = other
                && !in_s[e2 as usize]
            {
                iface.push((e as u32, fi as u8));
            }
        }
    }
    if iface.is_empty() {
        return;
    }
    // copies of the interface nodes, a quarter of the way to the centre of the set around them
    // (on the surface: to the centre of the faces of the chart around them)
    let mut dup = vec![u32::MAX; b.nodes.len()];
    let mut ids: Vec<u32> = iface.iter().flat_map(|(e, f)| HEX_FACES[*f as usize].map(|c| b.elems[*e as usize][c])).collect();
    ids.sort_unstable();
    ids.dedup();
    let mut chart_c: HashMap<u32, (V3, usize)> = HashMap::new();
    for i in 0..b.outer.len() {
        if b.label[i] == lab {
            let q = b.quad(i);
            let fc = scale(q.iter().fold([0.0; 3], |a, v| add(a, b.nodes[*v as usize])), 0.25);
            for v in q {
                let e = chart_c.entry(v).or_insert(([0.0; 3], 0));
                e.0 = add(e.0, fc);
                e.1 += 1;
            }
        }
    }
    for v in ids {
        let (mut c, mut k) = chart_c.get(&v).copied().unwrap_or(([0.0; 3], 0));
        if k == 0 {
            for e in ns.row(v as usize) {
                if in_s[*e as usize] {
                    let x = b.elem_x(*e as usize);
                    c = add(c, scale(x.iter().fold([0.0; 3], |a, y| add(a, *y)), 0.125));
                    k += 1;
                }
            }
        }
        let x = b.nodes[v as usize];
        let y = if k > 0 { add(x, scale(sub(scale(c, 1.0 / k as f64), x), 0.25)) } else { x };
        dup[v as usize] = b.nodes.len() as u32;
        b.nodes.push(y);
    }
    let first_new = b.elems.len();
    for (e, f) in &iface {
        let fv = HEX_FACES[*f as usize].map(|c| b.elems[*e as usize][c]);
        b.elems.push([dup[fv[0] as usize], dup[fv[1] as usize], dup[fv[2] as usize], dup[fv[3] as usize], fv[0], fv[1], fv[2], fv[3]]);
    }
    for e in 0..ne {
        if in_s[e] {
            for k in 0..8 {
                let v = b.elems[e][k] as usize;
                if dup[v] != u32::MAX {
                    b.elems[e][k] = dup[v];
                }
            }
        }
    }
    // side faces of the new hexahedra not shared with another new one lie on the surface
    let mut cnt: HashMap<[u32; 4], (u32, (u32, u8))> = HashMap::new();
    for e in first_new..b.elems.len() {
        for fi in 2..6 {
            let fv = HEX_FACES[fi].map(|c| b.elems[e][c]);
            cnt.entry(key(fv)).and_modify(|x| x.0 += 1).or_insert((1, (e as u32, fi as u8)));
        }
    }
    let mut new: Vec<(u32, u8)> = cnt.values().filter(|x| x.0 == 1).map(|x| x.1).collect();
    new.sort_unstable();
    for f in new {
        b.outer.push(f);
        b.label.push(lab);
        b.cand.push(vec![lab]);
    }
}

/// Natural-coordinate gradients of the 8 trilinear shape functions at the 8 corners and at the
/// 2×2×2 Gauss points of a hexahedron.
fn hex_sample_grads() -> [[[f64; 3]; 8]; 16] {
    let c = [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0f64]];
    let g = 1.0 / 3f64.sqrt();
    let mut out = [[[0.0; 3]; 8]; 16];
    for (k, o) in out.iter_mut().enumerate() {
        let r = if k < 8 { c[k] } else { c[k - 8].map(|x| x * g) };
        for n in 0..8 {
            let s = c[n];
            let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
            for a in 0..3 {
                o[n][a] = 0.125 * s[a] * f[(a + 1) % 3] * f[(a + 2) % 3];
            }
        }
    }
    out
}

/// Regularized shape measure of a Jacobian matrix `j` (scaled so that a cube of the target size
/// has `j = I`): η = |J|²_F / (3·h(σ)^(2/3)), σ = det J, h(σ) = (σ + √(σ² + 4δ²))/2 (Escobar et
/// al. 2003, "Simultaneous untangling and smoothing of tetrahedral meshes", CMAME 192, eqs. 6–10,
/// applied to the corner and Gauss-point Jacobians of hexahedra as in Knupp 2000). η ≥ 1, equal to
/// 1 for a cube; with δ = 0 it is a barrier (infinite for σ ≤ 0), with δ > 0 it is finite for
/// inverted elements and their minimization untangles them. Returns η and dη/dJ.
fn eta(j: &[[f64; 3]; 3], d2: f64, grad: bool) -> (f64, [[f64; 3]; 3]) {
    let cof = [
        [j[1][1] * j[2][2] - j[1][2] * j[2][1], j[1][2] * j[2][0] - j[1][0] * j[2][2], j[1][0] * j[2][1] - j[1][1] * j[2][0]],
        [j[0][2] * j[2][1] - j[0][1] * j[2][2], j[0][0] * j[2][2] - j[0][2] * j[2][0], j[0][1] * j[2][0] - j[0][0] * j[2][1]],
        [j[0][1] * j[1][2] - j[0][2] * j[1][1], j[0][2] * j[1][0] - j[0][0] * j[1][2], j[0][0] * j[1][1] - j[0][1] * j[1][0]],
    ];
    let s = j[0][0] * cof[0][0] + j[0][1] * cof[0][1] + j[0][2] * cof[0][2];
    let f: f64 = j.iter().flatten().map(|x| x * x).sum();
    let root = (s * s + 4.0 * d2).sqrt();
    let hs = 0.5 * (s + root);
    if !(hs > 1e-300) {
        return (f64::INFINITY, [[0.0; 3]; 3]);
    }
    let h23 = hs.cbrt().powi(2);
    let shape = f / (3.0 * h23);
    let e = shape + SIZE_WEIGHT * (1.0 / hs + hs);
    if !grad {
        return (e, [[0.0; 3]; 3]);
    }
    let hp = if root > 0.0 { 0.5 * (1.0 + s / root) } else { 1.0 };
    let a = 2.0 / (3.0 * h23);
    let b = (2.0 / 3.0 * shape / hs - SIZE_WEIGHT * (1.0 - 1.0 / (hs * hs))) * hp;
    let mut de = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            de[r][c] = a * j[r][c] - b * cof[r][c];
        }
    }
    (e, de)
}

/// Elements below this quality (`hex_quality`) have their nodes relaxed; the others (most of
/// the layer on flat faces, all of the core) are left as they are.
const RELAX_BELOW: f64 = 0.5;

/// Weight of the size term κ·(1/h(σ) + h(σ)) added to the shape measure in `eta` (minimal for
/// elements of the target size; keeps elements from collapsing while surface nodes slide).
const SIZE_WEIGHT: f64 = 0.05;

/// Node relaxation of a hexahedral mesh: minimizes the sum of `eta` over the corner and Gauss
/// point Jacobians of the elements around one node at a time.
struct Relax<'a> {
    elems: &'a [[u32; 8]],
    ne: &'a Csr,
    g: [[[f64; 3]; 8]; 16],
    /// 2 / target size (natural coordinates span 2)
    s: f64,
}

impl Relax<'_> {
    /// Objective of the elements around `v` with `v` at `x`, and its gradient with respect to `x`.
    fn eval(&self, nodes: &[V3], v: u32, x: V3, d2: f64, grad: bool) -> (f64, V3) {
        let (mut f, mut gr) = (0.0, [0.0; 3]);
        for &e in self.ne.row(v as usize) {
            let el = &self.elems[e as usize];
            let p: [V3; 8] = std::array::from_fn(|k| if el[k] == v { x } else { nodes[el[k] as usize] });
            for gk in &self.g {
                let mut j = [[0.0f64; 3]; 3];
                for n in 0..8 {
                    for r in 0..3 {
                        for c in 0..3 {
                            j[r][c] += p[n][r] * gk[n][c];
                        }
                    }
                }
                for row in j.iter_mut() {
                    for x in row.iter_mut() {
                        *x *= self.s;
                    }
                }
                let (e, de) = eta(&j, d2, grad);
                f += e;
                if !f.is_finite() {
                    return (f64::INFINITY, [0.0; 3]);
                }
                if grad {
                    for n in 0..8 {
                        if el[n] == v {
                            for r in 0..3 {
                                gr[r] += self.s * (de[r][0] * gk[n][0] + de[r][1] * gk[n][1] + de[r][2] * gk[n][2]);
                            }
                        }
                    }
                }
            }
        }
        (f, gr)
    }

    /// Smallest det J (scaled) at the samples of the elements around `v`.
    fn min_det(&self, nodes: &[V3], v: u32) -> f64 {
        let mut m = f64::INFINITY;
        for &e in self.ne.row(v as usize) {
            let p = self.elems[e as usize].map(|k| nodes[k as usize]);
            for gk in &self.g {
                let mut j = [[0.0f64; 3]; 3];
                for n in 0..8 {
                    for r in 0..3 {
                        for c in 0..3 {
                            j[r][c] += p[n][r] * gk[n][c] * self.s;
                        }
                    }
                }
                let d = j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0]) + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]);
                m = m.min(d);
            }
        }
        m
    }

    /// One damped Newton step of node `v` within its entity (Hessian by differences of the
    /// analytic gradient in the allowed directions, backtracking line search with the node
    /// projected back onto its entity). True if the node moved.
    fn step(&self, nodes: &mut [V3], v: u32, ent: &Ent, solid: &Solid, h: f64) -> bool {
        let x0 = nodes[v as usize];
        let basis = ent_basis(solid, h, ent, x0);
        let m = basis.len();
        if m == 0 {
            return false;
        }
        // regularization only where an element around the node is (nearly) inverted
        let eps = 0.01;
        let sm = self.min_det(nodes, v);
        let d2 = if sm < eps { eps * (eps - sm) } else { 0.0 };
        let (f0, g0) = self.eval(nodes, v, x0, d2, true);
        if !f0.is_finite() {
            return false;
        }
        let gr: Vec<f64> = basis.iter().map(|b| dot(*b, g0)).collect();
        let gn = gr.iter().map(|x| x * x).sum::<f64>().sqrt();
        if gn * h < 1e-10 * f0 {
            return false;
        }
        let fd = 1e-5 * h;
        let mut hm = [[0.0f64; 3]; 3];
        for i in 0..m {
            let (_, gi) = self.eval(nodes, v, add(x0, scale(basis[i], fd)), d2, true);
            for k in 0..m {
                hm[k][i] = (dot(basis[k], gi) - gr[k]) / fd;
            }
        }
        for i in 0..m {
            for k in 0..i {
                let a = 0.5 * (hm[i][k] + hm[k][i]);
                hm[i][k] = a;
                hm[k][i] = a;
            }
        }
        // Levenberg damping until the reduced Hessian is positive definite (Cholesky)
        let tr = (0..m).map(|i| hm[i][i].abs()).sum::<f64>() / m as f64;
        let mut mu = 0.0;
        let dir = loop {
            let mut a = hm;
            for i in 0..m {
                a[i][i] += mu;
            }
            if let Some(x) = chol_solve(&a, &gr, m) {
                break x;
            }
            mu = if mu == 0.0 { 1e-6 * tr.max(1e-30) } else { mu * 10.0 };
            if mu > 1e12 * tr.max(1e-30) {
                return false;
            }
        };
        let mut st = [0.0; 3];
        for i in 0..m {
            st = sub(st, scale(basis[i], dir[i]));
        }
        let l = norm(st);
        if l > 0.3 * h {
            st = scale(st, 0.3 * h / l);
        }
        for a in [1.0, 0.5, 0.25, 0.1] {
            let Some(y) = place(solid, h, ent, add(x0, scale(st, a))) else { continue };
            let (f, _) = self.eval(nodes, v, y, d2, false);
            if f < f0 - 1e-12 * f0.abs() {
                nodes[v as usize] = y;
                return true;
            }
        }
        false
    }
}

/// Solves the symmetric positive definite m×m system a·x = b (Cholesky); None if not positive.
fn chol_solve(a: &[[f64; 3]; 3], b: &[f64], m: usize) -> Option<[f64; 3]> {
    let mut l = [[0.0f64; 3]; 3];
    for i in 0..m {
        for j in 0..=i {
            let s = a[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j {
                if !(s > 0.0) {
                    return None;
                }
                l[i][i] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = [0.0; 3];
    for i in 0..m {
        y[i] = (b[i] - (0..i).map(|k| l[i][k] * y[k]).sum::<f64>()) / l[i][i];
    }
    let mut x = [0.0; 3];
    for i in (0..m).rev() {
        x[i] = (y[i] - (i + 1..m).map(|k| l[k][i] * x[k]).sum::<f64>()) / l[i][i];
    }
    Some(x)
}

/// Hexahedra of a CSG solid by a boundary layer on a grid ("pillowing"), after Maréchal 2009
/// ("Advances in octree-based all-hexahedral mesh generation: handling sharp features", IMR 18)
/// and Gao et al. 2019 ("Feature preserving octree-based hexahedral meshing", CGF 38(5)):
///
/// 1. the grid cells well inside the solid (all corners deeper than 0.4·`size`) form a core, made
///    manifold (no two cells meeting only along an edge or at a corner);
/// 2. one layer of hexahedra joins every boundary face of the core to its image on the surface
///    (the core vertices moved along their normals onto the surface);
/// 3. every surface face is labelled with the surface patch (box face, cylinder side or cap, ...)
///    that the ray along its core face normal hits; the labels are made consistent, so that the
///    faces of each smooth surface form one fan around every node and the patches met at a node
///    have an edge (corner) of the solid near it;
/// 4. a chart (the faces of one label) with a single face at a node on a sharp edge (or spanning
///    more than 150° at a corner) gets a sheet of hexahedra under it (pillowing), so that no face
///    has three corners on one edge curve;
/// 5. surface nodes are put on their patch, on the edge curve between two patches, or on the
///    corner of three, and the nodes of the elements below a quality of `RELAX_BELOW` are relaxed
///    by minimizing a regularized shape measure of every corner and Gauss-point Jacobian (`eta`:
///    untangles inverted elements, then keeps them valid), surface nodes sliding within their
///    patch or along their edge; a pattern search then raises the worst elements;
/// 6. where elements remain inverted or flat, the core cells near them are removed and the layer
///    rebuilt; if that fails too, the layer is built without feature capture (surface nodes free
///    on the surface: valid elements, faces across sharp edges reported as a jagged boundary).
///    The best of the attempts is kept.
///
/// Elements still inverted or with a flat corner, and regions too thin for a core, are reported
/// (warnings proposing tetrahedra).
fn hex_pillow(solid: &Solid, p: &MeshParams) -> Result<Mesh, String> {
    let bb = solid.bbox();
    if !bb.is_valid() {
        return Err("empty geometry".into());
    }
    let h = p.size;
    let (mut n, mut o, d) = lattice(bb.lo, bb.hi, h, false);
    for (k, f) in [0.2763932, 0.1458980, 0.3819660].into_iter().enumerate() {
        o[k] -= f * h;
        n[k] += 1;
    }
    let total = (n[0] + 1) * (n[1] + 1) * (n[2] + 1);
    if total > 3_000_000 {
        return Err(format!("element size {h} is too small for the part (≈{total} grid nodes)"));
    }
    let g = Grid { n, o, d };
    let verbose = std::env::var("OMP_MESH_VERBOSE").is_ok();
    let t0 = std::time::Instant::now();
    let tick = |what: &str| {
        if verbose {
            eprintln!("hex mesh: {what} at {:.3} s", t0.elapsed().as_secs_f64());
        }
    };
    let phi: Vec<f64> = par_map(total, |v| {
        let [i, j, k] = g.vijk(v);
        solid.sdf(g.at(i, j, k))
    });
    let ncell = n[0] * n[1] * n[2];
    let csdf: Vec<f64> = par_map(ncell, |c| {
        let [i, j, k] = g.cijk(c);
        solid.sdf(add(g.at(i, j, k), scale(d, 0.5)))
    });
    let deep: Vec<bool> = (0..ncell)
        .map(|c| {
            let [i, j, k] = g.cijk(c);
            (0..8).all(|q| phi[g.corner(i, j, k, q)] < -0.4 * h)
        })
        .collect();
    tick("grid");
    // attempt 0: the full method; 1: the same with the core cells near inverted elements removed
    // (a thicker layer there); 2: without feature capture, surface nodes free to slide on the
    // surface (valid elements where the geometry is too fine for the element size; faces across
    // sharp edges are reported as a jagged boundary). The best mesh is kept.
    let mut removed = vec![false; ncell];
    let mut out: Option<(HexBuild, Vec<bool>, (usize, usize, f64))> = None;
    for attempt in 0..3 {
        if super::cancelled() {
            return Err(super::CANCELLED.into());
        }
        let free = attempt == 2;
        let mut core: Vec<bool> = (0..ncell).map(|c| deep[c] && !(attempt == 1 && removed[c])).collect();
        manifold_core(&g, &mut core, &csdf);
        if !core.iter().any(|c| *c) {
            if out.is_some() {
                continue;
            }
            return Err(format!("the part is too thin for hexahedra of size {}: no grid cell lies deeper than 0.4 element sizes inside it. Reduce the element size or use tetrahedra.", crate::model::fmt_num(h)));
        }
        let (mut b, grid_of, ncore) = pillow_layer(&g, &core, solid, h);
        tick("pillow layer");
        let mut conflicts = 0;
        let mut done: Vec<u16> = vec![];
        let (ent, unresolved) = if free {
            let mut ent = vec![Ent::Free; b.nodes.len()];
            for v in b.surface_nodes() {
                b.nodes[v as usize] = solid.project(b.nodes[v as usize], h);
                ent[v as usize] = Ent::Surf(vec![]);
            }
            (ent, 0)
        } else {
            conflicts = fix_labels(&mut b, solid, h);
            tick("labels");
            for _ in 0..2 {
                let def: Vec<u16> = deficient_labels(&b, solid, h).into_iter().filter(|l| !done.contains(l)).collect();
                if def.is_empty() {
                    break;
                }
                for l in def {
                    insert_sheet(&mut b, l);
                    done.push(l);
                }
            }
            tick("sheets");
            surface_entities(&mut b, solid, h)
        };
        tick("surface nodes");
        relax_layer(&mut b, solid, h, ncore, &ent);
        tick("relaxation");
        let q: Vec<f64> = par_map(b.elems.len(), |e| hex_quality(&b.elem_x(e)));
        let bad: Vec<usize> = (0..b.elems.len()).filter(|e| q[*e] <= 0.0).collect();
        let invalid = (0..b.elems.len()).filter(|e| q[*e] <= 0.0 && hex_gauss_jacobian(&b.elem_x(*e)) <= 0.0).count();
        let key = (invalid, bad.len(), -q.iter().fold(f64::INFINITY, |a, x| a.min(*x)));
        if verbose {
            eprintln!("hex mesh attempt {attempt}: {} elements, {conflicts} label conflicts, {unresolved} surface nodes off their patches, sheets under {:?}, {} inverted or flat", b.elems.len(), done, bad.len());
        }
        let better = out.as_ref().is_none_or(|o| key.0 < o.2.0 || (key.0 == o.2.0 && (key.1 < o.2.1 || (key.1 == o.2.1 && key.2 < o.2.2))));
        let ok = bad.is_empty();
        if better {
            out = Some((b.clone(), core.clone(), key));
        }
        if ok {
            break;
        }
        if attempt == 0 {
            // thicker layer where elements stay inverted: the core cells around their nodes go
            for e in bad {
                for v in b.elems[e] {
                    let Some(gv) = grid_of.get(&v) else { continue };
                    let [i, j, k] = g.vijk(*gv).map(|x| x as i64);
                    for c in 0..8i64 {
                        let (a, bb, cc) = (i - 1 + (c & 1), j - 1 + ((c >> 1) & 1), k - 1 + ((c >> 2) & 1));
                        if g.is(&core, a, bb, cc) {
                            removed[g.cid(a as usize, bb as usize, cc as usize)] = true;
                        }
                    }
                }
            }
        }
    }
    let (b, core, _) = out.expect("at least one attempt");
    // regions too thin for the core (inside, but more than two cells from it): not meshed
    let mut thin = 0;
    let mut thin_at = None;
    for c in 0..ncell {
        if csdf[c] < -0.15 * h && !core[c] {
            let [i, j, k] = g.cijk(c).map(|x| x as i64);
            let near = (-2..=2i64).any(|a| (-2..=2i64).any(|bb| (-2..=2i64).any(|cc| g.is(&core, i + a, j + bb, k + cc))));
            if !near {
                thin += 1;
                thin_at = Some(add(g.at(i as usize, j as usize, k as usize), scale(d, 0.5)));
            }
        }
    }
    let mut m = Mesh { nodes: b.nodes, elems: b.elems.iter().map(|e| e.to_vec()).collect(), shape: ElemShape::Hex8, ..Default::default() };
    m.compact();
    m.finalize();
    tick("done");
    // validity: det J at the Gauss points (integration), and the corners (distortion)
    let (mut invalid, mut flat, mut at_invalid, mut at_flat) = (0, 0, None, None);
    for e in &m.elems {
        let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
        let centre = || scale(x.iter().fold([0.0; 3], |a, y| add(a, *y)), 0.125);
        if hex_gauss_jacobian(&x) <= 0.0 {
            invalid += 1;
            at_invalid = at_invalid.or(Some(centre()));
        } else if hex_scaled_jacobian(&x) <= 0.0 {
            flat += 1;
            at_flat = at_flat.or(Some(centre()));
        }
    }
    let near = |at: Option<V3>| at.map(|x| format!(" near ({}, {}, {})", crate::model::fmt_num(x[0]), crate::model::fmt_num(x[1]), crate::model::fmt_num(x[2]))).unwrap_or_default();
    // an element that is invalid at a Gauss point gives a wrong (or negative) stiffness and mass: the model check turns this warning into an error
    if invalid > 0 {
        m.warnings.push(format!("invalid hexahedra: {invalid} hexahedra of the boundary layer{} have a non-positive Jacobian determinant at a Gauss point (the layer cannot follow a curved edge of the solid): use tetrahedra, or a finer mesh (smaller element size)", near(at_invalid)));
    }
    if flat > 0 {
        m.warnings.push(format!("flat hexahedron corners: {flat} hexahedra of the boundary layer{} have a flat corner (strongly distorted, still valid at the Gauss points): use tetrahedra, or a smaller element size", near(at_flat)));
    }
    if thin > 0 {
        let w = thin_at.map(|x| format!(" (near ({}, {}, {}))", crate::model::fmt_num(x[0]), crate::model::fmt_num(x[1]), crate::model::fmt_num(x[2]))).unwrap_or_default();
        m.warnings.push(format!("{thin} grid cells of the part{w} are too thin for the hexahedral core and are not meshed: use tetrahedra or a smaller element size"));
    }
    if p.min_size < 0.99 * h {
        m.warnings.push("hexahedral meshes are uniform: minimum size and growth rate apply to tetrahedra only".into());
    }
    Ok(m)
}


/// Core hexahedra and one layer of hexahedra from the core boundary to the surface, the surface
/// faces labelled with the patch they face. Returns the mesh, the grid vertex of every core node
/// and the number of core hexahedra (they come first).
fn pillow_layer(g: &Grid, core: &[bool], solid: &Solid, h: f64) -> (HexBuild, HashMap<u32, usize>, usize) {
    let n = g.n;
    let mut node_of: HashMap<usize, u32> = HashMap::new();
    let mut grid_of: HashMap<u32, usize> = HashMap::new();
    let mut nodes: Vec<V3> = vec![];
    let mut elems: Vec<[u32; 8]> = vec![];
    let mut quads: Vec<[u32; 4]> = vec![];
    let mut qnorm: Vec<V3> = vec![];
    let faces: [([usize; 4], (i64, i64, i64)); 6] = [([0, 3, 2, 1], (0, 0, -1)), ([4, 5, 6, 7], (0, 0, 1)), ([0, 1, 5, 4], (0, -1, 0)), ([1, 2, 6, 5], (1, 0, 0)), ([2, 3, 7, 6], (0, 1, 0)), ([3, 0, 4, 7], (-1, 0, 0))];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                if !core[g.cid(i, j, k)] {
                    continue;
                }
                let e: [u32; 8] = std::array::from_fn(|c| {
                    let gv = g.corner(i, j, k, c);
                    *node_of.entry(gv).or_insert_with(|| {
                        let [a, b, cc] = g.vijk(gv);
                        nodes.push(g.at(a, b, cc));
                        grid_of.insert((nodes.len() - 1) as u32, gv);
                        (nodes.len() - 1) as u32
                    })
                });
                for (f, dn) in faces {
                    if !g.is(core, i as i64 + dn.0, j as i64 + dn.1, k as i64 + dn.2) {
                        quads.push(f.map(|c| e[c]));
                        qnorm.push([dn.0 as f64, dn.1 as f64, dn.2 as f64]);
                    }
                }
                elems.push(e);
            }
        }
    }
    let ncore = elems.len();
    // images of the core boundary vertices: along the vertex normal onto the surface
    let mut vnorm: HashMap<u32, V3> = HashMap::new();
    for (q, nq) in quads.iter().zip(&qnorm) {
        for v in q {
            let e = vnorm.entry(*v).or_insert([0.0; 3]);
            *e = add(*e, *nq);
        }
    }
    let mut bv: Vec<u32> = vnorm.keys().copied().collect();
    bv.sort_unstable();
    let imgs: Vec<V3> = par_map(bv.len(), |i| {
        let x = nodes[bv[i] as usize];
        ray_exit(solid, x, unit(vnorm[&bv[i]]), h, 4.0 * h).or_else(|| ray_star(solid, x, h, 100.0 * h).first().map(|r| r.1)).unwrap_or(x)
    });
    let mut img: HashMap<u32, u32> = HashMap::new();
    for (v, y) in bv.iter().zip(imgs) {
        nodes.push(y);
        img.insert(*v, (nodes.len() - 1) as u32);
    }
    // patch label of every surface face: the patch hit by the ray along the core face normal
    let lc: Vec<(u16, Vec<u16>)> = par_map(quads.len(), |qi| {
        let q = quads[qi];
        let c = scale(q.iter().fold([0.0; 3], |a, v| add(a, nodes[*v as usize])), 0.25);
        let l = face_label(solid, c, qnorm[qi], h);
        // the patches near the face (coincident ones by their lowest number)
        let mut cand = vec![l];
        for (_, y) in ray_star(solid, c, h, 3.0 * h) {
            let ps = solid.patches_at(y, 1e-6 * h);
            for k in &ps {
                let nk = solid.patch_normal(*k as usize, y, 1e-7 * h);
                let kk = ps.iter().copied().filter(|j| dot(solid.patch_normal(*j as usize, y, 1e-7 * h), nk).abs() > 0.999).min().unwrap_or(*k);
                if !cand.contains(&kk) {
                    cand.push(kk);
                }
            }
        }
        (l, cand)
    });
    let (labels, cand): (Vec<u16>, Vec<Vec<u16>>) = lc.into_iter().unzip();
    let mut outer = vec![];
    for q in &quads {
        elems.push([q[0], q[1], q[2], q[3], img[&q[0]], img[&q[1]], img[&q[2]], img[&q[3]]]);
        outer.push(((elems.len() - 1) as u32, 1u8));
    }
    (HexBuild { nodes, elems, outer, label: labels, cand }, grid_of, ncore)
}

/// Entity of every surface node from the labels of its faces (smooth surface, edge curve between
/// two, corner of three or more), and the node placed on it. Returns the entities (Free for
/// interior nodes) and the number of nodes that could not be placed (left on the nearest surface
/// point).
fn surface_entities(b: &mut HexBuild, solid: &Solid, h: f64) -> (Vec<Ent>, usize) {
    let nq = b.node_quads();
    let eq = b.edge_quads();
    let sv = b.surface_nodes();
    let mut ent = vec![Ent::Free; b.nodes.len()];
    let mut groups: HashMap<u32, Vec<Vec<u16>>> = HashMap::new();
    for &v in &sv {
        let np = node_patches(b, &nq, &eq, solid, h, v);
        let e = match np.groups.len() {
            1 => Ent::Surf(np.groups[0].clone()),
            2 => Ent::Curve(np.groups[0].clone(), np.groups[1].clone()),
            _ => Ent::Fixed,
        };
        ent[v as usize] = e;
        groups.insert(v, np.groups);
    }
    // surface neighbours of every node
    let nbr: HashMap<u32, Vec<u32>> = sv
        .iter()
        .map(|&v| {
            let mut w: Vec<u32> = nq.row(v as usize).iter().flat_map(|q| b.quad(*q as usize)).filter(|x| *x != v).collect();
            w.sort_unstable();
            w.dedup();
            (v, w)
        })
        .collect();
    let mut failed = 0;
    // corners, then edge nodes, then surface nodes; a node whose nearest point of its entity is
    // off the true surface (past the end of an edge, beyond the rim of a face) is tried again
    // from points towards its neighbours
    for pass in 0..3 {
        for &v in &sv {
            let rank = match &ent[v as usize] {
                Ent::Fixed => 0,
                Ent::Curve(..) => 1,
                _ => 2,
            };
            if rank != pass {
                continue;
            }
            let x = b.nodes[v as usize];
            let mut y = if rank == 0 { corner_point(solid, h, &groups[&v], x) } else { place_strict(solid, h, &ent[v as usize], x) };
            if y.is_none() && rank > 0 {
                let nb = &nbr[&v];
                let m = scale(nb.iter().fold([0.0; 3], |a, w| add(a, b.nodes[*w as usize])), 1.0 / nb.len().max(1) as f64);
                y = [0.25, 0.5, 0.75, 1.0].into_iter().find_map(|s| place_strict(solid, h, &ent[v as usize], add(x, scale(sub(m, x), s))));
            }
            match y {
                Some(y) => b.nodes[v as usize] = y,
                None => {
                    // no consistent place (a feature too small for the elements): the node slides
                    // freely on the surface
                    failed += 1;
                    b.nodes[v as usize] = solid.project(x, h);
                    ent[v as usize] = Ent::Surf(vec![]);
                }
            }
        }
    }
    (ent, failed)
}

/// Relaxes the nodes of the boundary layer and of the outer two rings of the core (`relax`).
fn relax_layer(b: &mut HexBuild, solid: &Solid, h: f64, ncore: usize, ent: &[Ent]) {
    let ne = b.node_elems();
    // active nodes: those of the layer elements and of core elements touching them, twice
    let mut act = vec![false; b.nodes.len()];
    for e in ncore..b.elems.len() {
        for v in b.elems[e] {
            act[v as usize] = true;
        }
    }
    for _ring in 0..2 {
        let mut add_: Vec<u32> = vec![];
        for e in 0..ncore {
            if b.elems[e].iter().any(|v| act[*v as usize]) {
                add_.extend(b.elems[e]);
            }
        }
        for v in add_ {
            act[v as usize] = true;
        }
    }
    let rx = Relax { elems: &b.elems, ne: &ne, g: hex_sample_grads(), s: 2.0 / h };
    let nodes = &mut b.nodes;
    // sweeps over the nodes of the elements still below a good quality (most of the layer on
    // flat faces is boxes already, and the core is cubes)
    for _sweep in 0..12 {
        let q: Vec<f64> = par_map(rx.elems.len(), |e| hex_quality(&rx.elems[e].map(|k| nodes[k as usize])));
        let mut mark = vec![false; nodes.len()];
        for (e, el) in rx.elems.iter().enumerate() {
            if q[e] < RELAX_BELOW {
                for v in el {
                    mark[*v as usize] = act[*v as usize];
                }
            }
        }
        let mut moved = 0;
        for v in 0..nodes.len() as u32 {
            if mark[v as usize] && rx.step(nodes, v, &ent[v as usize], solid, h) {
                moved += 1;
            }
        }
        if moved == 0 {
            break;
        }
    }
    // the poor elements: more sweeps on their nodes
    for _round in 0..20 {
        let mut poor: Vec<u32> = (0..rx.elems.len()).filter(|e| hex_quality(&rx.elems[*e].map(|k| nodes[k as usize])) < 0.2).flat_map(|e| rx.elems[e]).collect();
        poor.sort_unstable();
        poor.dedup();
        let mut moved = 0;
        for &v in &poor {
            for _ in 0..3 {
                if rx.step(nodes, v, &ent[v as usize], solid, h) {
                    moved += 1;
                } else {
                    break;
                }
            }
        }
        if moved == 0 {
            break;
        }
    }
    // the worst elements: a pattern search on their nodes for the largest smallest quality around
    // each (the shape measure above favours the average)
    let star_q = |nodes: &[V3], v: u32| rx.ne.row(v as usize).iter().map(|e| hex_quality(&rx.elems[*e as usize].map(|k| nodes[k as usize]))).fold(f64::INFINITY, f64::min);
    for _round in 0..10 {
        let mut poor: Vec<u32> = (0..rx.elems.len()).filter(|e| hex_quality(&rx.elems[*e].map(|k| nodes[k as usize])) < 0.15).flat_map(|e| rx.elems[e]).collect();
        poor.sort_unstable();
        poor.dedup();
        let mut improved = 0;
        for &v in &poor {
            let e = &ent[v as usize];
            let x0 = nodes[v as usize];
            let basis = ent_basis(solid, h, e, x0);
            let q0 = star_q(nodes, v);
            let mut best = (q0, x0);
            for st in [0.2 * h, 0.1 * h, 0.05 * h, 0.02 * h] {
                for d in &basis {
                    for sg in [-1.0, 1.0] {
                        let Some(y) = place(solid, h, e, add(x0, scale(*d, sg * st))) else { continue };
                        nodes[v as usize] = y;
                        let q = star_q(nodes, v);
                        if q > best.0 {
                            best = (q, y);
                        }
                    }
                }
                if best.0 > q0 {
                    break;
                }
            }
            nodes[v as usize] = best.1;
            if best.0 > q0 {
                improved += 1;
            }
        }
        if improved == 0 {
            break;
        }
    }
}

/// Smallest det J of a quadratic element (10-node tetrahedron or 20-node hexahedron) relative to
/// its straight-sided corner element.
fn quad_min_jacobian(x: &[V3]) -> f64 {
    if x.len() == 20 { hex20_min_jacobian(x) } else { tet10_min_jacobian(x) }
}

/// Smallest det J of a 20-node hexahedron (corners, then mid-edges 01 12 23 30 45 56 67 74 04 15 26
/// 37) at its nodes, centre and 3×3×3 Gauss points, relative to that of its straight-sided (8-node)
/// shape there.
fn hex20_min_jacobian(x: &[V3]) -> f64 {
    let c: [[f64; 3]; 8] = [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]];
    let edges = ElemShape::Hex20.mid_edges();
    let mut nat: Vec<[f64; 3]> = c.to_vec();
    for e in edges {
        nat.push([(c[e[0]][0] + c[e[1]][0]) * 0.5, (c[e[0]][1] + c[e[1]][1]) * 0.5, (c[e[0]][2] + c[e[1]][2]) * 0.5]);
    }
    // gradients of the serendipity shape functions at r = (ξ, η, ζ)
    let grad20 = |r: [f64; 3]| -> Vec<[f64; 3]> {
        (0..20)
            .map(|i| {
                let s = nat[i];
                if i < 8 {
                    let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
                    let g = r[0] * s[0] + r[1] * s[1] + r[2] * s[2] - 2.0;
                    std::array::from_fn(|k| {
                        let (a, b) = ((k + 1) % 3, (k + 2) % 3);
                        0.125 * s[k] * f[a] * f[b] * (g + f[k])
                    })
                } else {
                    // the mid node's zero natural coordinate: (1 − r_m²)·(1 + r_a s_a)(1 + r_b s_b)/4
                    let mz = (0..3).find(|k| s[*k] == 0.0).unwrap();
                    let (a, b) = ((mz + 1) % 3, (mz + 2) % 3);
                    let (fa, fb, q) = (1.0 + r[a] * s[a], 1.0 + r[b] * s[b], 1.0 - r[mz] * r[mz]);
                    let mut g = [0.0; 3];
                    g[mz] = -0.5 * r[mz] * fa * fb;
                    g[a] = 0.25 * q * s[a] * fb;
                    g[b] = 0.25 * q * fa * s[b];
                    g
                }
            })
            .collect()
    };
    let grad8 = |r: [f64; 3]| -> Vec<[f64; 3]> {
        (0..8)
            .map(|i| {
                let s = c[i];
                let f = [1.0 + r[0] * s[0], 1.0 + r[1] * s[1], 1.0 + r[2] * s[2]];
                std::array::from_fn(|k| 0.125 * s[k] * f[(k + 1) % 3] * f[(k + 2) % 3])
            })
            .collect()
    };
    let det = |g: &[[f64; 3]]| {
        let mut j = [[0.0f64; 3]; 3];
        for (n, gn) in g.iter().enumerate() {
            for r in 0..3 {
                for cc in 0..3 {
                    j[r][cc] += x[n][r] * gn[cc];
                }
            }
        }
        j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0]) + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0])
    };
    // nodes, centre and the 3×3×3 Gauss points (integration needs det J > 0 there)
    let mut pts = nat.clone();
    pts.push([0.0; 3]);
    let gp = 0.6f64.sqrt();
    for a in [-gp, 0.0, gp] {
        for b in [-gp, 0.0, gp] {
            for e in [-gp, 0.0, gp] {
                pts.push([a, b, e]);
            }
        }
    }
    let mut worst = f64::INFINITY;
    let scale8 = det(&grad8([0.0; 3])).abs().max(1e-300);
    for r in pts {
        let (d8, d20) = (det(&grad8(r)), det(&grad20(r)));
        if d8 > 1e-3 * scale8 {
            worst = worst.min(d20 / d8);
        } else if d20 < d8 {
            // a corner already flat in the straight element: curving must not make it worse
            return 0.0;
        }
    }
    if worst.is_finite() { worst } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use super::super::{BoolOp, Feature, PartDim, Plane};
    use super::*;

    fn u(s: Shape) -> Feature {
        Feature { op: BoolOp::Union, shape: s }
    }
    fn s(s: Shape) -> Feature {
        Feature { op: BoolOp::Subtract, shape: s }
    }
    fn bx(c: V3, size: V3) -> Shape {
        Shape::Box { center: c, size, rot: [0.0; 3] }
    }

    /// Solids with curved and sharp, convex and concave edges, and an element size that resolves
    /// them (two or more elements across every feature).
    fn resolved() -> Vec<(&'static str, Vec<Feature>, f64)> {
        let (ri, ro, l) = (0.05, 0.1, 0.03);
        let rc = 0.02;
        vec![
            ("cylinder", vec![u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.1], r: 0.05 })], 0.01),
            ("sphere", vec![u(Shape::Sphere { center: [0.01, -0.02, 0.003], r: 0.1 })], 0.02),
            ("tube", vec![u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.05], r: 0.1 }), s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, 0.06], r: 0.06 })], 0.01),
            (
                "quarter ring",
                vec![
                    u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, l], r: ro }),
                    s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, l + 0.01], r: ri }),
                    s(bx([-0.5, 0.0, l / 2.0], [1.0, 2.0, 1.0])),
                    s(bx([0.0, -0.5, l / 2.0], [2.0, 1.0, 1.0])),
                ],
                0.005,
            ),
            (
                "block with round and pocket",
                vec![
                    u(bx([0.0; 3], [0.2, 0.12, 0.1])),
                    s(bx([0.1, 0.0, 0.05], [2.0 * rc, 0.2, 2.0 * rc])),
                    u(Shape::Cylinder { a: [0.1 - rc, -0.06, 0.05 - rc], b: [0.1 - rc, 0.06, 0.05 - rc], r: rc }),
                    s(Shape::Sphere { center: [-0.03, 0.0, 0.05], r: 0.035 }),
                ],
                0.01,
            ),
            ("plate with hole", vec![u(bx([0.0; 3], [0.2, 0.1, 0.04])), s(Shape::Cylinder { a: [0.0, 0.0, -0.05], b: [0.0, 0.0, 0.05], r: 0.03 })], 0.005),
            ("frustum", vec![u(Shape::Cone { a: [0.0; 3], b: [0.0, 0.0, 0.1], ra: 0.05, rb: 0.025 })], 0.01),
            ("L notch", vec![u(bx([0.0; 3], [0.1, 0.1, 0.1])), s(bx([0.03, 0.0, 0.03], [0.06, 0.2, 0.06]))], 0.01),
            ("groove", vec![u(bx([0.0; 3], [0.12, 0.08, 0.06])), s(Shape::Cylinder { a: [0.0, -0.1, 0.03], b: [0.0, 0.1, 0.03], r: 0.025 })], 0.005),
            ("boss on plate", vec![u(bx([0.0; 3], [0.12, 0.12, 0.02])), u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.05], r: 0.03 })], 0.0075),
            ("rotated box", vec![u(Shape::Box { center: [0.0; 3], size: [0.1, 0.06, 0.04], rot: [0.0, 0.0, 30.0] })], 0.01),
            ("torus", vec![u(Shape::Torus { center: [0.0; 3], axis: [0.0, 0.0, 1.0], major: 0.08, minor: 0.03 })], 0.01),
        ]
    }

    fn part(f: Vec<Feature>) -> FePart {
        FePart { dim: PartDim::Solid, features: f, plane: Plane::default(), areas: vec![] }
    }

    fn params(shape: ElemShape, h: f64) -> MeshParams {
        MeshParams { shape, size: h, min_size: h, growth: 1.3 }
    }

    /// Every hexahedron valid with margin (scaled Jacobian at the corners, det J at the Gauss
    /// points, both above 0.1), every boundary node on the true surface, no boundary face across a
    /// sharp edge, and no quality warning.
    #[test]
    fn hex_quality_on_resolved_solids() {
        for (name, f, h) in resolved() {
            let solid = Solid::new(&f).unwrap();
            let m = mesh(&part(f), &params(ElemShape::Hex8, h)).unwrap();
            let mut worst = f64::INFINITY;
            for e in &m.elems {
                let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
                worst = worst.min(hex_scaled_jacobian(&x)).min(hex_gauss_jacobian(&x));
            }
            assert!(worst > 0.1, "{name}: smallest scaled / Gauss-point Jacobian {worst}");
            let off = m.nodes.iter().zip(&m.boundary).filter(|(_, b)| **b).map(|(x, _)| solid.sdf(*x).abs()).fold(0.0, f64::max);
            assert!(off < 1e-6 * h, "{name}: boundary node {off:e} off the surface");
            if name != "block with round and pocket" {
                // (its round has a radius of two elements: faces across the tangent junction
                // cover more than 15° of it)
                assert!(!m.face_patch.contains(&u32::MAX), "{name}: boundary faces across a sharp edge");
            }
            assert!(!m.warnings.iter().any(|w| w.starts_with("invalid hexahedra") || w.starts_with("flat hexahedron")), "{name}: {:?}", m.warnings);
        }
    }

    /// An imported surface is meshed with its surface patches (B-rep faces, groups, smooth
    /// regions): the sharp edges and corners of a cube and the rims of a cylinder are mesh edges,
    /// like those of the primitives, so no boundary face cuts across an edge and nothing is
    /// reported.
    #[test]
    fn hex_keeps_the_edges_of_an_imported_surface() {
        use super::super::patch::fixtures::{circle, cube, prism, stl_solid, tmp_file};
        let shapes = [("cube", cube(), 0.1), ("cylinder", prism(&circle(48, 0.5), 1.0), 0.07)];
        for (name, (v, t), h) in shapes {
            let path = tmp_file(&format!("hex_{name}"), "stl", stl_solid(name, &v, &t).as_bytes());
            let f = vec![u(Shape::SurfaceMesh { path, scale: 1.0, offset: [0.0; 3], crease: 30.0 })];
            let solid = Solid::new(&f).unwrap();
            let m = mesh(&part(f), &params(ElemShape::Hex8, h)).unwrap();
            assert!(!m.face_patch.is_empty() && !m.face_patch.contains(&u32::MAX), "{name}: boundary faces across a sharp edge");
            assert!(m.warnings.is_empty(), "{name}: {:?}", m.warnings);
            let off = m.nodes.iter().zip(&m.boundary).filter(|(_, b)| **b).map(|(x, _)| solid.sdf(*x).abs()).fold(0.0, f64::max);
            assert!(off < 1e-6 * h, "{name}: boundary node {off:e} off the surface");
            for e in &m.elems {
                let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
                assert!(hex_quality(&x) > 0.0, "{name}: element invalid or with a flat corner");
            }
        }
    }

    /// Geometry too fine for the element size (walls two to three elements thick, rounds of one
    /// element): the elements stay valid; what the mesh cannot follow is reported as a jagged
    /// boundary, not as invalid elements.
    #[test]
    fn hex_valid_on_coarse_solids() {
        let cases = [
            ("tube", vec![u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.05], r: 0.1 }), s(Shape::Cylinder { a: [0.0, 0.0, -0.01], b: [0.0, 0.0, 0.06], r: 0.06 })], 0.015),
            ("plate with hole", vec![u(bx([0.0; 3], [0.2, 0.1, 0.04])), s(Shape::Cylinder { a: [0.0, 0.0, -0.05], b: [0.0, 0.0, 0.05], r: 0.03 })], 0.01),
            ("boss on plate", vec![u(bx([0.0; 3], [0.12, 0.12, 0.02])), u(Shape::Cylinder { a: [0.0; 3], b: [0.0, 0.0, 0.05], r: 0.03 })], 0.01),
        ];
        for (name, f, h) in cases {
            let m = mesh(&part(f), &params(ElemShape::Hex8, h)).unwrap();
            for e in &m.elems {
                let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
                assert!(hex_quality(&x) > 0.0, "{name}: element invalid or with a flat corner");
            }
            assert!(!m.warnings.iter().any(|w| w.starts_with("invalid hexahedra")), "{name}: {:?}", m.warnings);
        }
    }

    /// Quadratic hexahedra: mid nodes on the surface, det J positive at the 3×3×3 Gauss points.
    #[test]
    fn hex20_on_curved_solids() {
        for (name, f, h) in resolved().into_iter().filter(|c| ["cylinder", "quarter ring", "groove", "torus"].contains(&c.0)) {
            let solid = Solid::new(&f).unwrap();
            let m = mesh(&part(f), &params(ElemShape::Hex20, h)).unwrap();
            let off = m.nodes.iter().zip(&m.boundary).filter(|(_, b)| **b).map(|(x, _)| solid.sdf(*x).abs()).fold(0.0, f64::max);
            assert!(off < 1e-6 * h, "{name}: boundary node {off:e} off the surface");
            for e in &m.elems {
                let x: Vec<V3> = e.iter().map(|k| m.nodes[*k as usize]).collect();
                assert!(hex20_min_jacobian(&x) > 0.0, "{name}: 20-node element folded");
            }
        }
    }

    /// The same input gives the same nodes and elements (parallel parts write by index).
    #[test]
    fn hex_mesh_deterministic() {
        let (_, f, h) = resolved().into_iter().find(|c| c.0 == "boss on plate").unwrap();
        let a = mesh(&part(f.clone()), &params(ElemShape::Hex8, h)).unwrap();
        let b = mesh(&part(f), &params(ElemShape::Hex8, h)).unwrap();
        assert_eq!(a.elems, b.elems);
        assert!(a.nodes.iter().zip(&b.nodes).all(|(x, y)| x == y));
    }

    /// The shape measure: 1 for a cube (plus the size term 2κ at the target size), its gradient
    /// equal to finite differences, and finite for an inverted element only when regularized.
    #[test]
    fn eta_measure() {
        let i3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (e, de) = eta(&i3, 0.0, true);
        assert!((e - (1.0 + 2.0 * SIZE_WEIGHT)).abs() < 1e-12);
        assert!(de.iter().flatten().all(|x| x.abs() < 1e-12), "cube is stationary: {de:?}");
        let j = [[1.1, 0.2, -0.1], [0.05, 0.8, 0.3], [-0.2, 0.1, 1.3]];
        for d2 in [0.0, 1e-4] {
            let (e0, de) = eta(&j, d2, true);
            for r in 0..3 {
                for c in 0..3 {
                    let mut jp = j;
                    jp[r][c] += 1e-7;
                    let fd = (eta(&jp, d2, false).0 - e0) / 1e-7;
                    assert!((fd - de[r][c]).abs() < 1e-5 * (1.0 + fd.abs()), "d eta / d J[{r}][{c}]: {fd} vs {}", de[r][c]);
                }
            }
        }
        let inv = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(eta(&inv, 0.0, false).0.is_infinite());
        assert!(eta(&inv, 1e-4, false).0.is_finite());
    }
}
