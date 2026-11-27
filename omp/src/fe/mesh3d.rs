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
//! * Hexahedra: voxels of size `size` (uniform), boundary nodes snapped onto the surface where
//!   every adjacent hexahedron stays valid. A part that is a single unrotated box gets an exact
//!   structured grid.
//! * Quadratic elements add mid-edge nodes. On the boundary of a tetrahedral mesh they are placed
//!   on the patches shared by both end nodes (on the curve for an edge along an edge of the
//!   solid); an edge whose curving would nearly fold an element (det J < 2 %) stays straight and is
//!   reported. Hexahedral mid nodes are projected onto the surface.

use super::geom::{Aabb, Solid, V3, add, cross, dist, dot, scale, sub, unit};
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
    let solid = Solid::new(&part.features)?;
    let hex = p.shape.linear() == ElemShape::Hex8;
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
    let first_min = p.min_size.min(p.size);
    let mut tries = 0;
    let mut trial = pp;
    let mut used_min = first_min;
    // (a few faces across a sharp edge alone are worth refining only on small meshes: refining
    // rarely removes them, and each pass multiplies the elements)
    let refine = |q: &Jaggedness, m: &Mesh| q.frac > JAGGED_FRACTION || q.missed > 0 || (q.spanning > 0 && m.elems.len() < 20_000);
    while !hex && refine(&q, &m) && tries < 3 && m.elems.len() < 150_000 {
        trial.min_size = trial.min_size.min(trial.size) * 0.5;
        // too many elements: keep the best mesh so far (reported below if still jagged)
        let Ok(m2) = build(&trial) else { break };
        let q2 = jaggedness(&m2, &solid);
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
                if solid.sdf(p).abs() < 1e-6 * l && !near(p, 0.25 * l) {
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
    let mut dets = vec![];
    for a in [-g, g] {
        for b in [-g, g] {
            for e in [-g, g] {
                let r = [a, b, e];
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
                dets.push(j[0][0] * (j[1][1] * j[2][2] - j[1][2] * j[2][1]) - j[0][1] * (j[1][0] * j[2][2] - j[1][2] * j[2][0]) + j[0][2] * (j[1][0] * j[2][1] - j[1][1] * j[2][0]));
            }
        }
    }
    let mean = dets.iter().sum::<f64>() / 8.0;
    if mean <= 0.0 { -1.0 } else { dets.iter().fold(f64::INFINITY, |a, d| a.min(*d)) / mean }
}

/// Hexahedra of a CSG solid by a boundary layer on a grid ("pillowing"): the grid cells well
/// inside the solid (all corners deeper than 0.4·`size`) form a core, made manifold (no two
/// cells meeting only along an edge or at a corner); every corner of the core boundary is pushed
/// along the outward normal of the core onto the true surface, then onto edges and corners of
/// the solid where it is close to them, and one layer of hexahedra joins each boundary face of
/// the core to its image on the surface. Smoothing (inner and surface nodes, the latter within
/// their patch) raises the smallest scaled Jacobian. Inverted elements, boundary faces across a
/// sharp edge and regions too thin for a core are reported (warnings proposing tetrahedra).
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
    let vid = |i: usize, j: usize, k: usize| (i * (n[1] + 1) + j) * (n[2] + 1) + k;
    let cid = |i: usize, j: usize, k: usize| (i * n[1] + j) * n[2] + k;
    let at = |i: usize, j: usize, k: usize| [o[0] + i as f64 * d[0], o[1] + j as f64 * d[1], o[2] + k as f64 * d[2]];
    let mut phi = vec![0.0; total];
    for i in 0..=n[0] {
        for j in 0..=n[1] {
            for k in 0..=n[2] {
                phi[vid(i, j, k)] = solid.sdf(at(i, j, k));
            }
        }
    }
    let corner = |i: usize, j: usize, k: usize, c: usize| -> (usize, usize, usize) {
        let (di, dj, dk) = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)][c];
        (i + di, j + dj, k + dk)
    };
    let ncell = n[0] * n[1] * n[2];
    let mut core = vec![false; ncell];
    let mut csdf = vec![0.0; ncell];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                core[cid(i, j, k)] = (0..8).all(|c| {
                    let (a, b, e) = corner(i, j, k, c);
                    phi[vid(a, b, e)] < -0.4 * h
                });
                csdf[cid(i, j, k)] = solid.sdf(add(at(i, j, k), scale(d, 0.5)));
            }
        }
    }
    // manifold core: no two cells sharing only an edge, every grid vertex with one face-connected
    // set of core cells and one of other cells around it
    let is = |core: &[bool], i: i64, j: i64, k: i64| -> bool { i >= 0 && j >= 0 && k >= 0 && (i as usize) < n[0] && (j as usize) < n[1] && (k as usize) < n[2] && core[cid(i as usize, j as usize, k as usize)] };
    for _round in 0..30 {
        let mut drop: Vec<usize> = vec![];
        for i in 0..=n[0] as i64 {
            for j in 0..=n[1] as i64 {
                for k in 0..=n[2] as i64 {
                    // the 8 cells around grid vertex (i, j, k): bit b = (dx, dy, dz)
                    let cells: Vec<(i64, i64, i64)> = (0..8).map(|b| (i - 1 + (b & 1) as i64, j - 1 + ((b >> 1) & 1) as i64, k - 1 + ((b >> 2) & 1) as i64)).collect();
                    let inn: Vec<bool> = cells.iter().map(|c| is(&core, c.0, c.1, c.2)).collect();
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
                            let mut st = vec![s];
                            seen[s] = true;
                            while let Some(x) = st.pop() {
                                for bit in [1, 2, 4] {
                                    let y = x ^ bit;
                                    if inn[y] == want && !seen[y] {
                                        seen[y] = true;
                                        st.push(y);
                                    }
                                }
                            }
                        }
                        c
                    };
                    if comps(true) > 1 || comps(false) > 1 {
                        // drop the shallowest core cell around the vertex
                        if let Some(s) = (0..8).filter(|s| inn[*s]).max_by(|a, b| {
                            let ca = cells[*a];
                            let cb = cells[*b];
                            csdf[cid(ca.0 as usize, ca.1 as usize, ca.2 as usize)].partial_cmp(&csdf[cid(cb.0 as usize, cb.1 as usize, cb.2 as usize)]).unwrap_or(std::cmp::Ordering::Equal)
                        }) {
                            let c = cells[s];
                            drop.push(cid(c.0 as usize, c.1 as usize, c.2 as usize));
                        }
                    }
                }
            }
        }
        if drop.is_empty() {
            break;
        }
        for c in drop {
            core[c] = false;
        }
    }
    // core hexahedra and their boundary faces (outward, counter-clockwise seen from outside)
    let mut node_of: HashMap<usize, u32> = HashMap::new();
    let mut nodes: Vec<V3> = vec![];
    let mut id = |nodes: &mut Vec<V3>, g: (usize, usize, usize)| -> u32 {
        *node_of.entry(vid(g.0, g.1, g.2)).or_insert_with(|| {
            nodes.push(at(g.0, g.1, g.2));
            (nodes.len() - 1) as u32
        })
    };
    let mut elems: Vec<[u32; 8]> = vec![];
    let mut quads: Vec<[u32; 4]> = vec![];
    let faces: [([usize; 4], (i64, i64, i64)); 6] = [([0, 3, 2, 1], (0, 0, -1)), ([4, 5, 6, 7], (0, 0, 1)), ([0, 1, 5, 4], (0, -1, 0)), ([1, 2, 6, 5], (1, 0, 0)), ([2, 3, 7, 6], (0, 1, 0)), ([3, 0, 4, 7], (-1, 0, 0))];
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                if !core[cid(i, j, k)] {
                    continue;
                }
                let e: [u32; 8] = std::array::from_fn(|c| id(&mut nodes, corner(i, j, k, c)));
                for (f, dn) in faces {
                    if !is(&core, i as i64 + dn.0, j as i64 + dn.1, k as i64 + dn.2) {
                        quads.push(f.map(|c| e[c]));
                    }
                }
                elems.push(e);
            }
        }
    }
    if elems.is_empty() {
        return Err(format!("the part is too thin for hexahedra of size {}: no grid cell lies deeper than 0.4 element sizes inside it. Reduce the element size or use tetrahedra.", crate::model::fmt_num(h)));
    }
    // regions too thin for the core (inside, but more than two cells from it): not meshed
    let mut thin = 0;
    let mut thin_at = None;
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                if csdf[cid(i, j, k)] < -0.15 * h && !core[cid(i, j, k)] {
                    let near = (-2..=2i64).any(|a| (-2..=2i64).any(|b| (-2..=2i64).any(|c| is(&core, i as i64 + a, j as i64 + b, k as i64 + c))));
                    if !near {
                        thin += 1;
                        thin_at = Some(add(at(i, j, k), scale(d, 0.5)));
                    }
                }
            }
        }
    }
    // surface images of the core boundary vertices: along the vertex normal, or, where the rays
    // along the normals of the core faces at a vertex hit different patches (a core edge or corner
    // facing an edge or corner of the solid), at the nearest point of the edge or corner
    let mut vnorm: HashMap<u32, V3> = HashMap::new();
    let mut fnorms: HashMap<u32, Vec<V3>> = HashMap::new();
    for q in &quads {
        let nq = unit(cross(sub(nodes[q[1] as usize], nodes[q[0] as usize]), sub(nodes[q[3] as usize], nodes[q[0] as usize])));
        for v in q {
            let e = vnorm.entry(*v).or_insert([0.0; 3]);
            *e = add(*e, nq);
            let l = fnorms.entry(*v).or_default();
            if !l.iter().any(|m| dot(*m, nq) > 0.99) {
                l.push(nq);
            }
        }
    }
    let ray = |x: V3, nv: V3| -> Option<V3> {
        let f = |t: f64| solid.sdf(add(x, scale(nv, t)));
        let (mut t0, mut f0) = (0.0, f(0.0));
        let mut t = 0.0;
        while t < 3.0 * h {
            t += 0.05 * h;
            let ft = f(t);
            if ft >= 0.0 {
                return Some(edge_root(solid, add(x, scale(nv, t0)), f0, add(x, scale(nv, t)), ft));
            }
            t0 = t;
            f0 = ft;
        }
        None
    };
    let mut bv: Vec<u32> = vnorm.keys().copied().collect();
    bv.sort_unstable();
    let mut img: HashMap<u32, u32> = HashMap::new();
    for &v in &bv {
        let x = nodes[v as usize];
        let mut s = ray(x, unit(vnorm[&v])).unwrap_or_else(|| solid.project(x, h));
        if fnorms[&v].len() >= 2 {
            let mut ks: Vec<u16> = vec![];
            for nf in &fnorms[&v] {
                if let Some(y) = ray(x, *nf) {
                    // the patch the ray hits (the one facing it on an edge)
                    let ps = solid.patches_at(y, 1e-6 * h);
                    if let Some(k) = ps.iter().copied().max_by(|a, b| dot(solid.patch_normal(*a as usize, y, 1e-7 * h), *nf).partial_cmp(&dot(solid.patch_normal(*b as usize, y, 1e-7 * h), *nf)).unwrap_or(std::cmp::Ordering::Equal))
                        && !ks.contains(&k)
                    {
                        ks.push(k);
                    }
                }
            }
            ks.sort_unstable();
            if ks.len() >= 2 && ks.len() <= 3
                && let Some(y) = solid.project_patches(&ks, x, h)
                && solid.sdf(y).abs() < 1e-6 * h
                && dist(y, x) < 3.0 * h
            {
                s = y;
            }
        }
        nodes.push(s);
        img.insert(v, (nodes.len() - 1) as u32);
    }
    for q in &quads {
        elems.push([q[0], q[1], q[2], q[3], img[&q[0]], img[&q[1]], img[&q[2]], img[&q[3]]]);
    }
    // surface: images onto edges and corners of the solid where they are close to them
    let outer: Vec<[u32; 4]> = quads.iter().map(|q| q.map(|v| img[&v])).collect();
    let mut snb: HashMap<u32, Vec<u32>> = HashMap::new();
    for q in &outer {
        for k in 0..4 {
            snb.entry(q[k]).or_default().push(q[(k + 1) % 4]);
            snb.entry(q[(k + 1) % 4]).or_default().push(q[k]);
        }
    }
    for l in snb.values_mut() {
        l.sort_unstable();
        l.dedup();
    }
    let mut sv: Vec<u32> = snb.keys().copied().collect();
    sv.sort_unstable();
    let mut on: HashMap<u32, Vec<u16>> = sv.iter().map(|v| (*v, bpatches(solid, nodes[*v as usize], h))).collect();
    // (edge snapping must not put three corners of an outer face onto one edge: a flat face)
    let mut vq: HashMap<u32, Vec<usize>> = HashMap::new();
    for (qi, q) in outer.iter().enumerate() {
        for v in q {
            vq.entry(*v).or_default().push(qi);
        }
    }
    let flat = |on: &HashMap<u32, Vec<u16>>, q: &[u32; 4]| -> Option<usize> {
        (0..4).find(|&k| common(&common(&on[&q[(k + 3) % 4]], &on[&q[k]]), &on[&q[(k + 1) % 4]]).len() >= 2)
    };
    for _pass in 0..3 {
        for &v in &sv {
            let pv = on[&v].clone();
            if pv.is_empty() || pv.len() >= 3 {
                continue;
            }
            let x0 = nodes[v as usize];
            let mut cands: Vec<u16> = vec![];
            for w in &snb[&v] {
                for b in &on[w] {
                    if !pv.contains(b) && !cands.contains(b) {
                        cands.push(*b);
                    }
                }
            }
            let mut best: Option<(f64, V3)> = None;
            for b in cands {
                let ks = union_of(&pv, &[b]);
                let Some(x) = solid.project_patches(&ks, x0, h) else { continue };
                let dd = dist(x, x0);
                if dd > 0.5 * h || solid.sdf(x).abs() > 1e-6 * h || !genuine(solid, b, x, &pv, h) {
                    continue;
                }
                if best.is_none_or(|bb| dd < bb.0) {
                    best = Some((dd, x));
                }
            }
            if let Some((_, x)) = best {
                let (x0, p0) = (nodes[v as usize], on[&v].clone());
                nodes[v as usize] = x;
                on.insert(v, bpatches(solid, x, h));
                if vq[&v].iter().any(|qi| flat(&on, &outer[*qi]).is_some()) {
                    nodes[v as usize] = x0;
                    on.insert(v, p0);
                }
            }
        }
    }
    // smoothing for the smallest scaled Jacobian
    let mut vh: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut nb: HashMap<u32, Vec<u32>> = HashMap::new();
    for (ei, e) in elems.iter().enumerate() {
        for (c, nbr) in HEX_CORNERS.iter().enumerate() {
            vh.entry(e[c]).or_default().push(ei);
            for k in &nbr[1..] {
                nb.entry(e[c]).or_default().push(e[*k]);
            }
        }
    }
    for l in nb.values_mut() {
        l.sort_unstable();
        l.dedup();
    }
    // element measure: the corner scaled Jacobian, or the Gauss-point one where that is worse
    let sj = |nodes: &[V3], ei: usize| {
        let x = elems[ei].map(|k| nodes[k as usize]);
        hex_scaled_jacobian(&x).min(hex_gauss_jacobian(&x))
    };
    let star = |nodes: &[V3], v: u32| vh[&v].iter().map(|ei| sj(nodes, *ei)).fold(f64::INFINITY, f64::min);
    let mut ids: Vec<u32> = nb.keys().copied().collect();
    ids.sort_unstable();
    for _sweep in 0..8 {
        let mut moved = 0;
        for &v in &ids {
            let x0 = nodes[v as usize];
            let target = if let Some(pv) = on.get(&v) {
                // surface node: within its patch (corners and edge nodes along their edge)
                if pv.is_empty() || pv.len() >= 3 {
                    continue;
                }
                let same: Vec<u32> = snb[&v].iter().copied().filter(|w| pv.iter().all(|k| on[w].contains(k))).collect();
                if same.len() < 2 {
                    continue;
                }
                let c = scale(same.iter().fold([0.0; 3], |a, w| add(a, nodes[*w as usize])), 1.0 / same.len() as f64);
                let Some(x) = solid.project_patches(pv, c, h) else { continue };
                if solid.sdf(x).abs() > 1e-6 * h || bpatches(solid, x, h).len() != pv.len() {
                    continue;
                }
                x
            } else {
                scale(nb[&v].iter().fold([0.0; 3], |a, w| add(a, nodes[*w as usize])), 1.0 / nb[&v].len() as f64)
            };
            let q0 = star(&nodes, v);
            for frac in [1.0, 0.5, 0.25] {
                let mut y = add(x0, scale(sub(target, x0), frac));
                if let Some(pv) = on.get(&v) {
                    // partial moves of surface nodes back onto their patches
                    match solid.project_patches(pv, y, h) {
                        Some(z) if solid.sdf(z).abs() <= 1e-6 * h => y = z,
                        _ => continue,
                    }
                }
                nodes[v as usize] = y;
                if star(&nodes, v) > q0 {
                    moved += 1;
                    break;
                }
                nodes[v as usize] = x0;
            }
        }
        if moved == 0 {
            break;
        }
    }
    // untangling: a compass search on the nodes of inverted or poor hexahedra (surface nodes within
    // their patch or along their edge), each move kept if the worst hexahedron around gets better
    for _round in 0..20 {
        let mut poor: Vec<u32> = elems.iter().enumerate().filter(|(ei, _)| sj(&nodes, *ei) < 0.05).flat_map(|(_, e)| *e).collect();
        poor.sort_unstable();
        poor.dedup();
        if poor.is_empty() {
            break;
        }
        let mut improved = 0;
        for &v in &poor {
            let x0 = nodes[v as usize];
            let q0 = star(&nodes, v);
            let pv = on.get(&v).cloned();
            if pv.as_ref().is_some_and(|p| p.is_empty() || p.len() >= 3) {
                continue;
            }
            let mut best = (q0, x0);
            for st in [0.3 * h, 0.15 * h, 0.05 * h] {
                for ax in 0..3 {
                    for sg in [-1.0, 1.0] {
                        let mut y = x0;
                        y[ax] += sg * st;
                        if let Some(p) = &pv {
                            match solid.project_patches(p, y, h) {
                                Some(z) if solid.sdf(z).abs() <= 1e-6 * h && bpatches(solid, z, h).len() == p.len() => y = z,
                                _ => continue,
                            }
                        }
                        nodes[v as usize] = y;
                        let q = star(&nodes, v);
                        if q > best.0 {
                            best = (q, y);
                        }
                    }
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
    let mut m = Mesh { nodes, elems: elems.iter().map(|e| e.to_vec()).collect(), shape: ElemShape::Hex8, ..Default::default() };
    m.compact();
    m.finalize();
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

/// Smallest det J of a quadratic element (10-node tetrahedron or 20-node hexahedron) relative to
/// its straight-sided corner element.
fn quad_min_jacobian(x: &[V3]) -> f64 {
    if x.len() == 20 { hex20_min_jacobian(x) } else { tet10_min_jacobian(x) }
}

/// Smallest det J of a 20-node hexahedron (corners, then mid-edges 01 12 23 30 45 56 67 74 04 15 26
/// 37) at its nodes and centre, relative to that of its straight-sided (8-node) shape there.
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
    let mut pts = nat.clone();
    pts.push([0.0; 3]);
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
