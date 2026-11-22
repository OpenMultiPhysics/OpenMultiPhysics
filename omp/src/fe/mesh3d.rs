//! Solid meshing.
//!
//! * Tetrahedra: a Kuhn lattice (6 tetrahedra per cube) of spacing `size` is refined by
//!   Rivara longest-edge bisection (LEPP, always conforming) wherever the size field
//!   `h(x) = min(size, min_size + (growth − 1)·d(x))` is smaller than the element, with `d` the
//!   distance to the boundary. Lattice vertices near the boundary are then snapped onto the
//!   surface (each move is accepted only if every adjacent tetrahedron keeps a positive,
//!   non-degenerate volume) and elements outside the solid are discarded.
//! * Hexahedra: voxels of size `size` (uniform), boundary nodes snapped the same way. A part
//!   that is a single unrotated box gets an exact structured grid.
//! * Quadratic elements add mid-edge nodes, projected onto the surface on the boundary.

use super::geom::{Solid, V3, add, dist, scale, sub};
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
        let h = p.size;
        m.to_quadratic(p.shape, &|x| Some(solid.project(x, h)));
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
    while !hex && q.frac > JAGGED_FRACTION && tries < 3 && m.elems.len() < 150_000 {
        trial.min_size = trial.min_size.min(trial.size) * 0.5;
        // too many elements: keep the best mesh so far (reported below if still jagged)
        let Ok(m2) = build(&trial) else { break };
        let q2 = jaggedness(&m2, &solid);
        if std::env::var("OMP_MESH_VERBOSE").is_ok() {
            eprintln!("mesh refinement: min size {} → jagged {:.4} ({} of {} outside, {} elements)", trial.min_size, q2.frac, q2.outside, q2.jagged, m2.elems.len());
        }
        tries += 1;
        // worth its extra elements only if it clearly improves the boundary
        if q2.frac < 0.7 * q.frac {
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
    if q.frac > JAGGED_FRACTION {
        let at = q.worst.map(|w| format!(" (worst near ({}, {}, {}))", crate::model::fmt_num(w[0]), crate::model::fmt_num(w[1]), crate::model::fmt_num(w[2]))).unwrap_or_default();
        let suggest = crate::model::fmt_num(pp.min_size.min(pp.size) * 0.4);
        m.warnings.push(format!(
            "jagged boundary: {} of {} surface nodes lie off the true surface by up to {:.0} % of the local element size{at}. The elements are too large for small features of the geometry (holes, fillets, thin walls). {}",
            q.jagged,
            q.boundary,
            100.0 * q.max_dev,
            if hex { format!("Hexahedra are uniform: reduce the element size (e.g. ≤ {}) or use tetrahedra, which refine towards the boundary.", crate::model::fmt_num(pp.size * 0.4)) } else { format!("Reduce the minimum size (e.g. ≤ {suggest}) and the growth rate, or the element size.") }
        ));
    }
    m.jagged = q.frac;
    Ok(m)
}

/// Fraction of surface nodes off the surface above which a mesh counts as jagged (isolated
/// shallow notches where primitives meet are the normal approximation error of the mesher).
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
}

/// Distance of the boundary nodes from the true surface, relative to the local element size.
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
    q.frac = q.jagged as f64 / q.boundary.max(1) as f64;
    q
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
    let (n, o, d) = lattice(lo, hi, h, exact.is_some());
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
    if exact.is_none() {
        snap(&mut verts, &mut cand, &mut phi, solid);
    }
    // final selection
    let mut keep = vec![];
    for t in cand {
        let pts = t.map(|k| verts[k as usize]);
        let vol = tet_volume(pts[0], pts[1], pts[2], pts[3]);
        let l = dist(pts[0], pts[1]).max(dist(pts[2], pts[3])).max(dist(pts[0], pts[2]));
        if vol <= 1e-4 * l * l * l {
            continue;
        }
        if exact.is_none() {
            let c = scale(add(add(pts[0], pts[1]), add(pts[2], pts[3])), 0.25);
            if solid.sdf(c) > 0.0 {
                continue;
            }
        }
        keep.push(t.iter().map(|x| *x).collect::<Vec<u32>>());
    }
    let mut keep = keep;
    if exact.is_none() {
        let mut tets: Vec<[u32; 4]> = keep.iter().map(|t| [t[0], t[1], t[2], t[3]]).collect();
        cleanup(&mut verts, &mut tets, &mut phi, solid);
        keep = tets.iter().map(|t| t.to_vec()).collect();
    }
    let mut m = Mesh { nodes: verts, elems: keep, shape: ElemShape::Tet4, ..Default::default() };
    m.compact();
    m.finalize();
    Ok(m)
}

/// Removes the spikes and steps of the snapped boundary: tetrahedra still reaching outside the
/// solid through a vertex that could not be snapped are dropped, and boundary vertices left
/// inside the solid are pulled onto the surface (never inverting or flattening an element).
fn cleanup(verts: &mut [V3], tets: &mut Vec<[u32; 4]>, phi: &mut [f64], solid: &Solid) {
    for _round in 0..3 {
        // local element size at each vertex
        let mut hl: HashMap<u32, f64> = HashMap::new();
        for t in tets.iter() {
            for i in 0..4 {
                for j in i + 1..4 {
                    let l = dist(verts[t[i] as usize], verts[t[j] as usize]);
                    for k in [t[i], t[j]] {
                        let e = hl.entry(k).or_insert(f64::INFINITY);
                        *e = e.min(l);
                    }
                }
            }
        }
        let sdf = |phi: &mut [f64], verts: &[V3], v: u32| -> f64 {
            if phi[v as usize].is_nan() {
                phi[v as usize] = solid.sdf(verts[v as usize]);
            }
            phi[v as usize]
        };
        // (0) smooth interior vertices (Laplacian, never inverting) so that blocked snaps of
        // outside / stepped vertices become possible, then retry snapping the outside ones
        {
            let mut faces: HashMap<[u32; 3], u32> = HashMap::new();
            for t in tets.iter() {
                for f in [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]] {
                    let mut k = f;
                    k.sort_unstable();
                    *faces.entry(k).or_insert(0) += 1;
                }
            }
            let bset: std::collections::HashSet<u32> = faces.iter().filter(|(_, c)| **c == 1).flat_map(|(f, _)| f.iter().copied()).collect();
            let mut nb: HashMap<u32, Vec<u32>> = HashMap::new();
            let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
            for (i, t) in tets.iter().enumerate() {
                for a in 0..4 {
                    vt.entry(t[a]).or_default().push(i);
                    for b in 0..4 {
                        if a != b {
                            nb.entry(t[a]).or_default().push(t[b]);
                        }
                    }
                }
            }
            let quality_ok = |verts: &[V3], v: u32| {
                vt[&v].iter().all(|&ti| {
                    let p = tets[ti].map(|k| verts[k as usize]);
                    let l = dist(p[0], p[1]).max(dist(p[2], p[3])).max(dist(p[1], p[2]));
                    tet_volume(p[0], p[1], p[2], p[3]) > 0.02 * l * l * l
                })
            };
            let ids: Vec<u32> = nb.keys().copied().collect();
            for _sweep in 0..2 {
                for &v in &ids {
                    if bset.contains(&v) {
                        continue;
                    }
                    let mut ns = nb[&v].clone();
                    ns.sort_unstable();
                    ns.dedup();
                    let c = ns.iter().fold([0.0; 3], |a, k| add(a, verts[*k as usize]));
                    let c = scale(c, 1.0 / ns.len() as f64);
                    let x0 = verts[v as usize];
                    verts[v as usize] = c;
                    if solid.sdf(c) >= 0.0 || !quality_ok(verts, v) {
                        verts[v as usize] = x0;
                    } else {
                        phi[v as usize] = f64::NAN;
                    }
                }
            }
            // retry snapping the vertices left outside (and stepped boundary vertices)
            for &v in &ids {
                let h = hl[&v];
                let f = sdf(phi, verts, v);
                if !(f > 0.05 * h || (bset.contains(&v) && f < -0.05 * h)) {
                    continue;
                }
                let x0 = verts[v as usize];
                let target = solid.project(x0, h);
                if dist(target, x0) > 1.2 * h {
                    continue;
                }
                for frac in [1.0, 0.75, 0.5] {
                    verts[v as usize] = add(x0, scale(sub(target, x0), frac));
                    if quality_ok(verts, v) {
                        phi[v as usize] = if frac == 1.0 { 0.0 } else { solid.sdf(verts[v as usize]) };
                        break;
                    }
                    verts[v as usize] = x0;
                }
            }
        }
        // (a) spikes: a vertex well outside the solid
        let before = tets.len();
        tets.retain(|t| t.iter().all(|&v| sdf(phi, verts, v) <= 0.2 * hl[&v]));
        // (b) steps: boundary vertices inside the solid moved onto the surface
        let mut faces: HashMap<[u32; 3], u32> = HashMap::new();
        for t in tets.iter() {
            for f in [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]] {
                let mut k = f;
                k.sort_unstable();
                *faces.entry(k).or_insert(0) += 1;
            }
        }
        let mut bverts: Vec<u32> = faces.iter().filter(|(_, c)| **c == 1).flat_map(|(f, _)| f.iter().copied()).collect();
        bverts.sort_unstable();
        bverts.dedup();
        let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
        for (i, t) in tets.iter().enumerate() {
            for k in t {
                vt.entry(*k).or_default().push(i);
            }
        }
        let mut moved = 0;
        for v in bverts {
            let h = hl[&v];
            let f = sdf(phi, verts, v);
            if f.abs() <= 0.05 * h {
                continue;
            }
            let x0 = verts[v as usize];
            let target = solid.project(x0, h);
            if dist(target, x0) > 1.2 * h {
                continue;
            }
            for frac in [1.0, 0.75, 0.5] {
                verts[v as usize] = add(x0, scale(sub(target, x0), frac));
                let ok = vt[&v].iter().all(|&ti| {
                    let p = tets[ti].map(|k| verts[k as usize]);
                    let l = dist(p[0], p[1]).max(dist(p[2], p[3])).max(dist(p[1], p[2]));
                    tet_volume(p[0], p[1], p[2], p[3]) > 0.02 * l * l * l
                });
                if ok {
                    phi[v as usize] = if frac == 1.0 { 0.0 } else { solid.sdf(verts[v as usize]) };
                    moved += 1;
                    break;
                }
                verts[v as usize] = x0;
            }
        }
        if moved == 0 && tets.len() == before {
            break;
        }
    }
}

/// Snaps vertices of boundary-crossing tetrahedra onto the surface without inverting or
/// flattening any element.
fn snap(verts: &mut [V3], tets: &mut [[u32; 4]], phi: &mut [f64], solid: &Solid) {
    let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, t) in tets.iter().enumerate() {
        for k in t {
            vt.entry(*k).or_default().push(i);
        }
    }
    let local_h = |verts: &[V3], v: u32, vt: &HashMap<u32, Vec<usize>>| -> f64 {
        let mut l = f64::INFINITY;
        for &ti in &vt[&v] {
            let t = tets[ti];
            for k in t {
                if k != v {
                    l = l.min(dist(verts[k as usize], verts[v as usize]));
                }
            }
        }
        l
    };
    let ok_volumes = |verts: &[V3], v: u32, vt: &HashMap<u32, Vec<usize>>| -> bool {
        vt[&v].iter().all(|&ti| {
            let t = tets[ti];
            let p = t.map(|k| verts[k as usize]);
            let l = dist(p[0], p[1]).max(dist(p[2], p[3])).max(dist(p[1], p[2]));
            tet_volume(p[0], p[1], p[2], p[3]) > 0.02 * l * l * l
        })
    };
    let mut order: Vec<u32> = vt.keys().copied().collect();
    // near-surface vertices first (both sides), then the remaining outside vertices
    order.sort_by(|a, b| phi[*a as usize].abs().partial_cmp(&phi[*b as usize].abs()).unwrap_or(std::cmp::Ordering::Equal));
    for pass in 0..2 {
        for &v in &order {
            let f = phi[v as usize];
            let h = local_h(verts, v, &vt);
            let cand = if pass == 0 { f.abs() < 0.35 * h } else { f > 0.0 };
            if !cand || f.abs() < 1e-12 {
                continue;
            }
            let x0 = verts[v as usize];
            let target = solid.project(x0, h);
            if dist(target, x0) > 1.2 * h {
                continue;
            }
            for frac in [1.0, 0.75, 0.5] {
                verts[v as usize] = add(x0, scale(sub(target, x0), frac));
                if ok_volumes(verts, v, &vt) {
                    phi[v as usize] = if frac == 1.0 { 0.0 } else { solid.sdf(verts[v as usize]) };
                    break;
                }
                verts[v as usize] = x0;
            }
        }
    }
}

// ------------------------------------------------------------------ hexahedra

fn hex_mesh(solid: &Solid, p: &MeshParams) -> Result<Mesh, String> {
    let bb = solid.bbox();
    let h = p.size;
    let exact = solid.single_box();
    let (lo, hi) = match exact {
        Some(b) => (b.lo, b.hi),
        None => (bb.lo, bb.hi),
    };
    let (n, o, d) = lattice(lo, hi, h, exact.is_some());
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
                let c = [o[0] + (i as f64 + 0.5) * d[0], o[1] + (j as f64 + 0.5) * d[1], o[2] + (k as f64 + 0.5) * d[2]];
                if exact.is_none() && solid.sdf(c) > 0.0 {
                    continue;
                }
                elems.push(vec![
                    vid(i, j, k),
                    vid(i + 1, j, k),
                    vid(i + 1, j + 1, k),
                    vid(i, j + 1, k),
                    vid(i, j, k + 1),
                    vid(i + 1, j, k + 1),
                    vid(i + 1, j + 1, k + 1),
                    vid(i, j + 1, k + 1),
                ]);
            }
        }
    }
    let mut m = Mesh { nodes: verts, elems, shape: ElemShape::Hex8, ..Default::default() };
    m.compact();
    m.finalize();
    if exact.is_none() {
        // snap boundary nodes onto the surface while every adjacent hex stays valid
        let mut nh: HashMap<u32, Vec<usize>> = HashMap::new();
        for (ei, e) in m.elems.iter().enumerate() {
            for k in e {
                nh.entry(*k).or_default().push(ei);
            }
        }
        let corner_ok = |nodes: &[V3], e: &[u32]| -> bool {
            // the 8 corner tetrahedra of a hexahedron must be positive
            let p = |k: usize| nodes[e[k] as usize];
            let tets = [[0, 1, 3, 4], [1, 2, 0, 5], [2, 3, 1, 6], [3, 0, 2, 7], [4, 7, 5, 0], [5, 4, 6, 1], [6, 5, 7, 2], [7, 6, 4, 3]];
            let l = dist(p(0), p(6));
            tets.iter().all(|t| tet_volume(p(t[0]), p(t[1]), p(t[2]), p(t[3])) > 0.01 * l * l * l)
        };
        for v in 0..m.nodes.len() {
            if !m.boundary[v] {
                continue;
            }
            let x0 = m.nodes[v];
            let target = solid.project(x0, h);
            if dist(x0, target) > 0.9 * h {
                continue;
            }
            for frac in [1.0, 0.6, 0.3] {
                m.nodes[v] = add(x0, scale(sub(target, x0), frac));
                if nh[&(v as u32)].iter().all(|&ei| corner_ok(&m.nodes, &m.elems[ei])) {
                    break;
                }
                m.nodes[v] = x0;
            }
        }
        if p.min_size < 0.99 * h {
            m.warnings.push("hexahedral meshes are uniform: minimum size and growth rate apply to tetrahedra only".into());
        }
    }
    Ok(m)
}
