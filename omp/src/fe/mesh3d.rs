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
    let mut m = match p.shape.linear() {
        ElemShape::Hex8 => hex_mesh(&solid, p)?,
        _ => tet_mesh(&solid, p)?,
    };
    let h = p.size;
    m.to_quadratic(p.shape, &|x| Some(solid.project(x, h)));
    m.finalize();
    Ok(m)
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
    let mut m = Mesh { nodes: verts, elems: keep, shape: ElemShape::Tet4, ..Default::default() };
    m.compact();
    m.finalize();
    Ok(m)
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
