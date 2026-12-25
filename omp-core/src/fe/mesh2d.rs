//! Shell meshing in the part plane (or of an imported triangulated surface).
//!
//! Triangles: a lattice of right triangles of size `size` (offset by irrational fractions of
//! `size`, so its lines do not coincide with sides of the outline), refined by longest-edge
//! bisection towards the boundary following the size field `min(size, min_size + (growth − 1)·d)`.
//! The lattice is fitted to the outline by isosurface stuffing (vertices close to the outline move
//! onto it, triangles crossing it are cut along it), corners are recovered (boundary vertices move
//! onto them or boundary edges are split there) and the triangles are smoothed, so every boundary
//! node lies exactly on the outline (circles, ellipses, sides) and every boundary edge on one
//! piece of it. Quadrilaterals: a structured grid when the region is a single rectangle,
//! otherwise pairs of triangles are merged and split conformingly, with new boundary nodes on the
//! outline. Mid-side nodes of quadratic elements on the boundary lie on the outline.

use super::geom::{MultiDomain, Region, SdfEval, V2, V3, add, dist, scale};
use super::{ElemShape, FePart, Mesh, MeshParams, Shape};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

pub fn mesh(part: &FePart, p: &MeshParams) -> Result<Mesh, String> {
    let quad = p.shape.linear() == ElemShape::Quad4;
    if let Some(f) = part.features.iter().find(|f| matches!(f.shape, Shape::ShellMesh { .. })) {
        let Shape::ShellMesh { path, scale: sc, offset } = &f.shape else { unreachable!() };
        if path.is_empty() {
            return Err("choose a surface mesh file (.stl / .obj)".into());
        }
        let (v, t) = super::io::read_surface(path)?;
        let nodes: Vec<V3> = v.into_iter().map(|x| add(scale(x, *sc), *offset)).collect();
        let mut m = Mesh {
            nodes,
            elems: t.into_iter().map(|t| t.to_vec()).collect(),
            shape: ElemShape::Tri3,
            ..Default::default()
        };
        subdivide(&mut m, p.size);
        if quad {
            m = tri_to_quad(&m);
        }
        m.compact();
        m.to_quadratic(p.shape, &|_| None);
        m.finalize();
        m.elem_region = vec![0; m.elems.len()];
        return Ok(m);
    }
    let region = Region::new(&part.features)?;
    // midpoint of a boundary edge a–b on the outline piece shared by its ends
    let on_outline = |a: V2, b: V2| -> Option<V2> {
        let l = d2(a, b);
        let ks = common(&bpatches(&region, a, l), &bpatches(&region, b, l));
        let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
        let x = region.project_patches(&ks[..ks.len().min(1)], mid, l)?;
        (!ks.is_empty() && region.sdf(x).abs() < 1e-6 * l && d2(x, mid) < 0.25 * l).then_some(x)
    };
    let (uv, elems, shape) = if let (Some((lo, hi)), true) = (region.single_rect(), quad) {
        structured(lo, hi, p.size)
    } else {
        let (uv, tris) = tri_mesh(&region, p)?;
        if quad {
            let m = tri_to_quad_uv(&uv, &tris, &on_outline);
            (m.0, m.1, ElemShape::Quad4)
        } else {
            (uv, tris.into_iter().map(|t| t.to_vec()).collect(), ElemShape::Tri3)
        }
    };
    // in the part plane first: quadratic mid-side nodes and the outline piece of every boundary edge
    let mut m = Mesh { nodes: uv.iter().map(|q| [q[0], q[1], 0.0]).collect(), elems, shape, ..Default::default() };
    m.compact();
    m.to_quadratic(p.shape, &|_| None);
    m.finalize();
    let uvp = |x: V3| [x[0], x[1]];
    let mut fp = Vec::with_capacity(m.bfaces.len());
    let mut moves = vec![];
    for f in &m.bfaces {
        let (a, b) = (uvp(m.nodes[f.nodes[0] as usize]), uvp(m.nodes[f.nodes[1] as usize]));
        let l = d2(a, b);
        let ks = common(&bpatches(&region, a, l), &bpatches(&region, b, l));
        fp.push(ks.first().map(|k| *k as u32).unwrap_or(u32::MAX));
        if f.nodes.len() > 2
            && let Some(x) = on_outline(a, b)
        {
            moves.push((f.nodes[2], x));
        }
    }
    for (n, x) in moves {
        m.nodes[n as usize] = [x[0], x[1], 0.0];
    }
    for n in m.nodes.iter_mut() {
        *n = part.plane.to_world([n[0], n[1]]);
    }
    m.finalize();
    m.face_patch = fp;
    m.elem_region = vec![0; m.elems.len()];
    Ok(m)
}

fn structured(lo: V2, hi: V2, h: f64) -> (Vec<V2>, Vec<Vec<u32>>, ElemShape) {
    let nx = (((hi[0] - lo[0]) / h).round() as usize).max(1);
    let ny = (((hi[1] - lo[1]) / h).round() as usize).max(1);
    let mut uv = vec![];
    for i in 0..=nx {
        for j in 0..=ny {
            uv.push([lo[0] + (hi[0] - lo[0]) * i as f64 / nx as f64, lo[1] + (hi[1] - lo[1]) * j as f64 / ny as f64]);
        }
    }
    let id = |i: usize, j: usize| (i * (ny + 1) + j) as u32;
    let mut el = vec![];
    for i in 0..nx {
        for j in 0..ny {
            el.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    (uv, el, ElemShape::Quad4)
}

pub(crate) fn d2(a: V2, b: V2) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}
pub(crate) fn area(a: V2, b: V2, c: V2) -> f64 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
}

pub(crate) struct TriMesh {
    pub(crate) v: Vec<V2>,
    pub(crate) t: Vec<[u32; 3]>,
    pub(crate) alive: Vec<bool>,
    pub(crate) et: HashMap<(u32, u32), Vec<u32>>,
}

pub(crate) fn ek(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

impl TriMesh {
    pub(crate) fn add(&mut self, t: [u32; 3]) {
        let id = self.t.len() as u32;
        self.t.push(t);
        self.alive.push(true);
        for k in 0..3 {
            self.et.entry(ek(t[k], t[(k + 1) % 3])).or_default().push(id);
        }
    }
    pub(crate) fn kill(&mut self, id: u32) {
        self.alive[id as usize] = false;
        let t = self.t[id as usize];
        for k in 0..3 {
            if let Some(l) = self.et.get_mut(&ek(t[k], t[(k + 1) % 3])) {
                l.retain(|x| *x != id);
            }
        }
    }
    pub(crate) fn longest(&self, id: u32) -> (u32, u32) {
        let t = self.t[id as usize];
        let mut best = (f64::NEG_INFINITY, (0, 0));
        for k in 0..3 {
            let e = ek(t[k], t[(k + 1) % 3]);
            let l = d2(self.v[e.0 as usize], self.v[e.1 as usize]);
            // Strict total order guarantees Rivara longest-edge propagation terminates.
            if l != best.0 {
                if l > best.0 {
                    best = (l, e);
                }
            } else if e > best.1 {
                best = (l, e);
            }
        }
        best.1
    }
    pub(crate) fn refine_edge(&mut self, e0: (u32, u32)) {
        let mut stack = vec![e0];
        let mut guard = 0;
        while let Some(&e) = stack.last() {
            guard += 1;
            if guard > 1_000_000 {
                break;
            }
            let ts = self.et.get(&e).cloned().unwrap_or_default();
            if ts.is_empty() {
                stack.pop();
                continue;
            }
            if let Some(l) = ts.iter().find_map(|&t| {
                let l = self.longest(t);
                (l != e).then_some(l)
            }) {
                if !stack.contains(&l) {
                    stack.push(l);
                    continue;
                }
            }
            let m = self.v.len() as u32;
            let (a, b) = (self.v[e.0 as usize], self.v[e.1 as usize]);
            self.v.push([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
            for t in ts {
                let old = self.t[t as usize];
                self.kill(t);
                let mut x = old;
                let mut y = old;
                for k in 0..3 {
                    if old[k] == e.1 {
                        x[k] = m;
                    }
                    if old[k] == e.0 {
                        y[k] = m;
                    }
                }
                self.add(x);
                self.add(y);
            }
            stack.pop();
        }
    }
}

fn tri_mesh(region: &Region, p: &MeshParams) -> Result<(Vec<V2>, Vec<[u32; 3]>), String> {
    let (lo, hi) = region.bbox();
    let h = p.size;
    // (one cell more, shifted by irrational fractions of the spacing below: lattice lines do not
    // coincide with sides of the outline)
    let nx = ((hi[0] - lo[0]) / h).ceil() as usize + 3;
    let ny = ((hi[1] - lo[1]) / h).ceil() as usize + 3;
    if (nx + 1) * (ny + 1) > 4_000_000 {
        return Err("element size too small for the shell".into());
    }
    let ox = lo[0] - 0.5 * ((nx - 1) as f64 * h - (hi[0] - lo[0])) - 0.2763932 * h;
    let oy = lo[1] - 0.5 * ((ny - 1) as f64 * h - (hi[1] - lo[1])) - 0.1458980 * h;
    let id = |i: usize, j: usize| (i * (ny + 1) + j) as u32;
    let mut tm = TriMesh { v: vec![], t: vec![], alive: vec![], et: HashMap::new() };
    for i in 0..=nx {
        for j in 0..=ny {
            tm.v.push([ox + i as f64 * h, oy + j as f64 * h]);
        }
    }
    for i in 0..nx {
        for j in 0..ny {
            let c = [ox + (i as f64 + 0.5) * h, oy + (j as f64 + 0.5) * h];
            if region.sdf(c) > 1.5 * h {
                continue;
            }
            // alternate diagonals (criss-cross pattern keeps the lattice symmetric)
            if (i + j) % 2 == 0 {
                tm.add([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tm.add([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            } else {
                tm.add([id(i, j), id(i + 1, j), id(i, j + 1)]);
                tm.add([id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
    }
    let hmin = p.min_size.clamp(h * 0.02, h);
    let g = p.growth.max(1.0);
    if hmin < 0.99 * h {
        let mut skip = vec![false; tm.t.len()];
        for _ in 0..14 {
            skip.resize(tm.t.len(), false);
            let mut todo = vec![];
            for idt in 0..tm.t.len() as u32 {
                if !tm.alive[idt as usize] || skip[idt as usize] {
                    continue;
                }
                let t = tm.t[idt as usize];
                let c = [
                    (tm.v[t[0] as usize][0] + tm.v[t[1] as usize][0] + tm.v[t[2] as usize][0]) / 3.0,
                    (tm.v[t[0] as usize][1] + tm.v[t[1] as usize][1] + tm.v[t[2] as usize][1]) / 3.0,
                ];
                let e = tm.longest(idt);
                let l = d2(tm.v[e.0 as usize], tm.v[e.1 as usize]);
                let sd = region.sdf(c);
                if sd > 2.5 * l {
                    skip[idt as usize] = true;
                    continue;
                }
                if sd > l {
                    continue;
                }
                if l > 1.5 * (hmin + (g - 1.0) * sd.abs()).min(h) {
                    todo.push(e);
                }
            }
            if todo.is_empty() {
                break;
            }
            for e in todo {
                tm.refine_edge(e);
            }
        }
    }
    let mut phi = vec![f64::NAN; tm.v.len()];
    let mut cand: Vec<[u32; 3]> = vec![];
    for idt in 0..tm.t.len() {
        if !tm.alive[idt] {
            continue;
        }
        let mut t = tm.t[idt];
        let mut any = false;
        for k in t {
            if phi[k as usize].is_nan() {
                phi[k as usize] = region.sdf(tm.v[k as usize]);
            }
            any |= phi[k as usize] < 0.0;
        }
        if any {
            if area(tm.v[t[0] as usize], tm.v[t[1] as usize], tm.v[t[2] as usize]) < 0.0 {
                t.swap(1, 2);
            }
            cand.push(t);
        }
    }
    let mut verts = tm.v;
    let mut tris = stuff(&mut verts, &cand, &mut phi, region);
    corners(&mut verts, &mut tris, region);
    smooth(&mut verts, &tris, region);
    Ok((verts, tris))
}

/// Shape quality of a triangle: 4√3·A / Σ l² (1 for the equilateral triangle, ≤ 0 if flat or
/// inverted).
pub fn tri_quality(a: V2, b: V2, c: V2) -> f64 {
    let s = d2(a, b).powi(2) + d2(b, c).powi(2) + d2(c, a).powi(2);
    if s <= 0.0 { 0.0 } else { 4.0 * 3f64.sqrt() * area(a, b, c) / s }
}

/// Cut points closer than this fraction of the edge length to a lattice vertex move the vertex
/// onto the outline instead.
pub(crate) const WARP: f64 = 0.3;

/// A vertex is not moved onto the outline if a triangle around it would then have all its
/// vertices on the outline (and be dropped) although its centre lies deeper inside than this
/// fraction of its size (a strip about one lattice cell wide).
pub(crate) const DEPTH: f64 = 0.1;

/// Point where the segment a→b (signed distances of opposite sign) crosses the outline (Illinois
/// regula falsi).
fn edge_root(region: &Region, a: V2, fa: f64, b: V2, fb: f64) -> V2 {
    let l = d2(a, b);
    let at = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    let (mut t0, mut f0, mut t1, mut f1) = (0.0, fa, 1.0, fb);
    let mut side = 0;
    let mut t = 0.5;
    for _ in 0..80 {
        t = if (f1 - f0).abs() > 0.0 { (t0 * f1 - t1 * f0) / (f1 - f0) } else { 0.5 * (t0 + t1) };
        if !(t > t0 && t < t1) {
            t = 0.5 * (t0 + t1);
        }
        let f = region.sdf(at(t));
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

/// Isosurface stuffing in the plane (as for solids): vertices with a crossing of the outline on
/// one of their edges close to them move onto it, the triangles still crossing it are cut along
/// it. Every boundary vertex of the result lies on the outline.
fn stuff(verts: &mut Vec<V2>, tris: &[[u32; 3]], phi: &mut Vec<f64>, region: &Region) -> Vec<[u32; 3]> {
    let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut nb: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            vt.entry(t[k]).or_default().push(i);
            nb.entry(t[k]).or_default().push(t[(k + 1) % 3]);
            nb.entry(t[(k + 1) % 3]).or_default().push(t[k]);
        }
    }
    for l in nb.values_mut() {
        l.sort_unstable();
        l.dedup();
    }
    let mut roots: HashMap<(u32, u32), V2> = HashMap::new();
    let mut root = |verts: &[V2], phi: &[f64], a: u32, b: u32| -> V2 {
        *roots.entry(ek(a, b)).or_insert_with(|| {
            let (i, j) = ek(a, b);
            edge_root(region, verts[i as usize], phi[i as usize], verts[j as usize], phi[j as usize])
        })
    };
    let mut order: Vec<u32> = nb.keys().copied().collect();
    order.sort_unstable();
    order.sort_by(|a, b| {
        phi[*a as usize].abs().partial_cmp(&phi[*b as usize].abs()).unwrap_or(std::cmp::Ordering::Equal)
    });
    for v in order {
        let f = phi[v as usize];
        if f == 0.0 {
            continue;
        }
        let x0 = verts[v as usize];
        let mut best: Option<(f64, V2)> = None;
        for &w in &nb[&v] {
            if !(f * phi[w as usize] < 0.0) {
                continue;
            }
            let c = root(verts, phi, v, w);
            let frac = d2(c, x0) / d2(verts[w as usize], x0).max(1e-300);
            if frac < WARP && best.is_none_or(|b| frac < b.0) {
                best = Some((frac, c));
            }
        }
        let Some((_, c)) = best else { continue };
        verts[v as usize] = c;
        let ok = vt[&v].iter().all(|&ti| {
            let t = tris[ti];
            let p = t.map(|k| verts[k as usize]);
            if !t.iter().any(|k| *k != v && phi[*k as usize] < 0.0) {
                if t.iter().all(|k| *k == v || phi[*k as usize] == 0.0) {
                    let size = (d2(p[0], p[1]) + d2(p[1], p[2]) + d2(p[2], p[0])) / 3.0;
                    let cen = [(p[0][0] + p[1][0] + p[2][0]) / 3.0, (p[0][1] + p[1][1] + p[2][1]) / 3.0];
                    return region.sdf(cen) >= -DEPTH * size;
                }
                return true;
            }
            tri_quality(p[0], p[1], p[2]) > 1e-3
        });
        if ok {
            phi[v as usize] = 0.0;
        } else {
            verts[v as usize] = x0;
        }
    }
    let mut cuts: HashMap<(u32, u32), u32> = HashMap::new();
    let mut out: Vec<[u32; 3]> = vec![];
    for t in tris {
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
        if pos.is_empty() && !neg.is_empty() {
            out.push(*t);
            continue;
        }
        if neg.is_empty() {
            continue;
        }
        let mut cut = |verts: &mut Vec<V2>, phi: &mut Vec<f64>, a: u32, b: u32| -> u32 {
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
        let mut pieces: Vec<[u32; 3]> = vec![];
        match (neg.len(), zer.len(), pos.len()) {
            (2, 0, 1) => {
                let (a, b, c) = (neg[0], neg[1], pos[0]);
                let q = [a, b, cut(verts, phi, b, c), cut(verts, phi, a, c)];
                // the diagonal of the quad through its lowest vertex number
                let m = *q.iter().min().unwrap();
                if m == q[0] || m == q[2] {
                    pieces.push([q[0], q[1], q[2]]);
                    pieces.push([q[0], q[2], q[3]]);
                } else {
                    pieces.push([q[1], q[2], q[3]]);
                    pieces.push([q[1], q[3], q[0]]);
                }
            }
            (1, 0, 2) => {
                let a = neg[0];
                pieces.push([a, cut(verts, phi, a, pos[0]), cut(verts, phi, a, pos[1])]);
            }
            (1, 1, 1) => {
                let a = neg[0];
                pieces.push([a, zer[0], cut(verts, phi, a, pos[0])]);
            }
            _ => {}
        }
        for mut pc in pieces {
            if area(verts[pc[0] as usize], verts[pc[1] as usize], verts[pc[2] as usize]) < 0.0 {
                pc.swap(1, 2);
            }
            out.push(pc);
        }
    }
    out.retain(|t| tri_quality(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]) > 1e-6);
    out
}

/// Boundary edges (edges of one triangle only), with their triangle.
fn boundary_edges(tris: &[[u32; 3]]) -> Vec<((u32, u32), usize)> {
    let mut c: HashMap<(u32, u32), (u32, usize)> = HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let e = c.entry(ek(t[k], t[(k + 1) % 3])).or_insert((0, i));
            e.0 += 1;
        }
    }
    let mut out: Vec<((u32, u32), usize)> = c.into_iter().filter(|(_, v)| v.0 == 1).map(|(e, v)| (e, v.1)).collect();
    out.sort_unstable();
    out
}

fn common(a: &[u16], b: &[u16]) -> Vec<u16> {
    a.iter().filter(|x| b.contains(x)).copied().collect()
}

/// Does outline piece `b` bound the region near its point `x`, apart from the pieces `on` (a true
/// corner, not a side buried inside another primitive)?
fn genuine(region: &Region, b: u16, x: V2, on: &[u16], h: f64) -> bool {
    let eps = 0.1 * h;
    let n = region.patch_normal(b as usize, x, 1e-7 * h);
    [1.0, -1.0].iter().any(|s| {
        let y0 = [x[0] - s * n[1] * eps, x[1] + s * n[0] * eps];
        let Some(y) = region.project_patches(&[b], y0, h) else { return false };
        region.sdf(y).abs() < 1e-6 * h && on.iter().all(|a| region.patch_value(*a as usize, y).abs() > 0.05 * eps)
    })
}

/// Outline pieces through the boundary point `x` that bound the region near it.
pub(crate) fn bpatches(region: &Region, x: V2, h: f64) -> Vec<u16> {
    let all = region.patches_at(x, 1e-6 * h);
    if all.len() < 2 {
        return all;
    }
    let n: Vec<V2> = all.iter().map(|k| region.patch_normal(*k as usize, x, 1e-7 * h)).collect();
    let real: Vec<u16> = (0..all.len())
        .filter(|&i| {
            let others: Vec<u16> = (0..all.len())
                .filter(|&j| j != i && (n[i][0] * n[j][0] + n[i][1] * n[j][1]).abs() < 0.999)
                .map(|j| all[j])
                .collect();
            genuine(region, all[i], x, &others, h)
        })
        .map(|i| all[i])
        .collect();
    if real.is_empty() { all } else { real }
}

/// Corners of the outline: boundary vertices close to a corner move onto it, and boundary edges
/// spanning two outline pieces are split at the corner between them, so that every boundary edge
/// lies on one piece.
fn corners(verts: &mut Vec<V2>, tris: &mut Vec<[u32; 3]>, region: &Region) {
    for _round in 0..4 {
        let be = boundary_edges(tris);
        let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut hs: HashMap<u32, (f64, u32)> = HashMap::new();
        for (i, t) in tris.iter().enumerate() {
            for k in 0..3 {
                vt.entry(t[k]).or_default().push(i);
                let l = d2(verts[t[k] as usize], verts[t[(k + 1) % 3] as usize]);
                for v in [t[k], t[(k + 1) % 3]] {
                    let s = hs.entry(v).or_insert((0.0, 0));
                    s.0 += l;
                    s.1 += 1;
                }
            }
        }
        let hl = |v: u32| hs[&v].0 / hs[&v].1 as f64;
        let mut on: HashMap<u32, Vec<u16>> = HashMap::new();
        for ((a, b), _) in &be {
            for v in [*a, *b] {
                if !on.contains_key(&v) {
                    on.insert(v, bpatches(region, verts[v as usize], hl(v)));
                }
            }
        }
        let star_q = |verts: &[V2], tris: &[[u32; 3]], v: u32| {
            vt[&v]
                .iter()
                .map(|ti| {
                    let t = tris[*ti];
                    tri_quality(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize])
                })
                .fold(f64::INFINITY, f64::min)
        };
        let mut changed = 0;
        let mut touched = vec![false; tris.len()];
        for ((a, b), ti) in be {
            let (pa, pb) = (on[&a].clone(), on[&b].clone());
            if !common(&pa, &pb).is_empty() || pa.is_empty() || pb.is_empty() || touched[ti] {
                continue;
            }
            // the corner between the two pieces nearest to the edge
            let mid = [
                (verts[a as usize][0] + verts[b as usize][0]) * 0.5,
                (verts[a as usize][1] + verts[b as usize][1]) * 0.5,
            ];
            let l = d2(verts[a as usize], verts[b as usize]);
            let mut best: Option<(f64, V2)> = None;
            for ka in &pa {
                for kb in &pb {
                    if let Some(x) = region.project_patches(&[*ka, *kb], mid, l)
                        && region.sdf(x).abs() < 1e-6 * l
                        && best.is_none_or(|b| d2(x, mid) < b.0)
                    {
                        best = Some((d2(x, mid), x));
                    }
                }
            }
            let Some((_, x)) = best else { continue };
            // move the nearer end onto the corner, or split the edge there
            let mut done = false;
            let mut ends = [(d2(verts[a as usize], x), a), (d2(verts[b as usize], x), b)];
            ends.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap());
            for (d, v) in ends {
                if d > 0.35 * hl(v) || vt[&v].iter().any(|t| touched[*t]) {
                    continue;
                }
                let x0 = verts[v as usize];
                let q0 = star_q(verts, tris, v);
                verts[v as usize] = x;
                if star_q(verts, tris, v) > 0.05f64.min(0.5 * q0) {
                    for t in &vt[&v] {
                        touched[*t] = true;
                    }
                    done = true;
                    break;
                }
                verts[v as usize] = x0;
            }
            if !done && d2(x, mid) < 0.75 * l {
                let t = tris[ti];
                let m = verts.len() as u32;
                verts.push(x);
                let t1 = t.map(|k| if k == b { m } else { k });
                let t2 = t.map(|k| if k == a { m } else { k });
                let q = |t: [u32; 3]| tri_quality(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
                if q(t1) > 0.02 && q(t2) > 0.02 {
                    tris[ti] = t1;
                    tris.push(t2);
                    touched[ti] = true;
                    done = true;
                } else {
                    verts.pop();
                }
            }
            if done {
                changed += 1;
            }
        }
        if changed == 0 {
            break;
        }
    }
}

/// Smoothing that never lowers the worst adjacent triangle: interior vertices towards the centre
/// of their neighbours, boundary vertices along their outline piece (corners stay).
fn smooth(verts: &mut [V2], tris: &[[u32; 3]], region: &Region) {
    let be = boundary_edges(tris);
    let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
    let mut nb: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            vt.entry(t[k]).or_default().push(i);
            nb.entry(t[k]).or_default().push(t[(k + 1) % 3]);
            nb.entry(t[(k + 1) % 3]).or_default().push(t[k]);
        }
    }
    let mut bnb: HashMap<u32, Vec<u32>> = HashMap::new();
    for ((a, b), _) in &be {
        bnb.entry(*a).or_default().push(*b);
        bnb.entry(*b).or_default().push(*a);
    }
    for l in nb.values_mut() {
        l.sort_unstable();
        l.dedup();
    }
    let hl = |verts: &[V2], v: u32| {
        nb[&v].iter().map(|w| d2(verts[*w as usize], verts[v as usize])).sum::<f64>() / nb[&v].len() as f64
    };
    let on: HashMap<u32, Vec<u16>> =
        bnb.keys().map(|v| (*v, bpatches(region, verts[*v as usize], hl(verts, *v)))).collect();
    let mut ids: Vec<u32> = nb.keys().copied().collect();
    ids.sort_unstable();
    let star_q = |verts: &[V2], v: u32| {
        vt[&v]
            .iter()
            .map(|ti| {
                let t = tris[*ti];
                tri_quality(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize])
            })
            .fold(f64::INFINITY, f64::min)
    };
    for _sweep in 0..4 {
        for &v in &ids {
            let x0 = verts[v as usize];
            let target = if let Some(pv) = on.get(&v) {
                if pv.len() != 1 {
                    continue;
                }
                let same: Vec<u32> = bnb[&v].iter().copied().filter(|w| on[w].contains(&pv[0])).collect();
                if same.len() < 2 {
                    continue;
                }
                let c = [
                    (verts[same[0] as usize][0] + verts[same[1] as usize][0]) * 0.5,
                    (verts[same[0] as usize][1] + verts[same[1] as usize][1]) * 0.5,
                ];
                let h = hl(verts, v);
                let Some(x) = region.project_patches(pv, c, h) else { continue };
                if region.sdf(x).abs() > 1e-6 * h || d2(x, x0) > 0.5 * h || bpatches(region, x, h).len() != 1 {
                    continue;
                }
                x
            } else {
                let n = nb[&v].len() as f64;
                nb[&v]
                    .iter()
                    .fold([0.0, 0.0], |a, w| [a[0] + verts[*w as usize][0] / n, a[1] + verts[*w as usize][1] / n])
            };
            let q0 = star_q(verts, v);
            let h = hl(verts, v);
            let mut accepted = false;
            for alpha in [1.0, 0.5, 0.25] {
                let cand = if alpha == 1.0 {
                    target
                } else {
                    let raw = [x0[0] + alpha * (target[0] - x0[0]), x0[1] + alpha * (target[1] - x0[1])];
                    if let Some(pv) = on.get(&v) {
                        let Some(x) = region.project_patches(pv, raw, h) else { continue };
                        if region.sdf(x).abs() > 1e-6 * h || bpatches(region, x, h).len() != 1 {
                            continue;
                        }
                        x
                    } else {
                        raw
                    }
                };
                verts[v as usize] = cand;
                if star_q(verts, v) > q0 {
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                verts[v as usize] = x0;
            }
        }
    }
    // Optimization-based local search for poorly shaped triangles near holes and corners.
    for _round in 0..3 {
        let mut improved = 0usize;
        for &v in &ids {
            let q0 = star_q(verts, v);
            if q0 >= 0.35 {
                continue;
            }
            let x0 = verts[v as usize];
            let h = hl(verts, v);
            let dirs: Vec<V2> = if let Some(pv) = on.get(&v) {
                if pv.len() != 1 {
                    continue;
                }
                let n = region.patch_normal(pv[0] as usize, x0, 1e-7 * h);
                vec![[-n[1], n[0]]]
            } else {
                vec![[1.0, 0.0], [0.0, 1.0]]
            };
            let mut best = (q0, x0);
            for frac in [0.15, 0.075, 0.03] {
                let step = frac * h;
                for &dir in &dirs {
                    for sg in [-1.0, 1.0] {
                        let raw = [x0[0] + sg * step * dir[0], x0[1] + sg * step * dir[1]];
                        let cand = if let Some(pv) = on.get(&v) {
                            let Some(x) = region.project_patches(pv, raw, h) else { continue };
                            if region.sdf(x).abs() > 1e-6 * h
                                || d2(x, x0) > 0.4 * h
                                || bpatches(region, x, h).len() != 1
                            {
                                continue;
                            }
                            x
                        } else {
                            raw
                        };
                        verts[v as usize] = cand;
                        let q = star_q(verts, v);
                        if q > best.0 {
                            best = (q, cand);
                        }
                    }
                }
                if best.0 > q0 {
                    break;
                }
            }
            verts[v as usize] = best.1;
            if best.0 > q0 {
                improved += 1;
            }
        }
        if improved == 0 {
            break;
        }
    }
}

/// All-quadrilateral mesh from a triangle mesh. Pairs of triangles sharing their longest edge are
/// first merged into well-shaped quadrilaterals (the two triangles of a lattice cell give back
/// the square cell), then every quadrilateral is split into four and every remaining triangle into
/// three (centroid + edge midpoints), which keeps the mesh conforming. Splitting every triangle
/// into three kites, as before, made bending elements (Reissner shells) far too stiff: a square
/// plate on such a mesh deflected 0.45× the exact value, the same plate on squares exactly.
fn tri_to_quad_uv(v: &[V2], tris: &[[u32; 3]], on_outline: &dyn Fn(V2, V2) -> Option<V2>) -> (Vec<V2>, Vec<Vec<u32>>) {
    // edge -> triangles
    let mut et: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            et.entry(ek(t[k], t[(k + 1) % 3])).or_default().push(i);
        }
    }
    let p = |i: u32| v[i as usize];
    let longest = |t: &[u32; 3]| -> usize {
        (0..3)
            .max_by(|&a, &b| d2(p(t[a]), p(t[(a + 1) % 3])).partial_cmp(&d2(p(t[b]), p(t[(b + 1) % 3]))).unwrap())
            .unwrap()
    };
    // angles of a convex quad within [45°, 135°]
    let good = |q: &[u32; 4]| -> bool {
        (0..4).all(|k| {
            let (a, b, c) = (p(q[(k + 3) % 4]), p(q[k]), p(q[(k + 1) % 4]));
            let (u, w) = ([a[0] - b[0], a[1] - b[1]], [c[0] - b[0], c[1] - b[1]]);
            let cr = w[0] * u[1] - w[1] * u[0];
            let cos = (u[0] * w[0] + u[1] * w[1]) / (d2(a, b) * d2(c, b)).max(1e-300);
            cr > 0.0 && cos.abs() < std::f64::consts::FRAC_1_SQRT_2 + 1e-9
        })
    };
    let mut used = vec![false; tris.len()];
    let mut polys: Vec<Vec<u32>> = vec![];
    for i in 0..tris.len() {
        if used[i] {
            continue;
        }
        let t = tris[i];
        let k = longest(&t);
        let (q, r) = (t[k], t[(k + 1) % 3]);
        let pairing = et.get(&ek(q, r)).and_then(|l| l.iter().copied().find(|&j| j != i && !used[j])).and_then(|j| {
            let o = tris[j];
            let kj = longest(&o);
            if ek(o[kj], o[(kj + 1) % 3]) != ek(q, r) {
                return None;
            }
            let s = *o.iter().find(|x| **x != q && **x != r)?;
            let pp = t[(k + 2) % 3];
            let quad = [pp, q, s, r];
            good(&quad).then_some((j, quad))
        });
        used[i] = true;
        match pairing {
            Some((j, quad)) => {
                used[j] = true;
                polys.push(quad.to_vec());
            }
            None => polys.push(t.to_vec()),
        }
    }
    // conforming split: quads into four, triangles into three
    let mut nodes = v.to_vec();
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut quads = vec![];
    for poly in &polys {
        let n = poly.len();
        let mut m = vec![0u32; n];
        for k in 0..n {
            let (a, b) = (poly[k], poly[(k + 1) % n]);
            m[k] = *mid.entry(ek(a, b)).or_insert_with(|| {
                let (pa, pb) = (nodes[a as usize], nodes[b as usize]);
                // new nodes on boundary edges lie on the outline
                let boundary = et.get(&ek(a, b)).is_some_and(|l| l.len() == 1);
                nodes.push(
                    if boundary { on_outline(pa, pb) } else { None }
                        .unwrap_or([(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5]),
                );
                (nodes.len() - 1) as u32
            });
        }
        let c = poly
            .iter()
            .fold([0.0, 0.0], |s, x| [s[0] + v[*x as usize][0] / n as f64, s[1] + v[*x as usize][1] / n as f64]);
        nodes.push(c);
        let g = (nodes.len() - 1) as u32;
        for k in 0..n {
            quads.push(vec![poly[k], m[k], g, m[(k + n - 1) % n]]);
        }
    }
    (nodes, quads)
}

fn tri_to_quad(m: &Mesh) -> Mesh {
    let mut nodes = m.nodes.clone();
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut quads = vec![];
    for t in &m.elems {
        let mut mm = [0u32; 3];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            mm[k] = *mid.entry(ek(a, b)).or_insert_with(|| {
                nodes.push(scale(add(nodes[a as usize], nodes[b as usize]), 0.5));
                (nodes.len() - 1) as u32
            });
        }
        let g = scale(add(add(m.nodes[t[0] as usize], m.nodes[t[1] as usize]), m.nodes[t[2] as usize]), 1.0 / 3.0);
        nodes.push(g);
        let gi = (nodes.len() - 1) as u32;
        quads.push(vec![t[0], mm[0], gi, mm[2]]);
        quads.push(vec![t[1], mm[1], gi, mm[0]]);
        quads.push(vec![t[2], mm[2], gi, mm[1]]);
    }
    Mesh { nodes, elems: quads, shape: ElemShape::Quad4, ..Default::default() }
}

/// Curvature-preserving 1→4 subdivision of a triangle surface until edges are shorter than `h`.
/// Uses Vlachos (2001) cubic PN-triangles on smooth patches and 1D cubic Hermite curves along sharp
/// creases so curved cylinders and spheres keep their radius while flat faces stay exact.
fn subdivide(m: &mut Mesh, h: f64) {
    if m.elems.is_empty() {
        return;
    }
    let init_tris: Vec<[u32; 3]> = m.elems.iter().map(|t| [t[0], t[1], t[2]]).collect();
    let mut proj = super::amr::SurfaceProjector::from_tris(&m.nodes, &init_tris, 45.0);
    for _ in 0..6 {
        let maxe = m
            .elems
            .iter()
            .map(|t| {
                dist(m.nodes[t[0] as usize], m.nodes[t[1] as usize])
                    .max(dist(m.nodes[t[1] as usize], m.nodes[t[2] as usize]))
                    .max(dist(m.nodes[t[2] as usize], m.nodes[t[0] as usize]))
            })
            .fold(0.0, f64::max);
        if maxe <= h * 1.01 || m.elems.len() > 200_000 {
            break;
        }
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        let mut el = Vec::with_capacity(m.elems.len() * 4);
        for t in &m.elems {
            let mut mm = [0u32; 3];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                mm[k] = *mid.entry(ek(a, b)).or_insert_with(|| {
                    let (pa, pb) = (m.nodes[a as usize], m.nodes[b as usize]);
                    let p = match proj.split_midpoint(a, b, pa, pb) {
                        Some(q) => q,
                        None => {
                            proj.push_empty();
                            scale(add(pa, pb), 0.5)
                        }
                    };
                    m.nodes.push(p);
                    (m.nodes.len() - 1) as u32
                });
            }
            let tn = super::geom::unit(super::geom::cross(
                super::geom::sub(m.nodes[t[1] as usize], m.nodes[t[0] as usize]),
                super::geom::sub(m.nodes[t[2] as usize], m.nodes[t[0] as usize]),
            ));
            proj.register_smooth_edge(mm[0], mm[1], tn);
            proj.register_smooth_edge(mm[1], mm[2], tn);
            proj.register_smooth_edge(mm[2], mm[0], tn);
            el.push(vec![t[0], mm[0], mm[2]]);
            el.push(vec![t[1], mm[1], mm[0]]);
            el.push(vec![t[2], mm[2], mm[1]]);
            el.push(vec![mm[0], mm[1], mm[2]]);
        }
        m.elems = el;
    }
}

// ------------------------------------------------------------------ multi-region 2D meshing

type MultiDomain2<'a> = super::geom::MultiDomain<'a, Region, V2>;

pub(crate) fn edge_root_union_2d<S: SdfEval<V2>>(dom: &MultiDomain<'_, S, V2>, v_in: V2, v_out: V2) -> (V2, f64) {
    let (mut t0, mut t1) = (0.0, 1.0);
    for _ in 0..48 {
        let tm = 0.5 * (t0 + t1);
        let p = [v_in[0] + (v_out[0] - v_in[0]) * tm, v_in[1] + (v_out[1] - v_in[1]) * tm];
        if dom.union_sdf(p) <= 0.0 {
            t0 = tm;
        } else {
            t1 = tm;
        }
    }
    let t = 0.5 * (t0 + t1);
    ([v_in[0] + (v_out[0] - v_in[0]) * t, v_in[1] + (v_out[1] - v_in[1]) * t], t)
}

pub(crate) fn edge_root_fn_2d<S: SdfEval<V2>>(
    dom: &MultiDomain<'_, S, V2>,
    lu: usize,
    lv: usize,
    a: V2,
    b: V2,
) -> (V2, f64) {
    if lu == dom.m {
        let (pt, t) = edge_root_union_2d(dom, b, a);
        return (pt, 1.0 - t);
    }
    if lv == dom.m {
        return edge_root_union_2d(dom, a, b);
    }
    let l = d2(a, b);
    let at = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    let (mut t0, mut f0) = (0.0, dom.interface_fn(lu, lv, a));
    let (mut t1, mut f1) = (1.0, dom.interface_fn(lu, lv, b));
    let mut side = 0i32;
    let mut t = 0.5;
    for _ in 0..80 {
        t = if (f1 - f0).abs() > 0.0 { (t0 * f1 - t1 * f0) / (f1 - f0) } else { 0.5 * (t0 + t1) };
        if !(t > t0 && t < t1) {
            t = 0.5 * (t0 + t1);
        }
        let p = at(t);
        let f = dom.interface_fn(lu, lv, p);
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
    (at(t), t)
}

fn bary_2d(pa: V2, pb: V2, pe: V2, pt: V2) -> [f64; 3] {
    let v0 = [pa[0] - pe[0], pa[1] - pe[1]];
    let v1 = [pb[0] - pe[0], pb[1] - pe[1]];
    let d = [pt[0] - pe[0], pt[1] - pe[1]];
    let det = v0[0] * v1[1] - v1[0] * v0[1];
    if det.abs() < 1e-20 {
        return [1.0 / 3.0; 3];
    }
    let l0 = (d[0] * v1[1] - v1[0] * d[1]) / det;
    let l1 = (v0[0] * d[1] - d[0] * v0[1]) / det;
    [l0, l1, 1.0 - l0 - l1]
}

fn triple_point_with_ext_2d<S: SdfEval<V2>>(
    dom: &MultiDomain<'_, S, V2>,
    a: usize,
    b: usize,
    pa: V2,
    pb: V2,
    pe: V2,
) -> V2 {
    let (c_ae, _) = edge_root_union_2d(dom, pa, pe);
    let (c_be, _) = edge_root_union_2d(dom, pb, pe);
    let eps = 1e-4;
    let c_ae_in = [c_ae[0] + eps * (pa[0] - c_ae[0]), c_ae[1] + eps * (pa[1] - c_ae[1])];
    let c_be_in = [c_be[0] + eps * (pb[0] - c_be[0]), c_be[1] + eps * (pb[1] - c_be[1])];
    let fa = dom.interface_fn(a, b, c_ae_in);
    let fb = dom.interface_fn(a, b, c_be_in);
    let u = if fa * fb < 0.0 {
        let (_, u) = edge_root_fn_2d(dom, a, b, c_ae_in, c_be_in);
        u.clamp(0.02, 0.98)
    } else if fa >= 0.0 && fb >= 0.0 {
        0.02
    } else {
        0.98
    };
    let q = [c_ae[0] + (c_be[0] - c_ae[0]) * u, c_ae[1] + (c_be[1] - c_ae[1]) * u];
    let mut lam = bary_2d(pa, pb, pe, q);
    let sum01 = (lam[0] + lam[1]).max(1e-12);
    let dir_base =
        [(lam[0] / sum01) * pa[0] + (lam[1] / sum01) * pb[0], (lam[0] / sum01) * pa[1] + (lam[1] / sum01) * pb[1]];
    if dom.union_sdf(dir_base) <= 0.0 && dom.union_sdf(pe) > 0.0 {
        let (pt, _) = edge_root_union_2d(dom, dir_base, pe);
        lam = bary_2d(pa, pb, pe, pt);
    }
    for l in &mut lam {
        *l = (*l).max(1e-3);
    }
    let s: f64 = lam.iter().sum();
    for l in &mut lam {
        *l /= s;
    }
    [lam[0] * pa[0] + lam[1] * pb[0] + lam[2] * pe[0], lam[0] * pa[1] + lam[1] * pb[1] + lam[2] * pe[1]]
}

pub(crate) fn triple_point_2d_tri<S: SdfEval<V2>>(dom: &MultiDomain<'_, S, V2>, vs: [usize; 3], pts: [V2; 3]) -> V2 {
    if let Some(ei) = vs.iter().position(|&l| l == dom.m) {
        let i0 = (ei + 1) % 3;
        let i1 = (ei + 2) % 3;
        return triple_point_with_ext_2d(dom, vs[i0], vs[i1], pts[i0], pts[i1], pts[ei]);
    }
    let (a, b, c) = (vs[0], vs[1], vs[2]);
    let (p0, p1, p2) = (pts[0], pts[1], pts[2]);
    let ps = [dom.psi_subset([a, b, c], p0), dom.psi_subset([a, b, c], p1), dom.psi_subset([a, b, c], p2)];
    let m = [
        [ps[0][0] - ps[0][1], ps[1][0] - ps[1][1], ps[2][0] - ps[2][1]],
        [ps[0][0] - ps[0][2], ps[1][0] - ps[1][2], ps[2][0] - ps[2][2]],
    ];
    // Solve [m0; m1; 1 1 1] lam = [0; 0; 1]
    let d_row = [m[0][1] - m[0][0], m[0][2] - m[0][0], m[1][1] - m[1][0], m[1][2] - m[1][0]];
    let det0 = d_row[0] * d_row[3] - d_row[1] * d_row[2];
    let mut lam = [1.0 / 3.0; 3];
    if det0.abs() > 1e-14 {
        let l1 = (-m[0][0] * d_row[3] + m[1][0] * d_row[1]) / det0;
        let l2 = (-d_row[0] * m[1][0] + d_row[2] * m[0][0]) / det0;
        let l0 = 1.0 - l1 - l2;
        if l0 > 0.02 && l1 > 0.02 && l2 > 0.02 {
            lam = [l0, l1, l2];
        }
    }
    let h = d2(p0, p1).max(d2(p0, p2)).max(1e-12);
    let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
    let d2v = [p2[0] - p0[0], p2[1] - p0[1]];
    let mut x = [lam[0] * p0[0] + lam[1] * p1[0] + lam[2] * p2[0], lam[0] * p0[1] + lam[1] * p1[1] + lam[2] * p2[1]];
    let px0 = dom.psi_subset([a, b, c], x);
    let mut f0 = px0[0] - px0[1];
    let mut f1 = px0[0] - px0[2];
    let mut res = f0.hypot(f1);
    for _ in 0..10 {
        if res < 1e-12 * h {
            break;
        }
        let step = 1e-6;
        let pp1 = dom.psi_subset([a, b, c], [x[0] + step * d1[0], x[1] + step * d1[1]]);
        let pm1 = dom.psi_subset([a, b, c], [x[0] - step * d1[0], x[1] - step * d1[1]]);
        let pp2 = dom.psi_subset([a, b, c], [x[0] + step * d2v[0], x[1] + step * d2v[1]]);
        let pm2 = dom.psi_subset([a, b, c], [x[0] - step * d2v[0], x[1] - step * d2v[1]]);
        let j00 = ((pp1[0] - pp1[1]) - (pm1[0] - pm1[1])) / (2.0 * step);
        let j10 = ((pp1[0] - pp1[2]) - (pm1[0] - pm1[2])) / (2.0 * step);
        let j01 = ((pp2[0] - pp2[1]) - (pm2[0] - pm2[1])) / (2.0 * step);
        let j11 = ((pp2[0] - pp2[2]) - (pm2[0] - pm2[2])) / (2.0 * step);
        let det = j00 * j11 - j01 * j10;
        if det.abs() < 1e-18 {
            break;
        }
        let dl1 = (-f0 * j11 + f1 * j01) / det;
        let dl2 = (-j00 * f1 + j10 * f0) / det;
        let mut accepted = false;
        for alpha in [1.0, 0.5, 0.25, 0.125] {
            let nl = [lam[0] - alpha * (dl1 + dl2), lam[1] + alpha * dl1, lam[2] + alpha * dl2];
            if nl[0] >= 0.01 && nl[1] >= 0.01 && nl[2] >= 0.01 {
                let nx = [nl[0] * p0[0] + nl[1] * p1[0] + nl[2] * p2[0], nl[0] * p0[1] + nl[1] * p1[1] + nl[2] * p2[1]];
                let npx = dom.psi_subset([a, b, c], nx);
                let nf0 = npx[0] - npx[1];
                let nf1 = npx[0] - npx[2];
                let nres = nf0.hypot(nf1);
                if nres < res || nres < 1e-12 * h {
                    lam = nl;
                    x = nx;
                    f0 = nf0;
                    f1 = nf1;
                    res = nres;
                    accepted = true;
                    break;
                }
            }
        }
        if !accepted {
            break;
        }
    }
    for l in &mut lam {
        *l = (*l).max(0.02);
    }
    let s: f64 = lam.iter().sum();
    for l in &mut lam {
        *l /= s;
    }
    [lam[0] * p0[0] + lam[1] * p1[0] + lam[2] * p2[0], lam[0] * p0[1] + lam[1] * p1[1] + lam[2] * p2[1]]
}

fn collapse_short_edges_multiregion_2d<S: SdfEval<V2>>(
    verts: &[V2],
    tris: &mut Vec<[u32; 3]>,
    regs: &mut Vec<usize>,
    dom: &MultiDomain<'_, S, V2>,
) {
    collapse_short_edges_multiregion_2d_with_pins(verts, tris, regs, dom, &[]);
}

pub(crate) fn collapse_short_edges_multiregion_2d_with_pins<S: SdfEval<V2>>(
    verts: &[V2],
    tris: &mut Vec<[u32; 3]>,
    regs: &mut Vec<usize>,
    dom: &MultiDomain<'_, S, V2>,
    pinned: &[bool],
) {
    let nv = verts.len();
    for _pass in 0..10 {
        let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
        let mut hs: Vec<(f64, u32)> = vec![(0.0, 0); nv];
        let mut v_regs: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut adj_edges: Vec<Vec<(u32, usize)>> = vec![Vec::new(); nv];
        for (ti, (t, &r)) in tris.iter().zip(regs.iter()).enumerate() {
            for k in 0..3 {
                let a = t[k];
                let b = t[(k + 1) % 3];
                vt[a as usize].push(ti);
                v_regs[a as usize].push(r);
                nb[a as usize].push(b);
                nb[b as usize].push(a);
                let l = d2(verts[a as usize], verts[b as usize]);
                hs[a as usize].0 += l;
                hs[a as usize].1 += 1;
                hs[b as usize].0 += l;
                hs[b as usize].1 += 1;
                let (u, v) = ek(a, b);
                adj_edges[u as usize].push((v, r));
            }
        }
        let mut iface_nbrs: Vec<Vec<u32>> = vec![Vec::new(); nv];
        for u in 0..nv {
            let list = &mut adj_edges[u];
            if list.is_empty() {
                continue;
            }
            list.sort_unstable_by_key(|x| x.0);
            let mut i = 0;
            while i < list.len() {
                let v = list[i].0;
                let mut j = i + 1;
                while j < list.len() && list[j].0 == v {
                    j += 1;
                }
                let cnt = j - i;
                if cnt == 1 {
                    v_regs[u].push(dom.m);
                    v_regs[v as usize].push(dom.m);
                    iface_nbrs[u].push(v);
                    iface_nbrs[v as usize].push(u as u32);
                } else if cnt == 2 && list[i].1 != list[i + 1].1 {
                    iface_nbrs[u].push(v);
                    iface_nbrs[v as usize].push(u as u32);
                }
                i = j;
            }
        }
        for ls in &mut nb {
            if ls.len() > 1 {
                ls.sort_unstable();
                ls.dedup();
            }
        }
        for rs in &mut v_regs {
            if rs.len() > 1 {
                rs.sort_unstable();
                rs.dedup();
            }
        }
        for ifs in &mut iface_nbrs {
            if ifs.len() > 1 {
                ifs.sort_unstable();
                ifs.dedup();
            }
        }
        let mean = |v: u32| hs[v as usize].0 / hs[v as usize].1.max(1) as f64;
        let mut edges: Vec<(f64, u32, u32)> = Vec::new();
        for a in 0..nv {
            for &b in &nb[a] {
                let au = a as u32;
                if au < b {
                    let d = d2(verts[a], verts[b as usize]);
                    if d < 0.35 * 0.5 * (mean(au) + mean(b)) {
                        edges.push((d, au, b));
                    }
                }
            }
        }
        for t in tris.iter() {
            let p = [verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]];
            if tri_quality(p[0], p[1], p[2]) < 0.15 {
                for k in 0..3 {
                    let (a, b) = ek(t[k], t[(k + 1) % 3]);
                    edges.push((d2(verts[a as usize], verts[b as usize]), a, b));
                }
            }
        }
        edges.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        edges.dedup_by(|x, y| x.1 == y.1 && x.2 == y.2);

        let mut dead = vec![false; tris.len()];
        let mut busy = vec![false; nv];
        let mut done = 0usize;
        for (_, a, b) in edges {
            if busy[a as usize] || busy[b as usize] {
                continue;
            }
            let shared: Vec<u32> = nb[a as usize].iter().copied().filter(|k| nb[b as usize].contains(k)).collect();
            let mut opp: Vec<u32> = vt[a as usize]
                .iter()
                .filter(|&&ti| tris[ti].contains(&b))
                .flat_map(|&ti| tris[ti])
                .filter(|&k| k != a && k != b)
                .collect();
            opp.sort_unstable();
            opp.dedup();
            if shared != opp {
                continue;
            }
            let is_iface = iface_nbrs[a as usize].contains(&b);
            let ra = &v_regs[a as usize];
            let rb = &v_regs[b as usize];
            let mut best: Option<(f64, u32, u32)> = None;
            for (v, w, rv, rw) in [(a, b, ra, rb), (b, a, rb, ra)] {
                if pinned.get(v as usize).copied().unwrap_or(false) {
                    continue;
                }
                if !rv.iter().all(|r| rw.contains(r)) {
                    continue;
                }
                if rv.len() >= 2 && !is_iface {
                    continue;
                }
                let mut q_old = f64::INFINITY;
                let mut q_new = f64::INFINITY;
                for &ti in &vt[v as usize] {
                    let t = tris[ti];
                    let p = [verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]];
                    q_old = q_old.min(tri_quality(p[0], p[1], p[2]));
                    if t.contains(&w) {
                        continue;
                    }
                    let pn = t.map(|k| verts[if k == v { w } else { k } as usize]);
                    q_new = q_new.min(tri_quality(pn[0], pn[1], pn[2]));
                }
                if q_new.is_finite() && q_new > q_old && q_new > 1e-6 && best.is_none_or(|bq| q_new > bq.0) {
                    best = Some((q_new, v, w));
                }
            }
            let Some((_, v, w)) = best else { continue };
            for &ti in &vt[v as usize] {
                if tris[ti].contains(&w) {
                    dead[ti] = true;
                } else {
                    tris[ti] = tris[ti].map(|k| if k == v { w } else { k });
                }
            }
            for &k in &nb[v as usize] {
                busy[k as usize] = true;
            }
            for &k in &nb[w as usize] {
                busy[k as usize] = true;
            }
            busy[v as usize] = true;
            busy[w as usize] = true;
            done += 1;
        }
        let mut keep_t = Vec::with_capacity(tris.len());
        let mut keep_r = Vec::with_capacity(regs.len());
        for ti in 0..tris.len() {
            if !dead[ti] {
                keep_t.push(tris[ti]);
                keep_r.push(regs[ti]);
            }
        }
        *tris = keep_t;
        *regs = keep_r;
        if done == 0 {
            break;
        }
    }
}

fn corners_multiregion_2d(
    verts: &mut Vec<V2>,
    tris: &mut Vec<[u32; 3]>,
    regs: &mut Vec<usize>,
    dom: &MultiDomain2<'_>,
) {
    for _round in 0..4 {
        let nv = verts.len();
        let mut edge_use: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::new();
        let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut hs: Vec<(f64, u32)> = vec![(0.0, 0); nv];
        for (ti, (t, &r)) in tris.iter().zip(regs.iter()).enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                vt[a as usize].push(ti);
                edge_use.entry(ek(a, b)).or_default().push((ti, r));
                let l = d2(verts[a as usize], verts[b as usize]);
                for v in [a, b] {
                    hs[v as usize].0 += l;
                    hs[v as usize].1 += 1;
                }
            }
        }
        let hl = |v: u32| hs[v as usize].0 / hs[v as usize].1 as f64;
        // Collect outer boundary edges of the union: only 1 adjacent triangle in `tris`.
        let mut be: Vec<((u32, u32), usize, usize)> = Vec::new();
        for (e, list) in &edge_use {
            if list.len() == 1 {
                be.push((*e, list[0].0, list[0].1));
            }
        }
        be.sort_unstable();
        let mut on: Vec<Vec<(usize, Vec<u16>)>> = vec![Vec::new(); nv];
        for &((a, b), _, r) in &be {
            for v in [a, b] {
                let row = &mut on[v as usize];
                if !row.iter().any(|x| x.0 == r) {
                    row.push((r, bpatches(&dom.regions[r].1, verts[v as usize], hl(v))));
                }
            }
        }
        let on_of = |v: u32, r: usize| -> &[u16] {
            on[v as usize].iter().find(|x| x.0 == r).map(|x| x.1.as_slice()).unwrap_or(&[])
        };
        let star_q = |verts: &[V2], tris: &[[u32; 3]], v: u32| {
            vt[v as usize]
                .iter()
                .map(|ti| {
                    let t = tris[*ti];
                    tri_quality(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize])
                })
                .fold(f64::INFINITY, f64::min)
        };
        let mut changed = 0usize;
        let mut touched = vec![false; tris.len()];
        for ((a, b), ti, r) in be {
            let region = &dom.regions[r].1;
            let pa = on_of(a, r);
            let pb = on_of(b, r);
            if !common(pa, pb).is_empty() || pa.is_empty() || pb.is_empty() || touched[ti] {
                continue;
            }
            // Also require a and b not shared across multiple internal regions (preserve triple junctions)
            let mid = [
                (verts[a as usize][0] + verts[b as usize][0]) * 0.5,
                (verts[a as usize][1] + verts[b as usize][1]) * 0.5,
            ];
            let l = d2(verts[a as usize], verts[b as usize]);
            let mut best: Option<(f64, V2)> = None;
            for &ka in pa {
                for &kb in pb {
                    if let Some(x) = region.project_patches(&[ka, kb], mid, l)
                        && dom.union_sdf(x).abs() < 1e-6 * l
                        && best.is_none_or(|bn| d2(x, mid) < bn.0)
                    {
                        best = Some((d2(x, mid), x));
                    }
                }
            }
            let Some((_, x)) = best else { continue };
            let mut ends = [(d2(verts[a as usize], x), a), (d2(verts[b as usize], x), b)];
            ends.sort_by(|p, q| p.0.total_cmp(&q.0));
            let mut done = false;
            for (d, v) in ends {
                // Only snap vertices exclusively belonging to outer boundary of region `r` (not interface edges)
                let multi_reg = vt[v as usize].iter().any(|&oti| regs[oti] != r);
                if multi_reg || d > 0.35 * hl(v) || vt[v as usize].iter().any(|t| touched[*t]) {
                    continue;
                }
                let x0 = verts[v as usize];
                let q0 = star_q(verts, tris, v);
                verts[v as usize] = x;
                if star_q(verts, tris, v) > 0.05f64.min(0.5 * q0) {
                    for t in &vt[v as usize] {
                        touched[*t] = true;
                    }
                    done = true;
                    break;
                }
                verts[v as usize] = x0;
            }
            if !done && d2(x, mid) < 0.75 * l {
                let t = tris[ti];
                let m = verts.len() as u32;
                verts.push(x);
                let t1 = t.map(|k| if k == b { m } else { k });
                let t2 = t.map(|k| if k == a { m } else { k });
                let q = |tr: [u32; 3]| tri_quality(verts[tr[0] as usize], verts[tr[1] as usize], verts[tr[2] as usize]);
                if q(t1) > 0.02 && q(t2) > 0.02 {
                    tris[ti] = t1;
                    tris.push(t2);
                    regs.push(r);
                    touched[ti] = true;
                    done = true;
                } else {
                    verts.pop();
                }
            }
            if done {
                changed += 1;
            }
        }
        if changed == 0 {
            break;
        }
    }
}

fn smooth_multiregion_2d<S: SdfEval<V2>>(
    verts: &mut [V2],
    tris: &[[u32; 3]],
    regs: &[usize],
    dom: &MultiDomain<'_, S, V2>,
) {
    smooth_multiregion_2d_with_pins(verts, tris, regs, dom, &[]);
}

pub(crate) fn smooth_multiregion_2d_with_pins<S: SdfEval<V2>>(
    verts: &mut [V2],
    tris: &[[u32; 3]],
    regs: &[usize],
    dom: &MultiDomain<'_, S, V2>,
    pinned: &[bool],
) {
    let nv = verts.len();
    let mut vt: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); nv];
    let mut v_regs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut edge_use: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (ti, (t, &r)) in tris.iter().zip(regs.iter()).enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            vt[a as usize].push(ti);
            nb[a as usize].push(b);
            nb[b as usize].push(a);
            v_regs[a as usize].push(r);
            edge_use.entry(ek(a, b)).or_default().push(r);
        }
    }
    let mut bnb: Vec<Vec<((usize, usize), Vec<u32>)>> = vec![Vec::new(); nv];
    let mut push_bnb = |v: u32, pair: (usize, usize), other: u32| {
        let row = &mut bnb[v as usize];
        if let Some(ent) = row.iter_mut().find(|x| x.0 == pair) {
            ent.1.push(other);
        } else {
            row.push((pair, vec![other]));
        }
    };
    for (&(a, b), rs) in &edge_use {
        if rs.len() == 1 {
            let (ra, rb) = (rs[0], dom.m);
            v_regs[a as usize].push(dom.m);
            v_regs[b as usize].push(dom.m);
            push_bnb(a, (ra, rb), b);
            push_bnb(b, (ra, rb), a);
        } else if rs.len() == 2 && rs[0] != rs[1] {
            let (ra, rb) = (rs[0].min(rs[1]), rs[0].max(rs[1]));
            push_bnb(a, (ra, rb), b);
            push_bnb(b, (ra, rb), a);
        }
    }
    for ls in &mut nb {
        if ls.len() > 1 {
            ls.sort_unstable();
            ls.dedup();
        }
    }
    for rs in &mut v_regs {
        if rs.len() > 1 {
            rs.sort_unstable();
            rs.dedup();
        }
    }
    let hl = |verts: &[V2], v: u32| {
        nb[v as usize].iter().map(|w| d2(verts[*w as usize], verts[v as usize])).sum::<f64>()
            / nb[v as usize].len() as f64
    };
    let ids: Vec<u32> = (0..nv as u32).filter(|&v| !nb[v as usize].is_empty()).collect();
    let star_q = |verts: &[V2], v: u32| {
        vt[v as usize]
            .iter()
            .map(|ti| {
                let t = tris[*ti];
                tri_quality(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize])
            })
            .fold(f64::INFINITY, f64::min)
    };
    for _sweep in 0..4 {
        for &v in &ids {
            let vu = v as usize;
            if pinned.get(vu).copied().unwrap_or(false) {
                continue;
            }
            let rv = &v_regs[vu];
            let x0 = verts[vu];
            let target = if rv.len() == 1 {
                let n = nb[vu].len() as f64;
                nb[vu]
                    .iter()
                    .fold([0.0, 0.0], |acc, w| [acc[0] + verts[*w as usize][0] / n, acc[1] + verts[*w as usize][1] / n])
            } else if rv.len() == 2 {
                let (ra, rb) = (rv[0], rv[1]);
                let Some(chain) = bnb[vu].iter().find(|x| x.0 == (ra, rb)).map(|x| x.1.as_slice()) else { continue };
                if chain.len() != 2 {
                    continue;
                }
                let p_prev = verts[chain[0] as usize];
                let p_next = verts[chain[1] as usize];
                // Pin sharp corners where adjacent boundary tangents diverge significantly
                let d0 = [p_prev[0] - x0[0], p_prev[1] - x0[1]];
                let d1 = [p_next[0] - x0[0], p_next[1] - x0[1]];
                let l0 = d0[0].hypot(d0[1]);
                let l1 = d1[0].hypot(d1[1]);
                if l0 < 1e-12 || l1 < 1e-12 {
                    continue;
                }
                let cos_ang = (d0[0] * d1[0] + d0[1] * d1[1]) / (l0 * l1);
                if cos_ang > -0.86 {
                    continue;
                }
                let c = [(p_prev[0] + p_next[0]) * 0.5, (p_prev[1] + p_next[1]) * 0.5];
                let h = hl(verts, v);
                let eps = 1e-5 * h;
                let mut x = c;
                let mut projected = true;
                for _ in 0..6 {
                    let f = dom.interface_fn(ra, rb, x);
                    if f.abs() < 1e-10 * h {
                        break;
                    }
                    let gx = (dom.interface_fn(ra, rb, [x[0] + eps, x[1]])
                        - dom.interface_fn(ra, rb, [x[0] - eps, x[1]]))
                        / (2.0 * eps);
                    let gy = (dom.interface_fn(ra, rb, [x[0], x[1] + eps])
                        - dom.interface_fn(ra, rb, [x[0], x[1] - eps]))
                        / (2.0 * eps);
                    let gg = gx * gx + gy * gy;
                    if gg < 1e-20 {
                        projected = false;
                        break;
                    }
                    x = [x[0] - gx * f / gg, x[1] - gy * f / gg];
                }
                if !projected || d2(x, x0) > 0.5 * h {
                    continue;
                }
                x
            } else {
                continue;
            };
            let q0 = star_q(verts, v);
            let h = hl(verts, v);
            let mut accepted = false;
            for alpha in [1.0, 0.5, 0.25] {
                let cand = if alpha == 1.0 {
                    target
                } else {
                    [x0[0] + alpha * (target[0] - x0[0]), x0[1] + alpha * (target[1] - x0[1])]
                };
                if rv.len() == 2 && dom.interface_fn(rv[0], rv[1], cand).abs() > 1e-4 * h {
                    continue;
                }
                verts[vu] = cand;
                if star_q(verts, v) > q0 {
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                verts[vu] = x0;
            }
        }
    }
}

fn quad_quality(q: [V2; 4]) -> f64 {
    let mut min_j = f64::INFINITY;
    for k in 0..4 {
        let prev = q[(k + 3) % 4];
        let cur = q[k];
        let next = q[(k + 1) % 4];
        let u = [next[0] - cur[0], next[1] - cur[1]];
        let w = [prev[0] - cur[0], prev[1] - cur[1]];
        let lu = u[0].hypot(u[1]);
        let lw = w[0].hypot(w[1]);
        if lu < 1e-300 || lw < 1e-300 {
            return 0.0;
        }
        // CCW corner: u × w > 0
        let j = (u[0] * w[1] - u[1] * w[0]) / (lu * lw);
        if j < min_j {
            min_j = j;
        }
    }
    min_j
}

fn tri_to_quad_multiregion_uv<S: SdfEval<V2>>(
    v: &[V2],
    tris: &[[u32; 3]],
    regs: &[usize],
    dom: &MultiDomain<'_, S, V2>,
) -> (Vec<V2>, Vec<Vec<u32>>, Vec<usize>) {
    tri_to_quad_multiregion_uv_with(v, tris, regs, dom, None)
}

pub(crate) fn tri_to_quad_multiregion_uv_with<S: SdfEval<V2>>(
    v: &[V2],
    tris: &[[u32; 3]],
    regs: &[usize],
    dom: &MultiDomain<'_, S, V2>,
    custom_mid: Option<&dyn Fn(u32, u32, V2, V2) -> Option<V2>>,
) -> (Vec<V2>, Vec<Vec<u32>>, Vec<usize>) {
    let mut et: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::new();
    for (ti, (t, &r)) in tris.iter().zip(regs.iter()).enumerate() {
        for k in 0..3 {
            et.entry(ek(t[k], t[(k + 1) % 3])).or_default().push((ti, r));
        }
    }
    let longest_len = |t: [u32; 3]| {
        d2(v[t[0] as usize], v[t[1] as usize])
            .max(d2(v[t[1] as usize], v[t[2] as usize]))
            .max(d2(v[t[2] as usize], v[t[0] as usize]))
    };
    let mut cand: Vec<(f64, usize, usize, (u32, u32))> = Vec::new();
    for (&e, list) in &et {
        if list.len() == 2 && list[0].1 == list[1].1 {
            let (i, j) = (list[0].0, list[1].0);
            let l = d2(v[e.0 as usize], v[e.1 as usize]);
            let s = (l / longest_len(tris[i])).min(l / longest_len(tris[j]));
            cand.push((s, i, j, e));
        }
    }
    cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.3.cmp(&b.3)));
    let mut used = vec![false; tris.len()];
    let mut polys: Vec<(Vec<u32>, usize)> = Vec::new();
    for (_, i, j, e) in cand {
        if used[i] || used[j] {
            continue;
        }
        let Some(oi) = tris[i].iter().copied().find(|x| *x != e.0 && *x != e.1) else { continue };
        let Some(oj) = tris[j].iter().copied().find(|x| *x != e.0 && *x != e.1) else { continue };
        let mut q = [oi, e.0, oj, e.1];
        if area(v[q[0] as usize], v[q[1] as usize], v[q[2] as usize]) < 0.0 {
            q.swap(1, 3);
        }
        if quad_quality([v[q[0] as usize], v[q[1] as usize], v[q[2] as usize], v[q[3] as usize]]) > 0.2 {
            used[i] = true;
            used[j] = true;
            polys.push((q.to_vec(), regs[i]));
        }
    }
    for (ti, t) in tris.iter().enumerate() {
        if !used[ti] {
            polys.push((t.to_vec(), regs[ti]));
        }
    }
    let mut nodes = v.to_vec();
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut quads = Vec::new();
    let mut out_regs = Vec::new();
    let project_mid = |pa: V2, pb: V2, rs: &[(usize, usize)]| -> V2 {
        let m = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5];
        let l = d2(pa, pb);
        if l < 1e-12 {
            return m;
        }
        let (ra, rb) = if rs.len() == 1 {
            (rs[0].1, dom.m)
        } else if rs.len() == 2 && rs[0].1 != rs[1].1 {
            (rs[0].1.min(rs[1].1), rs[0].1.max(rs[1].1))
        } else {
            return m;
        };
        let eps = 1e-5 * l;
        let mut x = m;
        for _ in 0..5 {
            let f = dom.interface_fn(ra, rb, x);
            if f.abs() < 1e-8 * l {
                break;
            }
            let gx = (dom.interface_fn(ra, rb, [x[0] + eps, x[1]]) - dom.interface_fn(ra, rb, [x[0] - eps, x[1]]))
                / (2.0 * eps);
            let gy = (dom.interface_fn(ra, rb, [x[0], x[1] + eps]) - dom.interface_fn(ra, rb, [x[0], x[1] - eps]))
                / (2.0 * eps);
            let gg = gx * gx + gy * gy;
            if gg < 1e-20 {
                break;
            }
            x = [x[0] - gx * f / gg, x[1] - gy * f / gg];
        }
        if d2(x, m) < 0.25 * l && dom.interface_fn(ra, rb, x).abs() < 1e-4 * l { x } else { m }
    };
    for (poly, reg) in &polys {
        let n = poly.len();
        let mut ms = vec![0u32; n];
        for k in 0..n {
            let (a, b) = (poly[k], poly[(k + 1) % n]);
            ms[k] = *mid.entry(ek(a, b)).or_insert_with(|| {
                let (pa, pb) = (nodes[a as usize], nodes[b as usize]);
                let p = if let Some(f) = custom_mid
                    && let Some(q) = f(a, b, pa, pb)
                {
                    q
                } else {
                    match et.get(&ek(a, b)) {
                        Some(rs) => project_mid(pa, pb, rs),
                        None => [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5],
                    }
                };
                nodes.push(p);
                (nodes.len() - 1) as u32
            });
        }
        let c = poly.iter().fold([0.0, 0.0], |acc, &idx| {
            [acc[0] + v[idx as usize][0] / n as f64, acc[1] + v[idx as usize][1] / n as f64]
        });
        nodes.push(c);
        let g = (nodes.len() - 1) as u32;
        for k in 0..n {
            quads.push(vec![poly[k], ms[k], g, ms[(k + n - 1) % n]]);
            out_regs.push(*reg);
        }
    }
    (nodes, quads, out_regs)
}

/// Meshes multiple 2D regions on a shared background lattice with conforming shared boundaries
/// and per-element region assignment (`Mesh::elem_region` holds the caller's `u32` region ID).
pub fn mesh_multiregion_2d(
    regions: &[(u32, Region)],
    p: &MeshParams,
    cancel: Option<&AtomicBool>,
) -> Result<Mesh, String> {
    if !(p.size > 0.0) {
        return Err("element size must be positive".into());
    }
    if regions.is_empty() {
        return Err("at least one 2D region is required".into());
    }
    let check_cancel = || super::cancelled() || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }
    let quad = p.shape.linear() == ElemShape::Quad4;
    if regions.len() == 1 {
        let (reg_id, ref region) = regions[0];
        let (uv, elems, shape) = if let (Some((lo, hi)), true) = (region.single_rect(), quad) {
            structured(lo, hi, p.size)
        } else {
            let (uv, tris) = tri_mesh(region, p)?;
            if quad {
                let on_outline = |a: V2, b: V2| -> Option<V2> {
                    let l = d2(a, b);
                    let ks = common(&bpatches(region, a, l), &bpatches(region, b, l));
                    let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                    let x = region.project_patches(&ks[..ks.len().min(1)], mid, l)?;
                    (!ks.is_empty() && region.sdf(x).abs() < 1e-6 * l && d2(x, mid) < 0.25 * l).then_some(x)
                };
                let m = tri_to_quad_uv(&uv, &tris, &on_outline);
                (m.0, m.1, ElemShape::Quad4)
            } else {
                (uv, tris.into_iter().map(|t| t.to_vec()).collect(), ElemShape::Tri3)
            }
        };
        let mut m = Mesh { nodes: uv.iter().map(|q| [q[0], q[1], 0.0]).collect(), elems, shape, ..Default::default() };
        m.compact();
        m.to_quadratic(p.shape, &|_| None);
        m.elem_region = vec![reg_id; m.elems.len()];
        m.finalize();
        return Ok(m);
    }

    let dom = MultiDomain2::new(regions);
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for (_, r) in regions {
        let (rl, rh) = r.bbox();
        for k in 0..2 {
            lo[k] = lo[k].min(rl[k]);
            hi[k] = hi[k].max(rh[k]);
        }
    }
    let h = p.size;
    let nx = ((hi[0] - lo[0]) / h).ceil() as usize + 3;
    let ny = ((hi[1] - lo[1]) / h).ceil() as usize + 3;
    if (nx + 1) * (ny + 1) > 4_000_000 {
        return Err("element size too small for the multi-region 2D domain".into());
    }
    let ox = lo[0] - 0.5 * ((nx - 1) as f64 * h - (hi[0] - lo[0])) - 0.2763932 * h;
    let oy = lo[1] - 0.5 * ((ny - 1) as f64 * h - (hi[1] - lo[1])) - 0.1458980 * h;
    let id = |i: usize, j: usize| (i * (ny + 1) + j) as u32;
    let mut tm = TriMesh { v: Vec::new(), t: Vec::new(), alive: Vec::new(), et: HashMap::new() };
    for i in 0..=nx {
        for j in 0..=ny {
            tm.v.push([ox + i as f64 * h, oy + j as f64 * h]);
        }
    }
    for i in 0..nx {
        for j in 0..ny {
            let c = [ox + (i as f64 + 0.5) * h, oy + (j as f64 + 0.5) * h];
            if dom.union_sdf(c) > 1.5 * h {
                continue;
            }
            if (i + j) % 2 == 0 {
                tm.add([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                tm.add([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
            } else {
                tm.add([id(i, j), id(i + 1, j), id(i, j + 1)]);
                tm.add([id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
            }
        }
    }

    // Optional longest-edge refinement near any region interface or outer boundary
    let hmin = p.min_size.clamp(h * 0.02, h);
    let g = p.growth.max(1.0);
    if hmin < 0.99 * h {
        let mut start = 0usize;
        for _ in 0..14 {
            if check_cancel() {
                return Err(super::CANCELLED.into());
            }
            let end = tm.t.len();
            let mut todo = Vec::new();
            for idt in start..end {
                if !tm.alive[idt] {
                    continue;
                }
                let t = tm.t[idt];
                let c = [
                    (tm.v[t[0] as usize][0] + tm.v[t[1] as usize][0] + tm.v[t[2] as usize][0]) / 3.0,
                    (tm.v[t[0] as usize][1] + tm.v[t[1] as usize][1] + tm.v[t[2] as usize][1]) / 3.0,
                ];
                let e = tm.longest(idt as u32);
                let l = d2(tm.v[e.0 as usize], tm.v[e.1 as usize]);
                let (ud, sd) = dom.union_and_iface_dist(c);
                if ud > l {
                    continue;
                }
                if l > 1.5 * (hmin + (g - 1.0) * sd).min(h) {
                    todo.push(e);
                }
            }
            if todo.is_empty() {
                break;
            }
            start = end;
            for e in todo {
                tm.refine_edge(e);
            }
        }
    }

    let n_grid_v = tm.v.len();
    let mut used = vec![false; n_grid_v];
    let mut active = Vec::new();
    for idt in 0..tm.t.len() {
        if !tm.alive[idt] {
            continue;
        }
        for &k in &tm.t[idt] {
            let ku = k as usize;
            if !used[ku] {
                used[ku] = true;
                active.push(k);
            }
        }
    }
    let eval_active = |&k: &u32| dom.label_dist(tm.v[k as usize]);
    let res: Vec<(usize, f64)> = if active.len() >= 1024 {
        use rayon::prelude::*;
        active.par_iter().map(eval_active).collect()
    } else {
        active.iter().map(eval_active).collect()
    };
    let mut labels = vec![dom.m; n_grid_v];
    let mut psi_dist = vec![0.0f64; n_grid_v];
    for (&k, (l, d)) in active.iter().zip(res) {
        labels[k as usize] = l;
        psi_dist[k as usize] = d;
    }
    let mut cand: Vec<[u32; 3]> = Vec::new();
    for idt in 0..tm.t.len() {
        if !tm.alive[idt] {
            continue;
        }
        let mut t = tm.t[idt];
        if t.iter().any(|&k| labels[k as usize] < dom.m) {
            if area(tm.v[t[0] as usize], tm.v[t[1] as usize], tm.v[t[2] as usize]) < 0.0 {
                t.swap(1, 2);
            }
            cand.push(t);
        }
    }
    if check_cancel() {
        return Err(super::CANCELLED.into());
    }

    // 2-ring pure-2-label safe warping
    let mut verts = tm.v;
    let mut nb: Vec<Vec<u32>> = vec![Vec::new(); n_grid_v];
    let mut vt: Vec<Vec<usize>> = vec![Vec::new(); n_grid_v];
    for (ti, t) in cand.iter().enumerate() {
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            nb[u as usize].push(v);
            nb[v as usize].push(u);
            vt[u as usize].push(ti);
        }
    }
    for ls in &mut nb {
        if ls.len() > 1 {
            ls.sort_unstable();
            ls.dedup();
        }
    }

    let mut pure_pair: Vec<Option<(usize, usize)>> = vec![None; n_grid_v];
    let mut order: Vec<u32> = Vec::new();
    for v in 0..n_grid_v {
        if nb[v].is_empty() {
            continue;
        }
        let mut s1 = vec![labels[v]];
        for &w in &nb[v] {
            let lw = labels[w as usize];
            if !s1.contains(&lw) {
                s1.push(lw);
            }
        }
        if s1.len() == 2 {
            let ok = nb[v].iter().all(|&w| nb[w as usize].iter().all(|&u| s1.contains(&labels[u as usize])));
            if ok {
                let (a, b) = (s1[0].min(s1[1]), s1[0].max(s1[1]));
                pure_pair[v] = Some((a, b));
                order.push(v as u32);
            }
        }
    }

    let mut zero_pair: Vec<Option<(usize, usize)>> = vec![None; n_grid_v];
    let mut warp_cuts: HashMap<(u32, u32), V2> = HashMap::new();
    order.sort_by(|&a, &b| psi_dist[a as usize].total_cmp(&psi_dist[b as usize]).then(a.cmp(&b)));

    for v in order {
        let vu = v as usize;
        let (a, b) = pure_pair[vu].unwrap();
        if nb[vu].iter().any(|&w| zero_pair[w as usize].is_some_and(|p| p != (a, b))) {
            continue;
        }
        let x0 = verts[vu];
        let mut best: Option<(f64, V2)> = None;
        for &w in &nb[vu] {
            let wu = w as usize;
            if labels[wu] == labels[vu] || zero_pair[wu].is_some() {
                continue;
            }
            let key = ek(v, w);
            let c = *warp_cuts
                .entry(key)
                .or_insert_with(|| edge_root_fn_2d(&dom, labels[vu], labels[wu], verts[vu], verts[wu]).0);
            let frac = d2(c, x0) / d2(verts[wu], x0).max(1e-300);
            if frac < WARP && best.is_none_or(|bn| frac < bn.0) {
                best = Some((frac, c));
            }
        }
        let Some((_, c)) = best else { continue };
        let dv = [c[0] - x0[0], c[1] - x0[1]];
        let dv_len = (dv[0] * dv[0] + dv[1] * dv[1]).sqrt();
        if nb[vu].iter().any(|&w| {
            let wu = w as usize;
            if labels[wu] == labels[vu] || zero_pair[wu].is_some() {
                return false;
            }
            let dw = [verts[wu][0] - x0[0], verts[wu][1] - x0[1]];
            let dw_len = (dw[0] * dw[0] + dw[1] * dw[1]).sqrt();
            (dw[0] * dv[0] + dw[1] * dv[1]) < -0.1 * dv_len * dw_len
        }) {
            continue;
        }
        verts[vu] = c;
        let mut ok = true;
        for &ti in &vt[vu] {
            let t = cand[ti];
            let p = [verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]];
            if tri_quality(p[0], p[1], p[2]) <= 1e-3 {
                ok = false;
                break;
            }
            let has_other = t.iter().any(|&k| k != v && zero_pair[k as usize].is_none());
            if !has_other {
                let size = (d2(p[0], p[1]) + d2(p[1], p[2]) + d2(p[2], p[0])) / 3.0;
                let cen = [(p[0][0] + p[1][0] + p[2][0]) / 3.0, (p[0][1] + p[1][1] + p[2][1]) / 3.0];
                let [pa, pb] = dom.psi_subset([a, b], cen);
                if pa.min(pb) < -DEPTH * size {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            zero_pair[vu] = Some((a, b));
        } else {
            verts[vu] = x0;
        }
    }

    // Cut triangles conformingly
    let mut edge_cut_id: HashMap<(u32, u32), u32> = HashMap::new();
    let get_edge_cut = |u: u32, v: u32, verts: &mut Vec<V2>, cache: &mut HashMap<(u32, u32), u32>| -> u32 {
        let key = ek(u, v);
        if let Some(&id) = cache.get(&key) {
            return id;
        }
        let (ua, va) = (key.0 as usize, key.1 as usize);
        let pa = verts[ua];
        let pb = verts[va];
        let (mut pt, t) = edge_root_fn_2d(&dom, labels[ua], labels[va], pa, pb);
        if t < 1e-6 {
            pt = [pa[0] + (pb[0] - pa[0]) * 1e-6, pa[1] + (pb[1] - pa[1]) * 1e-6];
        } else if t > 1.0 - 1e-6 {
            pt = [pa[0] + (pb[0] - pa[0]) * (1.0 - 1e-6), pa[1] + (pb[1] - pa[1]) * (1.0 - 1e-6)];
        }
        let idx = verts.len() as u32;
        verts.push(pt);
        cache.insert(key, idx);
        idx
    };

    let mut out_tris: Vec<[u32; 3]> = Vec::new();
    let mut out_regs: Vec<usize> = Vec::new();
    let mut rejected = 0usize;
    let emit =
        |t: [u32; 3], reg: usize, verts: &[V2], out_t: &mut Vec<[u32; 3]>, out_r: &mut Vec<usize>, rej: &mut usize| {
            if reg >= dom.m {
                return;
            }
            if area(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]) <= 0.0 {
                *rej += 1;
                return;
            }
            out_t.push(t);
            out_r.push(reg);
        };
    let emit_quad =
        |q: [u32; 4], reg: usize, verts: &[V2], out_t: &mut Vec<[u32; 3]>, out_r: &mut Vec<usize>, rej: &mut usize| {
            let m = *q.iter().min().unwrap();
            if m == q[0] || m == q[2] {
                emit([q[0], q[1], q[2]], reg, verts, out_t, out_r, rej);
                emit([q[0], q[2], q[3]], reg, verts, out_t, out_r, rej);
            } else {
                emit([q[1], q[2], q[3]], reg, verts, out_t, out_r, rej);
                emit([q[1], q[3], q[0]], reg, verts, out_t, out_r, rej);
            }
        };

    for t in cand {
        let z_vs: Vec<u32> = t.iter().copied().filter(|&k| zero_pair[k as usize].is_some()).collect();
        if !z_vs.is_empty() {
            let (a, b) = zero_pair[z_vs[0] as usize].unwrap();
            let a_vs: Vec<u32> =
                t.iter().copied().filter(|&k| zero_pair[k as usize].is_none() && labels[k as usize] == a).collect();
            let b_vs: Vec<u32> =
                t.iter().copied().filter(|&k| zero_pair[k as usize].is_none() && labels[k as usize] == b).collect();
            if a_vs.is_empty() && b_vs.is_empty() {
                let cen = [
                    (verts[t[0] as usize][0] + verts[t[1] as usize][0] + verts[t[2] as usize][0]) / 3.0,
                    (verts[t[0] as usize][1] + verts[t[1] as usize][1] + verts[t[2] as usize][1]) / 3.0,
                ];
                let l = dom.label(cen);
                emit(t, l, &verts, &mut out_tris, &mut out_regs, &mut rejected);
            } else if b_vs.is_empty() {
                emit(t, a, &verts, &mut out_tris, &mut out_regs, &mut rejected);
            } else if a_vs.is_empty() {
                emit(t, b, &verts, &mut out_tris, &mut out_regs, &mut rejected);
            } else if a_vs.len() == 1 && b_vs.len() == 1 && z_vs.len() == 1 {
                // Cyclic CCW rotation puts the warped vertex first so [z, u, c] and [z, c, w] stay CCW.
                let zi = t.iter().position(|&k| k == z_vs[0]).unwrap();
                let (z, u, w) = (t[zi], t[(zi + 1) % 3], t[(zi + 2) % 3]);
                let c = get_edge_cut(u, w, &mut verts, &mut edge_cut_id);
                emit([z, u, c], labels[u as usize], &verts, &mut out_tris, &mut out_regs, &mut rejected);
                emit([z, c, w], labels[w as usize], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            }
            continue;
        }

        let ls = [labels[t[0] as usize], labels[t[1] as usize], labels[t[2] as usize]];
        let mut uniq: Vec<usize> = ls.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.len() == 1 {
            emit(t, uniq[0], &verts, &mut out_tris, &mut out_regs, &mut rejected);
        } else if uniq.len() == 2 {
            let c0 = ls.iter().filter(|&&l| l == uniq[0]).count();
            let (maj, mn) = if c0 == 2 { (uniq[0], uniq[1]) } else { (uniq[1], uniq[0]) };
            // Cyclic CCW rotation puts the minority vertex first so [b_v, ca, cb] and [a0, a1, cb, ca] stay CCW.
            let bi = ls.iter().position(|&l| l == mn).unwrap();
            let (b_v, a0, a1) = (t[bi], t[(bi + 1) % 3], t[(bi + 2) % 3]);
            let ca = get_edge_cut(b_v, a0, &mut verts, &mut edge_cut_id);
            let cb = get_edge_cut(b_v, a1, &mut verts, &mut edge_cut_id);
            emit([b_v, ca, cb], mn, &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit_quad([a0, a1, cb, ca], maj, &verts, &mut out_tris, &mut out_regs, &mut rejected);
        } else {
            let (v0, v1, v2) = (t[0], t[1], t[2]);
            let c01 = get_edge_cut(v0, v1, &mut verts, &mut edge_cut_id);
            let c12 = get_edge_cut(v1, v2, &mut verts, &mut edge_cut_id);
            let c20 = get_edge_cut(v2, v0, &mut verts, &mut edge_cut_id);
            let tp = triple_point_2d_tri(&dom, ls, [verts[v0 as usize], verts[v1 as usize], verts[v2 as usize]]);
            let ti = verts.len() as u32;
            verts.push(tp);
            emit([v0, c01, ti], ls[0], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v0, ti, c20], ls[0], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v1, c12, ti], ls[1], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v1, ti, c01], ls[1], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v2, c20, ti], ls[2], &verts, &mut out_tris, &mut out_regs, &mut rejected);
            emit([v2, ti, c12], ls[2], &verts, &mut out_tris, &mut out_regs, &mut rejected);
        }
    }

    if out_tris.is_empty() {
        return Err("multi-region 2D meshing produced no elements".into());
    }
    collapse_short_edges_multiregion_2d(&verts, &mut out_tris, &mut out_regs, &dom);
    corners_multiregion_2d(&mut verts, &mut out_tris, &mut out_regs, &dom);
    smooth_multiregion_2d(&mut verts, &out_tris, &out_regs, &dom);

    let (final_uv, final_elems, final_reg_idx, shape) = if quad {
        let (qv, qelems, qregs) = tri_to_quad_multiregion_uv(&verts, &out_tris, &out_regs, &dom);
        (qv, qelems, qregs, ElemShape::Quad4)
    } else {
        (verts, out_tris.into_iter().map(|t| t.to_vec()).collect(), out_regs, ElemShape::Tri3)
    };

    let mut m = Mesh {
        nodes: final_uv.into_iter().map(|q| [q[0], q[1], 0.0]).collect(),
        elems: final_elems,
        shape,
        elem_region: final_reg_idx.into_iter().map(|idx| regions[idx].0).collect(),
        ..Default::default()
    };
    if rejected > 0 {
        m.warnings.push(format!("rejected {rejected} non-positive cut triangle(s) in multi-region 2D mesh"));
    }
    m.compact();
    let target_shape = if p.shape.dim() == 2 { p.shape } else { shape };
    m.to_quadratic(target_shape, &|pt| {
        // Project boundary mid-nodes cleanly onto outer union boundary
        let p2 = [pt[0], pt[1]];
        let eps = 1e-5 * h;
        let mut x = p2;
        for _ in 0..4 {
            let f = dom.union_sdf(x);
            if f.abs() < 1e-8 * h {
                return Some([x[0], x[1], pt[2]]);
            }
            let gx = (dom.union_sdf([x[0] + eps, x[1]]) - dom.union_sdf([x[0] - eps, x[1]])) / (2.0 * eps);
            let gy = (dom.union_sdf([x[0], x[1] + eps]) - dom.union_sdf([x[0], x[1] - eps])) / (2.0 * eps);
            let gg = gx * gx + gy * gy;
            if gg < 1e-20 {
                return None;
            }
            x = [x[0] - gx * f / gg, x[1] - gy * f / gg];
        }
        Some([x[0], x[1], pt[2]])
    });
    m.finalize();
    Ok(m)
}
