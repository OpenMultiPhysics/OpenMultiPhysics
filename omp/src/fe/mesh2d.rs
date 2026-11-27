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

use super::geom::{Region, V2, V3, add, dist, scale};
use super::{ElemShape, FePart, Mesh, MeshParams, Shape};
use std::collections::HashMap;

pub fn mesh(part: &FePart, p: &MeshParams) -> Result<Mesh, String> {
    let quad = p.shape.linear() == ElemShape::Quad4;
    if let Some(f) = part.features.iter().find(|f| matches!(f.shape, Shape::ShellMesh { .. })) {
        let Shape::ShellMesh { path, scale: sc, offset } = &f.shape else { unreachable!() };
        if path.is_empty() {
            return Err("choose a surface mesh file (.stl / .obj)".into());
        }
        let (v, t) = super::io::read_surface(path)?;
        let nodes: Vec<V3> = v.into_iter().map(|x| add(scale(x, *sc), *offset)).collect();
        let mut m = Mesh { nodes, elems: t.into_iter().map(|t| t.to_vec()).collect(), shape: ElemShape::Tri3, ..Default::default() };
        subdivide(&mut m, p.size);
        if quad {
            m = tri_to_quad(&m);
        }
        m.compact();
        m.to_quadratic(p.shape, &|_| None);
        m.finalize();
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

fn d2(a: V2, b: V2) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}
fn area(a: V2, b: V2, c: V2) -> f64 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
}

struct TriMesh {
    v: Vec<V2>,
    t: Vec<[u32; 3]>,
    alive: Vec<bool>,
    et: HashMap<(u32, u32), Vec<u32>>,
}

fn ek(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

impl TriMesh {
    fn add(&mut self, t: [u32; 3]) {
        let id = self.t.len() as u32;
        self.t.push(t);
        self.alive.push(true);
        for k in 0..3 {
            self.et.entry(ek(t[k], t[(k + 1) % 3])).or_default().push(id);
        }
    }
    fn kill(&mut self, id: u32) {
        self.alive[id as usize] = false;
        let t = self.t[id as usize];
        for k in 0..3 {
            if let Some(l) = self.et.get_mut(&ek(t[k], t[(k + 1) % 3])) {
                l.retain(|x| *x != id);
            }
        }
    }
    fn longest(&self, id: u32) -> (u32, u32) {
        let t = self.t[id as usize];
        let mut best = (f64::NEG_INFINITY, (0, 0));
        for k in 0..3 {
            let e = ek(t[k], t[(k + 1) % 3]);
            let l = d2(self.v[e.0 as usize], self.v[e.1 as usize]);
            if l > best.0 * (1.0 + 1e-9) || ((l - best.0).abs() <= best.0 * 1e-9 && e > best.1) {
                best = (l, e);
            }
        }
        best.1
    }
    fn refine_edge(&mut self, e0: (u32, u32)) {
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
            if let Some(&t) = ts.iter().find(|t| self.longest(**t) != e) {
                let l = self.longest(t);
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
        for _ in 0..14 {
            let mut todo = vec![];
            for idt in 0..tm.t.len() as u32 {
                if !tm.alive[idt as usize] {
                    continue;
                }
                let t = tm.t[idt as usize];
                let c = [(tm.v[t[0] as usize][0] + tm.v[t[1] as usize][0] + tm.v[t[2] as usize][0]) / 3.0, (tm.v[t[0] as usize][1] + tm.v[t[1] as usize][1] + tm.v[t[2] as usize][1]) / 3.0];
                let e = tm.longest(idt);
                let l = d2(tm.v[e.0 as usize], tm.v[e.1 as usize]);
                let sd = region.sdf(c);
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
const WARP: f64 = 0.3;

/// A vertex is not moved onto the outline if a triangle around it would then have all its
/// vertices on the outline (and be dropped) although its centre lies deeper inside than this
/// fraction of its size (a strip about one lattice cell wide).
const DEPTH: f64 = 0.1;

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
    order.sort_by(|a, b| phi[*a as usize].abs().partial_cmp(&phi[*b as usize].abs()).unwrap_or(std::cmp::Ordering::Equal));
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
            let others: Vec<u16> = (0..all.len()).filter(|&j| j != i && (n[i][0] * n[j][0] + n[i][1] * n[j][1]).abs() < 0.999).map(|j| all[j]).collect();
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
        let star_q = |verts: &[V2], tris: &[[u32; 3]], v: u32| vt[&v].iter().map(|ti| { let t = tris[*ti]; tri_quality(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]) }).fold(f64::INFINITY, f64::min);
        let mut changed = 0;
        let mut touched = vec![false; tris.len()];
        for ((a, b), ti) in be {
            let (pa, pb) = (on[&a].clone(), on[&b].clone());
            if !common(&pa, &pb).is_empty() || pa.is_empty() || pb.is_empty() || touched[ti] {
                continue;
            }
            // the corner between the two pieces nearest to the edge
            let mid = [(verts[a as usize][0] + verts[b as usize][0]) * 0.5, (verts[a as usize][1] + verts[b as usize][1]) * 0.5];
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
    let hl = |verts: &[V2], v: u32| nb[&v].iter().map(|w| d2(verts[*w as usize], verts[v as usize])).sum::<f64>() / nb[&v].len() as f64;
    let on: HashMap<u32, Vec<u16>> = bnb.keys().map(|v| (*v, bpatches(region, verts[*v as usize], hl(verts, *v)))).collect();
    let mut ids: Vec<u32> = nb.keys().copied().collect();
    ids.sort_unstable();
    let star_q = |verts: &[V2], v: u32| vt[&v].iter().map(|ti| { let t = tris[*ti]; tri_quality(verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]) }).fold(f64::INFINITY, f64::min);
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
                let c = [(verts[same[0] as usize][0] + verts[same[1] as usize][0]) * 0.5, (verts[same[0] as usize][1] + verts[same[1] as usize][1]) * 0.5];
                let h = hl(verts, v);
                let Some(x) = region.project_patches(pv, c, h) else { continue };
                if region.sdf(x).abs() > 1e-6 * h || d2(x, x0) > 0.5 * h || bpatches(region, x, h).len() != 1 {
                    continue;
                }
                x
            } else {
                let n = nb[&v].len() as f64;
                nb[&v].iter().fold([0.0, 0.0], |a, w| [a[0] + verts[*w as usize][0] / n, a[1] + verts[*w as usize][1] / n])
            };
            let q0 = star_q(verts, v);
            verts[v as usize] = target;
            if star_q(verts, v) <= q0 {
                verts[v as usize] = x0;
            }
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
    let longest = |t: &[u32; 3]| -> usize { (0..3).max_by(|&a, &b| d2(p(t[a]), p(t[(a + 1) % 3])).partial_cmp(&d2(p(t[b]), p(t[(b + 1) % 3]))).unwrap()).unwrap() };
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
                nodes.push(if boundary { on_outline(pa, pb) } else { None }.unwrap_or([(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5]));
                (nodes.len() - 1) as u32
            });
        }
        let c = poly.iter().fold([0.0, 0.0], |s, x| [s[0] + v[*x as usize][0] / n as f64, s[1] + v[*x as usize][1] / n as f64]);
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

/// Uniform 1→4 subdivision of a triangle surface until edges are shorter than `h`.
fn subdivide(m: &mut Mesh, h: f64) {
    for _ in 0..6 {
        let maxe = m.elems.iter().map(|t| dist(m.nodes[t[0] as usize], m.nodes[t[1] as usize]).max(dist(m.nodes[t[1] as usize], m.nodes[t[2] as usize]))).fold(0.0, f64::max);
        if maxe <= h * 1.01 || m.elems.len() > 200_000 {
            break;
        }
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        let mut el = vec![];
        for t in &m.elems {
            let mut mm = [0u32; 3];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                mm[k] = *mid.entry(ek(a, b)).or_insert_with(|| {
                    m.nodes.push(scale(add(m.nodes[a as usize], m.nodes[b as usize]), 0.5));
                    (m.nodes.len() - 1) as u32
                });
            }
            el.push(vec![t[0], mm[0], mm[2]]);
            el.push(vec![t[1], mm[1], mm[0]]);
            el.push(vec![t[2], mm[2], mm[1]]);
            el.push(vec![mm[0], mm[1], mm[2]]);
        }
        m.elems = el;
    }
}
