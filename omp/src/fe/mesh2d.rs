//! Shell meshing in the part plane (or of an imported triangulated surface).
//!
//! Triangles: a lattice of right triangles of size `size`, refined by longest-edge bisection
//! towards the boundary following the size field `min(size, min_size + (growth − 1)·d)`,
//! with boundary vertices snapped onto the region outline. Quadrilaterals: a structured grid
//! when the region is a single rectangle, otherwise each triangle is split into three quads.

use super::geom::{Region, V2, V3, add, dist, scale};
use super::{ElemShape, FePart, Mesh, MeshParams, Shape};
use std::collections::HashMap;

pub fn mesh(part: &FePart, p: &MeshParams) -> Result<Mesh, String> {
    let quad = p.shape.linear() == ElemShape::Quad4;
    let mut m = if let Some(f) = part.features.iter().find(|f| matches!(f.shape, Shape::ShellMesh { .. })) {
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
        m
    } else {
        let region = Region::new(&part.features)?;
        let (uv, elems, shape) = if let (Some((lo, hi)), true) = (region.single_rect(), quad) {
            structured(lo, hi, p.size)
        } else {
            let (uv, tris) = tri_mesh(&region, p)?;
            if quad {
                let m = tri_to_quad_uv(&uv, &tris);
                (m.0, m.1, ElemShape::Quad4)
            } else {
                (uv, tris.into_iter().map(|t| t.to_vec()).collect(), ElemShape::Tri3)
            }
        };
        let nodes = uv.iter().map(|q| part.plane.to_world(*q)).collect();
        Mesh { nodes, elems, shape, ..Default::default() }
    };
    m.compact();
    m.to_quadratic(p.shape, &|_| None);
    m.finalize();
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
    let nx = ((hi[0] - lo[0]) / h).ceil() as usize + 2;
    let ny = ((hi[1] - lo[1]) / h).ceil() as usize + 2;
    if (nx + 1) * (ny + 1) > 4_000_000 {
        return Err("element size too small for the shell".into());
    }
    let ox = lo[0] - 0.5 * (nx as f64 * h - (hi[0] - lo[0]));
    let oy = lo[1] - 0.5 * (ny as f64 * h - (hi[1] - lo[1]));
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
    // snapping
    let mut vt: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, t) in cand.iter().enumerate() {
        for k in t {
            vt.entry(*k).or_default().push(i);
        }
    }
    let mut verts = tm.v;
    let mut order: Vec<u32> = vt.keys().copied().collect();
    order.sort_by(|a, b| phi[*a as usize].abs().partial_cmp(&phi[*b as usize].abs()).unwrap_or(std::cmp::Ordering::Equal));
    for pass in 0..2 {
        for &v in &order {
            let f = phi[v as usize];
            let lh = vt[&v].iter().flat_map(|&ti| cand[ti].iter().filter(|k| **k != v).map(|k| d2(verts[*k as usize], verts[v as usize])).collect::<Vec<_>>()).fold(f64::INFINITY, f64::min);
            let want = if pass == 0 { f.abs() < 0.35 * lh } else { f > 0.0 };
            if !want || f.abs() < 1e-12 {
                continue;
            }
            let x0 = verts[v as usize];
            let tg = region.project(x0, lh);
            if d2(tg, x0) > 1.2 * lh {
                continue;
            }
            for frac in [1.0, 0.75, 0.5] {
                verts[v as usize] = [x0[0] + (tg[0] - x0[0]) * frac, x0[1] + (tg[1] - x0[1]) * frac];
                let ok = vt[&v].iter().all(|&ti| {
                    let t = cand[ti];
                    let (a, b, c) = (verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
                    let l = d2(a, b).max(d2(b, c)).max(d2(c, a));
                    area(a, b, c) > 0.05 * l * l
                });
                if ok {
                    phi[v as usize] = if frac == 1.0 { 0.0 } else { region.sdf(verts[v as usize]) };
                    break;
                }
                verts[v as usize] = x0;
            }
        }
    }
    let keep: Vec<[u32; 3]> = cand
        .into_iter()
        .filter(|t| {
            let (a, b, c) = (verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
            let l = d2(a, b).max(d2(b, c)).max(d2(c, a));
            let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0];
            area(a, b, c) > 1e-3 * l * l && region.sdf(cen) <= 0.0
        })
        .collect();
    Ok((verts, keep))
}

/// Splits each triangle into three quadrilaterals (centroid + edge midpoints).
fn tri_to_quad_uv(v: &[V2], tris: &[[u32; 3]]) -> (Vec<V2>, Vec<Vec<u32>>) {
    let mut nodes = v.to_vec();
    let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
    let mut quads = vec![];
    for t in tris {
        let mut m = [0u32; 3];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            m[k] = *mid.entry(ek(a, b)).or_insert_with(|| {
                let (pa, pb) = (nodes[a as usize], nodes[b as usize]);
                nodes.push([(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5]);
                (nodes.len() - 1) as u32
            });
        }
        let (a, b, c) = (v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]);
        nodes.push([(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0]);
        let g = (nodes.len() - 1) as u32;
        quads.push(vec![t[0], m[0], g, m[2]]);
        quads.push(vec![t[1], m[1], g, m[0]]);
        quads.push(vec![t[2], m[2], g, m[1]]);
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
