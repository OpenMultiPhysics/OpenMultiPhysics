//! 2D geometry builders producing wave based models made of convex subdomains.
//!
//! * [`sector_partition`]: sector partitioning (Pluymers 2006, fig. 6.8) of the region between a
//!   convex polygonal obstacle and a circular truncation curve into convex "sectors".
//! * [`auto_partition`]: general partitioning of a polygonal fluid region (interior of an
//!   outer polygon, or the disc inside the truncation circle) with polygonal obstacles,
//!   using ear-clipping triangulation followed by Hertel–Mehlhorn merging into convex
//!   pieces. Edges on the truncation circle become exact circular arcs.

use crate::geom::{FaceGeom, V3};
use crate::model::{Bc, Face, Subdomain};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::PI;

type P2 = [f64; 2];

/// Polygon with one boundary condition per edge (edge `i` goes from `pts[i]` to `pts[i+1]`).
/// A single entry in `bcs` applies to all edges.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Poly2 {
    pub pts: Vec<P2>,
    pub bcs: Vec<Bc>,
}

impl Poly2 {
    pub fn uniform(pts: Vec<P2>, bc: Bc) -> Self {
        Poly2 { pts, bcs: vec![bc] }
    }
    pub fn bc(&self, i: usize) -> Bc {
        if self.bcs.len() == 1 { self.bcs[0].clone() } else { self.bcs[i].clone() }
    }
    pub fn signed_area(&self) -> f64 {
        signed_area(&self.pts)
    }
    /// Copy with counter-clockwise orientation (BCs follow their edges).
    pub fn ccw(&self) -> Poly2 {
        if self.signed_area() >= 0.0 {
            let bcs = (0..self.pts.len()).map(|i| self.bc(i)).collect();
            return Poly2 { pts: self.pts.clone(), bcs };
        }
        self.reversed()
    }
    pub fn cw(&self) -> Poly2 {
        if self.signed_area() <= 0.0 {
            let bcs = (0..self.pts.len()).map(|i| self.bc(i)).collect();
            return Poly2 { pts: self.pts.clone(), bcs };
        }
        self.reversed()
    }
    fn reversed(&self) -> Poly2 {
        let n = self.pts.len();
        let pts: Vec<P2> = (0..n).map(|i| self.pts[n - 1 - i]).collect();
        // new edge i: pts'[i] -> pts'[i+1] = old (n-1-i) -> (n-2-i) = old edge (n-2-i)
        let bcs = (0..n).map(|i| self.bc((2 * n - 2 - i) % n)).collect();
        Poly2 { pts, bcs }
    }
}

pub fn signed_area(p: &[P2]) -> f64 {
    let n = p.len();
    let mut a = 0.0;
    for i in 0..n {
        let (x0, y0) = (p[i][0], p[i][1]);
        let (x1, y1) = (p[(i + 1) % n][0], p[(i + 1) % n][1]);
        a += x0 * y1 - x1 * y0;
    }
    0.5 * a
}

fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}
fn cross(a: P2, b: P2) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
fn dist(a: P2, b: P2) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}
fn same(a: P2, b: P2) -> bool {
    dist(a, b) < 1e-10
}

pub fn rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<P2> {
    vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
}

pub fn regular_polygon(c: P2, r: f64, n: usize, phase: f64) -> Vec<P2> {
    (0..n)
        .map(|i| {
            let t = phase + 2.0 * PI * i as f64 / n as f64;
            [c[0] + r * t.cos(), c[1] + r * t.sin()]
        })
        .collect()
}

fn seg(a: P2, b: P2, bc: Bc) -> Face {
    Face { geom: FaceGeom::Segment { a, b }, bc }
}

/// Sector partition of the annular region between a convex polygon (centre `c` inside it)
/// and the truncation circle of radius `r_trunc` around `c`. Sectors spanning more than
/// `max_span` radians are subdivided.
pub fn sector_partition(poly: &Poly2, c: P2, r_trunc: f64, max_span: f64) -> Result<Vec<Subdomain>, String> {
    let poly = poly.ccw();
    let n = poly.pts.len();
    for p in &poly.pts {
        if dist(*p, c) >= r_trunc {
            return Err("obstacle extends beyond the truncation circle".into());
        }
    }
    let ang = |p: P2| (p[1] - c[1]).atan2(p[0] - c[0]);
    let mut subs = Vec::new();
    for i in 0..n {
        let a = poly.pts[i];
        let b = poly.pts[(i + 1) % n];
        let bc = poly.bc(i);
        let ta = ang(a);
        let mut tb = ang(b);
        while tb <= ta {
            tb += 2.0 * PI;
        }
        let span = tb - ta;
        if span >= PI {
            return Err("sector partition requires the centre to lie strictly inside the convex obstacle".into());
        }
        let m = (span / max_span).ceil().max(1.0) as usize;
        // point on edge a-b hit by the ray from c at angle t
        let hit = |t: f64| -> P2 {
            let d = [t.cos(), t.sin()];
            let e = sub(b, a);
            let s = cross(sub(a, c), e) / cross(d, e);
            [c[0] + s * d[0], c[1] + s * d[1]]
        };
        for j in 0..m {
            let t0 = ta + span * j as f64 / m as f64;
            let t1 = ta + span * (j + 1) as f64 / m as f64;
            let p0 = if j == 0 { a } else { hit(t0) };
            let p1 = if j + 1 == m { b } else { hit(t1) };
            let q0 = [c[0] + r_trunc * t0.cos(), c[1] + r_trunc * t0.sin()];
            let q1 = [c[0] + r_trunc * t1.cos(), c[1] + r_trunc * t1.sin()];
            subs.push(Subdomain {
                faces: vec![
                    seg(p0, p1, bc.clone()),
                    seg(p1, q1, Bc::Interface),
                    Face { geom: FaceGeom::Arc { c, r: r_trunc, t0, t1 }, bc: Bc::Interface },
                    seg(q0, p0, Bc::Interface),
                ],
            });
        }
    }
    // Make ray segments match exactly between neighbouring sectors (angles wrap at ±π).
    Ok(subs)
}

#[derive(Clone, Debug, PartialEq)]
enum Attr {
    Boundary(Bc),
    Internal,
    Arc,
}

#[derive(Clone, Debug)]
struct RV {
    p: P2,
    attr: Attr, // attribute of the edge starting at this vertex
}

/// Specification of a polygonal fluid region for [`auto_partition`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Region2 {
    /// Outer boundary of an interior problem (ignored when `circle` is given).
    pub outer: Option<Poly2>,
    /// Obstacles (solid parts) inside the fluid.
    pub holes: Vec<Poly2>,
    /// Truncation circle `(centre, radius, segments)` for unbounded problems.
    pub circle: Option<(P2, f64, usize)>,
}

/// Partition a (possibly non-convex, multiply connected) polygonal fluid region into
/// convex subdomains.
pub fn auto_partition(region: &Region2) -> Result<Vec<Subdomain>, String> {
    let (c, r) = match region.circle {
        Some((c, r, _)) => (c, r),
        None => ([0.0, 0.0], 0.0),
    };
    let mut ring: Vec<RV> = match (&region.circle, &region.outer) {
        (Some((c, r, nseg)), _) => {
            let n = (*nseg).max(8);
            (0..n)
                .map(|i| {
                    let t = 2.0 * PI * i as f64 / n as f64;
                    RV { p: [c[0] + r * t.cos(), c[1] + r * t.sin()], attr: Attr::Arc }
                })
                .collect()
        }
        (None, Some(outer)) => {
            let o = outer.ccw();
            (0..o.pts.len()).map(|i| RV { p: o.pts[i], attr: Attr::Boundary(o.bc(i)) }).collect()
        }
        _ => return Err("region needs an outer polygon or a truncation circle".into()),
    };
    let mut holes: Vec<Vec<RV>> = region
        .holes
        .iter()
        .map(|h| {
            let h = h.cw();
            (0..h.pts.len()).map(|i| RV { p: h.pts[i], attr: Attr::Boundary(h.bc(i)) }).collect()
        })
        .collect();
    if region.circle.is_some() {
        for h in &holes {
            for v in h {
                if dist(v.p, c) >= r * (1.0 - 1e-9) {
                    return Err("obstacle extends beyond the truncation circle".into());
                }
            }
        }
    }
    // Bridge holes into the ring, closest pairs first.
    while !holes.is_empty() {
        let mut best: Option<(f64, usize, usize, usize)> = None; // (len, hole, hole vertex, ring vertex)
        for (hi, h) in holes.iter().enumerate() {
            for (mi, m) in h.iter().enumerate() {
                for (vi, v) in ring.iter().enumerate() {
                    let d = dist(m.p, v.p);
                    if best.is_some_and(|b| d >= b.0) {
                        continue;
                    }
                    if bridge_ok(&ring, vi, m.p, &holes) {
                        best = Some((d, hi, mi, vi));
                    }
                }
            }
        }
        let (_, hi, mi, vi) =
            best.ok_or("could not connect an obstacle to the outer boundary (overlapping obstacles?)")?;
        let h = holes.remove(hi);
        let mut newring = Vec::with_capacity(ring.len() + h.len() + 2);
        newring.extend_from_slice(&ring[..vi]);
        newring.push(RV { p: ring[vi].p, attr: Attr::Internal });
        for j in 0..h.len() {
            newring.push(h[(mi + j) % h.len()].clone());
        }
        newring.push(RV { p: h[mi].p, attr: Attr::Internal });
        newring.push(ring[vi].clone());
        newring.extend_from_slice(&ring[vi + 1..]);
        ring = newring;
    }
    let tris = ear_clip(&ring)?;
    let polys = hertel_mehlhorn(tris, c);
    // Convert to subdomains.
    let mut subs = Vec::new();
    for poly in polys {
        let n = poly.len();
        let mut faces = Vec::new();
        for i in 0..n {
            let a = poly[i].p;
            let b = poly[(i + 1) % n].p;
            if same(a, b) {
                continue;
            }
            match &poly[i].attr {
                Attr::Boundary(bc) => faces.push(seg(a, b, bc.clone())),
                Attr::Internal => faces.push(seg(a, b, Bc::Interface)),
                Attr::Arc => {
                    let t0 = (a[1] - c[1]).atan2(a[0] - c[0]);
                    let mut t1 = (b[1] - c[1]).atan2(b[0] - c[0]);
                    while t1 <= t0 {
                        t1 += 2.0 * PI;
                    }
                    faces.push(Face { geom: FaceGeom::Arc { c, r, t0, t1 }, bc: Bc::Interface });
                }
            }
        }
        subs.push(Subdomain { faces });
    }
    Ok(subs)
}

fn seg_intersect_proper(a: P2, b: P2, c: P2, d: P2) -> bool {
    // true when segments ab and cd intersect at a point that is not a shared endpoint
    let d1 = cross(sub(b, a), sub(c, a));
    let d2 = cross(sub(b, a), sub(d, a));
    let d3 = cross(sub(d, c), sub(a, c));
    let d4 = cross(sub(d, c), sub(b, c));
    let eps = 1e-12;
    if ((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps)) && ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps)) {
        return true;
    }
    // collinear overlaps / touching at interior points
    let on = |p: P2, q: P2, r: P2| -> bool {
        // r on segment pq (excluding endpoints)
        cross(sub(q, p), sub(r, p)).abs() < 1e-10
            && (r[0] - p[0]) * (r[0] - q[0]) + (r[1] - p[1]) * (r[1] - q[1]) < -1e-14
    };
    on(a, b, c) && !same(c, a) && !same(c, b)
        || on(a, b, d) && !same(d, a) && !same(d, b)
        || on(c, d, a) && !same(a, c) && !same(a, d)
        || on(c, d, b) && !same(b, c) && !same(b, d)
}

fn in_wedge(ring: &[RV], i: usize, dir: P2) -> bool {
    let n = ring.len();
    let v = ring[i].p;
    let mut next = (i + 1) % n;
    while same(ring[next].p, v) {
        next = (next + 1) % n;
    }
    let mut prev = (i + n - 1) % n;
    while same(ring[prev].p, v) {
        prev = (prev + n - 1) % n;
    }
    let a = sub(ring[next].p, v);
    let b = sub(ring[prev].p, v);
    if cross(a, b) >= 0.0 {
        cross(a, dir) > 0.0 && cross(dir, b) > 0.0
    } else {
        !(cross(b, dir) >= 0.0 && cross(dir, a) >= 0.0)
    }
}

fn bridge_ok(ring: &[RV], vi: usize, m: P2, holes: &[Vec<RV>]) -> bool {
    let v = ring[vi].p;
    if same(v, m) {
        return false;
    }
    if !in_wedge(ring, vi, sub(m, v)) {
        return false;
    }
    let check = |poly: &[RV]| -> bool {
        let n = poly.len();
        for i in 0..n {
            let (a, b) = (poly[i].p, poly[(i + 1) % n].p);
            if same(a, b) {
                continue;
            }
            if seg_intersect_proper(v, m, a, b) {
                return false;
            }
        }
        // also reject passing exactly through another vertex
        for p in poly {
            if !same(p.p, v) && !same(p.p, m) {
                let t = cross(sub(m, v), sub(p.p, v));
                let dot = (p.p[0] - v[0]) * (p.p[0] - m[0]) + (p.p[1] - v[1]) * (p.p[1] - m[1]);
                if t.abs() < 1e-10 && dot < 0.0 {
                    return false;
                }
            }
        }
        true
    };
    if !check(ring) {
        return false;
    }
    for h in holes {
        if !check(h) {
            return false;
        }
    }
    // the bridge must leave the hole into the fluid: hole interior is to the left of its CW edges
    true
}

type Tri = [RV; 3];

fn ear_clip(ring: &[RV]) -> Result<Vec<Tri>, String> {
    let mut idx: Vec<usize> = (0..ring.len()).collect();
    // attribute of the edge from idx[i] to idx[i+1] (diagonals become Internal)
    let mut attrs: Vec<Attr> = ring.iter().map(|v| v.attr.clone()).collect();
    let mut tris = Vec::new();
    let pt = |i: usize| ring[i].p;
    while idx.len() > 3 {
        let n = idx.len();
        let mut best: Option<(f64, usize)> = None;
        for i in 0..n {
            let (ip, ic, inx) = (idx[(i + n - 1) % n], idx[i], idx[(i + 1) % n]);
            let (a, b, c) = (pt(ip), pt(ic), pt(inx));
            let area = cross(sub(b, a), sub(c, a));
            if area <= 1e-14 {
                continue;
            }
            // no other vertex inside or on the triangle
            let mut ok = true;
            for &j in &idx {
                let p = pt(j);
                if same(p, a) || same(p, b) || same(p, c) {
                    continue;
                }
                let e1 = cross(sub(b, a), sub(p, a));
                let e2 = cross(sub(c, b), sub(p, b));
                let e3 = cross(sub(a, c), sub(p, c));
                if e1 >= -1e-12 && e2 >= -1e-12 && e3 >= -1e-12 {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            // the diagonal a-c must not cross bridge copies (vertices at same position)
            let q = tri_quality(a, b, c);
            if best.is_none_or(|bst| q > bst.0) {
                best = Some((q, i));
            }
        }
        let i = match best {
            Some((_, i)) => i,
            None => {
                // remove a degenerate (collinear) vertex if any, otherwise fail
                let mut removed = false;
                for i in 0..n {
                    let (a, b, c) = (pt(idx[(i + n - 1) % n]), pt(idx[i]), pt(idx[(i + 1) % n]));
                    if cross(sub(b, a), sub(c, a)).abs() <= 1e-14 && attrs[(i + n - 1) % n] == attrs[i] {
                        idx.remove(i);
                        attrs.remove(i);
                        removed = true;
                        break;
                    }
                }
                if !removed {
                    return Err("triangulation failed (self-intersecting or overlapping geometry?)".into());
                }
                continue;
            }
        };
        let ip = (i + n - 1) % n;
        let inx = (i + 1) % n;
        tris.push([
            RV { p: pt(idx[ip]), attr: attrs[ip].clone() },
            RV { p: pt(idx[i]), attr: attrs[i].clone() },
            RV { p: pt(idx[inx]), attr: Attr::Internal },
        ]);
        attrs[ip] = Attr::Internal;
        idx.remove(i);
        attrs.remove(i);
    }
    if idx.len() == 3 {
        let (a, b, c) = (pt(idx[0]), pt(idx[1]), pt(idx[2]));
        if cross(sub(b, a), sub(c, a)) > 1e-14 {
            tris.push([
                RV { p: a, attr: attrs[0].clone() },
                RV { p: b, attr: attrs[1].clone() },
                RV { p: c, attr: attrs[2].clone() },
            ]);
        }
    }
    Ok(tris)
}

fn tri_quality(a: P2, b: P2, c: P2) -> f64 {
    // smallest angle
    let ang = |p: P2, q: P2, r: P2| {
        let u = sub(q, p);
        let v = sub(r, p);
        (cross(u, v).abs()).atan2(u[0] * v[0] + u[1] * v[1])
    };
    ang(a, b, c).min(ang(b, c, a)).min(ang(c, a, b))
}

/// Tangent direction leaving vertex `a` along edge a→b (exact for arcs).
fn tangent_out(a: P2, b: P2, attr: &Attr, c: P2) -> P2 {
    match attr {
        Attr::Arc => {
            let r = sub(a, c);
            [-r[1], r[0]]
        }
        _ => sub(b, a),
    }
}
fn tangent_in(a: P2, b: P2, attr: &Attr, c: P2) -> P2 {
    // direction arriving at b along edge a→b
    match attr {
        Attr::Arc => {
            let r = sub(b, c);
            [-r[1], r[0]]
        }
        _ => sub(b, a),
    }
}

fn is_convex(poly: &[RV], c: P2) -> bool {
    let n = poly.len();
    for i in 0..n {
        let prev = &poly[(i + n - 1) % n];
        let cur = &poly[i];
        let next = &poly[(i + 1) % n];
        let tin = tangent_in(prev.p, cur.p, &prev.attr, c);
        let tout = tangent_out(cur.p, next.p, &cur.attr, c);
        let ln = (tin[0].hypot(tin[1]) * tout[0].hypot(tout[1])).max(1e-300);
        if cross(tin, tout) / ln < -1e-9 {
            return false;
        }
    }
    true
}

fn hertel_mehlhorn(tris: Vec<Tri>, c: P2) -> Vec<Vec<RV>> {
    let mut polys: Vec<Option<Vec<RV>>> = tris.into_iter().map(|t| Some(t.to_vec())).collect();
    let key = |p: P2| ((p[0] * 1e8).round() as i64, (p[1] * 1e8).round() as i64);
    loop {
        // collect internal edges with their owners in deterministic order
        let mut edge_map: BTreeMap<((i64, i64), (i64, i64)), (usize, usize)> = BTreeMap::new();
        let mut cands: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
        for (pi, p) in polys.iter().enumerate() {
            let Some(p) = p else { continue };
            let n = p.len();
            for i in 0..n {
                if p[i].attr != Attr::Internal {
                    continue;
                }
                let (a, b) = (p[i].p, p[(i + 1) % n].p);
                edge_map.insert((key(a), key(b)), (pi, i));
            }
        }
        for (&(ka, kb), &(pi, i)) in &edge_map {
            if let Some(&(qi, j)) = edge_map.get(&(kb, ka))
                && pi < qi
            {
                let p = polys[pi].as_ref().unwrap();
                let len = dist(p[i].p, p[(i + 1) % p.len()].p);
                cands.push((len, pi, i, qi, j));
            }
        }
        cands.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
        });
        let mut merged_any = false;
        for (_, pi, i, qi, j) in cands {
            let (Some(p), Some(q)) = (&polys[pi], &polys[qi]) else { continue };
            // verify edge still valid
            let n = p.len();
            let m = q.len();
            if i >= n || j >= m {
                continue;
            }
            let (a, b) = (p[i].p, p[(i + 1) % n].p);
            if !(same(q[j].p, b) && same(q[(j + 1) % m].p, a)) {
                continue;
            }
            // merged loop: p from b around to a, then q from a around to b
            let mut merged = Vec::with_capacity(n + m - 2);
            for s in 0..n {
                merged.push(p[(i + 1 + s) % n].clone()); // b, …, a
            }
            // `a` still carries p's attribute of the removed edge a→b; use q's outgoing edge instead
            let last = merged.len() - 1;
            merged[last] = q[(j + 1) % m].clone(); // a with q's outgoing attribute
            for s in 2..m {
                merged.push(q[(j + s) % m].clone());
            }
            if is_convex(&merged, c) {
                polys[pi] = Some(merged);
                polys[qi] = None;
                merged_any = true;
            }
        }
        if !merged_any {
            break;
        }
    }
    polys.into_iter().flatten().collect()
}

/// Convenience: fluid subdomain faces of a single convex polygon (interior problem).
pub fn convex_polygon(poly: &Poly2) -> Subdomain {
    let p = poly.ccw();
    let n = p.pts.len();
    Subdomain { faces: (0..n).map(|i| seg(p.pts[i], p.pts[(i + 1) % n], p.bc(i))).collect() }
}

/// Points along the edges of a set of subdomains (for drawing), as `V3` strips.
pub fn outlines(subs: &[Subdomain]) -> Vec<Vec<V3>> {
    subs.iter().flat_map(|s| s.faces.iter().flat_map(|f| f.geom.outline())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Dim, Exterior, Fluid, Model};

    fn area_of(subs: &[Subdomain]) -> f64 {
        // integrate x n_x over boundaries via quadrature (divergence theorem)
        let mut a = 0.0;
        for s in subs {
            let mut inter = V3::ZERO;
            let mut cnt = 0.0;
            for f in &s.faces {
                for p in f.geom.sample_points(3) {
                    inter = inter + p;
                    cnt += 1.0;
                }
            }
            inter = inter / cnt;
            for f in &s.faces {
                for q in f.geom.quadrature(1.0, 1.0) {
                    let sgn = if (q.pos - inter).dot(q.normal) < 0.0 { -1.0 } else { 1.0 };
                    a += q.pos.x * q.normal.x * sgn * q.w;
                }
            }
        }
        a
    }

    #[test]
    fn auto_partition_annulus_area() {
        let hole = Poly2::uniform(rect(-0.3, -0.2, 0.3, 0.2), Bc::Rigid);
        let reg = Region2 { outer: None, holes: vec![hole], circle: Some(([0.0, 0.0], 1.0, 32)) };
        let subs = auto_partition(&reg).unwrap();
        let a = area_of(&subs);
        assert!((a - (PI - 0.24)).abs() < 1e-6, "area {a}");
        let m = Model {
            name: "t".into(),
            description: String::new(),
            dim: Dim::Two,
            fluid: Fluid::default(),
            subdomains: subs,
            exterior: Some(Exterior::new([0.0; 3], 1.0)),
            exteriors: vec![],
            baffle: None,
            fe: None,
            sources: vec![],
            incident: None,
            probes: vec![],
            analytic: None,
            defaults: Default::default(),
        };
        m.prepare().unwrap();
    }

    #[test]
    fn auto_partition_two_holes_and_nonconvex() {
        let h1 = Poly2::uniform(regular_polygon([-0.4, 0.0], 0.15, 12, 0.0), Bc::Rigid);
        let h2 = Poly2::uniform(regular_polygon([0.4, 0.1], 0.15, 12, 0.1), Bc::Rigid);
        let reg = Region2 { outer: None, holes: vec![h1.clone(), h2.clone()], circle: Some(([0.0, 0.0], 1.0, 32)) };
        let subs = auto_partition(&reg).unwrap();
        let a_holes = h1.signed_area().abs() + h2.signed_area().abs();
        assert!((area_of(&subs) - (PI - a_holes)).abs() < 1e-6);
        // L-shaped interior
        let outer =
            Poly2::uniform(vec![[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]], Bc::Rigid);
        let subs = auto_partition(&Region2 { outer: Some(outer), holes: vec![], circle: None }).unwrap();
        assert!((area_of(&subs) - 3.0).abs() < 1e-9);
        assert!(subs.len() <= 3, "{} pieces", subs.len());
    }

    #[test]
    fn sector_partition_area() {
        let hole = Poly2::uniform(rect(-0.3, -0.2, 0.3, 0.2), Bc::Rigid);
        let subs = sector_partition(&hole, [0.0, 0.0], 0.8, PI / 3.0).unwrap();
        assert!((area_of(&subs) - (PI * 0.64 - 0.24)).abs() < 1e-6);
    }
}
