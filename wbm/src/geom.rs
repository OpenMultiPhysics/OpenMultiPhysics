//! Geometry primitives: boundary faces of (convex) wave based subdomains, numerical
//! quadrature on those faces and point containment tests.
//!
//! 2D problems live in the `z = 0` plane and use [`FaceGeom::Segment`] and
//! [`FaceGeom::Arc`]; 3D problems use planar polygons and curved faces that lie on a
//! spherical truncation surface.

use crate::special::gauss_legendre;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl V3 {
    pub const ZERO: V3 = V3 { x: 0.0, y: 0.0, z: 0.0 };
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        V3 { x, y, z }
    }
    pub const fn xy(x: f64, y: f64) -> Self {
        V3 { x, y, z: 0.0 }
    }
    pub fn from_arr(a: [f64; 3]) -> Self {
        V3::new(a[0], a[1], a[2])
    }
    pub fn from2(a: [f64; 2]) -> Self {
        V3::xy(a[0], a[1])
    }
    pub fn arr(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
    pub fn dot(self, o: V3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: V3) -> V3 {
        V3::new(self.y * o.z - self.z * o.y, self.z * o.x - self.x * o.z, self.x * o.y - self.y * o.x)
    }
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
    pub fn normalized(self) -> V3 {
        let n = self.norm();
        if n > 0.0 { self / n } else { self }
    }
    pub fn dist(self, o: V3) -> f64 {
        (self - o).norm()
    }
    pub fn get(self, i: usize) -> f64 {
        match i {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
    pub fn min(self, o: V3) -> V3 {
        V3::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }
    pub fn max(self, o: V3) -> V3 {
        V3::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }
}

impl Add for V3 {
    type Output = V3;
    fn add(self, o: V3) -> V3 {
        V3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for V3 {
    type Output = V3;
    fn sub(self, o: V3) -> V3 {
        V3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f64> for V3 {
    type Output = V3;
    fn mul(self, s: f64) -> V3 {
        V3::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Div<f64> for V3 {
    type Output = V3;
    fn div(self, s: f64) -> V3 {
        V3::new(self.x / s, self.y / s, self.z / s)
    }
}
impl Neg for V3 {
    type Output = V3;
    fn neg(self) -> V3 {
        V3::new(-self.x, -self.y, -self.z)
    }
}

/// A quadrature point on a boundary face: position, unit normal and weight.
#[derive(Clone, Copy, Debug)]
pub struct QPoint {
    pub pos: V3,
    pub normal: V3,
    pub w: f64,
}

/// Geometric description of a boundary face.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum FaceGeom {
    /// 2D straight segment `a → b`.
    Segment { a: [f64; 2], b: [f64; 2] },
    /// 2D circular arc with centre `c`, radius `r`, counter-clockwise from angle `t0` to `t1` (rad).
    Arc { c: [f64; 2], r: f64, t0: f64, t1: f64 },
    /// 3D planar convex polygon.
    Polygon { verts: Vec<[f64; 3]> },
    /// 3D patch of the sphere (`c`, `r`): central projection of the planar convex polygon `verts`.
    SpherePatch { c: [f64; 3], r: f64, verts: Vec<[f64; 3]> },
    /// 3D planar wall between the edge `a–b` and the sphere (`c`, `r`), bounded by the rays
    /// from `c` through `a` and `b` (side faces of the "sector" subdomains around a scatterer).
    SectorWall { c: [f64; 3], r: f64, a: [f64; 3], b: [f64; 3] },
    /// Complete sphere (exterior subdomain with a boundary condition on the truncation sphere).
    Sphere { c: [f64; 3], r: f64 },
    /// Hemisphere `sign·(z − c_z) ≥ 0` (semi-unbounded problems above a baffle `z = c_z`).
    HalfSphere { c: [f64; 3], r: f64, sign: f64 },
}

impl FaceGeom {
    pub fn is_curved(&self) -> bool {
        matches!(
            self,
            FaceGeom::Arc { .. } | FaceGeom::SpherePatch { .. } | FaceGeom::Sphere { .. } | FaceGeom::HalfSphere { .. }
        )
    }

    /// Centre and radius for curved faces.
    pub fn sphere(&self) -> Option<(V3, f64)> {
        match self {
            FaceGeom::Arc { c, r, .. } => Some((V3::from2(*c), *r)),
            FaceGeom::SpherePatch { c, r, .. } | FaceGeom::Sphere { c, r } | FaceGeom::HalfSphere { c, r, .. } => {
                Some((V3::from_arr(*c), *r))
            }
            _ => None,
        }
    }

    /// Representative points of the face (used for bounding boxes, interior points, drawing).
    pub fn sample_points(&self, n: usize) -> Vec<V3> {
        let n = n.max(2);
        match self {
            FaceGeom::Segment { a, b } => {
                let (a, b) = (V3::from2(*a), V3::from2(*b));
                (0..=n).map(|i| a + (b - a) * (i as f64 / n as f64)).collect()
            }
            FaceGeom::Arc { c, r, t0, t1 } => (0..=n)
                .map(|i| {
                    let t = t0 + (t1 - t0) * i as f64 / n as f64;
                    V3::xy(c[0] + r * t.cos(), c[1] + r * t.sin())
                })
                .collect(),
            FaceGeom::Polygon { verts } => {
                let mut pts: Vec<V3> = verts.iter().map(|v| V3::from_arr(*v)).collect();
                pts.extend(edge_samples(verts, n));
                pts
            }
            FaceGeom::SpherePatch { c, r, verts } => {
                let c = V3::from_arr(*c);
                let mut planar: Vec<V3> = edge_samples(verts, n);
                // interior samples too, so that the bulge is captured in the bounding box
                let cen = centroid(verts);
                for v in verts {
                    let v = V3::from_arr(*v);
                    for i in 1..n {
                        planar.push(cen + (v - cen) * (i as f64 / n as f64));
                    }
                }
                planar.push(cen);
                planar.into_iter().map(|p| c + (p - c).normalized() * *r).collect()
            }
            FaceGeom::SectorWall { c, r, a, b } => {
                let (c, a, b) = (V3::from_arr(*c), V3::from_arr(*a), V3::from_arr(*b));
                let mut pts = Vec::new();
                for i in 0..=n {
                    let t = i as f64 / n as f64;
                    let p = a + (b - a) * t;
                    pts.push(p);
                    pts.push(c + (p - c).normalized() * *r);
                }
                pts
            }
            FaceGeom::HalfSphere { c, r, sign } => {
                let c = V3::from_arr(*c);
                let mut pts = Vec::new();
                for i in 0..=n {
                    let th = 0.5 * PI * i as f64 / n as f64;
                    for j in 0..2 * n {
                        let ph = PI * j as f64 / n as f64;
                        pts.push(c + V3::new(th.sin() * ph.cos(), th.sin() * ph.sin(), sign.signum() * th.cos()) * *r);
                    }
                }
                pts
            }
            FaceGeom::Sphere { c, r } => {
                let c = V3::from_arr(*c);
                let mut pts = Vec::new();
                for i in 0..=n {
                    let th = PI * i as f64 / n as f64;
                    for j in 0..2 * n {
                        let ph = PI * j as f64 / n as f64;
                        pts.push(c + V3::new(th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()) * *r);
                    }
                }
                pts
            }
        }
    }

    /// Characteristic size of the face (length in 2D, hydraulic diameter `4A/P` in 3D).
    pub fn feature_size(&self) -> f64 {
        match self {
            FaceGeom::Segment { a, b } => V3::from2(*a).dist(V3::from2(*b)),
            FaceGeom::Arc { r, t0, t1, .. } => r * (t1 - t0).abs(),
            FaceGeom::Polygon { verts } | FaceGeom::SpherePatch { verts, .. } => {
                let n = polygon_normal(verts);
                let mut area = V3::ZERO;
                let mut perim = 0.0;
                for i in 0..verts.len() {
                    let a = V3::from_arr(verts[i]);
                    let b = V3::from_arr(verts[(i + 1) % verts.len()]);
                    area = area + a.cross(b);
                    perim += a.dist(b);
                }
                let mut h = 2.0 * area.dot(n).abs() / perim;
                if let FaceGeom::SpherePatch { c, r, .. } = self {
                    let d = (V3::from_arr(verts[0]) - V3::from_arr(*c)).dot(n).abs();
                    h *= r / d.max(1e-12);
                }
                h
            }
            FaceGeom::SectorWall { c, r, a, b } => {
                let (c, a, b) = (V3::from_arr(*c), V3::from_arr(*a), V3::from_arr(*b));
                let lr = r - 0.5 * ((a - c).norm() + (b - c).norm());
                let e = a.dist(b);
                2.0 * lr * e / (lr + e).max(1e-12)
            }
            FaceGeom::Sphere { r, .. } | FaceGeom::HalfSphere { r, .. } => 2.0 * r,
        }
    }

    /// A rough diameter of the face, used to choose the quadrature density.
    pub fn diameter(&self) -> f64 {
        let pts = self.sample_points(6);
        let mut d: f64 = 0.0;
        for i in 0..pts.len() {
            for j in i + 1..pts.len() {
                d = d.max(pts[i].dist(pts[j]));
            }
        }
        d
    }

    /// Quadrature points with *geometric* normals (orientation fixed later by the owner).
    ///
    /// `kmax` is the largest (spatial) wavenumber of the functions to be integrated; the
    /// rule resolves products of two such functions accurately.
    pub fn quadrature(&self, kmax: f64, density: f64) -> Vec<QPoint> {
        let npts = |len: f64| -> usize { ((density * (kmax * len + 6.0)).ceil() as usize).max(4) };
        let mut out = Vec::new();
        match self {
            FaceGeom::Segment { a, b } => {
                let (a, b) = (V3::from2(*a), V3::from2(*b));
                let len = a.dist(b);
                let t = (b - a) / len;
                let n = V3::xy(t.y, -t.x);
                for (s, w) in composite_gl(npts(len), 0.0, len) {
                    out.push(QPoint { pos: a + t * s, normal: n, w });
                }
            }
            FaceGeom::Arc { c, r, t0, t1 } => {
                let len = r * (t1 - t0).abs();
                for (t, w) in composite_gl(npts(len), *t0, *t1) {
                    let n = V3::xy(t.cos(), t.sin());
                    out.push(QPoint { pos: V3::from2(*c) + n * *r, normal: n, w: w * r });
                }
            }
            FaceGeom::Polygon { verts } => {
                let normal = polygon_normal(verts);
                let n = npts(self.diameter());
                for (p, w) in polygon_quadrature(verts, n) {
                    out.push(QPoint { pos: p, normal, w });
                }
            }
            FaceGeom::SpherePatch { c, r, verts } => {
                let c = V3::from_arr(*c);
                let pn = polygon_normal(verts);
                let d = (V3::from_arr(verts[0]) - c).dot(pn).abs();
                let n = npts(self.diameter() * 1.2);
                for (p, w) in polygon_quadrature(verts, n) {
                    let v = p - c;
                    let dist = v.norm();
                    let jac = r * r * d / (dist * dist * dist);
                    let u = v / dist;
                    out.push(QPoint { pos: c + u * *r, normal: u, w: w * jac });
                }
            }
            FaceGeom::SectorWall { c, r, a, b } => {
                let (c, a, b) = (V3::from_arr(*c), V3::from_arr(*a), V3::from_arr(*b));
                let (ua, ub) = (a - c, b - c);
                let normal = ua.cross(ub).normalized();
                let e = b - a;
                let cross_mag = ua.cross(e).norm();
                let n = npts(self.diameter());
                let rule = gauss_legendre(n);
                for (tx, tw) in rule.0.iter().zip(&rule.1) {
                    let t = 0.5 * (tx + 1.0);
                    let u = ua + e * t;
                    let ul = u.norm();
                    let dphi = cross_mag / (ul * ul) * 0.5 * tw;
                    let dir = u / ul;
                    for (rho, wr) in composite_gl(n, ul, *r) {
                        out.push(QPoint { pos: c + dir * rho, normal, w: rho * wr * dphi });
                    }
                }
            }
            FaceGeom::HalfSphere { c, r, sign } => {
                let c = V3::from_arr(*c);
                let n = npts(PI * r);
                let nphi = 2 * n;
                for (x, w) in composite_gl(n, 0.0, 1.0) {
                    let st = (1.0 - x * x).sqrt();
                    for j in 0..nphi {
                        let ph = 2.0 * PI * j as f64 / nphi as f64;
                        let u = V3::new(st * ph.cos(), st * ph.sin(), sign.signum() * x);
                        out.push(QPoint { pos: c + u * *r, normal: u, w: w * r * r * 2.0 * PI / nphi as f64 });
                    }
                }
            }
            FaceGeom::Sphere { c, r } => {
                let c = V3::from_arr(*c);
                let n = npts(PI * r);
                let rule = gauss_legendre(n);
                let nphi = 2 * n;
                for (x, w) in rule.0.iter().zip(&rule.1) {
                    let st = (1.0 - x * x).sqrt();
                    for j in 0..nphi {
                        let ph = 2.0 * PI * j as f64 / nphi as f64;
                        let u = V3::new(st * ph.cos(), st * ph.sin(), *x);
                        out.push(QPoint { pos: c + u * *r, normal: u, w: w * r * r * 2.0 * PI / nphi as f64 });
                    }
                }
            }
        }
        out
    }

    /// Two faces describe the same geometric entity (for interface matching).
    pub fn same_as(&self, other: &FaceGeom, tol: f64) -> bool {
        let eq2 = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).abs() < tol && (p[1] - q[1]).abs() < tol;
        let eq3 = |p: [f64; 3], q: [f64; 3]| V3::from_arr(p).dist(V3::from_arr(q)) < tol;
        let same_set = |a: &Vec<[f64; 3]>, b: &Vec<[f64; 3]>| {
            a.len() == b.len() && a.iter().all(|p| b.iter().any(|q| eq3(*p, *q)))
        };
        match (self, other) {
            (FaceGeom::Segment { a, b }, FaceGeom::Segment { a: c, b: d }) => {
                (eq2(*a, *c) && eq2(*b, *d)) || (eq2(*a, *d) && eq2(*b, *c))
            }
            (FaceGeom::Arc { c, r, t0, t1 }, FaceGeom::Arc { c: c2, r: r2, t0: s0, t1: s1 }) => {
                eq2(*c, *c2) && (r - r2).abs() < tol && (t0 - s0).abs() < 1e-9 && (t1 - s1).abs() < 1e-9
            }
            (FaceGeom::Polygon { verts: a }, FaceGeom::Polygon { verts: b }) => same_set(a, b),
            (FaceGeom::SpherePatch { c, r, verts: a }, FaceGeom::SpherePatch { c: c2, r: r2, verts: b }) => {
                eq3(*c, *c2) && (r - r2).abs() < tol && same_set(a, b)
            }
            (FaceGeom::SectorWall { c, r, a, b }, FaceGeom::SectorWall { c: c2, r: r2, a: a2, b: b2 }) => {
                eq3(*c, *c2)
                    && (r - r2).abs() < tol
                    && ((eq3(*a, *a2) && eq3(*b, *b2)) || (eq3(*a, *b2) && eq3(*b, *a2)))
            }
            _ => false,
        }
    }

    /// Line strips for drawing the face outline (2D: the curve itself; 3D: polygon outline).
    pub fn outline(&self) -> Vec<Vec<V3>> {
        match self {
            FaceGeom::Segment { .. } => vec![self.sample_points(1)],
            FaceGeom::Arc { r, t0, t1, .. } => {
                let n = ((t1 - t0).abs() * r.max(1.0) * 20.0).ceil().max(8.0) as usize;
                vec![self.sample_points(n.min(400))]
            }
            FaceGeom::Polygon { verts } => {
                let mut v: Vec<V3> = verts.iter().map(|p| V3::from_arr(*p)).collect();
                v.push(v[0]);
                vec![v]
            }
            FaceGeom::SpherePatch { c, r, verts } => {
                let c = V3::from_arr(*c);
                let mut strip = Vec::new();
                for i in 0..verts.len() {
                    let a = V3::from_arr(verts[i]);
                    let b = V3::from_arr(verts[(i + 1) % verts.len()]);
                    for s in 0..=16 {
                        let p = a + (b - a) * (s as f64 / 16.0);
                        strip.push(c + (p - c).normalized() * *r);
                    }
                }
                vec![strip]
            }
            FaceGeom::SectorWall { c, r, a, b } => {
                let (c, a, b) = (V3::from_arr(*c), V3::from_arr(*a), V3::from_arr(*b));
                let pa = c + (a - c).normalized() * *r;
                let pb = c + (b - c).normalized() * *r;
                let mut arc = Vec::new();
                for s in 0..=16 {
                    let p = a + (b - a) * (s as f64 / 16.0);
                    arc.push(c + (p - c).normalized() * *r);
                }
                vec![vec![a, pa], vec![b, pb], arc]
            }
            FaceGeom::HalfSphere { c, r, sign } => {
                let c = V3::from_arr(*c);
                let s = sign.signum();
                let mut strips = Vec::new();
                for k in 0..3 {
                    let mut st = Vec::new();
                    for i in 0..=48 {
                        let t = if k == 0 { 2.0 * PI * i as f64 / 48.0 } else { PI * i as f64 / 48.0 };
                        let (a, b) = (t.cos() * r, t.sin() * r);
                        st.push(
                            c + match k {
                                0 => V3::new(a, b, 0.0),
                                1 => V3::new(a, 0.0, s * b),
                                _ => V3::new(0.0, a, s * b),
                            },
                        );
                    }
                    strips.push(st);
                }
                strips
            }
            FaceGeom::Sphere { c, r } => {
                let c = V3::from_arr(*c);
                let mut strips = Vec::new();
                for k in 0..3 {
                    let mut s = Vec::new();
                    for i in 0..=64 {
                        let t = 2.0 * PI * i as f64 / 64.0;
                        let (a, b) = (t.cos() * r, t.sin() * r);
                        s.push(
                            c + match k {
                                0 => V3::new(a, b, 0.0),
                                1 => V3::new(a, 0.0, b),
                                _ => V3::new(0.0, a, b),
                            },
                        );
                    }
                    strips.push(s);
                }
                strips
            }
        }
    }

    /// Triangulated surface (3D faces only) for surface plots: list of triangles.
    pub fn triangles(&self, n: usize) -> Vec<[V3; 3]> {
        let mut tris = Vec::new();
        let n = n.max(1);
        let push_poly = |verts: &Vec<[f64; 3]>, map: &dyn Fn(V3) -> V3, tris: &mut Vec<[V3; 3]>| {
            let v0 = V3::from_arr(verts[0]);
            for i in 1..verts.len() - 1 {
                let (a, b, c) = (v0, V3::from_arr(verts[i]), V3::from_arr(verts[i + 1]));
                // subdivide each fan triangle n×n
                for ii in 0..n {
                    for jj in 0..n - ii {
                        let p = |u: usize, v: usize| {
                            map(a + (b - a) * (u as f64 / n as f64) + (c - a) * (v as f64 / n as f64))
                        };
                        tris.push([p(ii, jj), p(ii + 1, jj), p(ii, jj + 1)]);
                        if ii + jj + 1 < n {
                            tris.push([p(ii + 1, jj), p(ii + 1, jj + 1), p(ii, jj + 1)]);
                        }
                    }
                }
            }
        };
        match self {
            FaceGeom::Polygon { verts } => push_poly(verts, &|p| p, &mut tris),
            FaceGeom::SpherePatch { c, r, verts } => {
                let c = V3::from_arr(*c);
                let r = *r;
                push_poly(verts, &move |p: V3| c + (p - c).normalized() * r, &mut tris)
            }
            FaceGeom::HalfSphere { c, r, sign } => {
                let c = V3::from_arr(*c);
                let nt = 2 * n;
                let np = 8 * n;
                let s = sign.signum();
                let pt = |i: usize, j: usize| {
                    let th = 0.5 * PI * i as f64 / nt as f64;
                    let ph = 2.0 * PI * j as f64 / np as f64;
                    c + V3::new(th.sin() * ph.cos(), th.sin() * ph.sin(), s * th.cos()) * *r
                };
                for i in 0..nt {
                    for j in 0..np {
                        tris.push([pt(i, j), pt(i + 1, j), pt(i + 1, j + 1)]);
                        tris.push([pt(i, j), pt(i + 1, j + 1), pt(i, j + 1)]);
                    }
                }
            }
            FaceGeom::Sphere { c, r } => {
                let c = V3::from_arr(*c);
                let nt = 4 * n;
                let np = 8 * n;
                let pt = |i: usize, j: usize| {
                    let th = PI * i as f64 / nt as f64;
                    let ph = 2.0 * PI * j as f64 / np as f64;
                    c + V3::new(th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()) * *r
                };
                for i in 0..nt {
                    for j in 0..np {
                        tris.push([pt(i, j), pt(i + 1, j), pt(i + 1, j + 1)]);
                        tris.push([pt(i, j), pt(i + 1, j + 1), pt(i, j + 1)]);
                    }
                }
            }
            _ => {}
        }
        tris
    }
}

fn centroid(verts: &[[f64; 3]]) -> V3 {
    let mut c = V3::ZERO;
    for v in verts {
        c = c + V3::from_arr(*v);
    }
    c / verts.len() as f64
}

fn edge_samples(verts: &[[f64; 3]], n: usize) -> Vec<V3> {
    let mut pts = Vec::new();
    for i in 0..verts.len() {
        let a = V3::from_arr(verts[i]);
        let b = V3::from_arr(verts[(i + 1) % verts.len()]);
        for s in 0..n {
            pts.push(a + (b - a) * (s as f64 / n as f64));
        }
    }
    pts
}

/// Unit normal of a planar polygon (right-hand rule w.r.t. vertex order).
pub fn polygon_normal(verts: &[[f64; 3]]) -> V3 {
    let mut n = V3::ZERO;
    for i in 0..verts.len() {
        let a = V3::from_arr(verts[i]);
        let b = V3::from_arr(verts[(i + 1) % verts.len()]);
        n = n + a.cross(b);
    }
    n.normalized()
}

/// Composite Gauss–Legendre rule with (roughly) `n` points on `[a, b]`; panels of ≤ 24 points.
pub fn composite_gl(n: usize, a: f64, b: f64) -> Vec<(f64, f64)> {
    let panels = n.div_ceil(24).max(1);
    let per = n.div_ceil(panels).max(2);
    let rule = gauss_legendre(per);
    let h = (b - a) / panels as f64;
    let mut out = Vec::with_capacity(panels * per);
    for p in 0..panels {
        let lo = a + h * p as f64;
        for (x, w) in rule.0.iter().zip(&rule.1) {
            out.push((lo + 0.5 * h * (x + 1.0), 0.5 * h.abs() * w));
        }
    }
    out
}

/// Quadrature over a planar convex polygon (fan triangulation + collapsed Gauss rule).
fn polygon_quadrature(verts: &[[f64; 3]], n: usize) -> Vec<(V3, f64)> {
    let mut out = Vec::new();
    let v0 = V3::from_arr(verts[0]);
    for i in 1..verts.len() - 1 {
        let v1 = V3::from_arr(verts[i]);
        let v2 = V3::from_arr(verts[i + 1]);
        let area2 = (v1 - v0).cross(v2 - v0).norm();
        if area2 < 1e-14 {
            continue;
        }
        // Collapsed coordinates: p = v0 + ξ (v1 − v0) + ξ η (v2 − v1), jac = area2 · ξ.
        let ns = (n as f64 * ((v1 - v0).norm().max((v2 - v0).norm()) / (v1.dist(v2)).max(1e-12)).min(1.0)).max(1.0);
        let _ = ns;
        let rx = composite_gl(n + 1, 0.0, 1.0);
        let ry = composite_gl(n, 0.0, 1.0);
        for (xi, wx) in &rx {
            for (eta, wy) in &ry {
                let p = v0 + (v1 - v0) * *xi + (v2 - v1) * (xi * eta);
                out.push((p, wx * wy * area2 * xi));
            }
        }
    }
    out
}

/// Half-space / ball constraint used for point location inside convex subdomains.
#[derive(Clone, Debug)]
pub enum Constraint {
    /// `(x − p)·n ≤ 0`
    Plane { p: V3, n: V3 },
    /// `|x − c| ≤ r`
    InBall { c: V3, r: f64 },
    /// `|x − c| ≥ r`
    OutBall { c: V3, r: f64 },
}

impl Constraint {
    pub fn satisfied(&self, x: V3, tol: f64) -> bool {
        match self {
            Constraint::Plane { p, n } => (x - *p).dot(*n) <= tol,
            Constraint::InBall { c, r } => x.dist(*c) <= r + tol,
            Constraint::OutBall { c, r } => x.dist(*c) >= r - tol,
        }
    }
}

/// Axis aligned bounding box.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Aabb {
    pub min: V3,
    pub max: V3,
}

impl Aabb {
    pub fn empty() -> Self {
        Aabb { min: V3::new(f64::MAX, f64::MAX, f64::MAX), max: V3::new(f64::MIN, f64::MIN, f64::MIN) }
    }
    pub fn add(&mut self, p: V3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }
    pub fn size(&self) -> V3 {
        self.max - self.min
    }
    pub fn center(&self) -> V3 {
        (self.min + self.max) * 0.5
    }
}
