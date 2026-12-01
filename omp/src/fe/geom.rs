//! Geometry for finite element parts: constructive solid geometry (CSG) of primitives in 3D
//! and in the plane, closed triangle surface meshes (STL / OBJ) and their signed distance
//! functions (negative inside), used by the meshers.

use super::cache::KeyedOnce;
use super::patch::PatchInfo;
use super::{BoolOp, Feature, Shape};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

pub type V3 = [f64; 3];

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
pub fn unit(a: V3) -> V3 {
    let l = norm(a);
    if l < 1e-300 { [0.0, 0.0, 1.0] } else { scale(a, 1.0 / l) }
}
pub fn dist(a: V3, b: V3) -> f64 {
    norm(sub(a, b))
}

/// Rotation matrix (rows) from Euler angles in degrees, applied X then Y then Z (absolute).
pub fn rot_matrix(deg: V3) -> [[f64; 3]; 3] {
    let (sx, cx) = deg[0].to_radians().sin_cos();
    let (sy, cy) = deg[1].to_radians().sin_cos();
    let (sz, cz) = deg[2].to_radians().sin_cos();
    let rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]];
    let ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]];
    let rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]];
    matmul(rz, matmul(ry, rx))
}

pub fn matmul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}
pub fn mat_vec(m: [[f64; 3]; 3], v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}
pub fn mat_t_vec(m: [[f64; 3]; 3], v: V3) -> V3 {
    [m[0][0] * v[0] + m[1][0] * v[1] + m[2][0] * v[2], m[0][1] * v[0] + m[1][1] * v[1] + m[2][1] * v[2], m[0][2] * v[0] + m[1][2] * v[1] + m[2][2] * v[2]]
}

/// Axis-aligned box.
#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub lo: V3,
    pub hi: V3,
}

impl Aabb {
    pub fn empty() -> Aabb {
        Aabb { lo: [f64::INFINITY; 3], hi: [f64::NEG_INFINITY; 3] }
    }
    pub fn add(&mut self, p: V3) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(p[k]);
            self.hi[k] = self.hi[k].max(p[k]);
        }
    }
    pub fn merge(&mut self, o: &Aabb) {
        self.add(o.lo);
        self.add(o.hi);
    }
    pub fn pad(&self, d: f64) -> Aabb {
        Aabb { lo: [self.lo[0] - d, self.lo[1] - d, self.lo[2] - d], hi: [self.hi[0] + d, self.hi[1] + d, self.hi[2] + d] }
    }
    pub fn is_valid(&self) -> bool {
        (0..3).all(|k| self.lo[k] <= self.hi[k])
    }
    pub fn diag(&self) -> f64 {
        dist(self.lo, self.hi)
    }
    pub fn center(&self) -> V3 {
        scale(add(self.lo, self.hi), 0.5)
    }
}

// ------------------------------------------------------------------ triangle surface meshes

/// Closed triangle surface mesh with a uniform-grid acceleration structure for distance
/// queries and ray-parity inside tests.
#[derive(Debug)]
pub struct TriSurface {
    pub verts: Vec<V3>,
    pub tris: Vec<[u32; 3]>,
    pub bbox: Aabb,
    /// surface patch of each triangle for an import (B-rep face, group or smooth region, see
    /// [`patch`](super::patch)); empty for surfaces built in code
    pub face_of: Vec<u32>,
    /// description of every patch, indexed by patch number
    pub patches: Vec<PatchInfo>,
    cell: f64,
    dims: [usize; 3],
    grid: HashMap<[usize; 3], Vec<u32>>,
}

impl TriSurface {
    pub fn new(verts: Vec<V3>, tris: Vec<[u32; 3]>) -> Result<TriSurface, String> {
        if tris.is_empty() {
            return Err("surface mesh has no triangles".into());
        }
        let mut bbox = Aabb::empty();
        for v in &verts {
            bbox.add(*v);
        }
        let mean_edge = tris.iter().take(2000).map(|t| dist(verts[t[0] as usize], verts[t[1] as usize])).sum::<f64>() / tris.len().min(2000) as f64;
        let ext = sub(bbox.hi, bbox.lo);
        let maxdim = ext[0].max(ext[1]).max(ext[2]).max(1e-9);
        let cell = (mean_edge * 2.0).max(maxdim / 128.0).max(1e-9);
        let dims = [((ext[0] / cell).ceil() as usize).max(1), ((ext[1] / cell).ceil() as usize).max(1), ((ext[2] / cell).ceil() as usize).max(1)];
        let mut s = TriSurface { verts, tris, bbox, face_of: vec![], patches: vec![], cell, dims, grid: HashMap::new() };
        for (i, t) in s.tris.clone().iter().enumerate() {
            let mut b = Aabb::empty();
            for k in t {
                b.add(s.verts[*k as usize]);
            }
            let lo = s.cell_of(b.lo);
            let hi = s.cell_of(b.hi);
            for x in lo[0]..=hi[0] {
                for y in lo[1]..=hi[1] {
                    for z in lo[2]..=hi[2] {
                        s.grid.entry([x, y, z]).or_default().push(i as u32);
                    }
                }
            }
        }
        Ok(s)
    }

    fn cell_of(&self, p: V3) -> [usize; 3] {
        let mut c = [0usize; 3];
        for k in 0..3 {
            c[k] = (((p[k] - self.bbox.lo[k]) / self.cell).floor().max(0.0) as usize).min(self.dims[k] - 1);
        }
        c
    }

    /// Closest point on the surface and its distance.
    pub fn closest(&self, p: V3) -> (V3, f64) {
        let (q, d, _) = self.closest_tri(p);
        (q, d)
    }

    /// Closest point on the surface, its distance and the triangle it lies on (`usize::MAX` if
    /// the surface is empty).
    pub fn closest_tri(&self, p: V3) -> (V3, f64, usize) {
        let c = self.cell_of(p);
        let mut best = (p, f64::INFINITY, usize::MAX);
        // distance from p to the grid box (cells outside the grid are clamped, so the search
        // radius must cover the outside distance)
        let mut out = 0.0f64;
        for k in 0..3 {
            out = out.max(self.bbox.lo[k] - p[k]).max(p[k] - self.bbox.hi[k]);
        }
        let maxr = self.dims[0].max(self.dims[1]).max(self.dims[2]);
        for r in 0..=maxr {
            // ring r
            let lo = [c[0] as i64 - r as i64, c[1] as i64 - r as i64, c[2] as i64 - r as i64];
            let hi = [c[0] as i64 + r as i64, c[1] as i64 + r as i64, c[2] as i64 + r as i64];
            for x in lo[0].max(0)..=hi[0].min(self.dims[0] as i64 - 1) {
                for y in lo[1].max(0)..=hi[1].min(self.dims[1] as i64 - 1) {
                    for z in lo[2].max(0)..=hi[2].min(self.dims[2] as i64 - 1) {
                        let on_ring = x == lo[0] || x == hi[0] || y == lo[1] || y == hi[1] || z == lo[2] || z == hi[2];
                        if !on_ring {
                            continue;
                        }
                        if let Some(list) = self.grid.get(&[x as usize, y as usize, z as usize]) {
                            for &ti in list {
                                let t = self.tris[ti as usize];
                                let q = closest_on_tri(p, self.verts[t[0] as usize], self.verts[t[1] as usize], self.verts[t[2] as usize]);
                                let d = dist(p, q);
                                if d < best.1 {
                                    best = (q, d, ti as usize);
                                }
                            }
                        }
                    }
                }
            }
            // everything within distance r*cell (beyond the outside offset) has been seen
            // unseen triangles are in rings > r: at least max(r·cell, out) away
            if best.1.is_finite() && best.1 <= (r as f64 * self.cell).max(out) {
                break;
            }
        }
        best
    }

    /// Ray-parity inside test (majority of three rays).
    pub fn contains(&self, p: V3) -> bool {
        for k in 0..3 {
            if p[k] < self.bbox.lo[k] || p[k] > self.bbox.hi[k] {
                return false;
            }
        }
        // near-axis rays: only the grid cells of one row (± one cell) need to be visited
        let c = self.cell_of(p);
        let mut votes = 0;
        for axis in 0..3 {
            let mut d = [0.0; 3];
            d[axis] = 1.0;
            d[(axis + 1) % 3] = 1.37e-4;
            d[(axis + 2) % 3] = 0.91e-4;
            let (a1, a2) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut seen = std::collections::HashSet::new();
            let mut n = 0;
            for s in c[axis]..self.dims[axis] {
                for o1 in -1i64..=1 {
                    for o2 in -1i64..=1 {
                        let (i1, i2) = (c[a1] as i64 + o1, c[a2] as i64 + o2);
                        if i1 < 0 || i2 < 0 || i1 >= self.dims[a1] as i64 || i2 >= self.dims[a2] as i64 {
                            continue;
                        }
                        let mut key = [0usize; 3];
                        key[axis] = s;
                        key[a1] = i1 as usize;
                        key[a2] = i2 as usize;
                        if let Some(list) = self.grid.get(&key) {
                            for &ti in list {
                                if seen.insert(ti) {
                                    let t = self.tris[ti as usize];
                                    if ray_tri(p, d, self.verts[t[0] as usize], self.verts[t[1] as usize], self.verts[t[2] as usize]) {
                                        n += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if n % 2 == 1 {
                votes += 1;
            }
        }
        votes >= 2
    }

    pub fn sdf(&self, p: V3) -> f64 {
        let (_, d) = self.closest(p);
        if self.contains(p) { -d } else { d }
    }
}

fn ray_tri(o: V3, d: V3, a: V3, b: V3, c: V3) -> bool {
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let h = cross(d, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-14 {
        return false;
    }
    let f = 1.0 / det;
    let s = sub(o, a);
    let u = f * dot(s, h);
    if !(0.0..=1.0).contains(&u) {
        return false;
    }
    let q = cross(s, e1);
    let v = f * dot(d, q);
    if v < 0.0 || u + v > 1.0 {
        return false;
    }
    f * dot(e2, q) > 1e-12
}

/// Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5).
pub fn closest_on_tri(p: V3, a: V3, b: V3, c: V3) -> V3 {
    let ab = sub(b, a);
    let ac = sub(c, a);
    let ap = sub(p, a);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = sub(p, b);
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return add(a, scale(ab, d1 / (d1 - d3)));
    }
    let cp = sub(p, c);
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return add(a, scale(ac, d2 / (d2 - d6)));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return add(b, scale(sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let denom = 1.0 / (va + vb + vc);
    add(a, add(scale(ab, vb * denom), scale(ac, vc * denom)))
}

/// Loaded surface meshes with their surface patches, cached by (path, scale, offset, crease angle).
/// `crease` (deg) cuts STL / OBJ surfaces into patches (see [`patch`](super::patch)); CAD files have
/// their B-rep faces and ignore it.
pub fn load_surface(path: &str, sc: f64, offset: V3, crease: f64) -> Result<Arc<TriSurface>, String> {
    static CACHE: OnceLock<KeyedOnce<Arc<TriSurface>>> = OnceLock::new();
    let crease = if super::io::is_cad(path) { 0.0 } else { crease };
    let key = format!("{path}|{sc}|{offset:?}|{crease}");
    CACHE.get_or_init(|| KeyedOnce::new(32)).try_get(&key, || {
        let r = super::io::read_surface_patches(path, crease)?;
        let v: Vec<V3> = r.verts.into_iter().map(|p| add(scale(p, sc), offset)).collect();
        let patches = super::patch::describe(&v, &r.tris, &r.patch_of, &r.origin);
        let mut s = TriSurface::new(v, r.tris)?;
        s.face_of = r.patch_of;
        s.patches = patches;
        Ok(Arc::new(s))
    })
}

// ------------------------------------------------------------------ 3D CSG

/// Evaluable CSG solid (signed distance, negative inside).
pub struct Solid {
    items: Vec<(BoolOp, Prim3)>,
}

enum Prim3 {
    Box { c: V3, h: V3, r: [[f64; 3]; 3] },
    Sphere { c: V3, r: f64 },
    Cyl { a: V3, b: V3, r: f64 },
    Cone { a: V3, b: V3, ra: f64, rb: f64 },
    Torus { c: V3, r: [[f64; 3]; 3], big: f64, small: f64 },
    Ellipsoid { c: V3, s: V3 },
    Mesh(Arc<TriSurface>),
}

/// Frame whose Z axis is `z`.
pub fn frame_z(z: V3) -> [[f64; 3]; 3] {
    let z = unit(z);
    let h = if z[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let y = unit(cross(z, h));
    let x = cross(y, z);
    // rows = local axes expressed in world, so local = R * world
    [x, y, z]
}

impl Prim3 {
    fn sdf(&self, p: V3) -> f64 {
        match self {
            Prim3::Box { c, h, r } => {
                let q = mat_vec(*r, sub(p, *c));
                let d = [q[0].abs() - h[0], q[1].abs() - h[1], q[2].abs() - h[2]];
                let o = [d[0].max(0.0), d[1].max(0.0), d[2].max(0.0)];
                norm(o) + d[0].max(d[1]).max(d[2]).min(0.0)
            }
            Prim3::Sphere { c, r } => dist(p, *c) - r,
            Prim3::Cyl { a, b, r } => {
                let ba = sub(*b, *a);
                let pa = sub(p, *a);
                let baba = dot(ba, ba);
                let paba = dot(pa, ba);
                let x = norm(sub(scale(pa, baba), scale(ba, paba))) - r * baba;
                let y = (paba - baba * 0.5).abs() - baba * 0.5;
                let x2 = x * x;
                let y2 = y * y * baba;
                let d = if x.max(y) < 0.0 { -x2.min(y2) } else { (if x > 0.0 { x2 } else { 0.0 }) + (if y > 0.0 { y2 } else { 0.0 }) };
                d.signum() * d.abs().sqrt() / baba
            }
            Prim3::Cone { a, b, ra, rb } => {
                // capped cone (Inigo Quilez)
                let rba = rb - ra;
                let baba = dot(sub(*b, *a), sub(*b, *a));
                let papa = dot(sub(p, *a), sub(p, *a));
                let paba = dot(sub(p, *a), sub(*b, *a)) / baba;
                let x = (papa - paba * paba * baba).max(0.0).sqrt();
                let cax = (x - if paba < 0.5 { *ra } else { *rb }).max(0.0);
                let cay = (paba - 0.5).abs() - 0.5;
                let k = rba * rba + baba;
                let f = ((rba * (x - ra) + paba * baba) / k).clamp(0.0, 1.0);
                let cbx = x - ra - f * rba;
                let cby = paba - f;
                let s = if cbx < 0.0 && cay < 0.0 { -1.0 } else { 1.0 };
                s * (cax * cax + cay * cay * baba).min(cbx * cbx + cby * cby * baba).sqrt()
            }
            Prim3::Torus { c, r, big, small } => {
                let q = mat_vec(*r, sub(p, *c));
                let xy = (q[0] * q[0] + q[1] * q[1]).sqrt() - big;
                (xy * xy + q[2] * q[2]).sqrt() - small
            }
            Prim3::Ellipsoid { c, s } => {
                let q = sub(p, *c);
                let k0 = norm([q[0] / s[0], q[1] / s[1], q[2] / s[2]]);
                let k1 = norm([q[0] / (s[0] * s[0]), q[1] / (s[1] * s[1]), q[2] / (s[2] * s[2])]);
                if k1 < 1e-300 { -s[0].min(s[1]).min(s[2]) } else { k0 * (k0 - 1.0) / k1 }
            }
            Prim3::Mesh(m) => m.sdf(p),
        }
    }

    /// Number of smooth surface patches: faces of a box, side and caps of a cylinder or cone,
    /// the whole surface of the other primitives.
    fn n_patches(&self) -> usize {
        match self {
            Prim3::Box { .. } => 6,
            Prim3::Cyl { .. } | Prim3::Cone { .. } => 3,
            _ => 1,
        }
    }

    /// Implicit function (zero on the surface, positive outside) of patch `k`, extended beyond
    /// the edges of the patch (planes of box faces and caps, infinite cylinders and cones).
    fn patch(&self, k: usize, p: V3) -> f64 {
        match self {
            Prim3::Box { c, h, r } => {
                let q = mat_vec(*r, sub(p, *c));
                let ax = k / 2;
                if k % 2 == 0 { -q[ax] - h[ax] } else { q[ax] - h[ax] }
            }
            Prim3::Cyl { a, b, r } => {
                let l = dist(*a, *b);
                let ax = scale(sub(*b, *a), 1.0 / l);
                let pa = sub(p, *a);
                let t = dot(pa, ax);
                match k {
                    0 => norm(sub(pa, scale(ax, t))) - r,
                    1 => -t,
                    _ => t - l,
                }
            }
            Prim3::Cone { a, b, ra, rb } => {
                let l = dist(*a, *b);
                let ax = scale(sub(*b, *a), 1.0 / l);
                let pa = sub(p, *a);
                let t = dot(pa, ax);
                match k {
                    0 => {
                        let s = (rb - ra) / l;
                        (norm(sub(pa, scale(ax, t))) - (ra + s * t)) / (1.0 + s * s).sqrt()
                    }
                    1 => -t,
                    _ => t - l,
                }
            }
            _ => self.sdf(p),
        }
    }

    fn bbox(&self) -> Aabb {
        let mut b = Aabb::empty();
        match self {
            Prim3::Box { c, h, r } => {
                for sx in [-1.0, 1.0] {
                    for sy in [-1.0, 1.0] {
                        for sz in [-1.0, 1.0] {
                            b.add(add(*c, mat_t_vec(*r, [sx * h[0], sy * h[1], sz * h[2]])));
                        }
                    }
                }
            }
            Prim3::Sphere { c, r } => {
                b.add(sub(*c, [*r; 3]));
                b.add(add(*c, [*r; 3]));
            }
            Prim3::Cyl { a, b: bb, r } => {
                for p in [*a, *bb] {
                    b.add(sub(p, [*r; 3]));
                    b.add(add(p, [*r; 3]));
                }
            }
            Prim3::Cone { a, b: bb, ra, rb } => {
                let r = ra.max(*rb);
                for p in [*a, *bb] {
                    b.add(sub(p, [r; 3]));
                    b.add(add(p, [r; 3]));
                }
            }
            Prim3::Torus { c, big, small, .. } => {
                let r = big + small;
                b.add(sub(*c, [r; 3]));
                b.add(add(*c, [r; 3]));
            }
            Prim3::Ellipsoid { c, s } => {
                b.add(sub(*c, *s));
                b.add(add(*c, *s));
            }
            Prim3::Mesh(m) => b = m.bbox,
        }
        b
    }
}

impl Solid {
    pub fn new(features: &[Feature]) -> Result<Solid, String> {
        let mut items = vec![];
        for f in features {
            let p = match &f.shape {
                Shape::Box { center, size, rot } => Prim3::Box { c: *center, h: scale(*size, 0.5), r: transpose(rot_matrix(*rot)) },
                Shape::Sphere { center, r } => Prim3::Sphere { c: *center, r: *r },
                Shape::Cylinder { a, b, r } => Prim3::Cyl { a: *a, b: *b, r: *r },
                Shape::Cone { a, b, ra, rb } => Prim3::Cone { a: *a, b: *b, ra: *ra, rb: *rb },
                Shape::Torus { center, axis, major, minor } => Prim3::Torus { c: *center, r: frame_z(*axis), big: *major, small: *minor },
                Shape::Ellipsoid { center, semi } => Prim3::Ellipsoid { c: *center, s: *semi },
                Shape::SurfaceMesh { path, scale: sc, offset, crease } => Prim3::Mesh(load_surface(path, *sc, *offset, *crease)?),
                _ => continue,
            };
            items.push((f.op, p));
        }
        if items.is_empty() {
            return Err("the part has no solid primitive or surface mesh".into());
        }
        if items[0].0 != BoolOp::Union {
            return Err("the first feature of a part must be a Union (add material first)".into());
        }
        Ok(Solid { items })
    }

    pub fn sdf(&self, p: V3) -> f64 {
        let mut d = f64::INFINITY;
        for (op, prim) in &self.items {
            let s = prim.sdf(p);
            d = match op {
                BoolOp::Union => d.min(s),
                BoolOp::Subtract => d.max(-s),
                BoolOp::Intersect => d.max(s),
            };
        }
        d
    }

    pub fn grad(&self, p: V3, h: f64) -> V3 {
        let mut g = [0.0; 3];
        for k in 0..3 {
            let mut a = p;
            let mut b = p;
            a[k] += h;
            b[k] -= h;
            g[k] = (self.sdf(a) - self.sdf(b)) / (2.0 * h);
        }
        g
    }

    /// Projects p onto the zero level set (a few Newton steps along the gradient).
    pub fn project(&self, p: V3, h: f64) -> V3 {
        let mut x = p;
        for _ in 0..6 {
            let d = self.sdf(x);
            if d.abs() < 1e-9 * (1.0 + h) {
                break;
            }
            let g = self.grad(x, h * 1e-3);
            let gg = dot(g, g);
            if gg < 1e-20 {
                break;
            }
            x = sub(x, scale(g, d / gg));
        }
        x
    }

    pub fn bbox(&self) -> Aabb {
        let mut b = Aabb::empty();
        for (op, p) in &self.items {
            if *op == BoolOp::Union {
                b.merge(&p.bbox());
            }
        }
        // intersections can only shrink the box
        for (op, p) in &self.items {
            if *op == BoolOp::Intersect {
                let q = p.bbox();
                for k in 0..3 {
                    b.lo[k] = b.lo[k].max(q.lo[k]);
                    b.hi[k] = b.hi[k].min(q.hi[k]);
                }
            }
        }
        b
    }

    /// Number of smooth surface patches of all primitives (see `patches_at`).
    pub fn n_patches(&self) -> usize {
        self.items.iter().map(|(_, p)| p.n_patches()).sum()
    }

    fn patch_ref(&self, k: usize) -> (&Prim3, usize) {
        let mut k = k;
        for (_, p) in &self.items {
            if k < p.n_patches() {
                return (p, k);
            }
            k -= p.n_patches();
        }
        panic!("patch index out of range")
    }

    /// Implicit function of surface patch `k` (zero on the patch and on its smooth extension).
    pub fn patch_value(&self, k: usize, p: V3) -> f64 {
        let (prim, j) = self.patch_ref(k);
        prim.patch(j, p)
    }

    /// Unit normal of patch `k` at `p` (central differences with step `h`).
    pub fn patch_normal(&self, k: usize, p: V3, h: f64) -> V3 {
        let mut g = [0.0; 3];
        for i in 0..3 {
            let mut a = p;
            let mut b = p;
            a[i] += h;
            b[i] -= h;
            g[i] = (self.patch_value(k, a) - self.patch_value(k, b)) / (2.0 * h);
        }
        unit(g)
    }

    /// Surface patches through `p` (a point on the surface of a primitive within `tol`), sorted.
    /// A point on an edge or a corner of the solid lies on two or three patches.
    pub fn patches_at(&self, p: V3, tol: f64) -> Vec<u16> {
        let mut out = vec![];
        let mut base = 0;
        for (_, prim) in &self.items {
            let n = prim.n_patches();
            if prim.sdf(p).abs() <= tol {
                for j in 0..n {
                    if n == 1 || prim.patch(j, p).abs() <= tol {
                        out.push((base + j) as u16);
                    }
                }
            }
            base += n;
        }
        out
    }

    /// Point nearest to `p` on the intersection of the patches `ks` (a surface, a curve or a
    /// point; Gauss–Newton with minimum-norm steps, `h` the length scale). Coincident patches
    /// count once. None if the patches do not meet near `p`.
    pub fn project_patches(&self, ks: &[u16], p: V3, h: f64) -> Option<V3> {
        if ks.is_empty() {
            return Some(p);
        }
        let step = 1e-7 * h;
        let tol = 1e-11 * h;
        let mut x = p;
        for _ in 0..40 {
            let f: Vec<f64> = ks.iter().map(|k| self.patch_value(*k as usize, x)).collect();
            if f.iter().all(|v| v.abs() <= tol) {
                return Some(x);
            }
            // independent constraints (Gram–Schmidt on the normals)
            let mut rows: Vec<(V3, f64)> = vec![];
            let mut basis: Vec<V3> = vec![];
            for (i, k) in ks.iter().enumerate() {
                let g = self.patch_normal(*k as usize, x, step);
                let mut o = g;
                for b in &basis {
                    o = sub(o, scale(*b, dot(o, *b)));
                }
                if norm(o) > 1e-6 && basis.len() < 3 {
                    basis.push(unit(o));
                    rows.push((g, f[i]));
                }
            }
            // x -= Gᵀ (G Gᵀ)⁻¹ f
            let m = rows.len();
            if m == 0 {
                return None;
            }
            let mut a = [[0.0; 4]; 3];
            for i in 0..m {
                for j in 0..m {
                    a[i][j] = dot(rows[i].0, rows[j].0);
                }
                a[i][3] = rows[i].1;
            }
            for c in 0..m {
                let piv = (c..m).max_by(|i, j| a[*i][c].abs().partial_cmp(&a[*j][c].abs()).unwrap()).unwrap();
                a.swap(c, piv);
                if a[c][c].abs() < 1e-14 {
                    return None;
                }
                for r in 0..m {
                    if r != c {
                        let fct = a[r][c] / a[c][c];
                        for j in c..4 {
                            a[r][j] -= fct * a[c][j];
                        }
                    }
                }
            }
            for i in 0..m {
                x = sub(x, scale(rows[i].0, a[i][3] / a[i][i]));
            }
            if dist(x, p) > 1e3 * h {
                return None;
            }
        }
        let ok = ks.iter().all(|k| self.patch_value(*k as usize, x).abs() <= 1e3 * tol);
        if ok { Some(x) } else { None }
    }

    /// If the solid is a single unrotated box, its extent (structured meshes fit it exactly).
    pub fn single_box(&self) -> Option<Aabb> {
        if self.items.len() != 1 {
            return None;
        }
        match &self.items[0].1 {
            Prim3::Box { c, h, r } if (0..3).all(|i| (r[i][i] - 1.0).abs() < 1e-12) => Some(Aabb { lo: sub(*c, *h), hi: add(*c, *h) }),
            _ => None,
        }
    }
}

pub fn transpose(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]]
}

// ------------------------------------------------------------------ 2D CSG (part plane)

pub type V2 = [f64; 2];

pub struct Region {
    items: Vec<(BoolOp, Prim2)>,
}

enum Prim2 {
    Rect { c: V2, h: V2, cs: (f64, f64) },
    Circle { c: V2, r: f64 },
    Ellipse { c: V2, s: V2, cs: (f64, f64) },
    Polygon(Vec<V2>),
}

fn seg_dist2(p: V2, a: V2, b: V2) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ap = [p[0] - a[0], p[1] - a[1]];
    let l2 = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if l2 > 0.0 { ((ap[0] * ab[0] + ap[1] * ab[1]) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let d = [ap[0] - t * ab[0], ap[1] - t * ab[1]];
    d[0] * d[0] + d[1] * d[1]
}

impl Prim2 {
    fn sdf(&self, p: V2) -> f64 {
        match self {
            Prim2::Rect { c, h, cs } => {
                let x = p[0] - c[0];
                let y = p[1] - c[1];
                let q = [cs.1 * x + cs.0 * y, -cs.0 * x + cs.1 * y];
                let d = [q[0].abs() - h[0], q[1].abs() - h[1]];
                (d[0].max(0.0).powi(2) + d[1].max(0.0).powi(2)).sqrt() + d[0].max(d[1]).min(0.0)
            }
            Prim2::Circle { c, r } => ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt() - r,
            Prim2::Ellipse { c, s, cs } => {
                let x = p[0] - c[0];
                let y = p[1] - c[1];
                let q = [cs.1 * x + cs.0 * y, -cs.0 * x + cs.1 * y];
                let k0 = ((q[0] / s[0]).powi(2) + (q[1] / s[1]).powi(2)).sqrt();
                let k1 = ((q[0] / (s[0] * s[0])).powi(2) + (q[1] / (s[1] * s[1])).powi(2)).sqrt();
                if k1 < 1e-300 { -s[0].min(s[1]) } else { k0 * (k0 - 1.0) / k1 }
            }
            Prim2::Polygon(v) => {
                let n = v.len();
                let mut d = f64::INFINITY;
                let mut inside = false;
                for i in 0..n {
                    let a = v[i];
                    let b = v[(i + 1) % n];
                    d = d.min(seg_dist2(p, a, b));
                    if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
                        inside = !inside;
                    }
                }
                if inside { -d.sqrt() } else { d.sqrt() }
            }
        }
    }
    /// Number of smooth outline pieces: sides of a rectangle or polygon, the whole circle or ellipse.
    fn n_patches(&self) -> usize {
        match self {
            Prim2::Rect { .. } => 4,
            Prim2::Polygon(v) => v.len(),
            _ => 1,
        }
    }

    /// Implicit function of outline piece `k` (zero on it and on its extension: the line of a
    /// side, the whole circle).
    fn patch(&self, k: usize, p: V2) -> f64 {
        match self {
            Prim2::Rect { c, h, cs } => {
                let x = p[0] - c[0];
                let y = p[1] - c[1];
                let q = [cs.1 * x + cs.0 * y, -cs.0 * x + cs.1 * y];
                let ax = k / 2;
                if k % 2 == 0 { -q[ax] - h[ax] } else { q[ax] - h[ax] }
            }
            Prim2::Polygon(v) => {
                let (a, b) = (v[k], v[(k + 1) % v.len()]);
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l = (dx * dx + dy * dy).sqrt().max(1e-300);
                (dx * (p[1] - a[1]) - dy * (p[0] - a[0])) / l
            }
            _ => self.sdf(p),
        }
    }

    fn bbox(&self) -> (V2, V2) {
        match self {
            Prim2::Rect { c, h, .. } => {
                let r = (h[0] * h[0] + h[1] * h[1]).sqrt();
                ([c[0] - r, c[1] - r], [c[0] + r, c[1] + r])
            }
            Prim2::Circle { c, r } => ([c[0] - r, c[1] - r], [c[0] + r, c[1] + r]),
            Prim2::Ellipse { c, s, .. } => {
                let r = s[0].max(s[1]);
                ([c[0] - r, c[1] - r], [c[0] + r, c[1] + r])
            }
            Prim2::Polygon(v) => {
                let mut lo = [f64::INFINITY; 2];
                let mut hi = [f64::NEG_INFINITY; 2];
                for p in v {
                    for k in 0..2 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                (lo, hi)
            }
        }
    }
}

impl Region {
    pub fn new(features: &[Feature]) -> Result<Region, String> {
        let mut items = vec![];
        for f in features {
            let p = match &f.shape {
                Shape::Rect { center, size, angle } => Prim2::Rect { c: *center, h: [size[0] * 0.5, size[1] * 0.5], cs: angle.to_radians().sin_cos() },
                Shape::Circle { center, r } => Prim2::Circle { c: *center, r: *r },
                Shape::Ellipse { center, semi, angle } => Prim2::Ellipse { c: *center, s: *semi, cs: angle.to_radians().sin_cos() },
                Shape::Polygon { pts } => {
                    if pts.len() < 3 {
                        return Err("a polygon needs at least 3 points".into());
                    }
                    Prim2::Polygon(pts.clone())
                }
                _ => continue,
            };
            items.push((f.op, p));
        }
        if items.is_empty() {
            return Err("the shell has no planar shape (rectangle, circle, ellipse, polygon)".into());
        }
        if items[0].0 != BoolOp::Union {
            return Err("the first feature of a part must be a Union (add material first)".into());
        }
        Ok(Region { items })
    }
    pub fn sdf(&self, p: V2) -> f64 {
        let mut d = f64::INFINITY;
        for (op, prim) in &self.items {
            let s = prim.sdf(p);
            d = match op {
                BoolOp::Union => d.min(s),
                BoolOp::Subtract => d.max(-s),
                BoolOp::Intersect => d.max(s),
            };
        }
        d
    }
    pub fn project(&self, p: V2, h: f64) -> V2 {
        let mut x = p;
        let e = h * 1e-3;
        for _ in 0..6 {
            let d = self.sdf(x);
            if d.abs() < 1e-10 * (1.0 + h) {
                break;
            }
            let g = [(self.sdf([x[0] + e, x[1]]) - self.sdf([x[0] - e, x[1]])) / (2.0 * e), (self.sdf([x[0], x[1] + e]) - self.sdf([x[0], x[1] - e])) / (2.0 * e)];
            let gg = g[0] * g[0] + g[1] * g[1];
            if gg < 1e-20 {
                break;
            }
            x = [x[0] - g[0] * d / gg, x[1] - g[1] * d / gg];
        }
        x
    }
    pub fn bbox(&self) -> (V2, V2) {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        for (op, p) in &self.items {
            if *op == BoolOp::Union {
                let (a, b) = p.bbox();
                for k in 0..2 {
                    lo[k] = lo[k].min(a[k]);
                    hi[k] = hi[k].max(b[k]);
                }
            }
        }
        (lo, hi)
    }
    fn patch_ref(&self, k: usize) -> (&Prim2, usize) {
        let mut k = k;
        for (_, p) in &self.items {
            if k < p.n_patches() {
                return (p, k);
            }
            k -= p.n_patches();
        }
        panic!("outline piece index out of range")
    }

    /// Implicit function of outline piece `k` (sides, circles, ellipses of all primitives).
    pub fn patch_value(&self, k: usize, p: V2) -> f64 {
        let (prim, j) = self.patch_ref(k);
        prim.patch(j, p)
    }

    /// Unit normal of outline piece `k` at `p` (central differences with step `h`).
    pub fn patch_normal(&self, k: usize, p: V2, h: f64) -> V2 {
        let g = [
            (self.patch_value(k, [p[0] + h, p[1]]) - self.patch_value(k, [p[0] - h, p[1]])) / (2.0 * h),
            (self.patch_value(k, [p[0], p[1] + h]) - self.patch_value(k, [p[0], p[1] - h])) / (2.0 * h),
        ];
        let n = (g[0] * g[0] + g[1] * g[1]).sqrt();
        if n < 1e-300 { [1.0, 0.0] } else { [g[0] / n, g[1] / n] }
    }

    /// Outline pieces through `p` (a point on the outline of a primitive within `tol`), sorted. A
    /// corner of the region lies on two.
    pub fn patches_at(&self, p: V2, tol: f64) -> Vec<u16> {
        let mut out = vec![];
        let mut base = 0;
        for (_, prim) in &self.items {
            let n = prim.n_patches();
            if prim.sdf(p).abs() <= tol {
                for j in 0..n {
                    if n == 1 || prim.patch(j, p).abs() <= tol {
                        // a polygon side only between its end points
                        let on_seg = match prim {
                            Prim2::Polygon(v) => seg_dist2(p, v[j], v[(j + 1) % v.len()]).sqrt() <= tol,
                            _ => true,
                        };
                        if on_seg {
                            out.push((base + j) as u16);
                        }
                    }
                }
            }
            base += n;
        }
        out
    }

    /// Point nearest to `p` on the outline pieces `ks` (one piece: its curve; two: their
    /// intersection, a corner); Gauss–Newton, `h` the length scale. None if they do not meet near
    /// `p`.
    pub fn project_patches(&self, ks: &[u16], p: V2, h: f64) -> Option<V2> {
        if ks.is_empty() {
            return Some(p);
        }
        let step = 1e-7 * h;
        let tol = 1e-11 * h;
        let mut x = p;
        for _ in 0..40 {
            let f: Vec<f64> = ks.iter().map(|k| self.patch_value(*k as usize, x)).collect();
            if f.iter().all(|v| v.abs() <= tol) {
                return Some(x);
            }
            // independent constraints (at most two in the plane)
            let mut rows: Vec<(V2, f64)> = vec![];
            for (i, k) in ks.iter().enumerate() {
                let g = self.patch_normal(*k as usize, x, step);
                if rows.is_empty() || (rows.len() == 1 && (rows[0].0[0] * g[1] - rows[0].0[1] * g[0]).abs() > 1e-6) {
                    rows.push((g, f[i]));
                }
            }
            x = if rows.len() == 1 {
                [x[0] - rows[0].0[0] * rows[0].1, x[1] - rows[0].0[1] * rows[0].1]
            } else {
                // solve [g0; g1] dx = -f
                let (a, b) = (rows[0].0, rows[1].0);
                let det = a[0] * b[1] - a[1] * b[0];
                let dx = (-rows[0].1 * b[1] + rows[1].1 * a[1]) / det;
                let dy = (-a[0] * rows[1].1 + b[0] * rows[0].1) / det;
                [x[0] + dx, x[1] + dy]
            };
            if ((x[0] - p[0]).powi(2) + (x[1] - p[1]).powi(2)).sqrt() > 1e3 * h {
                return None;
            }
        }
        let ok = ks.iter().all(|k| self.patch_value(*k as usize, x).abs() <= 1e3 * tol);
        if ok { Some(x) } else { None }
    }

    pub fn single_rect(&self) -> Option<(V2, V2)> {
        if self.items.len() != 1 {
            return None;
        }
        match &self.items[0].1 {
            Prim2::Rect { c, h, cs } if cs.0.abs() < 1e-12 => Some(([c[0] - h[0], c[1] - h[1]], [c[0] + h[0], c[1] + h[1]])),
            _ => None,
        }
    }
}
