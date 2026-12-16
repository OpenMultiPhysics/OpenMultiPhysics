//! Point probes, line probes and clip planes on 3D fields.
//!
//! * [`probe_point`] / [`probe_line`] sample a field at arbitrary points (barycentric interpolation
//!   on tetrahedral meshes, trilinear on grids); samples outside the domain are `None`.
//! * [`line_integral_exact`] intersects the line with every tetrahedron and integrates the piecewise
//!   linear field exactly along it (no sampling error for P1 fields).
//! * [`plane_section`] cuts a tet mesh by a plane into triangles with interpolated values (a clip
//!   plane for rendering, or the integral of a flux through the plane); [`clip_field`] keeps the part
//!   of the volume on one side of a plane.
//! * [`plane_samples`] samples any domain on a regular rectangle (slice images).

use super::clip::clip_tet_halfspace;
use super::{BaryMap, Sample3, TetLocator, TetMesh, V3, add, cross, dot, norm, scale, signed_volume, sub};
use std::collections::HashMap;

/// Value of `f` at `p` (None outside the domain).
pub fn probe_point(s: &dyn Sample3, f: &[f64], p: V3) -> Option<f64> {
    s.sample(f, p)
}

/// Samples along a line.
#[derive(Clone, Debug)]
pub struct LineProbe {
    /// distance from the start point of every sample [m]
    pub s: Vec<f64>,
    pub points: Vec<V3>,
    pub values: Vec<Option<f64>>,
}

/// `n >= 2` equally spaced samples from `a` to `b` (inclusive).
pub fn probe_line(s: &dyn Sample3, f: &[f64], a: V3, b: V3, n: usize) -> LineProbe {
    let n = n.max(2);
    let len = norm(sub(b, a));
    let mut out = LineProbe { s: Vec::with_capacity(n), points: Vec::with_capacity(n), values: Vec::with_capacity(n) };
    for k in 0..n {
        let t = k as f64 / (n - 1) as f64;
        let p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
        out.s.push(t * len);
        out.points.push(p);
        out.values.push(s.sample(f, p));
    }
    out
}

impl LineProbe {
    /// (min, max, mean of the valid samples), None when no sample is inside.
    pub fn stats(&self) -> Option<(f64, f64, f64)> {
        let v: Vec<f64> = self.values.iter().flatten().copied().collect();
        if v.is_empty() {
            return None;
        }
        let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
        let mx = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        Some((mn, mx, v.iter().sum::<f64>() / v.len() as f64))
    }

    /// Trapezoid integral over the segments whose two end samples are inside.
    pub fn integral(&self) -> f64 {
        let mut s = 0.0;
        for k in 0..self.s.len().saturating_sub(1) {
            if let (Some(a), Some(b)) = (self.values[k], self.values[k + 1]) {
                s += 0.5 * (a + b) * (self.s[k + 1] - self.s[k]);
            }
        }
        s
    }
}

/// Exact line integral of a P1 field.
#[derive(Clone, Debug)]
pub struct LineIntegral {
    /// `int f ds` along the part of the line inside the mesh
    pub integral: f64,
    /// length of the part inside the mesh [m]
    pub length_inside: f64,
    /// `(distance from a, value)` at every crossing of an element face, in order
    pub breakpoints: Vec<(f64, f64)>,
}

/// Integrates the nodal P1 field `f` exactly along the segment `a`-`b` through the mesh.
pub fn line_integral_exact(loc: &TetLocator, f: &[f64], a: V3, b: V3) -> LineIntegral {
    let mesh = loc.mesh;
    let len = norm(sub(b, a));
    let mut lo = a;
    let mut hi = a;
    for k in 0..3 {
        lo[k] = a[k].min(b[k]);
        hi[k] = a[k].max(b[k]);
    }
    let mut cand: Vec<u32> = Vec::new();
    loc.bvh().query_box(lo, hi, loc.boxes(), &mut cand);
    // (t0, t1, f0, f1) per tet
    let mut segs: Vec<(f64, f64, f64, f64)> = Vec::new();
    for &e in &cand {
        let bm = loc.bary_map(e as usize);
        if bm.degenerate {
            continue;
        }
        let la = bm.eval(a);
        let lb = bm.eval(b);
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        let mut ok = true;
        for k in 0..4 {
            let d = lb[k] - la[k];
            // la + t d >= 0
            if d.abs() < 1e-300 {
                if la[k] < -1e-12 {
                    ok = false;
                    break;
                }
            } else {
                let t = -la[k] / d;
                if d > 0.0 {
                    t0 = t0.max(t);
                } else {
                    t1 = t1.min(t);
                }
            }
        }
        if !ok || t1 - t0 <= 1e-14 {
            continue;
        }
        let t = mesh.tets[e as usize];
        let fv = [f[t[0] as usize], f[t[1] as usize], f[t[2] as usize], f[t[3] as usize]];
        let at = |tt: f64| -> f64 { (0..4).map(|k| (la[k] + tt * (lb[k] - la[k])) * fv[k]).sum() };
        segs.push((t0, t1, at(t0), at(t1)));
    }
    segs.sort_by(|p, q| p.0.partial_cmp(&q.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut integral = 0.0;
    let mut inside = 0.0;
    let mut covered = 0.0f64;
    let mut bp: Vec<(f64, f64)> = Vec::new();
    for (t0, t1, f0, f1) in segs {
        if t1 <= covered + 1e-14 {
            continue;
        }
        let (s0, v0) = if t0 < covered {
            let r = (covered - t0) / (t1 - t0);
            (covered, f0 + (f1 - f0) * r)
        } else {
            (t0, f0)
        };
        integral += (t1 - s0) * 0.5 * (v0 + f1) * len;
        inside += (t1 - s0) * len;
        if bp.last().map_or(true, |l| (l.0 - s0 * len).abs() > 1e-12 * len.max(1e-300)) {
            bp.push((s0 * len, v0));
        }
        bp.push((t1 * len, f1));
        covered = t1;
    }
    LineIntegral { integral, length_inside: inside, breakpoints: bp }
}

// ---------------------------------------------------------------------------------------- clip planes

/// Triangles of the intersection of a tet mesh with a plane, with the interpolated field values.
#[derive(Clone, Debug, Default)]
pub struct PlaneSection {
    pub tris: Vec<[V3; 3]>,
    pub values: Vec<[f64; 3]>,
    /// parent tetrahedron of every triangle
    pub elem: Vec<u32>,
}

impl PlaneSection {
    pub fn area(&self) -> f64 {
        self.tris.iter().map(|t| 0.5 * norm(cross(sub(t[1], t[0]), sub(t[2], t[0])))).sum()
    }

    /// `int f dA` over the section (exact for P1 fields).
    pub fn integral(&self) -> f64 {
        self.tris
            .iter()
            .zip(&self.values)
            .map(|(t, v)| 0.5 * norm(cross(sub(t[1], t[0]), sub(t[2], t[0]))) * (v[0] + v[1] + v[2]) / 3.0)
            .sum()
    }
}

/// Cuts `mesh` by the plane through `origin` with normal `normal`.
pub fn plane_section(mesh: &TetMesh, f: &[f64], origin: V3, normal: V3) -> PlaneSection {
    let ln = norm(normal);
    let n = scale(normal, 1.0 / ln.max(1e-300));
    let mut out = PlaneSection::default();
    for e in 0..mesh.tets.len() {
        let p = mesh.tet_points(e);
        let t = mesh.tets[e];
        let fv = [f[t[0] as usize], f[t[1] as usize], f[t[2] as usize], f[t[3] as usize]];
        let d: Vec<f64> = p.iter().map(|x| dot(n, sub(*x, origin))).collect();
        let pos: Vec<usize> = (0..4).filter(|&i| d[i] > 0.0).collect();
        let neg: Vec<usize> = (0..4).filter(|&i| d[i] < 0.0).collect();
        let zero: Vec<usize> = (0..4).filter(|&i| d[i] == 0.0).collect();
        if (pos.is_empty() && zero.len() < 3) || (neg.is_empty() && zero.len() < 3) {
            continue;
        }
        let cut = |i: usize, j: usize| -> (V3, f64) {
            let tt = d[i] / (d[i] - d[j]);
            (
                [
                    p[i][0] + (p[j][0] - p[i][0]) * tt,
                    p[i][1] + (p[j][1] - p[i][1]) * tt,
                    p[i][2] + (p[j][2] - p[i][2]) * tt,
                ],
                fv[i] + (fv[j] - fv[i]) * tt,
            )
        };
        let mut pts: Vec<(V3, f64)> = zero.iter().map(|&i| (p[i], fv[i])).collect();
        if pos.len() == 2 && neg.len() == 2 {
            pts.push(cut(pos[0], neg[0]));
            pts.push(cut(pos[0], neg[1]));
            pts.push(cut(pos[1], neg[1]));
            pts.push(cut(pos[1], neg[0]));
        } else {
            for &i in &pos {
                for &j in &neg {
                    pts.push(cut(i, j));
                }
            }
        }
        if pts.len() == 3 {
            out.tris.push([pts[0].0, pts[1].0, pts[2].0]);
            out.values.push([pts[0].1, pts[1].1, pts[2].1]);
            out.elem.push(e as u32);
        } else if pts.len() == 4 {
            out.tris.push([pts[0].0, pts[1].0, pts[2].0]);
            out.values.push([pts[0].1, pts[1].1, pts[2].1]);
            out.elem.push(e as u32);
            out.tris.push([pts[0].0, pts[2].0, pts[3].0]);
            out.values.push([pts[0].1, pts[2].1, pts[3].1]);
            out.elem.push(e as u32);
        }
    }
    out
}

/// Part of a tet mesh on one side of a plane: tetrahedra with the field values at their corners.
#[derive(Clone, Debug, Default)]
pub struct ClippedField {
    pub tets: Vec<[V3; 4]>,
    pub values: Vec<[f64; 4]>,
    pub parent: Vec<u32>,
}

impl ClippedField {
    pub fn volume(&self) -> f64 {
        self.tets.iter().map(|t| signed_volume(t[0], t[1], t[2], t[3]).abs()).sum()
    }

    /// `int f dV` over the clipped volume (exact for P1 fields).
    pub fn integral(&self) -> f64 {
        self.tets
            .iter()
            .zip(&self.values)
            .map(|(t, v)| signed_volume(t[0], t[1], t[2], t[3]).abs() * 0.25 * (v[0] + v[1] + v[2] + v[3]))
            .sum()
    }

    /// Welds the corner points into a conforming mesh with a nodal field.
    pub fn weld(&self, tol: f64) -> (TetMesh, Vec<f64>) {
        let mut map: HashMap<[i64; 3], u32> = HashMap::new();
        let mut nodes: Vec<V3> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();
        let mut tets: Vec<[u32; 4]> = Vec::new();
        for (t, v) in self.tets.iter().zip(&self.values) {
            let mut ids = [0u32; 4];
            for k in 0..4 {
                let key =
                    [(t[k][0] / tol).round() as i64, (t[k][1] / tol).round() as i64, (t[k][2] / tol).round() as i64];
                let id = *map.entry(key).or_insert_with(|| {
                    nodes.push(t[k]);
                    vals.push(v[k]);
                    (nodes.len() - 1) as u32
                });
                ids[k] = id;
            }
            tets.push(ids);
        }
        (TetMesh::new(nodes, tets).expect("welded indices are valid"), vals)
    }
}

/// Keeps the part of the mesh with `dot(normal, x - origin) >= 0` (`keep_positive`) or `<= 0`.
pub fn clip_field(mesh: &TetMesh, f: &[f64], origin: V3, normal: V3, keep_positive: bool) -> ClippedField {
    let ln = norm(normal);
    let mut n = scale(normal, 1.0 / ln.max(1e-300));
    if !keep_positive {
        n = scale(n, -1.0);
    }
    let (lo, hi) = mesh.bbox();
    let eps = 1e-14 * norm(sub(hi, lo));
    let mut out = ClippedField::default();
    let mut tmp: Vec<[V3; 4]> = Vec::new();
    for e in 0..mesh.tets.len() {
        let p = mesh.tet_points(e);
        tmp.clear();
        clip_tet_halfspace(&p, n, origin, eps, &mut tmp);
        if tmp.is_empty() {
            continue;
        }
        let bm = BaryMap::new(&p);
        let t = mesh.tets[e];
        let fv = [f[t[0] as usize], f[t[1] as usize], f[t[2] as usize], f[t[3] as usize]];
        for q in &tmp {
            let mut v = [0.0; 4];
            for k in 0..4 {
                let l = bm.eval(q[k]);
                v[k] = l[0] * fv[0] + l[1] * fv[1] + l[2] * fv[2] + l[3] * fv[3];
            }
            out.tets.push(*q);
            out.values.push(v);
            out.parent.push(e as u32);
        }
    }
    out
}

/// Samples `f` on the rectangle `origin + u * i/(nu-1) + v * j/(nv-1)` (row-major, `u` fastest).
pub fn plane_samples(s: &dyn Sample3, f: &[f64], origin: V3, u: V3, v: V3, nu: usize, nv: usize) -> Vec<Option<f64>> {
    let nu = nu.max(2);
    let nv = nv.max(2);
    let mut out = Vec::with_capacity(nu * nv);
    for j in 0..nv {
        for i in 0..nu {
            let a = i as f64 / (nu - 1) as f64;
            let b = j as f64 / (nv - 1) as f64;
            let p = add(origin, add(scale(u, a), scale(v, b)));
            out.push(s.sample(f, p));
        }
    }
    out
}
