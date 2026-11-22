//! Line meshing: lines, arcs, polylines, helices and point files are discretized into
//! segments of length ≤ `size`. With `min_size < size` the segments grow geometrically
//! (ratio `growth`) from both ends of every curve towards its middle. Consecutive curves
//! that share an end point share the node.

use super::geom::{self, V3, add, cross, dist, dot, scale, sub, unit};
use super::{ElemShape, FePart, Mesh, MeshParams, Shape};

/// Parameters t ∈ [0, 1] of the nodes along a curve of length `len`.
fn spacing(len: f64, p: &MeshParams) -> Vec<f64> {
    let h = p.size;
    let hmin = p.min_size.clamp(1e-9, h);
    let g = p.growth.max(1.0);
    if hmin >= 0.99 * h || g <= 1.0001 {
        let n = ((len / h).ceil() as usize).max(1);
        return (0..=n).map(|i| i as f64 / n as f64).collect();
    }
    // grow from both ends: lengths hmin, hmin g, ... capped at h
    let mut half = vec![];
    let mut s = 0.0;
    let mut l = hmin;
    while s + l < len * 0.5 {
        half.push(l);
        s += l;
        l = (l * g).min(h);
    }
    let rest = len - 2.0 * s;
    let nm = ((rest / h).ceil() as usize).max(1);
    let mut segs: Vec<f64> = half.clone();
    segs.extend(std::iter::repeat(rest / nm as f64).take(nm));
    segs.extend(half.iter().rev());
    let total: f64 = segs.iter().sum();
    let mut out = vec![0.0];
    let mut acc = 0.0;
    for x in segs {
        acc += x;
        out.push(acc / total);
    }
    out
}

fn sample(pts: &[V3], ts: &[f64]) -> Vec<V3> {
    // arc-length parametrized polyline
    let mut cum = vec![0.0];
    for w in pts.windows(2) {
        cum.push(cum.last().unwrap() + dist(w[0], w[1]));
    }
    let total = *cum.last().unwrap();
    ts.iter()
        .map(|t| {
            let s = t * total;
            let k = cum.iter().position(|c| *c >= s).unwrap_or(cum.len() - 1).max(1);
            let seg = (cum[k] - cum[k - 1]).max(1e-300);
            let f = ((s - cum[k - 1]) / seg).clamp(0.0, 1.0);
            add(pts[k - 1], scale(sub(pts[k], pts[k - 1]), f))
        })
        .collect()
}

/// Dense polyline approximating a curve.
fn curve_points(s: &Shape) -> Result<Option<Vec<V3>>, String> {
    Ok(Some(match s {
        Shape::Line { a, b } => vec![*a, *b],
        Shape::Polyline { pts } => {
            if pts.len() < 2 {
                return Err("a polyline needs at least two points".into());
            }
            pts.clone()
        }
        Shape::PointsFile { path, scale: sc, offset } => {
            if path.is_empty() {
                return Err("choose a points file (CSV x, y, z)".into());
            }
            super::io::read_points(path)?.into_iter().map(|p| add(scale(p, *sc), *offset)).collect()
        }
        Shape::Arc { center, start, axis, angle } => {
            let ax = unit(*axis);
            let r0 = sub(*start, *center);
            let n = ((angle.abs() / 2.0).ceil() as usize).max(8);
            (0..=n)
                .map(|i| {
                    let th = angle.to_radians() * i as f64 / n as f64;
                    // Rodrigues rotation of r0 about ax
                    let (s, c) = th.sin_cos();
                    let v = add(add(scale(r0, c), scale(cross(ax, r0), s)), scale(ax, dot(ax, r0) * (1.0 - c)));
                    add(*center, v)
                })
                .collect()
        }
        Shape::Helix { center, axis, radius, pitch, turns } => {
            let fr = geom::frame_z(*axis);
            let n = ((turns * 72.0).ceil() as usize).max(8);
            (0..=n)
                .map(|i| {
                    let th = std::f64::consts::TAU * turns * i as f64 / n as f64;
                    let local = [radius * th.cos(), radius * th.sin(), pitch * th / std::f64::consts::TAU];
                    add(*center, geom::mat_t_vec(fr, local))
                })
                .collect()
        }
        _ => return Ok(None),
    }))
}

pub fn mesh(part: &FePart, p: &MeshParams) -> Result<Mesh, String> {
    let mut nodes: Vec<V3> = vec![];
    let mut elems: Vec<Vec<u32>> = vec![];
    for f in &part.features {
        let Some(pts) = curve_points(&f.shape)? else { continue };
        let len: f64 = pts.windows(2).map(|w| dist(w[0], w[1])).sum();
        if len <= 0.0 {
            continue;
        }
        let ts = spacing(len, p);
        let mut xs = sample(&pts, &ts);
        // a straight polyline with sharp corners keeps its corner points
        if matches!(f.shape, Shape::Polyline { .. } | Shape::PointsFile { .. }) && pts.len() > 2 {
            xs = vec![];
            for w in pts.windows(2) {
                let l = dist(w[0], w[1]);
                let tt = spacing(l, p);
                let seg = sample(&[w[0], w[1]], &tt);
                for (k, x) in seg.into_iter().enumerate() {
                    if k == 0 && !xs.is_empty() {
                        continue;
                    }
                    xs.push(x);
                }
            }
        }
        let tol = 1e-9 * (1.0 + len);
        let mut prev: Option<u32> = None;
        let last = xs.len() - 1;
        for (k, x) in xs.into_iter().enumerate() {
            let shared = if k == 0 || k == last { nodes.iter().position(|q| dist(*q, x) <= tol) } else { None };
            let id = match shared {
                Some(i) => i as u32,
                None => {
                    nodes.push(x);
                    (nodes.len() - 1) as u32
                }
            };
            if let Some(a) = prev {
                if a != id {
                    elems.push(vec![a, id]);
                }
            }
            prev = Some(id);
        }
    }
    if elems.is_empty() {
        return Err("the line part has no curve (line, arc, polyline, helix, points file)".into());
    }
    let mut m = Mesh { nodes, elems, shape: ElemShape::Seg2, ..Default::default() };
    m.to_quadratic(p.shape, &|_| None);
    m.finalize();
    Ok(m)
}
