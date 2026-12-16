//! Line meshing: lines, arcs, polylines, helices and point files are discretized into
//! segments of length ≤ `size`. With `min_size < size` the segments grow geometrically
//! (ratio `growth`) from both ends of every curve towards its middle. Curves that meet at an
//! end point or at a corner point of a polyline share the node (a joint). Nodes (and mid nodes of 3-node elements) on arcs and
//! helices lie exactly on the curve.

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
    segs.extend(std::iter::repeat_n(rest / nm as f64, nm));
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

/// Point at the fraction `t` of the length of an arc or helix (constant speed: the angle is
/// proportional to the length), exactly on the curve.
fn curve_at(s: &Shape, t: f64) -> Option<V3> {
    match s {
        Shape::Arc { center, start, axis, angle } => {
            let ax = unit(*axis);
            let r0 = sub(*start, *center);
            let (sn, c) = (angle.to_radians() * t).sin_cos();
            Some(add(*center, add(add(scale(r0, c), scale(cross(ax, r0), sn)), scale(ax, dot(ax, r0) * (1.0 - c)))))
        }
        Shape::Helix { center, axis, radius, pitch, turns } => {
            let fr = geom::frame_z(*axis);
            let th = std::f64::consts::TAU * turns * t;
            Some(add(
                *center,
                geom::mat_t_vec(fr, [radius * th.cos(), radius * th.sin(), pitch * th / std::f64::consts::TAU]),
            ))
        }
        _ => None,
    }
}

pub fn mesh(part: &FePart, p: &MeshParams) -> Result<Mesh, String> {
    let mut nodes: Vec<V3> = vec![];
    let mut elems: Vec<Vec<u32>> = vec![];
    // elements on an arc or helix: (feature, parameters of the end nodes), for quadratic mid nodes
    let mut on_curve: Vec<Option<(usize, f64, f64)>> = vec![];
    for (fi, f) in part.features.iter().enumerate() {
        let Some(pts) = curve_points(&f.shape)? else { continue };
        let len: f64 = pts.windows(2).map(|w| dist(w[0], w[1])).sum();
        if len <= 0.0 {
            continue;
        }
        let ts = spacing(len, p);
        // arcs and helices: nodes exactly on the curve
        let analytic = curve_at(&f.shape, 0.0).is_some();
        let mut xs: Vec<V3> =
            if analytic { ts.iter().filter_map(|t| curve_at(&f.shape, *t)).collect() } else { sample(&pts, &ts) };
        // a straight polyline with sharp corners keeps its corner points; they are joints, which share their node
        // with the other curves that pass through them (as the end points of every curve do)
        let mut corners: Vec<usize> = vec![];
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
                corners.push(xs.len() - 1);
            }
        }
        let tol = 1e-9 * (1.0 + len);
        let mut prev: Option<u32> = None;
        let last = xs.len() - 1;
        for (k, x) in xs.into_iter().enumerate() {
            let shared = if k == 0 || k == last || corners.contains(&k) {
                nodes.iter().position(|q| dist(*q, x) <= tol)
            } else {
                None
            };
            let id = match shared {
                Some(i) => i as u32,
                None => {
                    nodes.push(x);
                    (nodes.len() - 1) as u32
                }
            };
            if let Some(a) = prev
                && a != id
            {
                elems.push(vec![a, id]);
                on_curve.push(analytic.then(|| (fi, ts[k - 1], ts[k])));
            }
            prev = Some(id);
        }
    }
    if elems.is_empty() {
        return Err("the line part has no curve (line, arc, polyline, helix, points file)".into());
    }
    let mut m = Mesh { nodes, elems, shape: ElemShape::Seg2, ..Default::default() };
    m.to_quadratic(p.shape, &|_| None);
    // mid nodes of elements on an arc or helix on the curve (at the middle parameter)
    if m.shape == ElemShape::Seg3 {
        for (e, c) in m.elems.iter().zip(&on_curve) {
            if let Some((fi, ta, tb)) = c
                && let Some(x) = curve_at(&part.features[*fi].shape, 0.5 * (ta + tb))
            {
                m.nodes[e[2] as usize] = x;
            }
        }
    }
    m.finalize();
    Ok(m)
}
