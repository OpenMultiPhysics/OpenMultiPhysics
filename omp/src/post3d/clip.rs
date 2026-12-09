//! Clipping of tetrahedra: by a half-space (clip planes) and by another tetrahedron (supermesh
//! intersection volumes). The result is always a list of tetrahedra that exactly fill the clipped
//! convex polyhedron, so integrals of linear functions over it are exact.

use super::{cross, dot, norm, scale, signed_volume, sub, V3};

#[inline]
fn lerp_edge(a: V3, b: V3, da: f64, db: f64) -> V3 {
    // point of the edge a-b where the signed distance vanishes (da and db have opposite signs)
    let t = da / (da - db);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Splits a triangular prism with end triangles `a`, `b` (lateral edges `a[i]-b[i]`) into 3 tets.
fn prism(a: [V3; 3], b: [V3; 3], out: &mut Vec<[V3; 4]>) {
    out.push([a[0], a[1], a[2], b[0]]);
    out.push([a[1], a[2], b[0], b[1]]);
    out.push([a[2], b[0], b[1], b[2]]);
}

/// The part of tetrahedron `t` with `dot(n, x - p0) >= 0`, as tetrahedra appended to `out`.
/// `n` should be a unit vector so that `eps` is a length.
pub fn clip_tet_halfspace(t: &[V3; 4], n: V3, p0: V3, eps: f64, out: &mut Vec<[V3; 4]>) {
    let mut d = [0.0f64; 4];
    for i in 0..4 {
        d[i] = dot(n, sub(t[i], p0));
        if d[i].abs() < eps {
            d[i] = 0.0;
        }
    }
    let pos: Vec<usize> = (0..4).filter(|&i| d[i] >= 0.0).collect();
    let neg: Vec<usize> = (0..4).filter(|&i| d[i] < 0.0).collect();
    let cut = |i: usize, j: usize| lerp_edge(t[i], t[j], d[i], d[j]);
    match pos.len() {
        4 => out.push(*t),
        0 => {}
        1 => {
            let i = pos[0];
            out.push([t[i], cut(i, neg[0]), cut(i, neg[1]), cut(i, neg[2])]);
        }
        3 => {
            let l = neg[0];
            let (i, j, k) = (pos[0], pos[1], pos[2]);
            prism([t[i], t[j], t[k]], [cut(i, l), cut(j, l), cut(k, l)], out);
        }
        _ => {
            let (i, j) = (pos[0], pos[1]);
            let (k, l) = (neg[0], neg[1]);
            prism([t[i], cut(i, k), cut(i, l)], [t[j], cut(j, k), cut(j, l)], out);
        }
    }
}

/// Tetrahedra that fill `a ∩ b` (possibly empty). Pieces smaller than `1e-16` of the volume of `a`
/// are dropped.
pub fn intersect_tets(a: &[V3; 4], b: &[V3; 4]) -> Vec<[V3; 4]> {
    let va = signed_volume(a[0], a[1], a[2], a[3]).abs();
    if va <= 0.0 {
        return vec![];
    }
    let mut size = 0.0f64;
    for i in 1..4 {
        size = size.max(norm(sub(a[i], a[0])));
    }
    let eps = 1e-14 * size;
    let mut cur: Vec<[V3; 4]> = vec![*a];
    for m in 0..4 {
        // face of b opposite vertex m, with the normal pointing into b
        let q: Vec<V3> = (0..4).filter(|&i| i != m).map(|i| b[i]).collect();
        let mut nrm = cross(sub(q[1], q[0]), sub(q[2], q[0]));
        let len = norm(nrm);
        if len < 1e-300 {
            return vec![];
        }
        nrm = scale(nrm, 1.0 / len);
        if dot(nrm, sub(b[m], q[0])) < 0.0 {
            nrm = scale(nrm, -1.0);
        }
        let mut next: Vec<[V3; 4]> = Vec::with_capacity(cur.len() + 3);
        for t in &cur {
            clip_tet_halfspace(t, nrm, q[0], eps, &mut next);
        }
        cur = next;
        if cur.is_empty() {
            return cur;
        }
    }
    let tiny = 1e-16 * va;
    cur.retain(|t| signed_volume(t[0], t[1], t[2], t[3]).abs() > tiny);
    cur
}

/// Volume of the tetrahedra of a clip result.
pub fn pieces_volume(p: &[[V3; 4]]) -> f64 {
    p.iter().map(|t| signed_volume(t[0], t[1], t[2], t[3]).abs()).sum()
}
