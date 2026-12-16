//! Swept meshing: a quadrilateral (or triangle) surface mesh is swept along a path into a hexahedral
//! (or, from triangles, tetrahedral) mesh with a prescribed number of layers.
//!
//! * [`SweepPath::Line`]: translation by a vector.
//! * [`SweepPath::Revolve`]: rotation about an axis (Rodrigues' formula); for a section at the
//!   distance `r` from the axis the straight-sided cells have the exact volume
//!   `½ (r_out² − r_in²) sin(Δθ) h` each, which tends to Pappus' `A · r_c · Δθ` as the layers are refined.
//! * [`SweepPath::Polyline`]: along a polyline; the section keeps its orientation relative to the
//!   path by a rotation-minimizing frame (successive minimal rotations from tangent to tangent;
//!   the tangent varies linearly between the vertex tangents, the mean of the adjacent segment
//!   directions, so a bend is spread over the segment).
//! * [`sweep_between`]: between a source mesh and the matching positions of its nodes on a target
//!   surface (linear interpolation per node, so the swept cells are the straight-sided cells between
//!   the two faces).
//!
//! The layers can be graded by a ratio `g`: layer `i` has the share `g^i / Σ g^j` of the path.
//! Quadrilateral cells become `Hex8`, triangles become three `Tet4` per prism (split by the
//! numbers of the base nodes, so the swept mesh is conforming). Every cell is positively oriented
//! whichever way the path leaves the section; regions are inherited from the base elements. The nodes are
//! numbered level by level: node `k * nb + i` is base node `i` at the layer boundary `k` (`nb` base nodes).

use super::geom::{V3, add, cross, dist, dot, norm, scale, sub, unit};
use super::{ElemShape, Mesh, tet_volume};
use serde::{Deserialize, Serialize};

/// Path of a sweep.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum SweepPath {
    /// Translation by `dir` [m].
    Line { dir: V3 },
    /// Rotation by `angle_deg` about the axis through `point` with direction `axis`.
    Revolve { point: V3, axis: V3, angle_deg: f64 },
    /// Path through the points (at least two); the section moves from the first point.
    Polyline { pts: Vec<V3> },
}

/// Fractions `s_0 = 0 < s_1 < … < s_n = 1` of the path at the layer boundaries (ratio `grading` between successive layers).
pub fn layer_fractions(layers: usize, grading: f64) -> Vec<f64> {
    let g = if grading > 0.0 { grading } else { 1.0 };
    let w: Vec<f64> = (0..layers).map(|i| g.powi(i as i32)).collect();
    let tot: f64 = w.iter().sum();
    let mut s = vec![0.0];
    let mut acc = 0.0;
    for x in w {
        acc += x / tot;
        s.push(acc);
    }
    if let Some(l) = s.last_mut() {
        *l = 1.0;
    }
    s
}

/// Rotation of `v` by `angle` [rad] about the unit axis `k`.
fn rodrigues(v: V3, k: V3, angle: f64) -> V3 {
    let (s, c) = angle.sin_cos();
    add(add(scale(v, c), scale(cross(k, v), s)), scale(k, dot(k, v) * (1.0 - c)))
}

/// Matrix of the minimal rotation taking the unit vector `a` to the unit vector `b`.
fn min_rotation(a: V3, b: V3) -> [[f64; 3]; 3] {
    let v = cross(a, b);
    let c = dot(a, b);
    if c < -1.0 + 1e-12 {
        // half turn about any axis normal to a
        let ax = if a[0].abs() < 0.9 { unit(cross(a, [1.0, 0.0, 0.0])) } else { unit(cross(a, [0.0, 1.0, 0.0])) };
        let mut m = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] = 2.0 * ax[i] * ax[j] - if i == j { 1.0 } else { 0.0 };
            }
        }
        return m;
    }
    let k = 1.0 / (1.0 + c);
    [
        [c + k * v[0] * v[0], k * v[0] * v[1] - v[2], k * v[0] * v[2] + v[1]],
        [k * v[0] * v[1] + v[2], c + k * v[1] * v[1], k * v[1] * v[2] - v[0]],
        [k * v[0] * v[2] - v[1], k * v[1] * v[2] + v[0], c + k * v[2] * v[2]],
    ]
}

fn mat_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                m[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    m
}

fn mat_vec(a: [[f64; 3]; 3], v: V3) -> V3 {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// Point and tangent of a polyline at the arc length `s` (tangent: linear between the vertex tangents).
fn path_at(pts: &[V3], cum: &[f64], vt: &[V3], s: f64) -> (V3, V3) {
    let total = *cum.last().unwrap();
    let s = s.clamp(0.0, total);
    let mut k = 1;
    while k < cum.len() - 1 && cum[k] < s {
        k += 1;
    }
    let (s0, s1) = (cum[k - 1], cum[k]);
    let u = if s1 > s0 { (s - s0) / (s1 - s0) } else { 0.0 };
    let p = add(pts[k - 1], scale(sub(pts[k], pts[k - 1]), u));
    let t = unit(add(scale(vt[k - 1], 1.0 - u), scale(vt[k], u)));
    (p, t)
}

/// Positions of the nodes of `base` at every layer boundary of the path (`levels[k][i]`).
fn level_positions(nodes: &[V3], path: &SweepPath, frac: &[f64]) -> Result<Vec<Vec<V3>>, String> {
    let mut levels: Vec<Vec<V3>> = vec![];
    match path {
        SweepPath::Line { dir } => {
            if norm(*dir) <= 0.0 {
                return Err("sweep direction has zero length".into());
            }
            for s in frac {
                levels.push(nodes.iter().map(|p| add(*p, scale(*dir, *s))).collect());
            }
        }
        SweepPath::Revolve { point, axis, angle_deg } => {
            if norm(*axis) <= 0.0 || *angle_deg == 0.0 {
                return Err("revolve needs an axis and a nonzero angle".into());
            }
            let k = unit(*axis);
            for s in frac {
                let a = (angle_deg * s).to_radians();
                levels.push(nodes.iter().map(|p| add(*point, rodrigues(sub(*p, *point), k, a))).collect());
            }
        }
        SweepPath::Polyline { pts } => {
            if pts.len() < 2 {
                return Err("a polyline path needs at least two points".into());
            }
            let mut cum = vec![0.0];
            for w in pts.windows(2) {
                cum.push(cum.last().unwrap() + dist(w[0], w[1]));
            }
            let total = *cum.last().unwrap();
            if total <= 0.0 {
                return Err("polyline path has zero length".into());
            }
            // vertex tangents: mean of the adjacent segment directions
            let seg: Vec<V3> = pts.windows(2).map(|w| unit(sub(w[1], w[0]))).collect();
            let mut vt = vec![seg[0]];
            for i in 1..pts.len() - 1 {
                vt.push(unit(add(seg[i - 1], seg[i])));
            }
            vt.push(*seg.last().unwrap());
            let (p0, t0) = path_at(pts, &cum, &vt, 0.0);
            let mut rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let mut t_prev = t0;
            for s in frac {
                let (p, t) = path_at(pts, &cum, &vt, s * total);
                rot = mat_mul(min_rotation(t_prev, t), rot);
                t_prev = t;
                levels.push(nodes.iter().map(|x| add(p, mat_vec(rot, sub(*x, p0)))).collect());
            }
        }
    }
    Ok(levels)
}

/// Builds the swept mesh from the node positions of every level.
fn build(base: &Mesh, levels: &[Vec<V3>]) -> Result<Mesh, String> {
    let lin = base.shape;
    if lin != ElemShape::Quad4 && lin != ElemShape::Tri3 {
        return Err(format!("sweeping needs a Quad4 or Tri3 base mesh, not {:?}", lin));
    }
    let nb = base.nodes.len();
    let nl = levels.len() - 1;
    let mut nodes: Vec<V3> = Vec::with_capacity(nb * (nl + 1));
    for l in levels {
        nodes.extend_from_slice(l);
    }
    let id = |n: u32, k: usize| (k * nb) as u32 + n;
    let region: Vec<u32> =
        if base.elem_region.len() == base.elems.len() { base.elem_region.clone() } else { vec![0; base.elems.len()] };
    let mut elems: Vec<Vec<u32>> = vec![];
    let mut reg: Vec<u32> = vec![];
    for (ei, e) in base.elems.iter().enumerate() {
        for k in 0..nl {
            if lin == ElemShape::Quad4 {
                let mut c: Vec<u32> = vec![
                    id(e[0], k),
                    id(e[1], k),
                    id(e[2], k),
                    id(e[3], k),
                    id(e[0], k + 1),
                    id(e[1], k + 1),
                    id(e[2], k + 1),
                    id(e[3], k + 1),
                ];
                let q = |i: usize| nodes[c[i] as usize];
                let det = dot(sub(q(1), q(0)), cross(sub(q(3), q(0)), sub(q(4), q(0))));
                if det < 0.0 {
                    c = vec![c[0], c[3], c[2], c[1], c[4], c[7], c[6], c[5]];
                }
                elems.push(c);
                reg.push(region[ei]);
            } else {
                let mut order = [0usize, 1, 2];
                order.sort_by_key(|i| e[*i]);
                let (p, q, r) = (order[0], order[1], order[2]);
                let a = |i: usize| id(e[i], k);
                let b = |i: usize| id(e[i], k + 1);
                for mut c in [vec![a(p), a(q), a(r), b(r)], vec![a(p), a(q), b(q), b(r)], vec![a(p), b(p), b(q), b(r)]]
                {
                    let v = tet_volume(
                        nodes[c[0] as usize],
                        nodes[c[1] as usize],
                        nodes[c[2] as usize],
                        nodes[c[3] as usize],
                    );
                    if v < 0.0 {
                        c.swap(1, 2);
                    }
                    elems.push(c);
                    reg.push(region[ei]);
                }
            }
        }
    }
    let shape = if lin == ElemShape::Quad4 { ElemShape::Hex8 } else { ElemShape::Tet4 };
    let mut m = Mesh { nodes, elems, shape, elem_region: reg, ..Default::default() };
    // keep the level-major numbering (node `k * nb + i` is base node `i` on level `k`) when every base node
    // is used, which is the normal case; `compact` renumbers by first use
    let mut used = vec![false; nb];
    for e in &base.elems {
        for n in e {
            used[*n as usize] = true;
        }
    }
    if used.iter().any(|u| !*u) {
        m.compact();
    }
    m.finalize();
    Ok(m)
}

/// Sweeps the Quad4 / Tri3 mesh `base` along `path` in `layers` layers (graded by `grading`, 1 = uniform).
pub fn sweep(base: &Mesh, path: &SweepPath, layers: usize, grading: f64) -> Result<Mesh, String> {
    if layers == 0 {
        return Err("a sweep needs at least one layer".into());
    }
    let frac = layer_fractions(layers, grading);
    let levels = level_positions(&base.nodes, path, &frac)?;
    build(base, &levels)
}

/// Sweeps `source` towards `target`, the positions of its nodes on the target surface (one per node,
/// in node order): level `k` is `(1 − s_k) x + s_k x_target`.
pub fn sweep_between(source: &Mesh, target: &[V3], layers: usize, grading: f64) -> Result<Mesh, String> {
    if layers == 0 {
        return Err("a sweep needs at least one layer".into());
    }
    if target.len() != source.nodes.len() {
        return Err(format!(
            "the target has {} node positions, the source mesh {} nodes",
            target.len(),
            source.nodes.len()
        ));
    }
    let frac = layer_fractions(layers, grading);
    let levels: Vec<Vec<V3>> = frac
        .iter()
        .map(|s| source.nodes.iter().zip(target).map(|(a, b)| add(scale(*a, 1.0 - s), scale(*b, *s))).collect())
        .collect();
    build(source, &levels)
}
