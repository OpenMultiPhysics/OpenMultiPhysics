//! Generic 2D geometry: a feature list of primitives, sketched profiles, boolean operations and
//! explicit meshes, shared by every 2D component (axisymmetric nozzle walls, cross sections, plates...).
//!
//! A [`Geom2D`] is an ordered list of [`Feature`]s, like the 3D FE part. Closed shapes build a
//! region: the first one starts it and each later one is added (union), subtracted (difference)
//! or intersected with it, in list order. Open shapes (open sketches and polylines) are named
//! curves: they take no part in the region and are read back by name with [`Geom2D::profile`].
//! All coordinates are model units (metres). The region is kept as a set of polygon rings filled
//! by the even-odd rule; the boolean operations work on sampled outlines.
//!
//! The unified geometry editor is `app/geom_editor.rs` (reusing the 2D canvas helpers in
//! `app/geom2d_editor.rs`). The value is stored as JSON text ([`Geom2D::to_json`]).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub type P = [f64; 2];
type Ring = Vec<P>;

/// One segment of a sketched profile; it starts at the end of the previous one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Seg {
    Line {
        to: P,
    },
    /// circular arc through `mid` ending at `to` (three point arc)
    Arc {
        mid: P,
        to: P,
    },
    Quad {
        c: P,
        to: P,
    },
    Cubic {
        c1: P,
        c2: P,
        to: P,
    },
    /// smooth spline (Catmull-Rom) through the points, ending at the last one
    Spline {
        through: Vec<P>,
    },
}

impl Seg {
    pub fn kind(&self) -> &'static str {
        match self {
            Seg::Line { .. } => "Line",
            Seg::Arc { .. } => "Arc",
            Seg::Quad { .. } => "Quadratic Bezier",
            Seg::Cubic { .. } => "Cubic Bezier",
            Seg::Spline { .. } => "Spline",
        }
    }
    /// end point of the segment
    pub fn end(&self) -> P {
        match self {
            Seg::Line { to } | Seg::Arc { to, .. } | Seg::Quad { to, .. } | Seg::Cubic { to, .. } => *to,
            Seg::Spline { through } => through.last().copied().unwrap_or([0.0, 0.0]),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Shape {
    Rect {
        center: P,
        size: [f64; 2],
        angle_deg: f64,
    },
    Circle {
        center: P,
        radius: f64,
    },
    Polygon {
        pts: Vec<P>,
    },
    /// `radius` is the circumradius, the first vertex is at `angle_deg`
    RegularPolygon {
        center: P,
        radius: f64,
        sides: usize,
        angle_deg: f64,
    },
    /// chain of segments from `start`; `closed` joins the end back to the start
    Sketch {
        start: P,
        segs: Vec<Seg>,
        closed: bool,
    },
    Polyline {
        pts: Vec<P>,
        closed: bool,
    },
    /// explicit triangle mesh; its boundary (edges used once) is the outline
    TriMesh {
        pts: Vec<P>,
        tris: Vec<[usize; 3]>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum BoolOp {
    #[default]
    Add,
    Subtract,
    Intersect,
}

impl BoolOp {
    pub const ALL: [BoolOp; 3] = [BoolOp::Add, BoolOp::Subtract, BoolOp::Intersect];
    pub fn label(self) -> &'static str {
        match self {
            BoolOp::Add => "Union",
            BoolOp::Subtract => "Difference",
            BoolOp::Intersect => "Intersection",
        }
    }
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Feature {
    pub name: String,
    #[serde(default = "yes")]
    pub enabled: bool,
    /// how a closed shape combines with the region built so far (ignored for open curves)
    #[serde(default)]
    pub op: BoolOp,
    pub shape: Shape,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Geom2D {
    #[serde(default)]
    pub features: Vec<Feature>,
}

// ---------------------------------------------------------------- small vector helpers

fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}
fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}
fn mul(a: P, s: f64) -> P {
    [a[0] * s, a[1] * s]
}
fn cross(a: P, b: P) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
fn dot(a: P, b: P) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn len(a: P) -> f64 {
    dot(a, a).sqrt()
}
fn lerp(a: P, b: P, t: f64) -> P {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}
fn rot(v: P, deg: f64) -> P {
    let (s, c) = deg.to_radians().sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

/// signed area of a ring (positive counter-clockwise)
pub fn ring_area(r: &[P]) -> f64 {
    let n = r.len();
    let mut a = 0.0;
    for i in 0..n {
        a += cross(r[i], r[(i + 1) % n]);
    }
    0.5 * a
}

fn point_in_ring(p: P, r: &[P]) -> bool {
    let n = r.len();
    let mut inside = false;
    let mut j = n.wrapping_sub(1);
    for i in 0..n {
        let (a, b) = (r[i], r[j]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// even-odd point test against a set of rings
pub fn point_in_region(p: P, rings: &[Vec<P>]) -> bool {
    rings.iter().filter(|r| point_in_ring(p, r)).count() % 2 == 1
}

fn dist_to_seg(p: P, a: P, b: P) -> f64 {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    let t = if l2 > 0.0 { (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    len(sub(p, add(a, mul(ab, t))))
}

// ---------------------------------------------------------------- curve sampling

fn arc_step(r: f64, tol: f64) -> f64 {
    // chord sagitta r (1 - cos(d/2)) <= tol
    if r <= tol {
        return std::f64::consts::FRAC_PI_2;
    }
    (2.0 * (1.0 - tol / r).acos()).clamp(0.01, std::f64::consts::FRAC_PI_2)
}

/// full circle without the repeated closing point
fn circle_pts(c: P, r: f64, tol: f64) -> Ring {
    let n = ((std::f64::consts::TAU / arc_step(r.abs(), tol)).ceil() as usize).clamp(8, 4096);
    (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            [c[0] + r * a.cos(), c[1] + r * a.sin()]
        })
        .collect()
}

/// points after `a` up to and including `b`
fn arc3(a: P, m: P, b: P, tol: f64, out: &mut Vec<P>) {
    let d = 2.0 * (a[0] * (m[1] - b[1]) + m[0] * (b[1] - a[1]) + b[0] * (a[1] - m[1]));
    if d.abs() < 1e-14 * (1.0 + dot(a, a)) {
        out.push(m);
        out.push(b);
        return;
    }
    let (a2, m2, b2) = (dot(a, a), dot(m, m), dot(b, b));
    let c = [
        (a2 * (m[1] - b[1]) + m2 * (b[1] - a[1]) + b2 * (a[1] - m[1])) / d,
        (a2 * (b[0] - m[0]) + m2 * (a[0] - b[0]) + b2 * (m[0] - a[0])) / d,
    ];
    let r = len(sub(a, c));
    let a0 = (a[1] - c[1]).atan2(a[0] - c[0]);
    let a1 = (b[1] - c[1]).atan2(b[0] - c[0]);
    let ccw = cross(sub(m, a), sub(b, m)) > 0.0;
    let tau = std::f64::consts::TAU;
    let da = if ccw { (a1 - a0).rem_euclid(tau) } else { -((a0 - a1).rem_euclid(tau)) };
    let n = ((da.abs() / arc_step(r, tol)).ceil() as usize).clamp(1, 4096);
    for i in 1..n {
        let t = a0 + da * i as f64 / n as f64;
        out.push([c[0] + r * t.cos(), c[1] + r * t.sin()]);
    }
    out.push(b);
}

fn bezier_n(ctrl: &[P], tol: f64) -> usize {
    let l: f64 = ctrl.windows(2).map(|w| len(sub(w[1], w[0]))).sum();
    ((l / (8.0 * tol.max(1e-15))).sqrt().ceil() as usize).clamp(4, 512)
}

fn quad(a: P, c: P, b: P, tol: f64, out: &mut Vec<P>) {
    let n = bezier_n(&[a, c, b], tol);
    for i in 1..=n {
        let t = i as f64 / n as f64;
        out.push(lerp(lerp(a, c, t), lerp(c, b, t), t));
    }
}

fn cubic(a: P, c1: P, c2: P, b: P, tol: f64, out: &mut Vec<P>) {
    let n = bezier_n(&[a, c1, c2, b], tol);
    for i in 1..=n {
        let t = i as f64 / n as f64;
        let (p01, p12, p23) = (lerp(a, c1, t), lerp(c1, c2, t), lerp(c2, b, t));
        out.push(lerp(lerp(p01, p12, t), lerp(p12, p23, t), t));
    }
}

/// Catmull-Rom through `start` and `through`
fn spline(start: P, through: &[P], tol: f64, out: &mut Vec<P>) {
    let mut k = vec![start];
    k.extend_from_slice(through);
    let m = k.len();
    for i in 0..m - 1 {
        let p0 = if i == 0 { k[0] } else { k[i - 1] };
        let (p1, p2) = (k[i], k[i + 1]);
        let p3 = if i + 2 < m { k[i + 2] } else { k[m - 1] };
        let n = bezier_n(&[p1, p2], tol * 0.25).max(6);
        for s in 1..=n {
            let t = s as f64 / n as f64;
            let (t2, t3) = (t * t, t * t * t);
            let f = |a: f64, b: f64, c: f64, d: f64| {
                0.5 * ((2.0 * b)
                    + (-a + c) * t
                    + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
                    + (-a + 3.0 * b - 3.0 * c + d) * t3)
            };
            out.push([f(p0[0], p1[0], p2[0], p3[0]), f(p0[1], p1[1], p2[1], p3[1])]);
        }
    }
}

fn sample_sketch(start: P, segs: &[Seg], closed: bool, tol: f64) -> Vec<P> {
    let mut pts = vec![start];
    let mut cur = start;
    for s in segs {
        match s {
            Seg::Line { to } => pts.push(*to),
            Seg::Arc { mid, to } => arc3(cur, *mid, *to, tol, &mut pts),
            Seg::Quad { c, to } => quad(cur, *c, *to, tol, &mut pts),
            Seg::Cubic { c1, c2, to } => cubic(cur, *c1, *c2, *to, tol, &mut pts),
            Seg::Spline { through } => {
                if !through.is_empty() {
                    spline(cur, through, tol, &mut pts)
                }
            }
        }
        cur = s.end();
    }
    if closed && pts.len() > 1 && len(sub(pts[0], *pts.last().unwrap())) < 1e-12 {
        pts.pop();
    }
    pts
}

// ---------------------------------------------------------------- shapes

impl Shape {
    pub fn kind(&self) -> &'static str {
        match self {
            Shape::Rect { .. } => "Rectangle",
            Shape::Circle { .. } => "Circle",
            Shape::Polygon { .. } => "Polygon",
            Shape::RegularPolygon { .. } => "Regular polygon",
            Shape::Sketch { .. } => "Sketch",
            Shape::Polyline { .. } => "Polyline",
            Shape::TriMesh { .. } => "Triangle mesh",
        }
    }

    /// open curves are profiles, not part of the region
    pub fn is_open(&self) -> bool {
        matches!(self, Shape::Sketch { closed: false, .. } | Shape::Polyline { closed: false, .. })
    }

    /// Sampled outlines `(points, closed)`; closed rings do not repeat the first point.
    pub fn sample(&self, tol: f64) -> Vec<(Vec<P>, bool)> {
        match self {
            Shape::Rect { center, size, angle_deg } => {
                let (hw, hh) = (size[0] * 0.5, size[1] * 0.5);
                let r: Ring = [[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]]
                    .iter()
                    .map(|&v| add(*center, rot(v, *angle_deg)))
                    .collect();
                vec![(r, true)]
            }
            Shape::Circle { center, radius } => vec![(circle_pts(*center, radius.abs(), tol), true)],
            Shape::Polygon { pts } => vec![(pts.clone(), true)],
            Shape::RegularPolygon { center, radius, sides, angle_deg } => {
                let n = (*sides).max(3);
                let r = (0..n)
                    .map(|i| {
                        let a = angle_deg.to_radians() + std::f64::consts::TAU * i as f64 / n as f64;
                        [center[0] + radius * a.cos(), center[1] + radius * a.sin()]
                    })
                    .collect();
                vec![(r, true)]
            }
            Shape::Sketch { start, segs, closed } => vec![(sample_sketch(*start, segs, *closed, tol), *closed)],
            Shape::Polyline { pts, closed } => vec![(pts.clone(), *closed)],
            Shape::TriMesh { pts, tris } => mesh_boundary(pts, tris).into_iter().map(|r| (r, true)).collect(),
        }
    }

    /// raw control points (for bounds estimation and drag handles)
    pub fn handles(&self) -> Vec<P> {
        match self {
            Shape::Rect { center, size, angle_deg } => vec![
                *center,
                add(*center, rot([size[0] * 0.5, 0.0], *angle_deg)),
                add(*center, rot([0.0, size[1] * 0.5], *angle_deg)),
            ],
            Shape::Circle { center, radius } => vec![*center, [center[0] + radius, center[1]]],
            Shape::RegularPolygon { center, radius, angle_deg, .. } => {
                vec![*center, add(*center, rot([*radius, 0.0], *angle_deg))]
            }
            _ => {
                let mut c = self.clone();
                c.points_mut().into_iter().map(|p| *p).collect()
            }
        }
    }

    /// move handle `i` to world position `p`
    pub fn set_handle(&mut self, i: usize, p: P) {
        match self {
            Shape::Rect { center, size, angle_deg } => match i {
                0 => *center = p,
                1 => size[0] = (2.0 * dot(sub(p, *center), rot([1.0, 0.0], *angle_deg))).abs().max(1e-9),
                2 => size[1] = (2.0 * dot(sub(p, *center), rot([0.0, 1.0], *angle_deg))).abs().max(1e-9),
                _ => {}
            },
            Shape::Circle { center, radius } => match i {
                0 => *center = p,
                1 => *radius = len(sub(p, *center)).max(1e-9),
                _ => {}
            },
            Shape::RegularPolygon { center, radius, angle_deg, .. } => match i {
                0 => *center = p,
                1 => {
                    let d = sub(p, *center);
                    *radius = len(d).max(1e-9);
                    *angle_deg = d[1].atan2(d[0]).to_degrees();
                }
                _ => {}
            },
            _ => {
                if let Some(q) = self.points_mut().into_iter().nth(i) {
                    *q = p;
                }
            }
        }
    }

    /// mutable references to the editable points of point based shapes, in handle order
    pub fn points_mut(&mut self) -> Vec<&mut P> {
        match self {
            Shape::Polygon { pts } | Shape::Polyline { pts, .. } | Shape::TriMesh { pts, .. } => {
                pts.iter_mut().collect()
            }
            Shape::Sketch { start, segs, .. } => {
                let mut v = vec![start];
                for s in segs.iter_mut() {
                    match s {
                        Seg::Line { to } => v.push(to),
                        Seg::Arc { mid, to } => {
                            v.push(mid);
                            v.push(to);
                        }
                        Seg::Quad { c, to } => {
                            v.push(c);
                            v.push(to);
                        }
                        Seg::Cubic { c1, c2, to } => {
                            v.push(c1);
                            v.push(c2);
                            v.push(to);
                        }
                        Seg::Spline { through } => v.extend(through.iter_mut()),
                    }
                }
                v
            }
            _ => Vec::new(),
        }
    }
}

/// boundary rings of a triangle mesh (edges used by exactly one triangle)
fn mesh_boundary(pts: &[P], tris: &[[usize; 3]]) -> Vec<Ring> {
    let mut count: HashMap<(usize, usize), (i32, bool)> = HashMap::new();
    let mut dir: Vec<(usize, usize)> = Vec::new();
    for t in tris {
        if t.iter().any(|&i| i >= pts.len()) {
            continue;
        }
        let ccw = cross(sub(pts[t[1]], pts[t[0]]), sub(pts[t[2]], pts[t[0]])) >= 0.0;
        let v = if ccw { [t[0], t[1], t[2]] } else { [t[0], t[2], t[1]] };
        for k in 0..3 {
            let (a, b) = (v[k], v[(k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            let e = count.entry(key).or_insert((0, false));
            e.0 += 1;
            if e.0 == 1 {
                dir.push((a, b));
            }
        }
    }
    let segs: Vec<(P, P)> =
        dir.iter().filter(|&&(a, b)| count[&(a.min(b), a.max(b))].0 == 1).map(|&(a, b)| (pts[a], pts[b])).collect();
    link_rings(&segs, 1e-12)
}

// ---------------------------------------------------------------- region booleans

fn normalize(rings: Vec<Ring>) -> Vec<Ring> {
    let mut rings: Vec<Ring> = rings.into_iter().filter(|r| r.len() >= 3 && ring_area(r).abs() > 1e-18).collect();
    let depth: Vec<usize> = (0..rings.len())
        .map(|i| (0..rings.len()).filter(|&j| j != i && point_in_ring(rings[i][0], &rings[j])).count())
        .collect();
    for (r, d) in rings.iter_mut().zip(depth) {
        let ccw = ring_area(r) > 0.0;
        if ccw != (d % 2 == 0) {
            r.reverse();
        }
    }
    rings
}

fn edges_of(rings: &[Ring]) -> Vec<(P, P)> {
    let mut e = Vec::new();
    for r in rings {
        for i in 0..r.len() {
            e.push((r[i], r[(i + 1) % r.len()]));
        }
    }
    e
}

fn key(p: P, q: f64) -> (i64, i64) {
    ((p[0] / q).round() as i64, (p[1] / q).round() as i64)
}

/// Join directed segments into rings. At vertices with several outgoing edges the most clockwise
/// one is taken, which keeps the rings simple.
fn link_rings(segs: &[(P, P)], q: f64) -> Vec<Ring> {
    let q = q.max(1e-15);
    let mut out: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, s) in segs.iter().enumerate() {
        out.entry(key(s.0, q)).or_default().push(i);
    }
    let mut used = vec![false; segs.len()];
    let mut rings = Vec::new();
    for s0 in 0..segs.len() {
        if used[s0] {
            continue;
        }
        let k0 = key(segs[s0].0, q);
        let mut ring = vec![segs[s0].0];
        let mut cur = s0;
        let mut ok = false;
        loop {
            used[cur] = true;
            let (a, b) = segs[cur];
            let kb = key(b, q);
            if kb == k0 {
                ok = true;
                break;
            }
            ring.push(b);
            let din = (b[1] - a[1]).atan2(b[0] - a[0]);
            let mut best: Option<(usize, f64)> = None;
            if let Some(c) = out.get(&kb) {
                for &j in c {
                    if used[j] {
                        continue;
                    }
                    let d = segs[j].1;
                    let dout = (d[1] - b[1]).atan2(d[0] - b[0]);
                    let mut turn = dout - din;
                    while turn > std::f64::consts::PI {
                        turn -= std::f64::consts::TAU;
                    }
                    while turn <= -std::f64::consts::PI {
                        turn += std::f64::consts::TAU;
                    }
                    if best.map_or(true, |(_, t)| turn < t) {
                        best = Some((j, turn));
                    }
                }
            }
            match best {
                Some((j, _)) => cur = j,
                None => break,
            }
        }
        if ok && ring.len() >= 3 {
            rings.push(ring);
        }
    }
    rings
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Union,
    Diff,
    Inter,
}

#[derive(Clone, Copy)]
enum Loc {
    In,
    Out,
    OnSame,
    OnOpp,
}

/// split every edge of `a` at its crossings with `b` and vice versa
fn split_edges(a: &[(P, P)], b: &[(P, P)], eps: f64) -> (Vec<Vec<(f64, P)>>, Vec<Vec<(f64, P)>>) {
    let mut sa: Vec<Vec<(f64, P)>> = vec![Vec::new(); a.len()];
    let mut sb: Vec<Vec<(f64, P)>> = vec![Vec::new(); b.len()];
    let tt = 1e-9;
    for (i, &(p0, p1)) in a.iter().enumerate() {
        let (xmin, xmax, ymin, ymax) =
            (p0[0].min(p1[0]) - eps, p0[0].max(p1[0]) + eps, p0[1].min(p1[1]) - eps, p0[1].max(p1[1]) + eps);
        for (j, &(q0, q1)) in b.iter().enumerate() {
            if q0[0].min(q1[0]) > xmax || q0[0].max(q1[0]) < xmin || q0[1].min(q1[1]) > ymax || q0[1].max(q1[1]) < ymin
            {
                continue;
            }
            let (r, s) = (sub(p1, p0), sub(q1, q0));
            let den = cross(r, s);
            let qp = sub(q0, p0);
            if den.abs() > 1e-12 * len(r) * len(s) {
                let t = cross(qp, s) / den;
                let u = cross(qp, r) / den;
                if (-tt..=1.0 + tt).contains(&t) && (-tt..=1.0 + tt).contains(&u) {
                    let x = if t <= tt {
                        p0
                    } else if t >= 1.0 - tt {
                        p1
                    } else if u <= tt {
                        q0
                    } else if u >= 1.0 - tt {
                        q1
                    } else {
                        add(p0, mul(r, t))
                    };
                    if t > tt && t < 1.0 - tt {
                        sa[i].push((t, x));
                    }
                    if u > tt && u < 1.0 - tt {
                        sb[j].push((u, x));
                    }
                }
            } else if cross(qp, r).abs() <= eps * len(r) {
                // collinear: the other edge's end points split this one and vice versa
                let (lr, ls) = (dot(r, r), dot(s, s));
                for q in [q0, q1] {
                    let t = dot(sub(q, p0), r) / lr;
                    if t > tt && t < 1.0 - tt {
                        sa[i].push((t, q));
                    }
                }
                for p in [p0, p1] {
                    let u = dot(sub(p, q0), s) / ls;
                    if u > tt && u < 1.0 - tt {
                        sb[j].push((u, p));
                    }
                }
            }
        }
    }
    (sa, sb)
}

fn pieces(edges: &[(P, P)], splits: Vec<Vec<(f64, P)>>) -> Vec<(P, P)> {
    let mut out = Vec::new();
    for (&(p0, p1), mut sp) in edges.iter().zip(splits) {
        sp.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut prev = p0;
        for (_, x) in sp {
            out.push((prev, x));
            prev = x;
        }
        out.push((prev, p1));
    }
    out
}

fn locate(m: P, d: P, edges: &[(P, P)], rings: &[Ring], eps: f64) -> Loc {
    for &(a, b) in edges {
        if dist_to_seg(m, a, b) < eps {
            return if dot(sub(b, a), d) >= 0.0 { Loc::OnSame } else { Loc::OnOpp };
        }
    }
    if point_in_region(m, rings) { Loc::In } else { Loc::Out }
}

fn boolean(a: &[Ring], b: &[Ring], op: Op) -> Vec<Ring> {
    if a.is_empty() {
        return if op == Op::Union { b.to_vec() } else { Vec::new() };
    }
    if b.is_empty() {
        return if op == Op::Inter { Vec::new() } else { a.to_vec() };
    }
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in a.iter().chain(b.iter()).flatten() {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let scale = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-12);
    let (eps, q) = (1e-9 * scale, 1e-9 * scale);
    let (ea, eb) = (edges_of(a), edges_of(b));
    let (sa, sb) = split_edges(&ea, &eb, eps);
    let (pa, pb) = (pieces(&ea, sa), pieces(&eb, sb));
    let mut keep: Vec<(P, P)> = Vec::new();
    for &(p, r) in &pa {
        if len(sub(r, p)) < eps {
            continue;
        }
        let (m, d) = (lerp(p, r, 0.5), sub(r, p));
        let k = match (locate(m, d, &eb, b, eps), op) {
            (Loc::Out, Op::Union | Op::Diff) => true,
            (Loc::In, Op::Inter) => true,
            (Loc::OnSame, Op::Union | Op::Inter) => true,
            (Loc::OnOpp, Op::Diff) => true,
            _ => false,
        };
        if k {
            keep.push((p, r));
        }
    }
    for &(p, r) in &pb {
        if len(sub(r, p)) < eps {
            continue;
        }
        let (m, d) = (lerp(p, r, 0.5), sub(r, p));
        match (locate(m, d, &ea, a, eps), op) {
            (Loc::Out, Op::Union) | (Loc::In, Op::Inter) => keep.push((p, r)),
            (Loc::In, Op::Diff) => keep.push((r, p)),
            _ => {}
        }
    }
    normalize(link_rings(&keep, q))
}

// ---------------------------------------------------------------- Geom2D

impl Geom2D {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// empty text gives an empty geometry
    pub fn from_json(s: &str) -> Result<Self, String> {
        if s.trim().is_empty() {
            return Ok(Self::default());
        }
        serde_json::from_str(s).map_err(|e| e.to_string())
    }

    pub fn is_empty(&self) -> bool {
        self.features.is_empty()
    }

    /// sampling tolerance from the overall size of the control points (a thousandth of it)
    pub fn auto_tol(&self) -> f64 {
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for f in self.features.iter().filter(|f| f.enabled) {
            let mut pts = f.shape.handles();
            match &f.shape {
                Shape::Circle { center, radius } => {
                    pts.push([center[0] - radius, center[1] - radius]);
                    pts.push([center[0] + radius, center[1] + radius]);
                }
                Shape::RegularPolygon { center, radius, .. } => {
                    pts.push([center[0] - radius, center[1] - radius]);
                    pts.push([center[0] + radius, center[1] + radius]);
                }
                _ => {}
            }
            for p in pts {
                for k in 0..2 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]);
        if ext.is_finite() && ext > 0.0 { ext * 1e-3 } else { 1e-4 }
    }

    /// Region rings (even-odd filled) after all enabled closed features, in list order.
    pub fn region(&self, tol: f64) -> Vec<Vec<P>> {
        let mut reg: Vec<Ring> = Vec::new();
        let mut started = false;
        for f in self.features.iter().filter(|f| f.enabled && !f.shape.is_open()) {
            let rs = normalize(f.shape.sample(tol).into_iter().map(|(p, _)| p).collect());
            if rs.is_empty() {
                continue;
            }
            if !started {
                if f.op == BoolOp::Subtract {
                    continue;
                }
                reg = rs;
                started = true;
                continue;
            }
            reg = match f.op {
                BoolOp::Add => boolean(&reg, &rs, Op::Union),
                BoolOp::Subtract => boolean(&reg, &rs, Op::Diff),
                BoolOp::Intersect => boolean(&reg, &rs, Op::Inter),
            };
        }
        reg
    }

    /// `(points, closed)` for the region rings followed by the open curves; closed rings do not
    /// repeat the first point.
    pub fn outlines_tagged(&self, tol: f64) -> Vec<(Vec<P>, bool)> {
        let mut out: Vec<(Vec<P>, bool)> = self.region(tol).into_iter().map(|r| (r, true)).collect();
        for f in self.features.iter().filter(|f| f.enabled && f.shape.is_open()) {
            out.extend(f.shape.sample(tol).into_iter().filter(|(p, _)| p.len() >= 2));
        }
        out
    }

    /// Closed or open polylines in metres. Closed rings repeat their first point as last point,
    /// open curves do not close. `tol` is the largest distance of a curve from its polyline.
    pub fn sample_outlines(&self, tol: f64) -> Vec<Vec<[f64; 2]>> {
        self.outlines_tagged(tol)
            .into_iter()
            .map(|(mut p, closed)| {
                if closed {
                    let f = p[0];
                    p.push(f);
                }
                p
            })
            .collect()
    }

    /// Sampled polyline of the open profile (open sketch or polyline) with this feature name.
    pub fn profile(&self, name: &str) -> Option<Vec<[f64; 2]>> {
        self.profile_tol(name, self.auto_tol())
    }

    pub fn profile_tol(&self, name: &str, tol: f64) -> Option<Vec<[f64; 2]>> {
        let f = self.features.iter().find(|f| f.enabled && f.shape.is_open() && f.name == name)?;
        f.shape.sample(tol).into_iter().next().map(|(p, _)| p).filter(|p| p.len() >= 2)
    }

    /// names of the open profiles
    pub fn profile_names(&self) -> Vec<String> {
        self.features.iter().filter(|f| f.enabled && f.shape.is_open()).map(|f| f.name.clone()).collect()
    }

    /// `(min, max)` over all outlines; zeros when empty
    pub fn bounds(&self) -> ([f64; 2], [f64; 2]) {
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for (pts, _) in self.outlines_tagged(self.auto_tol()) {
            for p in pts {
                for k in 0..2 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        if lo[0] > hi[0] { ([0.0; 2], [0.0; 2]) } else { (lo, hi) }
    }

    /// Triangle mesh of the region with target edge length `h`: the boundary is resampled at
    /// about `h`, interior points on a hexagonal grid are added, and the Delaunay triangulation
    /// is kept where the triangle centre lies inside the region. Boundary edges are not forced, so
    /// features thinner than about `h` or very sharp corners may lose an edge; use a smaller `h`.
    pub fn triangulate(&self, h: f64) -> (Vec<[f64; 2]>, Vec<[usize; 3]>) {
        let mut h = h.abs().max(1e-12);
        let rings = self.region((h * 0.05).max(self.auto_tol() * 0.1));
        if rings.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for p in rings.iter().flatten() {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        // keep the point count bounded
        let area_box = (hi[0] - lo[0]) * (hi[1] - lo[1]);
        h = h.max((area_box / 15000.0).sqrt());
        let perim: f64 = rings
            .iter()
            .map(|r| edges_of(std::slice::from_ref(r)).iter().map(|e| len(sub(e.1, e.0))).sum::<f64>())
            .sum();
        h = h.max(perim / 6000.0);

        let q = 1e-9 * (hi[0] - lo[0]).max(hi[1] - lo[1]).max(h);
        let mut seen = std::collections::HashSet::new();
        let mut pts: Vec<P> = Vec::new();
        let mut push = |p: P, pts: &mut Vec<P>| {
            if seen.insert(key(p, q)) {
                pts.push(p);
            }
        };
        for r in &rings {
            for (a, b) in edges_of(std::slice::from_ref(r)) {
                let n = ((len(sub(b, a)) / h).ceil() as usize).max(1);
                for i in 0..n {
                    push(lerp(a, b, i as f64 / n as f64), &mut pts);
                }
            }
        }
        let segs: Vec<(P, P)> = edges_of(&rings);
        let dy = h * 3f64.sqrt() * 0.5;
        let mut row = 0usize;
        let mut y = lo[1] + dy * 0.5;
        while y < hi[1] {
            let mut x = lo[0] + if row % 2 == 0 { 0.25 * h } else { 0.75 * h };
            while x < hi[0] {
                let p = [x, y];
                if point_in_region(p, &rings) && segs.iter().all(|&(a, b)| dist_to_seg(p, a, b) >= 0.7 * h) {
                    push(p, &mut pts);
                }
                x += h;
            }
            y += dy;
            row += 1;
        }
        let tris = delaunay(&pts);
        let tris: Vec<[usize; 3]> = tris
            .into_iter()
            .filter_map(|t| {
                let (a, b, c) = (pts[t[0]], pts[t[1]], pts[t[2]]);
                let ar = cross(sub(b, a), sub(c, a)) * 0.5;
                if ar.abs() < 1e-14 * h * h {
                    return None;
                }
                let g = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0];
                if !point_in_region(g, &rings) {
                    return None;
                }
                Some(if ar > 0.0 { t } else { [t[0], t[2], t[1]] })
            })
            .collect();
        (pts, tris)
    }
}

/// Bowyer-Watson Delaunay triangulation of distinct points
fn delaunay(pts: &[P]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
    for p in pts {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let d = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-12) * 30.0;
    let mid = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
    let mut all = pts.to_vec();
    all.push([mid[0] - d, mid[1] - d]);
    all.push([mid[0] + d, mid[1] - d]);
    all.push([mid[0], mid[1] + d]);
    struct T {
        v: [usize; 3],
        c: P,
        r2: f64,
    }
    let make = |v: [usize; 3], all: &[P]| -> Option<T> {
        let (a, b, c) = (all[v[0]], all[v[1]], all[v[2]]);
        let den = 2.0 * cross(sub(b, a), sub(c, a));
        if den.abs() < 1e-30 {
            return None;
        }
        let (ba, ca) = (sub(b, a), sub(c, a));
        let (b2, c2) = (dot(ba, ba), dot(ca, ca));
        let ux = (ca[1] * b2 - ba[1] * c2) / den;
        let uy = (ba[0] * c2 - ca[0] * b2) / den;
        Some(T { v, c: [a[0] + ux, a[1] + uy], r2: ux * ux + uy * uy })
    };
    let mut tris: Vec<T> = make([n, n + 1, n + 2], &all).into_iter().collect();
    for i in 0..n {
        let p = all[i];
        let mut edges: Vec<(usize, usize)> = Vec::new();
        let mut k = 0;
        while k < tris.len() {
            let t = &tris[k];
            let dx = p[0] - t.c[0];
            let dy = p[1] - t.c[1];
            if dx * dx + dy * dy < t.r2 * (1.0 - 1e-12) {
                let t = tris.swap_remove(k);
                for e in [(t.v[0], t.v[1]), (t.v[1], t.v[2]), (t.v[2], t.v[0])] {
                    if let Some(pos) = edges.iter().position(|&(a, b)| (a == e.1 && b == e.0) || (a == e.0 && b == e.1))
                    {
                        edges.swap_remove(pos);
                    } else {
                        edges.push(e);
                    }
                }
            } else {
                k += 1;
            }
        }
        for (a, b) in edges {
            if let Some(t) = make([a, b, i], &all) {
                tris.push(t);
            }
        }
    }
    tris.into_iter().filter(|t| t.v.iter().all(|&i| i < n)).map(|t| t.v).collect()
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(c: P, w: f64, h: f64) -> Shape {
        Shape::Rect { center: c, size: [w, h], angle_deg: 0.0 }
    }
    fn feat(name: &str, op: BoolOp, shape: Shape) -> Feature {
        Feature { name: name.into(), enabled: true, op, shape }
    }
    fn area(rings: &[Ring]) -> f64 {
        rings.iter().map(|r| ring_area(r)).sum()
    }

    #[test]
    fn circle_area_within_tolerance() {
        let g = Geom2D { features: vec![feat("c", BoolOp::Add, Shape::Circle { center: [0.0, 0.0], radius: 1.0 })] };
        let a = area(&g.region(1e-3));
        assert!((a - std::f64::consts::PI).abs() < 0.01, "{a}");
        let o = g.sample_outlines(1e-3);
        assert_eq!(o.len(), 1);
        assert_eq!(o[0].first(), o[0].last());
    }

    #[test]
    fn arc_through_three_points_is_on_circle() {
        let g = Geom2D {
            features: vec![feat(
                "a",
                BoolOp::Add,
                Shape::Sketch {
                    start: [1.0, 0.0],
                    segs: vec![Seg::Arc { mid: [0.0, 1.0], to: [-1.0, 0.0] }],
                    closed: false,
                },
            )],
        };
        let p = g.profile_tol("a", 1e-4).unwrap();
        assert!(p.iter().all(|q| (len(*q) - 1.0).abs() < 1e-9));
        assert!(p.iter().any(|q| q[1] > 0.99));
        assert_eq!(*p.last().unwrap(), [-1.0, 0.0]);
    }

    #[test]
    fn bezier_and_spline_hit_end_points() {
        let seg = vec![
            Seg::Cubic { c1: [0.0, 1.0], c2: [1.0, 1.0], to: [1.0, 0.0] },
            Seg::Spline { through: vec![[2.0, 0.5], [3.0, 0.0]] },
            Seg::Quad { c: [3.5, 1.0], to: [4.0, 0.0] },
        ];
        let g = Geom2D {
            features: vec![feat("w", BoolOp::Add, Shape::Sketch { start: [0.0, 0.0], segs: seg, closed: false })],
        };
        let p = g.profile("w").unwrap();
        assert_eq!(p[0], [0.0, 0.0]);
        assert_eq!(*p.last().unwrap(), [4.0, 0.0]);
        assert!(p.iter().any(|q| (q[0] - 2.0).abs() < 1e-9 && (q[1] - 0.5).abs() < 1e-9));
        assert!(g.sample_outlines(0.01).len() == 1);
    }

    #[test]
    fn boolean_union_difference_intersection() {
        let a = rect([0.0, 0.0], 2.0, 2.0);
        let b = rect([1.0, 0.0], 2.0, 2.0);
        for (op, expect) in [(BoolOp::Add, 6.0), (BoolOp::Subtract, 2.0), (BoolOp::Intersect, 2.0)] {
            let g = Geom2D { features: vec![feat("a", BoolOp::Add, a.clone()), feat("b", op, b.clone())] };
            let ar = area(&g.region(1e-3));
            assert!((ar - expect).abs() < 1e-9, "{op:?} {ar}");
        }
    }

    #[test]
    fn hole_and_disjoint_and_shared_edge() {
        let big = rect([0.0, 0.0], 4.0, 4.0);
        let hole = Shape::Circle { center: [0.0, 0.0], radius: 1.0 };
        let g = Geom2D { features: vec![feat("p", BoolOp::Add, big.clone()), feat("h", BoolOp::Subtract, hole)] };
        let r = g.region(1e-3);
        assert_eq!(r.len(), 2);
        let ar = r.iter().map(|x| ring_area(x)).sum::<f64>();
        assert!((ar - (16.0 - std::f64::consts::PI)).abs() < 0.01, "{ar}");
        // disjoint union keeps both
        let g = Geom2D {
            features: vec![
                feat("a", BoolOp::Add, rect([0.0, 0.0], 1.0, 1.0)),
                feat("b", BoolOp::Add, rect([5.0, 0.0], 1.0, 1.0)),
            ],
        };
        assert!((area(&g.region(1e-3)) - 2.0).abs() < 1e-9);
        // shared edge union becomes one 2x1 rectangle
        let g = Geom2D {
            features: vec![
                feat("a", BoolOp::Add, rect([0.0, 0.0], 1.0, 1.0)),
                feat("b", BoolOp::Add, rect([1.0, 0.0], 1.0, 1.0)),
            ],
        };
        let r = g.region(1e-3);
        assert!((area(&r) - 2.0).abs() < 1e-9, "{:?}", r);
    }

    #[test]
    fn triangulation_covers_region() {
        let g = Geom2D {
            features: vec![
                feat("p", BoolOp::Add, rect([0.0, 0.0], 2.0, 1.0)),
                feat("h", BoolOp::Subtract, Shape::Circle { center: [0.0, 0.0], radius: 0.25 }),
            ],
        };
        let (pts, tris) = g.triangulate(0.1);
        assert!(!tris.is_empty());
        let a: f64 = tris.iter().map(|t| cross(sub(pts[t[1]], pts[t[0]]), sub(pts[t[2]], pts[t[0]])) * 0.5).sum();
        let exact = 2.0 - std::f64::consts::PI * 0.0625;
        assert!((a - exact).abs() / exact < 0.05, "{a} vs {exact}");
        assert!(tris.iter().all(|t| cross(sub(pts[t[1]], pts[t[0]]), sub(pts[t[2]], pts[t[0]])) > 0.0));
    }

    #[test]
    fn json_roundtrip_and_bounds() {
        let g = Geom2D { features: vec![feat("r", BoolOp::Add, rect([1.0, 1.0], 2.0, 4.0))] };
        let s = g.to_json();
        let g2 = Geom2D::from_json(&s).unwrap();
        assert_eq!(g, g2);
        let (lo, hi) = g.bounds();
        assert_eq!((lo, hi), ([0.0, -1.0], [2.0, 3.0]));
        assert!(Geom2D::from_json("").unwrap().is_empty());
    }

    #[test]
    fn mesh_boundary_of_two_triangles() {
        let m = Shape::TriMesh {
            pts: vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            tris: vec![[0, 1, 2], [0, 2, 3]],
        };
        let g = Geom2D { features: vec![feat("m", BoolOp::Add, m)] };
        assert!((area(&g.region(1e-3)) - 1.0).abs() < 1e-12);
    }
}
