//! Flow layout of the example maps: components of the same physics sit in the same lane
//! (controllers on top, then electrical, refrigerant, gas, CFD, shaft, 3D mechanics, acoustics and
//! heat at the bottom), the energy / signal flow reads from left to right, grounds and
//! boundary conditions sit next to what they act on, boxes are sized by role and by the number
//! of lines they carry, and lines that would cross a third box get bend points.
//!
//! The geometry functions mirror the model map of the app (`app/canvas.rs`: facing sides and
//! the even spread of several lines over one side), so the quality measures used here are those
//! of what the user sees.

use crate::library::{self, Domain, Side};
use crate::model::{Component, InterfacePlace, Project};
use std::collections::{BTreeMap, HashMap, HashSet};

// ---------------------------------------------------------------------------------------------
// geometry (mirror of the canvas)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Rc {
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

impl Rc {
    fn l(&self) -> f32 {
        self.cx - self.w / 2.0
    }
    fn r(&self) -> f32 {
        self.cx + self.w / 2.0
    }
    fn t(&self) -> f32 {
        self.cy - self.h / 2.0
    }
    fn b(&self) -> f32 {
        self.cy + self.h / 2.0
    }
    pub fn overlaps_with(&self, o: &Rc, m: f32) -> bool {
        self.overlaps(o, m)
    }
    fn overlaps(&self, o: &Rc, m: f32) -> bool {
        self.l() < o.r() + m && o.l() < self.r() + m && self.t() < o.b() + m && o.t() < self.b() + m
    }
}

pub const BOX: [f32; 2] = library::MAP_BOX;

pub fn rect_of(c: &Component) -> Rc {
    let [w, h] = c.size.unwrap_or(BOX);
    Rc { cx: c.pos[0], cy: c.pos[1], w, h }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Sd {
    L,
    R,
    T,
    B,
}

fn sd_from_side(s: Side) -> Sd {
    match s {
        Side::Left => Sd::L,
        Side::Right => Sd::R,
        Side::Top => Sd::T,
        Side::Bottom => Sd::B,
    }
}

fn side_from_sd(s: Sd) -> Side {
    match s {
        Sd::L => Side::Left,
        Sd::R => Side::Right,
        Sd::T => Side::Top,
        Sd::B => Side::Bottom,
    }
}

fn sd_is_h(s: Sd) -> bool {
    matches!(s, Sd::L | Sd::R)
}

fn sd_dir(s: Sd) -> [f32; 2] {
    match s {
        Sd::L => [-1.0, 0.0],
        Sd::R => [1.0, 0.0],
        Sd::T => [0.0, -1.0],
        Sd::B => [0.0, 1.0],
    }
}

/// Side of `a` that faces box `b` (as the canvas chooses it).
fn facing(a: &Rc, b: &Rc) -> Sd {
    let (dx, dy) = (b.cx - a.cx, b.cy - a.cy);
    if dx.abs() / (a.w + b.w).max(1e-6) >= dy.abs() / (a.h + b.h).max(1e-6) {
        if dx >= 0.0 { Sd::R } else { Sd::L }
    } else if dy >= 0.0 {
        Sd::B
    } else {
        Sd::T
    }
}

fn side_pt(r: &Rc, s: Sd, o: f32) -> [f32; 2] {
    match s {
        Sd::L => [r.l(), r.t() + o * r.h],
        Sd::R => [r.r(), r.t() + o * r.h],
        Sd::T => [r.l() + o * r.w, r.t()],
        Sd::B => [r.l() + o * r.w, r.b()],
    }
}

/// Line polylines of all connections (canvas coordinates), with the box sides they use:
/// `(path, side_a, side_b)`.
pub fn conn_paths(p: &Project) -> Vec<Option<(Vec<[f32; 2]>, Sd, Sd)>> {
    let rects: HashMap<u32, Rc> = p.components.iter().map(|c| (c.id, rect_of(c))).collect();
    let n = p.connections.len();
    let mut ends: Vec<Option<[[f32; 2]; 2]>> = vec![None; n];
    let mut sides: Vec<Option<(Sd, Sd)>> = vec![None; n];
    let mut groups: BTreeMap<(u32, u8), Vec<(usize, usize, f32)>> = BTreeMap::new();
    let sidx = |s: Sd| match s {
        Sd::L => 0u8,
        Sd::R => 1,
        Sd::T => 2,
        Sd::B => 3,
    };
    for (i, c) in p.connections.iter().enumerate() {
        let (Some(ra), Some(rb)) = (rects.get(&c.a.comp), rects.get(&c.b.comp)) else { continue };
        if !c.auto_sides
            && let Some([ea, eb]) = c.ends
        {
            let (sa, sb) = (sd_from_side(ea.side), sd_from_side(eb.side));
            sides[i] = Some((sa, sb));
            ends[i] = Some([side_pt(ra, sa, ea.order), side_pt(rb, sb, eb.order)]);
            continue;
        }
        let pt_rect = |q: &[f32; 2]| Rc { cx: q[0], cy: q[1], w: 0.0, h: 0.0 };
        let ta = c.pts.first().map(pt_rect).unwrap_or(*rb);
        let tb = c.pts.last().map(pt_rect).unwrap_or(*ra);
        let sa = facing(ra, &ta);
        let sb = facing(rb, &tb);
        sides[i] = Some((sa, sb));
        let key = |s: Sd, o: &Rc| if matches!(s, Sd::L | Sd::R) { o.cy } else { o.cx };
        groups.entry((c.a.comp, sidx(sa))).or_default().push((i, 0, key(sa, &ta)));
        groups.entry((c.b.comp, sidx(sb))).or_default().push((i, 1, key(sb, &tb)));
        ends[i] = Some([[ra.cx, ra.cy], [rb.cx, rb.cy]]);
    }
    for ((comp, _), mut v) in groups {
        v.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
        let m = v.len();
        let r = rects[&comp];
        for (k, (i, end, _)) in v.into_iter().enumerate() {
            let Some((sa, sb)) = sides[i] else { continue };
            let s = if end == 0 { sa } else { sb };
            let pt = side_pt(&r, s, (k as f32 + 1.0) / (m as f32 + 1.0));
            if let Some(e) = ends[i].as_mut() {
                e[end] = pt;
            }
        }
    }
    (0..n)
        .map(|i| {
            let e = ends[i]?;
            let (sa, sb) = sides[i]?;
            let mut v = vec![e[0]];
            v.extend(p.connections[i].pts.iter().copied());
            v.push(e[1]);
            Some((v, sa, sb))
        })
        .collect()
}

/// Whether the segment `a`-`b` runs through the box `r` (shrunk by `m`).
fn seg_hits(a: [f32; 2], b: [f32; 2], r: &Rc, m: f32) -> bool {
    let (l, rr, t, bt) = (r.l() + m, r.r() - m, r.t() + m, r.b() - m);
    if l >= rr || t >= bt {
        return false;
    }
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let (mut t0, mut t1) = (0.0f32, 1.0f32);
    for (pp, qq) in [(-dx, a[0] - l), (dx, rr - a[0]), (-dy, a[1] - t), (dy, bt - a[1])] {
        if pp == 0.0 {
            if qq < 0.0 {
                return false;
            }
        } else {
            let tt = qq / pp;
            if pp < 0.0 {
                if tt > t1 {
                    return false;
                }
                t0 = t0.max(tt);
            } else {
                if tt < t0 {
                    return false;
                }
                t1 = t1.min(tt);
            }
        }
    }
    t0 < t1 - 1e-6 && (t1 - t0) * (dx * dx + dy * dy).sqrt() > 2.0
}

fn seg_cross(p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], p4: [f32; 2]) -> bool {
    let ccw = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0]);
    let (d1, d2, d3, d4) = (ccw(p3, p4, p1), ccw(p3, p4, p2), ccw(p1, p2, p3), ccw(p1, p2, p4));
    let e = 1e-3;
    ((d1 > e && d2 < -e) || (d1 < -e && d2 > e)) && ((d3 > e && d4 < -e) || (d3 < -e && d4 > e))
}

fn path_len(v: &[[f32; 2]]) -> f32 {
    v.windows(2).map(|w| ((w[0][0] - w[1][0]).powi(2) + (w[0][1] - w[1][1]).powi(2)).sqrt()).sum()
}

/// Width of a component's name label under its box.
pub fn name_w(name: &str) -> f32 {
    6.3 * name.chars().count() as f32 + 4.0
}

fn name_rect(c: &Component) -> Rc {
    let r = rect_of(c);
    Rc { cx: r.cx, cy: r.b() + 11.0, w: name_w(&c.name), h: 16.0 }
}

/// Layout quality measures: (box overlaps, name-label collisions, lines through boxes, line crossings, diagonal segments, total length).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quality {
    pub overlap: usize,
    pub label: usize,
    pub line_box: usize,
    pub line_line: usize,
    pub diagonal: usize,
    pub length: f32,
}

impl Quality {
    pub fn cost(&self) -> f32 {
        100.0 * self.overlap as f32
            + 10.0 * (self.label + self.line_box) as f32
            + 3.0 * self.line_line as f32
            + 2.0 * self.diagonal as f32
            + 0.004 * self.length
    }
}

pub fn quality(p: &Project) -> Quality {
    let mut q = Quality::default();
    let rects: Vec<Rc> = p.components.iter().map(rect_of).collect();
    let labels: Vec<Rc> = p.components.iter().map(name_rect).collect();
    for i in 0..rects.len() {
        for j in i + 1..rects.len() {
            if rects[i].overlaps(&rects[j], 0.0) {
                q.overlap += 1;
            }
            if labels[i].overlaps(&labels[j], 0.0) {
                q.label += 1;
            }
        }
        for j in 0..rects.len() {
            if i != j && labels[i].overlaps(&rects[j], 0.0) {
                q.label += 1;
            }
        }
    }
    let paths = conn_paths(p);
    let ids: Vec<u32> = p.components.iter().map(|c| c.id).collect();
    for (k, pa) in paths.iter().enumerate() {
        let Some((v, ..)) = pa else { continue };
        q.length += path_len(v);
        for w in v.windows(2) {
            if (w[0][0] - w[1][0]).abs() > 1.5 && (w[0][1] - w[1][1]).abs() > 1.5 {
                q.diagonal += 1;
            }
        }
        let c = &p.connections[k];
        for (j, id) in ids.iter().enumerate() {
            if *id == c.a.comp || *id == c.b.comp {
                continue;
            }
            if v.windows(2).any(|w| seg_hits(w[0], w[1], &rects[j], 1.0) || seg_hits(w[0], w[1], &labels[j], 0.0)) {
                q.line_box += 1;
            }
        }
        for pb in paths.iter().skip(k + 1).flatten() {
            for s in v.windows(2) {
                for t in pb.0.windows(2) {
                    if seg_cross(s[0], s[1], t[0], t[1]) {
                        q.line_line += 1;
                    }
                }
            }
        }
    }
    q
}

// ---------------------------------------------------------------------------------------------
// orthogonal (90°) connection routing
// ---------------------------------------------------------------------------------------------

fn seg_collinear_overlap(a1: [f32; 2], a2: [f32; 2], b1: [f32; 2], b2: [f32; 2]) -> bool {
    let ah = (a1[1] - a2[1]).abs() < 1.5;
    let bh = (b1[1] - b2[1]).abs() < 1.5;
    if ah && bh {
        if (a1[1] - b1[1]).abs() >= 5.0 {
            return false;
        }
        let lo = a1[0].min(a2[0]).max(b1[0].min(b2[0]));
        let hi = a1[0].max(a2[0]).min(b1[0].max(b2[0]));
        return hi - lo > 2.0;
    }
    let av = (a1[0] - a2[0]).abs() < 1.5;
    let bv = (b1[0] - b2[0]).abs() < 1.5;
    if av && bv {
        if (a1[0] - b1[0]).abs() >= 5.0 {
            return false;
        }
        let lo = a1[1].min(a2[1]).max(b1[1].min(b2[1]));
        let hi = a1[1].max(a2[1]).min(b1[1].max(b2[1]));
        return hi - lo > 2.0;
    }
    false
}

/// Removes duplicate and collinear interior points from an orthogonal polyline `pa -> pts -> pb`.
fn clean_ortho_pts(pa: [f32; 2], pts: Vec<[f32; 2]>, pb: [f32; 2]) -> Vec<[f32; 2]> {
    let mut full: Vec<[f32; 2]> = Vec::with_capacity(pts.len() + 2);
    full.push(pa);
    for q in pts {
        let prev = *full.last().unwrap();
        if (q[0] - prev[0]).abs() + (q[1] - prev[1]).abs() >= 0.5 {
            full.push(q);
        }
    }
    let prev = *full.last().unwrap();
    if (pb[0] - prev[0]).abs() + (pb[1] - prev[1]).abs() >= 0.5 || full.len() == 1 {
        full.push(pb);
    } else {
        *full.last_mut().unwrap() = pb;
    }
    let mut changed = true;
    while changed && full.len() > 2 {
        changed = false;
        let mut next: Vec<[f32; 2]> = Vec::with_capacity(full.len());
        next.push(full[0]);
        for i in 1..full.len() - 1 {
            let p0 = *next.last().unwrap();
            let p1 = full[i];
            let p2 = full[i + 1];
            let same_x = (p0[0] - p1[0]).abs() < 0.5 && (p1[0] - p2[0]).abs() < 0.5;
            let same_y = (p0[1] - p1[1]).abs() < 0.5 && (p1[1] - p2[1]).abs() < 0.5;
            if same_x || same_y {
                changed = true;
            } else {
                next.push(p1);
            }
        }
        next.push(*full.last().unwrap());
        full = next;
    }
    if full.len() <= 2 { vec![] } else { full[1..full.len() - 1].to_vec() }
}

/// Ensures hand-placed waypoints connect to `pa` and `pb` with 90° segments.
fn ortho_hand_pts(pa: [f32; 2], sa: Sd, hand: &[[f32; 2]], pb: [f32; 2], sb: Sd) -> Vec<[f32; 2]> {
    if hand.is_empty() {
        return vec![];
    }
    let mut out: Vec<[f32; 2]> = Vec::with_capacity(hand.len() + 2);
    let first = hand[0];
    if (first[0] - pa[0]).abs() > 1.5 && (first[1] - pa[1]).abs() > 1.5 {
        if sd_is_h(sa) {
            out.push([first[0], pa[1]]);
        } else {
            out.push([pa[0], first[1]]);
        }
    }
    out.extend_from_slice(hand);
    let last = *hand.last().unwrap();
    if (last[0] - pb[0]).abs() > 1.5 && (last[1] - pb[1]).abs() > 1.5 {
        if sd_is_h(sb) {
            out.push([last[0], pb[1]]);
        } else {
            out.push([pb[0], last[1]]);
        }
    }
    clean_ortho_pts(pa, out, pb)
}

/// Preferred box side facing a waypoint `q`, favoring straight alignment when `q` projects onto the box.
fn side_toward_pt(r: &Rc, q: [f32; 2]) -> Sd {
    let in_x = q[0] >= r.l() - 2.0 && q[0] <= r.r() + 2.0;
    let in_y = q[1] >= r.t() - 2.0 && q[1] <= r.b() + 2.0;
    if in_x && !in_y {
        return if q[1] < r.cy { Sd::T } else { Sd::B };
    }
    if in_y && !in_x {
        return if q[0] < r.cx { Sd::L } else { Sd::R };
    }
    facing(r, &Rc { cx: q[0], cy: q[1], w: 0.0, h: 0.0 })
}

fn hits_obstacles(v: &[[f32; 2]], ca: u32, cb: u32, ids: &[u32], rects: &[Rc], labels: &[Rc]) -> usize {
    (0..ids.len())
        .filter(|j| {
            ids[*j] != ca
                && ids[*j] != cb
                && v.windows(2).any(|w| seg_hits(w[0], w[1], &rects[*j], 1.0) || seg_hits(w[0], w[1], &labels[*j], 0.0))
        })
        .count()
}

fn hits_own_box(v: &[[f32; 2]], ra: &Rc, rb: &Rc, sa: Sd, sb: Sd) -> usize {
    if v.len() < 2 {
        return 0;
    }
    let mut bad = 0usize;
    let da = sd_dir(sa);
    let db = sd_dir(sb);
    // First segment must exit outward from `ra`, last segment must approach `rb` from outside.
    let s0 = [v[1][0] - v[0][0], v[1][1] - v[0][1]];
    if s0[0] * da[0] + s0[1] * da[1] < -0.5 {
        bad += 1;
    }
    let last = v.len() - 1;
    let s1 = [v[last - 1][0] - v[last][0], v[last - 1][1] - v[last][1]];
    if s1[0] * db[0] + s1[1] * db[1] < -0.5 {
        bad += 1;
    }
    // Interior segments must not cut through own boxes.
    for (idx, w) in v.windows(2).enumerate() {
        if idx > 0 && seg_hits(w[0], w[1], ra, 1.0) {
            bad += 1;
        }
        if idx + 2 < v.len() && seg_hits(w[0], w[1], rb, 1.0) {
            bad += 1;
        }
    }
    bad
}

fn natural_side_pairs(ra: &Rc, rb: &Rc) -> [(Sd, Sd); 4] {
    let (dx, dy) = (rb.cx - ra.cx, rb.cy - ra.cy);
    let (ha, hb) = if dx >= 0.0 { (Sd::R, Sd::L) } else { (Sd::L, Sd::R) };
    let (va, vb) = if dy >= 0.0 { (Sd::B, Sd::T) } else { (Sd::T, Sd::B) };
    [(ha, hb), (va, vb), (ha, vb), (va, hb)]
}

/// Generates strictly orthogonal (90°) candidate interior waypoint lists from `pa` (exiting `sa`)
/// to `pb` (entering `sb`).
fn ortho_candidates(pa: [f32; 2], sa: Sd, pb: [f32; 2], sb: Sd, xs: &[f32], ys: &[f32]) -> Vec<Vec<[f32; 2]>> {
    let mut cands: Vec<Vec<[f32; 2]>> = vec![];
    let da = sd_dir(sa);
    let db = sd_dir(sb);
    let ah = sd_is_h(sa);
    let bh = sd_is_h(sb);
    let stub = 18.0f32;

    let near = |v: &[f32], center: f32, limit: usize| -> Vec<f32> {
        let mut w = v.to_vec();
        w.sort_by(|p, q| (p - center).abs().partial_cmp(&(q - center).abs()).unwrap_or(std::cmp::Ordering::Equal));
        w.truncate(limit);
        w
    };

    if ah && bh {
        // Opposite horizontal straight line (0 bends)
        if sa != sb && (pa[1] - pb[1]).abs() <= 0.5 && (pb[0] - pa[0]) * da[0] > 0.0 {
            cands.push(vec![]);
        }
        // Z-routes (2 bends) and same-side U-routes (2 bends)
        let mx = 0.5 * (pa[0] + pb[0]);
        let mut x_cands: Vec<f32> = vec![
            mx,
            mx - 12.0,
            mx + 12.0,
            mx - 24.0,
            mx + 24.0,
            pa[0] + 0.35 * (pb[0] - pa[0]),
            pa[0] + 0.65 * (pb[0] - pa[0]),
        ];
        if sa == sb {
            let ext = if sa == Sd::L { pa[0].min(pb[0]) - stub } else { pa[0].max(pb[0]) + stub };
            x_cands.push(ext);
            x_cands.push(ext + da[0] * 12.0);
            x_cands.push(ext + da[0] * 24.0);
        }
        for x in near(xs, mx, 10) {
            x_cands.push(x);
            x_cands.push(x - 10.0);
            x_cands.push(x + 10.0);
        }
        for x in x_cands {
            let ok_a = (x - pa[0]) * da[0] >= 4.0;
            let ok_b = (x - pb[0]) * db[0] >= 4.0;
            if ok_a && ok_b {
                cands.push(vec![[x, pa[1]], [x, pb[1]]]);
            }
        }
        // 4-bend detours around blocking boxes via open horizontal corridors
        let x1 = pa[0] + da[0] * stub;
        let x2 = pb[0] + db[0] * stub;
        let my = 0.5 * (pa[1] + pb[1]);
        for y in near(ys, my, 12) {
            cands.push(vec![[x1, pa[1]], [x1, y], [x2, y], [x2, pb[1]]]);
            cands.push(vec![[x1, pa[1]], [x1, y - 10.0], [x2, y - 10.0], [x2, pb[1]]]);
            cands.push(vec![[x1, pa[1]], [x1, y + 10.0], [x2, y + 10.0], [x2, pb[1]]]);
        }
    } else if !ah && !bh {
        // Opposite vertical straight line (0 bends)
        if sa != sb && (pa[0] - pb[0]).abs() <= 0.5 && (pb[1] - pa[1]) * da[1] > 0.0 {
            cands.push(vec![]);
        }
        // Z-routes (2 bends) and same-side U-routes (2 bends)
        let my = 0.5 * (pa[1] + pb[1]);
        let mut y_cands: Vec<f32> = vec![
            my,
            my - 12.0,
            my + 12.0,
            my - 24.0,
            my + 24.0,
            pa[1] + 0.35 * (pb[1] - pa[1]),
            pa[1] + 0.65 * (pb[1] - pa[1]),
        ];
        if sa == sb {
            let ext = if sa == Sd::T { pa[1].min(pb[1]) - stub } else { pa[1].max(pb[1]) + stub };
            y_cands.push(ext);
            y_cands.push(ext + da[1] * 12.0);
            y_cands.push(ext + da[1] * 24.0);
        }
        for y in near(ys, my, 10) {
            y_cands.push(y);
            y_cands.push(y - 10.0);
            y_cands.push(y + 10.0);
        }
        for y in y_cands {
            let ok_a = (y - pa[1]) * da[1] >= 4.0;
            let ok_b = (y - pb[1]) * db[1] >= 4.0;
            if ok_a && ok_b {
                cands.push(vec![[pa[0], y], [pb[0], y]]);
            }
        }
        // 4-bend detours around blocking boxes via open vertical corridors
        let y1 = pa[1] + da[1] * stub;
        let y2 = pb[1] + db[1] * stub;
        let mx = 0.5 * (pa[0] + pb[0]);
        for x in near(xs, mx, 12) {
            cands.push(vec![[pa[0], y1], [x, y1], [x, y2], [pb[0], y2]]);
            cands.push(vec![[pa[0], y1], [x - 10.0, y1], [x - 10.0, y2], [pb[0], y2]]);
            cands.push(vec![[pa[0], y1], [x + 10.0, y1], [x + 10.0, y2], [pb[0], y2]]);
        }
    } else if ah && !bh {
        // L-route (1 bend): exit A horizontally, turn 90° vertically into B
        let corner = [pb[0], pa[1]];
        if (corner[0] - pa[0]) * da[0] >= 2.0 && (corner[1] - pb[1]) * db[1] >= 2.0 {
            cands.push(vec![corner]);
        }
        // 3-bend detours: exit A to vertical corridor x, then horizontal corridor y, then into B
        let mx = 0.5 * (pa[0] + pb[0]);
        let my = 0.5 * (pa[1] + pb[1]);
        let mut x_cands = near(xs, mx, 8);
        x_cands.push(pa[0] + da[0] * stub);
        let mut y_cands = near(ys, my, 8);
        y_cands.push(pb[1] + db[1] * stub);
        for &x in &x_cands {
            if (x - pa[0]) * da[0] < 4.0 {
                continue;
            }
            for &y in &y_cands {
                if (y - pb[1]) * db[1] < 4.0 {
                    continue;
                }
                cands.push(vec![[x, pa[1]], [x, y], [pb[0], y]]);
            }
        }
    } else {
        // L-route (1 bend): exit A vertically, turn 90° horizontally into B
        let corner = [pa[0], pb[1]];
        if (corner[1] - pa[1]) * da[1] >= 2.0 && (corner[0] - pb[0]) * db[0] >= 2.0 {
            cands.push(vec![corner]);
        }
        // 3-bend detours: exit A to horizontal corridor y, then vertical corridor x, then into B
        let mx = 0.5 * (pa[0] + pb[0]);
        let my = 0.5 * (pa[1] + pb[1]);
        let mut y_cands = near(ys, my, 8);
        y_cands.push(pa[1] + da[1] * stub);
        let mut x_cands = near(xs, mx, 8);
        x_cands.push(pb[0] + db[0] * stub);
        for &y in &y_cands {
            if (y - pa[1]) * da[1] < 4.0 {
                continue;
            }
            for &x in &x_cands {
                if (x - pb[0]) * db[0] < 4.0 {
                    continue;
                }
                cands.push(vec![[pa[0], y], [x, y], [x, pb[1]]]);
            }
        }
    }

    // Fallback: guarantee at least one orthogonal route even in degenerate tight layouts.
    if cands.is_empty() {
        if ah && bh {
            let mx = 0.5 * (pa[0] + pb[0]);
            cands.push(vec![[mx, pa[1]], [mx, pb[1]]]);
        } else if !ah && !bh {
            let my = 0.5 * (pa[1] + pb[1]);
            cands.push(vec![[pa[0], my], [pb[0], my]]);
        } else if ah {
            cands.push(vec![[pb[0], pa[1]]]);
        } else {
            cands.push(vec![[pa[0], pb[1]]]);
        }
    }
    cands
}

/// Routes all connections orthogonally (horizontal and vertical segments turning at 90° angles),
/// choosing clean box attachment sides and non-overlapping port positions, avoiding component
/// boxes and labels, and offsetting parallel channels. Preserves deliberate hand-placed waypoints.
pub fn route(p: &mut Project) {
    let n_comp = p.components.len();
    let n_conn = p.connections.len();
    if n_comp == 0 || n_conn == 0 {
        return;
    }
    let ids: Vec<u32> = p.components.iter().map(|c| c.id).collect();
    let id_to_idx: HashMap<u32, usize> = ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
    let mut rects: Vec<Rc> = p.components.iter().map(rect_of).collect();
    let mut labels: Vec<Rc> = p.components.iter().map(name_rect).collect();

    // Record which connections arrived with deliberate hand-placed waypoints (from `layout_hand`).
    let hand_pts: Vec<Option<Vec<[f32; 2]>>> =
        p.connections.iter().map(|c| if c.pts.is_empty() { None } else { Some(c.pts.clone()) }).collect();

    // Phase 1: Choose attachment sides `(sa, sb)` for every connection.
    let mut chosen_sides: Vec<Option<(Sd, Sd)>> = vec![None; n_conn];
    for k in 0..n_conn {
        let c = &p.connections[k];
        let (Some(&ia), Some(&ib)) = (id_to_idx.get(&c.a.comp), id_to_idx.get(&c.b.comp)) else { continue };
        if ia == ib {
            continue;
        }
        let (ra, rb) = (rects[ia], rects[ib]);
        if let Some(hp) = &hand_pts[k] {
            let sa = side_toward_pt(&ra, hp[0]);
            let sb = side_toward_pt(&rb, *hp.last().unwrap());
            chosen_sides[k] = Some((sa, sb));
            continue;
        }
        let (dx, dy) = (rb.cx - ra.cx, rb.cy - ra.cy);
        let y_lo = ra.t().max(rb.t()) + 6.0;
        let y_hi = ra.b().min(rb.b()) - 6.0;
        let x_lo = ra.l().max(rb.l()) + 6.0;
        let x_hi = ra.r().min(rb.r()) - 6.0;

        // Straight horizontal or vertical alignment when boxes face each other directly.
        if y_lo <= y_hi && dx.abs() > 0.5 * (ra.w + rb.w) {
            let pair = if dx >= 0.0 { (Sd::R, Sd::L) } else { (Sd::L, Sd::R) };
            let y_mid = (0.5 * (y_lo + y_hi)).clamp(ra.t() + 6.0, ra.b() - 6.0);
            let pa = [if pair.0 == Sd::R { ra.r() } else { ra.l() }, y_mid];
            let pb = [if pair.1 == Sd::L { rb.l() } else { rb.r() }, y_mid];
            if hits_obstacles(&[pa, pb], c.a.comp, c.b.comp, &ids, &rects, &labels) == 0 {
                chosen_sides[k] = Some(pair);
                continue;
            }
        }
        if x_lo <= x_hi && dy.abs() > 0.5 * (ra.h + rb.h) {
            let pair = if dy >= 0.0 { (Sd::B, Sd::T) } else { (Sd::T, Sd::B) };
            let x_mid = (0.5 * (x_lo + x_hi)).clamp(ra.l() + 6.0, ra.r() - 6.0);
            let pa = [x_mid, if pair.0 == Sd::B { ra.b() } else { ra.t() }];
            let pb = [x_mid, if pair.1 == Sd::T { rb.t() } else { rb.b() }];
            if hits_obstacles(&[pa, pb], c.a.comp, c.b.comp, &ids, &rects, &labels) == 0 {
                chosen_sides[k] = Some(pair);
                continue;
            }
        }

        // Offset in both X and Y: score the 4 natural side pairs (Z-H, Z-V, L-HV, L-VH).
        let pairs = natural_side_pairs(&ra, &rb);
        let mut best_pair = pairs[0];
        let mut best_score = f32::INFINITY;
        for (idx_p, (sa, sb)) in pairs.into_iter().enumerate() {
            let pa = side_pt(&ra, sa, 0.5);
            let pb = side_pt(&rb, sb, 0.5);
            let da = sd_dir(sa);
            let db = sd_dir(sb);
            let pts: Vec<[f32; 2]> = match (sd_is_h(sa), sd_is_h(sb)) {
                (true, true) => {
                    let mx = 0.5 * (pa[0] + pb[0]);
                    if (mx - pa[0]) * da[0] < 4.0 || (mx - pb[0]) * db[0] < 4.0 {
                        continue;
                    }
                    vec![[mx, pa[1]], [mx, pb[1]]]
                }
                (false, false) => {
                    let my = 0.5 * (pa[1] + pb[1]);
                    if (my - pa[1]) * da[1] < 4.0 || (my - pb[1]) * db[1] < 4.0 {
                        continue;
                    }
                    vec![[pa[0], my], [pb[0], my]]
                }
                (true, false) => {
                    let corner = [pb[0], pa[1]];
                    if (corner[0] - pa[0]) * da[0] < 10.0 || (corner[1] - pb[1]) * db[1] < 10.0 {
                        continue;
                    }
                    vec![corner]
                }
                (false, true) => {
                    let corner = [pa[0], pb[1]];
                    if (corner[1] - pa[1]) * da[1] < 10.0 || (corner[0] - pb[0]) * db[0] < 10.0 {
                        continue;
                    }
                    vec![corner]
                }
            };
            let mut v = Vec::with_capacity(pts.len() + 2);
            v.push(pa);
            v.extend_from_slice(&pts);
            v.push(pb);
            let hits = hits_obstacles(&v, c.a.comp, c.b.comp, &ids, &rects, &labels);
            let own = hits_own_box(&v, &ra, &rb, sa, sb);
            // Slight flow-direction bias so horizontal chains prefer H-exits and vertical stacks V-exits.
            let dir_bias = match idx_p {
                0 if dx.abs() > 1.3 * dy.abs() => -6.0,
                1 if dy.abs() > 1.3 * dx.abs() => -6.0,
                _ => 0.0,
            };
            let score = 1000.0 * (hits + own) as f32 + 10.0 * pts.len() as f32 + 0.08 * path_len(&v) + dir_bias;
            if score < best_score {
                best_score = score;
                best_pair = (sa, sb);
            }
        }
        chosen_sides[k] = Some(best_pair);
    }

    // Phase 1b: Align facing multi-wire pairs (up to 100 px offset) + match their facing
    // widths/heights, propagate along straight chains, then snap slightly misaligned single-wire
    // facing pairs (up to 48 px offset) when unobstructed and without breaking existing straight lines.
    let sidx = |s: Sd| match s {
        Sd::L => 0u8,
        Sd::R => 1,
        Sd::T => 2,
        Sd::B => 3,
    };
    let is_opposite =
        |a: Sd, b: Sd| matches!((a, b), (Sd::L, Sd::R) | (Sd::R, Sd::L) | (Sd::T, Sd::B) | (Sd::B, Sd::T));
    {
        let mut side_total: HashMap<(usize, u8), usize> = HashMap::new();
        let mut pair_cnt: BTreeMap<(usize, u8, usize, u8), usize> = BTreeMap::new();
        let mut axis_nbrs: Vec<Vec<(usize, bool)>> = vec![vec![]; n_comp]; // (neighbor_idx, is_vertical_edge)
        for k in 0..n_conn {
            let Some((sa, sb)) = chosen_sides[k] else { continue };
            let c = &p.connections[k];
            let (ia, ib) = (id_to_idx[&c.a.comp], id_to_idx[&c.b.comp]);
            *side_total.entry((ia, sidx(sa))).or_default() += 1;
            *side_total.entry((ib, sidx(sb))).or_default() += 1;
            if hand_pts[k].is_none() && is_opposite(sa, sb) {
                let vert = !sd_is_h(sa);
                if !axis_nbrs[ia].contains(&(ib, vert)) {
                    axis_nbrs[ia].push((ib, vert));
                }
                if !axis_nbrs[ib].contains(&(ia, vert)) {
                    axis_nbrs[ib].push((ia, vert));
                }
                let key = if (ia, sidx(sa)) <= (ib, sidx(sb)) {
                    (ia, sidx(sa), ib, sidx(sb))
                } else {
                    (ib, sidx(sb), ia, sidx(sa))
                };
                *pair_cnt.entry(key).or_default() += 1;
            }
        }

        let aligned_other_count = |idx: usize, skip: usize, vertical: bool, rects: &[Rc]| -> usize {
            axis_nbrs[idx]
                .iter()
                .filter(|&&(nb, v)| {
                    v == vertical
                        && nb != skip
                        && if vertical {
                            (rects[nb].cx - rects[idx].cx).abs() <= 2.0
                        } else {
                            (rects[nb].cy - rects[idx].cy).abs() <= 2.0
                        }
                })
                .count()
        };

        let no_clash = |idx: usize, cand_r: &Rc, rects: &[Rc], labels: &[Rc]| -> bool {
            let cand_lbl = Rc { cx: cand_r.cx, cy: cand_r.b() + 11.0, w: labels[idx].w, h: labels[idx].h };
            !(0..n_comp).any(|j| {
                j != idx
                    && (rects[j].overlaps(cand_r, 16.0)
                        || labels[j].overlaps(cand_r, 2.0)
                        || rects[j].overlaps(&cand_lbl, 2.0)
                        || labels[j].overlaps(&cand_lbl, 2.0))
            })
        };

        let apply_rect = |idx: usize, cand_r: Rc, p: &mut Project, rects: &mut [Rc], labels: &mut [Rc]| {
            p.components[idx].pos = [cand_r.cx, cand_r.cy];
            if (cand_r.w - rects[idx].w).abs() > 0.5 || (cand_r.h - rects[idx].h).abs() > 0.5 {
                p.components[idx].size = Some([cand_r.w, cand_r.h]);
            }
            rects[idx] = cand_r;
            labels[idx] = Rc { cx: cand_r.cx, cy: cand_r.b() + 11.0, w: labels[idx].w, h: labels[idx].h };
        };

        // 1) Multi-wire facing pairs (`cnt >= 2`, center offset up to 100 px) + chain propagation.
        let mut multi_pairs: Vec<((usize, u8, usize, u8), usize)> =
            pair_cnt.iter().filter(|&(_, &cnt)| cnt >= 2).map(|(&k, &cnt)| (k, cnt)).collect();
        multi_pairs.sort_by_key(|&(_, cnt)| std::cmp::Reverse(cnt));
        for ((ia, sa_u, ib, sb_u), cnt) in multi_pairs {
            let dedicated = side_total[&(ia, sa_u)] == cnt && side_total[&(ib, sb_u)] == cnt;
            let vertical = sa_u >= 2; // Top <-> Bottom: align cx & match width; Left <-> Right: align cy & match height
            let (ra, rb) = (rects[ia], rects[ib]);
            let (la, lb) = if vertical { (ra.w, rb.w) } else { (ra.h, rb.h) };
            let (lo_l, hi_l) = (la.min(lb), la.max(lb));
            let center_diff = if vertical { (ra.cx - rb.cx).abs() } else { (ra.cy - rb.cy).abs() };
            let can_resize = hi_l <= 160.0 && (dedicated || hi_l <= 1.8 * lo_l.max(1.0));
            if center_diff > 100.0 {
                continue;
            }
            if center_diff < 0.5 && (!can_resize || (la - lb).abs() < 0.5) {
                continue;
            }
            // Prefer moving the box with fewer already-aligned neighbors on this axis (tie-break: smaller degree/size).
            let ca = (aligned_other_count(ia, ib, vertical, &rects), axis_nbrs[ia].len(), (la * 10.0) as i32);
            let cb = (aligned_other_count(ib, ia, vertical, &rects), axis_nbrs[ib].len(), (lb * 10.0) as i32);
            let order = if ca <= cb { [(ia, ib), (ib, ia)] } else { [(ib, ia), (ia, ib)] };
            let mut moved_pair: Option<(usize, usize, f32)> = None;
            for (move_i, ref_i) in order {
                let mut cand_r = rects[move_i];
                let old_coord = if vertical { cand_r.cx } else { cand_r.cy };
                let target_coord = if vertical { rects[ref_i].cx } else { rects[ref_i].cy };
                if vertical {
                    cand_r.cx = target_coord;
                    if can_resize && cand_r.w < hi_l {
                        cand_r.w = hi_l;
                    }
                } else {
                    cand_r.cy = target_coord;
                    if can_resize && cand_r.h < hi_l {
                        cand_r.h = hi_l;
                    }
                }
                if no_clash(move_i, &cand_r, &rects, &labels) {
                    apply_rect(move_i, cand_r, p, &mut rects, &mut labels);
                    moved_pair = Some((move_i, ref_i, old_coord));
                    // Also grow `ref_i` if `ref_i` was the narrower/shorter one.
                    let ref_len = if vertical { rects[ref_i].w } else { rects[ref_i].h };
                    if can_resize && ref_len < hi_l {
                        let mut ref_cand = rects[ref_i];
                        if vertical {
                            ref_cand.w = hi_l;
                        } else {
                            ref_cand.h = hi_l;
                        }
                        if no_clash(ref_i, &ref_cand, &rects, &labels) {
                            apply_rect(ref_i, ref_cand, p, &mut rects, &mut labels);
                        }
                    }
                    break;
                }
            }
            // Propagate the coordinate snap along straight 1-to-1 chains attached to the moved box
            // (e.g. Vdc -> Inverter -> Motor when Inverter snaps down to Motor's Y).
            if let Some((mut cur, mut prev, mut prev_old_coord)) = moved_pair {
                let target_coord = if vertical { rects[cur].cx } else { rects[cur].cy };
                for _hop in 0..4 {
                    let next_opt = axis_nbrs[cur].iter().copied().find(|&(nb, v)| {
                        if v != vertical || nb == prev {
                            return false;
                        }
                        let nb_coord = if vertical { rects[nb].cx } else { rects[nb].cy };
                        let was_aligned =
                            (nb_coord - prev_old_coord).abs() <= 24.0 || (nb_coord - target_coord).abs() <= 48.0;
                        was_aligned
                            && (nb_coord - target_coord).abs() > 0.5
                            && aligned_other_count(nb, cur, vertical, &rects) == 0
                    });
                    let Some((nb, _)) = next_opt else { break };
                    let nb_old = if vertical { rects[nb].cx } else { rects[nb].cy };
                    let mut cand_r = rects[nb];
                    if vertical {
                        cand_r.cx = target_coord;
                    } else {
                        cand_r.cy = target_coord;
                    }
                    if no_clash(nb, &cand_r, &rects, &labels) {
                        apply_rect(nb, cand_r, p, &mut rects, &mut labels);
                        prev = cur;
                        cur = nb;
                        prev_old_coord = nb_old;
                    } else {
                        break;
                    }
                }
            }
        }

        // 2) Single-wire facing pairs with small offset (`1 < diff <= 48` px): snap the less-constrained
        // box when it has no other aligned neighbor on that axis and causes zero overlaps.
        for _pass in 0..2 {
            for (&(ia, sa_u, ib, _sb_u), &cnt) in &pair_cnt {
                if cnt != 1 {
                    continue;
                }
                let vertical = sa_u >= 2;
                let diff =
                    if vertical { (rects[ia].cx - rects[ib].cx).abs() } else { (rects[ia].cy - rects[ib].cy).abs() };
                if diff <= 1.0 || diff > 48.0 {
                    continue;
                }
                let aa = aligned_other_count(ia, ib, vertical, &rects);
                let ab = aligned_other_count(ib, ia, vertical, &rects);
                let order = if (aa, axis_nbrs[ia].len()) <= (ab, axis_nbrs[ib].len()) {
                    [(ia, ib, aa), (ib, ia, ab)]
                } else {
                    [(ib, ia, ab), (ia, ib, aa)]
                };
                for (move_i, ref_i, aligned_others) in order {
                    if aligned_others > 0 {
                        continue;
                    }
                    let mut cand_r = rects[move_i];
                    if vertical {
                        cand_r.cx = rects[ref_i].cx;
                    } else {
                        cand_r.cy = rects[ref_i].cy;
                    }
                    if no_clash(move_i, &cand_r, &rects, &labels) {
                        apply_rect(move_i, cand_r, p, &mut rects, &mut labels);
                        break;
                    }
                }
            }
        }
    }

    // Open vertical and horizontal corridors beside all boxes.
    let m = 20.0f32;
    let mut xs: Vec<f32> = rects.iter().flat_map(|r| [r.l() - m, r.r() + m]).collect();
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    xs.dedup_by(|a, b| (*a - *b).abs() < 6.0);
    let mut ys: Vec<f32> = rects.iter().flat_map(|r| [r.t() - m, r.b() + m + 18.0]).collect();
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ys.dedup_by(|a, b| (*a - *b).abs() < 6.0);

    // Phase 2: Group connections per `(comp_idx, side)` and assign non-overlapping `order` values.
    // Entry: (conn_idx, end_idx 0|1, desired_coord, secondary_sort_key)
    let mut groups: BTreeMap<(usize, u8), Vec<(usize, usize, f32, f32)>> = BTreeMap::new();
    for k in 0..n_conn {
        let Some((sa, sb)) = chosen_sides[k] else { continue };
        let c = &p.connections[k];
        let (ia, ib) = (id_to_idx[&c.a.comp], id_to_idx[&c.b.comp]);
        let (ra, rb) = (rects[ia], rects[ib]);
        let ta = hand_pts[k].as_ref().map(|v| v[0]).unwrap_or([rb.cx, rb.cy]);
        let tb = hand_pts[k].as_ref().map(|v| *v.last().unwrap()).unwrap_or([ra.cx, ra.cy]);
        let key_of = |s: Sd, q: [f32; 2], r: &Rc| -> (f32, f32) {
            if sd_is_h(s) {
                let sec = if s == Sd::R { q[0] - r.r() } else { r.l() - q[0] };
                (q[1], sec)
            } else {
                let sec = if s == Sd::B { q[1] - r.b() } else { r.t() - q[1] };
                (q[0], sec)
            }
        };
        let (ka1, ka2) = key_of(sa, ta, &ra);
        let (kb1, kb2) = key_of(sb, tb, &rb);
        groups.entry((ia, sidx(sa))).or_default().push((k, 0, ka1, ka2));
        groups.entry((ib, sidx(sb))).or_default().push((k, 1, kb1, kb2));
    }

    let mut orders: Vec<[f32; 2]> = vec![[0.5, 0.5]; n_conn];
    let mut side_members: BTreeMap<(usize, u8), Vec<(usize, usize)>> = BTreeMap::new();
    for ((ci, sd_u8), mut v) in groups {
        let r = rects[ci];
        let is_h = sd_u8 < 2;
        let (start, len) = if is_h { (r.t(), r.h) } else { (r.l(), r.w) };
        let pad = (0.08 * len).clamp(6.0, 14.0).min(0.4 * len);
        let (lo, hi) = (start + pad, start + len - pad);
        v.sort_by(|a, b| {
            a.2.partial_cmp(&b.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
        });
        side_members.insert((ci, sd_u8), v.iter().map(|x| (x.0, x.1)).collect());
        let m = v.len();
        if m == 1 {
            let (k, end, desired, _) = v[0];
            let has_hand = hand_pts[k].is_some();
            let o_des = ((desired - start) / len.max(1e-6)).clamp(0.08, 0.92);
            let center_coord = start + 0.5 * len;
            let o = if (desired - center_coord).abs() < 1.5 {
                0.5
            } else if has_hand && desired >= lo - 2.0 && desired <= hi + 2.0 {
                o_des
            } else if desired >= lo && desired <= hi && (len >= 160.0 || (o_des - 0.5).abs() <= 0.30) {
                o_des
            } else {
                0.5
            };
            orders[k][end] = o;
        } else if len >= 160.0 {
            // Wide/tall bus box: align each port close to its target with non-overlapping separation.
            let desired: Vec<f32> = v.iter().map(|x| x.2.clamp(lo, hi)).collect();
            let weights = vec![1.0f32; m];
            let min_sep = ((hi - lo) / (m as f32)).min(14.0).max(2.0);
            let seps = vec![min_sep; m - 1];
            let mut placed = place_col(&desired, &weights, &seps);
            if let Some(&last_y) = placed.last()
                && last_y > hi
            {
                let shift = last_y - hi;
                for y in placed.iter_mut() {
                    *y -= shift;
                }
            }
            if let Some(&first_y) = placed.first()
                && first_y < lo
            {
                let shift = lo - first_y;
                for y in placed.iter_mut() {
                    *y += shift;
                }
            }
            for ((k, end, _, _), y) in v.into_iter().zip(placed) {
                orders[k][end] = ((y.clamp(lo, hi) - start) / len.max(1e-6)).clamp(0.06, 0.94);
            }
        } else {
            for (idx, (k, end, _, _)) in v.into_iter().enumerate() {
                orders[k][end] = (idx as f32 + 1.0) / (m as f32 + 1.0);
            }
        }
    }

    // Phase 2b: Snap ports on wider/taller (or less-crowded) facing sides directly to their
    // facing partner's port world X/Y when it fits inside [0.12, 0.88] without colliding or
    // crossing neighboring ports on that side.
    for _pass in 0..2 {
        for (&(ci, sd_u8), members) in &side_members {
            let r = rects[ci];
            let is_h = sd_u8 < 2;
            let (start, len) = if is_h { (r.t(), r.h) } else { (r.l(), r.w) };
            let m = members.len();
            for pos_idx in 0..m {
                let (k, end_a) = members[pos_idx];
                if hand_pts[k].is_some() {
                    continue;
                }
                let Some((sa0, sb0)) = chosen_sides[k] else { continue };
                let (sa, sb) = if end_a == 0 { (sa0, sb0) } else { (sb0, sa0) };
                if !is_opposite(sa, sb) {
                    continue;
                }
                let end_b = 1 - end_a;
                let c = &p.connections[k];
                let cj = id_to_idx[if end_b == 0 { &c.a.comp } else { &c.b.comp }];
                let rb = rects[cj];
                let len_b = if is_h { rb.h } else { rb.w };
                let m_b = side_members.get(&(cj, sidx(sb))).map_or(1, |v| v.len());
                // Only pull the wider/taller side (or a single-wire side facing a multi-wire side).
                if !(len > len_b + 0.5 || ((len - len_b).abs() <= 0.5 && m < m_b)) {
                    continue;
                }
                let pb = side_pt(&rb, sb, orders[k][end_b]);
                let target = if is_h { pb[1] } else { pb[0] };
                let o_new = (target - start) / len.max(1e-6);
                if !(0.12..=0.88).contains(&o_new) {
                    continue;
                }
                // Check separation and monotone ordering against adjacent ports on `(ci, sd_u8)`.
                let prev_ok = if pos_idx > 0 {
                    let (pk, pe) = members[pos_idx - 1];
                    let prev_coord = start + orders[pk][pe] * len;
                    target >= prev_coord + 10.0
                } else {
                    true
                };
                let next_ok = if pos_idx + 1 < m {
                    let (nk, ne) = members[pos_idx + 1];
                    let next_coord = start + orders[nk][ne] * len;
                    target <= next_coord - 10.0
                } else {
                    true
                };
                if prev_ok && next_ok {
                    orders[k][end_a] = o_new;
                }
            }
        }
    }

    // Apply `ends` and `auto_sides = false` to all valid connections.
    for k in 0..n_conn {
        if let Some((sa, sb)) = chosen_sides[k] {
            p.connections[k].auto_sides = false;
            p.connections[k].ends = Some([
                InterfacePlace { side: side_from_sd(sa), order: orders[k][0] },
                InterfacePlace { side: side_from_sd(sb), order: orders[k][1] },
            ]);
        }
    }

    // Phase 3: Compute strictly orthogonal `pts` for every connection (2 rounds for channel de-confliction).
    let mut current_paths: Vec<Option<Vec<[f32; 2]>>> = vec![None; n_conn];
    for k in 0..n_conn {
        let Some((sa, sb)) = chosen_sides[k] else { continue };
        let c = &p.connections[k];
        let (ia, ib) = (id_to_idx[&c.a.comp], id_to_idx[&c.b.comp]);
        let pa = side_pt(&rects[ia], sa, orders[k][0]);
        let pb = side_pt(&rects[ib], sb, orders[k][1]);
        if let Some(hp) = &hand_pts[k] {
            let pts = ortho_hand_pts(pa, sa, hp, pb, sb);
            let mut v = Vec::with_capacity(pts.len() + 2);
            v.push(pa);
            v.extend_from_slice(&pts);
            v.push(pb);
            p.connections[k].pts = pts;
            current_paths[k] = Some(v);
        } else {
            current_paths[k] = Some(vec![pa, pb]);
        }
    }

    for _round in 0..2 {
        let mut changed = false;
        for k in 0..n_conn {
            if hand_pts[k].is_some() {
                continue;
            }
            let Some((sa, sb)) = chosen_sides[k] else { continue };
            let (ca, cb) = (p.connections[k].a.comp, p.connections[k].b.comp);
            let (ia, ib) = (id_to_idx[&ca], id_to_idx[&cb]);
            let (ra, rb) = (rects[ia], rects[ib]);
            let pa = side_pt(&ra, sa, orders[k][0]);
            let pb = side_pt(&rb, sb, orders[k][1]);

            let eval_cand =
                |pa: [f32; 2], sa: Sd, pb: [f32; 2], sb: Sd, raw: &[[f32; 2]]| -> (f32, usize, Vec<[f32; 2]>) {
                    let cleaned = clean_ortho_pts(pa, raw.to_vec(), pb);
                    let mut v = Vec::with_capacity(cleaned.len() + 2);
                    v.push(pa);
                    v.extend_from_slice(&cleaned);
                    v.push(pb);
                    let hits = hits_obstacles(&v, ca, cb, &ids, &rects, &labels);
                    let own = hits_own_box(&v, &ra, &rb, sa, sb);
                    let mut cross = 0usize;
                    let mut col_ov = 0usize;
                    for (i, other_opt) in current_paths.iter().enumerate() {
                        if i == k {
                            continue;
                        }
                        let Some(o) = other_opt else { continue };
                        for s in v.windows(2) {
                            for t in o.windows(2) {
                                if seg_cross(s[0], s[1], t[0], t[1]) {
                                    cross += 1;
                                } else if seg_collinear_overlap(s[0], s[1], t[0], t[1]) {
                                    col_ov += 1;
                                }
                            }
                        }
                    }
                    let score = path_len(&v)
                        + 1000.0 * (hits + own) as f32
                        + 120.0 * col_ov as f32
                        + 30.0 * cross as f32
                        + 12.0 * cleaned.len() as f32;
                    (score, hits + own, cleaned)
                };

            let cands = ortho_candidates(pa, sa, pb, sb, &xs, &ys);
            let mut best_score = f32::INFINITY;
            let mut best_hits = usize::MAX;
            let mut best_pts: Vec<[f32; 2]> = vec![];
            for c_pts in &cands {
                let (sc, h, cleaned) = eval_cand(pa, sa, pb, sb, c_pts);
                if sc < best_score - 1e-3 {
                    best_score = sc;
                    best_hits = h;
                    best_pts = cleaned;
                }
            }

            // Fallback: if chosen side pair still hits a box/label, try the other natural side pairs.
            if best_hits > 0 {
                let mut best_alt: Option<(f32, usize, Sd, Sd, Vec<[f32; 2]>)> = None;
                for (asa, asb) in natural_side_pairs(&ra, &rb) {
                    if (asa, asb) == (sa, sb) {
                        continue;
                    }
                    let apa = side_pt(&ra, asa, 0.5);
                    let apb = side_pt(&rb, asb, 0.5);
                    for c_pts in ortho_candidates(apa, asa, apb, asb, &xs, &ys) {
                        let (sc, h, cleaned) = eval_cand(apa, asa, apb, asb, &c_pts);
                        if h < best_hits && best_alt.as_ref().is_none_or(|b| sc < b.0 - 1e-3) {
                            best_alt = Some((sc, h, asa, asb, cleaned));
                        }
                    }
                }
                if let Some((_, _, asa, asb, cleaned)) = best_alt {
                    chosen_sides[k] = Some((asa, asb));
                    orders[k] = [0.5, 0.5];
                    p.connections[k].ends = Some([
                        InterfacePlace { side: side_from_sd(asa), order: 0.5 },
                        InterfacePlace { side: side_from_sd(asb), order: 0.5 },
                    ]);
                    best_pts = cleaned;
                }
            }

            let (fsa, fsb) = chosen_sides[k].unwrap();
            let fpa = side_pt(&ra, fsa, orders[k][0]);
            let fpb = side_pt(&rb, fsb, orders[k][1]);
            if p.connections[k].pts != best_pts {
                changed = true;
            }
            p.connections[k].pts = best_pts.clone();
            let mut v = Vec::with_capacity(best_pts.len() + 2);
            v.push(fpa);
            v.extend_from_slice(&best_pts);
            v.push(fpb);
            current_paths[k] = Some(v);
        }
        if !changed {
            break;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// component roles and sizes
// ---------------------------------------------------------------------------------------------

/// Lanes, top to bottom.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Lane {
    Ctrl,
    Electric,
    Magnetic,
    Refrig,
    Gas,
    Cfd,
    Shaft,
    Mech,
    Acoustic,
    Heat,
}

fn lane_of(c: &Component) -> Lane {
    let k = c.kind.as_str();
    let interfaces = library::interfaces_of(c);
    if interfaces.iter().all(|x| x.domain == Domain::Signal) || crate::control::is_control(k) || k == "gas_ecu" {
        return Lane::Ctrl;
    }
    if k.starts_with("el_") {
        return Lane::Electric;
    }
    if k.starts_with("mag_") {
        return Lane::Magnetic;
    }
    if k.starts_with("th_") {
        return Lane::Heat;
    }
    if k.starts_with("gas_") {
        return Lane::Gas;
    }
    if k.starts_with("ref_") {
        return Lane::Refrig;
    }
    if k.starts_with("cfd_") || k.starts_with("sph_") {
        return Lane::Cfd;
    }
    if k.starts_with("ac_") || k.starts_with("wbm_") || k.starts_with("duct_") || k == "rayl_radiator" {
        return Lane::Acoustic;
    }
    let d = interfaces.iter().find(|x| x.owner).or(interfaces.first()).map(|x| x.domain).unwrap_or(Domain::Mech);
    match d {
        Domain::Mech | Domain::Vehicle => Lane::Mech,
        Domain::Shaft => Lane::Shaft,
        Domain::Acoustic | Domain::Duct => Lane::Acoustic,
        Domain::Electric => Lane::Electric,
        Domain::Magnetic => Lane::Magnetic,
        Domain::Signal => Lane::Ctrl,
        Domain::Heat => Lane::Heat,
        Domain::Gas => Lane::Gas,
        Domain::Fluid => Lane::Cfd,
        Domain::Refrigerant | Domain::Liquid => Lane::Refrig,
        Domain::Valvetrain => Lane::Mech,
    }
}

fn is_ground(k: &str) -> bool {
    matches!(k, "ground" | "el_ground" | "shaft_ground" | "mag_ground")
}

fn is_sensor_satellite_kind(k: &str) -> bool {
    matches!(
        k,
        "sens_imu"
            | "sens_gps"
            | "sens_camera"
            | "sens_lidar"
            | "sens_radar"
            | "sensor_contact"
            | "relative_probe"
            | "ctl_vision_measure"
            | "ctl_lidar_localize"
    )
}

/// Boundary conditions, loads, supports and probes: they sit beside what they act on.
fn is_satellite_kind(k: &str) -> bool {
    is_sensor_satellite_kind(k)
        || matches!(
            k,
            "fixed_support"
                | "force"
                | "applied_torque"
                | "torque_source"
                | "pressure"
                | "temperature_bc"
                | "heat_flux_bc"
                | "convection_bc"
                | "voltage_bc"
                | "space_charge"
                | "surface_charge"
                | "dielectric_region"
                | "th_temperature"
                | "th_heat_source"
                | "point_probe"
                | "energy_probe"
                | "beam_stress"
                | "el_voltmeter"
                | "el_ammeter"
                | "el_zprobe"
                | "mag_field_probe"
                | "mag_magnet"
                | "gas_mic"
                | "ac_mic"
                | "cfd_probe"
                | "sph_probe"
                | "ac_plane_wave"
                | "ac_source"
                | "gas_source"
                | "gas_setup"
                | "vehicle_driver"
                | "vehicle_terrain"
                | "vehicle_metrics"
                | "motor_speed"
                | "motor_angle"
                | "prescribed_motion"
                | "gas_fuel_injector"
                | "gas_spark_plug"
        )
}

/// Role-based size of a component box (before the line-count growth).
pub fn role_size(c: &Component) -> [f32; 2] {
    let k = c.kind.as_str();
    if is_sensor_satellite_kind(k) {
        return [64.0, 48.0];
    }
    let s: [f32; 2] = match k {
        "ground" | "el_ground" | "shaft_ground" | "mag_ground" | "el_voltmeter" | "el_ammeter" | "el_zprobe"
        | "mag_field_probe" | "mag_flux_probe" | "energy_probe" | "point_probe" | "beam_stress" | "gas_mic"
        | "ac_mic" | "cfd_probe" | "sph_probe" | "fixed_support" | "voltage_bc" | "space_charge" | "surface_charge"
        | "dielectric_region" | "temperature_bc" | "heat_flux_bc" | "convection_bc" | "pressure" | "gas_setup"
        | "vehicle_metrics" => [60.0, 48.0],
        "vehicle_wheeled" | "vehicle_tracked" | "vehicle_json" | "vehicle_custom" | "veh_chassis" => [144.0, 100.0],
        "fe_line" | "fe_shell" | "fe_solid" | "peri_solid" | "granular" | "particle_cloud" => [112.0, 72.0],
        "cfd_domain" | "sph_domain" | "wbm_acoustics" | "ac_domain" | "mag_domain_2d" | "mag_domain_axi"
        | "mag_domain_3d" | "rf_cavity_3d" | "rf_fdtd_3d" | "rf_em_2d" | "rf_antenna" | "rf_tline"
        | "rf_microwave_heating" => [140.0, 96.0],
        "cfd_rotor" | "cfd_body" | "cfd_liquid" | "cfd_particles" | "sph_body" | "sph_liquid" | "sph_inlet" => {
            [92.0, 68.0]
        }
        "gas_cylinder" | "gas_rotary_rotor" => [104.0, 80.0],
        "el_foc" | "el_dc_ctrl" | "el_afe_ctrl" | "el_dab_ctrl" | "el_vhz" | "el_thermostat" | "ctl_pid"
        | "gas_ecu" => [104.0, 64.0],
        "el_inverter3"
        | "el_hbridge"
        | "el_pmsm"
        | "el_induction"
        | "el_dc_motor"
        | "el_battery"
        | "el_saturable_inductor"
        | "el_solenoid"
        | "mag_core"
        | "mag_winding"
        | "ref_compressor"
        | "ref_pump"
        | "ref_turbine"
        | "ref_condenser"
        | "ref_evaporator"
        | "gas_combustor"
        | "gas_compressor"
        | "gas_turbine"
        | "engine"
        | "gearbox"
        | "planetary"
        | "clutch"
        | "hydraulic_actuator"
        | "chem_reactor"
        | "chem_flame"
        | "veh_engine"
        | "veh_driveline"
        | "veh_transmission" => [96.0, 72.0],
        _ => BOX,
    };
    s
}

// ---------------------------------------------------------------------------------------------
// the flow layout
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ik {
    Core,
    Ctrl,
    Sat,
    Dummy,
}

#[derive(Clone, Debug)]
struct It {
    comp: Option<usize>,
    kind: Ik,
    w: f32,
    h: f32,
    lane: f32,
    rank: i32,
    host: Option<usize>,
    above: bool,
    y: f32,
    auth: [f32; 2],
}

const COL_GAP: f32 = 96.0;
const ROW_GAP: f32 = 54.0;

/// Weighted isotonic regression (pool adjacent violators): minimizes Σ w (z - d)² with z non-decreasing.
fn pava(d: &[f32], w: &[f32]) -> Vec<f32> {
    let mut blocks: Vec<(f32, f32, usize)> = vec![]; // (mean, weight, count)
    for i in 0..d.len() {
        blocks.push((d[i], w[i], 1));
        while blocks.len() > 1 && blocks[blocks.len() - 2].0 > blocks[blocks.len() - 1].0 {
            let b = blocks.pop().unwrap();
            let a = blocks.pop().unwrap();
            let ww = a.1 + b.1;
            blocks.push(((a.0 * a.1 + b.0 * b.1) / ww, ww, a.2 + b.2));
        }
    }
    let mut out = vec![];
    for b in blocks {
        out.extend(std::iter::repeat_n(b.0, b.2));
    }
    out
}

/// Places a column of items (in order) as close as possible to their desired `y` with the given separations.
fn place_col(d: &[f32], w: &[f32], sep: &[f32]) -> Vec<f32> {
    let mut off = vec![0.0f32; d.len()];
    for i in 1..d.len() {
        off[i] = off[i - 1] + sep[i - 1];
    }
    let t: Vec<f32> = d.iter().zip(&off).map(|(a, o)| a - o).collect();
    pava(&t, w).iter().zip(&off).map(|(z, o)| z + o).collect()
}

pub struct Flow {
    pub pos: Vec<[f32; 2]>,
    pub pts: Vec<Vec<[f32; 2]>>,
}

/// Lays the model out; `sizes[i]` is the box size of component `i`. Returns centers and bend points.
pub fn flow(p: &Project, sizes: &[[f32; 2]]) -> Flow {
    let n = p.components.len();
    let idx: HashMap<u32, usize> = p.components.iter().enumerate().map(|(i, c)| (c.id, i)).collect();
    let mut nbr: Vec<Vec<usize>> = vec![vec![]; n];
    for c in &p.connections {
        if let (Some(a), Some(b)) = (idx.get(&c.a.comp), idx.get(&c.b.comp))
            && a != b
        {
            if !nbr[*a].contains(b) {
                nbr[*a].push(*b);
            }
            if !nbr[*b].contains(a) {
                nbr[*b].push(*a);
            }
        }
    }
    let lane: Vec<Lane> = p.components.iter().map(lane_of).collect();
    // roles
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Role {
        Core,
        Ctrl,
        Sat,
        GroundHub,
    }
    let mut role = vec![Role::Core; n];
    for i in 0..n {
        let k = p.components[i].kind.as_str();
        role[i] = if is_ground(k) && nbr[i].len() >= 2 {
            Role::GroundHub
        } else if is_ground(k)
            || (is_satellite_kind(k) && if is_sensor_satellite_kind(k) { nbr[i].len() <= 1 } else { nbr[i].len() <= 2 })
        {
            Role::Sat
        } else if lane[i] == Lane::Ctrl && !nbr[i].is_empty() {
            Role::Ctrl
        } else {
            Role::Core
        };
    }
    // a ground that touches a satellite (a motor's stator interface) sits with that satellite
    for i in 0..n {
        if role[i] == Role::GroundHub
            && nbr[i].iter().any(|j| role[*j] == Role::Sat && !is_ground(&p.components[*j].kind))
        {
            role[i] = Role::Sat;
        }
    }
    // a satellite or controller whose neighbours are all non-core needs a host: promote to core
    for _ in 0..3 {
        for i in 0..n {
            if matches!(role[i], Role::Sat | Role::Ctrl) && !nbr[i].iter().any(|j| role[*j] == Role::Core) {
                let k = p.components[i].kind.as_str();
                if !is_ground(k)
                    && !nbr[i].is_empty()
                    && nbr[i].iter().all(|j| matches!(role[*j], Role::Sat | Role::Ctrl | Role::GroundHub))
                {
                    role[i] = Role::Core;
                }
            }
        }
    }
    // core components (connected components of the core graph)
    let mut comp_of: Vec<Option<usize>> = vec![None; n];
    let mut blocks: Vec<Vec<usize>> = vec![];
    for s in 0..n {
        if role[s] != Role::Core || comp_of[s].is_some() {
            continue;
        }
        let b = blocks.len();
        let mut st = vec![s];
        comp_of[s] = Some(b);
        let mut v = vec![];
        while let Some(u) = st.pop() {
            v.push(u);
            for w in &nbr[u] {
                if role[*w] == Role::Core && comp_of[*w].is_none() {
                    comp_of[*w] = Some(b);
                    st.push(*w);
                }
            }
        }
        v.sort();
        blocks.push(v);
    }
    // host block of the others: the block of most of their core neighbours
    let mut block_of: Vec<Option<usize>> = comp_of.clone();
    for i in 0..n {
        if role[i] == Role::Core {
            continue;
        }
        let mut cnt: BTreeMap<usize, usize> = BTreeMap::new();
        for j in &nbr[i] {
            if let Some(b) = comp_of[*j] {
                *cnt.entry(b).or_default() += 1;
            }
        }
        block_of[i] = cnt.iter().max_by_key(|(b, c)| (**c, std::cmp::Reverse(**b))).map(|(b, _)| *b);
    }
    // satellites that touch only other satellites follow them
    for _ in 0..3 {
        for i in 0..n {
            if block_of[i].is_none() && role[i] != Role::Core {
                block_of[i] = nbr[i].iter().find_map(|j| if role[*j] == Role::Sat { block_of[*j] } else { None });
            }
        }
    }
    let mut pos = vec![[0.0f32; 2]; n];
    let mut block_boxes: Vec<(usize, [f32; 4], Vec<(usize, [f32; 2])>, Vec<(usize, Vec<[f32; 2]>)>)> = vec![];
    for (bi, core) in blocks.iter().enumerate() {
        let members: Vec<usize> = (0..n).filter(|i| block_of[*i] == Some(bi)).collect();
        let (placed, bends) =
            layout_block(p, sizes, &nbr, &lane, &members, core, &role.iter().map(|r| *r as u8).collect::<Vec<_>>());
        let (mut x0, mut y0, mut x1, mut y1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (i, q) in &placed {
            x0 = x0.min(q[0] - sizes[*i][0] / 2.0);
            x1 = x1.max(q[0] + sizes[*i][0] / 2.0);
            y0 = y0.min(q[1] - sizes[*i][1] / 2.0);
            y1 = y1.max(q[1] + sizes[*i][1] / 2.0 + 20.0);
        }
        block_boxes.push((bi, [x0, y0, x1, y1], placed, bends));
    }
    // shelf-pack the blocks: biggest first, rows as wide as the biggest block (at least 900)
    let mut pts: Vec<Vec<[f32; 2]>> = vec![vec![]; p.connections.len()];
    let mut done: HashSet<usize> = HashSet::new();
    let mut order: Vec<usize> = (0..block_boxes.len()).collect();
    order.sort_by_key(|k| std::cmp::Reverse(block_boxes[*k].2.len()));
    let max_w = block_boxes.iter().map(|b| b.1[2] - b.1[0]).fold(900.0f32, f32::max);
    let (mut x_cur, mut y_cur, mut row_h) = (0.0f32, 0.0f32, 0.0f32);
    for k in order {
        let (_, bb, placed, bends) = &block_boxes[k];
        let (w, h) = (bb[2] - bb[0], bb[3] - bb[1]);
        if x_cur > 0.0 && x_cur + w > max_w {
            y_cur += row_h + 40.0;
            x_cur = 0.0;
            row_h = 0.0;
        }
        for (i, q) in placed {
            pos[*i] = [q[0] - bb[0] + x_cur, q[1] - bb[1] + y_cur];
            done.insert(*i);
        }
        for (ci, v) in bends {
            pts[*ci] = v.iter().map(|q| [q[0] - bb[0] + x_cur, q[1] - bb[1] + y_cur]).collect();
        }
        x_cur += w + 50.0;
        row_h = row_h.max(h);
    }
    let y_cursor = y_cur + row_h + 40.0;
    // loose components (no host): one row at the bottom
    let mut x_cursor = 0.0f32;
    let loose: Vec<usize> = (0..n).filter(|i| !done.contains(i)).collect();
    for i in loose {
        // the slot is as wide as the box or its name, whichever is wider: the box sits in the middle of it
        let slot = sizes[i][0].max(name_w(&p.components[i].name));
        pos[i] = [x_cursor + slot / 2.0, y_cursor + sizes[i][1] / 2.0];
        x_cursor += slot + 30.0;
    }
    Flow { pos, pts }
}

fn layout_block(
    p: &Project,
    sizes: &[[f32; 2]],
    nbr: &[Vec<usize>],
    lane: &[Lane],
    members: &[usize],
    core: &[usize],
    role_u8: &[u8],
) -> (Vec<(usize, [f32; 2])>, Vec<(usize, Vec<[f32; 2]>)>) {
    // roles as numbers: Core=0, Ctrl=1, Sat=2, GroundHub=3
    let role = |i: usize| role_u8[i];
    let in_core: HashSet<usize> = core.iter().copied().collect();
    // BFS ranks from the leftmost author position
    let auth = |i: usize| p.components[i].pos;
    let start = *core
        .iter()
        .min_by(|a, b| (auth(**a)[0], auth(**a)[1], **a).partial_cmp(&(auth(**b)[0], auth(**b)[1], **b)).unwrap())
        .unwrap();
    let mut rank: HashMap<usize, i32> = HashMap::new();
    rank.insert(start, 0);
    let mut q = std::collections::VecDeque::from([start]);
    while let Some(u) = q.pop_front() {
        let mut ns: Vec<usize> =
            nbr[u].iter().copied().filter(|j| in_core.contains(j) && !rank.contains_key(j)).collect();
        ns.sort_by(|a, b| auth(*a)[1].partial_cmp(&auth(*b)[1]).unwrap());
        for j in ns {
            rank.insert(j, rank[&u] + 1);
            q.push_back(j);
        }
    }
    // controllers: mean rank of their core neighbours; satellites: the rank of their host
    let mut host: HashMap<usize, usize> = HashMap::new();
    let mut follows: HashMap<usize, usize> = HashMap::new();
    let mut sats: Vec<usize> = members.iter().copied().filter(|i| role(*i) == 2).collect();
    sats.sort_by_key(|i| {
        let k = p.components[*i].kind.as_str();
        (is_ground(k), matches!(k, "fixed_support" | "vehicle_terrain"), *i)
    });
    for &i in members {
        if role(i) == 1 {
            let hs: Vec<usize> = nbr[i].iter().copied().filter(|j| in_core.contains(j)).collect();
            if hs.is_empty() {
                continue;
            }
            let m = hs.iter().map(|j| rank[j] as f32).sum::<f32>() / hs.len() as f32;
            rank.insert(i, m.round() as i32);
            host.insert(i, hs[0]);
        }
    }
    for _pass in 0..3 {
        for &i in &sats {
            if host.contains_key(&i) {
                continue;
            }
            let hs: Vec<usize> = nbr[i].iter().copied().filter(|j| in_core.contains(j)).collect();
            if !hs.is_empty() {
                // host: neighbour with the most connections (ties: first)
                let h = *hs.iter().max_by_key(|j| (nbr[**j].len(), std::cmp::Reverse(**j))).unwrap();
                host.insert(i, h);
            } else if let Some(j) = nbr[i].iter().copied().find(|j| role(*j) == 2 && host.contains_key(j)) {
                host.insert(i, host[&j]);
                follows.insert(i, j);
            }
        }
    }
    // slots around the host: supports and grounds below or to the left, loads, sources and probes above
    // or to the right; the left and right sides only where no line of the host arrives from there
    let mut above: HashMap<usize, bool> = HashMap::new();
    let mut side: HashMap<usize, i32> = HashMap::new(); // -1 left, +1 right
    let mut taken: BTreeMap<(usize, u8), bool> = BTreeMap::new();
    for &i in &sats {
        let Some(&h) = host.get(&i) else { continue };
        let k = p.components[i].kind.as_str();
        if let Some(j) = follows.get(&i) {
            if let Some(d) = side.get(j).copied() {
                side.insert(i, d);
                rank.insert(i, rank[j] + d);
            } else {
                above.insert(i, above[j]);
                rank.insert(i, rank[&h]);
            }
            continue;
        }
        let busy_l = nbr[h].iter().any(|j| in_core.contains(j) && rank[j] < rank[&h]);
        let busy_r = nbr[h].iter().any(|j| in_core.contains(j) && rank[j] > rank[&h]);
        let pref_below = is_ground(k) || matches!(k, "fixed_support" | "vehicle_terrain");
        // slots: 0 up, 1 down, 2 left, 3 right
        let order: [u8; 4] = if pref_below { [1, 2, 0, 3] } else { [0, 3, 1, 2] };
        let free = |s: u8, taken: &BTreeMap<(usize, u8), bool>| {
            !taken.contains_key(&(h, s)) && !(s == 2 && busy_l) && !(s == 3 && busy_r)
        };
        let slot = order.iter().copied().find(|s| free(*s, &taken)).unwrap_or(order[0]);
        taken.insert((h, slot), true);
        match slot {
            2 | 3 => {
                let d = if slot == 2 { -1 } else { 1 };
                side.insert(i, d);
                rank.insert(i, rank[&h] + d);
            }
            _ => {
                above.insert(i, slot == 0);
                rank.insert(i, rank[&h]);
            }
        }
    }
    // controllers and satellites without a core neighbour were promoted to core earlier (so are in `core`)
    let hubs: Vec<usize> = members.iter().copied().filter(|i| role(*i) == 3).collect();
    let rmin = rank.values().copied().min().unwrap_or(0);
    let rmax = rank.values().copied().max().unwrap_or(0);
    let ncol = (rmax - rmin + 1) as usize;
    // items
    let mut items: Vec<It> = vec![];
    let mut item_of: HashMap<usize, usize> = HashMap::new();
    for &i in members {
        let Some(&r) = rank.get(&i) else { continue };
        let kind = match role(i) {
            1 => Ik::Ctrl,
            2 if !side.contains_key(&i) => Ik::Sat,
            _ => Ik::Core,
        };
        item_of.insert(i, items.len());
        items.push(It {
            comp: Some(i),
            kind,
            w: sizes[i][0],
            h: sizes[i][1],
            lane: lane[i] as u8 as f32,
            rank: r - rmin,
            host: None,
            above: above.get(&i).copied().unwrap_or(true),
            y: 0.0,
            auth: auth(i),
        });
    }
    for (i, h) in &host {
        if role(*i) == 2
            && !side.contains_key(i)
            && let (Some(a), Some(b)) = (item_of.get(i), item_of.get(h))
        {
            items[*a].host = Some(*b);
            items[*a].lane = items[*b].lane;
        }
    }
    let anchor = |it: usize, items: &Vec<It>| items[it].host.unwrap_or(it);
    // edges between items (via anchors), with dummies for long ones
    let mut edges: Vec<(usize, usize)> = vec![]; // between items (cross-column, after dummies) for ordering & relaxation
    let mut chains: Vec<(usize, Vec<usize>)> = vec![]; // connection index → dummy items from a to b
    for (ci, c) in p.connections.iter().enumerate() {
        let (Some(&ia), Some(&ib)) = (
            p.components.iter().position(|x| x.id == c.a.comp).and_then(|a| item_of.get(&a)),
            p.components.iter().position(|x| x.id == c.b.comp).and_then(|a| item_of.get(&a)),
        ) else {
            continue;
        };
        let (aa, ab) = (anchor(ia, &items), anchor(ib, &items));
        if aa == ab {
            continue;
        }
        let (lo, hi) = if items[aa].rank <= items[ab].rank { (aa, ab) } else { (ab, aa) };
        let mut prev = lo;
        let mut ds: Vec<usize> = vec![];
        for r in items[lo].rank + 1..items[hi].rank {
            let t = (r - items[lo].rank) as f32 / (items[hi].rank - items[lo].rank) as f32;
            let d = items.len();
            items.push(It {
                comp: None,
                kind: Ik::Dummy,
                w: 8.0,
                h: 8.0,
                lane: items[lo].lane + (items[hi].lane - items[lo].lane) * t,
                rank: r,
                host: None,
                above: true,
                y: 0.0,
                auth: [0.0; 2],
            });
            edges.push((prev, d));
            ds.push(d);
            prev = d;
        }
        edges.push((prev, hi));
        let forward = lo == aa;
        if !forward {
            ds.reverse();
        }
        chains.push((ci, ds));
        let _ = ia;
    }
    // satellites hang on their host: edge (host, sat) in the same column for relaxation only
    // columns
    let mut cols: Vec<Vec<usize>> = vec![vec![]; ncol];
    for (k, it) in items.iter().enumerate() {
        if it.kind != Ik::Sat {
            cols[it.rank as usize].push(k);
        }
    }
    for c in cols.iter_mut() {
        c.sort_by(|a, b| {
            (items[*a].lane, items[*a].auth[1]).partial_cmp(&(items[*b].lane, items[*b].auth[1])).unwrap()
        });
    }
    // adjacency between consecutive columns (non-satellite items)
    let mut prev_n: Vec<Vec<usize>> = vec![vec![]; items.len()];
    let mut next_n: Vec<Vec<usize>> = vec![vec![]; items.len()];
    for (a, b) in &edges {
        let (lo, hi) = if items[*a].rank <= items[*b].rank { (*a, *b) } else { (*b, *a) };
        if items[lo].rank == items[hi].rank {
            continue;
        }
        if items[lo].kind != Ik::Sat && items[hi].kind != Ik::Sat {
            next_n[lo].push(hi);
            prev_n[hi].push(lo);
        }
    }
    // barycenter sweeps with the lane as primary key
    let mut posi: Vec<f32> = vec![0.0; items.len()];
    let refresh = |cols: &Vec<Vec<usize>>, posi: &mut Vec<f32>| {
        for c in cols {
            for (k, it) in c.iter().enumerate() {
                posi[*it] = (k as f32 + 0.5) / c.len() as f32;
            }
        }
    };
    refresh(&cols, &mut posi);
    for sweep in 0..16 {
        let down = sweep % 2 == 0;
        let order: Vec<usize> = if down { (1..ncol).collect() } else { (0..ncol.saturating_sub(1)).rev().collect() };
        for c in order {
            let nb = |it: usize| if down { &prev_n[it] } else { &next_n[it] };
            let mut keyed: Vec<(f32, f32, usize)> = cols[c]
                .iter()
                .map(|it| {
                    let ns = nb(*it);
                    let b = if ns.is_empty() {
                        posi[*it]
                    } else {
                        ns.iter().map(|j| posi[*j]).sum::<f32>() / ns.len() as f32
                    };
                    (items[*it].lane, b, *it)
                })
                .collect();
            keyed.sort_by(|a, b| a.partial_cmp(b).unwrap());
            cols[c] = keyed.into_iter().map(|x| x.2).collect();
            refresh(&cols, &mut posi);
        }
    }
    // transposition: swap neighbours in a column while that removes line crossings
    for _ in 0..12 {
        let mut improved = false;
        for c in 0..ncol {
            for k in 0..cols[c].len().saturating_sub(1) {
                let (u, v) = (cols[c][k], cols[c][k + 1]);
                let (lu, lv) = (items[u].lane, items[v].lane);
                if (lu - lv).abs() > 1e-3 && items[u].kind != Ik::Dummy && items[v].kind != Ik::Dummy {
                    continue;
                }
                let cross = |a: usize, b: usize, posi: &Vec<f32>| -> usize {
                    // a above b: pairs of edges to the neighbouring columns that cross
                    let mut n = 0;
                    for (na, nb) in [(&prev_n[a], &prev_n[b]), (&next_n[a], &next_n[b])] {
                        for x in na {
                            for y in nb {
                                if posi[*x] > posi[*y] {
                                    n += 1;
                                }
                            }
                        }
                    }
                    n
                };
                if cross(v, u, &posi) < cross(u, v, &posi) {
                    cols[c].swap(k, k + 1);
                    refresh(&cols, &mut posi);
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    // insert satellites next to their host
    let mut sat_order: Vec<usize> = (0..items.len()).filter(|k| items[*k].kind == Ik::Sat).collect();
    sat_order.sort_by_key(|k| (follows.contains_key(&items[*k].comp.unwrap()), *k));
    for k in sat_order {
        let Some(h) = items[k].host else { continue };
        let c = items[h].rank as usize;
        let at = cols[c].iter().position(|x| *x == h).unwrap();
        // several satellites of one host stack outward
        let mut at2 = at;
        if items[k].above {
            while at2 > 0 && items[cols[c][at2 - 1]].kind == Ik::Sat && items[cols[c][at2 - 1]].host == Some(h) {
                at2 -= 1;
            }
            cols[c].insert(at2, k);
        } else {
            at2 += 1;
            while at2 < cols[c].len() && items[cols[c][at2]].kind == Ik::Sat && items[cols[c][at2]].host == Some(h) {
                at2 += 1;
            }
            cols[c].insert(at2, k);
        }
    }
    // column x
    let mut cw = vec![0.0f32; ncol];
    for it in &items {
        if it.kind != Ik::Dummy {
            let comp = it.comp.unwrap();
            cw[it.rank as usize] = cw[it.rank as usize].max(it.w.max(name_w(&p.components[comp].name) - 24.0));
        }
    }
    let mut cx = vec![0.0f32; ncol];
    let mut x = 0.0;
    for c in 0..ncol {
        cx[c] = x + cw[c].max(8.0) / 2.0;
        x += cw[c].max(8.0) + COL_GAP;
    }
    // y relaxation
    let sep = |a: &It, b: &It| -> f32 {
        let gap = if a.kind == Ik::Dummy || b.kind == Ik::Dummy { 18.0 } else { ROW_GAP };
        (a.h + b.h) / 2.0 + gap
    };
    // all neighbours for relaxation
    let mut adj: Vec<Vec<usize>> = vec![vec![]; items.len()];
    for (a, b) in &edges {
        adj[*a].push(*b);
        adj[*b].push(*a);
    }
    for c in &cols {
        let mut y = 0.0f32;
        for (j, k) in c.iter().enumerate() {
            if j > 0 {
                y += sep(&items[c[j - 1]], &items[*k]);
            }
            let _ = k;
        }
        let tot = y;
        let mut y = -tot / 2.0;
        for (j, k) in c.iter().enumerate() {
            if j > 0 {
                y += sep(&items[c[j - 1]], &items[*k]);
            }
            items[*k].y = y;
        }
    }
    let weight = |it: &It| match it.kind {
        Ik::Core => 4.0,
        Ik::Ctrl => 2.0,
        Ik::Sat => 1.0,
        Ik::Dummy => 0.6,
    };
    for iter in 0..24 {
        let order: Vec<usize> = if iter % 2 == 0 { (0..ncol).collect() } else { (0..ncol).rev().collect() };
        for c in order {
            let col = &cols[c];
            let mut d = vec![];
            let mut w = vec![];
            let mut s = vec![];
            for (j, k) in col.iter().enumerate() {
                let it = &items[*k];
                let target = if it.kind == Ik::Sat {
                    let h = it.host.unwrap();
                    items[h].y + if it.above { -1.0 } else { 1.0 } * (items[h].h + it.h) / 2.0
                } else {
                    let ns: Vec<f32> =
                        adj[*k].iter().filter(|j| items[**j].kind != Ik::Sat).map(|j| items[*j].y).collect();
                    // satellite pulls are ignored: a host stays on its line
                    if ns.is_empty() { it.y } else { ns.iter().sum::<f32>() / ns.len() as f32 }
                };
                d.push(target);
                w.push(weight(it));
                if j > 0 {
                    s.push(sep(&items[col[j - 1]], it));
                }
            }
            if d.is_empty() {
                continue;
            }
            let ys = place_col(&d, &w, &s);
            for (k, y) in col.iter().zip(ys) {
                items[*k].y = y;
            }
        }
    }
    // Snap nearly-aligned connected items in adjacent columns onto shared Y rows so primary
    // connections become straight horizontal lines without introducing overlaps.
    for _pass in 0..2 {
        for col in &cols {
            for (j, &k) in col.iter().enumerate() {
                if items[k].kind == Ik::Dummy || items[k].kind == Ik::Sat {
                    continue;
                }
                let y_cur = items[k].y;
                let y_min =
                    if j > 0 { items[col[j - 1]].y + sep(&items[col[j - 1]], &items[k]) } else { f32::NEG_INFINITY };
                let y_max = if j + 1 < col.len() {
                    items[col[j + 1]].y - sep(&items[k], &items[col[j + 1]])
                } else {
                    f32::INFINITY
                };
                let mut best_y: Option<(f32, f32)> = None;
                for &nb in prev_n[k].iter().chain(next_n[k].iter()) {
                    if items[nb].kind == Ik::Dummy || items[nb].kind == Ik::Sat {
                        continue;
                    }
                    let yn = items[nb].y;
                    let dy = (yn - y_cur).abs();
                    if dy > 0.1 && dy <= 16.0 && yn >= y_min && yn <= y_max && best_y.is_none_or(|b| dy < b.0) {
                        best_y = Some((dy, yn));
                    }
                }
                if let Some((_, yn)) = best_y {
                    items[k].y = yn;
                }
            }
        }
    }
    // controllers that span many columns: widen later (size growth); positions
    let mut out: Vec<(usize, [f32; 2])> = vec![];
    for it in &items {
        if let Some(i) = it.comp {
            out.push((i, [cx[it.rank as usize], it.y]));
        }
    }
    let bends: Vec<(usize, Vec<[f32; 2]>)> = chains
        .iter()
        .map(|(ci, ds)| (*ci, ds.iter().map(|k| [cx[items[*k].rank as usize], items[*k].y]).collect()))
        .collect();
    // ground hubs: beneath the block, at the mean of their neighbours (snapped to a neighbour's X when close)
    let low = out.iter().map(|(i, q)| q[1] + sizes[*i][1] / 2.0).fold(f32::NEG_INFINITY, f32::max);
    let mut hub_x: Vec<(usize, f32, Vec<f32>)> = hubs
        .iter()
        .map(|h| {
            let xs: Vec<f32> = nbr[*h].iter().filter_map(|j| out.iter().find(|o| o.0 == *j)).map(|o| o.1[0]).collect();
            let mean_x = if xs.is_empty() { 0.0 } else { xs.iter().sum::<f32>() / xs.len() as f32 };
            (*h, mean_x, xs)
        })
        .collect();
    hub_x.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut last_r = f32::NEG_INFINITY;
    for (h, x_mean, nxs) in hub_x {
        let w = sizes[h][0].max(name_w(&p.components[h].name));
        let min_x = last_r + w / 2.0 + 20.0;
        let x_snap =
            nxs.iter().copied().filter(|&nx| nx >= min_x && (nx - x_mean).abs() <= 28.0).min_by(|a, b| {
                (a - x_mean).abs().partial_cmp(&(b - x_mean).abs()).unwrap_or(std::cmp::Ordering::Equal)
            });
        let x = x_snap.unwrap_or_else(|| x_mean.max(min_x));
        last_r = x + w / 2.0;
        out.push((h, [x, low + 70.0 + sizes[h][1] / 2.0]));
    }
    (out, bends)
}

/// 0 for the left and right sides of a box, 1 for the top and bottom.
pub fn side_axis(s: u8) -> u8 {
    // Sd as u8 in `growth_of` is the declaration order: L, R, T, B
    if s < 2 { 0 } else { 1 }
}

/// Removes bend points that lie on the straight line between their neighbours.
pub fn simplify(p: &mut Project) {
    let rects: HashMap<u32, Rc> = p.components.iter().map(|c| (c.id, rect_of(c))).collect();
    for c in p.connections.iter_mut() {
        if c.pts.is_empty() {
            continue;
        }
        let (Some(a), Some(b)) = (rects.get(&c.a.comp), rects.get(&c.b.comp)) else { continue };
        let mut v: Vec<[f32; 2]> = vec![[a.cx, a.cy]];
        v.extend(c.pts.iter().copied());
        v.push([b.cx, b.cy]);
        let mut keep: Vec<[f32; 2]> = vec![];
        for i in 1..v.len() - 1 {
            let (p0, p1, p2) = (keep.last().copied().unwrap_or(v[0]), v[i], v[i + 1]);
            let area = ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])).abs();
            let base = ((p2[0] - p0[0]).powi(2) + (p2[1] - p0[1]).powi(2)).sqrt().max(1.0);
            if area / base > 6.0 {
                keep.push(p1);
            }
        }
        c.pts = keep;
    }
}
