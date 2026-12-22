//! Vector icon pen: every icon of the app is drawn with these few primitives on a 24 × 24 grid
//! (origin top left, y down), with one shared stroke weight and round caps and joins, so the
//! whole set reads as one family on every platform and at every zoom level.
//!
//! The pen only records operations ([`Op`]); `icons::paint` turns them into egui shapes and
//! [`to_svg`] into SVG (icon gallery for design reviews). Nothing here depends on egui.

use std::f32::consts::PI;

/// Name of an icon. Each drawing module (`ui`, `views`, `comp_mech`, `comp_phys`) declares its
/// icons as constants and draws them in its `draw` function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Icon(pub &'static str);

/// Grid size of an icon.
pub const GRID: f32 = 24.0;
/// Stroke width shared by all icons, in grid units.
pub const STROKE: f32 = 1.75;

pub type P = [f32; 2];

#[derive(Clone, Debug)]
pub enum Op {
    /// Stroked polyline; `w` is the stroke width in grid units.
    Path { pts: Vec<P>, closed: bool, w: f32 },
    /// Stroked circle.
    Circle { c: P, r: f32, w: f32 },
    /// Filled convex polygon (rendered via `egui::Shape::convex_polygon`).
    Fill { pts: Vec<P> },
    /// Filled circle.
    Dot { c: P, r: f32 },
}

pub struct Pen {
    pub ops: Vec<Op>,
    w: f32,
}

impl Default for Pen {
    fn default() -> Self {
        Self::new()
    }
}

fn arc_pts(c: P, rx: f32, ry: f32, a0: f32, a1: f32) -> Vec<P> {
    let span = a1 - a0;
    let n = ((span.abs() / 360.0) * 48.0).ceil().max(4.0) as usize;
    (0..=n)
        .map(|i| {
            let a = (a0 + span * i as f32 / n as f32) * PI / 180.0;
            [c[0] + rx * a.cos(), c[1] + ry * a.sin()]
        })
        .collect()
}

fn rrect_pts(x0: f32, y0: f32, x1: f32, y1: f32, r: f32) -> Vec<P> {
    let r = r.min(0.5 * (x1 - x0).abs()).min(0.5 * (y1 - y0).abs()).max(0.0);
    if r <= 0.0 {
        return vec![[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    }
    let mut v = Vec::new();
    for seg in [
        arc_pts([x1 - r, y0 + r], r, r, -90.0, 0.0),
        arc_pts([x1 - r, y1 - r], r, r, 0.0, 90.0),
        arc_pts([x0 + r, y1 - r], r, r, 90.0, 180.0),
        arc_pts([x0 + r, y0 + r], r, r, 180.0, 270.0),
    ] {
        for pt in seg {
            if v.last().is_none_or(|p: &P| (p[0] - pt[0]).hypot(p[1] - pt[1]) > 1e-4) {
                v.push(pt);
            }
        }
    }
    if v.len() > 1 && (v[0][0] - v.last().unwrap()[0]).hypot(v[0][1] - v.last().unwrap()[1]) <= 1e-4 {
        v.pop();
    }
    v
}

fn bezier_pts(a: P, c1: P, c2: P, b: P) -> Vec<P> {
    (0..=20)
        .map(|i| {
            let t = i as f32 / 20.0;
            let u = 1.0 - t;
            let (k0, k1, k2, k3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
            [k0 * a[0] + k1 * c1[0] + k2 * c2[0] + k3 * b[0], k0 * a[1] + k1 * c1[1] + k2 * c2[1] + k3 * b[1]]
        })
        .collect()
}

impl Pen {
    pub fn new() -> Pen {
        Pen { ops: vec![], w: STROKE }
    }

    /// Draws `f` with a thinner stroke (0.6 ×): secondary detail such as hatching or text lines.
    pub fn thin(&mut self, f: impl FnOnce(&mut Pen)) {
        let w = self.w;
        self.w = w * 0.6;
        f(self);
        self.w = w;
    }

    /// Straight line.
    pub fn line(&mut self, a: P, b: P) {
        self.ops.push(Op::Path { pts: vec![a, b], closed: false, w: self.w });
    }

    /// Open polyline.
    pub fn poly(&mut self, pts: &[P]) {
        self.ops.push(Op::Path { pts: pts.to_vec(), closed: false, w: self.w });
    }

    /// Closed polygon outline.
    pub fn closed(&mut self, pts: &[P]) {
        self.ops.push(Op::Path { pts: pts.to_vec(), closed: true, w: self.w });
    }

    /// Rectangle outline from corner (x0, y0) to (x1, y1) with corner radius `r`.
    pub fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, r: f32) {
        self.ops.push(Op::Path { pts: rrect_pts(x0, y0, x1, y1, r), closed: true, w: self.w });
    }

    /// Filled rectangle with corner radius `r`.
    pub fn fill_rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, r: f32) {
        self.ops.push(Op::Fill { pts: rrect_pts(x0, y0, x1, y1, r) });
    }

    /// Circle outline.
    pub fn circle(&mut self, c: P, r: f32) {
        self.ops.push(Op::Circle { c, r, w: self.w });
    }

    /// Ellipse outline.
    pub fn ellipse(&mut self, c: P, rx: f32, ry: f32) {
        let mut pts = arc_pts(c, rx, ry, 0.0, 360.0);
        pts.pop();
        self.ops.push(Op::Path { pts, closed: true, w: self.w });
    }

    /// Open circular arc. Angles in degrees: 0 points right (+x), 90 points down (+y), so
    /// increasing angles run clockwise on screen.
    pub fn arc(&mut self, c: P, r: f32, a0: f32, a1: f32) {
        self.ops.push(Op::Path { pts: arc_pts(c, r, r, a0, a1), closed: false, w: self.w });
    }

    /// Open elliptical arc (angles as in [`Pen::arc`]).
    pub fn ellipse_arc(&mut self, c: P, rx: f32, ry: f32, a0: f32, a1: f32) {
        self.ops.push(Op::Path { pts: arc_pts(c, rx, ry, a0, a1), closed: false, w: self.w });
    }

    /// Cubic Bézier curve.
    pub fn bezier(&mut self, a: P, c1: P, c2: P, b: P) {
        self.ops.push(Op::Path { pts: bezier_pts(a, c1, c2, b), closed: false, w: self.w });
    }

    /// Quadratic Bézier curve.
    pub fn quad(&mut self, a: P, c: P, b: P) {
        let c1 = [a[0] + 2.0 / 3.0 * (c[0] - a[0]), a[1] + 2.0 / 3.0 * (c[1] - a[1])];
        let c2 = [b[0] + 2.0 / 3.0 * (c[0] - b[0]), b[1] + 2.0 / 3.0 * (c[1] - b[1])];
        self.bezier(a, c1, c2, b);
    }

    /// Sine wave from x0 to x1 around y with amplitude `amp` and `periods` full periods.
    pub fn wave(&mut self, x0: f32, x1: f32, y: f32, amp: f32, periods: f32) {
        let n = (periods * 24.0).ceil().max(12.0) as usize;
        let pts: Vec<P> = (0..=n)
            .map(|i| {
                let t = i as f32 / n as f32;
                [x0 + (x1 - x0) * t, y - amp * (2.0 * PI * periods * t).sin()]
            })
            .collect();
        self.poly(&pts);
    }

    /// Zigzag (resistor, spring) from `a` to `b` with `n` peaks of half-height `h`.
    pub fn zigzag(&mut self, a: P, b: P, n: usize, h: f32) {
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = (dx * dx + dy * dy).sqrt().max(1e-6);
        let (nx, ny) = (-dy / len, dx / len);
        let mut pts = vec![a];
        for i in 0..n {
            let t = (i as f32 + 0.5) / n as f32;
            let s = if i % 2 == 0 { h } else { -h };
            pts.push([a[0] + dx * t + nx * s, a[1] + dy * t + ny * s]);
        }
        pts.push(b);
        self.poly(&pts);
    }

    /// Open chevron arrow head with its tip at `tip`, pointing in direction `deg` (as in
    /// [`Pen::arc`]), arms of length `len`.
    pub fn head(&mut self, tip: P, deg: f32, len: f32) {
        let a = deg * PI / 180.0;
        let arm = |s: f32| {
            let b = a + PI + s * 0.62;
            [tip[0] + len * b.cos(), tip[1] + len * b.sin()]
        };
        self.poly(&[arm(1.0), tip, arm(-1.0)]);
    }

    /// Line from `a` to `b` with an open arrow head at `b`.
    pub fn arrow(&mut self, a: P, b: P, len: f32) {
        self.line(a, b);
        let deg = (b[1] - a[1]).atan2(b[0] - a[0]) * 180.0 / PI;
        self.head(b, deg, len);
    }

    /// Filled polygon.
    pub fn fill(&mut self, pts: &[P]) {
        self.ops.push(Op::Fill { pts: pts.to_vec() });
    }

    /// Filled circle.
    pub fn dot(&mut self, c: P, r: f32) {
        self.ops.push(Op::Dot { c, r });
    }
}

/// SVG `<g>` of an icon drawn at (x, y) with the given size in pixels and CSS color.
pub fn to_svg(ops: &[Op], x: f32, y: f32, size: f32, color: &str) -> String {
    let k = size / GRID;
    let f = |p: &P| format!("{:.2},{:.2}", x + p[0] * k, y + p[1] * k);
    let mut s = String::new();
    for op in ops {
        match op {
            Op::Path { pts, closed, w } => {
                let d: Vec<String> = pts.iter().map(f).collect();
                let tag = if *closed { "polygon" } else { "polyline" };
                s += &format!(
                    r#"<{tag} points="{}" fill="none" stroke="{color}" stroke-width="{:.2}" stroke-linecap="round" stroke-linejoin="round"/>"#,
                    d.join(" "),
                    w * k
                );
            }
            Op::Circle { c, r, w } => {
                s += &format!(
                    r#"<circle cx="{:.2}" cy="{:.2}" r="{:.2}" fill="none" stroke="{color}" stroke-width="{:.2}"/>"#,
                    x + c[0] * k,
                    y + c[1] * k,
                    r * k,
                    w * k
                );
            }
            Op::Fill { pts } => {
                let d: Vec<String> = pts.iter().map(f).collect();
                s += &format!(
                    r#"<polygon points="{}" fill="{color}" stroke="{color}" stroke-width="{:.2}" stroke-linejoin="round"/>"#,
                    d.join(" "),
                    0.5 * k
                );
            }
            Op::Dot { c, r } => {
                s += &format!(
                    r#"<circle cx="{:.2}" cy="{:.2}" r="{:.2}" fill="{color}"/>"#,
                    x + c[0] * k,
                    y + c[1] * k,
                    r * k
                );
            }
        }
    }
    s
}
