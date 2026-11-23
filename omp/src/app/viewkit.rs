//! Shared helpers of the schematic result views (Circuit, Motor, Mechanics): pan / zoom camera on
//! the model-map layout, theme colors, tooltips, color legend and small drawing primitives.

use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};
use egui_plot::{Line, LineStyle, Plot, PlotPoints, PlotTransform, PlotUi, Points, VLine};

/// Pan / zoom camera over canvas units.
pub struct Cam {
    pub pan: Vec2,
    pub zoom: f32,
    pub fitted: bool,
}

impl Default for Cam {
    fn default() -> Self {
        Cam { pan: Vec2::ZERO, zoom: 1.0, fitted: false }
    }
}

impl Cam {
    /// Fits the box `lo`..`hi` (leaving `margin_r` pixels on the right for a legend) on the first
    /// call after `fitted` was cleared, then applies drag panning and scroll / pinch zooming.
    pub fn handle(&mut self, ui: &egui::Ui, resp: &egui::Response, lo: [f32; 2], hi: [f32; 2], margin_r: f32) {
        let rect = resp.rect;
        if !self.fitted {
            let (a, b) = (Pos2::new(lo[0], lo[1]), Pos2::new(hi[0], hi[1]));
            let sz = (b - a).max(Vec2::splat(10.0));
            let free = Vec2::new((rect.width() - margin_r).max(100.0), rect.height() - 30.0);
            self.zoom = (free.x / sz.x).min(free.y / sz.y).clamp(0.2, 6.0) * 0.96;
            self.pan = Vec2::new(free.x * 0.5, rect.height() * 0.5 + 10.0) - (a.to_vec2() + b.to_vec2()) * 0.5 * self.zoom;
            self.fitted = true;
        }
        if resp.dragged() {
            self.pan += resp.drag_delta();
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let z = if zd != 1.0 { zd } else { (scroll.y * 0.003).exp() };
            if z != 1.0
                && let Some(p) = resp.hover_pos() {
                    let before = (p - rect.min - self.pan) / self.zoom;
                    self.zoom = (self.zoom * z).clamp(0.05, 40.0);
                    self.pan = p - rect.min - before * self.zoom;
                }
        }
        if resp.double_clicked() {
            self.fitted = false;
        }
    }
}

/// (background, text, outline) colors of the theme.
pub fn theme(dark: bool) -> (Color32, Color32, Color32) {
    if dark {
        (Color32::from_rgb(24, 26, 30), Color32::from_gray(225), Color32::from_gray(150))
    } else {
        (Color32::from_rgb(246, 247, 249), Color32::from_gray(30), Color32::from_gray(70))
    }
}

pub fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_unmultiplied(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()), f(a.a(), b.a()))
}

/// Rotation of a vector by +90°.
pub fn rot(v: Vec2) -> Vec2 {
    Vec2::new(-v.y, v.x)
}

/// Distance of `p` from the segment `a`–`b`.
pub fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_sq();
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (a + ab * t).distance(p)
}

/// Distance of `p` from a polyline.
pub fn poly_dist(p: Pos2, pts: &[Pos2]) -> f32 {
    pts.windows(2).map(|w| seg_dist(p, w[0], w[1])).fold(f32::INFINITY, f32::min)
}

/// Arc-length sampling of a polyline: position and unit tangent at distance `d` from its start.
pub fn along(pts: &[Pos2], d: f32) -> (Pos2, Vec2) {
    let mut left = d.max(0.0);
    let n = pts.len();
    for (i, w) in pts.windows(2).enumerate() {
        let l = (w[1] - w[0]).length();
        if left <= l || i + 2 >= n {
            let t = if l > 1e-6 { (left / l).clamp(0.0, 1.0) } else { 0.0 };
            return (w[0] + (w[1] - w[0]) * t, if l > 1e-6 { (w[1] - w[0]) / l } else { Vec2::X });
        }
        left -= l;
    }
    (*pts.last().unwrap_or(&Pos2::ZERO), Vec2::X)
}

pub fn poly_len(pts: &[Pos2]) -> f32 {
    pts.windows(2).map(|w| (w[1] - w[0]).length()).sum()
}

/// An arrow from `a` to `b` with a filled head.
pub fn arrow(painter: &egui::Painter, a: Pos2, b: Pos2, col: Color32, width: f32, head: f32) {
    let d = b - a;
    let l = d.length();
    if l < 1.0 {
        return;
    }
    let u = d / l;
    let h = head.min(l * 0.6);
    painter.line_segment([a, b - u * h * 0.6], Stroke::new(width, col));
    painter.add(Shape::convex_polygon(vec![b, b - u * h + rot(u) * h * 0.45, b - u * h - rot(u) * h * 0.45], col, Stroke::NONE));
}

/// Tooltip box at the pointer.
pub fn tip(painter: &egui::Painter, rect: Rect, p: Pos2, text: &str, dark: bool) {
    let (_, tc, wall) = theme(dark);
    let g = painter.layout_no_wrap(text.to_string(), FontId::proportional(12.0), tc);
    let mut r = Rect::from_min_size(p + Vec2::new(16.0, 12.0), g.size() + Vec2::splat(12.0));
    if r.right() > rect.right() {
        r = r.translate(Vec2::new(-r.width() - 28.0, 0.0));
    }
    if r.bottom() > rect.bottom() {
        r = r.translate(Vec2::new(0.0, rect.bottom() - r.bottom()));
    }
    painter.rect_filled(r, CornerRadius::same(4), if dark { Color32::from_rgba_unmultiplied(20, 22, 26, 235) } else { Color32::from_rgba_unmultiplied(255, 255, 255, 240) });
    painter.rect_stroke(r, CornerRadius::same(4), Stroke::new(1.0, wall), StrokeKind::Inside);
    painter.galley(r.min + Vec2::splat(6.0), g, tc);
}

/// Vertical color bar at the right edge of `rect`.
pub fn legend(painter: &egui::Painter, rect: Rect, label: &str, lo: f32, hi: f32, tc: Color32, cm: &dyn Fn(f32) -> Color32) {
    let h = 160.0_f32.min(rect.height() - 70.0).max(40.0);
    let bar = Rect::from_min_size(Pos2::new(rect.right() - 34.0, rect.top() + 34.0), Vec2::new(14.0, h));
    let n = 40;
    for i in 0..n {
        let t0 = i as f32 / n as f32;
        let y1 = bar.bottom() - t0 * h;
        let y0 = bar.bottom() - (i + 1) as f32 / n as f32 * h;
        painter.rect_filled(Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1)), 0.0, cm(lo + (t0 + 0.5 / n as f32) * (hi - lo)));
    }
    painter.rect_stroke(bar, 0.0, Stroke::new(1.0, tc.gamma_multiply(0.5)), StrokeKind::Outside);
    let f = |v: f32| omp::model::fmt_num(v as f64);
    painter.text(bar.left_top() + Vec2::new(-4.0, 0.0), Align2::RIGHT_CENTER, f(hi), FontId::proportional(11.0), tc);
    painter.text(bar.left_center() + Vec2::new(-4.0, 0.0), Align2::RIGHT_CENTER, f(0.5 * (lo + hi)), FontId::proportional(11.0), tc);
    painter.text(bar.left_bottom() + Vec2::new(-4.0, 0.0), Align2::RIGHT_CENTER, f(lo), FontId::proportional(11.0), tc);
    painter.text(bar.right_top() + Vec2::new(0.0, -8.0), Align2::RIGHT_BOTTOM, label, FontId::proportional(11.0), tc);
}

/// Complex amplitude as "magnitude ∠ phase°".
pub fn phasor_text(z: [f32; 2], unit: &str) -> String {
    let m = (z[0] * z[0] + z[1] * z[1]).sqrt() as f64;
    let ph = (z[1] as f64).atan2(z[0] as f64).to_degrees();
    format!("{} {unit} ∠ {}°", omp::model::fmt_num(m), omp::model::fmt_num((ph * 10.0).round() / 10.0))
}

/// Largest value of a list that is not NaN (0 for an empty list).
pub fn max_abs(it: impl Iterator<Item = f32>) -> f32 {
    it.filter(|x| x.is_finite()).fold(0.0, |m, x| m.max(x.abs()))
}

/// Value of the curve `pts` (x ascending) at `x`, linearly interpolated; None outside the curve.
fn sample(pts: &[[f64; 2]], x: f64) -> Option<f64> {
    let (first, last) = (pts.first()?, pts.last()?);
    if pts.len() == 1 || !x.is_finite() {
        return None;
    }
    if pts.windows(2).all(|w| w[0][0] <= w[1][0]) {
        if x < first[0] || x > last[0] {
            return None;
        }
        let i = pts.partition_point(|p| p[0] <= x);
        let y = if i == 0 {
            first[1]
        } else if i >= pts.len() {
            last[1]
        } else {
            let (a, b) = (pts[i - 1], pts[i]);
            let t = if b[0] > a[0] { (x - a[0]) / (b[0] - a[0]) } else { 0.0 };
            a[1] + (b[1] - a[1]) * t
        };
        return y.is_finite().then_some(y);
    }
    // not sorted (swept curves): the nearest sample
    pts.iter().min_by(|a, b| (a[0] - x).abs().partial_cmp(&(b[0] - x).abs()).unwrap_or(std::cmp::Ordering::Equal)).map(|p| p[1]).filter(|y| y.is_finite())
}

/// Value indicators of a plot: while the pointer is over the plot (or over another plot of the same
/// `group`, which share the x axis) a vertical line follows its x position, every curve gets a
/// marker at that x and a box lists the values. Use as
/// `let mut hv = Hover::begin(pu, group); hv.track(pu, name, color, unit, &pts); … ` inside the plot
/// closure and `hv.paint(ui, &resp.transform, "t", "s")` after `show`; the plot itself should have
/// `show_crosshair(false).show_x(false).show_y(false)`.
/// A plot without the default crosshair and coordinate read-out (replaced by [`Hover`]).
pub fn quiet(plot: Plot<'_>) -> Plot<'_> {
    plot.show_crosshair(false).show_x(false).show_y(false).cursor_color(Color32::TRANSPARENT)
}

pub struct Hover {
    x: Option<f64>,
    rows: Vec<(String, Color32, f64, String)>,
}

impl Hover {
    pub fn begin(pu: &mut PlotUi<'_>, group: Option<egui::Id>) -> Self {
        let ctx = pu.ctx().clone();
        let frame = *pu.transform().frame();
        let ptr = ctx.input(|i| i.pointer.hover_pos());
        let own = ptr.filter(|p| frame.contains(*p)).and_then(|_| pu.pointer_coordinate()).map(|p| p.x).filter(|x| x.is_finite());
        let mut x = own;
        if let Some(g) = group {
            if let Some(xv) = own {
                ctx.data_mut(|d| d.insert_temp(g, (xv, frame)));
            } else if let (Some(p), Some((xv, fr))) = (ptr, ctx.data(|d| d.get_temp::<(f64, Rect)>(g)))
                && fr.contains(p) {
                    x = Some(xv);
                }
        }
        if let Some(x) = x {
            pu.vline(VLine::new("", x).color(Color32::from_white_alpha(80)).width(1.0).allow_hover(false));
        }
        Hover { x, rows: vec![] }
    }

    /// Marks the curve `pts` (x ascending) at the pointer and lists its value.
    pub fn track(&mut self, pu: &mut PlotUi<'_>, name: &str, color: Color32, unit: &str, pts: &[[f64; 2]]) {
        let Some(x) = self.x else { return };
        let Some(y) = sample(pts, x) else { return };
        pu.points(Points::new("", vec![[x, y]]).color(Color32::from_black_alpha(200)).radius(5.5).filled(true).allow_hover(false));
        pu.points(Points::new("", vec![[x, y]]).color(color).radius(3.6).filled(true).allow_hover(false));
        self.rows.push((name.to_string(), color, y, unit.to_string()));
    }

    /// Adds the curve to the plot and tracks it.
    #[allow(clippy::too_many_arguments)]
    pub fn line(&mut self, pu: &mut PlotUi<'_>, name: impl Into<String>, color: Color32, width: f32, style: LineStyle, unit: &str, pts: Vec<[f64; 2]>) {
        let name = name.into();
        self.track(pu, &name, color, unit, &pts);
        pu.line(Line::new(name, PlotPoints::from(pts)).color(color).width(width).style(style));
    }

    /// The box with the listed values next to the vertical line.
    pub fn paint(&self, ui: &egui::Ui, tr: &PlotTransform, x_name: &str, x_unit: &str) {
        self.paint_with(ui, tr, x_name, x_unit, &|x| x, &|y| y);
    }

    /// Like [`Hover::paint`] with the x and y values shown as `show(x)` / `show_y(y)` (plots over logarithmic axes).
    pub fn paint_with(&self, ui: &egui::Ui, tr: &PlotTransform, x_name: &str, x_unit: &str, show: &dyn Fn(f64) -> f64, show_y: &dyn Fn(f64) -> f64) {
        let Some(x) = self.x else { return };
        if self.rows.is_empty() {
            return;
        }
        let dark = ui.visuals().dark_mode;
        let (_, tc, wall) = theme(dark);
        let frame = *tr.frame();
        let painter = ui.painter_at(frame);
        let font = FontId::proportional(11.5);
        let head = painter.layout_no_wrap(format!("{x_name} = {} {x_unit}", omp::model::fmt_num(show(x))).trim_end().to_string(), FontId::proportional(11.5), tc.gamma_multiply(0.8));
        let gal: Vec<_> = self.rows.iter().take(12).map(|(n, _, y, u)| painter.layout_no_wrap(format!("{n}: {} {u}", omp::model::fmt_num(show_y(*y))).trim_end().to_string(), font.clone(), tc)).collect();
        let lh = gal.iter().map(|g| g.size().y).fold(0.0, f32::max).max(13.0) + 2.0;
        let w = gal.iter().map(|g| g.size().x + 14.0).fold(head.size().x, f32::max) + 12.0;
        let h = head.size().y + lh * gal.len() as f32 + 12.0;
        let px = tr.position_from_point_x(x);
        let left = if px + 10.0 + w <= frame.right() { px + 10.0 } else { (px - 10.0 - w).max(frame.left() + 2.0) };
        let r = Rect::from_min_size(Pos2::new(left, frame.top() + 6.0), Vec2::new(w, h));
        painter.rect_filled(r, CornerRadius::same(4), if dark { Color32::from_rgba_unmultiplied(20, 22, 26, 225) } else { Color32::from_rgba_unmultiplied(255, 255, 255, 230) });
        painter.rect_stroke(r, CornerRadius::same(4), Stroke::new(1.0, wall.gamma_multiply(0.7)), StrokeKind::Inside);
        let mut y = r.top() + 6.0;
        painter.galley(Pos2::new(r.left() + 6.0, y), head.clone(), tc);
        y += head.size().y + 2.0;
        for (g, row) in gal.into_iter().zip(&self.rows) {
            painter.circle_filled(Pos2::new(r.left() + 11.0, y + lh * 0.5 - 1.0), 3.5, row.1);
            painter.galley(Pos2::new(r.left() + 20.0, y), g, tc);
            y += lh;
        }
    }
}
