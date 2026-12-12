//! Shared 2D orthographic canvas helpers (`Canvas2DState`, coordinate transforms,
//! grid/axes, and sketch Bezier guides) used by the unified Geometry Editor (`geom_editor.rs`).

use super::theme;
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Stroke, StrokeKind, Vec2, pos2};
use omp::geom2d::{P, Seg};

#[derive(Clone)]
pub(super) struct Canvas2DState {
    pub(super) vc: P,
    pub(super) scale: f64,
    pub(super) fitted: bool,
    pub(super) snap_on: bool,
    pub(super) snap: f64,
    pub(super) add_points: bool,
    pub(super) drag: Option<usize>,
}

impl Default for Canvas2DState {
    fn default() -> Self {
        Self {
            vc: [0.0, 0.0],
            scale: 100.0,
            fitted: false,
            snap_on: true,
            snap: 0.01,
            add_points: false,
            drag: None,
        }
    }
}

pub(super) fn w2s(rect: Rect, vc: P, s: f64, p: P) -> Pos2 {
    pos2(
        rect.center().x + ((p[0] - vc[0]) * s) as f32,
        rect.center().y - ((p[1] - vc[1]) * s) as f32,
    )
}

pub(super) fn s2w(rect: Rect, vc: P, s: f64, q: Pos2) -> P {
    [
        vc[0] + (q.x - rect.center().x) as f64 / s,
        vc[1] - (q.y - rect.center().y) as f64 / s,
    ]
}

pub(super) fn nice_step(min: f64) -> f64 {
    let e = 10f64.powf(min.log10().floor());
    for m in [1.0, 2.0, 5.0, 10.0] {
        if e * m >= min {
            return e * m;
        }
    }
    e * 10.0
}

pub(super) fn snap_pt(p: P, on: bool, step: f64) -> P {
    if on && step > 0.0 {
        [(p[0] / step).round() * step, (p[1] / step).round() * step]
    } else {
        p
    }
}

pub(super) fn fit_bounds(st: &mut Canvas2DState, lo: P, hi: P, rect: Rect) {
    let (w, h) = ((hi[0] - lo[0]).max(1e-9), (hi[1] - lo[1]).max(1e-9));
    if hi[0] - lo[0] <= 0.0 && hi[1] - lo[1] <= 0.0 {
        st.vc = [0.0, 0.0];
        st.scale = 200.0;
        return;
    }
    st.vc = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5];
    st.scale = ((rect.width() as f64 * 0.8) / w)
        .min((rect.height() as f64 * 0.8) / h)
        .clamp(1e-6, 1e9);
}

pub(super) fn draw_grid_axes(
    painter: &egui::Painter,
    rect: Rect,
    vc: P,
    sc: f64,
    vis: &egui::Visuals,
) {
    let dark = vis.dark_mode;
    let step = nice_step(40.0 / sc);
    let major_col = theme::vp_grid_major(dark);
    // Slightly stronger minor grid contrast in dark mode so fine cells stay legible on dark canvas
    let minor_col = if dark {
        Color32::from_gray(44)
    } else {
        theme::vp_grid_minor(false)
    };
    let scrim = theme::scrim_fill(dark);
    let tick_col = vis.weak_text_color();
    let tick_font = FontId::proportional(theme::FONT_MIN);

    let paint_tick = |pos: Pos2, align: Align2, text: String| {
        let galley = painter.layout_no_wrap(text, tick_font.clone(), tick_col);
        let pad = Vec2::new(3.0, 1.0);
        let sz = galley.size() + pad * 2.0;
        let tl = match align {
            Align2::LEFT_BOTTOM => pos2(pos.x, pos.y - sz.y),
            Align2::RIGHT_TOP => pos2(pos.x - sz.x, pos.y),
            Align2::CENTER_CENTER => pos2(pos.x - sz.x * 0.5, pos.y - sz.y * 0.5),
            _ => pos,
        };
        let r = Rect::from_min_size(tl, sz);
        painter.rect_filled(r, CornerRadius::same(2), scrim);
        painter.galley(tl + pad, galley, tick_col);
    };

    let (w0, w1) = (
        s2w(rect, vc, sc, rect.left_bottom()),
        s2w(rect, vc, sc, rect.right_top()),
    );
    let mut x = (w0[0] / step).floor() * step;
    while x <= w1[0] {
        let a = w2s(rect, vc, sc, [x, 0.0]).x;
        let major = ((x / step).round() as i64) % 5 == 0;
        painter.line_segment(
            [pos2(a, rect.top()), pos2(a, rect.bottom())],
            Stroke::new(if major { 1.0 } else { 0.75 }, if major { major_col } else { minor_col }),
        );
        if major && a >= rect.left() + 36.0 && a <= rect.right() - 28.0 {
            let lbl = format!("{x:.6}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string();
            paint_tick(pos2(a + 2.0, rect.bottom() - 2.0), Align2::LEFT_BOTTOM, lbl);
        }
        x += step;
    }
    let mut y = (w0[1] / step).floor() * step;
    while y <= w1[1] {
        let b = w2s(rect, vc, sc, [0.0, y]).y;
        let major = ((y / step).round() as i64) % 5 == 0;
        painter.line_segment(
            [pos2(rect.left(), b), pos2(rect.right(), b)],
            Stroke::new(if major { 1.0 } else { 0.75 }, if major { major_col } else { minor_col }),
        );
        if major && b >= rect.top() + 22.0 && b <= rect.bottom() - 24.0 {
            let lbl = format!("{y:.6}")
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string();
            paint_tick(pos2(rect.left() + 2.0, b - 1.0), Align2::LEFT_BOTTOM, lbl);
        }
        y += step;
    }
    let o = w2s(rect, vc, sc, [0.0, 0.0]);
    let x_col = theme::vp_axis(0, dark);
    let y_col = theme::vp_axis(1, dark);
    let x_axis_y = o.y.clamp(rect.top() + 14.0, rect.bottom() - 14.0);
    let y_axis_x = o.x.clamp(rect.left() + 14.0, rect.right() - 14.0);
    if o.y >= rect.top() && o.y <= rect.bottom() {
        painter.line_segment(
            [pos2(rect.left(), o.y), pos2(rect.right(), o.y)],
            Stroke::new(1.1, x_col.gamma_multiply(0.7)),
        );
    }
    if o.x >= rect.left() && o.x <= rect.right() {
        painter.line_segment(
            [pos2(o.x, rect.top()), pos2(o.x, rect.bottom())],
            Stroke::new(1.1, y_col.gamma_multiply(0.7)),
        );
    }
    // Axis labels ("X" on right end of horizontal axis, "Y" at top end of vertical axis)
    let paint_axis_tag = |center: Pos2, label: &str, col: Color32| {
        let g = painter.layout_no_wrap(label.to_string(), FontId::proportional(theme::FONT_MIN), col);
        let r = Rect::from_center_size(center, g.size() + Vec2::new(8.0, 4.0));
        painter.rect_filled(r, CornerRadius::same(theme::R_SM), scrim);
        painter.rect_stroke(r, CornerRadius::same(theme::R_SM), Stroke::new(1.0, theme::popover_stroke(dark)), StrokeKind::Inside);
        painter.galley(r.min + Vec2::new(4.0, 2.0), g, col);
    };
    paint_axis_tag(pos2(rect.right() - 14.0, x_axis_y), "X", x_col);
    paint_axis_tag(pos2(y_axis_x, rect.top() + 14.0), "Y", y_col);
}

pub(super) fn draw_sketch_guides(
    painter: &egui::Painter,
    rect: Rect,
    vc: P,
    sc: f64,
    start: P,
    segs: &[Seg],
    accent: Color32,
) {
    let stroke = Stroke::new(1.0, accent.gamma_multiply(0.5));
    let mut cur = start;
    for s in segs {
        match s {
            Seg::Quad { c, to } => {
                let p_cur = w2s(rect, vc, sc, cur);
                let p_c = w2s(rect, vc, sc, *c);
                let p_to = w2s(rect, vc, sc, *to);
                painter.line_segment([p_cur, p_c], stroke);
                painter.line_segment([p_c, p_to], stroke);
            }
            Seg::Cubic { c1, c2, to } => {
                painter.line_segment([w2s(rect, vc, sc, cur), w2s(rect, vc, sc, *c1)], stroke);
                painter.line_segment([w2s(rect, vc, sc, *c2), w2s(rect, vc, sc, *to)], stroke);
            }
            _ => {}
        }
        cur = s.end();
    }
}
