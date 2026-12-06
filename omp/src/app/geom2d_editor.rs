//! Shared 2D orthographic canvas helpers (`Canvas2DState`, coordinate transforms,
//! grid/axes, and sketch Bezier guides) used by the unified Geometry Editor (`geom_editor.rs`).

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, pos2};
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
    let step = nice_step(40.0 / sc);
    let gcol = vis.widgets.noninteractive.bg_stroke.color.gamma_multiply(0.5);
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
            Stroke::new(
                if major { 1.0 } else { 0.5 },
                if major { gcol } else { gcol.gamma_multiply(0.5) },
            ),
        );
        if major {
            painter.text(
                pos2(a + 2.0, rect.bottom() - 2.0),
                Align2::LEFT_BOTTOM,
                format!("{x:.6}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string(),
                FontId::proportional(10.0),
                vis.weak_text_color(),
            );
        }
        x += step;
    }
    let mut y = (w0[1] / step).floor() * step;
    while y <= w1[1] {
        let b = w2s(rect, vc, sc, [0.0, y]).y;
        let major = ((y / step).round() as i64) % 5 == 0;
        painter.line_segment(
            [pos2(rect.left(), b), pos2(rect.right(), b)],
            Stroke::new(
                if major { 1.0 } else { 0.5 },
                if major { gcol } else { gcol.gamma_multiply(0.5) },
            ),
        );
        if major {
            painter.text(
                pos2(rect.left() + 2.0, b - 1.0),
                Align2::LEFT_BOTTOM,
                format!("{y:.6}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
                    .to_string(),
                FontId::proportional(10.0),
                vis.weak_text_color(),
            );
        }
        y += step;
    }
    let o = w2s(rect, vc, sc, [0.0, 0.0]);
    let acol = vis.widgets.noninteractive.fg_stroke.color.gamma_multiply(0.6);
    painter.line_segment(
        [pos2(rect.left(), o.y), pos2(rect.right(), o.y)],
        Stroke::new(1.0, acol),
    );
    painter.line_segment(
        [pos2(o.x, rect.top()), pos2(o.x, rect.bottom())],
        Stroke::new(1.0, acol),
    );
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
    let mut cur = start;
    for s in segs {
        let guide: Vec<(P, P)> = match s {
            Seg::Quad { c, to } => vec![(cur, *c), (*c, *to)],
            Seg::Cubic { c1, c2, to } => vec![(cur, *c1), (*c2, *to)],
            _ => vec![],
        };
        for (a, b) in guide {
            painter.line_segment(
                [w2s(rect, vc, sc, a), w2s(rect, vc, sc, b)],
                Stroke::new(1.0, accent.gamma_multiply(0.5)),
            );
        }
        cur = s.end();
    }
}
