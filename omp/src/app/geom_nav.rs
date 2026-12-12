//! CAD-style navigation for the geometry editor's 3D viewports.
//!
//! `View3D::show` has a fixed, trackpad-hostile camera: the orbit pivot never follows the cursor, a
//! scroll zooms about the screen centre (so a part drifts out of view), panning needs Shift or the
//! right button, and there is no way back to a standard view. With `View3D::ext_nav` set, `show`
//! leaves the camera alone and this module drives it, using the bindings of the embedded CAD viewport:
//!
//! * middle drag: orbit, Shift + middle drag: pan, Ctrl + middle drag: zoom, middle double-click: fit;
//! * left drag on empty space: orbit (Shift: pan), right drag: pan (unless a pick / sketch tool runs);
//! * wheel / pinch: zoom toward the point under the cursor;
//! * a tri-axis orientation gizmo (X / Y / Z arms with clickable ±X / ±Y / ±Z handles that snap the
//!   view to that axis, drag on it to orbit, Home chip);
//! * a small view bar: Fit all, Zoom to selection, standard views, Persp / Ortho.
//!
//! The camera is read from and written to the same `View3D` fields (`yaw`, `pitch`, `dist`, `target`).
//!
//! Per frame the host calls, around `View3D::show`: [`begin`] (camera input, so the frame shows
//! the new camera), optionally [`gizmo_update`], then `show`, then [`gizmo_draw`] and [`finish`]
//! (orientation gizmo and view bar over the image). [`NavState::claimed`] tells whether the pointer is on one
//! of those overlays, so the host ignores the viewport click that comes with it.

use super::theme;
use super::view3d::View3D;
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, PointerButton, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};

/// Axis-aligned world bounds `(lo, hi)`.
pub type Bounds = ([f64; 3], [f64; 3]);

/// Shortest eye-to-target distance floor (metres). The software renderer clips at 2 cm from the
/// eye, so a closer eye would make a small part vanish while zooming in.
const MIN_DIST: f64 = 0.03;
const MAX_PITCH: f64 = 1.55;
/// Orientation gizmo bounding area half-size (96x96 px widget area around its centre).
const AXIS_GIZMO_HALF: f32 = 48.0;
/// Drag distance threshold (px) before a press on the orientation gizmo becomes an orbit drag.
const AXIS_GIZMO_DRAG_PX: f32 = 4.0;

#[derive(Default, Clone, Copy)]
struct AxisGizmoDrag {
    /// Mouse button currently held on the orientation gizmo (`Primary` or `Middle`).
    button: Option<PointerButton>,
    /// Pointer position where the press began.
    start: Pos2,
    /// True once pointer moved beyond [`AXIS_GIZMO_DRAG_PX`].
    orbiting: bool,
    /// True on the release frame of an orbit drag, suppressing a snap click.
    just_finished_orbit: bool,
}

#[derive(Default)]
pub struct NavState {
    axis_gizmo: AxisGizmoDrag,
    /// Button that started the current camera drag in the viewport.
    drag: Option<PointerButton>,
    /// Modifier state when that drag started: (shift, ctrl).
    drag_mods: (bool, bool),
    /// Translate gizmo drag in progress.
    gizmo: Option<GizmoDrag>,
    /// The gizmo owns the pointer this frame (hovered or dragged): the camera leaves it alone.
    block_nav: bool,
    /// The pointer is on the orientation gizmo, the view bar or the translate gizmo (their clicks are not the viewport's).
    claimed: bool,
    /// Gizmo geometry of this frame, for [`gizmo_draw`].
    gz: Option<GizmoGeo>,
    /// Optional horizontal left-inset (px) for the top-left view bar when a left floating panel is open.
    pub bar_left_inset: f32,
    /// Actual rendered screen rect of the top-left view bar on the previous frame (avoids dead-zone padding).
    last_bar_rect: Option<Rect>,
}

impl NavState {
    /// The pointer is on a navigation overlay: ignore the viewport click of this frame.
    pub fn claimed(&self) -> bool {
        self.claimed
    }
}

#[derive(Clone, Copy)]
struct GizmoGeo {
    origin: Pos2,
    tips: [Option<Pos2>; 3],
    len_w: f64,
    hot: Option<usize>,
}

#[derive(Clone, Copy)]
struct GizmoDrag {
    axis: usize,
    start: Pos2,
    /// Translation along the axis so far (metres).
    delta_m: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], k: f64) -> [f64; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

/// Camera right, up and back (toward the viewer) axes in world space.
fn basis(v: &View3D) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let (cp, sp) = (v.pitch.cos(), v.pitch.sin());
    let (cy, sy) = (v.yaw.cos(), v.yaw.sin());
    let back = [cp * cy, cp * sy, sp];
    let f = [-back[0], -back[1], -back[2]];
    // right = normalize(f x z)
    let mut r = [f[1], -f[0], 0.0];
    let n = dot(r, r).sqrt();
    if n < 1e-9 {
        r = [1.0, 0.0, 0.0];
    } else {
        r = scale(r, 1.0 / n);
    }
    // up = r x f
    let u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    (r, u, back)
}

fn focal(rect: Rect) -> f64 {
    rect.width().min(rect.height()).max(1.0) as f64 * 0.5 / (0.5f64 * 0.8).tan()
}

/// Rect `View3D::show` will paint into when it is called next on `ui`.
pub fn viewport_rect(ui: &egui::Ui) -> Rect {
    Rect::from_min_size(ui.cursor().min, ui.available_size().max(Vec2::new(100.0, 100.0)))
}

/// Looks at the target from world direction `dir` (pointing from the target toward the eye).
pub fn look_from(v: &mut View3D, dir: [f64; 3]) {
    let n = dot(dir, dir).sqrt();
    if n < 1e-9 {
        return;
    }
    let d = scale(dir, 1.0 / n);
    v.pitch = d[2].clamp(-1.0, 1.0).asin().clamp(-MAX_PITCH, MAX_PITCH);
    // Keep the current heading when looking straight down or up.
    if d[0].abs() + d[1].abs() > 1e-6 {
        v.yaw = d[1].atan2(d[0]);
    }
}

/// Standard views by name: front, back, left, right, top, bottom, iso.
pub fn standard_view(v: &mut View3D, name: &str) {
    match name {
        "front" => look_from(v, [0.0, -1.0, 0.0]),
        "back" => look_from(v, [0.0, 1.0, 0.0]),
        "left" => look_from(v, [-1.0, 0.0, 0.0]),
        "right" => look_from(v, [1.0, 0.0, 0.0]),
        "top" => look_from(v, [0.0, 0.0, 1.0]),
        "bottom" => look_from(v, [0.0, 0.0, -1.0]),
        _ => {
            v.yaw = 0.78;
            v.pitch = 0.52;
        }
    }
}

/// Frames `b` keeping the current viewing direction.
pub fn fit(v: &mut View3D, b: Bounds) {
    v.fit_box(b.0, b.1);
}

/// Eye distance limits for a model with `bounds`: close enough to inspect it, far enough to lose it.
pub fn limits(bounds: Option<Bounds>) -> (f64, f64) {
    match bounds {
        Some((lo, hi)) => {
            let d = sub(hi, lo);
            let diag = dot(d, d).sqrt();
            ((0.05 * diag).max(MIN_DIST), (diag * 60.0).max(1.0))
        }
        None => (MIN_DIST, 1.0e3),
    }
}

/// Zooms by `k` (< 1 zooms in) about the pixel `at`, so the world point under it stays put.
fn zoom_at(v: &mut View3D, rect: Rect, at: Pos2, k: f64, min: f64, max: f64) {
    let (r, u, _) = basis(v);
    let per_px = v.dist / focal(rect);
    let c = rect.center();
    let off = add(scale(r, (at.x - c.x) as f64 * per_px), scale(u, -((at.y - c.y) as f64) * per_px));
    let old = v.dist;
    v.dist = (old * k).clamp(min, max.max(min * 10.0));
    let eff = v.dist / old;
    v.target = add(v.target, scale(off, 1.0 - eff));
    v.user_panned = true;
}

/// Layout rects of the orientation gizmo overlay and the top-left view bar.
#[derive(Clone, Copy)]
struct OverlayLayout {
    center: Pos2,
    gizmo_rect: Rect,
    home_rect: Rect,
    overlay_rect: Rect,
    bar_rect: Rect,
}

fn overlay_layout(rect: Rect, _live_ui_rect: Option<Rect>, bar_left_inset: f32, last_bar_rect: Option<Rect>) -> OverlayLayout {
    // Orientation gizmo + Home chip always sit at the top-right corner; render settings sit below them.
    let top_y = rect.top() + 14.0;
    let center = Pos2::new(rect.right() - AXIS_GIZMO_HALF - 14.0, top_y + AXIS_GIZMO_HALF);
    let gizmo_rect = Rect::from_center_size(center, Vec2::splat(AXIS_GIZMO_HALF * 2.0));
    let home_rect = Rect::from_center_size(center + Vec2::new(-38.0, -38.0), Vec2::splat(20.0));
    let overlay_rect = gizmo_rect.union(home_rect);
    let bar_min = rect.min + Vec2::new(8.0 + bar_left_inset.max(0.0), 8.0);
    let max_bar_w = (rect.right() - bar_min.x - AXIS_GIZMO_HALF * 2.0 - 24.0).max(120.0);
    let bar_rect = match last_bar_rect {
        Some(r) if (r.left() - bar_min.x).abs() <= 2.0 && (r.top() - bar_min.y).abs() <= 2.0 => {
            Rect::from_min_size(bar_min, Vec2::new(r.width().min(max_bar_w).max(60.0), r.height().clamp(20.0, 34.0)))
        }
        _ => Rect::from_min_size(bar_min, Vec2::new(208.0_f32.min(max_bar_w), 26.0)),
    };
    OverlayLayout { center, gizmo_rect, home_rect, overlay_rect, bar_rect }
}

/// Screen rect occupied by the top-right orientation gizmo + Home chip (for positioning legends below it).
pub fn gizmo_overlay_rect(rect: Rect, live_ui_rect: Option<Rect>) -> Rect {
    overlay_layout(rect, live_ui_rect, 0.0, None).overlay_rect
}

/// Processes orientation-gizmo orbit drag and overlay hover claiming for Results/Animation views
/// (`ext_nav == false`). Call before `View3D::show` camera input; returns `true` if the camera moved.
pub fn results_nav_begin(ui: &mut egui::Ui, v: &mut View3D, st: &mut NavState, rect: Rect) -> bool {
    let mut moved = false;
    let live_ui = v.live_ui_rect(rect);
    let lay = overlay_layout(rect, live_ui, st.bar_left_inset, st.last_bar_rect);
    let (hover, interact_pos, pressed, down, delta) = ui.input(|i| {
        let p = &i.pointer;
        let pressed = [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle]
            .into_iter()
            .find(|b| p.button_pressed(*b));
        let down = [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle]
            .map(|b| p.button_down(b));
        (p.hover_pos(), p.interact_pos(), pressed, down, p.delta())
    });
    let idx = |b: PointerButton| match b {
        PointerButton::Primary => 0,
        PointerButton::Secondary => 1,
        _ => 2,
    };
    let layer = ui.layer_id();
    let over_view = hover.is_some_and(|p| rect.contains(p) && ui.ctx().layer_id_at(p).is_none_or(|l| l == layer));
    let over_overlay = hover.is_some_and(|p| lay.overlay_rect.contains(p) || lay.bar_rect.contains(p) || live_ui.is_some_and(|r| r.contains(p)) || v.over_legend(p));
    st.claimed = over_view && over_overlay;

    st.axis_gizmo.just_finished_orbit = false;
    if st.axis_gizmo.button.is_none()
        && let Some(b @ (PointerButton::Primary | PointerButton::Middle)) = pressed
        && over_view
        && let Some(p) = hover
        && lay.gizmo_rect.contains(p)
        && !lay.home_rect.contains(p)
    {
        st.axis_gizmo.button = Some(b);
        st.axis_gizmo.start = p;
        st.axis_gizmo.orbiting = false;
        st.claimed = true;
    }
    if let Some(b) = st.axis_gizmo.button {
        if !down[idx(b)] {
            if st.axis_gizmo.orbiting {
                st.axis_gizmo.just_finished_orbit = true;
                st.claimed = true;
            }
            st.axis_gizmo.button = None;
            st.axis_gizmo.orbiting = false;
        } else {
            st.claimed = true;
            if !st.axis_gizmo.orbiting
                && let Some(p) = interact_pos.or(hover)
                && p.distance(st.axis_gizmo.start) >= AXIS_GIZMO_DRAG_PX
            {
                st.axis_gizmo.orbiting = true;
            }
            if st.axis_gizmo.orbiting && delta != Vec2::ZERO {
                v.yaw -= delta.x as f64 * 0.008;
                v.pitch = (v.pitch + delta.y as f64 * 0.008).clamp(-MAX_PITCH, MAX_PITCH);
                moved = true;
            }
        }
    }
    if moved {
        v.last_motion = ui.input(|i| i.time);
        ui.ctx().request_repaint();
    }
    moved
}

/// Paints the orientation gizmo and compact Reset / Fit / View / Persp bar for Results/Animation views.
/// Returns `(moved, gizmo_overlay_rect, bar_rect)`.
pub fn results_nav_finish(
    ui: &mut egui::Ui,
    v: &mut View3D,
    st: &mut NavState,
    rect: Rect,
    bounds: Option<Bounds>,
) -> (bool, Rect, Rect) {
    let mut moved = false;
    let dark = ui.visuals().dark_mode;
    let lay = overlay_layout(rect, v.live_ui_rect(rect), st.bar_left_inset, st.last_bar_rect);
    let hover = ui.input(|i| i.pointer.hover_pos());
    let layer = ui.layer_id();
    let over_view = hover.is_some_and(|p| rect.contains(p) && ui.ctx().layer_id_at(p).is_none_or(|l| l == layer));

    if draw_axis_gizmo(ui, v, st, rect, &lay, hover.filter(|_| over_view), bounds) {
        moved = true;
    }

    let bar_max = Rect::from_min_size(
        lay.bar_rect.min,
        Vec2::new((rect.right() - lay.bar_rect.left() - AXIS_GIZMO_HALF * 2.0 - 24.0).max(120.0), 30.0),
    );
    let mut bar_ui = ui.new_child(egui::UiBuilder::new().max_rect(bar_max).layout(egui::Layout::left_to_right(egui::Align::Center)));
    let frame_resp = egui::Frame::NONE
        .fill(theme::scrim_fill(dark))
        .stroke(Stroke::new(1.0, theme::popover_stroke(dark)))
        .corner_radius(theme::R_SM)
        .inner_margin(egui::Margin::symmetric(5, 2))
        .show(&mut bar_ui, |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui.small_button("Fit").on_hover_text("Fit model in view (double-click)").clicked()
                && let Some(b) = bounds
            {
                fit(v, b);
                moved = true;
            }
            if ui.small_button("Reset").on_hover_text("Reset camera to isometric view and fit").clicked() {
                standard_view(v, "iso");
                if let Some(b) = bounds {
                    fit(v, b);
                }
                moved = true;
            }
            ui.menu_button("View", |ui| {
                for (key, label) in [
                    ("front", "Front"),
                    ("back", "Back"),
                    ("left", "Left"),
                    ("right", "Right"),
                    ("top", "Top"),
                    ("bottom", "Bottom"),
                    ("iso", "Isometric"),
                ] {
                    if ui.button(label).clicked() {
                        standard_view(v, key);
                        moved = true;
                        ui.close();
                    }
                }
            });
            let proj = if v.ortho { "Ortho" } else { "Persp" };
            if ui.selectable_label(v.ortho, proj).on_hover_text("Toggle orthographic / perspective projection").clicked() {
                v.ortho = !v.ortho;
                moved = true;
            }
        });
    let actual_bar = frame_resp.response.rect;
    st.last_bar_rect = Some(actual_bar);
    if moved {
        v.last_motion = ui.input(|i| i.time);
        ui.ctx().request_repaint();
    }
    (moved, lay.overlay_rect, actual_bar)
}

/// Camera input of this frame (call before `View3D::show`, so the frame shows the new camera).
///
/// `bounds`: the model, for zoom limits and Fit all (middle double-click); `tool_active`: a pick /
/// sketch tool owns the left button, so it does not orbit. Returns true when the camera moved.
pub fn begin(ui: &mut egui::Ui, v: &mut View3D, st: &mut NavState, rect: Rect, bounds: Option<Bounds>, tool_active: bool) -> bool {
    v.ext_nav = true;
    let mut moved = false;
    let (min_dist, max_dist) = limits(bounds);
    let live_ui = v.live_ui_rect(rect);
    let lay = overlay_layout(rect, live_ui, st.bar_left_inset, st.last_bar_rect);

    let (hover, interact_pos, pressed, down, delta, mods, decided, mid_dbl, scroll, pinch) = ui.input(|i| {
        let p = &i.pointer;
        let pressed = [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle].into_iter().find(|b| p.button_pressed(*b));
        let down = [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle].map(|b| p.button_down(b));
        (
            p.hover_pos(),
            p.interact_pos(),
            pressed,
            down,
            p.delta(),
            i.modifiers,
            p.is_decidedly_dragging(),
            p.button_double_clicked(PointerButton::Middle),
            i.smooth_scroll_delta.y,
            i.zoom_delta(),
        )
    });
    let idx = |b: PointerButton| match b {
        PointerButton::Primary => 0,
        PointerButton::Secondary => 1,
        _ => 2,
    };

    let layer = ui.layer_id();
    let over_view = hover.is_some_and(|p| rect.contains(p) && ui.ctx().layer_id_at(p).is_none_or(|l| l == layer));
    let over_overlay = hover.is_some_and(|p| lay.overlay_rect.contains(p) || lay.bar_rect.contains(p) || live_ui.is_some_and(|r| r.contains(p)) || v.over_legend(p));
    let free = over_view && !over_overlay && !st.block_nav;
    st.claimed = (over_view && over_overlay) || st.block_nav;
    st.block_nav = false;

    // Orientation gizmo drag-to-orbit (primary or middle button anywhere on the gizmo area, excluding the Home chip)
    st.axis_gizmo.just_finished_orbit = false;
    if st.axis_gizmo.button.is_none()
        && let Some(b @ (PointerButton::Primary | PointerButton::Middle)) = pressed
        && over_view
        && let Some(p) = hover
        && lay.gizmo_rect.contains(p)
        && !lay.home_rect.contains(p)
    {
        st.axis_gizmo.button = Some(b);
        st.axis_gizmo.start = p;
        st.axis_gizmo.orbiting = false;
        st.claimed = true;
    }
    if let Some(b) = st.axis_gizmo.button {
        if !down[idx(b)] {
            if st.axis_gizmo.orbiting {
                st.axis_gizmo.just_finished_orbit = true;
                st.claimed = true;
            }
            st.axis_gizmo.button = None;
            st.axis_gizmo.orbiting = false;
        } else {
            st.claimed = true;
            if !st.axis_gizmo.orbiting
                && let Some(p) = interact_pos.or(hover)
                && p.distance(st.axis_gizmo.start) >= AXIS_GIZMO_DRAG_PX
            {
                st.axis_gizmo.orbiting = true;
            }
            if st.axis_gizmo.orbiting && delta != Vec2::ZERO {
                v.yaw -= delta.x as f64 * 0.008;
                v.pitch = (v.pitch + delta.y as f64 * 0.008).clamp(-MAX_PITCH, MAX_PITCH);
                moved = true;
            }
        }
    }

    // mouse / trackpad camera input
    if let Some(b) = pressed
        && free
        && st.axis_gizmo.button.is_none()
    {
        st.drag = Some(b);
        st.drag_mods = (mods.shift, mods.ctrl || mods.command);
    }
    if let Some(b) = st.drag {
        if !down[idx(b)] {
            st.drag = None;
        } else if decided && delta != Vec2::ZERO {
            let (shift, ctrl) = st.drag_mods;
            let per_px = v.dist / focal(rect);
            let mode = match b {
                PointerButton::Middle if ctrl => 'z',
                PointerButton::Middle if shift => 'p',
                PointerButton::Middle => 'o',
                PointerButton::Secondary if tool_active && !shift => 'o',
                PointerButton::Secondary => 'p',
                PointerButton::Primary if tool_active => ' ',
                PointerButton::Primary if shift => 'p',
                PointerButton::Primary => 'o',
                _ => ' ',
            };
            match mode {
                'o' => {
                    v.yaw -= delta.x as f64 * 0.008;
                    v.pitch = (v.pitch + delta.y as f64 * 0.008).clamp(-MAX_PITCH, MAX_PITCH);
                    moved = true;
                }
                'p' => {
                    let (r, u, _) = basis(v);
                    v.target = add(v.target, add(scale(r, -delta.x as f64 * per_px), scale(u, delta.y as f64 * per_px)));
                    v.user_panned = true;
                    moved = true;
                }
                'z' => {
                    v.dist = (v.dist * (delta.y as f64 * 0.01).exp()).clamp(min_dist, max_dist.max(min_dist * 10.0));
                    moved = true;
                }
                _ => {}
            }
        }
    }

    if free {
        let s = scroll as f64 + (pinch as f64 - 1.0) * 200.0;
        if s != 0.0
            && let Some(p) = hover
        {
            let k = (-s * 0.0015).exp().clamp(0.5, 2.0);
            zoom_at(v, rect, p, k, min_dist, max_dist);
            moved = true;
        }
        if mid_dbl && let Some(b) = bounds {
            fit(v, b);
            moved = true;
        }
    }
    v.dist = v.dist.clamp(min_dist, max_dist.max(min_dist * 10.0));
    if moved {
        // the software renderer drops to a lower resolution while the camera moves
        v.last_motion = ui.input(|i| i.time);
        ui.ctx().request_repaint();
    }
    moved
}

/// Orientation gizmo and view bar over the viewport (call after `View3D::show`); applies their clicks.
/// `selection`: bounds of the selected entity for Zoom to selection.
pub fn finish(ui: &mut egui::Ui, v: &mut View3D, st: &mut NavState, rect: Rect, bounds: Option<Bounds>, selection: Option<Bounds>) -> bool {
    let mut moved = false;
    let dark = ui.visuals().dark_mode;
    let lay = overlay_layout(rect, v.live_ui_rect(rect), st.bar_left_inset, st.last_bar_rect);
    let hover = ui.input(|i| i.pointer.hover_pos());
    let layer = ui.layer_id();
    let over_view = hover.is_some_and(|p| rect.contains(p) && ui.ctx().layer_id_at(p).is_none_or(|l| l == layer));

    if draw_axis_gizmo(ui, v, st, rect, &lay, hover.filter(|_| over_view), bounds) {
        moved = true;
    }

    let bar_max = Rect::from_min_size(
        lay.bar_rect.min,
        Vec2::new((rect.right() - lay.bar_rect.left() - AXIS_GIZMO_HALF * 2.0 - 24.0).max(120.0), 30.0),
    );
    let mut bar_ui = ui.new_child(egui::UiBuilder::new().max_rect(bar_max).layout(egui::Layout::left_to_right(egui::Align::Center)));
    let frame_resp = egui::Frame::NONE
        .fill(theme::scrim_fill(dark))
        .stroke(Stroke::new(1.0, theme::popover_stroke(dark)))
        .corner_radius(theme::R_SM)
        .inner_margin(egui::Margin::symmetric(5, 2))
        .show(&mut bar_ui, |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if ui.small_button("Fit").on_hover_text("Fit all (middle double-click)").clicked()
                && let Some(b) = bounds
            {
                fit(v, b);
                moved = true;
            }
            if ui.add_enabled(selection.is_some(), egui::Button::new("Zoom sel").small()).on_hover_text("Zoom to the selected body / feature").clicked()
                && let Some(b) = selection
            {
                fit(v, b);
                moved = true;
            }
            ui.menu_button("View", |ui| {
                for (key, label) in [("front", "Front"), ("back", "Back"), ("left", "Left"), ("right", "Right"), ("top", "Top"), ("bottom", "Bottom"), ("iso", "Isometric")] {
                    if ui.button(label).clicked() {
                        standard_view(v, key);
                        moved = true;
                        ui.close();
                    }
                }
            });
            let proj = if v.ortho { "Ortho" } else { "Persp" };
            if ui.selectable_label(v.ortho, proj).on_hover_text("Toggle orthographic / perspective projection").clicked() {
                v.ortho = !v.ortho;
                moved = true;
            }
        });
    st.last_bar_rect = Some(frame_resp.response.rect);
    if moved {
        v.last_motion = ui.input(|i| i.time);
        ui.ctx().request_repaint();
    }
    moved
}

// ---------------------------------------------------------------------------
// Tri-axis orientation gizmo
// ---------------------------------------------------------------------------

/// Length (px) of one axis arm of the orientation gizmo, from its centre to a handle centre.
const AXIS_ARM_PX: f32 = 30.0;
/// Radius (px) of a positive-axis handle; negative-axis handles are slightly smaller with ringed contrast.
const AXIS_HANDLE_PX: f32 = 8.5;
const AXIS_HANDLE_NEG_PX: f32 = 7.2;
const AXIS_NAMES: [&str; 3] = ["X", "Y", "Z"];
const AXIS_NEG_NAMES: [&str; 3] = ["-X", "-Y", "-Z"];
/// View names when looking from the positive / negative end of each axis.
const AXIS_VIEWS: [[&str; 2]; 3] = [["Right", "Left"], ["Back", "Front"], ["Top", "Bottom"]];

/// One clickable end of an axis arm: `+X`, `-X`, `+Y`, `-Y`, `+Z` or `-Z`.
#[derive(Clone, Copy)]
struct AxisHandle {
    axis: usize,
    negative: bool,
    pos: Pos2,
    /// Component of the axis direction toward the viewer (1 = pointing at the viewer).
    depth: f64,
}

impl AxisHandle {
    /// World direction from the target toward the eye when the view snaps to this handle.
    fn direction(self) -> [f64; 3] {
        let mut d = [0.0; 3];
        d[self.axis] = if self.negative { -1.0 } else { 1.0 };
        d
    }

    fn radius(self) -> f32 {
        if self.negative { AXIS_HANDLE_NEG_PX } else { AXIS_HANDLE_PX }
    }

    fn tooltip(self) -> String {
        let sign = if self.negative { "-" } else { "+" };
        format!("{} view (look from {sign}{})", AXIS_VIEWS[self.axis][self.negative as usize], AXIS_NAMES[self.axis])
    }
}

/// The six handles for the camera `(r, u, back)`, sorted back to front (painter's order).
fn axis_handles(center: Pos2, r: [f64; 3], u: [f64; 3], back: [f64; 3]) -> [AxisHandle; 6] {
    let mut out = [AxisHandle { axis: 0, negative: false, pos: center, depth: 0.0 }; 6];
    for (k, h) in out.iter_mut().enumerate() {
        let axis = k % 3;
        let negative = k >= 3;
        let mut d = [0.0; 3];
        d[axis] = if negative { -1.0 } else { 1.0 };
        *h = AxisHandle {
            axis,
            negative,
            pos: Pos2::new(center.x + dot(d, r) as f32 * AXIS_ARM_PX, center.y - dot(d, u) as f32 * AXIS_ARM_PX),
            depth: dot(d, back),
        };
    }
    out.sort_by(|a, b| a.depth.total_cmp(&b.depth));
    out
}

/// Handle under `p`; the one nearest to the viewer wins where handles overlap.
fn hit_test_axis_handles(handles: &[AxisHandle; 6], p: Pos2) -> Option<AxisHandle> {
    handles.iter().rev().find(|h| h.pos.distance(p) <= h.radius() + 1.5).copied()
}

fn paint_home_icon(painter: &egui::Painter, c: Pos2, col: Color32) {
    let stroke = Stroke::new(1.35, col);
    // Roof chevron
    painter.add(Shape::line(vec![c + Vec2::new(-5.2, 0.2), c + Vec2::new(0.0, -4.8), c + Vec2::new(5.2, 0.2)], stroke));
    // Walls & floor
    painter.add(Shape::line(vec![c + Vec2::new(-3.6, -0.4), c + Vec2::new(-3.6, 4.4), c + Vec2::new(3.6, 4.4), c + Vec2::new(3.6, -0.4)], stroke));
}

fn draw_axis_gizmo(ui: &mut egui::Ui, v: &mut View3D, st: &NavState, clip: Rect, lay: &OverlayLayout, hover: Option<Pos2>, bounds: Option<Bounds>) -> bool {
    let mut moved = false;
    let (r, u, back) = basis(v);
    let dark = ui.visuals().dark_mode;
    let orbiting = st.axis_gizmo.orbiting;
    let over_any = hover.is_some_and(|p| lay.overlay_rect.contains(p));
    let active = over_any || orbiting;

    let handles = axis_handles(lay.center, r, u, back);
    let over_chip = hover.is_some_and(|p| lay.home_rect.contains(p));
    let hovered = if orbiting || over_chip { None } else { hover.and_then(|p| hit_test_axis_handles(&handles, p)) };

    let painter = ui.painter_at(clip);
    let seam_col = theme::popover_stroke(dark);
    let hover_stroke = ui.visuals().strong_text_color();
    let hover_fill = theme::accent(dark);
    let scrim = theme::scrim_fill(dark);

    // 1. Soft themed scrim disc behind the arms: marks the area where a drag orbits the camera.
    let disc_alpha = if orbiting {
        0.95
    } else if active {
        0.82
    } else {
        0.55
    };
    painter.circle(
        lay.center,
        AXIS_GIZMO_HALF - 4.0,
        scrim.gamma_multiply(disc_alpha),
        Stroke::new(1.0, if orbiting { hover_fill } else { seam_col.gamma_multiply(disc_alpha) }),
    );

    // 2. Axis arms: full strength toward the positive end, softer toward the negative end.
    for k in 0..3 {
        let col = theme::vp_axis(k, dark);
        let pos_end = handles.iter().find(|h| h.axis == k && !h.negative).map(|h| h.pos).unwrap_or(lay.center);
        let neg_end = handles.iter().find(|h| h.axis == k && h.negative).map(|h| h.pos).unwrap_or(lay.center);
        painter.line_segment([lay.center, neg_end], Stroke::new(1.5, col.gamma_multiply(0.55)));
        painter.line_segment([lay.center, pos_end], Stroke::new(2.4, col));
    }

    // 3. Handles back to front.
    for h in &handles {
        let hot = hovered.is_some_and(|x| x.axis == h.axis && x.negative == h.negative);
        let col = theme::vp_axis(h.axis, dark);
        if h.negative {
            let fill = if hot { col } else { scrim };
            let stroke_col = if hot { hover_stroke } else { col };
            painter.circle(h.pos, h.radius(), fill, Stroke::new(if hot { 1.8 } else { 1.4 }, stroke_col));
            let txt_col = if hot { theme::on_solid(col) } else { col };
            painter.text(h.pos, Align2::CENTER_CENTER, AXIS_NEG_NAMES[h.axis], FontId::proportional(theme::FONT_MIN), txt_col);
        } else {
            painter.circle(h.pos, h.radius(), col, Stroke::new(if hot { 1.8 } else { 1.0 }, if hot { hover_stroke } else { seam_col }));
            painter.text(h.pos, Align2::CENTER_CENTER, AXIS_NAMES[h.axis], FontId::proportional(theme::FONT_MIN), theme::on_solid(col));
        }
    }

    // 4. Handle hover tooltip + click snap.
    if let Some(h) = hovered {
        let tip_pos = hover.unwrap_or(lay.center);
        ui.interact(Rect::from_center_size(tip_pos, Vec2::splat(2.0)), ui.scope_id().with("axis_gizmo_handle_tip"), Sense::hover()).on_hover_text(h.tooltip());
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        if !st.axis_gizmo.just_finished_orbit && ui.input(|i| i.pointer.primary_clicked()) {
            look_from(v, h.direction());
            moved = true;
        }
    }

    // 5. Home button chip (top-left of the gizmo)
    let may_hover = hover.is_some() && !orbiting;
    let home_resp = ui.interact(lay.home_rect, ui.scope_id().with("axis_gizmo_home"), Sense::click());
    let home_hot = may_hover && home_resp.hovered();
    let chip_alpha = if home_hot {
        0.95
    } else if active {
        0.78
    } else {
        0.48
    };
    let chip_bg = if home_hot {
        hover_fill
    } else {
        scrim.gamma_multiply(chip_alpha)
    };
    let chip_border = if home_hot { hover_stroke } else { seam_col };
    let icon_col = if home_hot {
        theme::on_solid(hover_fill)
    } else {
        ui.visuals().text_color().gamma_multiply(if active { 0.95 } else { 0.78 })
    };
    painter.circle(lay.home_rect.center(), 9.5, chip_bg, Stroke::new(1.0, chip_border));
    paint_home_icon(&painter, lay.home_rect.center(), icon_col);
    let home_resp = if may_hover { home_resp.on_hover_text("Home (Isometric View)") } else { home_resp };
    if home_resp.clicked() {
        standard_view(v, "iso");
        if let Some(b) = bounds {
            fit(v, b);
        }
        moved = true;
    }

    // 6. Cursor feedback for home chip / orbiting / grab
    if home_hot {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    } else if orbiting {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
    } else if over_any && hovered.is_none() && !over_chip {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }

    moved
}

/// Bounds of one body's vertices (metres), for Zoom to selection.
pub fn verts_bounds(verts: &[[f64; 3]]) -> Option<Bounds> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in verts {
        for k in 0..3 {
            if p[k].is_finite() {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    lo[0].is_finite().then_some((lo, hi))
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Screen position of world point `p` under the camera `View3D::show` uses for `rect`.
fn project(v: &View3D, rect: Rect, p: [f64; 3]) -> Option<Pos2> {
    let (r, u, back) = basis(v);
    let foc = focal(rect);
    let c = rect.center();
    if v.ortho {
        let d = sub(p, v.target);
        let s = foc / v.dist.max(1e-9);
        return Some(Pos2::new(c.x + (dot(d, r) * s) as f32, c.y - (dot(d, u) * s) as f32));
    }
    let eye = add(v.target, scale(back, v.dist));
    let d = sub(p, eye);
    let z = -dot(d, back);
    if z <= 1e-6 {
        return None;
    }
    Some(Pos2::new(c.x + (dot(d, r) / z * foc) as f32, c.y - (dot(d, u) / z * foc) as f32))
}

fn dist_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_sq();
    if l2 < 1e-6 {
        return p.distance(a);
    }
    let t = (((p - a).x * ab.x + (p - a).y * ab.y) / l2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Gizmo input (call before `View3D::show`, after [`begin`]): three axis arrows at `center`
/// (world, metres). Dragging an arrow slides along that axis; returns `(axis, translation in
/// metres)` once, when the button is released. While the pointer is on the gizmo the camera
/// (and the viewport click) leave it alone. Draw it with [`gizmo_draw`] after `show`.
pub fn gizmo_update(ui: &mut egui::Ui, v: &View3D, st: &mut NavState, rect: Rect, center: [f64; 3]) -> Option<(usize, f64)> {
    st.gz = None;
    let len_w = v.dist * 0.12;
    let origin = project(v, rect, center)?;
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let tips = [0, 1, 2].map(|k| project(v, rect, add(center, scale(axes[k], len_w))));
    let (hover, pressed, down) = ui.input(|i| (i.pointer.hover_pos(), i.pointer.primary_pressed(), i.pointer.primary_down()));
    let layer = ui.layer_id();
    let over_view = hover.is_some_and(|p| rect.contains(p) && ui.ctx().layer_id_at(p).is_none_or(|l| l == layer));

    let mut hot: Option<usize> = None;
    if st.gizmo.is_none()
        && over_view
        && let Some(h) = hover
    {
        let mut best = 9.0f32;
        for (k, t) in tips.iter().enumerate() {
            if let Some(t) = t {
                let d = dist_to_segment(h, origin, *t);
                if d < best {
                    best = d;
                    hot = Some(k);
                }
            }
        }
    }
    if st.gizmo.is_none()
        && over_view
        && pressed
        && let Some(k) = hot
        && let Some(p) = hover
    {
        st.gizmo = Some(GizmoDrag { axis: k, start: p, delta_m: 0.0 });
    }

    let mut result = None;
    if let Some(mut g) = st.gizmo {
        if down {
            if let (Some(p), Some(t)) = (hover, tips[g.axis]) {
                let s = t - origin;
                let l = s.length().max(1.0);
                let along = ((p - g.start).x * s.x + (p - g.start).y * s.y) / l;
                g.delta_m = (along / l) as f64 * len_w;
                st.gizmo = Some(g);
            }
            ui.ctx().request_repaint();
        } else {
            if g.delta_m.abs() > 1e-6 {
                result = Some((g.axis, g.delta_m));
            }
            st.gizmo = None;
        }
    }
    st.block_nav = hot.is_some() || st.gizmo.is_some();
    st.claimed |= st.block_nav;
    st.gz = Some(GizmoGeo { origin, tips, len_w, hot });
    if hot.is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
    }
    result
}

/// Paints the gizmo prepared by [`gizmo_update`] (call after `View3D::show`).
pub fn gizmo_draw(ui: &mut egui::Ui, st: &mut NavState, rect: Rect) {
    let Some(geo) = st.gz.take() else { return };
    let dark = ui.visuals().dark_mode;
    let cols = [theme::vp_axis(0, dark), theme::vp_axis(1, dark), theme::vp_axis(2, dark)];
    let painter = ui.painter().with_clip_rect(rect);
    let active = st.gizmo.map(|g| g.axis).or(geo.hot);
    for (k, t) in geo.tips.iter().enumerate() {
        let Some(t) = t else { continue };
        let w = if active == Some(k) { 3.5 } else { 2.2 };
        let col = cols[k];
        painter.line_segment([geo.origin, *t], egui::Stroke::new(w, col));
        let d = *t - geo.origin;
        if d.length() > 2.0 {
            let u = d.normalized();
            let n = Vec2::new(-u.y, u.x);
            painter.add(egui::Shape::convex_polygon(vec![*t + u * 9.0, *t - u * 3.0 + n * 5.0, *t - u * 3.0 - n * 5.0], col, egui::Stroke::NONE));
        }
    }
    painter.circle(geo.origin, 4.0, ui.visuals().strong_text_color(), Stroke::new(1.5, theme::scrim_fill(dark)));
    if let Some(g) = st.gizmo
        && let Some(t) = geo.tips[g.axis]
    {
        let shift = (t - geo.origin) * (g.delta_m / geo.len_w) as f32;
        painter.line_segment([geo.origin + shift, t + shift], egui::Stroke::new(2.0, cols[g.axis].gamma_multiply(0.65)));
        let label = format!("{:+.2} mm", g.delta_m * 1000.0);
        let galley = painter.layout_no_wrap(label, FontId::proportional(12.0), cols[g.axis]);
        let pad = Vec2::new(6.0, 3.0);
        let size = galley.size() + pad * 2.0;
        let mut pill = Rect::from_min_size(geo.origin + shift + Vec2::new(10.0, -size.y - 6.0), size);
        let dx = if pill.right() > rect.right() - 4.0 { (rect.right() - 4.0) - pill.right() } else if pill.left() < rect.left() + 4.0 { (rect.left() + 4.0) - pill.left() } else { 0.0 };
        let dy = if pill.top() < rect.top() + 4.0 { (rect.top() + 4.0) - pill.top() } else if pill.bottom() > rect.bottom() - 4.0 { (rect.bottom() - 4.0) - pill.bottom() } else { 0.0 };
        pill = pill.translate(Vec2::new(dx, dy));
        painter.rect_filled(pill, CornerRadius::same(theme::R_SM), theme::scrim_fill(dark));
        painter.rect_stroke(pill, CornerRadius::same(theme::R_SM), Stroke::new(1.0, theme::popover_stroke(dark)), StrokeKind::Inside);
        painter.galley(pill.min + pad, galley, cols[g.axis]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect() -> Rect {
        Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(800.0, 600.0))
    }

    fn cam(yaw: f64, pitch: f64) -> View3D {
        View3D { yaw, pitch, dist: 2.0, target: [0.1, -0.2, 0.3], ..Default::default() }
    }

    #[test]
    fn look_from_sets_the_eye_direction() {
        let mut v = cam(0.3, 0.2);
        look_from(&mut v, [0.0, -1.0, 0.0]);
        let (_, _, back) = basis(&v);
        assert!((back[1] + 1.0).abs() < 1e-9 && back[0].abs() < 1e-9 && back[2].abs() < 1e-9, "{back:?}");
        // straight down keeps the heading and stays off the pole
        let mut v = cam(0.7, 0.1);
        look_from(&mut v, [0.0, 0.0, 1.0]);
        assert_eq!(v.yaw, 0.7);
        assert!(v.pitch > 1.4 && v.pitch <= MAX_PITCH);
        // a zero vector changes nothing
        let mut v = cam(0.7, 0.1);
        look_from(&mut v, [0.0; 3]);
        assert_eq!((v.yaw, v.pitch), (0.7, 0.1));
    }

    #[test]
    fn standard_views_look_along_their_axes() {
        for (name, want) in [("front", [0.0, -1.0, 0.0]), ("back", [0.0, 1.0, 0.0]), ("left", [-1.0, 0.0, 0.0]), ("right", [1.0, 0.0, 0.0])] {
            let mut v = cam(1.1, 0.4);
            standard_view(&mut v, name);
            let (_, _, back) = basis(&v);
            for k in 0..3 {
                assert!((back[k] - want[k]).abs() < 1e-9, "{name}: {back:?}");
            }
        }
        let mut v = cam(0.0, 0.0);
        standard_view(&mut v, "top");
        assert!(basis(&v).2[2] > 0.99);
        standard_view(&mut v, "bottom");
        assert!(basis(&v).2[2] < -0.99);
        standard_view(&mut v, "iso");
        assert!(v.pitch > 0.0);
    }

    #[test]
    fn basis_is_orthonormal() {
        let v = cam(0.8, 0.5);
        let (r, u, b) = basis(&v);
        for (a, c, want) in [(r, u, 0.0), (r, b, 0.0), (u, b, 0.0), (r, r, 1.0), (u, u, 1.0), (b, b, 1.0)] {
            assert!((dot(a, c) - want).abs() < 1e-9);
        }
    }

    /// World point on the plane through the target facing the camera that projects to `at`.
    fn plane_point(v: &View3D, rect: Rect, at: Pos2) -> [f64; 3] {
        let (r, u, _) = basis(v);
        let per_px = v.dist / focal(rect);
        let c = rect.center();
        add(v.target, add(scale(r, (at.x - c.x) as f64 * per_px), scale(u, -((at.y - c.y) as f64) * per_px)))
    }

    #[test]
    fn zoom_at_keeps_the_point_under_the_cursor() {
        for ortho in [false, true] {
            let mut v = cam(0.6, 0.35);
            v.ortho = ortho;
            let at = Pos2::new(600.0, 150.0);
            let p = plane_point(&v, rect(), at);
            zoom_at(&mut v, rect(), at, 0.7, 0.03, 100.0);
            let after = project(&v, rect(), p).expect("in front of the camera");
            assert!(after.distance(at) < 0.05, "ortho={ortho}: {after:?} vs {at:?}");
            assert!((v.dist - 1.4).abs() < 1e-9);
        }
    }

    #[test]
    fn zoom_is_clamped_and_leaves_the_target_at_the_limit() {
        let mut v = cam(0.6, 0.35);
        let t0 = v.target;
        zoom_at(&mut v, rect(), Pos2::new(600.0, 150.0), 0.001, 1.9, 100.0);
        assert!((v.dist - 1.9).abs() < 1e-12);
        let mut w = cam(0.6, 0.35);
        zoom_at(&mut w, rect(), Pos2::new(600.0, 150.0), 1.0, 0.03, 100.0);
        assert_eq!(w.target, t0, "no zoom, no drift");
    }

    #[test]
    fn limits_scale_with_the_part() {
        let small = limits(Some(([0.0; 3], [0.025, 0.0, 0.0])));
        assert_eq!(small.0, MIN_DIST, "a 25 mm part can still be framed (fit distance is 1.6 diagonals)");
        assert!(small.0 < 1.6 * 0.025 + 0.03);
        let big = limits(Some(([0.0; 3], [10.0, 0.0, 0.0])));
        assert!((big.0 - 0.5).abs() < 1e-12 && big.1 >= 600.0);
        assert_eq!(limits(None).0, MIN_DIST);
    }

    #[test]
    fn project_matches_the_view_camera_formula() {
        // The same maths as `View3D::show` / `Cam::p`: eye = target + back * dist, forward = -back,
        // perspective x/z * focal, orthographic x * focal / dist.
        let r0 = rect();
        for ortho in [false, true] {
            let mut v = cam(0.9, 0.4);
            v.ortho = ortho;
            let (r, u, back) = basis(&v);
            let f = scale(back, -1.0);
            let eye = add(v.target, scale(back, v.dist));
            let foc = r0.width().min(r0.height()) as f64 * 0.5 / (0.5f64 * 0.8).tan();
            let ortho_scale = foc / v.dist;
            for w in [[0.0, 0.0, 0.0], [0.3, 0.1, -0.2], [-0.4, 0.5, 0.25]] {
                let d = sub(w, eye);
                let z = dot(d, f);
                let (x, y) = (dot(d, r), dot(d, u));
                let c = r0.center();
                let want = if ortho {
                    Pos2::new((c.x as f64 + x * ortho_scale) as f32, (c.y as f64 - y * ortho_scale) as f32)
                } else {
                    Pos2::new((c.x as f64 + x / z * foc) as f32, (c.y as f64 - y / z * foc) as f32)
                };
                let got = project(&v, r0, w).expect("visible");
                assert!(got.distance(want) < 0.01, "ortho={ortho} {w:?}: {got:?} vs {want:?}");
            }
        }
        // the target is at the viewport centre, and a point behind the eye is not drawn
        let v = cam(0.9, 0.4);
        assert!(project(&v, r0, v.target).unwrap().distance(r0.center()) < 1e-3);
        let (_, _, back) = basis(&v);
        assert!(project(&v, r0, add(v.target, scale(back, 10.0))).is_none());
    }

    #[test]
    fn segment_distance() {
        let a = Pos2::new(0.0, 0.0);
        let b = Pos2::new(10.0, 0.0);
        assert!((dist_to_segment(Pos2::new(5.0, 3.0), a, b) - 3.0).abs() < 1e-6);
        assert!((dist_to_segment(Pos2::new(-4.0, 3.0), a, b) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn axis_handles_follow_the_camera_and_snap_to_their_axis() {
        let center = Pos2::new(500.0, 100.0);
        // Front view (eye on -Y): +X to the right, +Z up, the -Y handle faces the viewer.
        let mut v = cam(0.0, 0.0);
        standard_view(&mut v, "front");
        let (r, u, back) = basis(&v);
        let hs = axis_handles(center, r, u, back);
        let find = |axis: usize, negative: bool| hs.iter().copied().find(|h| h.axis == axis && h.negative == negative).unwrap();
        assert!((find(0, false).pos - (center + Vec2::new(AXIS_ARM_PX, 0.0))).length() < 1e-3);
        assert!((find(2, false).pos - (center + Vec2::new(0.0, -AXIS_ARM_PX))).length() < 1e-3);
        assert!(find(1, true).depth > 0.99 && find(1, false).depth < -0.99);
        // at the centre the near (-Y) handle wins over the far (+Y) one
        let hit = hit_test_axis_handles(&hs, center).expect("handle at centre");
        assert!(hit.axis == 1 && hit.negative);
        assert_eq!(hit.direction(), [0.0, -1.0, 0.0]);
        assert_eq!(hit.tooltip(), "Front view (look from -Y)");
        // a click on +X handle looks from +X
        let hit = hit_test_axis_handles(&hs, find(0, false).pos).expect("+X handle");
        let mut w = cam(0.4, 0.3);
        look_from(&mut w, hit.direction());
        assert!((basis(&w).2[0] - 1.0).abs() < 1e-9);
        // empty space between handles hits nothing
        assert!(hit_test_axis_handles(&hs, center + Vec2::new(AXIS_ARM_PX * 0.5, 20.0)).is_none());
        assert_eq!(find(2, false).tooltip(), "Top view (look from +Z)");
    }
}
