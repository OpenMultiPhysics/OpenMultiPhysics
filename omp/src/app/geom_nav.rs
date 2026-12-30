//! CAD-style navigation for the geometry editor's 3D viewports.
//!
//! `View3D::show` has a fixed, trackpad-hostile camera: the orbit pivot never follows the cursor, a
//! scroll zooms about the screen centre (so a part drifts out of view), panning needs Shift or the
//! right button, and there is no way back to a standard view. With `View3D::ext_nav` set, `show`
//! leaves the camera alone and this module drives it, using the bindings of the embedded CAD viewport:
//!
//! * middle drag: orbit, Shift + middle drag: pan, Ctrl + middle drag: zoom, middle double-click: fit;
//! * left drag on empty space: orbit (Shift: pan; a brush or box tool takes it), right drag: pan;
//! * wheel / pinch: zoom toward the point under the cursor; F or a free left double-click: fit;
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
use eframe::egui::{
    self, Align2, Color32, FontId, PointerButton, Pos2, Rect, Sense, Shape, Stroke, Vec2,
};
use omp_core::math::{v3_add as add, v3_dot as dot, v3_scale as scale, v3_sub as sub};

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
    /// The pointer is on the orientation gizmo or the view bar (their clicks are not the viewport's).
    claimed: bool,
    /// Optional horizontal left-inset (px) for the top-left view bar when a left floating panel is open.
    pub bar_left_inset: f32,
    /// Actual rendered screen rect of the top-left view bar on the previous frame (avoids dead-zone padding).
    last_bar_rect: Option<Rect>,
    /// Set by the host while left clicks pick or edit something, so a left double-click is not "Fit".
    pub left_is_pick: bool,
}

impl NavState {
    /// The pointer is on a navigation overlay: ignore the viewport click of this frame.
    pub fn claimed(&self) -> bool {
        self.claimed
    }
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

/// Eye distance limits for a model with `bounds`: scaled with the part diagonal (down to `1e-4 m`,
/// tighter when `ortho` is enabled) so millimetre-scale parts zoom cleanly without hitting the 30 mm
/// perspective floor, and far enough to frame the whole domain.
pub fn limits_for(bounds: Option<Bounds>, ortho: bool) -> (f64, f64) {
    match bounds {
        Some((lo, hi)) => {
            let d = sub(hi, lo);
            let diag = dot(d, d).sqrt();
            let min = if ortho {
                (diag * 0.01).clamp(1.0e-4, MIN_DIST)
            } else {
                (diag * 0.05).clamp(1.0e-4, MIN_DIST)
            };
            (min, (diag * 60.0).max(1.0e3))
        }
        None => (if ortho { 1.0e-4 } else { MIN_DIST }, 1.0e3),
    }
}

/// Eye distance limits for a perspective view of a model with `bounds`.
pub fn limits(bounds: Option<Bounds>) -> (f64, f64) {
    limits_for(bounds, false)
}

/// Applies a multiplicative zoom factor `k` without ever forcing `dist` outward when zooming in
/// or jumping inward when already farther than `max`.
pub(crate) fn apply_zoom_factor(dist: f64, k: f64, min: f64, max: f64) -> f64 {
    let cur = if dist.is_finite() { dist.max(min) } else { min };
    let hi = max.max(min * 10.0);
    let next = cur * k;
    if next < cur {
        next.max(min)
    } else {
        next.clamp(min, hi.max(cur))
    }
}

/// Zooms by `k` (< 1 zooms in) about the pixel `at`, so the world point under it stays put.
fn zoom_at(v: &mut View3D, rect: Rect, at: Pos2, k: f64, min: f64, max: f64) {
    let (r, u, _) = basis(v);
    let per_px = v.dist / focal(rect);
    let c = rect.center();
    let off = add(scale(r, (at.x - c.x) as f64 * per_px), scale(u, -((at.y - c.y) as f64) * per_px));
    let old = v.dist;
    v.dist = apply_zoom_factor(old, k, min, max);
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

fn overlay_layout(
    rect: Rect,
    _live_ui_rect: Option<Rect>,
    _bar_left_inset: f32,
    last_bar_rect: Option<Rect>,
) -> OverlayLayout {
    // Orientation gizmo + Home chip sit at the top-right corner; the 2-row Fit/Reset + View/Persp
    // bar sits right-aligned directly below the gizmo.
    let top_y = rect.top() + 14.0;
    let center = Pos2::new(rect.right() - AXIS_GIZMO_HALF - 14.0, top_y + AXIS_GIZMO_HALF);
    let gizmo_rect = Rect::from_center_size(center, Vec2::splat(AXIS_GIZMO_HALF * 2.0));
    let home_rect = Rect::from_center_size(center + Vec2::new(-38.0, -38.0), Vec2::splat(20.0));
    let overlay_rect = gizmo_rect.union(home_rect);
    let bar_top = overlay_rect.bottom() + 8.0;
    let bar_right = rect.right() - 8.0;
    let max_bar_w = 160.0_f32.min((rect.width() - 16.0).max(80.0));
    let bar_rect = match last_bar_rect {
        Some(r) if (r.right() - bar_right).abs() <= 2.0 && (r.top() - bar_top).abs() <= 2.0 => {
            let w = r.width().min(max_bar_w).max(52.0);
            let h = r.height().clamp(20.0, 36.0);
            Rect::from_min_size(Pos2::new(bar_right - w, bar_top), Vec2::new(w, h))
        }
        _ => {
            let w = 92.0_f32.min(max_bar_w);
            Rect::from_min_size(Pos2::new(bar_right - w, bar_top), Vec2::new(w, 26.0))
        }
    };
    OverlayLayout { center, gizmo_rect, home_rect, overlay_rect, bar_rect }
}

/// Draws the compact `Persp / Ortho` projection toggle (placed to the right of the top-left
/// render settings controls; standard axis views are handled by the orientation gizmo).
pub fn draw_view_persp(ui: &mut egui::Ui, v: &mut View3D) -> bool {
    let mut moved = false;
    let proj = if v.ortho { "Ortho" } else { "Persp" };
    if ui.selectable_label(v.ortho, proj).on_hover_text("Toggle orthographic / perspective projection").clicked() {
        v.ortho = !v.ortho;
        moved = true;
    }
    if moved {
        v.last_motion = ui.input(|i| i.time);
        ui.ctx().request_repaint();
    }
    moved
}

/// Screen rect occupied by the top-right orientation gizmo + Home chip (and the nav bar below it).
pub fn gizmo_overlay_rect(rect: Rect, live_ui_rect: Option<Rect>) -> Rect {
    let lay = overlay_layout(rect, live_ui_rect, 0.0, None);
    lay.overlay_rect.union(lay.bar_rect)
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
        let down = [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle].map(|b| p.button_down(b));
        (p.hover_pos(), p.interact_pos(), pressed, down, p.delta())
    });
    let idx = |b: PointerButton| match b {
        PointerButton::Primary => 0,
        PointerButton::Secondary => 1,
        _ => 2,
    };
    let layer = ui.layer_id();
    let over_view = hover.is_some_and(|p| rect.contains(p) && ui.ctx().layer_id_at(p).is_none_or(|l| l == layer));
    let over_overlay = hover
        .is_some_and(|p| lay.overlay_rect.contains(p) || live_ui.is_some_and(|r| r.contains(p)) || v.over_legend(p));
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

/// Paints the orientation gizmo + Home chip for Results/Animation views (Fit/Reset are handled by
/// the Home chip and double-click). Returns `(moved, gizmo_overlay_rect, gizmo_overlay_rect)`.
pub fn results_nav_finish(
    ui: &mut egui::Ui,
    v: &mut View3D,
    st: &mut NavState,
    rect: Rect,
    bounds: Option<Bounds>,
) -> (bool, Rect, Rect) {
    let mut moved = false;
    let lay = overlay_layout(rect, v.live_ui_rect(rect), st.bar_left_inset, st.last_bar_rect);
    let hover = ui.input(|i| i.pointer.hover_pos());
    let layer = ui.layer_id();
    let over_view = hover.is_some_and(|p| rect.contains(p) && ui.ctx().layer_id_at(p).is_none_or(|l| l == layer));

    if draw_axis_gizmo(ui, v, st, rect, &lay, hover.filter(|_| over_view), bounds) {
        moved = true;
    }

    st.last_bar_rect = None;
    if moved {
        v.last_motion = ui.input(|i| i.time);
        ui.ctx().request_repaint();
    }
    (moved, lay.overlay_rect, lay.overlay_rect)
}

/// Camera input of this frame (call before `View3D::show`, so the frame shows the new camera).
///
/// `bounds`: the model, for zoom limits and Fit all (middle double-click); `tool_active`: a pick /
/// sketch tool owns the left button, so it does not orbit. Returns true when the camera moved.
pub fn begin(
    ui: &mut egui::Ui,
    v: &mut View3D,
    st: &mut NavState,
    rect: Rect,
    bounds: Option<Bounds>,
    tool_active: bool,
) -> bool {
    v.ext_nav = true;
    let mut moved = false;
    let (min_dist, max_dist) = limits_for(bounds, v.ortho);
    let live_ui = v.live_ui_rect(rect);
    let lay = overlay_layout(rect, live_ui, st.bar_left_inset, st.last_bar_rect);

    let (hover, interact_pos, pressed, down, delta, mods, decided, mid_dbl, left_dbl, scroll, pinch) = ui.input(|i| {
        let p = &i.pointer;
        let pressed = [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle]
            .into_iter()
            .find(|b| p.button_pressed(*b));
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
            p.button_double_clicked(PointerButton::Primary),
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
    let over_overlay = hover.is_some_and(|p| {
        lay.overlay_rect.contains(p)
            || lay.bar_rect.contains(p)
            || live_ui.is_some_and(|r| r.contains(p))
            || v.over_legend(p)
    });
    let free = over_view && !over_overlay;
    st.claimed = over_view && over_overlay;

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
                    v.target =
                        add(v.target, add(scale(r, -delta.x as f64 * per_px), scale(u, delta.y as f64 * per_px)));
                    v.user_panned = true;
                    moved = true;
                }
                'z' => {
                    v.dist = apply_zoom_factor(v.dist, (delta.y as f64 * 0.01).exp(), min_dist, max_dist);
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
        let dbl = mid_dbl || (left_dbl && !tool_active && !st.left_is_pick);
        if (dbl || fit_key(ui)) && let Some(b) = bounds {
            fit(v, b);
            moved = true;
        }
    }
    if !v.dist.is_finite() || v.dist < min_dist {
        v.dist = min_dist;
    }
    if moved {
        // the software renderer drops to a lower resolution while the camera moves
        v.last_motion = ui.input(|i| i.time);
        ui.ctx().request_repaint();
    }
    moved
}

/// The "F" key fits the view under the pointer unless a text field has the keyboard.
pub fn fit_key(ui: &egui::Ui) -> bool {
    !ui.ctx().egui_wants_keyboard_input() && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::F))
}

/// Orientation gizmo and view bar over the viewport (call after `View3D::show`); applies their clicks.
/// `selection`: bounds of the picked entity for Zoom to selection, computed when clicked; `None` while
/// nothing is picked.
pub fn finish(
    ui: &mut egui::Ui,
    v: &mut View3D,
    st: &mut NavState,
    rect: Rect,
    bounds: Option<Bounds>,
    selection: Option<&dyn Fn() -> Option<Bounds>>,
) -> bool {
    let mut moved = false;
    let dark = ui.visuals().dark_mode;
    let lay = overlay_layout(rect, v.live_ui_rect(rect), st.bar_left_inset, st.last_bar_rect);
    let hover = ui.input(|i| i.pointer.hover_pos());
    let layer = ui.layer_id();
    let over_view = hover.is_some_and(|p| rect.contains(p) && ui.ctx().layer_id_at(p).is_none_or(|l| l == layer));

    if draw_axis_gizmo(ui, v, st, rect, &lay, hover.filter(|_| over_view), bounds) {
        moved = true;
    }

    let bar_max = Rect::from_min_max(
        Pos2::new((rect.right() - 190.0).max(rect.left() + 8.0), lay.bar_rect.top()),
        Pos2::new(rect.right() - 8.0, lay.bar_rect.top() + 36.0),
    );
    let mut bar_ui =
        ui.new_child(egui::UiBuilder::new().max_rect(bar_max).layout(egui::Layout::top_down(egui::Align::Max)));
    let frame_resp = egui::Frame::NONE
        .fill(theme::scrim_fill(dark))
        .stroke(Stroke::new(1.0, theme::popover_stroke(dark)))
        .corner_radius(theme::R_SM)
        .inner_margin(egui::Margin::symmetric(5, 2))
        .show(&mut bar_ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 3.0;
                if ui.add(crate::app::viewkit::mini_button("Fit")).on_hover_text("Fit all (F or double-click)").clicked()
                    && let Some(b) = bounds
                {
                    fit(v, b);
                    moved = true;
                }
                if ui
                    .add_enabled(selection.is_some(), crate::app::viewkit::mini_button("Zoom to selection"))
                    .on_hover_text("Zoom to the picked face, body or interface")
                    .on_disabled_hover_text("Pick a face, body or interface first")
                    .clicked()
                    && let Some(b) = selection.and_then(|bounds_of| bounds_of())
                {
                    fit(v, b);
                    // stay on the selection: an unmoved view goes back to the orbit center of the model
                    v.user_panned = true;
                    moved = true;
                }
            });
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
    painter.add(Shape::line(
        vec![c + Vec2::new(-3.6, -0.4), c + Vec2::new(-3.6, 4.4), c + Vec2::new(3.6, 4.4), c + Vec2::new(3.6, -0.4)],
        stroke,
    ));
}

fn draw_axis_gizmo(
    ui: &mut egui::Ui,
    v: &mut View3D,
    st: &NavState,
    clip: Rect,
    lay: &OverlayLayout,
    hover: Option<Pos2>,
    bounds: Option<Bounds>,
) -> bool {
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
            painter.text(
                h.pos,
                Align2::CENTER_CENTER,
                AXIS_NEG_NAMES[h.axis],
                FontId::proportional(theme::FONT_MIN),
                txt_col,
            );
        } else {
            painter.circle(
                h.pos,
                h.radius(),
                col,
                Stroke::new(if hot { 1.8 } else { 1.0 }, if hot { hover_stroke } else { seam_col }),
            );
            painter.text(
                h.pos,
                Align2::CENTER_CENTER,
                AXIS_NAMES[h.axis],
                FontId::proportional(theme::FONT_MIN),
                theme::on_solid(col),
            );
        }
    }

    // 4. Handle hover tooltip + click snap.
    if let Some(h) = hovered {
        let tip_pos = hover.unwrap_or(lay.center);
        ui.interact(
            Rect::from_center_size(tip_pos, Vec2::splat(2.0)),
            ui.scope_id().with("axis_gizmo_handle_tip"),
            Sense::hover(),
        )
        .on_hover_text(h.tooltip());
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
    let chip_bg = if home_hot { hover_fill } else { scrim.gamma_multiply(chip_alpha) };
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

/// Bounds of the listed faces of a preview mesh, for Zoom to selection.
pub fn face_bounds(mesh: &omp::geom::PreviewMesh, faces: &[u32]) -> Option<Bounds> {
    let tris = mesh.tris.iter().zip(&mesh.face_ids).filter(|(_, f)| faces.contains(f));
    let verts: Vec<[f64; 3]> =
        tris.flat_map(|(t, _)| t.iter().filter_map(|&i| mesh.verts.get(i as usize).copied())).collect();
    verts_bounds(&verts)
}

/// Bounds of a set of vertices (metres), for Zoom to selection.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn project(v: &View3D, rect: Rect, w: [f64; 3]) -> Option<Pos2> {
        let (r, u, back) = basis(v);
        let f = scale(back, -1.0);
        let eye = add(v.target, scale(back, v.dist));
        let d = sub(w, eye);
        let z = dot(d, f);
        if z <= 1e-9 {
            return None;
        }
        let foc = focal(rect);
        let (x, y) = (dot(d, r), dot(d, u));
        let c = rect.center();
        Some(if v.ortho {
            let s = foc / v.dist;
            Pos2::new((c.x as f64 + x * s) as f32, (c.y as f64 - y * s) as f32)
        } else {
            Pos2::new((c.x as f64 + x / z * foc) as f32, (c.y as f64 - y / z * foc) as f32)
        })
    }

    fn dist_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
        let ab = b - a;
        let len2 = ab.length_sq();
        if len2 <= 1e-12 {
            return p.distance(a);
        }
        let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
        p.distance(a + ab * t)
    }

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
        for (name, want) in [
            ("front", [0.0, -1.0, 0.0]),
            ("back", [0.0, 1.0, 0.0]),
            ("left", [-1.0, 0.0, 0.0]),
            ("right", [1.0, 0.0, 0.0]),
        ] {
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
        assert!(small.0 < MIN_DIST && small.0 >= 1.0e-4, "a 25 mm part zooms below the 30 mm floor");
        let small_ortho = limits_for(Some(([0.0; 3], [0.025, 0.0, 0.0])), true);
        assert!(small_ortho.0 <= small.0 && small_ortho.0 >= 1.0e-4);
        let tiny = limits(Some(([0.0; 3], [0.001, 0.0, 0.0])));
        assert_eq!(tiny.0, 1.0e-4);
        let big = limits(Some(([0.0; 3], [10.0, 0.0, 0.0])));
        assert_eq!(big.0, MIN_DIST, "small bodies inside larger domains must stay inspectable up close");
        assert!(big.1 >= 600.0);
        let huge = limits(Some(([0.0, 0.0, 0.0], [0.2, 0.1, 2500.0])));
        assert_eq!(huge.0, MIN_DIST);
        assert!(huge.1 >= 150_000.0);
        assert_eq!(limits(None).0, MIN_DIST);
        assert_eq!(limits_for(None, true).0, 1.0e-4);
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
        let find = |axis: usize, negative: bool| {
            hs.iter().copied().find(|h| h.axis == axis && h.negative == negative).unwrap()
        };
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
