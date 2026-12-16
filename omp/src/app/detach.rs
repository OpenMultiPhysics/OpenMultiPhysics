//! Windows that can be dragged outside the main window: a native OS window (egui immediate
//! viewport) where the backend supports it, an embedded `egui::Window` otherwise.

use eframe::egui::{
    self, Rect, Sense, Stroke, StrokeKind, ViewportBuilder, ViewportClass, ViewportCommand, ViewportId, pos2, vec2,
};

const NATIVE_CUSTOM_TITLEBAR_KEY: &str = "omp_native_custom_titlebar";

/// Returns `true` when `ctx` is currently rendering inside a native OS window created by
/// [`native_window_custom_titlebar`] (as opposed to an embedded `egui::Window` fallback).
pub fn is_native_custom_titlebar(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(egui::Id::unique((NATIVE_CUSTOM_TITLEBAR_KEY, ctx.viewport_id()))).unwrap_or(false))
}

/// Invisible edge/corner resize handles and hairline border for frameless custom-titlebar windows
/// on Windows and Linux (not used on macOS, where native window chrome handles resizing).
fn custom_titlebar_resize_handles(ctx: &egui::Context, id: &str) {
    if cfg!(target_os = "macos") {
        return;
    }
    use egui::ResizeDirection as D;
    let (maximized, fullscreen) =
        ctx.input(|i| (i.viewport().maximized.unwrap_or(false), i.viewport().fullscreen.unwrap_or(false)));
    if maximized || fullscreen {
        return;
    }
    let r = ctx.content_rect();
    let col = ctx.global_style().visuals.widgets.noninteractive.bg_stroke.color;
    ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique(("win_outline", id)))).rect_stroke(
        r,
        0.0,
        Stroke::new(1.0, col),
        StrokeKind::Inside,
    );
    let (e, c) = (5.0, 12.0);
    let zones = [
        (
            D::North,
            Rect::from_min_max(pos2(r.left() + c, r.top()), pos2(r.right() - c, r.top() + e)),
            egui::CursorIcon::ResizeNorth,
        ),
        (
            D::South,
            Rect::from_min_max(pos2(r.left() + c, r.bottom() - e), pos2(r.right() - c, r.bottom())),
            egui::CursorIcon::ResizeSouth,
        ),
        (
            D::West,
            Rect::from_min_max(pos2(r.left(), r.top() + c), pos2(r.left() + e, r.bottom() - c)),
            egui::CursorIcon::ResizeWest,
        ),
        (
            D::East,
            Rect::from_min_max(pos2(r.right() - e, r.top() + c), pos2(r.right(), r.bottom() - c)),
            egui::CursorIcon::ResizeEast,
        ),
        (D::NorthWest, Rect::from_min_size(r.min, vec2(c, c)), egui::CursorIcon::ResizeNorthWest),
        (
            D::NorthEast,
            Rect::from_min_size(pos2(r.right() - c, r.top()), vec2(c, c)),
            egui::CursorIcon::ResizeNorthEast,
        ),
        (
            D::SouthWest,
            Rect::from_min_size(pos2(r.left(), r.bottom() - c), vec2(c, c)),
            egui::CursorIcon::ResizeSouthWest,
        ),
        (
            D::SouthEast,
            Rect::from_min_size(pos2(r.right() - c, r.bottom() - c), vec2(c, c)),
            egui::CursorIcon::ResizeSouthEast,
        ),
    ];
    for (k, (dir, rect, cursor)) in zones.into_iter().enumerate() {
        egui::Area::new(egui::Id::unique(("detached_resize_zone", id, k)))
            .order(egui::Order::Foreground)
            .fixed_pos(rect.min)
            .constrain(false)
            .show(ctx, |ui| {
                let (_, resp) = ui.allocate_exact_size(rect.size(), Sense::drag());
                if resp.hovered() || resp.dragged() {
                    ui.ctx().set_cursor_icon(cursor);
                }
                if resp.hovered() && ui.input(|i| i.pointer.primary_pressed()) {
                    ui.ctx().send_viewport_cmd(ViewportCommand::BeginResize(dir));
                }
            });
    }
}

/// Shows `add_contents` in a window of its own while `*open` is true; closing the window
/// (its close button, or the OS close request) sets `*open = false`.
///
/// `id` must be unique and stable (it identifies the native window and its position / size
/// memory); the `title` may change. `size` is the initial inner size in points. Call it every
/// frame, like `egui::Window::show`. The contents get the window's `Ui` (inside a central panel
/// for a native window), so use `ui.ctx()` for repaint requests that belong to that window.
pub fn native_window(
    ctx: &egui::Context,
    id: &str,
    title: &str,
    size: [f32; 2],
    open: &mut bool,
    mut add_contents: impl FnMut(&mut egui::Ui),
) {
    if !*open {
        return;
    }
    // OMP_EMBED_WINDOWS=1 keeps these windows inside the main window (troubleshooting: each native
    // window is a second GPU surface, which some Windows drivers present with flicker)
    static EMBED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let forced = *EMBED.get_or_init(|| std::env::var("OMP_EMBED_WINDOWS").is_ok_and(|v| v != "0" && !v.is_empty()));
    if forced || ctx.embed_viewports() {
        // no multi-window backend: an ordinary window inside the main one, clamped to viewport
        let cr = ctx.content_rect();
        let max_sz = vec2((cr.width() - 24.0).max(260.0), (cr.height() - 48.0).max(200.0));
        let clamped = vec2(size[0].min(max_sz.x), size[1].min(max_sz.y));
        let def_pos = pos2(
            (cr.center().x - clamped.x * 0.5).max(cr.left() + 12.0),
            (cr.center().y - clamped.y * 0.5).max(cr.top() + 44.0),
        );
        let mut o = true;
        egui::Window::new(title)
            .id(egui::Id::unique(("detached", id)))
            .open(&mut o)
            .fade_in(false)
            .default_pos(def_pos)
            .default_size(clamped)
            .max_size(max_sz)
            .constrain_to(cr)
            .resizable(true)
            .show(ctx, |ui| add_contents(ui));
        *open = o;
        return;
    }
    let builder =
        ViewportBuilder::default().with_title(title).with_inner_size(size).with_min_inner_size([320.0, 220.0]);
    let mut close = false;
    ctx.show_viewport_immediate(ViewportId::from_hash_of(("detached", id)), builder, |ui, class| {
        if class == ViewportClass::EmbeddedWindow {
            // the backend embedded it after all (the window frame is egui's)
            add_contents(ui);
        } else {
            egui::CentralPanel::default().show(ui, |ui| add_contents(ui));
        }
        if ui.input(|i| i.viewport().close_requested()) {
            close = true;
        }
    });
    if close {
        *open = false;
    }
}

/// Shows `add_contents` in a native OS window with a unified custom titlebar matching the main
/// application window:
/// - macOS: native traffic lights over a fullsize content view (`.with_titlebar_shown(false)` +
///   `.with_fullsize_content_view(true)` + `.with_title_shown(false)`).
/// - Windows / Linux: OS decorations disabled (`.with_decorations(false)`), with invisible edge
///   resize handles added automatically.
///
/// Unlike [`native_window`], the viewport closure passes the root `ui` directly without an outer
/// `CentralPanel`, so `add_contents` can draw `egui::Panel::top(...)` flush at the top edge with
/// zero margin gap, followed by its own side panels and `CentralPanel`.
///
/// Falls back to an embedded `egui::Window` when `OMP_EMBED_WINDOWS=1` or `ctx.embed_viewports()`.
pub fn native_window_custom_titlebar(
    ctx: &egui::Context,
    id: &str,
    title: &str,
    size: [f32; 2],
    open: &mut bool,
    mut add_contents: impl FnMut(&mut egui::Ui),
) {
    if !*open {
        return;
    }
    static EMBED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let forced = *EMBED.get_or_init(|| std::env::var("OMP_EMBED_WINDOWS").is_ok_and(|v| v != "0" && !v.is_empty()));
    if forced || ctx.embed_viewports() {
        let cr = ctx.content_rect();
        let max_sz = vec2((cr.width() - 24.0).max(260.0), (cr.height() - 48.0).max(200.0));
        let clamped = vec2(size[0].min(max_sz.x), size[1].min(max_sz.y));
        let def_pos = pos2(
            (cr.center().x - clamped.x * 0.5).max(cr.left() + 12.0),
            (cr.center().y - clamped.y * 0.5).max(cr.top() + 44.0),
        );
        let mut o = true;
        egui::Window::new(title)
            .id(egui::Id::unique(("detached", id)))
            .open(&mut o)
            .fade_in(false)
            .default_pos(def_pos)
            .default_size(clamped)
            .max_size(max_sz)
            .constrain_to(cr)
            .resizable(true)
            .show(ctx, |ui| {
                let flag_id = egui::Id::unique((NATIVE_CUSTOM_TITLEBAR_KEY, ui.ctx().viewport_id()));
                ui.ctx().data_mut(|d| d.insert_temp(flag_id, false));
                add_contents(ui);
            });
        *open = o;
        return;
    }
    let builder = ViewportBuilder::default()
        .with_title(title)
        .with_inner_size(size)
        .with_min_inner_size([320.0, 220.0])
        .with_decorations(cfg!(target_os = "macos"))
        .with_fullsize_content_view(cfg!(target_os = "macos"))
        .with_titlebar_shown(!cfg!(target_os = "macos"))
        .with_title_shown(!cfg!(target_os = "macos"));
    let mut close = false;
    ctx.show_viewport_immediate(ViewportId::from_hash_of(("detached", id)), builder, |ui, class| {
        let is_native = class != ViewportClass::EmbeddedWindow;
        let flag_id = egui::Id::unique((NATIVE_CUSTOM_TITLEBAR_KEY, ui.ctx().viewport_id()));
        ui.ctx().data_mut(|d| d.insert_temp(flag_id, is_native));
        add_contents(ui);
        if is_native {
            custom_titlebar_resize_handles(ui.ctx(), id);
        }
        if ui.input(|i| i.viewport().close_requested()) {
            close = true;
        }
    });
    if close {
        *open = false;
    }
}
