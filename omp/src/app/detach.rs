//! Windows that can be dragged outside the main window: a native OS window (egui immediate
//! viewport) where the backend supports it, an embedded `egui::Window` otherwise.

use super::{icons, theme};
use eframe::egui::{
    self, Color32, Margin, Rect, Sense, Stroke, StrokeKind, ViewportBuilder, ViewportClass, ViewportCommand, ViewportId,
    pos2, vec2,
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
        let mut o = true;
        styled_window(ctx, ("detached", id), title, clamped, &mut o, |ui| add_contents(ui));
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
        let mut o = true;
        styled_window(ctx, ("detached", id), title, clamped, &mut o, |ui| {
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

/// Result returned by [`modal_sheet`] for the current frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SheetAction {
    /// User closed the sheet (close button, backdrop click, or Escape).
    pub closed: bool,
    /// User clicked "Pop out" to detach the sheet into a native OS window.
    pub popped_out: bool,
}

/// Renders an inline centered modal Sheet with a header bar (title, "Pop out" button, close button)
/// and a dismissible backdrop scrim. Used for `Materials`, `Tables`, `Code`, `Export`,
/// `Preferences`, and `Manual` before the user optionally pops them out into a native window.
pub fn modal_sheet(
    ctx: &egui::Context,
    id: &str,
    title: &str,
    size: [f32; 2],
    add_contents: impl FnOnce(&mut egui::Ui),
) -> SheetAction {
    let mut act = SheetAction::default();
    let dark = ctx.global_style().visuals.dark_mode;
    let cr = ctx.content_rect();

    // Backdrop scrim
    egui::Area::new(egui::Id::unique(("sheet_scrim", id)))
        .order(egui::Order::Middle)
        .fixed_pos(cr.min)
        .constrain(false)
        .show(ctx, |ui| {
            let (_, resp) = ui.allocate_exact_size(cr.size(), Sense::click());
            ui.painter().rect_filled(cr, 0.0, Color32::from_black_alpha(if dark { 112 } else { 64 }));
            if resp.clicked() {
                act.closed = true;
            }
        });

    let max_w = (cr.width() - 48.0).max(360.0);
    let max_h = (cr.height() - 64.0).max(260.0);
    let sheet_w = size[0].min(max_w);
    let sheet_h = size[1].min(max_h);
    let pos = pos2(cr.center().x - sheet_w * 0.5, cr.center().y - sheet_h * 0.5);

    egui::Area::new(egui::Id::unique(("sheet_body", id)))
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .constrain(true)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(theme::panel_fill(dark))
                .stroke(Stroke::new(1.0, theme::border_default(dark)))
                .corner_radius(theme::r_lg())
                .shadow(theme::shadow_sheet(dark))
                .show(ui, |ui| {
                    ui.set_min_size(vec2(sheet_w, sheet_h));
                    ui.set_max_size(vec2(sheet_w, sheet_h));
                    // Sheet header bar
                    egui::Frame::new()
                        .fill(theme::panel_alt_fill(dark))
                        .corner_radius(egui::CornerRadius { nw: theme::r_lg(), ne: theme::r_lg(), sw: 0, se: 0 })
                        .inner_margin(Margin::symmetric(12, 8))
                        .show(ui, |ui| {
                            ui.set_width(sheet_w - 24.0);
                            ui.horizontal(|ui| {
                                ui.label(theme::semibold(title).size(13.5).color(theme::ink_primary(dark)));
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(icons::atom_sized(icons::ui::CLOSE, 13.0))
                                                .frame_when_inactive(false),
                                        )
                                        .on_hover_text("Close sheet (Esc)")
                                        .clicked()
                                    {
                                        act.closed = true;
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new((
                                                icons::atom_sized(icons::ui::POP_OUT, 13.0),
                                                egui::RichText::new("Pop out").size(12.0),
                                            ))
                                            .frame_when_inactive(false),
                                        )
                                        .on_hover_text("Open in a separate window")
                                        .clicked()
                                    {
                                        act.popped_out = true;
                                    }
                                });
                            });
                        });
                    let sep = ui.available_rect_before_wrap();
                    ui.painter().hline(sep.x_range(), sep.top(), Stroke::new(1.0, theme::border_subtle(dark)));
                    egui::Frame::new().inner_margin(Margin::same(10)).show(ui, |ui| {
                        let body_h = (sheet_h - 46.0).max(160.0);
                        ui.set_min_size(vec2(sheet_w - 20.0, body_h));
                        ui.set_max_size(vec2(sheet_w - 20.0, body_h));
                        add_contents(ui);
                    });
                });
        });

    if !ctx.egui_wants_keyboard_input() && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
        act.closed = true;
    }
    act
}

/// Floating resizable dialog window using the unified OpenMultiPhysics header bar (`panel_alt_fill`,
/// semibold title, crisp close button, draggable header, no egui collapse circle, `panel_fill` body,
/// `border_default`, `r_lg()` radius, and `shadow_sheet`).
pub fn styled_window(
    ctx: &egui::Context,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    title: &str,
    default_size: impl Into<egui::Vec2>,
    open: &mut bool,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    if !*open {
        return;
    }
    let dark = ctx.global_style().visuals.dark_mode;
    let cr = ctx.content_rect();
    let sz: egui::Vec2 = default_size.into();
    let max_sz = vec2((cr.width() - 24.0).max(260.0), (cr.height() - 48.0).max(200.0));
    let clamped = vec2(sz.x.min(max_sz.x), sz.y.min(max_sz.y));
    let def_pos = pos2(
        (cr.center().x - clamped.x * 0.5).max(cr.left() + 12.0),
        (cr.center().y - clamped.y * 0.5).max(cr.top() + 44.0),
    );
    let mut keep_open = true;
    let frame = egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::r_lg())
        .shadow(theme::shadow_sheet(dark))
        .inner_margin(Margin::ZERO);
    let wid = egui::Id::unique(id_salt);
    let mut header_drag = egui::Vec2::ZERO;
    egui::Window::new(title)
        .id(wid)
        .title_bar(false)
        .frame(frame)
        .fade_in(false)
        .default_pos(def_pos)
        .default_size(clamped)
        .max_size(max_sz)
        .constrain_to(cr)
        .resizable(true)
        .show(ctx, |ui| {
            // Custom themed header bar (draggable to move the window)
            let hdr_resp = egui::Frame::new()
                .fill(theme::panel_alt_fill(dark))
                .corner_radius(egui::CornerRadius { nw: theme::r_lg(), ne: theme::r_lg(), sw: 0, se: 0 })
                .inner_margin(Margin::symmetric(12, 7))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal(|ui| {
                        let title_r = ui.label(theme::semibold(title).size(13.0).color(theme::ink_primary(dark)));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(icons::atom_sized(icons::ui::CLOSE, 13.0))
                                        .frame_when_inactive(false),
                                )
                                .on_hover_text("Close")
                                .clicked()
                            {
                                keep_open = false;
                            }
                        });
                        title_r
                    })
                })
                .response;
            let drag = ui.interact(hdr_resp.rect.shrink2(vec2(30.0, 0.0)), wid.with("hdr_drag"), Sense::drag());
            if drag.dragged() {
                header_drag = drag.drag_delta();
            }
            let sep = ui.available_rect_before_wrap();
            ui.painter().hline(sep.x_range(), sep.top(), Stroke::new(1.0, theme::border_subtle(dark)));
            egui::Frame::new().inner_margin(Margin::same(10)).show(ui, |ui| {
                add_contents(ui);
            });
        });
    if header_drag != egui::Vec2::ZERO {
        if let Some(mut st) = egui::AreaState::load(ctx, wid) {
            let p = st.left_top_pos() + header_drag;
            st.set_left_top_pos(p);
            ctx.memory_mut(|m| m.areas_mut().set_state(egui::LayerId::new(egui::Order::Middle, wid), st));
        }
    }
    if !keep_open {
        *open = false;
    }
}

/// Centered modal dialog framed with the unified OpenMultiPhysics header bar (`panel_alt_fill`,
/// semibold title, `panel_fill` body, `border_default`, `r_lg()` radius, and `shadow_sheet`).
/// Returns `true` if the user clicked the top-right close button.
pub fn styled_modal(
    ctx: &egui::Context,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    title: &str,
    width: f32,
    add_contents: impl FnOnce(&mut egui::Ui),
) -> bool {
    let dark = ctx.global_style().visuals.dark_mode;
    let mut closed = false;
    let frame = egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::r_lg())
        .shadow(theme::shadow_sheet(dark))
        .inner_margin(Margin::ZERO);
    egui::Modal::new(egui::Id::unique(id_salt))
        .frame(frame)
        .backdrop_color(Color32::from_black_alpha(if dark { 112 } else { 64 }))
        .show(ctx, |ui| {
            let w = width.min((ctx.content_rect().width() - 48.0).max(280.0));
            ui.set_width(w);
            egui::Frame::new()
                .fill(theme::panel_alt_fill(dark))
                .corner_radius(egui::CornerRadius { nw: theme::r_lg(), ne: theme::r_lg(), sw: 0, se: 0 })
                .inner_margin(Margin::symmetric(12, 8))
                .show(ui, |ui| {
                    ui.set_width(w - 24.0);
                    ui.horizontal(|ui| {
                        ui.label(theme::semibold(title).size(13.5).color(theme::ink_primary(dark)));
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .add(
                                    egui::Button::new(icons::atom_sized(icons::ui::CLOSE, 13.0))
                                        .frame_when_inactive(false),
                                )
                                .on_hover_text("Close (Esc)")
                                .clicked()
                            {
                                closed = true;
                            }
                        });
                    });
                });
            let sep = ui.available_rect_before_wrap();
            ui.painter().hline(sep.x_range(), sep.top(), Stroke::new(1.0, theme::border_subtle(dark)));
            egui::Frame::new().inner_margin(Margin::same(12)).show(ui, |ui| {
                ui.set_width(w - 24.0);
                add_contents(ui);
            });
        });
    closed
}
