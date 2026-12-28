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

fn blocker_id() -> egui::Id {
    egui::Id::unique("omp_blocking_surface_frame")
}

/// Records that a sheet or modal is on screen this frame.
fn mark_blocking(ctx: &egui::Context) {
    let frame = ctx.cumulative_frame_nr();
    ctx.data_mut(|d| d.insert_temp(blocker_id(), frame));
}

/// True if a sheet or modal was drawn in this or the previous frame: keys meant for what lies behind
/// it (delete, undo of the map, playback) must not act then.
pub fn blocks_shortcuts(ctx: &egui::Context) -> bool {
    let frame = ctx.cumulative_frame_nr();
    ctx.data(|d| d.get_temp::<u64>(blocker_id())).is_some_and(|at| at + 1 >= frame)
}

/// Whether a text field had focus, in the last two frames that asked.
#[derive(Clone, Copy, Default)]
struct TextFocus {
    frame: u64,
    now: bool,
    before: bool,
}

fn text_focus_id(ctx: &egui::Context) -> egui::Id {
    egui::Id::unique(("omp_text_focus", ctx.viewport_id()))
}

/// Whether a text field had focus when this frame began. Escape drops the focus before any widget
/// runs, so this is remembered from the previous frame ([`note_text_focus`]).
fn text_focus_at_frame_start(ctx: &egui::Context) -> bool {
    let frame = ctx.cumulative_frame_nr();
    let id = text_focus_id(ctx);
    let f = ctx.data(|d| d.get_temp::<TextFocus>(id)).unwrap_or_default();
    if f.frame == frame {
        f.before
    } else {
        f.frame + 1 == frame && f.now
    }
}

/// Remembers the text focus of this frame; call after a surface drew its contents.
fn note_text_focus(ctx: &egui::Context) {
    let frame = ctx.cumulative_frame_nr();
    let before = text_focus_at_frame_start(ctx);
    let now = ctx.text_edit_focused();
    let id = text_focus_id(ctx);
    ctx.data_mut(|d| d.insert_temp(id, TextFocus { frame, now, before }));
}

fn escape_pressed(ctx: &egui::Context) -> bool {
    ctx.input(|i| i.key_pressed(egui::Key::Escape))
}

/// Takes the Escape key press for a surface that wants to close on it: false when there is none, or
/// when it only left a text field (the next press then closes).
fn take_escape(ctx: &egui::Context, popup_was_open: bool) -> bool {
    if !escape_pressed(ctx) || popup_was_open {
        return false;
    }
    let pressed = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
    pressed && !text_focus_at_frame_start(ctx) && !ctx.text_edit_focused()
}

fn floating_ids() -> egui::Id {
    egui::Id::unique("omp_floating_windows")
}

/// Whether `layer` is the frontmost of the [`styled_window`]s on screen.
fn is_topmost_window(ctx: &egui::Context, layer: egui::LayerId) -> bool {
    let frame = ctx.cumulative_frame_nr();
    let open: Vec<(egui::LayerId, u64)> = ctx.data(|d| d.get_temp(floating_ids())).unwrap_or_default();
    ctx.memory(|m| m.layer_ids().filter(|l| open.iter().any(|(o, at)| o == l && at + 1 >= frame)).last())
        == Some(layer)
}

fn note_window(ctx: &egui::Context, layer: egui::LayerId) {
    let frame = ctx.cumulative_frame_nr();
    ctx.data_mut(|d| {
        let open = d.get_temp_mut_or_default::<Vec<(egui::LayerId, u64)>>(floating_ids());
        open.retain(|(l, at)| *l != layer && at + 1 >= frame);
        open.push((layer, frame));
    });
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
    mark_blocking(ctx);
    let popup_was_open = egui::Popup::is_any_open(ctx);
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
    let sheet_rect = Rect::from_min_size(pos, vec2(sheet_w, sheet_h));
    let header_h = 38.0;
    let header_rect = Rect::from_min_size(sheet_rect.min, vec2(sheet_w, header_h));
    let body_rect = Rect::from_min_max(
        pos2(sheet_rect.left() + 1.0, header_rect.bottom() + 1.0),
        pos2(sheet_rect.right() - 1.0, sheet_rect.bottom() - 1.0),
    );

    egui::Area::new(egui::Id::unique(("sheet_body", id)))
        .order(egui::Order::Foreground)
        .fixed_pos(pos)
        .constrain(true)
        .show(ctx, |ui| {
            // Allocate exact sheet bounds so wide inner widgets can never push the sheet past the header bar.
            let (outer, _) = ui.allocate_exact_size(vec2(sheet_w, sheet_h), Sense::hover());
            let radius = theme::r_lg();
            ui.painter().add(theme::shadow_sheet(dark).as_shape(outer, egui::CornerRadius::same(radius)));
            ui.painter().rect(
                outer,
                egui::CornerRadius::same(radius),
                theme::panel_fill(dark),
                Stroke::new(1.0, theme::border_default(dark)),
                StrokeKind::Inside,
            );

            // Sheet header bar (flush with outer top/left/right)
            let hdr = Rect::from_min_size(outer.min, vec2(outer.width(), header_h));
            ui.painter().rect_filled(
                hdr.shrink2(vec2(1.0, 0.0)),
                egui::CornerRadius { nw: radius, ne: radius, sw: 0, se: 0 },
                theme::panel_alt_fill(dark),
            );
            ui.painter().hline(
                (outer.left() + 1.0)..=(outer.right() - 1.0),
                hdr.bottom(),
                Stroke::new(1.0, theme::border_subtle(dark)),
            );

            let hdr_inner = hdr.shrink2(vec2(14.0, 6.0));
            let mut hdr_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(hdr_inner)
                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
            );
            hdr_ui.set_clip_rect(hdr_inner);
            hdr_ui.label(theme::semibold(title).size(13.5).color(theme::ink_primary(dark)));
            hdr_ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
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

            // Clipped sheet body container
            let _ = body_rect;
            let body = Rect::from_min_max(
                pos2(outer.left() + 1.0, hdr.bottom() + 1.0),
                pos2(outer.right() - 1.0, outer.bottom() - 1.0),
            );
            let mut body_ui = ui.new_child(
                egui::UiBuilder::new()
                    .max_rect(body)
                    .layout(egui::Layout::top_down(egui::Align::Min)),
            );
            body_ui.set_clip_rect(body);
            egui::Frame::new().inner_margin(Margin::same(10)).show(&mut body_ui, |ui| {
                let inner_w = (body.width() - 20.0).max(160.0);
                let inner_h = (body.height() - 20.0).max(120.0);
                ui.set_min_size(vec2(inner_w, inner_h));
                ui.set_max_size(vec2(inner_w, inner_h));
                add_contents(ui);
            });
        });

    // a modal above the sheet takes Escape itself
    if ctx.memory(|m| m.top_modal_layer()).is_none() && take_escape(ctx, popup_was_open) {
        act.closed = true;
    }
    note_text_focus(ctx);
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
    let popup_was_open = egui::Popup::is_any_open(ctx);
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
    let layer = egui::LayerId::new(egui::Order::Middle, wid);
    note_window(ctx, layer);
    // only the frontmost window closes, and not while a sheet or modal is above it
    if escape_pressed(ctx)
        && !blocks_shortcuts(ctx)
        && is_topmost_window(ctx, layer)
        && take_escape(ctx, popup_was_open)
    {
        keep_open = false;
    }
    note_text_focus(ctx);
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
    mark_blocking(ctx);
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

/// The user's answer to a [`confirm`] dialog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfirmChoice {
    Primary,
    Secondary,
    Cancel,
}

/// Texts and behaviour of a [`confirm`] dialog.
pub struct Confirm<'a> {
    pub title: &'a str,
    pub primary: &'a str,
    pub primary_destructive: bool,
    pub secondary: Option<&'a str>,
    pub secondary_destructive: bool,
    /// Enter chooses the primary button
    pub enter_primary: bool,
}

/// Modal question with "Cancel" at the left, an optional second choice and the primary button at the
/// right. Escape and the close button cancel. None while unanswered.
pub fn confirm(
    ctx: &egui::Context,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    c: &Confirm<'_>,
    body: impl FnOnce(&mut egui::Ui),
) -> Option<ConfirmChoice> {
    let popup_was_open = egui::Popup::is_any_open(ctx);
    let mut choice = None;
    let closed = styled_modal(ctx, id_salt, c.title, 440.0, |ui| {
        body(ui);
        ui.add_space(theme::SP_MD);
        let dark = ui.visuals().dark_mode;
        let size = vec2(88.0, theme::ctl_h() + 4.0);
        ui.horizontal(|ui| {
            if ui.add(egui::Button::new("Cancel").min_size(size)).clicked() {
                choice = Some(ConfirmChoice::Cancel);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let fill = if c.primary_destructive { theme::error(dark) } else { theme::solid_accent_bg(dark) };
                let text = egui::RichText::new(c.primary).color(theme::on_solid(fill));
                if ui.add(egui::Button::new(text).fill(fill).min_size(size)).clicked() {
                    choice = Some(ConfirmChoice::Primary);
                }
                if let Some(label) = c.secondary {
                    let mut text = egui::RichText::new(label);
                    if c.secondary_destructive {
                        text = text.color(theme::error(dark));
                    }
                    if ui.add(egui::Button::new(text).min_size(size)).clicked() {
                        choice = Some(ConfirmChoice::Secondary);
                    }
                }
            });
        });
    });
    if choice.is_none() && c.enter_primary && !popup_was_open {
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)) {
            choice = Some(ConfirmChoice::Primary);
        }
    }
    if choice.is_none() && (closed || take_escape(ctx, popup_was_open)) {
        choice = Some(ConfirmChoice::Cancel);
    }
    note_text_focus(ctx);
    choice
}
