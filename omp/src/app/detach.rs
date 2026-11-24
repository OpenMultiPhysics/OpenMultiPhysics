//! Windows that can be dragged outside the main window: a native OS window (egui immediate
//! viewport) where the backend supports it, an embedded `egui::Window` otherwise.

use eframe::egui::{self, ViewportBuilder, ViewportClass, ViewportId};

/// Shows `add_contents` in a window of its own while `*open` is true; closing the window
/// (its close button, or the OS close request) sets `*open = false`.
///
/// `id` must be unique and stable (it identifies the native window and its position / size
/// memory); the `title` may change. `size` is the initial inner size in points. Call it every
/// frame, like `egui::Window::show`. The contents get the window's `Ui` (inside a central panel
/// for a native window), so use `ui.ctx()` for repaint requests that belong to that window.
pub fn native_window(ctx: &egui::Context, id: &str, title: &str, size: [f32; 2], open: &mut bool, mut add_contents: impl FnMut(&mut egui::Ui)) {
    if !*open {
        return;
    }
    // OMP_EMBED_WINDOWS=1 keeps these windows inside the main window (troubleshooting: each native
    // window is a second GPU surface, which some Windows drivers present with flicker)
    static EMBED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let forced = *EMBED.get_or_init(|| std::env::var("OMP_EMBED_WINDOWS").is_ok_and(|v| v != "0" && !v.is_empty()));
    if forced || ctx.embed_viewports() {
        // no multi-window backend: an ordinary window inside the main one
        let mut o = true;
        egui::Window::new(title).id(egui::Id::unique(("detached", id))).open(&mut o).default_size(size).resizable(true).show(ctx, |ui| add_contents(ui));
        *open = o;
        return;
    }
    let builder = ViewportBuilder::default().with_title(title).with_inner_size(size).with_min_inner_size([320.0, 220.0]);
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
