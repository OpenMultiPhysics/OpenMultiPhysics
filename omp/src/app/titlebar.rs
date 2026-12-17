//! Custom 38 px application bar (replaces the OS title bar and menu bar): brand/Home button,
//! File menu, Save / Undo / Redo, model document tabs, `+`, Assistant toggle, Preferences,
//! Help menu, and (on Windows / Linux) native-style window controls.

use super::icons::{self, Icon, ui as ic};
use super::{OmpApp, PrefsTab, theme};
use eframe::egui::{
    self, Align, Color32, CornerRadius, Layout, Painter, Rect, RichText, Sense, Stroke, StrokeKind, UiBuilder, Vec2,
    ViewportCommand, pos2, vec2,
};

pub const BAR_H: f32 = 38.0;
/// macOS keeps its native window buttons (traffic lights) at the left of the bar.
pub const MAC: bool = cfg!(target_os = "macos");
const MAC_PAD: f32 = 76.0;

/// App logo: a small model map (three wired components) on a rounded square.
pub fn paint_logo(p: &Painter, r: Rect) {
    // the application icon (assets/icon.png), uploaded once; the painted mark is the fallback
    let id = egui::Id::unique("omp_app_logo");
    let tex = p.ctx().data_mut(|d| d.get_temp::<Option<egui::TextureHandle>>(id)).unwrap_or_else(|| {
        let t = image::load_from_memory(include_bytes!("../../../assets/icon.png")).ok().map(|img| {
            let img = img.to_rgba8();
            let ci =
                egui::ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
            p.ctx().load_texture("omp_app_logo", ci, egui::TextureOptions::LINEAR)
        });
        p.ctx().data_mut(|d| d.insert_temp(id, t.clone()));
        t
    });
    if let Some(t) = tex {
        p.image(t.id(), r, Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
        return;
    }
    p.rect_filled(r, 6.0, Color32::from_rgb(48, 104, 214));
    let c = r.center();
    let k = r.width() / 22.0;
    let (a, b, d) = (c + vec2(-5.5, 4.5) * k, c + vec2(0.0, -5.0) * k, c + vec2(5.5, 4.5) * k);
    let s = Stroke::new(1.5 * k, Color32::from_white_alpha(230));
    p.line_segment([a, b], s);
    p.line_segment([b, d], s);
    p.line_segment([a, d], s);
    for q in [a, b, d] {
        p.circle_filled(q, 2.6 * k, Color32::WHITE);
    }
}

/// Flat, borderless icon button on the top app bar.
fn icon_button(ui: &mut egui::Ui, size: Vec2, enabled: bool, selected: bool, tip: &str, icon: Icon) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    let dark = ui.visuals().dark_mode;
    let ink = theme::bar_ink(dark);
    let dim = theme::bar_dim(dark);
    let col = if !enabled {
        dim.gamma_multiply(0.55)
    } else if resp.hovered() || selected {
        ink
    } else {
        ink.gamma_multiply(0.88)
    };
    if enabled && (resp.hovered() || selected) {
        let bg = Rect::from_center_size(rect.center(), vec2(size.x.min(30.0), 26.0));
        let f = if selected && !resp.hovered() {
            theme::bar_tab(dark)
        } else {
            theme::bar_hover(dark)
        };
        ui.painter().rect_filled(bg, theme::r_sm() as f32, f);
    }
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(16.0)), icon, col);
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip)
    } else {
        resp.on_hover_text(tip)
    }
}

/// Window control button (minimize / maximize / close) at the right end of the bar.
fn window_button(ui: &mut egui::Ui, danger: bool, tip: &str, icon: Icon) -> egui::Response {
    let dark = ui.visuals().dark_mode;
    let (rect, resp) = ui.allocate_exact_size(vec2(46.0, BAR_H), Sense::click());
    let hov = resp.hovered();
    let err_bg = theme::solid_error_bg(dark);
    if hov {
        let bg = if danger { err_bg } else { theme::bar_hover(dark) };
        ui.painter().rect_filled(rect, 0.0, bg);
    }
    let col = if hov && danger { theme::on_solid(err_bg) } else { theme::bar_ink(dark) };
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(18.0)), icon, col);
    resp.on_hover_text(tip)
}

/// Atoms of a bar button: the icon, followed by the text unless `compact`.
fn icon_atoms(icon: Icon, text: &str, compact: bool) -> egui::Atoms<'static> {
    let mut a = egui::Atoms::new(icons::atom(icon));
    if !compact {
        a.push_right(RichText::new(text).size(14.0));
    }
    a
}

/// Menu button of the bar (flat, opens a popup menu below it, with optional tooltip).
fn bar_menu<'a>(ui: &mut egui::Ui, w: f32, text: impl egui::IntoAtoms<'a>, tip: &str, add: impl FnOnce(&mut egui::Ui)) {
    ui.allocate_ui_with_layout(vec2(w, BAR_H), Layout::left_to_right(Align::Center), |ui| {
        egui::MenuBar::new().ui(ui, |ui| {
            let r = ui.menu_button(text, add);
            if !tip.is_empty() {
                r.response.on_hover_text(tip);
            }
        });
    });
}

fn vsep(ui: &mut egui::Ui) {
    ui.add_space(5.0);
    let (r, _) = ui.allocate_exact_size(vec2(1.0, 18.0), Sense::hover());
    ui.painter().rect_filled(r, 0.0, ui.visuals().widgets.noninteractive.bg_stroke.color);
    ui.add_space(5.0);
}

enum TabAct {
    None,
    Activate,
    Close,
}

struct TabInfo {
    id: u64,
    title: String,
    dirty: bool,
    running: bool,
    tip: String,
}

/// Scroll arrow at the end of the tab strip (`left`: scrolls towards the first tab).
/// Returns true when clicked; dimmed when there is nothing to scroll to.
fn scroll_arrow(ui: &mut egui::Ui, rect: Rect, left: bool, enabled: bool) -> bool {
    let resp =
        ui.interact(rect, egui::Id::unique(("tab_arrow", left)), if enabled { Sense::click() } else { Sense::hover() });
    let v = ui.visuals();
    let col = if !enabled {
        v.weak_text_color().gamma_multiply(0.5)
    } else if resp.hovered() {
        v.strong_text_color()
    } else {
        v.text_color()
    };
    if enabled && resp.hovered() {
        ui.painter().rect_filled(
            Rect::from_center_size(rect.center(), vec2(rect.width(), 26.0)),
            5.0,
            v.widgets.hovered.bg_fill.gamma_multiply(0.9),
        );
    }
    let icon = if left { ic::CHEVRON_LEFT } else { ic::CHEVRON_RIGHT };
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(13.0)), icon, col);
    let tip = if left { "Scroll tabs left" } else { "Scroll tabs right" };
    let resp = if enabled { resp.on_hover_cursor(egui::CursorIcon::PointingHand) } else { resp };
    resp.on_hover_text(tip).clicked()
}

/// One model tab on the top app bar. Long tab names truncate cleanly with an ellipsis.
fn draw_tab(ui: &mut egui::Ui, rect: Rect, t: &TabInfo, active: bool) -> TabAct {
    let resp = ui.interact(rect, egui::Id::unique(("tab", t.id)), Sense::click());
    let close_rect = Rect::from_center_size(pos2(rect.right() - 14.0, rect.center().y + 1.0), vec2(17.0, 17.0));
    let cresp = ui.interact(close_rect, egui::Id::unique(("tab_close", t.id)), Sense::click());
    let hov = resp.hovered() || cresp.hovered();
    let dark = ui.visuals().dark_mode;
    let r = theme::r_md();
    let radius = CornerRadius { nw: r, ne: r, sw: 0, se: 0 };
    if active {
        ui.painter().rect_filled(rect, radius, theme::bar_tab(dark));
        let top = Rect::from_min_size(rect.min + vec2(4.0, 0.0), vec2((rect.width() - 8.0).max(0.0), 2.0));
        ui.painter().rect_filled(top, 1.0, theme::accent(dark));
    } else if hov {
        ui.painter().rect_filled(rect, radius, theme::bar_hover(dark));
    }
    let col = if active {
        theme::bar_ink(dark)
    } else if hov {
        theme::bar_ink(dark).gamma_multiply(0.92)
    } else {
        theme::bar_dim(dark)
    };
    let mut x = rect.left() + 10.0;
    if t.running {
        let r = Rect::from_center_size(pos2(x + 6.0, rect.center().y + 1.0), vec2(12.0, 12.0));
        egui::Spinner::new().size(12.0).color(theme::accent(dark)).paint_at(ui, r);
        x += 17.0;
    }
    if t.dirty {
        ui.painter().circle_filled(pos2(x + 3.5, rect.center().y + 1.0), 3.0, theme::unsaved(dark));
        x += 10.0;
    }
    let text_right = (close_rect.left() - 3.0).max(x + 10.0);
    let text_rect = Rect::from_min_max(pos2(x, rect.top()), pos2(text_right, rect.bottom()));
    let font = if active { theme::font_medium(12.5) } else { egui::FontId::proportional(12.5) };
    let mut job = egui::text::LayoutJob::simple_singleline(t.title.clone(), font, col);
    job.wrap = egui::text::TextWrapping::truncate_at_width(text_rect.width().max(12.0));
    let galley = ui.painter().layout_job(job);
    ui.painter().with_clip_rect(text_rect).galley(
        pos2(text_rect.left(), rect.center().y - galley.size().y * 0.5 + 1.0),
        galley,
        col,
    );
    if hov || active {
        if cresp.hovered() {
            ui.painter().circle_filled(close_rect.center(), 8.0, theme::bar_hover(dark));
        }
        let xcol = if cresp.hovered() { theme::bar_ink(dark) } else { col };
        icons::paint(ui.painter(), Rect::from_center_size(close_rect.center(), Vec2::splat(12.0)), ic::CLOSE, xcol);
    }
    let _ = resp.clone().on_hover_text(&t.tip);
    if cresp.clicked() || resp.middle_clicked() {
        TabAct::Close
    } else if resp.clicked() {
        TabAct::Activate
    } else {
        TabAct::None
    }
}

impl OmpApp {
    pub(super) fn title_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let dark = ui.visuals().dark_mode;
        let fill = theme::bar_fill(dark);
        egui::Panel::top("titlebar")
            .exact_size(BAR_H)
            .frame(egui::Frame::new().fill(fill))
            .show_separator_line(false)
            .show(ui, |ui| {
                let bar = ui.max_rect();
                let width = ctx.content_rect().width();
                let compact = width < 1400.0;
                // drag the window by the empty bar, double-click maximizes (registered first, so the
                // widgets added after it take precedence)
                let drag = ui.interact(bar, egui::Id::unique("titlebar_drag"), Sense::click_and_drag());
                if drag.drag_started_by(egui::PointerButton::Primary) {
                    ctx.send_viewport_cmd(ViewportCommand::StartDrag);
                }
                if drag.double_clicked() {
                    let max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                    ctx.send_viewport_cmd(ViewportCommand::Maximized(!max));
                }
                let mut right =
                    ui.new_child(UiBuilder::new().max_rect(bar).layout(Layout::right_to_left(Align::Center)));
                right.spacing_mut().item_spacing.x = 3.0;
                self.title_right(&mut right, compact);
                let rx = right.min_rect().left();
                let lr_right = (rx - 8.0).min(rx).max(bar.left() + 120.0).min(rx);
                let lr = Rect::from_min_max(bar.min, pos2(lr_right, bar.max.y));
                let mut left = ui.new_child(UiBuilder::new().max_rect(lr).layout(Layout::left_to_right(Align::Center)));
                left.set_clip_rect(lr);
                self.title_left(&mut left, compact);
                ui.painter().hline(
                    bar.x_range(),
                    bar.bottom() - 0.5,
                    Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color),
                );
            });
    }

    fn title_left(&mut self, ui: &mut egui::Ui, compact: bool) {
        let dark = ui.visuals().dark_mode;
        let bar_ink = theme::bar_ink(dark);
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.add_space(if MAC { MAC_PAD } else { 10.0 });
        // Brand button (logo + name -> Home)
        let brand_w = if compact { 32.0 } else { 146.0 };
        let (br, bresp) = ui.allocate_exact_size(vec2(brand_w, 28.0), Sense::click());
        if self.home || bresp.hovered() {
            ui.painter().rect_filled(br, theme::r_sm() as f32, if self.home { theme::bar_tab(dark) } else { theme::bar_hover(dark) });
        }
        let lr = Rect::from_center_size(pos2(br.left() + 15.0, br.center().y), vec2(20.0, 20.0));
        paint_logo(ui.painter(), lr);
        if !compact {
            let g = ui.painter().layout_no_wrap("OpenMultiPhysics".into(), theme::font_semibold(12.5), bar_ink);
            ui.painter().galley(pos2(lr.right() + 7.0, br.center().y - g.size().y * 0.5), g, bar_ink);
        }
        if bresp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Home: start, recent models, and example library").clicked() {
            self.home = !self.home;
        }
        ui.add_space(4.0);
        bar_menu(
            ui,
            40.0,
            theme::medium("File").size(12.5).color(bar_ink),
            "File actions: new, open, save, import, export",
            |ui| self.file_menu(ui),
        );
        let (can_undo, can_redo, saving) = {
            let d = &mut self.docs[self.active];
            let (undo, redo) = d.history_flags();
            (undo, redo, d.saving())
        };
        let m = if MAC { "⌘" } else { "Ctrl+" };
        if icon_button(ui, vec2(28.0, BAR_H), !saving, false, &format!("Save ({m}S)"), ic::SAVE).clicked() {
            self.save_active(false, false);
        }
        if icon_button(ui, vec2(28.0, BAR_H), can_undo, false, &format!("Undo ({m}Z)"), ic::UNDO).clicked() {
            self.docs[self.active].undo_last();
        }
        if icon_button(ui, vec2(28.0, BAR_H), can_redo, false, &format!("Redo ({m}⇧Z / {m}Y)"), ic::REDO).clicked() {
            self.docs[self.active].redo_last();
        }
        vsep(ui);
        // ---- model tabs (clamped so the '+' button always stays cleanly inside the left rect)
        let tabs: Vec<TabInfo> = self
            .docs
            .iter()
            .map(|d| TabInfo {
                id: d.id,
                title: d.title(),
                dirty: d.dirty_flag,
                running: d.running() || d.rt_running(),
                tip: match (&d.path, d.dirty_flag) {
                    (Some(p), false) => p.display().to_string(),
                    (Some(p), true) => format!("{}\nUnsaved changes", p.display()),
                    (None, _) => format!("{} (not saved yet)", d.title()),
                },
            })
            .collect();
        let n = tabs.len();
        let x0 = ui.next_widget_position().x;
        let bar = ui.max_rect();
        let plus_w = 32.0;
        let avail = (bar.right() - x0 - plus_w - 6.0).max(56.0);
        let tw = (avail / n as f32).clamp(72.0, 200.0);
        let raw_tabs_w = n as f32 * (tw + 1.0);
        // more tabs than fit: arrows at both ends scroll the strip
        let overflow = raw_tabs_w > avail + 0.5;
        let arrow_w = if overflow { 18.0 } else { 0.0 };
        let strip_w = if overflow { avail } else { raw_tabs_w.min(avail) };
        let off_id = egui::Id::unique("tab_scroll_state");
        let (off, max_off) = ui.ctx().data_mut(|d| d.get_temp::<(f32, f32)>(off_id)).unwrap_or((0.0, 0.0));
        let mut new_off = None;
        if overflow {
            let step = tw * 2.0;
            let lr_arr = Rect::from_min_size(pos2(x0, bar.top()), vec2(arrow_w, BAR_H));
            let rr_arr = Rect::from_min_size(pos2(x0 + strip_w - arrow_w, bar.top()), vec2(arrow_w, BAR_H));
            if scroll_arrow(ui, lr_arr, true, off > 0.5) {
                new_off = Some((off - step).max(0.0));
            }
            if scroll_arrow(ui, rr_arr, false, off < max_off - 0.5) {
                new_off = Some((off + step).min(max_off));
            }
        }
        let tabs_rect = Rect::from_min_max(
            pos2(x0 + arrow_w, bar.top()),
            pos2((x0 + strip_w - arrow_w).max(x0 + arrow_w + 16.0), bar.bottom()),
        );
        let mut activate = None;
        let mut close = None;
        let scroll_to = std::mem::take(&mut self.scroll_tab);
        let active = self.active;
        let mut state = (off, max_off);
        ui.scope_builder(UiBuilder::new().max_rect(tabs_rect).layout(Layout::left_to_right(Align::Min)), |ui| {
            let mut area = egui::ScrollArea::horizontal()
                .id_salt("tab_scroll")
                .auto_shrink([true, false])
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden);
            if let Some(o) = new_off {
                area = area.horizontal_scroll_offset(o);
            }
            let out = area.show(ui, |ui| {
                ui.spacing_mut().item_spacing.x = 1.0;
                for (i, t) in tabs.iter().enumerate() {
                    let (slot, _) = ui.allocate_exact_size(vec2(tw, BAR_H), Sense::hover());
                    let rect = Rect::from_min_max(pos2(slot.left(), bar.top() + 6.0), pos2(slot.right(), bar.bottom()));
                    if scroll_to && i == active {
                        ui.scroll_to_rect(rect.expand2(vec2(30.0, 0.0)), None);
                    }
                    match draw_tab(ui, rect, t, i == active) {
                        TabAct::Activate => activate = Some(i),
                        TabAct::Close => close = Some(i),
                        TabAct::None => {}
                    }
                }
            });
            state = (out.state.clamped_offset().x, (out.content_size.x - out.inner_rect.width()).max(0.0));
        });
        ui.ctx().data_mut(|d| d.insert_temp(off_id, state));
        if new_off.is_some() {
            ui.ctx().request_repaint();
        }
        // Advance cursor to the exact right edge of the tab strip (including any scroll arrow) so '+' never overlaps or clips
        let strip_rect = Rect::from_min_size(pos2(x0, bar.top()), vec2(strip_w, BAR_H));
        ui.advance_cursor_after_rect(strip_rect);
        if icon_button(ui, vec2(30.0, BAR_H), true, false, &format!("New model in a new tab ({m}N)"), ic::PLUS)
            .clicked()
        {
            self.new_tab();
        }
        if let Some(i) = activate {
            self.activate(i);
        }
        if let Some(i) = close {
            self.request_close_tab(i);
        }
    }

    fn title_right(&mut self, ui: &mut egui::Ui, compact: bool) {
        let ctx = ui.ctx().clone();
        let dark = ui.visuals().dark_mode;
        let bar_ink = theme::bar_ink(dark);
        if MAC {
            ui.add_space(10.0);
        } else {
            let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
            if window_button(ui, true, "Close", ic::CLOSE).clicked() {
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
            if window_button(
                ui,
                false,
                if maximized { "Restore" } else { "Maximize" },
                if maximized { ic::WIN_RESTORE } else { ic::WIN_MAX },
            )
            .clicked()
            {
                ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximized));
            }
            if window_button(ui, false, "Minimize", ic::WIN_MIN).clicked() {
                ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
            }
            ui.add_space(4.0);
        }
        let m = if MAC { "⌘" } else { "Ctrl+" };
        bar_menu(
            ui,
            30.0,
            icons::atom_colored(ic::HELP, 16.0, bar_ink),
            "Help, documentation, keyboard shortcuts, and version info",
            |ui| {
                if ui.add(icons::button(ic::BOOK, "Documentation")).clicked() {
                    self.sheet = super::ribbon::ActiveSheet::Manual;
                    self.manual = Some((0, None));
                    ui.close();
                }
                if ui.button("Keyboard shortcuts…").clicked() {
                    self.open_prefs(PrefsTab::Shortcuts);
                    ui.close();
                }
                if ui.button("Licenses and acknowledgements").clicked() {
                    let section = omp::docs::manual().iter().position(|(t, _)| *t == omp::docs::LICENSES_SECTION);
                    self.sheet = super::ribbon::ActiveSheet::Manual;
                    self.manual = Some((section.unwrap_or(0), None));
                    ui.close();
                }
                if ui.button("Example library…").clicked() {
                    self.show_home(super::home::HomeTab::Examples);
                    ui.close();
                }
                ui.separator();
                ui.label(
                    RichText::new(format!("{m}K Command Palette · {m}1–6 Workspaces · F5 Run")).small().weak(),
                );
                for l in &self.version_lines {
                    ui.label(RichText::new(l).small().weak());
                }
            },
        );
        // Preferences gear (opens Preferences sheet)
        let prefs_on = self.sheet == super::ribbon::ActiveSheet::Preferences || self.show_prefs;
        if icon_button(
            ui,
            vec2(30.0, BAR_H),
            true,
            prefs_on,
            "Preferences: theme, density, ribbon, shortcuts, and remote workers",
            ic::SETTINGS,
        )
        .clicked()
        {
            if prefs_on {
                self.sheet = super::ribbon::ActiveSheet::None;
                self.show_prefs = false;
            } else {
                self.open_prefs(PrefsTab::Appearance);
            }
        }
        // Assistant toggle (opens inside the right-hand inspector)
        let chat_on = self.inspector == super::ribbon::InspectorPage::Assistant || self.assistant.open;
        let chat_w = if compact { 30.0 } else { 92.0 };
        let (cr, cresp) = ui.allocate_exact_size(vec2(chat_w, 26.0), Sense::click());
        if chat_on || cresp.hovered() {
            ui.painter().rect_filled(cr, theme::r_sm() as f32, if chat_on { theme::bar_tab(dark) } else { theme::bar_hover(dark) });
        }
        let icon_c = if chat_on { theme::accent(dark) } else { bar_ink };
        icons::paint(ui.painter(), Rect::from_center_size(pos2(cr.left() + 14.0, cr.center().y), Vec2::splat(15.0)), ic::ASSISTANT, icon_c);
        if !compact {
            let g = ui.painter().layout_no_wrap("Assistant".into(), theme::font_medium(12.5), bar_ink);
            ui.painter().galley(pos2(cr.left() + 26.0, cr.center().y - g.size().y * 0.5), g, bar_ink);
        }
        if cresp
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .on_hover_text("Toggle AI assistant in the right inspector")
            .clicked()
        {
            if chat_on {
                self.inspector = super::ribbon::InspectorPage::None;
                self.assistant.open = false;
            } else {
                self.home = false;
                self.inspector = super::ribbon::InspectorPage::Assistant;
                self.assistant.open = false;
            }
        }
        if self.docs[self.active].recorder.recording {
            let (rr, rresp) = ui.allocate_exact_size(vec2(26.0, 26.0), Sense::click());
            ui.painter().circle_filled(rr.center(), 4.5, theme::error(theme::bar_is_dark(dark)));
            if rresp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Recording pyomp script — click to inspect or stop").clicked() {
                self.show_script_window = true;
            }
        }
    }

    /// Contents of the File menu.
    fn file_menu(&mut self, ui: &mut egui::Ui) {
        let m = if MAC { "⌘" } else { "Ctrl+" };
        if ui.add(egui::Button::new("New model").shortcut_text(format!("{m}N"))).clicked() {
            ui.close();
            self.new_tab();
        }
        if ui.add(egui::Button::new("Open…").shortcut_text(format!("{m}O"))).clicked() {
            ui.close();
            self.open_dialog();
        }
        if ui.button("Import Robot (MJCF / URDF / UsdPhysics)…").clicked() {
            ui.close();
            self.import_robot_dialog();
        }
        let recent = self.recent.clone();
        ui.add_enabled_ui(!recent.is_empty(), |ui| {
            ui.menu_button("Open recent", |ui| {
                for p in &recent {
                    let name = p
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| p.display().to_string());
                    if ui.button(name).on_hover_text(p.display().to_string()).clicked() {
                        ui.close();
                        self.open_path(p.clone());
                    }
                }
            });
        });
        if ui.button("Example library…").clicked() {
            self.show_home(super::home::HomeTab::Examples);
            ui.close();
        }
        ui.separator();
        let saving = self.docs[self.active].saving();
        if ui
            .add_enabled(!saving, egui::Button::new("Save").shortcut_text(format!("{m}S")))
            .on_disabled_hover_text("Saving in background…")
            .clicked()
        {
            ui.close();
            self.save_active(false, false);
        }
        if ui
            .add_enabled(!saving, egui::Button::new("Save as…").shortcut_text(format!("{m}⇧S")))
            .on_disabled_hover_text("Saving in background…")
            .clicked()
        {
            ui.close();
            self.save_active(true, false);
        }
        let has_res = self.docs[self.active].has_saveable_results();
        if ui
            .add_enabled(!saving && has_res, egui::Button::new("Save with results…"))
            .on_hover_text("Store the model and its simulation results in one .ompr file")
            .on_disabled_hover_text(if saving { "Saving in background…" } else { "Run the model first" })
            .clicked()
        {
            ui.close();
            self.save_active(true, true);
        }
        ui.menu_button("Export", |ui| {
            for k in super::export_menu::ExportKind::ALL {
                if ui.button(format!("{}…", k.label())).clicked() {
                    super::export_menu::open(ui.ctx(), k);
                    self.sheet = super::ribbon::ActiveSheet::Export;
                    ui.close();
                }
            }
        });
        ui.separator();
        if ui.add(egui::Button::new("Close tab").shortcut_text(format!("{m}W"))).clicked() {
            ui.close();
            self.request_close_tab(self.active);
        }
        if ui.button("Quit").clicked() {
            ui.close();
            ui.ctx().send_viewport_cmd(ViewportCommand::Close);
        }
    }

    /// Invisible resize handles along the window edges (the OS borders are gone without
    /// decorations) and a hairline outline. Not used on macOS.
    pub(super) fn resize_handles(&self, ctx: &egui::Context) {
        if MAC {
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
        ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("win_outline"))).rect_stroke(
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
            egui::Area::new(egui::Id::unique(("resize_zone", k)))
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
}
