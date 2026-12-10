//! Custom title bar (replaces the OS title bar, the menu bar and the tool bar): logo, home,
//! File menu, save / undo / redo, one tab per open model, then run controls, model check,
//! examples, assistant, settings, help, version and (on Windows / Linux) window controls.
//! Below it: the view bar with the Model Map / Case Setup / Run Setup / Results switcher.

use super::icons::{self, Icon, ui as ic};
use super::{BottomTab, OmpApp, View};
use eframe::egui::{
    self, Align, Color32, CornerRadius, Layout, Painter, Rect, RichText, Sense, Stroke, StrokeKind, UiBuilder, Vec2, ViewportCommand, pos2, vec2,
};

pub const BAR_H: f32 = 38.0;
/// macOS keeps its native window buttons (traffic lights) at the left of the bar.
pub const MAC: bool = cfg!(target_os = "macos");
const MAC_PAD: f32 = 76.0;

#[derive(Clone, Copy)]
enum RunAction {
    Regular,
    Realtime,
    Optimization,
    MonteCarlo,
    StopRealtime,
}

/// App logo: a small model map (three wired components) on a rounded square.
pub fn paint_logo(p: &Painter, r: Rect) {
    // the application icon (omp/assets/icon.png), uploaded once; the painted mark is the fallback
    let id = egui::Id::unique("omp_app_logo");
    let tex = p.ctx().data_mut(|d| d.get_temp::<Option<egui::TextureHandle>>(id)).unwrap_or_else(|| {
        let t = image::load_from_memory(include_bytes!("../../assets/icon.png")).ok().map(|img| {
            let img = img.to_rgba8();
            let ci = egui::ColorImage::from_rgba_unmultiplied([img.width() as usize, img.height() as usize], img.as_raw());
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

/// Flat, borderless icon button.
fn icon_button(ui: &mut egui::Ui, size: Vec2, enabled: bool, selected: bool, tip: &str, icon: Icon) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    let v = ui.visuals();
    let col = if !enabled {
        v.weak_text_color().gamma_multiply(0.6)
    } else if resp.hovered() || selected {
        v.strong_text_color()
    } else {
        v.text_color()
    };
    if enabled && (resp.hovered() || selected) {
        let bg = Rect::from_center_size(rect.center(), vec2(size.x.min(30.0), 26.0));
        let f = if resp.is_pointer_button_down_on() { v.widgets.active.bg_fill } else { v.widgets.hovered.bg_fill };
        ui.painter().rect_filled(bg, 5.0, f.gamma_multiply(if selected && !resp.hovered() { 0.6 } else { 0.9 }));
    }
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(18.0)), icon, col);
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip)
    } else {
        resp.on_hover_text(tip)
    }
}

/// Window control button (minimize / maximize / close) at the right end of the bar.
fn window_button(ui: &mut egui::Ui, danger: bool, tip: &str, icon: Icon) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(46.0, BAR_H), Sense::click());
    let hov = resp.hovered();
    if hov {
        let bg = if danger { Color32::from_rgb(200, 50, 50) } else { ui.visuals().widgets.hovered.bg_fill };
        ui.painter().rect_filled(rect, 0.0, bg);
    }
    let col = if hov && danger { Color32::WHITE } else { ui.visuals().text_color() };
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(20.0)), icon, col);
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

/// Menu button of the bar (flat, opens a popup menu below it).
fn bar_menu<'a>(ui: &mut egui::Ui, w: f32, text: impl egui::IntoAtoms<'a>, add: impl FnOnce(&mut egui::Ui)) {
    ui.allocate_ui_with_layout(vec2(w, BAR_H), Layout::left_to_right(Align::Center), |ui| {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button(text, add);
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
    let resp = ui.interact(rect, egui::Id::unique(("tab_arrow", left)), if enabled { Sense::click() } else { Sense::hover() });
    let v = ui.visuals();
    let col = if !enabled {
        v.weak_text_color().gamma_multiply(0.5)
    } else if resp.hovered() {
        v.strong_text_color()
    } else {
        v.text_color()
    };
    if enabled && resp.hovered() {
        ui.painter().rect_filled(Rect::from_center_size(rect.center(), vec2(rect.width(), 26.0)), 5.0, v.widgets.hovered.bg_fill.gamma_multiply(0.9));
    }
    let (c, d) = (rect.center(), if left { -1.0 } else { 1.0 });
    let s = Stroke::new(1.6, col);
    ui.painter().line_segment([c + vec2(-2.5 * d, -5.0), c + vec2(2.5 * d, 0.0)], s);
    ui.painter().line_segment([c + vec2(2.5 * d, 0.0), c + vec2(-2.5 * d, 5.0)], s);
    let tip = if left { "Scroll the tabs left" } else { "Scroll the tabs right" };
    let resp = if enabled { resp.on_hover_cursor(egui::CursorIcon::PointingHand) } else { resp };
    resp.on_hover_text(tip).clicked()
}

/// One model tab. `rect` spans from the top margin of the bar to its bottom edge so the active
/// tab merges with the view bar below.
fn draw_tab(ui: &mut egui::Ui, rect: Rect, t: &TabInfo, active: bool) -> TabAct {
    let resp = ui.interact(rect, egui::Id::unique(("tab", t.id)), Sense::click());
    let close_rect = Rect::from_center_size(pos2(rect.right() - 15.0, rect.center().y + 1.0), vec2(18.0, 18.0));
    let cresp = ui.interact(close_rect, egui::Id::unique(("tab_close", t.id)), Sense::click());
    let hov = resp.hovered() || cresp.hovered();
    let v = ui.visuals().clone();
    let radius = CornerRadius { nw: 7, ne: 7, sw: 0, se: 0 };
    if active {
        ui.painter().rect_filled(rect, radius, v.panel_fill);
        let top = Rect::from_min_size(rect.min + vec2(7.0, 0.0), vec2(rect.width() - 14.0, 2.0));
        ui.painter().rect_filled(top, 1.0, v.selection.bg_fill);
    } else if hov {
        ui.painter().rect_filled(rect, radius, v.widgets.hovered.bg_fill.gamma_multiply(0.45));
    }
    let col = if active { v.strong_text_color() } else if hov { v.text_color() } else { v.weak_text_color() };
    let mut x = rect.left() + 11.0;
    if t.running {
        let r = Rect::from_center_size(pos2(x + 6.0, rect.center().y + 1.0), vec2(13.0, 13.0));
        egui::Spinner::new().size(13.0).color(v.selection.stroke.color).paint_at(ui, r);
        x += 19.0;
    }
    // unsaved marker left of the name
    if t.dirty {
        ui.painter().circle_filled(pos2(x + 3.5, rect.center().y + 1.0), 3.2, super::theme::unsaved(v.dark_mode));
        x += 12.0;
    }
    let text_rect = Rect::from_min_max(pos2(x, rect.top()), pos2(close_rect.left() - 2.0, rect.bottom()));
    let galley = ui.painter().layout_no_wrap(t.title.clone(), egui::FontId::proportional(13.0), col);
    ui.painter().with_clip_rect(text_rect).galley(pos2(text_rect.left(), rect.center().y - galley.size().y * 0.5 + 1.0), galley, col);
    // close button (shown on the active tab and on hover)
    if hov || active {
        if cresp.hovered() {
            ui.painter().circle_filled(close_rect.center(), 8.5, v.widgets.hovered.bg_fill);
        }
        let xcol = if cresp.hovered() { v.strong_text_color() } else { col };
        icons::paint(ui.painter(), Rect::from_center_size(close_rect.center(), Vec2::splat(13.0)), ic::CLOSE, xcol);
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
        let fill = super::theme::bar_fill(dark);
        egui::Panel::top("titlebar").exact_size(BAR_H).frame(egui::Frame::new().fill(fill)).show_separator_line(false).show(ui, |ui| {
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
            let mut right = ui.new_child(UiBuilder::new().max_rect(bar).layout(Layout::right_to_left(Align::Center)));
            right.spacing_mut().item_spacing.x = 3.0;
            self.title_right(&mut right, compact);
            let rx = right.min_rect().left();
            let lr = Rect::from_min_max(bar.min, pos2((rx - 8.0).max(bar.left() + 240.0), bar.max.y));
            let mut left = ui.new_child(UiBuilder::new().max_rect(lr).layout(Layout::left_to_right(Align::Center)));
            left.set_clip_rect(lr);
            self.title_left(&mut left, compact);
            ui.painter().hline(bar.x_range(), bar.bottom() - 0.5, Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color));
        });
    }

    fn title_left(&mut self, ui: &mut egui::Ui, _compact: bool) {
        ui.spacing_mut().item_spacing.x = 3.0;
        ui.add_space(if MAC { MAC_PAD } else { 10.0 });
        // logo
        let (lr, lresp) = ui.allocate_exact_size(vec2(22.0, 22.0), Sense::click());
        paint_logo(ui.painter(), lr);
        if lresp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("OpenMultiPhysics: home page").clicked() {
            self.home = true;
        }
        ui.add_space(6.0);
        if icon_button(ui, vec2(32.0, BAR_H), true, self.home, "Home: new / open / recent models and examples", ic::HOME).clicked() {
            self.home = !self.home;
        }
        bar_menu(ui, 44.0, RichText::new("File").size(14.0), |ui| self.file_menu(ui));
        vsep(ui);
        let (can_undo, can_redo, dirty) = {
            let d = &self.docs[self.active];
            (d.can_undo(), !d.redo.is_empty(), d.dirty_flag)
        };
        let m = if MAC { "⌘" } else { "Ctrl+" };
        if icon_button(ui, vec2(30.0, BAR_H), true, false, &format!("Save ({m}S){}", if dirty { "" } else { ": no unsaved changes" }), ic::SAVE).clicked() {
            self.save_active(false, false);
        }
        if icon_button(ui, vec2(28.0, BAR_H), can_undo, false, &format!("Undo ({m}Z)"), ic::UNDO).clicked() {
            self.docs[self.active].undo();
        }
        if icon_button(ui, vec2(28.0, BAR_H), can_redo, false, &format!("Redo ({m}⇧Z / {m}Y)"), ic::REDO).clicked() {
            self.docs[self.active].redo();
        }
        vsep(ui);
        // ---- model tabs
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
        let avail = (bar.right() - x0 - 40.0).max(100.0);
        let tw = (avail / n as f32).clamp(96.0, 200.0);
        // more tabs than fit: arrows at both ends scroll the strip
        let overflow = n as f32 * (tw + 1.0) > avail + 0.5;
        let arrow_w = if overflow { 18.0 } else { 0.0 };
        let off_id = egui::Id::unique("tab_scroll_state");
        // (offset, maximum offset) of the strip, from the previous frame
        let (off, max_off) = ui.ctx().data_mut(|d| d.get_temp::<(f32, f32)>(off_id)).unwrap_or((0.0, 0.0));
        let mut new_off = None;
        if overflow {
            let step = tw * 2.0;
            let lr = Rect::from_min_size(pos2(x0, bar.top()), vec2(arrow_w, BAR_H));
            let rr = Rect::from_min_size(pos2(x0 + avail - arrow_w, bar.top()), vec2(arrow_w, BAR_H));
            if scroll_arrow(ui, lr, true, off > 0.5) {
                new_off = Some((off - step).max(0.0));
            }
            if scroll_arrow(ui, rr, false, off < max_off - 0.5) {
                new_off = Some((off + step).min(max_off));
            }
        }
        let tabs_rect = Rect::from_min_max(pos2(x0 + arrow_w, bar.top()), pos2(x0 + avail - arrow_w, bar.bottom()));
        let mut activate = None;
        let mut close = None;
        let scroll_to = std::mem::take(&mut self.scroll_tab);
        let active = self.active;
        let mut state = (off, max_off);
        ui.scope_builder(UiBuilder::new().max_rect(tabs_rect).layout(Layout::left_to_right(Align::Min)), |ui| {
            let mut area = egui::ScrollArea::horizontal().id_salt("tab_scroll").auto_shrink([true, false]).scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::AlwaysHidden);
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
        ui.add_space(arrow_w);
        if icon_button(ui, vec2(30.0, BAR_H), true, false, "New model in a new tab (⌘/Ctrl+N)", ic::PLUS).clicked() {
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
        // window controls (macOS keeps the native traffic lights at the left)
        let ctx = ui.ctx().clone();
        if MAC {
            ui.add_space(10.0);
        } else {
            let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
            if window_button(ui, true, "Close", ic::CLOSE).clicked() {
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
            if window_button(ui, false, if maximized { "Restore" } else { "Maximize" }, if maximized { ic::WIN_RESTORE } else { ic::WIN_MAX }).clicked() {
                ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximized));
            }
            if window_button(ui, false, "Minimize", ic::WIN_MIN).clicked() {
                ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
            }
            ui.add_space(4.0);
        }
        // help
        let m = if MAC { "⌘" } else { "Ctrl+" };
        bar_menu(ui, 30.0, icons::atom_sized(ic::HELP, 18.0), |ui| {
            if ui.button("Documentation").clicked() {
                self.manual = Some((0, None));
                ui.close();
            }
            if ui.button("Licenses and acknowledgements").clicked() {
                let section = omp::docs::manual().iter().position(|(t, _)| *t == omp::docs::LICENSES_SECTION);
                self.manual = Some((section.unwrap_or(0), None));
                ui.close();
            }
            if ui.button("Example library…").clicked() {
                self.show_home(super::home::HomeTab::Examples);
                ui.close();
            }
            ui.separator();
            ui.label(RichText::new(format!("{m}N new model · {m}W close tab · Ctrl+Tab next tab")).small().weak());
            for l in &self.version_lines {
                ui.label(RichText::new(l).small().weak());
            }
        });
        // settings
        bar_menu(ui, 30.0, icons::atom_sized(ic::SETTINGS, 18.0), |ui| {
            ui.label(RichText::new("Appearance").strong());
            super::theme::picker(ui);
            ui.separator();
            if ui.button("Fit model map").clicked() {
                self.docs[self.active].canvas.fit_request = true;
                ui.close();
            }
            ui.checkbox(&mut self.show_preview, "3D model preview window");
            ui.separator();
            egui::gui_zoom::zoom_menu_buttons(ui);
        });
        // assistant, examples
        let b = egui::Button::new(icon_atoms(ic::ASSISTANT, "Assistant", compact)).selected(self.assistant.open).frame_when_inactive(false);
        if ui.add(b).on_hover_text("Chat with an AI assistant that builds and runs models, and set up MCP for Claude Desktop / Code / Antigravity / Cursor").clicked() {
            self.assistant.open = !self.assistant.open;
        }
        let gb = egui::Button::new(icon_atoms(icons::views::LOG, "Messages", compact)).selected(self.global_msgs_open).frame_when_inactive(false);
        if ui.add(gb).on_hover_text("Global messages: the run logs, notices and model check results of every open model").clicked() {
            self.global_msgs_open = !self.global_msgs_open;
        }
        let ex_shown = self.home && self.home_tab == super::home::HomeTab::Examples;
        if ui.add(egui::Button::new(icon_atoms(ic::LIBRARY, "Examples", compact)).selected(ex_shown).frame_when_inactive(false)).on_hover_text("Example library (home page)").clicked() {
            if ex_shown {
                self.home = false;
            } else {
                self.show_home(super::home::HomeTab::Examples);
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
                    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| p.display().to_string());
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
        if ui.add_enabled(!saving, egui::Button::new("Save").shortcut_text(format!("{m}S"))).on_disabled_hover_text("Saving in background…").clicked() {
            ui.close();
            self.save_active(false, false);
        }
        if ui.add_enabled(!saving, egui::Button::new("Save as…")).on_disabled_hover_text("Saving in background…").clicked() {
            ui.close();
            self.save_active(true, false);
        }
        let has_res = self.docs[self.active].has_saveable_results();
        if ui.add_enabled(!saving && has_res, egui::Button::new("Save with results…")).on_hover_text("Store the model and its simulation results in one .ompr file").on_disabled_hover_text(if saving { "Saving in background…" } else { "Run the model first" }).clicked() {
            ui.close();
            self.save_active(true, true);
        }
        ui.menu_button("Export", |ui| {
            for k in super::export_menu::ExportKind::ALL {
                if ui.button(format!("{}…", k.label())).clicked() {
                    super::export_menu::open(ui.ctx(), k);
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

    /// Slim second bar: the four views of the active model and the 3D preview toggle.
    pub(super) fn view_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let tiny = ctx.content_rect().width() < 1180.0;
        let mut run_action: Option<RunAction> = None;
        let mut open_tab = None;
        egui::Panel::top("viewbar").show(ui, |ui| {
            ui.horizontal(|ui| {
                let d = &mut self.docs[self.active];
                egui::Frame::new().fill(ui.visuals().extreme_bg_color).corner_radius(7).inner_margin(egui::Margin::same(2)).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (v, icon, name) in [(View::Map, ic::MAP, "Model Map"), (View::Cases, ic::CASES, "Case Setup"), (View::RunSetup, ic::SETTINGS, "Run Setup"), (View::Results, ic::CHART, "Results")] {
                        let sel = d.view == v;
                        let r = ui.add(egui::Button::selectable(sel, (icons::atom(icon), RichText::new(name).size(14.0))).min_size(vec2(0.0, 24.0)).frame_when_inactive(false));
                        if r.clicked() {
                            d.view = v;
                        }
                    }
                    if d.rt.has_session() || d.view == View::Realtime {
                        let sel = d.view == View::Realtime;
                        let dot_col = if d.rt_running() { Color32::from_rgb(80, 205, 110) } else { ui.visuals().weak_text_color() };
                        let r = ui.add(egui::Button::selectable(sel, (icons::atom_colored(ic::DOT, 12.0, dot_col), RichText::new("Real-Time").size(14.0))).min_size(vec2(0.0, 24.0)).frame_when_inactive(false));
                        if r.clicked() {
                            d.view = View::Realtime;
                        }
                    }
                });
                ui.separator();
                let results_view = d.view == View::Results;
                if results_view {
                    // the Results view's own tools: the pyomp recorder and the 3D exports of the shown case
                    OmpApp::e1_m3_toolbar(ui, d, &mut self.show_script_window, true);
                    ui.separator();
                    let rom_open = super::rom_explorer::is_open(ui.ctx());
                    if ui.selectable_label(rom_open, RichText::new("Explorer").size(14.0)).on_hover_text("Open the design-space explorer of this model: sliders for the design parameters of its optimization run or of a trained surrogate re-color the 3D response live, with an uncertainty overlay").clicked() {
                        super::rom_explorer::set_open(ui.ctx(), !rom_open);
                    }
                } else {
                    if d.view == View::Map
                        && ui.selectable_label(self.show_preview, (icons::atom(ic::CUBE), RichText::new("3D preview").size(14.0))).on_hover_text("Show the assembled model in 3D (parts, joints, boundary conditions) in a window of its own").clicked()
                    {
                        self.show_preview = !self.show_preview;
                    }
                    if ui.selectable_label(self.show_geom_editor, (icons::atom(icons::GEOM), RichText::new("Geometry").size(14.0))).on_hover_text("Open the Geometry Editor window to build, import, partition, and mesh 1D / 2D / 3D geometries").clicked() {
                        self.show_geom_editor = !self.show_geom_editor;
                    }
                    let (mat_open, tbl_open) = (super::materials_editor::is_open(ui.ctx()), super::tables_window::is_open(ui.ctx()));
                    if ui.selectable_label(mat_open, RichText::new("Materials").size(14.0)).on_hover_text("Open the Materials editor: all materials, properties, assignment to components, import / export and backup").clicked() {
                        super::materials_editor::set_open(ui.ctx(), !mat_open);
                    }
                    if ui.selectable_label(tbl_open, RichText::new("Tables").size(14.0)).on_hover_text("Open the Tables window: lookup tables and tabular inputs of this model").clicked() {
                        super::tables_window::set_open(ui.ctx(), !tbl_open);
                    }
                }
                ui.menu_button(RichText::new("Tools").size(14.0), |ui| {
                    for (label, tip, f, is_open) in [
                        ("Calibration…", "Fit case parameters to measurement data", super::cal_window::set_open as fn(&egui::Context, bool), super::cal_window::is_open(ui.ctx())),
                        ("Fatigue and life…", "Fatigue damage of result channels, bearing, thermal-cycling and aging life", super::fatigue_window::set_open, super::fatigue_window::is_open(ui.ctx())),
                        ("Reliability and surrogates…", "FORM / SORM and the surrogate tournament (cross-validated R²) of the Monte Carlo setup", super::reliability_window::set_open, super::reliability_window::is_open(ui.ctx())),
                        ("Remote workers…", "Status of the remote worker pool", super::worker_status::set_open, super::worker_status::is_open(ui.ctx())),
                    ] {
                        if ui.selectable_label(is_open, label).on_hover_text(tip).clicked() {
                            f(ui.ctx(), !is_open);
                            ui.close();
                        }
                    }
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if results_view {
                        // results: only the run controls (no model check, study type or model info)
                        ui.add_space(4.0);
                        Self::run_controls(ui, d, tiny, false, &mut run_action, &mut open_tab);
                        if !d.results.is_empty() && d.results_name != d.project.name {
                            vsep(ui);
                            ui.add(egui::Label::new(RichText::new(format!("Results of '{}'", d.results_name)).weak()).truncate()).on_hover_text("These results were computed for another model (or before the model was renamed)");
                        }
                        return;
                    }
                    // right-to-left: the button ends up to the right of the study type
                    let open = d.view == View::Map && !d.canvas.props_showing() && d.canvas.show_info;
                    if ui.selectable_label(open, (icons::atom(ic::INFO), RichText::new("Model info").size(14.0))).on_hover_text("Show the model's name, description, size, messages and model check in the side panel of the model map").clicked() {
                        d.view = View::Map;
                        d.canvas.props_open = false;
                        d.canvas.show_info = !open;
                    }
                    ui.label(RichText::new(d.project.study.kind.name()).small().weak()).on_hover_text("Study type (change it in Run Setup)");
                    // to the left of the study type: separator, then (right to left) the model check
                    // badge, the messages button, the progress bar and the run / stop button
                    vsep(ui);
                    Self::run_controls(ui, d, tiny, true, &mut run_action, &mut open_tab);
                });
            });
        });
        if let Some(t) = open_tab {
            // clicking the open tab again closes the panel (on the model map: the model info it sits in)
            let d = &mut self.docs[self.active];
            let on_map = d.view == View::Map;
            let visible = !on_map || (!d.canvas.props_showing() && d.canvas.show_info);
            if self.msgs_open && self.bottom == t && visible {
                self.msgs_open = false;
                if on_map {
                    d.canvas.show_info = false;
                }
            } else {
                self.open_msgs(t);
            }
        }
        match run_action {
            Some(RunAction::Regular) => self.run_clicked(),
            Some(RunAction::Realtime) => self.realtime_clicked(&ctx),
            Some(RunAction::Optimization) => {
                if let Some(t) = self.docs[self.active].start_optimization() {
                    self.open_msgs(t);
                } else if self.docs[self.active].opt_rx.is_some() {
                    // the run log (one line per evaluation) next to the live Design Space view
                    self.open_msgs(BottomTab::Messages);
                }
            }
            Some(RunAction::MonteCarlo) => {
                if let Some(t) = self.docs[self.active].start_monte_carlo() {
                    self.open_msgs(t);
                }
            }
            Some(RunAction::StopRealtime) => self.docs[self.active].stop_realtime(false),
            None => {}
        }
    }

    /// Model check badge (`check_badge`), messages button, run progress and Run dropdown / Stop (laid
    /// out right to left).
    fn run_controls(ui: &mut egui::Ui, d: &mut super::doc::Doc, tiny: bool, check_badge: bool, run_action: &mut Option<RunAction>, open_tab: &mut Option<BottomTab>) {
        ui.spacing_mut().item_spacing.x = 3.0;
        let nerr = d.issues.iter().filter(|i| i.error).count();
        let nwarn = d.issues.len() - nerr;
        let (running, stopping, rt_running) = (d.running(), d.cancel.load(std::sync::atomic::Ordering::Relaxed), d.rt_running());
        let frac = if let Some((done, total, _)) = d.opt_progress.as_ref().filter(|_| d.opt_rx.is_some()) {
            *done as f32 / (*total).max(1) as f32
        } else if let Some((done, total, _)) = d.mc_progress.as_ref().filter(|_| d.mc_rx.is_some()) {
            *done as f32 / (*total).max(1) as f32
        } else {
            d.progress.iter().map(|p| p.1).sum::<f32>() / d.progress.len().max(1) as f32
        };
        let dark = ui.visuals().dark_mode;
        let col = if nerr > 0 { super::theme::error(dark) } else if nwarn > 0 { super::theme::warn(dark) } else { ui.visuals().weak_text_color() };
        if check_badge && ui.add(egui::Button::new((icons::atom_colored(ic::ERROR, 15.0, col), RichText::new(format!("{nerr}   ")).color(col), icons::atom_colored(ic::WARNING, 15.0, col), RichText::new(nwarn.to_string()).color(col))).frame_when_inactive(false)).on_hover_text("Model check: errors and warnings (click to show the list in the side panel)").clicked() {
            *open_tab = Some(BottomTab::Checks);
        }
        if ui.add(egui::Button::new(icons::atom(icons::views::LOG)).frame_when_inactive(false)).on_hover_text("Messages: run log and notices (click to show them in the side panel)").clicked() {
            *open_tab = Some(BottomTab::Messages);
        }
        if d.saving() {
            ui.add_enabled(false, icons::button(ic::BUSY, "Saving…")).on_disabled_hover_text("Compressing and writing .ompr file in the background");
        }
        if rt_running {
            if ui.add(egui::Button::new((icons::atom_colored(ic::STOP, 14.0, Color32::WHITE), RichText::new("Stop Live").color(Color32::WHITE).strong())).fill(Color32::from_rgb(185, 55, 50))).on_hover_text("Stop the active real-time simulation").clicked() {
                *run_action = Some(RunAction::StopRealtime);
            }
            ui.add_enabled(false, egui::Button::new((icons::atom_colored(ic::PLAY, 14.0, Color32::from_gray(190)), RichText::new("Run ▾").color(Color32::from_gray(190)))))
                .on_disabled_hover_text("Stop the live real-time simulation before starting another run");
        } else if running {
            ui.add(egui::ProgressBar::new(frac).desired_width(if tiny { 70.0 } else { 120.0 }).desired_height(14.0).show_percentage());
            if stopping {
                ui.add_enabled(false, icons::button(ic::BUSY, "Stopping…")).on_disabled_hover_text("Waiting for the running solver step / factorization to return");
            } else if ui.add(egui::Button::new((icons::atom_colored(ic::STOP, 14.0, Color32::WHITE), RichText::new("Stop").color(Color32::WHITE))).fill(Color32::from_rgb(170, 60, 55))).on_hover_text("Stop the running study").clicked() {
                d.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        } else {
            let (txt, fill) = if nerr == 0 { (Color32::WHITE, Color32::from_rgb(40, 130, 75)) } else { (Color32::from_rgb(250, 200, 190), Color32::from_rgb(110, 60, 55)) };
            let tip = if nerr == 0 { "Choose a simulation run mode (F5 for Regular Run)".to_string() } else { format!("{nerr} error(s) must be fixed first") };
            let btn = ui.add(egui::Button::new((icons::atom_colored(ic::PLAY, 14.0, txt), RichText::new("Run ▾").color(txt).strong())).fill(fill)).on_hover_text(tip);

            let opt_ready = d.project.opt.as_ref().is_some_and(|o| !o.vars.is_empty() && !o.objectives.is_empty());
            let mc_ready = d.project.mc.as_ref().is_some_and(|m| !m.vars.is_empty());

            egui::Popup::menu(&btn).show(|ui| {
                ui.set_min_width(195.0);
                let reg_tip = if nerr == 0 { "Run all active cases (F5)".to_string() } else { format!("{nerr} error(s) must be fixed first") };
                if ui.button((icons::atom(ic::PLAY), "Regular Run")).on_hover_text(reg_tip).clicked() {
                    *run_action = Some(RunAction::Regular);
                    ui.close();
                }

                let rt_tip = if nerr == 0 { "Launch interactive real-time physics simulation".to_string() } else { format!("{nerr} error(s) must be fixed first") };
                if ui.add_enabled(nerr == 0, egui::Button::new((icons::atom(ic::PLAY), "Real-Time Run"))).on_hover_text(&rt_tip).on_disabled_hover_text(&rt_tip).clicked() {
                    *run_action = Some(RunAction::Realtime);
                    ui.close();
                }

                ui.separator();

                let opt_ok = nerr == 0 && opt_ready;
                let opt_tip = if nerr > 0 {
                    format!("{nerr} error(s) must be fixed first")
                } else if !opt_ready {
                    "Configure at least one DesignVar and Objective in Case Setup → Optimization".to_string()
                } else {
                    "Run parametric optimization".to_string()
                };
                if ui.add_enabled(opt_ok, egui::Button::new((icons::atom(ic::PLAY), "Optimization Run"))).on_hover_text(&opt_tip).on_disabled_hover_text(&opt_tip).clicked() {
                    *run_action = Some(RunAction::Optimization);
                    ui.close();
                }

                let mc_ok = nerr == 0 && mc_ready;
                let mc_tip = if nerr > 0 {
                    format!("{nerr} error(s) must be fixed first")
                } else if !mc_ready {
                    "Configure at least one UncertainVar in Case Setup → Monte Carlo".to_string()
                } else {
                    "Run Monte Carlo uncertainty quantification".to_string()
                };
                if ui.add_enabled(mc_ok, egui::Button::new((icons::atom(ic::PLAY), "Monte Carlo Run"))).on_hover_text(&mc_tip).on_disabled_hover_text(&mc_tip).clicked() {
                    *run_action = Some(RunAction::MonteCarlo);
                    ui.close();
                }
            });
        }
    }

    /// Invisible resize handles along the window edges (the OS borders are gone without
    /// decorations) and a hairline outline. Not used on macOS.
    pub(super) fn resize_handles(&self, ctx: &egui::Context) {
        if MAC {
            return;
        }
        use egui::ResizeDirection as D;
        let (maximized, fullscreen) = ctx.input(|i| (i.viewport().maximized.unwrap_or(false), i.viewport().fullscreen.unwrap_or(false)));
        if maximized || fullscreen {
            return;
        }
        let r = ctx.content_rect();
        let col = ctx.global_style().visuals.widgets.noninteractive.bg_stroke.color;
        ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("win_outline"))).rect_stroke(r, 0.0, Stroke::new(1.0, col), StrokeKind::Inside);
        let (e, c) = (5.0, 12.0);
        let zones = [
            (D::North, Rect::from_min_max(pos2(r.left() + c, r.top()), pos2(r.right() - c, r.top() + e)), egui::CursorIcon::ResizeNorth),
            (D::South, Rect::from_min_max(pos2(r.left() + c, r.bottom() - e), pos2(r.right() - c, r.bottom())), egui::CursorIcon::ResizeSouth),
            (D::West, Rect::from_min_max(pos2(r.left(), r.top() + c), pos2(r.left() + e, r.bottom() - c)), egui::CursorIcon::ResizeWest),
            (D::East, Rect::from_min_max(pos2(r.right() - e, r.top() + c), pos2(r.right(), r.bottom() - c)), egui::CursorIcon::ResizeEast),
            (D::NorthWest, Rect::from_min_size(r.min, vec2(c, c)), egui::CursorIcon::ResizeNorthWest),
            (D::NorthEast, Rect::from_min_size(pos2(r.right() - c, r.top()), vec2(c, c)), egui::CursorIcon::ResizeNorthEast),
            (D::SouthWest, Rect::from_min_size(pos2(r.left(), r.bottom() - c), vec2(c, c)), egui::CursorIcon::ResizeSouthWest),
            (D::SouthEast, Rect::from_min_size(pos2(r.right() - c, r.bottom() - c), vec2(c, c)), egui::CursorIcon::ResizeSouthEast),
        ];
        for (k, (dir, rect, cursor)) in zones.into_iter().enumerate() {
            egui::Area::new(egui::Id::unique(("resize_zone", k))).order(egui::Order::Foreground).fixed_pos(rect.min).constrain(false).show(ctx, |ui| {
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
