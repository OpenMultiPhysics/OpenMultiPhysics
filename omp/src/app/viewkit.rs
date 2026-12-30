//! Shared helpers of the schematic result views (Circuit, Motor, Mechanics, Thermal, Flow): pan / zoom
//! camera on the model-map layout, theme colors, tooltips, color legend and small drawing primitives.
//!
//! Plot helpers: [`plot`], [`Hover`], [`axis_chips`], [`UnitSel`] (units, legend, cursor lines).
//!
//! Quantity selection of the viewers: [`Qty`] / [`QSel`] draw the tree of components with their
//! selectable quantities nested under them (collapsed unless the component is selected or has quantities
//! checked); [`trace_plots`] plots the checked time series, one plot per unit; [`static_panel`] shows
//! single-state results (static equilibrium, modal base state) as value table and bar plots.
//!
//! Electrical / RF helpers: [`bode`] (magnitude in dB and unwrapped phase in degrees over a log
//! frequency axis, two stacked linked plots), [`nyquist`] (Re vs Im), [`phasor_diagram`], and the
//! periodic-signal readouts [`ee_stats`] (mean, RMS, peak-to-peak, ripple, fundamental frequency and
//! phasor, THD over the last full fundamental periods) with the [`EeCache`] that keeps them per quantity.

use super::icons::{self, ui};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Shape, Stroke, StrokeKind, Vec2};
use egui_plot::{
    AxisHints, Bar, BarChart, Corner, GridInput, GridMark, Legend, Line, LineStyle, Plot, PlotPoint, PlotPoints, PlotTransform, PlotUi,
    Points,
};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

// ------------------------------------------------------------------------ shared controls

/// The platform's command modifier, as written in tooltips and menus.
pub fn cmd_key() -> &'static str {
    if cfg!(target_os = "macos") { "⌘" } else { "Ctrl+" }
}

/// "1 case", "2 cases": a count with its noun, plural by adding "s".
pub fn plural(n: usize, one: &str) -> String {
    plural_with(n, one, &format!("{one}s"))
}

/// [`plural`] for nouns with an irregular plural ("1 mesh", "2 meshes").
pub fn plural_with(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// Frameless icon button for the actions of a row (delete, duplicate, move).
pub fn row_action(ui: &mut egui::Ui, icon: icons::Icon, tip: &str) -> egui::Response {
    ui.add(egui::Button::new(icons::atom_sized(icon, 14.0)).frame_when_inactive(false).min_size(Vec2::splat(22.0)))
        .on_hover_text(tip)
}

/// How long an armed [`confirm_action`] waits for the second click [s].
const CONFIRM_TIMEOUT: f64 = 6.0;

/// Two-step inline confirmation. The first click replaces the button by a red `confirm_label` and
/// "Cancel" in place; returns true when confirmed. An empty `label` with an icon gives an icon button.
pub fn confirm_action(
    ui: &mut egui::Ui,
    id: egui::Id,
    icon: Option<icons::Icon>,
    label: &str,
    confirm_label: &str,
    tip: &str,
) -> bool {
    let now = ui.input(|i| i.time);
    let armed = ui.ctx().data(|d| d.get_temp::<f64>(id)).filter(|t| now - t < CONFIRM_TIMEOUT);
    let mut confirmed = false;
    if let Some(since) = armed {
        let dark = ui.visuals().dark_mode;
        let bg = super::theme::error(dark);
        ui.horizontal(|ui| {
            let yes = egui::Button::new(egui::RichText::new(confirm_label).color(super::theme::on_solid(bg)))
                .fill(bg)
                .min_size(Vec2::new(22.0, 22.0));
            if ui.add(yes).on_hover_text(tip).clicked() {
                confirmed = true;
            }
            if ui.add(egui::Button::new("Cancel").min_size(Vec2::new(22.0, 22.0))).clicked() {
                ui.ctx().data_mut(|d| d.remove::<f64>(id));
                ui.ctx().request_repaint();
            }
        });
        if confirmed {
            ui.ctx().data_mut(|d| d.remove::<f64>(id));
            ui.ctx().request_repaint();
        } else {
            ui.ctx().request_repaint_after(std::time::Duration::from_secs_f64(CONFIRM_TIMEOUT - (now - since)));
        }
    } else {
        let resp = match icon {
            Some(ic) if label.is_empty() => row_action(ui, ic, tip),
            Some(ic) => ui.add(icons::button(ic, label).min_size(Vec2::new(22.0, 22.0))).on_hover_text(tip),
            None => ui.add(egui::Button::new(label).min_size(Vec2::new(22.0, 22.0))).on_hover_text(tip),
        };
        if resp.clicked() {
            ui.ctx().data_mut(|d| d.insert_temp(id, now));
            ui.ctx().request_repaint();
        }
    }
    confirmed
}

/// The segmented control: one of a few exclusive choices side by side. True when the choice changed.
pub fn segmented<T: PartialEq + Copy>(ui: &mut egui::Ui, value: &mut T, options: &[(T, &str)]) -> bool {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let mut changed = false;
    egui::Frame::new()
        .fill(theme::well_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::r_md())
        .inner_margin(egui::Margin::same(2))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                // keep the reading order inside the right-to-left controls of a card header
                let rtl = ui.layout().prefer_right_to_left();
                for i in 0..options.len() {
                    let (option, label) = options[if rtl { options.len() - 1 - i } else { i }];
                    let button = egui::Button::selectable(*value == option, label).min_size(Vec2::new(22.0, 20.0));
                    if ui.add(button).clicked() && *value != option {
                        *value = option;
                        changed = true;
                    }
                }
            });
        });
    changed
}

/// The on / off pill of card headers and toolbars.
pub fn toggle_chip(ui: &mut egui::Ui, on: &mut bool, label: &str, tip: &str) -> egui::Response {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let (fill, line, ink) = if *on {
        (theme::sel_bg(dark), theme::sel_line(dark), theme::ink_primary(dark))
    } else {
        (Color32::TRANSPARENT, theme::border_default(dark), theme::ink_secondary(dark))
    };
    let button = egui::Button::new(egui::RichText::new(label).size(12.0).color(ink))
        .fill(fill)
        .stroke(Stroke::new(1.0, line))
        .corner_radius(CornerRadius::same(11))
        .min_size(Vec2::new(28.0, 22.0));
    let mut resp = ui.add(button).on_hover_text(tip);
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    resp
}

/// The "Fit" button of 2D and 3D views.
pub fn fit_button(ui: &mut egui::Ui) -> egui::Response {
    ui.add(icons::button(ui::FIT, "Fit").min_size(Vec2::new(22.0, 22.0))).on_hover_text("Fit everything into the view")
}

/// Opacity of a layer, 0.05 (almost clear) to 1 (opaque).
pub fn opacity_slider(ui: &mut egui::Ui, value: &mut f32, label: &str) -> egui::Response {
    ui.add(egui::Slider::new(value, 0.05..=1.0).text(label).max_decimals(2))
}

/// Column of a form page: centered, at most [`super::theme::W_PAGE`] wide.
pub fn page_column<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let avail = ui.available_rect_before_wrap();
    let width = avail.width().min(super::theme::W_PAGE);
    let left = avail.left() + ((avail.width() - width) * 0.5).floor().max(0.0);
    let column = Rect::from_min_size(Pos2::new(left, avail.top()), Vec2::new(width, avail.height()));
    let builder = egui::UiBuilder::new().max_rect(column).layout(egui::Layout::top_down(egui::Align::Min));
    ui.scope_builder(builder, |ui| {
        ui.set_width(width);
        add(ui)
    })
    .inner
}

/// Title of a page with a one-line subtitle ("" for none).
pub fn page_header(ui: &mut egui::Ui, title: &str, subtitle: &str) {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    ui.add_space(theme::SP_SM);
    ui.label(theme::semibold(title).size(18.0).color(theme::ink_primary(dark)));
    if !subtitle.is_empty() {
        ui.label(egui::RichText::new(subtitle).size(12.5).color(theme::ink_muted(dark)));
    }
    ui.add_space(theme::SP_MD);
}

/// One row of a form: label, field and unit in fixed columns ("" for no unit). The field closure gets
/// a ui of the field column's width; narrow panels put the label on a line of its own.
pub fn form_row<R>(
    ui: &mut egui::Ui,
    label: &str,
    tip: &str,
    unit: &str,
    add_field: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let narrow = ui.available_width() < theme::W_FORM_LABEL + theme::W_FORM_FIELD + 48.0;
    let row_h = theme::ctl_h();
    let add_label = |ui: &mut egui::Ui| {
        let resp = ui.add(egui::Label::new(label).truncate());
        if !tip.is_empty() {
            resp.on_hover_text(tip);
        }
    };
    if narrow {
        add_label(ui);
    }
    ui.horizontal(|ui| {
        let left = egui::Layout::left_to_right(egui::Align::Center);
        if !narrow {
            ui.allocate_ui_with_layout(Vec2::new(theme::W_FORM_LABEL, row_h), left, |ui| {
                ui.set_min_width(theme::W_FORM_LABEL);
                add_label(ui);
            });
        }
        let reserve = if unit.is_empty() { 0.0 } else { 44.0 };
        let width = theme::W_FORM_FIELD.min((ui.available_width() - reserve).max(60.0));
        let inner = ui
            .allocate_ui_with_layout(Vec2::new(width, row_h), left, |ui| {
                ui.set_width(width);
                let spacing = ui.spacing_mut();
                spacing.interact_size.x = width;
                spacing.text_edit_width = width;
                spacing.combo_width = width;
                add_field(ui)
            })
            .inner;
        if !unit.is_empty() {
            ui.label(egui::RichText::new(unit).color(theme::ink_muted(dark)));
        }
        inner
    })
    .inner
}

fn request_flag(ctx: &egui::Context, key: &'static str) {
    ctx.data_mut(|d| d.insert_temp(egui::Id::unique(key), true));
    ctx.request_repaint();
}

fn take_flag(ctx: &egui::Context, key: &'static str) -> bool {
    ctx.data_mut(|d| d.remove_temp::<bool>(egui::Id::unique(key))).unwrap_or(false)
}

/// Asks the application to open the run log.
pub fn request_show_log(ctx: &egui::Context) {
    request_flag(ctx, "omp_request_show_log");
}

/// Whether the run log was asked for since the last call.
pub fn take_show_log_request(ctx: &egui::Context) -> bool {
    take_flag(ctx, "omp_request_show_log")
}

/// Asks the application to run the study (the button of an empty state).
pub fn request_run(ctx: &egui::Context) {
    request_flag(ctx, "omp_request_run");
}

/// Whether a run was asked for since the last call.
pub fn take_run_request(ctx: &egui::Context) -> bool {
    take_flag(ctx, "omp_request_run")
}

/// Panel of a failed case: what failed, the solver's message and "Show log" (true when clicked).
pub fn error_state(ui: &mut egui::Ui, headline: &str, error: &str) -> bool {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let mut clicked = false;
    ui.vertical_centered(|ui| {
        ui.add_space(28.0);
        icons::show(ui, ui::ERROR, 32.0, theme::error(dark));
        ui.add_space(8.0);
        ui.label(theme::semibold(headline).size(14.0).color(theme::ink_primary(dark)));
        if !error.is_empty() {
            ui.add_space(4.0);
            ui.scope(|ui| {
                ui.set_max_width(ui.available_width().min(560.0));
                let text = egui::RichText::new(error).size(12.5).color(theme::ink_secondary(dark));
                ui.add(egui::Label::new(text).wrap().selectable(true));
            });
        }
        ui.add_space(12.0);
        if ui.add(egui::Button::new("Show log").min_size(Vec2::new(110.0, theme::ctl_h() + 4.0))).clicked() {
            clicked = true;
        }
    });
    clicked
}

/// The "Log X" / "Log Y" pill of a chart card header (`axis` is "X" or "Y").
pub fn log_chip(ui: &mut egui::Ui, on: &mut bool, axis: &str) -> egui::Response {
    toggle_chip(ui, on, &format!("Log {axis}"), &format!("Logarithmic {axis} axis"))
}

/// Name field of a row. Returns the new (trimmed) name on Enter or blur when it differs from
/// `current`; Esc restores `current` and returns None.
pub fn rename_field(
    ui: &mut egui::Ui,
    id: egui::Id,
    buf: &mut String,
    current: &str,
    width: f32,
) -> (egui::Response, Option<String>) {
    let editing_id = id.with("editing");
    let editing = ui.ctx().data(|d| d.get_temp::<bool>(editing_id)).unwrap_or(false);
    if !editing && !ui.memory(|m| m.has_focus(id)) && buf != current {
        current.clone_into(buf);
    }
    let resp = ui.add(egui::TextEdit::singleline(buf).id(id).desired_width(width));
    let mut renamed = None;
    if resp.has_focus() {
        ui.ctx().data_mut(|d| d.insert_temp(editing_id, true));
    } else if editing || resp.lost_focus() {
        ui.ctx().data_mut(|d| d.remove_temp::<bool>(editing_id));
        let name = buf.trim();
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) || name.is_empty() {
            current.clone_into(buf);
        } else if name != current {
            renamed = Some(name.to_string());
        }
    }
    (resp, renamed)
}

/// What a navigation hint describes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavMode {
    /// 3D result scenes
    Results,
    /// geometry, interface and mesh views
    Geometry,
    /// the CAD editor
    Cad,
}

/// The one navigation hint text of each kind of view.
pub fn nav_hint(mode: NavMode) -> &'static str {
    match mode {
        NavMode::Results | NavMode::Geometry => {
            "Drag: orbit · Right- or Shift-drag: pan · Wheel: zoom · Double-click: fit"
        }
        NavMode::Cad => "Middle-drag: orbit · Right-drag: pan · Wheel: zoom",
    }
}

// ------------------------------------------------------------------------ chart export

/// One curve of a chart, as written to CSV.
pub struct ChartSeries {
    pub name: String,
    pub unit: String,
    pub pts: std::sync::Arc<Vec<[f64; 2]>>,
}

fn csv_cell(text: &str) -> String {
    if text.contains([',', '"', '\n', '\r']) { format!("\"{}\"", text.replace('"', "\"\"")) } else { text.into() }
}

fn csv_head(name: &str, unit: &str) -> String {
    csv_cell(&if unit.is_empty() { name.to_string() } else { format!("{name} [{unit}]") })
}

/// CSV of the curves: one shared x column when they all have the same abscissae, else an x and a y
/// column per curve.
fn chart_csv(x: (&str, &str), series: &[ChartSeries]) -> String {
    let shared = series.windows(2).all(|w| {
        w[0].pts.len() == w[1].pts.len() && w[0].pts.iter().zip(w[1].pts.iter()).all(|(a, b)| a[0] == b[0])
    });
    let x_head = csv_head(x.0, x.1);
    let mut head = vec![];
    if shared {
        head.push(x_head.clone());
    }
    for s in series {
        if !shared {
            head.push(x_head.clone());
        }
        head.push(csv_head(&s.name, &s.unit));
    }
    let mut out = head.join(",");
    out.push('\n');
    let rows = series.iter().map(|s| s.pts.len()).max().unwrap_or(0);
    for i in 0..rows {
        let mut row = vec![];
        if shared {
            row.push(series[0].pts[i][0].to_string());
        }
        for s in series {
            let p = s.pts.get(i);
            if !shared {
                row.push(p.map(|p| p[0].to_string()).unwrap_or_default());
            }
            row.push(p.map(|p| p[1].to_string()).unwrap_or_default());
        }
        out.push_str(&row.join(","));
        out.push('\n');
    }
    out
}

/// A chart image waiting for the menu that asked for it to close.
#[derive(Clone)]
struct ChartImage {
    viewport: egui::ViewportId,
    rect: Rect,
    path: PathBuf,
    frame: u64,
}

fn chart_image_id() -> egui::Id {
    egui::Id::unique("omp_chart_image")
}

fn current_card_id() -> egui::Id {
    egui::Id::unique("omp_chart_card_rect")
}

/// Makes the previous frame's rectangle of the card about to be drawn the one [`chart_menu`] saves;
/// returns where to store this frame's.
fn card_rect_slot(ui: &egui::Ui) -> egui::Id {
    let id = ui.next_auto_id().with("card_rect");
    if let Some(rect) = ui.ctx().data(|d| d.get_temp::<Rect>(id)) {
        ui.ctx().data_mut(|d| d.insert_temp(current_card_id(), rect));
    }
    id
}

/// Takes the screenshot asked for by a chart menu and saves the chart's rectangle; call once per frame.
pub fn poll_chart_image(ctx: &egui::Context) {
    let Some(shot) = ctx.data(|d| d.get_temp::<ChartImage>(chart_image_id())) else { return };
    if shot.viewport != ctx.viewport_id() {
        return;
    }
    // two frames later, so that the menu is no longer on screen
    if ctx.cumulative_frame_nr() < shot.frame + 2 {
        ctx.request_repaint();
        return;
    }
    ctx.data_mut(|d| d.remove::<ChartImage>(chart_image_id()));
    let ppp = ctx.pixels_per_point();
    let reply = ctx.clone();
    ctx.request_screenshot(move |img| {
        let [w, h] = img.size;
        let px = |v: f32, max: usize| ((v * ppp).round().max(0.0) as usize).min(max);
        let (x0, x1) = (px(shot.rect.left(), w), px(shot.rect.right(), w));
        let (y0, y1) = (px(shot.rect.top(), h), px(shot.rect.bottom(), h));
        let mut bytes = Vec::with_capacity((x1 - x0) * (y1 - y0) * 4);
        for y in y0..y1 {
            bytes.extend(img.pixels[y * w + x0..y * w + x1].iter().flat_map(|c| c.to_array()));
        }
        let buf = image::RgbaImage::from_raw((x1 - x0) as u32, (y1 - y0) as u32, bytes).filter(|_| x1 > x0 && y1 > y0);
        let msg = match buf.map(|b| b.save(&shot.path)) {
            Some(Ok(())) => (false, format!("Saved chart image to {}", shot.path.display())),
            Some(Err(e)) => (true, format!("Could not save {}: {e}", shot.path.display())),
            None => (true, "The chart was not visible, no image saved".to_string()),
        };
        reply.data_mut(|m| m.insert_temp(egui::Id::unique("omp_shot_msg"), msg));
        reply.request_repaint();
    });
}

fn report_file_error(ctx: &egui::Context, path: &std::path::Path, result: std::io::Result<()>) {
    let msg = match result {
        Ok(()) => (false, format!("Saved {}", path.display())),
        Err(e) => (true, format!("Could not save {}: {e}", path.display())),
    };
    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_shot_msg"), msg));
}

fn file_stem(title: &str) -> String {
    let s: String = title.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).collect();
    if s.is_empty() { "chart".into() } else { s }
}

fn chart_menu_at(
    ui: &mut egui::Ui,
    card: Rect,
    title: &str,
    x: (&str, &str),
    series: impl FnOnce() -> Vec<ChartSeries>,
) {
    poll_chart_image(ui.ctx());
    let button = egui::Button::new(icons::atom_sized(ui::MORE, 13.0))
        .frame_when_inactive(false)
        .min_size(Vec2::new(20.0, 18.0));
    let (resp, _) = egui::containers::menu::MenuButton::from_button(button).ui(ui, |ui| {
        if ui.button("Export CSV…").clicked() {
            if let Some(path) = save_dialog("CSV", &["csv"], format!("{}.csv", file_stem(title))) {
                let result = std::fs::write(&path, chart_csv(x, &series()));
                report_file_error(ui.ctx(), &path, result);
            }
            ui.close();
        } else if ui.button("Copy CSV").clicked() {
            ui.ctx().copy_text(chart_csv(x, &series()));
            ui.close();
        } else if ui.button("Save image…").clicked() {
            if let Some(path) = save_dialog("PNG image", &["png"], format!("{}.png", file_stem(title))) {
                let ctx = ui.ctx().clone();
                let shot = ChartImage {
                    viewport: ctx.viewport_id(),
                    rect: card,
                    path,
                    frame: ctx.cumulative_frame_nr(),
                };
                ctx.data_mut(|d| d.insert_temp(chart_image_id(), shot));
                ctx.request_repaint();
            }
            ui.close();
        }
    });
    resp.on_hover_text("Export this chart");
}

/// The "⋯" menu of a chart card header: export CSV, copy CSV, save image. `series` runs only when a
/// CSV item is clicked. The image is the card (else the area of `ui`).
pub fn chart_menu(ui: &mut egui::Ui, title: &str, x: (&str, &str), series: impl FnOnce() -> Vec<ChartSeries>) {
    let card = ui.ctx().data(|d| d.get_temp::<Rect>(current_card_id())).filter(|r| r.contains(ui.max_rect().min));
    let card = card.unwrap_or_else(|| ui.max_rect());
    chart_menu_at(ui, card, title, x, series);
}

/// [`chart_menu`] for a plot without a card: centered in the strip below the plot.
fn plot_menu(
    ui: &mut egui::Ui,
    resp: &egui::Response,
    frame: Rect,
    title: &str,
    x: (&str, &str),
    series: impl FnOnce() -> Vec<ChartSeries>,
) {
    let slot = Rect::from_center_size(Pos2::new(frame.center().x, frame.bottom() + CHIP_STRIP), Vec2::new(24.0, 18.0));
    let area = Rect::from_min_max(frame.min - Vec2::new(36.0, 0.0), Pos2::new(frame.right(), slot.bottom()));
    let builder = egui::UiBuilder::new().id_salt(resp.id.with("chart_menu")).max_rect(slot);
    let mut child = ui.new_child(builder);
    chart_menu_at(&mut child, area, title, x, series);
}

/// Pan / zoom camera over canvas units.
pub struct Cam {
    pub pan: Vec2,
    pub zoom: f32,
    pub fitted: bool,
    /// View size of the last fit, until the user pans or zooms.
    fit_size: Option<Vec2>,
}

impl Default for Cam {
    fn default() -> Self {
        Cam { pan: Vec2::ZERO, zoom: 1.0, fitted: false, fit_size: None }
    }
}

impl Cam {
    /// Fits the box `lo`..`hi` (leaving `margin_r` pixels on the right for a legend) on the first
    /// call after `fitted` was cleared and when the view changes size before the user moved it, then
    /// applies drag panning and scroll / pinch zooming.
    pub fn handle(&mut self, ui: &egui::Ui, resp: &egui::Response, lo: [f32; 2], hi: [f32; 2], margin_r: f32) {
        let rect = resp.rect;
        if !self.fitted || self.fit_size.is_some_and(|s| (s - rect.size()).abs().max_elem() > 0.5) {
            let (a, b) = (Pos2::new(lo[0], lo[1]), Pos2::new(hi[0], hi[1]));
            let sz = (b - a).max(Vec2::splat(10.0));
            let free = Vec2::new((rect.width() - margin_r).max(100.0), rect.height() - 30.0);
            self.zoom = (free.x / sz.x).min(free.y / sz.y).clamp(0.2, 6.0) * 0.96;
            self.pan =
                Vec2::new(free.x * 0.5, rect.height() * 0.5 + 10.0) - (a.to_vec2() + b.to_vec2()) * 0.5 * self.zoom;
            self.fitted = true;
            self.fit_size = Some(rect.size());
        }
        if resp.dragged() {
            self.pan += resp.drag_delta();
            self.fit_size = None;
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let z = if zd != 1.0 { zd } else { (scroll.y * 0.003).exp() };
            if z != 1.0
                && let Some(p) = resp.hover_pos()
            {
                let before = (p - rect.min - self.pan) / self.zoom;
                self.zoom = (self.zoom * z).clamp(0.05, 40.0);
                self.pan = p - rect.min - before * self.zoom;
                self.fit_size = None;
            }
        }
        if resp.double_clicked() {
            self.fitted = false;
        }
    }

    /// Fits `lo`..`hi` centered inside the inset viewport `[margin_l .. width - margin_r] ×
    /// [margin_t .. height - margin_b]` (leaving room for edge labels, legends, and colorbars).
    #[allow(clippy::too_many_arguments)]
    pub fn handle_padded(
        &mut self,
        ui: &egui::Ui,
        resp: &egui::Response,
        lo: [f32; 2],
        hi: [f32; 2],
        margin_l: f32,
        margin_r: f32,
        margin_t: f32,
        margin_b: f32,
    ) {
        let rect = resp.rect;
        if !self.fitted || self.fit_size.is_some_and(|s| (s - rect.size()).abs().max_elem() > 0.5) {
            let (a, b) = (Pos2::new(lo[0], lo[1]), Pos2::new(hi[0], hi[1]));
            let sz = (b - a).max(Vec2::splat(10.0));
            let free = Vec2::new(
                (rect.width() - margin_l - margin_r).max(100.0),
                (rect.height() - margin_t - margin_b).max(80.0),
            );
            self.zoom = (free.x / sz.x).min(free.y / sz.y).clamp(0.15, 6.0) * 0.96;
            let cx = margin_l + free.x * 0.5;
            let cy = margin_t + free.y * 0.5;
            self.pan = Vec2::new(cx, cy) - (a.to_vec2() + b.to_vec2()) * 0.5 * self.zoom;
            self.fitted = true;
            self.fit_size = Some(rect.size());
        }
        if resp.dragged() {
            self.pan += resp.drag_delta();
            self.fit_size = None;
        }
        if resp.hovered() {
            let (scroll, zd) = ui.input(|i| (i.smooth_scroll_delta, i.zoom_delta()));
            let z = if zd != 1.0 { zd } else { (scroll.y * 0.003).exp() };
            if z != 1.0
                && let Some(p) = resp.hover_pos()
            {
                let before = (p - rect.min - self.pan) / self.zoom;
                self.zoom = (self.zoom * z).clamp(0.05, 40.0);
                self.pan = p - rect.min - before * self.zoom;
                self.fit_size = None;
            }
        }
        if resp.double_clicked() {
            self.fitted = false;
        }
    }
}

/// Orthonormal right-handed Z-up spherical-orbit camera basis `(right, up, eye_dir)`,
/// where `eye_dir` points from the orbit target toward the camera (`right × up = eye_dir`).
#[inline]
pub fn orbit_basis(yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let eye_dir = [cp * cy, cp * sy, sp];
    let right = [-sy, cy, 0.0];
    let up = [-sp * cy, -sp * sy, cp];
    (right, up, eye_dir)
}

/// Shared 3D spherical-orbit / orthographic projection helper for 2D-canvas 3D viewers
/// (topology-optimization mesh preview, LiDAR point cloud viewer).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitProjection {
    pub center: [f32; 3],
    /// Reciprocal of normalization radius (`1.0` when working directly in world meters).
    pub inv_radius: f32,
    pub right: [f32; 3],
    pub up: [f32; 3],
    /// Unit vector pointing from target toward the eye (`right × up = eye_dir`).
    pub eye_dir: [f32; 3],
    /// Distance from target to eye in normalized coordinates (scaled by `inv_radius`).
    pub cam_dist: f32,
    /// Pixels per normalized unit at the target plane.
    pub scale: f32,
    pub screen_center: Pos2,
    /// When `true`, apply perspective foreshortening; otherwise project orthographically.
    pub perspective: bool,
}

impl OrbitProjection {
    /// Perspective projection from Z-up spherical orbit angles `(yaw, pitch)`.
    #[inline]
    pub fn perspective(
        yaw: f32,
        pitch: f32,
        center: [f32; 3],
        inv_radius: f32,
        cam_dist: f32,
        scale: f32,
        screen_center: Pos2,
    ) -> Self {
        let (right, up, eye_dir) = orbit_basis(yaw, pitch);
        Self { center, inv_radius, right, up, eye_dir, cam_dist, scale, screen_center, perspective: true }
    }

    /// Orthographic projection from an explicit orthonormal basis `(right, up, eye_dir)`.
    #[inline]
    pub fn ortho(
        right: [f32; 3],
        up: [f32; 3],
        eye_dir: [f32; 3],
        center: [f32; 3],
        scale: f32,
        screen_center: Pos2,
    ) -> Self {
        Self { center, inv_radius: 1.0, right, up, eye_dir, cam_dist: 1.0, scale, screen_center, perspective: false }
    }

    /// Projects a world-space point into `[screen_x, screen_y, z_cam]` with depth clamped to
    /// `min_depth`, where larger `z_cam` is closer to the eye (for painter's-algorithm sorting).
    #[inline]
    pub fn project_clamped(&self, p: [f32; 3], min_depth: f32) -> [f32; 3] {
        let q = [
            (p[0] - self.center[0]) * self.inv_radius,
            (p[1] - self.center[1]) * self.inv_radius,
            (p[2] - self.center[2]) * self.inv_radius,
        ];
        let cx = q[0] * self.right[0] + q[1] * self.right[1] + q[2] * self.right[2];
        let cy = q[0] * self.up[0] + q[1] * self.up[1] + q[2] * self.up[2];
        let cz = q[0] * self.eye_dir[0] + q[1] * self.eye_dir[1] + q[2] * self.eye_dir[2];
        let s = if self.perspective {
            let depth = (self.cam_dist - cz).max(min_depth);
            self.scale * (self.cam_dist / depth)
        } else {
            self.scale
        };
        [self.screen_center.x + cx * s, self.screen_center.y - cy * s, cz]
    }

    /// Projects a world-space point into viewport coordinates, returning `None` when perspective
    /// depth falls at or behind `min_depth`.
    #[inline]
    pub fn project_checked(&self, p: [f32; 3], min_depth: f32) -> Option<Pos2> {
        let q = [
            (p[0] - self.center[0]) * self.inv_radius,
            (p[1] - self.center[1]) * self.inv_radius,
            (p[2] - self.center[2]) * self.inv_radius,
        ];
        let cx = q[0] * self.right[0] + q[1] * self.right[1] + q[2] * self.right[2];
        let cy = q[0] * self.up[0] + q[1] * self.up[1] + q[2] * self.up[2];
        let s = if self.perspective {
            let cz = q[0] * self.eye_dir[0] + q[1] * self.eye_dir[1] + q[2] * self.eye_dir[2];
            let depth = self.cam_dist - cz;
            if depth <= min_depth {
                return None;
            }
            self.scale * (self.cam_dist / depth)
        } else {
            self.scale
        };
        Some(Pos2::new(self.screen_center.x + cx * s, self.screen_center.y - cy * s))
    }

    /// Projects a world-space direction vector onto the screen plane (Y pointing down).
    #[inline]
    pub fn project_dir(&self, v: [f32; 3]) -> Vec2 {
        let rx = v[0] * self.right[0] + v[1] * self.right[1] + v[2] * self.right[2];
        let uy = v[0] * self.up[0] + v[1] * self.up[1] + v[2] * self.up[2];
        Vec2::new(rx, -uy)
    }
}

/// (background, text, outline) colors of the theme (pure neutral greys, zero blue tint).
pub fn theme(dark: bool) -> (Color32, Color32, Color32) {
    let text = if dark { Color32::from_gray(220) } else { Color32::from_gray(38) };
    (super::theme::canvas_fill(dark), text, super::theme::border_default(dark))
}

pub fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let f = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgba_unmultiplied(f(a.r(), b.r()), f(a.g(), b.g()), f(a.b(), b.b()), f(a.a(), b.a()))
}

/// Rotation of a vector by +90°.
pub fn rot(v: Vec2) -> Vec2 {
    Vec2::new(-v.y, v.x)
}

/// Distance of `p` from the segment `a`–`b`.
pub fn seg_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_sq();
    let t = if l2 > 0.0 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (a + ab * t).distance(p)
}

/// Distance of `p` from a polyline.
pub fn poly_dist(p: Pos2, pts: &[Pos2]) -> f32 {
    pts.windows(2).map(|w| seg_dist(p, w[0], w[1])).fold(f32::INFINITY, f32::min)
}

/// Arc-length sampling of a polyline: position and unit tangent at distance `d` from its start.
pub fn along(pts: &[Pos2], d: f32) -> (Pos2, Vec2) {
    let mut left = d.max(0.0);
    let n = pts.len();
    for (i, w) in pts.windows(2).enumerate() {
        let l = (w[1] - w[0]).length();
        if left <= l || i + 2 >= n {
            let t = if l > 1e-6 { (left / l).clamp(0.0, 1.0) } else { 0.0 };
            return (w[0] + (w[1] - w[0]) * t, if l > 1e-6 { (w[1] - w[0]) / l } else { Vec2::X });
        }
        left -= l;
    }
    (*pts.last().unwrap_or(&Pos2::ZERO), Vec2::X)
}

pub fn poly_len(pts: &[Pos2]) -> f32 {
    pts.windows(2).map(|w| (w[1] - w[0]).length()).sum()
}

/// An arrow from `a` to `b` with a filled head.
pub fn arrow(painter: &egui::Painter, a: Pos2, b: Pos2, col: Color32, width: f32, head: f32) {
    let d = b - a;
    let l = d.length();
    if l < 1.0 {
        return;
    }
    let u = d / l;
    let h = head.min(l * 0.6);
    painter.line_segment([a, b - u * h * 0.6], Stroke::new(width, col));
    painter.add(Shape::convex_polygon(
        vec![b, b - u * h + rot(u) * h * 0.45, b - u * h - rot(u) * h * 0.45],
        col,
        Stroke::NONE,
    ));
}

/// Loop toggle of the playback bars of the result viewers (on by default). When on, playback wraps
/// to the first frame after the last one; when off it stops on the last frame.
pub fn loop_toggle(ui: &mut egui::Ui, looping: &mut bool) {
    let tip = if *looping {
        "Looping on: playback restarts after the last frame (click to stop at the last frame)"
    } else {
        "Looping off: playback stops at the last frame (click to loop)"
    };
    if ui
        .add(
            egui::Button::selectable(*looping, icons::atom(super::icons::views::LOOP))
                .min_size(Vec2::new(26.0, 24.0)),
        )
        .on_hover_text(tip)
        .clicked()
    {
        *looping = !*looping;
    }
}

/// Uniform icon button used in playback transport bars so Skip / Step / Play / Loop buttons
/// share identical dimensions and spacing across every viewer.
pub fn transport_button(
    ui: &mut egui::Ui,
    enabled: bool,
    icon: icons::Icon,
    tip: &str,
) -> egui::Response {
    ui.add_enabled(enabled, egui::Button::new(icons::atom(icon)).min_size(Vec2::new(26.0, 24.0)))
        .on_hover_text(tip)
}

/// True when Spacebar was pressed (without modifiers) to toggle playback in a result viewer,
/// ignoring presses while typing, while a widget holds keyboard focus, or while a popup is open.
pub fn playback_space_pressed(ui: &egui::Ui) -> bool {
    transport_keys_free(ui) && ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Space))
}

/// Whether player keys may act: no widget has focus, no popup or sheet is open.
fn transport_keys_free(ui: &egui::Ui) -> bool {
    let ctx = ui.ctx();
    ui.is_enabled()
        && !ctx.egui_wants_keyboard_input()
        && ctx.memory(|m| m.focused().is_none())
        && !egui::Popup::is_any_open(ctx)
        && !super::detach::blocks_shortcuts(ctx)
}

/// Frame keys of a player: Left / Right step one frame, Home / End jump to the ends. True when
/// `frame` changed (the caller then stops its playback).
pub fn transport_keys(ui: &egui::Ui, frame: &mut usize, n_frames: usize) -> bool {
    if n_frames < 2 || !transport_keys_free(ui) {
        return false;
    }
    let last = n_frames - 1;
    let key = |k| ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, k));
    let mut f = (*frame).min(last);
    if key(egui::Key::ArrowLeft) {
        f = f.saturating_sub(1);
    }
    if key(egui::Key::ArrowRight) {
        f = (f + 1).min(last);
    }
    if key(egui::Key::Home) {
        f = 0;
    }
    if key(egui::Key::End) {
        f = last;
    }
    let changed = f != *frame;
    *frame = f;
    changed
}

/// Tooltips of the transport buttons, shared by every player.
pub const TIP_FIRST: &str = "First frame (Home)";
pub const TIP_PREVIOUS: &str = "Previous frame (Left)";
pub const TIP_PLAY: &str = "Play (Space)";
pub const TIP_PAUSE: &str = "Pause (Space)";
pub const TIP_NEXT: &str = "Next frame (Right)";
pub const TIP_SCRUB: &str = "Drag to choose the frame (Left / Right, Home / End)";

/// Tooltip box at the pointer, clamped to all four edges of `rect`.
pub fn tip(painter: &egui::Painter, rect: Rect, p: Pos2, text: &str, dark: bool) {
    let (_, tc, _) = theme(dark);
    let g = painter.layout_no_wrap(text.to_string(), FontId::proportional(12.0), tc);
    let pad = 2.0;
    let size = g.size() + Vec2::splat(12.0);
    let mut r = Rect::from_min_size(p + Vec2::new(16.0, 12.0), size);
    if r.right() > rect.right() - pad {
        r = r.translate(Vec2::new(-r.width() - 28.0, 0.0));
    }
    if r.right() > rect.right() - pad {
        r = r.translate(Vec2::new((rect.right() - pad) - r.right(), 0.0));
    }
    if r.left() < rect.left() + pad {
        r = r.translate(Vec2::new((rect.left() + pad) - r.left(), 0.0));
    }
    if r.bottom() > rect.bottom() - pad {
        r = r.translate(Vec2::new(0.0, (rect.bottom() - pad) - r.bottom()));
    }
    if r.top() < rect.top() + pad {
        r = r.translate(Vec2::new(0.0, (rect.top() + pad) - r.top()));
    }
    painter.rect_filled(r, CornerRadius::same(super::theme::R_SM), super::theme::popover_fill(dark));
    painter.rect_stroke(
        r,
        CornerRadius::same(super::theme::R_SM),
        Stroke::new(1.0, super::theme::popover_stroke(dark)),
        StrokeKind::Inside,
    );
    painter.galley(r.min + Vec2::splat(6.0), g, tc);
}

/// Configuration for an interactive color-scale legend ([`legend_interactive`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorScaleCfg {
    pub cmap: wbm::render::Colormap,
    pub global_range: bool,
    pub log_scale: bool,
    pub manual: bool,
    pub min: f64,
    pub max: f64,
    pub auto_cmap: bool,
}

impl Default for ColorScaleCfg {
    fn default() -> Self {
        ColorScaleCfg {
            cmap: wbm::render::Colormap::Viridis,
            global_range: false,
            log_scale: false,
            manual: false,
            min: 0.0,
            max: 1.0,
            auto_cmap: true,
        }
    }
}

/// Paints a compact themed backdrop pill/plate used by colorbar strips and label boxes.
pub fn paint_colorbar_pill(painter: &egui::Painter, rect: Rect, dark: bool) {
    painter.rect_filled(rect, CornerRadius::same(super::theme::R_SM), super::theme::scrim_fill(dark));
    painter.rect_stroke(
        rect,
        CornerRadius::same(super::theme::R_SM),
        Stroke::new(1.0, super::theme::popover_stroke(dark)),
        StrokeKind::Inside,
    );
}

struct LegendLayout {
    hit_rect: Rect,
    title_box: Rect,
    bar_box: Rect,
}

/// Paints a vertical colorbar with a tight backdrop box around the gradient strip itself and
/// separate compact label pills for the title and min/mid/max ticks.
fn paint_legend_plate(
    painter: &egui::Painter,
    rect: Rect,
    label: &str,
    lo: f32,
    hi: f32,
    tc: Color32,
    dark: bool,
    interactive: bool,
    cm: &dyn Fn(f32) -> Color32,
) -> LegendLayout {
    let title_font = FontId::proportional(super::theme::FONT_MIN);
    let tick_font = FontId::monospace(super::theme::FONT_MIN);
    let g_title = painter.layout_no_wrap(label.to_string(), title_font, tc);
    let g_hi = painter.layout_no_wrap(fmt2(hi as f64), tick_font.clone(), tc);
    let g_mid = painter.layout_no_wrap(fmt2(0.5 * (lo as f64 + hi as f64)), tick_font.clone(), tc);
    let g_lo = painter.layout_no_wrap(fmt2(lo as f64), tick_font, tc);

    let edge_pad = 8.0;
    let bar_w = 14.0;
    let bar_pad = 3.0;
    let bar_box_w = bar_w + 2.0 * bar_pad;
    let title_px = 6.0;
    let title_py = 3.0;
    let tick_px = 4.0;
    let tick_py = 1.5;
    let gap_x = 5.0;
    let gap_y = 4.0;
    let chevron_w = if interactive { 14.0 } else { 0.0 };

    let title_w = (g_title.size().x + chevron_w + 2.0 * title_px).min((rect.width() - 12.0).max(40.0));
    let title_h = g_title.size().y.max(13.0) + 2.0 * title_py;
    let max_bar_h = (rect.height() - 2.0 * edge_pad - title_h - gap_y - 2.0 * bar_pad).max(36.0);
    let bar_h = 160.0_f32.min(max_bar_h);
    let bar_box_h = bar_h + 2.0 * bar_pad;
    let total_h = title_h + gap_y + bar_box_h;

    let right_x = rect.right() - edge_pad;
    let top_y = (rect.top() + edge_pad).min((rect.bottom() - 4.0 - total_h).max(rect.top() + 4.0));

    // Separate compact background box for the title (+ dropdown chevron when interactive)
    let title_left = (right_x - title_w).max(rect.left() + 4.0);
    let title_box = Rect::from_min_size(Pos2::new(title_left, top_y), Vec2::new(title_w, title_h));
    paint_colorbar_pill(painter, title_box, dark);
    let title_clip = Rect::from_min_max(
        Pos2::new(title_box.left() + title_px, title_box.top()),
        Pos2::new((title_box.right() - title_px - chevron_w).max(title_box.left() + title_px), title_box.bottom()),
    );
    painter.with_clip_rect(title_clip).galley(
        Pos2::new(title_clip.left(), title_box.center().y - 0.5 * g_title.size().y),
        g_title,
        tc,
    );
    if interactive {
        let chev = Rect::from_center_size(
            Pos2::new(title_box.right() - title_px - 5.0, title_box.center().y),
            Vec2::splat(11.0),
        );
        icons::paint(painter, chev, ui::CHEVRON_DOWN, tc.gamma_multiply(0.85));
    }

    // Tight background box ONLY around the gradient bar strip
    let bar_box_left = (right_x - bar_box_w).max(rect.left() + 4.0);
    let bar_box =
        Rect::from_min_size(Pos2::new(bar_box_left, title_box.bottom() + gap_y), Vec2::new(bar_box_w, bar_box_h));
    paint_colorbar_pill(painter, bar_box, dark);
    let bar = bar_box.shrink(bar_pad);
    let n = 40;
    for i in 0..n {
        let t0 = i as f32 / n as f32;
        let y1 = bar.bottom() - t0 * bar_h;
        let y0 = bar.bottom() - (i + 1) as f32 / n as f32 * bar_h;
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1)),
            0.0,
            cm(lo + (t0 + 0.5 / n as f32) * (hi - lo)),
        );
    }
    painter.rect_stroke(bar, 0.0, Stroke::new(1.0, super::theme::border_strong(dark)), StrokeKind::Outside);

    // Separate compact background pills for the min/mid/max tick labels to the left of the bar box
    let tick_right = bar_box.left() - gap_x;
    let mut hit_rect = title_box.union(bar_box);
    let mut draw_tick = |pill_top: f32, g: std::sync::Arc<egui::Galley>| {
        let pw = g.size().x + 2.0 * tick_px;
        let ph = g.size().y + 2.0 * tick_py;
        let left = (tick_right - pw).max(rect.left() + 4.0);
        if left + pw > bar_box.left() - 1.0 {
            return;
        }
        let pill = Rect::from_min_size(Pos2::new(left, pill_top), Vec2::new(pw, ph));
        paint_colorbar_pill(painter, pill, dark);
        painter.galley(Pos2::new(pill.left() + tick_px, pill.center().y - 0.5 * g.size().y), g, tc);
        hit_rect = hit_rect.union(pill);
    };
    let hi_h = g_hi.size().y + 2.0 * tick_py;
    let mid_h = g_mid.size().y + 2.0 * tick_py;
    let lo_h = g_lo.size().y + 2.0 * tick_py;
    draw_tick(bar.top(), g_hi);
    if bar_h >= hi_h + mid_h + lo_h + 6.0 {
        draw_tick(bar.center().y - 0.5 * mid_h, g_mid);
    }
    draw_tick(bar.bottom() - lo_h, g_lo);

    LegendLayout { hit_rect, title_box, bar_box }
}

/// Vertical color bar at the right edge of `rect` with a tight bar frame and separate label pills.
pub fn legend(
    painter: &egui::Painter,
    rect: Rect,
    label: &str,
    lo: f32,
    hi: f32,
    tc: Color32,
    cm: &dyn Fn(f32) -> Color32,
) {
    let dark = super::theme::relative_luminance(tc) > 0.35;
    paint_legend_plate(painter, rect, label, lo, hi, tc, dark, false, cm);
}

/// Interactive color-scale legend. Clicking the colorbar opens a compact popover for selecting
/// colormap (`Auto` / `Diverging` / `Viridis` / `Turbo` / `Phase`), range mode (`Auto` / `Global` /
/// `Manual` `[min, max]`), and `Linear` / `Log` scaling. Returns `true` when `cfg` changed.
pub fn legend_interactive(
    ui: &mut egui::Ui,
    painter: &egui::Painter,
    rect: egui::Rect,
    id: egui::Id,
    title: &str,
    lo: f32,
    hi: f32,
    cfg: &mut ColorScaleCfg,
    color_fn: &dyn Fn(f32) -> Color32,
) -> bool {
    let dark = ui.visuals().dark_mode;
    let (_, tc, _) = theme(dark);
    let lay = paint_legend_plate(painter, rect, title, lo, hi, tc, dark, true, color_fn);
    let resp = ui
        .interact(lay.hit_rect, id, egui::Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text("Click to configure colormap, range and scale");

    let popup = egui::Popup::from_toggle_button_response(&resp)
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .align(egui::RectAlign::LEFT_START);
    let open = popup.is_open();
    if resp.hovered() || open {
        let hi_stroke = Stroke::new(1.5, super::theme::accent(dark));
        painter.rect_stroke(lay.title_box, CornerRadius::same(super::theme::R_SM), hi_stroke, StrokeKind::Inside);
        painter.rect_stroke(lay.bar_box, CornerRadius::same(super::theme::R_SM), hi_stroke, StrokeKind::Inside);
    }

    let before = *cfg;
    popup.show(|ui| {
        ui.set_min_width(210.0);
        ui.label(egui::RichText::new("Color scale").strong());
        ui.separator();

        ui.horizontal(|ui| {
            ui.label("Colormap:");
            scale_cmap_combo(ui, id.with("cmap"), None, "Auto", cfg);
        });

        ui.add_space(super::theme::SP_XS);
        ui.horizontal(|ui| {
            ui.label("Range:");
            if ui
                .selectable_label(!cfg.manual && !cfg.global_range, "Auto")
                .on_hover_text("Fit to current frame")
                .clicked()
            {
                cfg.manual = false;
                cfg.global_range = false;
            }
            if ui
                .selectable_label(!cfg.manual && cfg.global_range, "Global")
                .on_hover_text("Fit across all frames")
                .clicked()
            {
                cfg.manual = false;
                cfg.global_range = true;
            }
            if ui.selectable_label(cfg.manual, "Manual").on_hover_text("Set explicit minimum and maximum").clicked() {
                if !cfg.manual && !(cfg.min < cfg.max && cfg.min.is_finite() && cfg.max.is_finite()) {
                    let (a, b) = (lo as f64, hi as f64);
                    if a < b && a.is_finite() && b.is_finite() {
                        cfg.min = a;
                        cfg.max = b;
                    } else {
                        cfg.min = 0.0;
                        cfg.max = 1.0;
                    }
                }
                cfg.manual = true;
            }
        });

        if cfg.manual {
            let span = (cfg.max - cfg.min).abs().max(1e-6);
            let min_allowed = if cfg.log_scale { 1e-30 } else { f64::NEG_INFINITY };
            super::numfield::bounded_range_pair(
                ui,
                &mut cfg.min,
                &mut cfg.max,
                min_allowed,
                f64::INFINITY,
                span * 0.01,
            );
        }

        ui.add_space(super::theme::SP_XS);
        ui.horizontal(|ui| {
            ui.label("Scale:");
            ui.selectable_value(&mut cfg.log_scale, false, "Linear");
            ui.selectable_value(&mut cfg.log_scale, true, "Log")
                .on_hover_text("Logarithmic color mapping (positive magnitudes)");
        });
    });

    *cfg != before
}

/// Complex amplitude as "magnitude ∠ phase°".
pub fn phasor_text(z: [f32; 2], unit: &str) -> String {
    let m = (z[0] * z[0] + z[1] * z[1]).sqrt() as f64;
    let ph = (z[1] as f64).atan2(z[0] as f64).to_degrees();
    format!("{} {unit} ∠ {}°", fmt2(m), fmt2(ph))
}

// ------------------------------------------------------------------------ number formatting
//
// One policy for every number a results viewer shows (tooltips, overlays, legends, colour-bar
// ticks, table cells, plot read-outs):
//  * [`fmt2`]: at most two decimal digits, trailing zeros trimmed, scientific notation with a
//    two-digit fraction below 0.01 and from 1e5. Rounding is only ever done by this function: callers
//    pass the raw value (no pre-rounding, no significant-digit rounding), so a value reads the same in
//    every viewer.
//  * [`fmt_unit`]: value and unit; times (`"s"`) go through [`fmt_time`].
//  * [`fmt_time`]: seconds from 1 s, otherwise ms / µs / ns (0.0125 s reads 12.5 ms).
//  * [`fmt_deg`], [`fmt_pct`]: angle in degrees, percentage (the argument is already in percent).
//  * [`fmt_tick`]: plot axis ticks: [`fmt2`], but with as many decimals as a grid step finer than 0.01 needs.
//  * counts are plain integers (`to_string`).
// Input fields keep their precision (`omp::model::fmt_num`): they are not results.

// A number for tooltips, legends and on-screen labels: at most two decimal digits (0.5, 0.03,
// 1.23, 1234.57); scientific notation with a two-digit fraction below 0.01 and from 1e5
// (3.4e-3, 1.23e5), so small values do not show as 0. NaN shows as "–", infinities as "∞" / "-∞".
// Shared with the web front end (`omp_ui::num`).
pub use omp_ui::num::fmt2;

/// "1.50" -> "1.5", "2.00" -> "2", "-0.00" -> "0".
fn trim_zeros(s: &str) -> String {
    let t = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.') } else { s };
    if t == "-0" { "0".into() } else { t.to_string() }
}

/// A duration with its unit: seconds from 1 s, else ms, µs or ns (12.5 ms, 3.4 µs); 0 is "0 s".
pub fn fmt_time(t: f64) -> String {
    if !t.is_finite() {
        return format!("{} s", fmt2(t));
    }
    let a = t.abs();
    if a == 0.0 || a >= 1.0 || a < 1e-9 {
        format!("{} s", fmt2(t))
    } else if a >= 1e-3 {
        format!("{} ms", fmt2(t * 1e3))
    } else if a >= 1e-6 {
        format!("{} µs", fmt2(t * 1e6))
    } else {
        format!("{} ns", fmt2(t * 1e9))
    }
}

/// Fixed-unit, fixed-decimal, fixed-width time formatter anchored to a timeline span `[t_start, t_end]`.
///
/// Prevents unit switches (`0 s` → `12.5 ms` → `1 s`), disappearing trailing decimals, and width
/// jitter during animation playback so scrubbers and neighboring controls stay completely stationary.
#[derive(Clone, Copy, Debug)]
pub struct TimeFormat {
    scale: f64,
    unit: &'static str,
    decimals: usize,
    val_width: usize,
    sci: bool,
}

impl TimeFormat {
    /// Builds a timeline-anchored formatter covering `[t_start, t_end]` over `n_frames` frames.
    pub fn for_span(t_start: f64, t_end: f64, n_frames: usize) -> Self {
        let max_abs = [t_start, t_end]
            .into_iter()
            .filter(|x| x.is_finite())
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        if max_abs == 0.0 || !max_abs.is_finite() {
            return Self { scale: 1.0, unit: "s", decimals: 2, val_width: 4, sci: false };
        }
        let has_neg = (t_start.is_finite() && t_start < 0.0) || (t_end.is_finite() && t_end < 0.0);
        if max_abs >= 1e5 || max_abs < 1e-9 {
            return Self {
                scale: 1.0,
                unit: "s",
                decimals: 2,
                val_width: if has_neg { 10 } else { 9 },
                sci: true,
            };
        }
        let (scale, unit) = if max_abs >= 1.0 {
            (1.0, "s")
        } else if max_abs >= 1e-3 {
            (1e3, "ms")
        } else if max_abs >= 1e-6 {
            (1e6, "µs")
        } else {
            (1e9, "ns")
        };
        let max_scaled = max_abs * scale;
        let step_scaled = if n_frames > 1 && t_start.is_finite() && t_end.is_finite() {
            ((t_end - t_start).abs() / (n_frames - 1) as f64) * scale
        } else {
            0.0
        };
        let step_dec = if step_scaled > 0.0 && step_scaled.is_finite() {
            (-step_scaled.log10()).ceil().clamp(0.0, 4.0) as usize
        } else {
            2
        };
        let min_dec = if max_scaled >= 100.0 { 1 } else { 2 };
        let max_dec = if max_scaled >= 1000.0 {
            2
        } else if max_scaled >= 100.0 {
            3
        } else {
            4
        };
        let decimals = step_dec.clamp(min_dec, max_dec);
        let sample = format!("{max_scaled:.decimals$}");
        let int_digits = sample.split('.').next().map_or(1, str::len);
        let val_width = int_digits + if decimals > 0 { 1 + decimals } else { 0 } + usize::from(has_neg);
        Self { scale, unit, decimals, val_width, sci: false }
    }

    /// Convenience constructor for timelines starting at `0` and ending at `total_s`.
    pub fn for_total(total_s: f64, n_frames: usize) -> Self {
        Self::for_span(0.0, total_s, n_frames)
    }

    /// Formats `t` in the anchored unit without appending the unit suffix, padded to constant width.
    pub fn fmt_val(&self, t: f64) -> String {
        if !t.is_finite() {
            let s = fmt2(t);
            return format!("{s:>w$}", w = self.val_width);
        }
        if self.sci {
            let v = if t == 0.0 { 0.0 } else { t };
            let s = format!("{v:.2e}");
            return format!("{s:>w$}", w = self.val_width);
        }
        let raw = t * self.scale;
        let eps = 0.5 * 10f64.powi(-(self.decimals as i32));
        let v = if raw.abs() < eps { 0.0 } else { raw };
        format!("{v:>w$.d$}", w = self.val_width, d = self.decimals)
    }

    /// Formats `t` with the anchored unit (`" 0.05 s"`), constant character width across the timeline.
    pub fn fmt_with_unit(&self, t: f64) -> String {
        format!("{} {}", self.fmt_val(t), self.unit)
    }

    /// Formats a timeline progress readout (`" 0.05 / 1.50 s"`), constant width across all frames.
    pub fn fmt_progress(&self, t: f64, total: f64) -> String {
        format!("{} / {} {}", self.fmt_val(t), self.fmt_val(total), self.unit)
    }

    /// Worst-case sample string for measuring a fixed-width monospace slot for [`fmt_with_unit`].
    pub fn sample_value(&self, total: f64) -> String {
        let zeros = "0".repeat(self.val_width);
        let tot = self.fmt_val(total);
        let max_tot = if tot.len() > self.val_width { tot } else { zeros };
        format!("{max_tot} {}", self.unit)
    }

    /// Worst-case sample string for measuring a fixed-width monospace slot for [`fmt_progress`].
    pub fn sample_progress(&self, total: f64) -> String {
        let zeros = "0".repeat(self.val_width);
        let tot = self.fmt_val(total);
        let max_tot = if tot.len() > self.val_width { tot } else { zeros.clone() };
        format!("{zeros} / {max_tot} {}", self.unit)
    }
}

/// Request a one-frame reset of pan/zoom bounds across `viewkit::trace_plots_by` and `Cam`-based viewers.
pub fn request_reset_views(ctx: &egui::Context) {
    ctx.data_mut(|m| m.insert_temp(egui::Id::unique("omp_reset_views_flag"), true));
}

/// Read whether a one-frame "Reset views" pulse is active this frame.
pub fn reset_views_active(ctx: &egui::Context) -> bool {
    ctx.data(|m| m.get_temp::<bool>(egui::Id::unique("omp_reset_views_flag")).unwrap_or(false))
}

/// Clear the one-frame "Reset views" pulse at the end of `ResultsView::show`.
pub fn clear_reset_views(ctx: &egui::Context) {
    ctx.data_mut(|m| m.remove_temp::<bool>(egui::Id::unique("omp_reset_views_flag")));
}

/// Formats a 1-based frame counter with fixed width (`"  1 / 120"` .. `"120 / 120"`).
pub fn fmt_frame_progress(frame: usize, n_frames: usize) -> String {
    let w = n_frames.max(1).to_string().len();
    let cur = if n_frames == 0 { 0 } else { (frame + 1).min(n_frames) };
    format!("{cur:>w$} / {n_frames:>w$}")
}

/// Formats a live playback KPI value with fixed decimals so digits do not flicker in length
/// (`12.00`, `12.30`, `12.34`) and sub-tolerance numerical noise around zero snaps cleanly to `0.00`.
pub fn fmt_live(v: f64, scale_hint: f64) -> String {
    if v.is_nan() {
        return "–".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "∞".into() } else { "-∞".into() };
    }
    let has_hint = scale_hint.is_finite() && scale_hint > 0.0;
    let scale = if has_hint { scale_hint.abs() } else { v.abs() };
    let v = if scale > 0.0 && v.abs() < scale * 1e-6 { 0.0 } else { v };
    let a = v.abs();
    if a == 0.0 {
        let dec = if scale >= 1000.0 {
            1
        } else if has_hint && scale < 1.0 {
            (2 - scale.log10().floor() as i32).clamp(1, 4) as usize
        } else {
            2
        };
        return format!("{:.dec$}", 0.0);
    }
    if a >= 1e5 || (has_hint && scale < 1e-2) || (!has_hint && a < 1e-2) {
        return format!("{v:.2e}");
    }
    let dec = if scale >= 1000.0 || a >= 1000.0 {
        1
    } else if has_hint && scale < 1.0 {
        (2 - scale.log10().floor() as i32).clamp(1, 4) as usize
    } else {
        2
    };
    let eps = 0.5 * 10f64.powi(-(dec as i32));
    let v = if v.abs() < eps { 0.0 } else { v };
    format!("{v:.dec$}")
}

/// Fixed-width, fixed-decimal formatter for live sensor and telemetry readouts so digits, signs,
/// and decimal points stay aligned without jittering or flipping to scientific notation per frame.
#[derive(Clone, Copy, Debug)]
pub struct LiveNumFormat {
    decimals: usize,
    width: usize,
    sci: bool,
    zero_eps: f64,
}

impl LiveNumFormat {
    /// Builds a formatter anchored to the expected or full-run peak magnitude `peak_abs`.
    pub fn for_scale(peak_abs: f64, signed: bool) -> Self {
        let scale = if peak_abs.is_finite() && peak_abs > 0.0 { peak_abs.abs() } else { 1.0 };
        if scale >= 1e5 || scale < 1e-3 {
            Self {
                decimals: 2,
                width: if signed { 10 } else { 9 },
                sci: true,
                zero_eps: scale * 1e-6,
            }
        } else {
            let decimals = if scale >= 1000.0 {
                1
            } else if scale >= 1.0 {
                2
            } else if scale >= 0.01 {
                3
            } else {
                4
            };
            let int_digits = if scale >= 1.0 { (scale.log10().floor() as usize) + 1 } else { 1 };
            let width = usize::from(signed) + int_digits + 1 + decimals;
            let zero_eps = (0.5 * 10f64.powi(-(decimals as i32))).max(scale * 1e-6);
            Self { decimals, width, sci: false, zero_eps }
        }
    }

    /// Formats `v` padded to constant width with fixed decimals (or scientific notation for extreme scales).
    pub fn fmt(&self, v: f64) -> String {
        if v.is_nan() {
            return format!("{:>w$}", "–", w = self.width);
        }
        if v.is_infinite() {
            let s = if v > 0.0 { "∞" } else { "-∞" };
            return format!("{s:>w$}", w = self.width);
        }
        let v = if v.abs() < self.zero_eps { 0.0 } else { v };
        if self.sci {
            let s = format!("{v:.d$e}", d = self.decimals);
            format!("{s:>w$}", w = self.width)
        } else {
            format!("{v:>w$.d$}", w = self.width, d = self.decimals)
        }
    }

    /// Formats `v` followed by `unit` (or bare `v` when `unit` is empty).
    pub fn fmt_with_unit(&self, v: f64, unit: &str) -> String {
        if unit.is_empty() {
            self.fmt(v)
        } else {
            format!("{} {unit}", self.fmt(v))
        }
    }
}

/// Paints `text` in a fixed-width monospace slot measured from `sample_max`, preventing controls to
/// the right from ever shifting horizontally during playback.
pub fn fixed_mono_label(
    ui: &mut egui::Ui,
    text: &str,
    sample_max: &str,
    size: f32,
    color: Color32,
) -> egui::Response {
    let font = FontId::monospace(size);
    let sample_g = ui.painter().layout_no_wrap(sample_max.to_string(), font.clone(), color);
    let g = ui.painter().layout_no_wrap(text.to_string(), font, color);
    let w = sample_g.size().x.max(g.size().x).ceil();
    let h = sample_g.size().y.max(g.size().y).max(ui.spacing().interact_size.y);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::hover());
    let pos = Pos2::new((rect.right() - g.size().x).max(rect.left()), rect.center().y - g.size().y * 0.5);
    ui.painter().galley(pos, g, color);
    resp
}

/// A value with its unit ("12.5 V"); no unit for dimensionless values ("" or "-"), "s" goes through
/// [`fmt_time`], degrees and percent attach as in [`fmt_deg`] / [`fmt_pct`].
pub fn fmt_unit(v: f64, unit: &str) -> String {
    match unit.trim() {
        "" | "-" => fmt2(v),
        "s" => fmt_time(v),
        "°" | "deg" => fmt_deg(v),
        "%" => fmt_pct(v),
        u => format!("{} {u}", fmt2(v)),
    }
}

/// An angle in degrees.
pub fn fmt_deg(a: f64) -> String {
    format!("{}°", fmt2(a))
}

/// A percentage (`p` already in percent).
pub fn fmt_pct(p: f64) -> String {
    format!("{} %", fmt2(p))
}

/// A length with its unit: metres from 1 m, else mm, µm or nm (12.5 mm); 0 is "0 m".
pub fn fmt_length(m: f64) -> String {
    if !m.is_finite() {
        return format!("{} m", fmt2(m));
    }
    let a = m.abs();
    if a == 0.0 || a >= 1.0 || a < 1e-9 {
        format!("{} m", fmt2(m))
    } else if a >= 1e-3 {
        format!("{} mm", fmt2(m * 1e3))
    } else if a >= 1e-6 {
        format!("{} µm", fmt2(m * 1e6))
    } else {
        format!("{} nm", fmt2(m * 1e9))
    }
}

/// A "nice" length (1, 2 or 5 times a power of ten) not above `v`, for scale bars.
pub fn nice_length(v: f64) -> f64 {
    if !(v > 0.0) || !v.is_finite() {
        return 1.0;
    }
    let p = 10f64.powf(v.log10().floor());
    let m = v / p;
    p * if m >= 5.0 {
        5.0
    } else if m >= 2.0 {
        2.0
    } else {
        1.0
    }
}

/// Label of a plot axis tick at `v` on a grid of spacing `step`, with as many decimals as the step
/// needs so that neighboring ticks always differ; compact scientific notation for small signals (no
/// `0.000000125`) and from 1e5.
pub fn fmt_tick(v: f64, step: f64) -> String {
    if !(step > 0.0) || !step.is_finite() || !v.is_finite() || v == 0.0 {
        return fmt2(v);
    }
    if v.abs() < step * 1e-6 {
        return "0".into();
    }
    let small = v.abs() < 0.01 && step < 0.01;
    if small || v.abs() >= 1e5 {
        let lo = if small { 2.0 } else { 0.0 };
        let digits = (v.abs().log10().floor() - step.log10().floor()).clamp(lo, 9.0) as usize;
        let s = format!("{v:.digits$e}");
        return match s.split_once('e') {
            Some((m, e)) => format!("{}e{e}", trim_zeros(m)),
            None => s,
        };
    }
    // the fewest decimals that write the step itself exactly (0.25 needs two, 0.5 one)
    let dec = (0..15)
        .find(|&d| {
            let scaled = step * 10f64.powi(d);
            scaled >= 0.5 && (scaled - scaled.round()).abs() < 1e-6 * scaled
        })
        .unwrap_or(15) as usize;
    trim_zeros(&format!("{v:.dec$}"))
}

/// Label of a tick of a logarithmic axis holding log10 of the values: "1e-3" on a decade, else the value.
pub fn log_tick(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 { format!("1e{}", v.round() as i32) } else { fmt2(10f64.powf(v)) }
}

/// What the field viewers (fields, CFD, ...) let the user switch: the primary field (the colored
/// boundary surfaces or mesh) and how opaque the slices drawn over it are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldVis {
    /// draw the primary field; off leaves slices, particles and outlines unobstructed
    pub primary: bool,
    /// opacity of the slices, 0.05 (almost clear) to 1 (opaque)
    pub slice_alpha: f32,
}

impl Default for FieldVis {
    fn default() -> Self {
        FieldVis { primary: true, slice_alpha: 1.0 }
    }
}

impl FieldVis {
    /// Check box "primary field" and, when `slices`, the slider "slice opacity".
    pub fn controls(&mut self, ui: &mut egui::Ui, primary_label: &str, slices: bool) {
        ui.checkbox(&mut self.primary, primary_label)
            .on_hover_text("Hide the primary field to see slices and particles more easily");
        if slices {
            ui.add(egui::Slider::new(&mut self.slice_alpha, 0.05..=1.0).text("slice opacity").max_decimals(2))
                .on_hover_text("Transparency of the slices: lower values show what lies behind them");
        }
    }

    /// `c` with the slice opacity applied (colors that are not drawn stay as they are).
    pub fn slice_color(&self, c: Color32) -> Color32 {
        if self.slice_alpha >= 0.999 || c.a() == 0 {
            return c;
        }
        let [r, g, b, a] = c.to_srgba_unmultiplied();
        Color32::from_rgba_unmultiplied(r, g, b, (a as f32 * self.slice_alpha).round().max(1.0) as u8)
    }
}

/// Largest value of a list that is not NaN (0 for an empty list).
pub fn max_abs(it: impl Iterator<Item = f32>) -> f32 {
    it.filter(|x| x.is_finite()).fold(0.0, |m, x| m.max(x.abs()))
}

/// Value of the curve `pts` (x ascending) at `x`, linearly interpolated; None outside the curve.
fn sample(pts: &[[f64; 2]], x: f64) -> Option<f64> {
    let (first, last) = (pts.first()?, pts.last()?);
    if pts.len() == 1 || !x.is_finite() {
        return None;
    }
    if pts.windows(2).all(|w| w[0][0] <= w[1][0]) {
        if x < first[0] || x > last[0] {
            return None;
        }
        let i = pts.partition_point(|p| p[0] <= x);
        let y = if i == 0 {
            first[1]
        } else if i >= pts.len() {
            last[1]
        } else {
            let (a, b) = (pts[i - 1], pts[i]);
            let t = if b[0] > a[0] { (x - a[0]) / (b[0] - a[0]) } else { 0.0 };
            a[1] + (b[1] - a[1]) * t
        };
        return y.is_finite().then_some(y);
    }
    // not sorted (swept curves): the nearest sample
    pts.iter()
        .min_by(|a, b| (a[0] - x).abs().partial_cmp(&(b[0] - x).abs()).unwrap_or(std::cmp::Ordering::Equal))
        .map(|p| p[1])
        .filter(|y| y.is_finite())
}

/// A plot without the default crosshair and coordinate read-out (replaced by [`Hover`]).
pub fn quiet(plot: Plot<'_>) -> Plot<'_> {
    plot.show_crosshair(false).show_x(false).show_y(false).cursor_color(Color32::TRANSPARENT)
}

/// The plot every result view uses: [`quiet`] plus one consistent set of interactions. Left-dragging
/// pans, right-dragging zooms to a box, dragging along an axis scales that axis (keeping zero in
/// view), and double-clicking resets. Scrolling (mouse wheel or trackpad scroll/pinch) NEVER pans or
/// zooms a plot so scrolling through dedicated results viewers never alters plot axis scales.
/// Names the legend only through [`with_legend`] and the axis units through [`axis_chips`].
///
/// Give a `salt` that contains the displayed units (`(name, x.shown, y.shown)`): the plot then starts
/// fresh (auto bounds) when the unit changes instead of keeping bounds of the old unit.
///
/// Why plots used to creep sideways: the pointer line of [`Hover`] used to be a plot item, and plot
/// items feed the automatic bounds (plus a 5 % margin). With the pointer in the margin the line lay
/// outside the data, the bounds grew to include it, the margin grew again, the line moved on … so the
/// x axis scrolled for as long as the pointer stayed near the left / right edge. Overlays that only
/// mark a position (pointer line, "now" cursor) must be painted ([`Hover::paint`], [`now_line`]),
/// never added as `VLine`s inside the plot closure.
pub fn plot<'a>(salt: impl egui::AsIdSalt) -> Plot<'a> {
    // every mark of the 1-2-5 spacer is labelled (an axis formatter or spacer set later replaces these);
    // the empty x axis label keeps a strip below the ticks for the unit chips of [`axis_chips`]
    let x = AxisHints::new_x()
        .label(" ")
        .label_spacing(egui::Rangef::new(36.0, 37.0))
        .formatter(|m, _| fmt_tick(m.value, m.step_size));
    let y = AxisHints::new_y()
        .label_spacing(egui::Rangef::new(14.0, 15.0))
        .formatter(|m, _| fmt_tick(m.value, m.step_size));
    calm(quiet(Plot::new(salt)))
        // weak grid, the same in both themes
        .grid_color(Color32::from_rgba_unmultiplied(128, 128, 128, 40))
        .grid_spacing(egui::Rangef::new(GRID_MIN_PX, GRID_MIN_PX + 1.0))
        .custom_x_axes(vec![x])
        .custom_y_axes(vec![y])
        .x_grid_spacer(|input| tick_marks(input, 64.0))
        .y_grid_spacer(|input| tick_marks(input, 32.0))
}

/// Grid spacing given to egui_plot, which scales [`GridInput::base_step_size`] with it.
const GRID_MIN_PX: f32 = 12.0;

/// The smallest of 1, 2, 5 times a power of ten that is not below `raw` (> 0).
fn nice_step_above(raw: f64) -> f64 {
    let p = 10f64.powf(raw.log10().floor());
    let m = raw / p;
    p * [1.0, 2.0, 5.0].into_iter().find(|&n| m <= n * (1.0 + 1e-9)).unwrap_or(10.0)
}

/// Multiples of `step` within `lo..=hi`, as the first and last factor.
fn multiples(lo: f64, hi: f64, step: f64) -> (i64, i64) {
    ((lo / step - 1e-6).ceil() as i64, (hi / step + 1e-6).floor() as i64)
}

/// Tick step of an axis showing `lo..hi` with room for `intervals` (2 to 6) label spacings: 1, 2 or 5
/// times a power of ten that gives 3 to 7 ticks. None for an empty or non-finite range.
fn tick_step(lo: f64, hi: f64, intervals: usize) -> Option<f64> {
    let range = hi - lo;
    if !(range > 0.0 && range.is_finite()) || range < 1e-12 * lo.abs().max(hi.abs()) {
        return None;
    }
    let mut step = nice_step_above(range / intervals.clamp(2, 6) as f64);
    for _ in 0..3 {
        let (a, b) = multiples(lo, hi, step);
        if b - a >= 2 {
            break;
        }
        step = nice_step_above(step * 0.39);
    }
    Some(step)
}

/// Grid marks of a linear axis whose labels want `label_px` of room each. All marks have the same
/// step size, so all are labelled with the same strength.
fn tick_marks(input: GridInput, label_px: f64) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    let px = (hi - lo) / input.base_step_size * f64::from(GRID_MIN_PX);
    let intervals = if px.is_finite() { (px / label_px).clamp(2.0, 6.0) as usize } else { 2 };
    let Some(step) = tick_step(lo, hi, intervals) else { return vec![] };
    let (a, b) = multiples(lo, hi, step);
    (a..=b).map(|k| GridMark { value: k as f64 * step, step_size: step }).collect()
}

/// Only the interaction settings of [`plot`] (no scroll panning, no scroll/pinch axis zooming, no
/// built-in axis-drag zoom; left-drag pan, right-drag box zoom, and double-click reset remain on)
/// for plots that keep the default crosshair read-out (audio waveform / spectrum).
pub fn calm(plot: Plot<'_>) -> Plot<'_> {
    plot.allow_scroll(false).allow_zoom(false).allow_axis_zoom_drag(false)
}

/// Marker line at plot x `x` (the "now" cursor of the animations). Painted over the plot after `show`
/// so it never takes part in the automatic bounds; call with `resp.transform`.
pub fn now_line(ui: &egui::Ui, tr: &PlotTransform, x: f64, color: Color32) {
    let frame = *tr.frame();
    let px = tr.position_from_point_x(x);
    if px.is_finite() && px >= frame.left() && px <= frame.right() {
        let legacy_yellow = Color32::from_rgba_unmultiplied(255, 210, 60, 120);
        let col = if color == legacy_yellow {
            super::theme::cursor_now(ui.visuals().dark_mode)
        } else {
            super::theme::adapt_for_theme(color, ui.visuals().dark_mode)
        };
        ui.painter_at(frame)
            .line_segment([Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())], Stroke::new(1.5, col));
    }
}

/// [`now_line`] using the theme-aware cursor color ([`super::theme::cursor_now`]).
pub fn now_line_themed(ui: &egui::Ui, tr: &PlotTransform, x: f64) {
    now_line(ui, tr, x, super::theme::cursor_now(ui.visuals().dark_mode));
}

fn prefs_id() -> egui::Id {
    egui::Id::unique("omp_plot_prefs")
}

/// Whether plots show their legend (one switch for the whole session; default on).
pub fn legend_on(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<(bool, HashMap<String, String>)>(prefs_id())).map(|p| p.0).unwrap_or(true)
}

fn edit_prefs(ctx: &egui::Context, f: impl FnOnce(&mut (bool, HashMap<String, String>))) {
    let mut p =
        ctx.data(|d| d.get_temp::<(bool, HashMap<String, String>)>(prefs_id())).unwrap_or((true, HashMap::new()));
    f(&mut p);
    ctx.data_mut(|d| d.insert_temp(prefs_id(), p));
}

pub fn set_legend_on(ctx: &egui::Context, on: bool) {
    edit_prefs(ctx, |p| p.0 = on);
}

/// What the last frame of a plot showed, to place its legend: named curves, how many of their
/// samples lie near each corner (in the order of [`LEGEND_CORNERS`]), the keys and the plot size.
#[derive(Clone, Debug, Default, PartialEq)]
struct LegendData {
    curves: u32,
    near: [u32; 4],
    keys: Vec<LegendKey>,
    /// width and height of the plot area [pt], the height including the rows of keys below it
    size: [f32; 2],
    /// rows of keys below the plot (0: legend box inside it)
    rows: usize,
}

/// Line-dash swatch category displayed in plot legends and custom curve key strips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DashKind {
    #[default]
    Solid,
    Dashed,
    Dotted,
}

/// Maps an `egui_plot::LineStyle` to its compact legend swatch representation.
pub fn dash_kind_from_line_style(style: LineStyle) -> DashKind {
    match style {
        LineStyle::Solid => DashKind::Solid,
        LineStyle::Dotted { .. } => DashKind::Dotted,
        LineStyle::Dashed { .. } => DashKind::Dashed,
    }
}

/// Paints a small horizontal line-style swatch matching `kind` (solid / dashed / dotted).
pub fn paint_style_swatch(painter: &egui::Painter, rect: Rect, color: Color32, kind: DashKind) {
    let y = rect.center().y;
    let x0 = rect.left();
    let x1 = rect.right();
    let stroke = Stroke::new(2.0, color);
    match kind {
        DashKind::Solid => {
            painter.line_segment([Pos2::new(x0, y), Pos2::new(x1, y)], stroke);
        }
        DashKind::Dotted => {
            let n = 4;
            for i in 0..n {
                let x = x0 + (x1 - x0) * (i as f32 + 0.5) / n as f32;
                painter.circle_filled(Pos2::new(x, y), 1.4, color);
            }
        }
        DashKind::Dashed => {
            let mid = 0.5 * (x0 + x1);
            painter.line_segment([Pos2::new(x0, y), Pos2::new(mid - 1.5, y)], stroke);
            painter.line_segment([Pos2::new(mid + 1.5, y), Pos2::new(x1, y)], stroke);
        }
    }
}

/// One entry of the key strip.
#[derive(Clone, Debug, PartialEq)]
struct LegendKey {
    name: String,
    color: Color32,
    /// Line-style pattern (solid / dashed / dotted) shown in the swatch.
    style: DashKind,
    /// added by [`Hover::line`], so a click can hide it
    toggles: bool,
}

/// Row height of the keys below a plot.
const KEY_ROW: f32 = 16.0;
/// Width of the swatch + padding reserved before each key label.
const KEY_PAD: f32 = 28.0;
/// Longest key name shown before it is cut off (the full name is in the hover text).
const KEY_MAX_TEXT: f32 = 170.0;

/// Whether a legend box of `n` entries with names up to `text_w` wide would hide too much of a plot
/// of `size`; `below` keeps a legend that is already below from flipping at the limit.
fn needs_key_strip(n: usize, text_w: f32, size: [f32; 2], below: bool) -> bool {
    let [w, h] = size;
    if n < 2 || !(w > 0.0 && h > 0.0) {
        return false;
    }
    let area = (text_w + 34.0) * (n as f32 * 18.0 + 10.0);
    let limit = if below { 0.20 } else { 0.23 };
    area > limit * w * h || (n > 4 && (h < 280.0 || w < 480.0))
}

/// Row and x offset of each key of the given text widths, wrapped into `width`.
fn wrap_keys(text_w: &[f32], width: f32) -> Vec<(usize, f32)> {
    let (mut row, mut x) = (0, 0.0);
    text_w
        .iter()
        .map(|w| {
            let w = w.min(KEY_MAX_TEXT) + KEY_PAD;
            if x > 0.0 && x + w > width {
                row += 1;
                x = 0.0;
            }
            let at = (row, x);
            x += w;
            at
        })
        .collect()
}

fn key_widths(ui: &egui::Ui, keys: &[LegendKey]) -> Vec<f32> {
    let font = FontId::proportional(super::theme::FONT_MIN);
    keys.iter()
        .map(|k| ui.painter().layout_no_wrap(k.name.clone(), font.clone(), Color32::WHITE).size().x)
        .collect()
}

/// Rows of keys a plot needs below it, 0 for a legend box inside.
fn key_rows(ui: &egui::Ui, data: &LegendData) -> usize {
    let widths = key_widths(ui, &data.keys);
    let widest = widths.iter().copied().fold(0.0, f32::max);
    let has_styled = data.keys.iter().any(|k| k.style != DashKind::Solid);
    if !has_styled && !needs_key_strip(data.keys.len(), widest, data.size, data.rows > 0) {
        return 0;
    }
    let rows = wrap_keys(&widths, data.size[0]).last().map_or(1, |k| k.0 + 1);
    // the strip takes at most about 30 % of a low plot
    rows.min(((data.size[1] * 0.3 / KEY_ROW) as usize).clamp(1, 3))
}

fn hidden_keys_id(key: egui::Id) -> egui::Id {
    key.with("hidden")
}

/// Draws the keys below the plot area `frame`; a click hides or shows a curve.
fn paint_keys(ui: &egui::Ui, frame: Rect, key: egui::Id, rows: usize, keys: &[LegendKey]) {
    let dark = ui.visuals().dark_mode;
    let mut hidden: Vec<String> = ui.ctx().data(|d| d.get_temp(hidden_keys_id(key))).unwrap_or_default();
    let widths = key_widths(ui, keys);
    let mut at = wrap_keys(&widths, frame.width());
    let overflow = at.last().is_some_and(|k| k.0 >= rows);
    if overflow {
        // room for "+N more" at the end of the last row
        at = wrap_keys(&widths, (frame.width() - 64.0).max(40.0));
    }
    let top = frame.bottom() + CHIP_STRIP + 16.0;
    let shown = at.iter().take_while(|k| k.0 < rows).count();
    let mut end = frame.left();
    for (i, (entry, (row, x))) in keys.iter().zip(&at).take(shown).enumerate() {
        let w = widths[i].min(KEY_MAX_TEXT) + KEY_PAD;
        let rect = Rect::from_min_size(
            Pos2::new(frame.left() + x, top + *row as f32 * KEY_ROW),
            Vec2::new(w, KEY_ROW),
        );
        end = rect.right();
        let off = hidden.contains(&entry.name);
        let sense = if entry.toggles { egui::Sense::click() } else { egui::Sense::hover() };
        let resp = ui.interact(rect, key.with(("key", i)), sense).on_hover_text(&entry.name);
        if resp.clicked() {
            if off {
                hidden.retain(|n| *n != entry.name);
            } else {
                hidden.push(entry.name.clone());
            }
            ui.ctx().data_mut(|d| d.insert_temp(hidden_keys_id(key), hidden.clone()));
            ui.ctx().request_repaint();
        }
        let ink = if off { super::theme::ink_muted(dark) } else { super::theme::ink_primary(dark) };
        let mut job = egui::text::LayoutJob::single_section(
            entry.name.clone(),
            egui::TextFormat { font_id: FontId::proportional(super::theme::FONT_MIN), color: ink, ..Default::default() },
        );
        job.wrap = egui::text::TextWrapping::truncate_at_width(KEY_MAX_TEXT);
        let text = ui.painter().layout_job(job);
        let color = super::theme::adapt_for_theme(entry.color, dark);
        let swatch = Rect::from_center_size(Pos2::new(rect.left() + 9.0, rect.center().y), Vec2::new(14.0, 8.0));
        if entry.toggles {
            let sw_col = if off { color.gamma_multiply(0.4) } else { color };
            paint_style_swatch(ui.painter(), swatch, sw_col, entry.style);
        } else {
            let dot = Pos2::new(rect.left() + 9.0, rect.center().y);
            if off {
                ui.painter().circle_stroke(dot, 3.5, Stroke::new(1.0, color));
            } else {
                ui.painter().circle_filled(dot, 3.5, color);
            }
        }
        ui.painter().galley(Pos2::new(rect.left() + 20.0, rect.center().y - text.size().y * 0.5), text, ink);
    }
    if shown < keys.len() {
        let rect = Rect::from_min_size(
            Pos2::new(end, top + rows.saturating_sub(1) as f32 * KEY_ROW),
            Vec2::new(60.0, KEY_ROW),
        );
        ui.painter().text(
            rect.left_center(),
            Align2::LEFT_CENTER,
            format!("+{} more", keys.len() - shown),
            FontId::proportional(super::theme::FONT_MIN),
            super::theme::ink_muted(dark),
        );
        let rest: Vec<&str> = keys[shown..].iter().map(|k| k.name.as_str()).collect();
        ui.interact(rect, key.with("more_keys"), egui::Sense::hover()).on_hover_text(rest.join("\n"));
    }
}

/// Corners a legend may take, preferred first.
const LEGEND_CORNERS: [Corner; 4] = [Corner::RightTop, Corner::LeftTop, Corner::RightBottom, Corner::LeftBottom];

/// The corner with the fewest samples (the first of equals).
fn legend_corner(near: [u32; 4]) -> Corner {
    let mut best = 0;
    for i in 1..4 {
        if near[i] < near[best] {
            best = i;
        }
    }
    LEGEND_CORNERS[best]
}

/// Adds the samples of a curve to the corner counts; `bounds` is (min, max) of the shown plot.
fn count_near(near: &mut [u32; 4], pts: &[[f64; 2]], min: [f64; 2], max: [f64; 2]) {
    let (w, h) = (max[0] - min[0], max[1] - min[1]);
    if !(w > 0.0 && h > 0.0) || pts.is_empty() {
        return;
    }
    let mut add = |x: f64, y: f64| {
        let (u, v) = ((x - min[0]) / w, (y - min[1]) / h);
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return;
        }
        let (left, right) = (u < 0.4, u > 0.6);
        let (bottom, top) = (v < 0.4, v > 0.6);
        for (i, hit) in [right && top, left && top, right && bottom, left && bottom].into_iter().enumerate() {
            near[i] += u32::from(hit);
        }
    };
    if pts.len() < 64 {
        // few points: sample along the segments, which may cross a corner between them
        for s in pts.windows(2) {
            for k in 0..16 {
                let t = f64::from(k) / 16.0;
                add(s[0][0] + (s[1][0] - s[0][0]) * t, s[0][1] + (s[1][1] - s[0][1]) * t);
            }
        }
    } else {
        for p in pts.iter().step_by((pts.len() / 512).max(1)) {
            add(p[0], p[1]);
        }
    }
}

fn pending_legend_id() -> egui::Id {
    egui::Id::unique("omp_pending_legend")
}

/// For a plot that takes no legend: keeps its curves from being counted for an earlier plot.
fn no_legend(ui: &egui::Ui) {
    no_legend_pending(ui.ctx());
}

fn no_legend_pending(ctx: &egui::Context) {
    ctx.data_mut(|d| d.remove::<(egui::Id, usize)>(pending_legend_id()));
}

/// Adds the legend to `plot` unless it is switched off ([`legend_checkbox`], right-click menu), none
/// for a single curve. It is a semi opaque box in the corner with the least data of the previous
/// frame, or, when that box would cover too much, a row of keys below the plot (painted by
/// [`Hover::paint`]).
pub fn with_legend<'a>(ui: &egui::Ui, plot: Plot<'a>) -> Plot<'a> {
    let key = ui.next_auto_id().with("legend");
    let data = ui.ctx().data(|d| d.get_temp::<LegendData>(key)).unwrap_or_default();
    let shown = legend_on(ui.ctx()) && data.curves != 1;
    let rows = if shown { key_rows(ui, &data) } else { 0 };
    ui.ctx().data_mut(|d| d.insert_temp(pending_legend_id(), (key, rows)));
    if !shown {
        plot
    } else if rows == 0 {
        plot.legend(Legend::default().position(legend_corner(data.near)).background_alpha(0.75))
    } else {
        // blank lines of the axis label reserve the room of the keys
        let room = format!("{} ", "\n".repeat(rows));
        plot.x_axis_label(egui::RichText::new(room).size(super::theme::FONT_MIN))
    }
}

/// The "Legend" chip for the toolbar of a plot view.
pub fn legend_checkbox(ui: &mut egui::Ui) {
    let mut on = legend_on(ui.ctx());
    if toggle_chip(ui, &mut on, "Legend", "Show / hide the legend of the plots (also: right-click a plot)").changed() {
        set_legend_on(ui.ctx(), on);
    }
}

/// Fundamental and orders of the spectrum views (Plots with FFT, Spectra, Audio): the fundamental
/// frequency `f0` [Hz] (the rotation / line / firing frequency of the machine) and its orders, drawn as
/// vertical lines on the frequency axis ([`order_lines`]) or used as the x axis itself (`x_orders`:
/// frequency / f0). One setting for the whole session ([`Orders::get`], [`orders_controls`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orders {
    pub on: bool,
    /// fundamental frequency [Hz]
    pub f0: f64,
    /// number of order lines drawn
    pub count: u32,
    /// draw the order lines (the axis in orders works without them)
    pub lines: bool,
    /// spacing of the lines: every `step`-th order (1 = all orders)
    pub step: u32,
    /// x axis in orders (frequency / f0) instead of a frequency
    pub x_orders: bool,
    /// the fundamental is entered in rpm
    pub rpm: bool,
}

impl Default for Orders {
    fn default() -> Self {
        Orders { on: false, f0: 50.0, count: 10, lines: true, step: 1, x_orders: false, rpm: false }
    }
}

impl Orders {
    pub fn get(ctx: &egui::Context) -> Self {
        ctx.data(|d| d.get_temp::<Orders>(egui::Id::unique("omp_orders"))).unwrap_or_default()
    }

    pub fn set(ctx: &egui::Context, o: Orders) {
        ctx.data_mut(|d| d.insert_temp(egui::Id::unique("omp_orders"), o));
    }

    /// Orders are switched on and the fundamental is usable.
    pub fn active(&self) -> bool {
        self.on && self.f0.is_finite() && self.f0 > 0.0
    }

    /// Whether the frequency axis shows orders.
    pub fn on_axis(&self) -> bool {
        self.active() && self.x_orders
    }

    /// The x conversion of a frequency axis: `xs` (frequency in its display unit) or, with the axis in
    /// orders, frequency / f0.
    pub fn x_sel(&self, xs: &UnitSel) -> UnitSel {
        if self.on_axis() {
            UnitSel { native: "Hz".into(), shown: "order".into(), a: 1.0 / self.f0, b: 0.0 }
        } else {
            xs.clone()
        }
    }
}

/// Toolbar widgets of [`Orders`]: the switch, the fundamental (Hz or rpm), and a compact popover for
/// line options, axis choice and auto-detection so narrow toolbars never overflow. Returns the
/// (possibly changed) setting; `detected` (when given) enables a button that takes the fundamental from
/// a measured signal.
pub fn orders_controls(ui: &mut egui::Ui, detected: Option<f64>) -> Orders {
    let ctx = ui.ctx().clone();
    let mut o = Orders::get(&ctx);
    let before = o;
    ui.horizontal_wrapped(|ui| {
        ui.checkbox(&mut o.on, "orders").on_hover_text("Mark the orders (multiples) of a fundamental frequency in the spectra, e.g. the shaft speed, the line frequency or the engine firing frequency");
        if o.on {
            let (mut v, suffix) = if o.rpm { (o.f0 * 60.0, " rpm") } else { (o.f0, " Hz") };
            let speed = (v.abs() * 0.01).max(0.01);
            if super::numfield::bounded_drag(ui, &mut v, 1e-3, 1e7, |dv| dv.speed(speed).prefix("f₀ ").suffix(suffix))
                .on_hover_text("Fundamental frequency (order 1)")
                .changed()
            {
                o.f0 = if o.rpm { v / 60.0 } else { v };
            }
            let summary = if o.x_orders {
                "x: order"
            } else if o.lines {
                "lines"
            } else {
                "options"
            };
            let btn = ui
                .add(icons::button(ui::SETTINGS, summary))
                .on_hover_text("Order lines, Hz/rpm units, x-axis in orders, and auto-detect");
            egui::Popup::from_toggle_button_response(&btn)
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_min_width(210.0);
                    ui.horizontal(|ui| {
                        ui.label("Unit:");
                        ui.selectable_value(&mut o.rpm, false, "Hz");
                        ui.selectable_value(&mut o.rpm, true, "rpm").on_hover_text("Rotational speed: fundamental = rpm / 60");
                    });
                    ui.checkbox(&mut o.lines, "Draw order lines").on_hover_text("Draw a vertical line at each harmonic order");
                    if o.lines {
                        ui.horizontal(|ui| {
                            super::numfield::bounded_drag(ui, &mut o.step, 1.0, 100.0, |dv| dv.speed(0.1).prefix("every ").suffix(". order"))
                                .on_hover_text("Spacing of the lines: every n-th order (2 = orders 2, 4, 6 …)");
                            super::numfield::bounded_drag(ui, &mut o.count, 1.0, 200.0, |dv| dv.speed(0.2).suffix(" lines"))
                                .on_hover_text("Number of lines drawn");
                        });
                    }
                    ui.checkbox(&mut o.x_orders, "X axis in orders").on_hover_text("Frequency axis in orders (frequency / fundamental)");
                    if let Some(f) = detected
                        && ui
                            .button("Detect fundamental")
                            .on_hover_text("Take the fundamental from the dominant periodic component of the first selected channel")
                            .clicked()
                    {
                        o.f0 = f;
                    }
                });
        }
    });
    if o != before {
        Orders::set(&ctx, o);
    }
    o
}

/// Vertical lines at the orders of `o` over a frequency plot (call after `show` with `resp.transform`;
/// `xs` is the x conversion the plot used, [`Orders::x_sel`]). Painted, so they never take part in the
/// automatic bounds. Order 1 is stronger; labels are left out where they would overlap.
pub fn order_lines(ui: &egui::Ui, tr: &PlotTransform, o: &Orders, xs: &UnitSel) {
    if !o.active() || !o.lines {
        return;
    }
    let frame = *tr.frame();
    let painter = ui.painter_at(frame);
    let dark = ui.visuals().dark_mode;
    let (_, tc, _) = theme(dark);
    let col = super::theme::order_line(dark);
    let mut last_label = f32::NEG_INFINITY;
    for j in 1..=o.count {
        let k = j * o.step.max(1);
        let px = tr.position_from_point_x(xs.v(k as f64 * o.f0));
        if !px.is_finite() || px < frame.left() || px > frame.right() {
            continue;
        }
        let a = if k == 1 {
            if dark { 170 } else { 200 }
        } else if dark {
            85
        } else {
            115
        };
        painter.line_segment(
            [Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())],
            Stroke::new(if k == 1 { 1.5 } else { 1.0 }, col.gamma_multiply(a as f32 / 255.0)),
        );
        if px - last_label >= 26.0 {
            painter.text(
                Pos2::new(px + 2.0, frame.top() + 2.0),
                Align2::LEFT_TOP,
                k.to_string(),
                FontId::proportional(super::theme::FONT_MIN),
                if k == 1 { col } else { tc.gamma_multiply(0.75) },
            );
            last_label = px;
        }
    }
}

/// Display unit chosen for a quantity: the data are in the `native` unit and shown in `shown` (the
/// choice is kept for the session per native unit, so every plot of that unit follows). `a`, `b` are the
/// linear map `shown = a · native + b` ([`omp::units::affine`]).
#[derive(Clone, Debug, PartialEq)]
pub struct UnitSel {
    pub native: String,
    pub shown: String,
    pub a: f64,
    pub b: f64,
}

impl UnitSel {
    /// The unit `native` is currently displayed in.
    pub fn get(ctx: &egui::Context, native: &str) -> Self {
        let shown = ctx
            .data(|d| d.get_temp::<(bool, HashMap<String, String>)>(prefs_id()))
            .and_then(|p| p.1.get(native).cloned());
        match shown {
            Some(s) if omp::units::convert(1.0, native, &s).is_some() => {
                let (a, b) = omp::units::affine(native, &s);
                UnitSel { native: native.into(), shown: s, a, b }
            }
            _ => UnitSel { native: native.into(), shown: native.into(), a: 1.0, b: 0.0 },
        }
    }

    /// The identity (data not converted), for axes without a physical unit.
    pub fn none(unit: &str) -> Self {
        UnitSel { native: unit.into(), shown: unit.into(), a: 1.0, b: 0.0 }
    }

    pub fn set(ctx: &egui::Context, native: &str, shown: &str) {
        edit_prefs(ctx, |p| {
            if shown == native {
                p.1.remove(native);
            } else {
                p.1.insert(native.into(), shown.into());
            }
        });
    }

    /// Converted value.
    pub fn v(&self, x: f64) -> f64 {
        self.a * x + self.b
    }

    /// Plot points of `(x, y)` pairs with `x` shown in `xs` and `y` in `self`.
    pub fn xy(&self, xs: &UnitSel, pts: impl Iterator<Item = (f64, f64)>) -> Vec<[f64; 2]> {
        pts.map(|(x, y)| [xs.v(x), self.v(y)]).collect()
    }
}

/// Text of an axis chip: "name [unit]" ("[unit]" without a name, "name" without a unit).
fn axis_text(name: &str, unit: &str) -> String {
    match (name.is_empty(), unit.is_empty()) {
        (_, true) => name.to_string(),
        (true, false) => format!("[{unit}]"),
        (false, false) => format!("{name} [{unit}]"),
    }
}

/// Unit entries of a menu: one selectable row per alternative of `sel.native`.
fn unit_rows(ui: &mut egui::Ui, sel: &UnitSel) {
    for u in omp::units::alternatives(&sel.native) {
        if ui.selectable_label(u == sel.shown, u).clicked() {
            UnitSel::set(ui.ctx(), &sel.native, u);
            ui.ctx().request_repaint();
            ui.close();
        }
    }
}

/// Distance of the center of the unit chips below the plot area.
const CHIP_STRIP: f32 = 24.0;

/// Axis labels of a plot as clickable chips plus the plot's right-click menu. Call right after
/// `show`, with the plot's `resp.response` and `resp.transform`. `x` / `y` are `(quantity name, native
/// unit of the data)`; the chip shows the unit the data are currently displayed in ([`UnitSel`]) and a
/// click on it lists the alternatives of [`omp::units::alternatives`]. Axes whose unit has no
/// alternatives (dimensionless, "step") show a plain label. The right-click menu offers "x unit",
/// "y unit" submenus and the "show legend" switch. Choosing a unit only stores it: the plot code of
/// the next frame converts its data with [`UnitSel::get`] (and should put the shown unit into the
/// plot's id salt, see [`plot`]). Replaces `x_axis_label` / `y_axis_label`.
pub fn axis_chips(
    ui: &mut egui::Ui,
    resp: &egui::Response,
    tr: &PlotTransform,
    x: Option<(&str, &str)>,
    y: Option<(&str, &str)>,
) {
    let ctx = ui.ctx().clone();
    let frame = *tr.frame();
    let dark = ui.visuals().dark_mode;
    let (_, tc, _) = theme(dark);
    let chip = |ui: &mut egui::Ui, which: &str, name: &str, native: &str, bottom_right: bool| -> Rect {
        let sel = UnitSel::get(&ctx, native);
        let text = axis_text(name, &sel.shown);
        let editable = !omp::units::alternatives(native).is_empty();
        let painter = ui.painter().clone();
        let g = painter.layout_no_wrap(text, FontId::proportional(super::theme::FONT_MIN), tc);
        let size = g.size() + Vec2::new(if editable { 22.0 } else { 10.0 }, 4.0);
        // both chips in the strip below the tick labels, so they cover neither data nor ticks
        let top = frame.bottom() + CHIP_STRIP - size.y * 0.5;
        let pos = if bottom_right {
            Pos2::new((frame.right() - size.x).max(frame.left()), top)
        } else {
            Pos2::new(frame.left(), top)
        };
        let r = Rect::from_min_size(pos, size);
        let id = resp.id.with(("axis_chip", which));
        let cr = ui.interact(r, id, if editable { egui::Sense::click() } else { egui::Sense::hover() });
        let hot = editable && cr.hovered();
        let bg = if hot { super::theme::popover_fill(dark) } else { super::theme::scrim_fill(dark) };
        let stroke = if hot { super::theme::border_strong(dark) } else { super::theme::popover_stroke(dark) };
        painter.rect_filled(r, CornerRadius::same(super::theme::R_SM), bg);
        painter.rect_stroke(r, CornerRadius::same(super::theme::R_SM), Stroke::new(1.0, stroke), StrokeKind::Inside);
        painter.galley(r.min + Vec2::new(5.0, 2.0), g, tc);
        if editable {
            icons::paint(
                &painter,
                Rect::from_center_size(Pos2::new(r.right() - 9.5, r.center().y), Vec2::splat(12.0)),
                ui::CHEVRON_DOWN,
                tc,
            );
            let cr = cr.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text("Click to change the unit");
            egui::Popup::menu(&cr).show(|ui| unit_rows(ui, &sel));
        }
        r
    };
    if let Some((n, u)) = x {
        chip(ui, "x", n, u, true);
    }
    if let Some((n, u)) = y {
        chip(ui, "y", n, u, false);
    }
    resp.context_menu(|ui| {
        let mut on = legend_on(ui.ctx());
        if ui.checkbox(&mut on, "Show legend").changed() {
            set_legend_on(ui.ctx(), on);
        }
        for (label, ax) in [("X unit", x), ("Y unit", y)] {
            if let Some((_, native)) = ax
                && !omp::units::alternatives(native).is_empty()
            {
                let sel = UnitSel::get(ui.ctx(), native);
                ui.menu_button(format!("{label} [{}]", sel.shown), |ui| unit_rows(ui, &sel));
            }
        }
    });
}

/// Mouse handling of the two axes of a plot (the strips below and left of the plot area); call it at the
/// start of the plot closure ([`Hover::begin`] does). Left-dragging along an axis scales it around the
/// point where the drag began, keeping zero in view when `keep0[d]` is true. Scroll wheel and trackpad
/// scroll events are never intercepted so scrolling the surrounding viewer page stays unobstructed.
pub fn axis_input(pu: &mut PlotUi<'_>, keep0: [bool; 2]) {
    let ctx = pu.ctx().clone();
    let tr = *pu.transform();
    let frame = *tr.frame();
    if !(frame.width() > 8.0 && frame.height() > 8.0) {
        return;
    }
    let strips = [
        Rect::from_min_max(Pos2::new(frame.left(), frame.bottom()), Pos2::new(frame.right(), frame.bottom() + 18.0)),
        Rect::from_min_max(Pos2::new(frame.left() - 56.0, frame.top()), Pos2::new(frame.left(), frame.bottom())),
    ];
    let (ptr, press, down, pressed, delta) = ctx.input(|i| {
        (
            i.pointer.hover_pos(),
            i.pointer.press_origin(),
            i.pointer.primary_down(),
            i.pointer.primary_pressed(),
            i.pointer.delta(),
        )
    });
    let key = pu.response().id.with("omp_axis_drag");
    let mut drag: Option<(usize, Pos2)> = ctx.data(|d| d.get_temp(key));
    if pressed && let Some(p) = press {
        drag = (0..2).find(|d| strips[*d].contains(p)).map(|d| (d, p));
    }
    if !down {
        drag = None;
    }
    ctx.data_mut(|d| match drag {
        Some(v) => {
            d.insert_temp(key, v);
        }
        None => d.remove::<(usize, Pos2)>(key),
    });
    let over = ptr.and_then(|p| (0..2).find(|d| strips[*d].contains(p)));
    let b = pu.plot_bounds();
    let mut r = [[b.min()[0], b.max()[0]], [b.min()[1], b.max()[1]]];
    let mut changed = [false; 2];
    // scale axis d by z (> 1 zooms in) around the screen position `at`
    let mut zoom = |r: &mut [[f64; 2]; 2], d: usize, z: f64, at: Pos2| {
        if !z.is_finite() || z <= 0.0 || z == 1.0 {
            return;
        }
        let pv = tr.value_from_position(at);
        let c = if d == 0 { pv.x } else { pv.y };
        let (mut lo, mut hi) = (c - (c - r[d][0]) / z, c + (r[d][1] - c) / z);
        if keep0[d] {
            lo = lo.min(0.0);
            hi = hi.max(0.0);
        }
        if hi > lo && lo.is_finite() && hi.is_finite() {
            r[d] = [lo, hi];
            changed[d] = true;
        }
    };
    if let Some((d, start)) = drag {
        ctx.set_cursor_icon(if d == 0 { egui::CursorIcon::ResizeHorizontal } else { egui::CursorIcon::ResizeVertical });
        let z = 1.0 + (0.02 * delta[d] as f64).clamp(-1.0, 1.0);
        zoom(&mut r, d, z, start);
    } else if let Some(d) = over {
        ctx.set_cursor_icon(if d == 0 { egui::CursorIcon::ResizeHorizontal } else { egui::CursorIcon::ResizeVertical });
    }
    if changed[0] {
        pu.set_plot_bounds_x(r[0][0]..=r[0][1]);
    }
    if changed[1] {
        pu.set_plot_bounds_y(r[1][0]..=r[1][1]);
    }
}

/// Value indicators of a plot: while the pointer is over the plot (or over another plot of the same
/// `group`, which share the x axis) a vertical line follows its x position, every curve gets a
/// marker at that x and a box lists the values. Use as
/// `let mut hv = Hover::begin(pu, group); hv.track(pu, name, color, unit, &pts); … ` inside the plot
/// closure and `hv.paint(ui, &resp.transform, "t", "s")` after `show`; the plot itself should be a
/// [`plot`]. The line and markers are painted by `paint` (not plot items, so they never feed back
/// into the automatic bounds).
pub struct Hover {
    x: Option<f64>,
    rows: Vec<(String, Color32, f64, String)>,
    /// legend of this plot and its rows of keys, see [`with_legend`]
    legend: Option<(egui::Id, usize)>,
    data: LegendData,
    /// curves hidden by a click on their key
    hidden: Vec<String>,
}

impl Hover {
    pub fn begin(pu: &mut PlotUi<'_>, group: Option<egui::Id>) -> Self {
        Self::begin_scaled(pu, group, [true, true])
    }

    /// [`Hover::begin`] for a plot whose axes are not all linear: `keep0[d]` is false for an axis that
    /// shows logarithms (zero is no special value there), see [`axis_input`].
    pub fn begin_scaled(pu: &mut PlotUi<'_>, group: Option<egui::Id>, keep0: [bool; 2]) -> Self {
        axis_input(pu, keep0);
        let ctx = pu.ctx().clone();
        let frame = *pu.transform().frame();
        let ptr = ctx.input(|i| i.pointer.hover_pos());
        let own = ptr
            .filter(|p| frame.contains(*p))
            .and_then(|_| pu.pointer_coordinate())
            .map(|p| p.x)
            .filter(|x| x.is_finite());
        let mut x = own;
        if let Some(g) = group {
            if let Some(xv) = own {
                ctx.data_mut(|d| d.insert_temp(g, (xv, frame)));
            } else if let (Some(p), Some((xv, fr))) = (ptr, ctx.data(|d| d.get_temp::<(f64, Rect)>(g)))
                && fr.contains(p)
            {
                x = Some(xv);
            }
        }
        let legend = ctx.data(|d| d.get_temp::<(egui::Id, usize)>(pending_legend_id()));
        no_legend_pending(&ctx);
        let mut data = LegendData::default();
        let mut hidden = vec![];
        if let Some((key, rows)) = legend {
            data.rows = rows;
            data.size = [frame.width(), frame.height() + rows as f32 * KEY_ROW];
            if rows > 0 {
                hidden = ctx.data(|d| d.get_temp(hidden_keys_id(key))).unwrap_or_default();
            }
        }
        Hover { x, rows: vec![], legend, data, hidden }
    }

    /// Marks the curve `pts` (x ascending) at the pointer and lists its value.
    pub fn track(&mut self, pu: &mut PlotUi<'_>, name: &str, color: Color32, unit: &str, pts: &[[f64; 2]]) {
        self.track_styled(pu, name, color, DashKind::Solid, unit, pts);
    }

    fn track_styled(
        &mut self,
        pu: &mut PlotUi<'_>,
        name: &str,
        color: Color32,
        style: DashKind,
        unit: &str,
        pts: &[[f64; 2]],
    ) {
        if self.legend.is_some() && !name.is_empty() {
            self.data.curves += 1;
            self.data.keys.push(LegendKey { name: name.to_string(), color, style, toggles: false });
            if !self.is_hidden(name) {
                let bounds = pu.plot_bounds();
                count_near(&mut self.data.near, pts, bounds.min(), bounds.max());
            }
        }
        let Some(x) = self.x else { return };
        if self.is_hidden(name) {
            return;
        }
        let Some(y) = sample(pts, x) else { return };
        self.rows.push((name.to_string(), color, y, unit.to_string()));
    }

    fn is_hidden(&self, name: &str) -> bool {
        self.hidden.iter().any(|h| h == name)
    }

    /// Adds the curve to the plot and tracks it.
    pub fn line(
        &mut self,
        pu: &mut PlotUi<'_>,
        name: impl Into<String>,
        color: Color32,
        width: f32,
        style: LineStyle,
        unit: &str,
        pts: Vec<[f64; 2]>,
    ) {
        let name = name.into();
        let keys = self.data.keys.len();
        self.track_styled(pu, &name, color, dash_kind_from_line_style(style), unit, &pts);
        if self.data.keys.len() > keys
            && let Some(key) = self.data.keys.last_mut()
        {
            key.toggles = true;
        }
        if !self.is_hidden(&name) {
            pu.line(Line::new(name, PlotPoints::from(pts)).color(color).width(width).style(style));
        }
    }

    /// Draws the keys below the plot and remembers what the legend of the next frame needs.
    fn finish_legend(&self, ui: &egui::Ui, frame: Rect) {
        let Some((key, rows)) = self.legend else { return };
        if rows > 0 {
            paint_keys(ui, frame, key, rows, &self.data.keys);
        }
        let old = ui.ctx().data(|d| d.get_temp::<LegendData>(key)).unwrap_or_default();
        if old != self.data {
            // a change of the near counts alone moves the box only when another corner gets emptier
            let redraw = old.keys != self.data.keys
                || old.size != self.data.size
                || legend_corner(old.near) != legend_corner(self.data.near);
            ui.ctx().data_mut(|d| d.insert_temp(key, self.data.clone()));
            if redraw {
                ui.ctx().request_repaint();
            }
        }
    }

    /// The box with the listed values next to the vertical line.
    pub fn paint(&self, ui: &egui::Ui, tr: &PlotTransform, x_name: &str, x_unit: &str) {
        self.paint_with(ui, tr, x_name, x_unit, &|x| x, &|y| y);
    }

    /// Like [`Hover::paint`] with the x and y values shown as `show(x)` / `show_y(y)` (plots over logarithmic axes).
    pub fn paint_with(
        &self,
        ui: &egui::Ui,
        tr: &PlotTransform,
        x_name: &str,
        x_unit: &str,
        show: &dyn Fn(f64) -> f64,
        show_y: &dyn Fn(f64) -> f64,
    ) {
        self.finish_legend(ui, *tr.frame());
        let Some(x) = self.x else { return };
        let dark = ui.visuals().dark_mode;
        let (bg, tc, _) = theme(dark);
        let frame = *tr.frame();
        let painter = ui.painter_at(frame);
        let px = tr.position_from_point_x(x);
        let line_col = if dark { Color32::from_white_alpha(80) } else { Color32::from_black_alpha(70) };
        painter.line_segment([Pos2::new(px, frame.top()), Pos2::new(px, frame.bottom())], Stroke::new(1.0, line_col));
        for (_, col, y, _) in &self.rows {
            let c = tr.position_from_point(&PlotPoint::new(x, *y));
            let dot_col = super::theme::adapt_for_theme(*col, dark);
            painter.circle_filled(c, 5.5, bg);
            painter.circle_filled(c, 3.6, dot_col);
        }
        if self.rows.is_empty() {
            return;
        }
        let font = FontId::proportional(11.5);
        let head = painter.layout_no_wrap(
            format!("{x_name} = {}", fmt_unit(show(x), x_unit)).trim_end().to_string(),
            FontId::proportional(11.5),
            tc.gamma_multiply(0.8),
        );
        let gal: Vec<_> = self
            .rows
            .iter()
            .take(12)
            .map(|(n, _, y, u)| {
                painter.layout_no_wrap(
                    format!("{n}: {}", fmt_unit(show_y(*y), u)).trim_end().to_string(),
                    font.clone(),
                    tc,
                )
            })
            .collect();
        let more = (self.rows.len() > 12).then(|| {
            painter.layout_no_wrap(
                format!("+{} more", self.rows.len() - 12),
                FontId::proportional(super::theme::FONT_MIN),
                tc.gamma_multiply(0.75),
            )
        });
        let lh = gal.iter().map(|g| g.size().y).fold(0.0, f32::max).max(13.0) + 2.0;
        let w = gal
            .iter()
            .map(|g| g.size().x + 14.0)
            .fold(head.size().x, f32::max)
            .max(more.as_ref().map(|m| m.size().x).unwrap_or(0.0))
            + 12.0;
        let more_h = more.as_ref().map(|m| m.size().y + 2.0).unwrap_or(0.0);
        let h = head.size().y + lh * gal.len() as f32 + more_h + 12.0;
        let left = if px + 10.0 + w <= frame.right() { px + 10.0 } else { (px - 10.0 - w).max(frame.left() + 2.0) };
        let top = (frame.top() + 26.0).min(frame.bottom() - h - 2.0).max(frame.top() + 2.0);
        let r = Rect::from_min_size(Pos2::new(left, top), Vec2::new(w, h));
        painter.rect_filled(r, CornerRadius::same(super::theme::R_SM), super::theme::popover_fill(dark));
        painter.rect_stroke(
            r,
            CornerRadius::same(super::theme::R_SM),
            Stroke::new(1.0, super::theme::popover_stroke(dark)),
            StrokeKind::Inside,
        );
        let mut y = r.top() + 6.0;
        painter.galley(Pos2::new(r.left() + 6.0, y), head.clone(), tc);
        y += head.size().y + 2.0;
        for (g, row) in gal.into_iter().zip(&self.rows) {
            let dot_col = super::theme::adapt_for_theme(row.1, dark);
            painter.circle_filled(Pos2::new(r.left() + 11.0, y + lh * 0.5 - 1.0), 3.5, dot_col);
            painter.galley(Pos2::new(r.left() + 20.0, y), g, tc);
            y += lh;
        }
        if let Some(m) = more {
            painter.galley(Pos2::new(r.left() + 6.0, y + 1.0), m, tc);
        }
    }
}

// ------------------------------------------------------------------------ quantity selection

/// Theme-aware, colorblind-safe trace line color (>= 3.0:1 on canvas in both themes).
pub fn pal_for(i: usize, dark: bool) -> Color32 {
    super::theme::series_line(i, dark)
}

/// Theme-aware, colorblind-safe trace text / label color (>= 4.5:1 on panels in both themes).
pub fn pal_text(i: usize, dark: bool) -> Color32 {
    super::theme::series_text(i, dark)
}

/// Tolerance below which a quantity's samples are considered identically zero ("Zero value").
pub const NEAR_ZERO_TOL: f64 = 1e-9;

/// Standard hover text for the "Zero value" group across all results viewers.
pub const ZERO_VALUE_HOVER: &str = "Quantities whose values are zero or within 1e-9 of zero";

/// Returns true when `vals` has at least one finite sample and every finite sample satisfies
/// `|v| <= NEAR_ZERO_TOL` (1e-9). Empty slices return `false`.
pub fn is_near_zero_slice(vals: &[f64]) -> bool {
    let mut any = false;
    for &v in vals {
        if v.is_finite() {
            any = true;
            if v.abs() > NEAR_ZERO_TOL {
                return false;
            }
        }
    }
    any
}

/// Iterator variant of [`is_near_zero_slice`].
pub fn is_near_zero_iter(vals: impl IntoIterator<Item = f64>) -> bool {
    let mut any = false;
    for v in vals {
        if v.is_finite() {
            any = true;
            if v.abs() > NEAR_ZERO_TOL {
                return false;
            }
        }
    }
    any
}

/// A quantity a component offers for the plots: `key` identifies it for the viewer's data lookup,
/// `unit` is the native unit of its data; `primary` quantities are checked when the component is first selected;
/// `near_zero` places the quantity under the "Zero value" group when all samples are within `1e-9` of 0.
#[derive(Clone, Debug)]
pub struct Qty {
    pub key: String,
    pub name: String,
    pub unit: String,
    pub primary: bool,
    pub near_zero: bool,
    /// (component, name) of the result channel the quantity shows; None for derived quantities, which are
    /// local to their viewer
    pub channel: Option<(String, String)>,
}

impl Qty {
    pub fn new(key: impl Into<String>, name: impl Into<String>, unit: impl Into<String>) -> Qty {
        Qty { key: key.into(), name: name.into(), unit: unit.into(), primary: false, near_zero: false, channel: None }
    }

    /// Marks the quantity as one of the defaults of its component.
    pub fn primary(mut self) -> Qty {
        self.primary = true;
        self
    }

    /// Marks whether all samples of this quantity are zero / within `1e-9` of zero.
    pub fn near_zero(mut self, z: bool) -> Qty {
        self.near_zero = z;
        self
    }
}

/// Links the quantities of component `comp` to result channels, so that their checks are shared with the Plots
/// tab: a key `ch:<index>` names a channel, any other key is looked up as a channel name of `comp`, first under
/// its `aliases` `(key, channel name)`.
pub fn link_channels(r: &omp::run::CaseResult, comp: &str, qs: &mut [Qty], aliases: &[(&str, &str)]) {
    for q in qs {
        let found = match q.key.strip_prefix("ch:").and_then(|i| i.parse::<usize>().ok()) {
            Some(i) => r.channels.get(i),
            None => aliases
                .iter()
                .filter(|(k, _)| *k == q.key)
                .map(|(_, name)| *name)
                .chain([q.key.as_str()])
                .find_map(|name| r.channels.iter().find(|c| c.comp == comp && c.name == name)),
        };
        q.channel = found.map(|c| (c.comp.clone(), c.name.clone()));
    }
}

/// The user's choice of result channels, one per results view, shared by the Plots tab and the viewers:
/// what was checked or unchecked by hand, and the color slot of every checked channel. Defaults are not
/// stored here, so opening a viewer does not change the Plots selection.
#[derive(Default)]
pub struct SharedSel {
    user: BTreeMap<(String, String), bool>,
    slots: HashMap<(String, String), usize>,
}

impl SharedSel {
    /// Records a check (or uncheck) made by the user.
    pub fn decide(&mut self, ch: &(String, String), on: bool) {
        self.user.insert(ch.clone(), on);
        if on {
            self.slot(ch);
        } else {
            self.slots.remove(ch);
        }
    }

    /// The user's choices, `(channel, checked)`.
    pub fn choices(&self) -> impl Iterator<Item = (&(String, String), bool)> {
        self.user.iter().map(|(k, &on)| (k, on))
    }

    /// Color slot of a checked channel, assigned on first use (lowest free slot).
    pub fn slot(&mut self, ch: &(String, String)) -> usize {
        if let Some(&n) = self.slots.get(ch) {
            return n;
        }
        let mut n = 0;
        while self.slots.values().any(|s| *s == n) {
            n += 1;
        }
        self.slots.insert(ch.clone(), n);
        n
    }

    /// Releases the slots of channels that are neither in `shown` nor checked by the user.
    pub fn release_unused(&mut self, shown: &std::collections::BTreeSet<(String, String)>) {
        let user = &self.user;
        self.slots.retain(|k, _| shown.contains(k) || user.get(k) == Some(&true));
    }
}

thread_local! {
    static SHARED_SEL: std::cell::RefCell<Option<std::rc::Rc<std::cell::RefCell<SharedSel>>>> =
        const { std::cell::RefCell::new(None) };
}

/// Makes `sel` the store of the viewers drawn from now on (each results view passes its own).
pub fn use_shared_sel(sel: &std::rc::Rc<std::cell::RefCell<SharedSel>>) {
    SHARED_SEL.with(|s| *s.borrow_mut() = Some(sel.clone()));
}

fn with_shared<R>(f: impl FnOnce(&mut SharedSel) -> R) -> Option<R> {
    SHARED_SEL.with(|s| s.borrow().as_ref().map(|sel| f(&mut sel.borrow_mut())))
}

/// The quantities checked in the nested tree of a viewer: pairs (component index, quantity key) in the
/// order they were checked (trace colors stay stable), the components that already got their defaults
/// and the component that was last seen as the selected one.
#[derive(Default)]
pub struct QSel {
    on: Vec<(usize, String)>,
    defaulted: Vec<usize>,
    focus: Option<usize>,
    /// the selection changed this frame: the selected node opens, all the others close
    refocus: bool,
    /// per-component quantity list (including `near_zero` flags) cached across frames
    qty_cache: HashMap<usize, Vec<Qty>>,
    /// sample count for which `qty_cache` was populated
    cache_len: usize,
    /// near-zero quantities collected during the current frame's `node()` calls, rendered by `zero_section()`
    pending_zero: Vec<(usize, String, bool, Vec<Qty>)>,
    /// series slot of every checked quantity: assigned when it is checked (lowest free slot), released
    /// when it is unchecked, so the other traces keep their colors
    slots: HashMap<(usize, String), usize>,
    /// result channel of each quantity that is one (see [`SharedSel`])
    linked: HashMap<(usize, String), (String, String)>,
    /// text of the filter field of [`QSel::header`]: components and quantities whose names contain it
    pub filter: String,
    /// the checked-quantities plots show one plot per quantity instead of one per unit
    pub each: bool,
    /// the checked-quantities plots show only the quantities of the selected component
    pub sel_only: bool,
    /// filter text of the previous frame: nodes open when the filter changes, and may be closed after
    filter_seen: String,
    filter_changed: bool,
}

impl QSel {
    /// Forgets the checked quantities (new results: component indices change). The filter text and
    /// the plot choices stay.
    pub fn reset(&mut self) {
        let (filter, each, sel_only) = (std::mem::take(&mut self.filter), self.each, self.sel_only);
        *self = QSel { filter, each, sel_only, ..QSel::default() };
    }

    /// Call before iterating component `node()`s for a frame. Invalidates cached `near_zero` flags if
    /// the sample count changed (e.g. during a live run) and clears the frame's collected zero-quantity nodes.
    pub fn begin_tree(&mut self, n_samples: usize) {
        if self.cache_len != n_samples {
            self.qty_cache.clear();
            self.cache_len = n_samples;
        }
        self.pending_zero.clear();
        self.filter_changed = self.filter != self.filter_seen;
        if self.filter_changed {
            self.filter_seen = self.filter.clone();
        }
    }

    pub fn is_on(&self, ci: usize, key: &str) -> bool {
        self.on.iter().any(|(c, k)| *c == ci && k == key)
    }

    /// Checks or unchecks a quantity on behalf of the user.
    pub fn set(&mut self, ci: usize, key: &str, on: bool) {
        if let Some(ch) = self.linked.get(&(ci, key.to_string())) {
            with_shared(|s| s.decide(ch, on));
        }
        self.set_local(ci, key, on);
    }

    /// Checks a default quantity of a viewer, unless the user has unchecked it.
    pub fn set_default(&mut self, ci: usize, key: &str) {
        if self.choice(ci, key) != Some(false) {
            self.set_local(ci, key, true);
        }
    }

    fn choice(&self, ci: usize, key: &str) -> Option<bool> {
        let ch = self.linked.get(&(ci, key.to_string()))?;
        with_shared(|s| s.user.get(ch).copied()).flatten()
    }

    /// Learns the channels of the quantities of `ci` and takes over what the user chose elsewhere.
    fn link(&mut self, ci: usize, qs: &[Qty]) {
        for q in qs {
            let Some(ch) = &q.channel else { continue };
            if !self.linked.contains_key(&(ci, q.key.clone())) {
                self.linked.insert((ci, q.key.clone()), ch.clone());
            }
            if let Some(on) = with_shared(|s| s.user.get(ch).copied()).flatten() {
                self.set_local(ci, &q.key, on);
            }
        }
    }

    fn set_local(&mut self, ci: usize, key: &str, on: bool) {
        let at = self.on.iter().position(|(c, k)| *c == ci && k == key);
        match (on, at) {
            (true, None) => self.push(ci, key.to_string()),
            (false, Some(i)) => {
                self.on.remove(i);
                self.slots.remove(&(ci, key.to_string()));
            }
            _ => {}
        }
    }

    fn push(&mut self, ci: usize, key: String) {
        let mut n = 0;
        let taken: Vec<usize> = with_shared(|s| s.slots.values().copied().collect()).unwrap_or_default();
        while self.slots.values().any(|s| *s == n) || taken.contains(&n) {
            n += 1;
        }
        self.slots.insert((ci, key.clone()), n);
        self.on.push((ci, key));
    }

    /// Series slot of a checked quantity (stable while it stays checked); 0 when it is not checked.
    pub fn slot(&self, ci: usize, key: &str) -> usize {
        let id = (ci, key.to_string());
        let shared = self.linked.get(&id).and_then(|ch| with_shared(|s| s.slots.get(ch).copied()).flatten());
        shared.or_else(|| self.slots.get(&id).copied()).unwrap_or(0)
    }

    /// Trace color of a checked quantity: follows the quantity, not its position in the list.
    pub fn color(&self, ci: usize, key: &str, dark: bool) -> Color32 {
        pal_for(self.slot(ci, key), dark)
    }

    /// Number of checked quantities of component `ci`.
    pub fn count(&self, ci: usize) -> usize {
        self.on.iter().filter(|(c, _)| *c == ci).count()
    }

    /// Checked (component, quantity key) pairs in the order of checking.
    pub fn items(&self) -> &[(usize, String)] {
        &self.on
    }

    /// The checked pairs to plot: those of the selected component `sel`, or all of them while nothing is selected.
    pub fn items_for(&self, sel: Option<usize>) -> Vec<(usize, String)> {
        self.on.iter().filter(|(c, _)| sel.is_none_or(|s| s == *c)).cloned().collect()
    }

    /// The checked pairs the plots show: all of them, or those of `sel` when [`QSel::sel_only`] is set.
    pub fn plotted(&self, sel: Option<usize>) -> Vec<(usize, String)> {
        if self.sel_only { self.items_for(sel) } else { self.on.clone() }
    }

    /// Header of the component list: title, number of components, Clear and the filter field.
    /// Draw it once above the nodes.
    pub fn header(&mut self, ui: &mut egui::Ui, title: &str, n_comps: usize) {
        ui.horizontal(|ui| {
            ui.label(super::theme::semibold(title));
            ui.label(egui::RichText::new(n_comps.to_string()).small().weak());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !self.on.is_empty()
                    && ui.small_button("Clear").on_hover_text("Uncheck every plotted quantity").clicked()
                {
                    self.clear_all();
                }
            });
        });
        let id = ui.make_persistent_id("qsel_filter");
        search_box(ui, id, &mut self.filter, "Filter components and quantities", None);
        ui.add_space(2.0);
    }

    /// Controls of the checked-quantities card: one plot per unit or per quantity, and (when a component
    /// is selected) only its quantities or all checked ones. Put it in the card header.
    pub fn plot_controls(&mut self, ui: &mut egui::Ui, sel_name: Option<&str>) {
        if let Some(n) = sel_name {
            let only = format!("{n} only");
            segmented(ui, &mut self.sel_only, &[(false, "All checked"), (true, only.as_str())]);
            ui.separator();
        }
        // one plot per unit (quantities of the same unit share an axis), or one per quantity
        segmented(ui, &mut self.each, &[(false, "By unit"), (true, "Each")]);
    }

    pub fn is_empty(&self) -> bool {
        self.on.is_empty()
    }

    /// Unchecks every quantity while keeping component default-tracking and caches intact.
    pub fn clear_all(&mut self) {
        for id in &self.on {
            if let Some(ch) = self.linked.get(id) {
                with_shared(|s| s.decide(ch, false));
            }
        }
        self.on.clear();
        self.slots.clear();
    }

    /// Checks the primary quantities (at most two, preferring non-zero ones) of component `ci` the first time it is selected.
    pub fn ensure_defaults(&mut self, ci: usize, qs: &[Qty]) {
        if self.defaulted.contains(&ci) {
            return;
        }
        self.defaulted.push(ci);
        self.link(ci, qs);
        if self.count(ci) == 0 {
            // state variables (position, speed, force, ...) before derived and diagnostic quantities
            let ranked = |keep: fn(&Qty) -> bool| -> Vec<String> {
                let mut main: Vec<&Qty> = qs.iter().filter(|q| q.primary && keep(q)).collect();
                main.sort_by_key(|q| super::mech_view::kind_rank(&q.name));
                main.into_iter().take(2).map(|q| q.key.clone()).collect()
            };
            let mut keys = ranked(|q| !q.near_zero);
            if keys.is_empty() {
                keys = ranked(|_| true);
            }
            for key in keys {
                self.set_default(ci, &key);
            }
        }
    }

    /// Call with the viewer's selection before the nodes of the tree are shown: when the selected
    /// component changed, the nodes of all the other components collapse and the selected one expands.
    pub fn track(&mut self, sel: Option<usize>) {
        self.refocus = sel.is_some() && sel != self.focus;
        self.focus = sel;
    }

    /// One component node of the tree: a collapsible header (click selects the component, the number of
    /// checked quantities is appended) with the check boxes of its non-zero quantities. Near-zero quantities
    /// are deferred to [`QSel::zero_section`]. Returns true when the header was clicked.
    pub fn node(
        &mut self,
        ui: &mut egui::Ui,
        ci: usize,
        title: &str,
        selected: bool,
        qty: &dyn Fn() -> Vec<Qty>,
    ) -> bool {
        let qs = self.qty_cache.entry(ci).or_insert_with(qty).clone();
        self.link(ci, &qs);
        let f = self.filter.trim().to_lowercase();
        let filtering = !f.is_empty();
        let title_hit = !filtering || title.to_lowercase().contains(&f);
        let qs: Vec<Qty> =
            qs.into_iter().filter(|q| title_hit || q.name.to_lowercase().contains(&f)).collect();
        if filtering && qs.is_empty() {
            return false;
        }
        let (zero, nonzero): (Vec<Qty>, Vec<Qty>) = qs.into_iter().partition(|q| q.near_zero);
        let has_zero = !zero.is_empty();
        if has_zero {
            self.pending_zero.push((ci, title.to_string(), selected, zero));
        }
        // If every quantity of this component is near-zero, show it only under "Zero value".
        if nonzero.is_empty() && has_zero {
            return false;
        }
        let n = nonzero.iter().filter(|q| self.is_on(ci, &q.key)).count();
        let id = ui.make_persistent_id(("qnode", ci));
        let mut st = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, n > 0 || selected);
        if self.refocus {
            st.set_open(selected);
        }
        if filtering && self.filter_changed {
            st.set_open(true);
        }
        let mut clicked = false;
        let text = if n > 0 { format!("{title}  ({n})") } else { title.to_string() };
        st.show_header(ui, |ui| {
            clicked = ui
                .selectable_label(selected, text)
                .on_hover_text("Click to select; the arrow lists the quantities")
                .clicked();
        })
        .body(|ui| {
            let dark = ui.visuals().dark_mode;
            for q in &nonzero {
                let mut on = self.is_on(ci, &q.key);
                let label = if q.unit.is_empty() || q.unit == "-" {
                    q.name.clone()
                } else {
                    format!("{} [{}]", q.name, q.unit)
                };
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut on, label).changed() {
                        self.set(ci, &q.key, on);
                    }
                    if on {
                        // the color of its trace, so the tree and the plots read together
                        let (r, _) = ui.allocate_exact_size(egui::vec2(12.0, 4.0), egui::Sense::hover());
                        ui.painter().rect_filled(r, 2.0, self.color(ci, &q.key, dark));
                    }
                });
            }
        });
        if clicked {
            ui.ctx().request_repaint();
        }
        clicked
    }

    /// Renders the collapsible "Zero value" section at the bottom of a `QSel` tree for all
    /// near-zero quantities collected during the current frame, nested by component.
    /// Returns `Some(ci)` if a component header inside the section was clicked.
    pub fn zero_section(&mut self, ui: &mut egui::Ui) -> Option<usize> {
        let items = std::mem::take(&mut self.pending_zero);
        if items.is_empty() {
            return None;
        }
        let total: usize = items.iter().map(|(_, _, _, qs)| qs.len()).sum();
        let nsel: usize =
            items.iter().map(|(ci, _, _, qs)| qs.iter().filter(|q| self.is_on(*ci, &q.key)).count()).sum();
        let hdr = if nsel > 0 { format!("Zero value  ({nsel}/{total})") } else { format!("Zero value  ({total})") };
        let mut picked = None;
        ui.add_space(4.0);
        let resp = egui::CollapsingHeader::new(egui::RichText::new(hdr).strong().weak())
            .id_salt("qsel_zero_value")
            .default_open(nsel > 0)
            .show(ui, |ui| {
                for (ci, title, selected, qs) in &items {
                    let n = qs.iter().filter(|q| self.is_on(*ci, &q.key)).count();
                    let id = ui.make_persistent_id(("qnode_zero", *ci));
                    let mut st = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        id,
                        n > 0 || *selected,
                    );
                    if self.refocus {
                        st.set_open(*selected);
                    }
                    let mut clicked = false;
                    let text = if n > 0 { format!("{title}  ({n})") } else { title.clone() };
                    st.show_header(ui, |ui| {
                        clicked = ui
                            .selectable_label(*selected, text)
                            .on_hover_text("Click to select; all listed quantities are zero or within 1e-9 of zero")
                            .clicked();
                    })
                    .body(|ui| {
                        for q in qs {
                            let mut on = self.is_on(*ci, &q.key);
                            let label = if q.unit.is_empty() || q.unit == "-" {
                                q.name.clone()
                            } else {
                                format!("{} [{}]", q.name, q.unit)
                            };
                            if ui.checkbox(&mut on, label).changed() {
                                self.set(*ci, &q.key, on);
                            }
                        }
                    });
                    if clicked {
                        picked = Some(*ci);
                        ui.ctx().request_repaint();
                    }
                }
            });
        resp.header_response.on_hover_text(ZERO_VALUE_HOVER);
        picked
    }
}

/// One curve of a trace plot: native-unit samples `[x, y]`.
pub struct Trace {
    pub label: String,
    pub unit: String,
    pub pts: Vec<[f64; 2]>,
    pub color: Color32,
}

/// Plots the traces, one plot per unit side by side (linked x axes and cursors, legend via
/// [`with_legend`], unit chips on the axes). `x` is (axis name, native unit) of the x axis and `now` the
/// shown time (cursor line).
pub fn trace_plots(ui: &mut egui::Ui, salt: &str, traces: &[Trace], x: (&str, &str), now: Option<f64>, h: f32) {
    trace_plots_by(ui, salt, traces, x, now, h, false);
}

/// [`trace_plots`] with a choice of grouping: one plot per unit (`each == false`, quantities of the same
/// unit share an axis, so no plot needs a second y scale) or one plot per trace (`each == true`, see
/// [`QSel::each`]). Up to three plots share a row (fewer when the panel is narrow, two for four
/// plots); more wrap onto further rows, which scroll when they do not fit in `h`.
pub fn trace_plots_by(
    ui: &mut egui::Ui,
    salt: &str,
    traces: &[Trace],
    x: (&str, &str),
    now: Option<f64>,
    h: f32,
    each: bool,
) {
    // groups: (key, unit, traces)
    let mut groups: Vec<(String, &str, Vec<&Trace>)> = vec![];
    // in `each` mode the key is the label (plus a count for repeated labels), so a plot keeps its
    // zoom when another quantity is unchecked
    let mut seen: HashMap<&str, usize> = HashMap::new();
    for t in traces {
        let key = if each {
            let k = seen.entry(t.label.as_str()).or_insert(0);
            *k += 1;
            format!("{}#{}", t.label, k)
        } else {
            t.unit.clone()
        };
        match groups.iter_mut().find(|g| g.0 == key) {
            Some(g) => g.2.push(t),
            None => groups.push((key, t.unit.as_str(), vec![t])),
        }
    }
    if groups.is_empty() {
        ui.label(
            egui::RichText::new("Check quantities in the list on the left (click a component, tick its quantities).")
                .weak(),
        );
        return;
    }
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let xs = UnitSel::get(&ctx, x.1);
    let gap = ui.spacing().item_spacing.x;
    let vgap = ui.spacing().item_spacing.y;
    let n = groups.len();
    // up to three plots in a row (as many as fit at 220 px); more wrap onto further rows
    let fit = (((ui.available_width() + gap) / (220.0 + gap)).floor() as usize).clamp(1, 3);
    let per_row = (if n == 4 { 2 } else { n.min(3) }).min(fit).max(1);
    let rows = n.div_ceil(per_row);
    let ph = if rows > 1 { ((h - vgap * (rows as f32 - 1.0)) / rows as f32).max(110.0) } else { h };
    let w = ((ui.available_width() - gap * (per_row as f32 - 1.0)) / per_row as f32).max(150.0);
    let axis = egui::Id::unique((salt, "trace_axis", &xs.shown));
    let reset_all = reset_views_active(&ctx);
    let draw = |ui: &mut egui::Ui| {
        for row in groups.chunks(per_row) {
            ui.horizontal(|ui| {
                for (key, unit, ts) in row {
                    let ys = UnitSel::get(&ctx, unit);
                    let mut p = plot((salt, "trace", key.as_str(), &xs.shown, &ys.shown))
                        .width(w)
                        .height(ph)
                        .link_axis(axis, [true, false]);
                    if reset_all {
                        p = p.reset();
                    }
                    if ts.len() > 1 {
                        p = with_legend(ui, p);
                    } else {
                        no_legend(ui);
                    }
                    let resp = p.show(ui, |pu| {
                        let mut hv = Hover::begin(pu, Some(axis));
                        for t in ts {
                            let col = super::theme::adapt_for_theme(t.color, dark);
                            hv.line(
                                pu,
                                t.label.clone(),
                                col,
                                1.8,
                                LineStyle::Solid,
                                &ys.shown,
                                ys.xy(&xs, t.pts.iter().filter(|p| p[1].is_finite()).map(|p| (p[0], p[1]))),
                            );
                        }
                        hv
                    });
                    if let Some(t) = now {
                        now_line(ui, &resp.transform, xs.v(t), super::theme::cursor_now(dark));
                    }
                    resp.inner.paint(ui, &resp.transform, x.0, &xs.shown);
                    axis_chips(ui, &resp.response, &resp.transform, Some((x.0, x.1)), Some(("", unit)));
                    let title = ts.first().map(|t| t.label.as_str()).unwrap_or(salt);
                    plot_menu(ui, &resp.response, *resp.transform.frame(), title, (x.0, &xs.shown), || {
                        ts.iter()
                            .map(|t| ChartSeries {
                                name: t.label.clone(),
                                unit: ys.shown.clone(),
                                pts: std::sync::Arc::new(ys.xy(&xs, t.pts.iter().map(|p| (p[0], p[1])))),
                            })
                            .collect()
                    });
                }
            });
        }
    };
    if rows > 1 && ph * rows as f32 + vgap * (rows as f32 - 1.0) > h + 1.0 {
        egui::ScrollArea::vertical().id_salt((salt, "trace_scroll")).max_height(h).show(ui, draw);
    } else {
        draw(ui);
    }
}

/// The row "On the geometry, in the 3D scene:" with one chip per field of the shown results that has a
/// place on the model. A click asks the Results workspace to open the 3D scene with that field (see
/// [`take_scene3d_request`]). `fields` are (label, key) pairs; keys: `displacement`, `stress`,
/// `temperature`, `scalar`, `plastic`, `efield`, `magnetic`, `flow`, `nozzle`, `acoustic`, `modes`.
pub fn in_3d_row(ui: &mut egui::Ui, fields: &[(&str, &str)]) {
    if fields.is_empty() {
        return;
    }
    let dark = ui.visuals().dark_mode;
    ui.horizontal_wrapped(|ui| {
        icons::show(ui, ui::CUBE, 14.0, super::theme::accent(dark));
        ui.label(egui::RichText::new("On the geometry, in the 3D scene:").weak());
        for (label, key) in fields {
            if ui
                .add(egui::Button::new(egui::RichText::new(*label).small()).corner_radius(10.0))
                .on_hover_text("Open the 3D scene colored by this field")
                .clicked()
            {
                ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("omp_scene3d_request"), key.to_string()));
            }
        }
    });
}

/// The field key a viewer asked for with [`in_3d_row`] since the last call, if any.
pub fn take_scene3d_request(ctx: &egui::Context) -> Option<String> {
    ctx.data_mut(|d| d.remove_temp::<String>(egui::Id::unique("omp_scene3d_request")))
}

/// A row of the value table of a single state: one value per column.
pub struct StatRow {
    pub label: String,
    pub unit: String,
    pub vals: Vec<f64>,
    pub color: Color32,
}

/// Single-state results (static equilibrium: initial and equilibrium column; modal / frequency base
/// state): a value table (values in the displayed units) and one bar plot per unit of the last column.
/// Stacks vertically when the available width is below 580 pt.
pub fn static_panel(ui: &mut egui::Ui, salt: &str, cols: &[&str], rows: &[StatRow], h: f32) {
    if rows.is_empty() {
        ui.label(
            egui::RichText::new("Check quantities in the tree on the left (click a component, tick its quantities).")
                .weak(),
        );
        return;
    }
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let mut units: Vec<&str> = vec![];
    for r in rows {
        if !units.contains(&r.unit.as_str()) {
            units.push(&r.unit);
        }
    }
    let avail_w = ui.available_width();
    let stacked = avail_w < 580.0;

    let draw_table = |ui: &mut egui::Ui, max_h: f32| {
        egui::ScrollArea::both().id_salt((salt, "static_table")).max_height(max_h).auto_shrink([false, true]).show(
            ui,
            |ui| {
                egui::Grid::new((salt, "static_grid")).striped(true).spacing([12.0, 3.0]).show(ui, |ui| {
                    ui.label(egui::RichText::new("Quantity").strong());
                    for c in cols {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(egui::RichText::new(*c).strong());
                        });
                    }
                    ui.label(egui::RichText::new("Unit").strong());
                    ui.end_row();
                    for r in rows {
                        let ys = UnitSel::get(&ctx, &r.unit);
                        let lbl_col = super::theme::adapt_text_for_theme(r.color, dark);
                        ui.label(egui::RichText::new(&r.label).color(lbl_col));
                        for ci in 0..cols.len() {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                match r.vals.get(ci) {
                                    Some(v) => ui.label(egui::RichText::new(fmt2(ys.v(*v))).monospace()),
                                    None => ui.label(egui::RichText::new("–").monospace().weak()),
                                };
                            });
                        }
                        ui.label(egui::RichText::new(&ys.shown).weak());
                        ui.end_row();
                    }
                });
            },
        );
    };

    let draw_bars_panel = |ui: &mut egui::Ui, bar_h: f32| {
        let gap = ui.spacing().item_spacing.x;
        let min_w = if units.len() >= 4 { 200.0 } else { 150.0 };
        let w = ((ui.available_width() - gap * (units.len() as f32 - 1.0)) / units.len() as f32).max(min_w);
        let draw_bars = |ui: &mut egui::Ui| {
            ui.horizontal(|ui| {
                for unit in &units {
                    let ys = UnitSel::get(&ctx, unit);
                    let items: Vec<&StatRow> = rows.iter().filter(|r| r.unit == *unit).collect();
                    let labels: Vec<String> = items.iter().map(|r| r.label.clone()).collect();
                    let vals: Vec<f64> = items.iter().map(|r| ys.v(r.vals.last().copied().unwrap_or(0.0))).collect();
                    let bars: Vec<Bar> = items
                        .iter()
                        .zip(&vals)
                        .enumerate()
                        .map(|(j, (r, v))| {
                            Bar::new(j as f64, *v)
                                .name(&r.label)
                                .fill(super::theme::adapt_for_theme(r.color, dark))
                                .width(0.6)
                        })
                        .collect();
                    let n = items.len();
                    let resp = plot(("static_bars", salt, *unit, &ys.shown))
                        .width(w)
                        .height(bar_h)
                        .x_axis_formatter(move |m, _| {
                            let i = m.value.round();
                            if (m.value - i).abs() < 1e-6 && i >= 0.0 {
                                labels
                                    .get(i as usize)
                                    .map(|l| {
                                        if l.chars().count() > 14 {
                                            format!("{}…", l.chars().take(13).collect::<String>())
                                        } else {
                                            l.clone()
                                        }
                                    })
                                    .unwrap_or_default()
                            } else {
                                String::new()
                            }
                        })
                        .x_grid_spacer(move |_| (0..n).map(|i| GridMark { value: i as f64, step_size: 1.0 }).collect())
                        .show(ui, |pu| {
                            axis_input(pu, [true, true]);
                            pu.bar_chart(BarChart::new("", bars).allow_hover(false));
                        });
                    let frame = *resp.transform.frame();
                    if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| frame.contains(*p)) {
                        let pv = resp.transform.value_from_position(p);
                        let j = pv.x.round() as isize;
                        if j >= 0 && (j as usize) < items.len() && (pv.x - j as f64).abs() <= 0.4 {
                            let idx = j as usize;
                            let txt = format!("{}: {}", items[idx].label, fmt_unit(vals[idx], &ys.shown));
                            tip(&ui.painter_at(frame), frame, p, &txt, dark);
                        }
                    }
                    axis_chips(
                        ui,
                        &resp.response,
                        &resp.transform,
                        None,
                        Some((cols.last().copied().unwrap_or(""), unit)),
                    );
                }
            });
        };
        if units.len() >= 4 {
            egui::ScrollArea::horizontal().id_salt((salt, "static_bars_scroll")).show(ui, draw_bars);
        } else {
            draw_bars(ui);
        }
    };

    if stacked {
        let th = (h * 0.45).max(110.0);
        let bh = (h - th - 8.0).max(120.0);
        ui.vertical(|ui| {
            draw_table(ui, th);
            ui.add_space(super::theme::SP_SM);
            draw_bars_panel(ui, bh);
        });
    } else {
        let wt = (avail_w * 0.45).clamp(260.0, 560.0);
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(wt);
                draw_table(ui, h);
            });
            draw_bars_panel(ui, h);
        });
    }
}

// ----------------------------------------------------------------- frequency-domain plots

/// A complex response over frequency: `z[k] = [re, im]` at `f[k]` (ascending, Hz).
pub struct FreqCurve {
    pub label: String,
    pub f: Vec<f64>,
    pub z: Vec<[f64; 2]>,
    pub color: Color32,
}

/// Grid marks of a logarithmic axis holding log10 of the values: a line per decade and, while the view
/// spans few decades, at 2 … 9 times it.
fn log_marks(input: GridInput) -> Vec<GridMark> {
    let (lo, hi) = input.bounds;
    if !lo.is_finite() || !hi.is_finite() || hi - lo > 60.0 {
        return vec![];
    }
    let mut v = vec![];
    for d in lo.floor() as i64..=hi.ceil() as i64 {
        v.push(GridMark { value: d as f64, step_size: 1.0 });
        if hi - lo < 3.5 {
            for k in 2..10 {
                v.push(GridMark { value: d as f64 + (k as f64).log10(), step_size: 0.1 });
            }
        }
    }
    v
}

/// Phase in degrees of the complex samples, unwrapped (continuous over ±180°).
pub fn unwrapped_phase(z: &[[f64; 2]]) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::with_capacity(z.len());
    let mut off = 0.0;
    for (i, c) in z.iter().enumerate() {
        let p = c[1].atan2(c[0]).to_degrees();
        if i > 0 {
            let d = p + off - out[i - 1];
            off -= 360.0 * ((d + 180.0) / 360.0).floor();
        }
        out.push(p + off);
    }
    out
}

/// Bode plot with explicit `reset` flag (resets zoom/pan bounds on both stacked plots when `true`).
pub fn bode_ex(ui: &mut egui::Ui, salt: &str, curves: &[FreqCurve], now_f: Option<f64>, h: f32, reset: bool) {
    let _ = bode_ex_click(ui, salt, curves, now_f, h, reset);
}

/// Like [`bode_ex`], returning a clicked frequency in Hz (plain click or Alt+click) when the user picks a frequency on either plot.
pub fn bode_ex_click(
    ui: &mut egui::Ui,
    salt: &str,
    curves: &[FreqCurve],
    now_f: Option<f64>,
    h: f32,
    reset: bool,
) -> Option<f64> {
    if curves.is_empty() {
        ui.label(
            egui::RichText::new("Check quantities in the tree on the left (click a component, tick its quantities).")
                .weak(),
        );
        return None;
    }
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let xs = UnitSel::get(&ctx, "Hz");
    let lx = |f: f64| xs.v(f).max(1e-30).log10();
    let unf = |x: f64| 10f64.powf(x);
    let axis = egui::Id::unique((salt, "bode_axis", &xs.shown));
    let cur = egui::Id::unique((salt, "bode_cursor", &xs.shown));
    let hh = ((h - 8.0) * 0.5).max(70.0);
    let phase: Vec<Vec<f64>> = curves.iter().map(|c| unwrapped_phase(&c.z)).collect();
    let now = now_f.map(lx);
    let mut clicked_hz: Option<f64> = None;
    for part in 0..2 {
        let name = if part == 0 { "magnitude [dB]" } else { "phase [deg]" };
        let mut base = plot((salt, "bode", part, &xs.shown))
            .height(hh)
            .link_axis(axis, [true, false])
            .x_grid_spacer(log_marks)
            .x_axis_formatter(move |m, _| fmt2(unf(m.value)));
        if reset || reset_views_active(&ctx) {
            base = base.reset();
        }
        if part == 0 && curves.len() > 1 {
            base = with_legend(ui, base);
        } else {
            no_legend(ui);
        }
        let resp = base.show(ui, |pu| {
            let mut hv = Hover::begin_scaled(pu, Some(cur), [false, true]);
            for (ci, c) in curves.iter().enumerate() {
                let col = super::theme::adapt_for_theme(c.color, dark);
                let pts: Vec<[f64; 2]> =
                    c.f.iter()
                        .zip(&c.z)
                        .enumerate()
                        .filter(|(_, (f, _))| **f > 0.0)
                        .map(|(k, (f, z))| {
                            [lx(*f), if part == 0 { 20.0 * z[0].hypot(z[1]).max(1e-30).log10() } else { phase[ci][k] }]
                        })
                        .filter(|p| p[1].is_finite())
                        .collect();
                hv.line(pu, c.label.clone(), col, 1.8, LineStyle::Solid, if part == 0 { "dB" } else { "°" }, pts);
            }
            hv
        });
        if let Some(x) = now {
            now_line(ui, &resp.transform, x, super::theme::cursor_now(dark));
        }
        if resp.response.clicked()
            && !resp.response.dragged()
            && let Some(pos) = resp.response.interact_pointer_pos()
            && resp.transform.frame().contains(pos)
            && xs.a.abs() > 1e-30
        {
            let x_disp = unf(resp.transform.value_from_position(pos).x);
            let f_hz = (x_disp - xs.b) / xs.a;
            if f_hz.is_finite() && f_hz > 0.0 {
                clicked_hz = Some(f_hz);
            }
        }
        resp.inner.paint_with(ui, &resp.transform, "f", &xs.shown, &unf, &|y| y);
        axis_chips(
            ui,
            &resp.response,
            &resp.transform,
            if part == 1 { Some(("frequency", "Hz")) } else { None },
            Some((name, "")),
        );
        let unit = if part == 0 { "dB" } else { "deg" };
        plot_menu(ui, &resp.response, *resp.transform.frame(), name, ("frequency", &xs.shown), || {
            curves
                .iter()
                .zip(&phase)
                .map(|(c, ph)| ChartSeries {
                    name: c.label.clone(),
                    unit: unit.into(),
                    pts: std::sync::Arc::new(
                        c.f.iter()
                            .zip(&c.z)
                            .zip(ph)
                            .map(|((f, z), p)| {
                                [xs.v(*f), if part == 0 { 20.0 * z[0].hypot(z[1]).max(1e-30).log10() } else { *p }]
                            })
                            .collect(),
                    ),
                })
                .collect()
        });
    }
    clicked_hz
}

/// Bode plot: magnitude `20·log10 |z|` in dB above, unwrapped phase in degrees below, over a logarithmic
/// frequency axis (the x axis chip shows the unit of the frequency); the two plots share the x axis and
/// the hover cursor. `now_f` marks the shown frequency; `h` is the height of both together.
pub fn bode(ui: &mut egui::Ui, salt: &str, curves: &[FreqCurve], now_f: Option<f64>, h: f32) {
    bode_ex(ui, salt, curves, now_f, h, false);
}

/// Nyquist plot with explicit `reset` flag (resets zoom/pan bounds when `true`).
pub fn nyquist_ex(
    ui: &mut egui::Ui,
    salt: &str,
    curves: &[FreqCurve],
    unit: &str,
    now_f: Option<f64>,
    w: f32,
    h: f32,
    reset: bool,
) {
    let _ = nyquist_ex_click(ui, salt, curves, unit, now_f, w, h, reset);
}

/// Like [`nyquist_ex`], returning the frequency in Hz of the nearest curve point when clicked.
pub fn nyquist_ex_click(
    ui: &mut egui::Ui,
    salt: &str,
    curves: &[FreqCurve],
    unit: &str,
    now_f: Option<f64>,
    w: f32,
    h: f32,
    reset: bool,
) -> Option<f64> {
    if curves.is_empty() {
        ui.label(
            egui::RichText::new("Check quantities in the tree on the left (click a component, tick its quantities).")
                .weak(),
        );
        return None;
    }
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let ys = UnitSel::get(&ctx, unit);
    let fs = UnitSel::get(&ctx, "Hz");
    let conv = |c: &FreqCurve| -> Vec<[f64; 2]> { c.z.iter().map(|z| [ys.v(z[0]), ys.v(z[1])]).collect() };
    let data: Vec<Vec<[f64; 2]>> = curves.iter().map(conv).collect();
    let mut base = plot((salt, "nyquist", &ys.shown)).width(w).height(h).data_aspect(1.0);
    if reset || reset_views_active(&ctx) {
        base = base.reset();
    }
    // one curve needs no legend, except when the critical point is marked too
    if curves.len() > 1 || unit.is_empty() {
        base = with_legend(ui, base);
    } else {
        no_legend(ui);
    }
    let resp = base.show(ui, |pu| {
        axis_input(pu, [true, true]);
        for (c, d) in curves.iter().zip(&data) {
            let col = super::theme::adapt_for_theme(c.color, dark);
            pu.line(Line::new(c.label.clone(), PlotPoints::from(d.clone())).color(col).width(1.8));
            pu.line(
                Line::new("", PlotPoints::from(d.iter().map(|p| [p[0], -p[1]]).collect::<Vec<_>>()))
                    .color(col.gamma_multiply(0.45))
                    .style(LineStyle::dashed_dense())
                    .allow_hover(false),
            );
            if let Some(f) = now_f
                && let Some(k) = c
                    .f
                    .iter()
                    .enumerate()
                    .min_by(|a, b| (a.1 - f).abs().partial_cmp(&(b.1 - f).abs()).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|x| x.0)
            {
                pu.points(
                    Points::new("", PlotPoints::from(vec![d[k]]))
                        .color(col)
                        .radius(4.5)
                        .filled(true)
                        .allow_hover(false),
                );
            }
        }
        if unit.is_empty() {
            pu.points(
                Points::new("−1 + j0", PlotPoints::from(vec![[-1.0, 0.0]]))
                    .color(super::theme::error(dark))
                    .shape(egui_plot::MarkerShape::Cross)
                    .radius(6.0),
            );
        }
    });
    let mut clicked_hz: Option<f64> = None;
    let tr = &resp.transform;
    if let Some(p) = ui.input(|i| i.pointer.hover_pos()).filter(|p| tr.frame().contains(*p)) {
        let mut best: Option<(f32, usize, usize)> = None;
        for (ci, d) in data.iter().enumerate() {
            for (k, q) in d.iter().enumerate() {
                let s = tr.position_from_point(&PlotPoint::new(q[0], q[1]));
                let dist = s.distance(p);
                if dist < 16.0 && best.is_none_or(|b| dist < b.0) {
                    best = Some((dist, ci, k));
                }
            }
        }
        if let Some((_, ci, k)) = best {
            let (c, q) = (&curves[ci], data[ci][k]);
            let s = tr.position_from_point(&PlotPoint::new(q[0], q[1]));
            let painter = ui.painter_at(*tr.frame());
            let ring_col = if dark { Color32::WHITE } else { Color32::from_gray(30) };
            painter.circle_stroke(s, 6.0, Stroke::new(1.5, ring_col));
            if resp.response.clicked() && !resp.response.dragged() {
                let f = c.f[k];
                if f.is_finite() && f > 0.0 {
                    clicked_hz = Some(f);
                }
            }
            let mag = q[0].hypot(q[1]);
            let f_txt = fmt_unit(fs.v(c.f[k]), &fs.shown);
            let re_txt = fmt_unit(q[0], &ys.shown);
            let im_txt = fmt_unit(q[1], &ys.shown);
            let mag_txt = fmt_unit(mag, &ys.shown);
            tip(
                &painter,
                *tr.frame(),
                p,
                &format!(
                    "{}\nf = {f_txt}\nRe = {re_txt}\nIm = {im_txt}\n|z| = {mag_txt}  ∠ {}°",
                    c.label,
                    fmt2(q[1].atan2(q[0]).to_degrees())
                ),
                dark,
            );
        }
    }
    axis_chips(ui, &resp.response, &resp.transform, Some(("real part", unit)), Some(("imaginary part", unit)));
    plot_menu(ui, &resp.response, *resp.transform.frame(), "nyquist", ("real part", &ys.shown), || {
        curves
            .iter()
            .zip(&data)
            .map(|(c, d)| ChartSeries {
                name: c.label.clone(),
                unit: ys.shown.clone(),
                pts: std::sync::Arc::new(d.clone()),
            })
            .collect()
    });
    clicked_hz
}

/// Nyquist plot: the complex response (real part against imaginary part, same scale on both axes, the
/// mirror image for negative frequencies dashed) with the shown frequency marked and a read-out of the
/// sample nearest to the pointer. `unit` is the native unit of the values ("" for ratios; then the
/// critical point −1 is marked).
pub fn nyquist(ui: &mut egui::Ui, salt: &str, curves: &[FreqCurve], unit: &str, now_f: Option<f64>, w: f32, h: f32) {
    nyquist_ex(ui, salt, curves, unit, now_f, w, h, false);
}

/// A phasor of a [`phasor_diagram`]: `z = [re, im]` amplitude in `unit`.
pub struct Phasor {
    pub tag: String,
    pub label: String,
    pub unit: String,
    pub z: [f64; 2],
    pub color: Color32,
}

/// Phasor diagram: the phasors as arrows from the center, one scale per unit (the largest phasor of the
/// first unit reaches 92 % of the radius, of the next ones 70 %, 48 % …), with a list of "amplitude ∠
/// phase" beside it. `theta` (animation angle) adds the instantaneous value Re(z·e^{jθ}) of every phasor
/// as a dot on the real axis.
pub fn phasor_diagram(ui: &mut egui::Ui, h: f32, items: &[Phasor], theta: Option<f32>) {
    if items.is_empty() {
        ui.label(egui::RichText::new("Check voltages / currents in the tree on the left to see their phasors.").weak());
        return;
    }
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let (bg, tc, wall) = theme(dark);
    let mut units: Vec<&str> = vec![];
    for it in items {
        if !units.contains(&it.unit.as_str()) {
            units.push(&it.unit);
        }
    }
    ui.horizontal_top(|ui| {
        let (resp, p) = ui.allocate_painter(Vec2::splat(h), egui::Sense::hover());
        p.rect_filled(resp.rect, super::theme::R_SM, bg);
        p.rect_stroke(
            resp.rect,
            super::theme::R_SM,
            Stroke::new(1.0, super::theme::border_subtle(dark)),
            StrokeKind::Inside,
        );
        let c = resp.rect.center();
        let rad = (0.5 * h - 14.0).max(16.0);
        p.circle_stroke(c, rad, Stroke::new(1.0, wall.gamma_multiply(0.5)));
        p.line_segment([c - Vec2::new(rad, 0.0), c + Vec2::new(rad, 0.0)], Stroke::new(1.0, wall.gamma_multiply(0.4)));
        p.line_segment([c - Vec2::new(0.0, rad), c + Vec2::new(0.0, rad)], Stroke::new(1.0, wall.gamma_multiply(0.4)));

        let hover_pos = resp.hover_pos().filter(|pt| resp.rect.contains(*pt));
        let mut hovered: Option<(f32, usize, Pos2)> = None;
        let mut tips: Vec<Option<Pos2>> = vec![None; items.len()];

        for (idx, it) in items.iter().enumerate() {
            let g = units.iter().position(|u| *u == it.unit).unwrap_or(0);
            let m = items.iter().filter(|x| x.unit == it.unit).map(|x| x.z[0].hypot(x.z[1])).fold(0.0, f64::max);
            let a = it.z[0].hypot(it.z[1]);
            if m <= 0.0 || a <= 0.0 {
                continue;
            }
            let scale = (0.92 - 0.22 * g as f32).max(0.3);
            let q = c + Vec2::new(it.z[0] as f32, -it.z[1] as f32) / m as f32 * rad * scale;
            tips[idx] = Some(q);
            if let Some(hp) = hover_pos {
                let dist = seg_dist(hp, c, q).min(hp.distance(q) * 0.7);
                if dist < 10.0 && hovered.is_none_or(|b| dist < b.0) {
                    hovered = Some((dist, idx, q));
                }
            }
        }

        let hovered_idx = hovered.map(|x| x.1);
        let clip_inner = resp.rect.shrink(4.0);
        for (idx, it) in items.iter().enumerate() {
            let Some(q) = tips[idx] else { continue };
            let col = super::theme::adapt_for_theme(it.color, dark);
            let txt_col = super::theme::adapt_text_for_theme(it.color, dark);
            let is_hot = hovered_idx == Some(idx);
            arrow(&p, c, q, col, if is_hot { 3.0 } else { 2.0 }, if is_hot { 10.5 } else { 9.0 });
            let tag_g = p.layout_no_wrap(it.tag.clone(), FontId::proportional(super::theme::FONT_MIN), txt_col);
            let raw_pos = Pos2::new(q.x + 4.0, q.y - 4.0 - tag_g.size().y);
            let clamped = Pos2::new(
                raw_pos.x.clamp(clip_inner.left(), (clip_inner.right() - tag_g.size().x).max(clip_inner.left())),
                raw_pos.y.clamp(clip_inner.top() + 14.0, (clip_inner.bottom() - tag_g.size().y).max(clip_inner.top())),
            );
            p.galley(clamped, tag_g, txt_col);
            if let Some(th) = theta {
                let g = units.iter().position(|u| *u == it.unit).unwrap_or(0);
                let m = items.iter().filter(|x| x.unit == it.unit).map(|x| x.z[0].hypot(x.z[1])).fold(0.0, f64::max);
                let scale = (0.92 - 0.22 * g as f32).max(0.3);
                let (s, co) = th.sin_cos();
                let inst = (it.z[0] as f32 * co - it.z[1] as f32 * s) / m as f32 * rad * scale;
                let pp = c + Vec2::new(inst, 0.0);
                p.circle_filled(pp, 3.0, col);
                p.line_segment([q, pp], Stroke::new(0.8, col.gamma_multiply(0.5)));
            }
        }
        p.text(
            resp.rect.left_top() + Vec2::new(6.0, 4.0),
            Align2::LEFT_TOP,
            if units.len() > 1 { "phasors (one scale per unit)" } else { "phasors" },
            FontId::proportional(super::theme::FONT_MIN),
            tc,
        );
        if let (Some(hp), Some((_, idx, q))) = (hover_pos, hovered) {
            let it = &items[idx];
            let ys = UnitSel::get(&ctx, &it.unit);
            let z_disp = [(it.z[0] * ys.a) as f32, (it.z[1] * ys.a) as f32];
            p.circle_stroke(q, 5.5, Stroke::new(1.5, tc));
            tip(&p, resp.rect, hp, &format!("{}  {}\n{}", it.tag, it.label, phasor_text(z_disp, &ys.shown)), dark);
        }
        egui::ScrollArea::vertical()
            .id_salt(ui.scope_id().with("phasor_list"))
            .max_height(h)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    for it in items {
                        let ys = UnitSel::get(&ctx, &it.unit);
                        let z_disp = [(it.z[0] * ys.a) as f32, (it.z[1] * ys.a) as f32];
                        let col = super::theme::adapt_text_for_theme(it.color, dark);
                        ui.label(
                            egui::RichText::new(format!(
                                "{}  {}: {}",
                                it.tag,
                                it.label,
                                phasor_text(z_disp, &ys.shown)
                            ))
                            .color(col),
                        );
                    }
                });
            });
    });
}

// ----------------------------------------------------------------- periodic-signal read-outs

/// Read-outs of a (nearly) periodic signal over its last full fundamental periods, see [`ee_stats`].
#[derive(Clone, Debug, Default)]
pub struct EeStats {
    pub mean: f64,
    pub rms: f64,
    pub min: f64,
    pub max: f64,
    /// fundamental frequency [Hz] (None: no periodic component, the figures are over the whole run)
    pub f0: Option<f64>,
    /// amplitude of the fundamental and its phase [rad] in `A·cos(2π f0 t + φ)` (absolute time)
    pub amp1: f64,
    pub phase1: f64,
    /// total harmonic distortion (harmonics 2 … 50 over the fundamental)
    pub thd: Option<f64>,
    /// number of periods in the window
    pub periods: f64,
}

impl EeStats {
    pub fn pk_pk(&self) -> f64 {
        self.max - self.min
    }

    /// RMS of the part without the mean.
    pub fn ac_rms(&self) -> f64 {
        (self.rms * self.rms - self.mean * self.mean).max(0.0).sqrt()
    }

    /// Peak-to-peak ripple in percent of the mean (None for a signal without a mean).
    pub fn ripple_pct(&self) -> Option<f64> {
        (self.mean.abs() > 1e-9 * self.rms.max(1e-30)).then(|| 100.0 * self.pk_pk() / self.mean.abs())
    }
}

fn finite_pairs(t: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    t.iter().zip(y).filter(|(a, b)| a.is_finite() && b.is_finite()).map(|(a, b)| (*a, *b)).unzip()
}

/// Linear interpolation at the ascending sample times `x` (cursor `j` advances along `t`).
fn interp(t: &[f64], y: &[f64], x: f64, j: &mut usize) -> f64 {
    let n = t.len();
    while *j + 2 < n && t[*j + 1] < x {
        *j += 1;
    }
    let (a, b) = (t[*j], t[*j + 1]);
    let s = if b > a { ((x - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
    y[*j] + s * (y[*j + 1] - y[*j])
}

fn resample(t: &[f64], y: &[f64], t0: f64, dt: f64, n: usize) -> Vec<f64> {
    let mut j = 0;
    (0..n).map(|i| interp(t, y, t0 + i as f64 * dt, &mut j)).collect()
}

/// Complex amplitude `2/N · Σ v_i e^{-j2π f t_i}` of the uniform samples `v` (first at `t0`, spacing `dt`):
/// `|c|` and `arg c` are amplitude and phase of the component `A cos(2π f t + φ)`.
fn dft_c(v: &[f64], t0: f64, dt: f64, f: f64) -> [f64; 2] {
    let w = std::f64::consts::TAU * f;
    let (sd, cd) = (w * dt).sin_cos();
    let (mut s, mut c) = (w * t0).sin_cos();
    let (mut re, mut im) = (0.0, 0.0);
    for x in v {
        re += x * c;
        im -= x * s;
        (c, s) = (c * cd - s * sd, s * cd + c * sd);
    }
    let k = 2.0 / v.len().max(1) as f64;
    [re * k, im * k]
}

/// Frequency of the dominant periodic component of a signal (the largest peak of the spectrum of the last
/// 60 % of the run), refined to a fraction of a bin; None for a signal without one (DC, noise, a trend).
pub fn fundamental(t: &[f64], y: &[f64]) -> Option<f64> {
    let (t, y) = finite_pairs(t, y);
    let n0 = t.len();
    if n0 < 16 {
        return None;
    }
    let (ta, tb) = (t[0], t[n0 - 1]);
    let span = tb - ta;
    if span <= 0.0 {
        return None;
    }
    let w0 = ta + 0.4 * span;
    let n = 1024usize;
    let dt = (tb - w0) / n as f64;
    let mut v = resample(&t, &y, w0, dt, n);
    let mean = v.iter().sum::<f64>() / n as f64;
    v.iter_mut().for_each(|x| *x -= mean);
    let ac = (v.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
    if ac <= 1e-6 * (mean.abs() + ac).max(1e-30) {
        return None;
    }
    // Hann-windowed spectrum
    let hann: Vec<f64> = (0..n).map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos()).collect();
    let vw: Vec<f64> = v.iter().zip(&hann).map(|(a, b)| a * b).collect();
    let mags: Vec<f64> = (0..n / 2)
        .map(|k| {
            if k == 0 {
                0.0
            } else {
                let c = dft_c(&vw, 0.0, 1.0, k as f64 / n as f64);
                c[0].hypot(c[1])
            }
        })
        .collect();
    let (k, peak) = mags.iter().enumerate().skip(2).fold((0, 0.0), |b, (k, m)| if *m > b.1 { (k, *m) } else { b });
    // amplitude of the peak (Hann gain 1/2) against the AC content
    if k < 2 || peak * 2.0 / std::f64::consts::SQRT_2 < 0.1 * ac {
        return None;
    }
    let bin = 1.0 / (n as f64 * dt);
    let fc = k as f64 * bin;
    // refine on the unwindowed data: golden-section search of |c(f)| within ±1 bin
    let (mut a, mut b) = (fc - bin, fc + bin);
    let g = 0.618_033_988_75;
    let amp = |f: f64| {
        let c = dft_c(&v, w0, dt, f.max(1e-12));
        c[0].hypot(c[1])
    };
    let (mut c1, mut c2) = (b - g * (b - a), a + g * (b - a));
    let (mut f1, mut f2) = (amp(c1), amp(c2));
    for _ in 0..28 {
        if f1 > f2 {
            b = c2;
            (c2, f2) = (c1, f1);
            c1 = b - g * (b - a);
            f1 = amp(c1);
        } else {
            a = c1;
            (c1, f1) = (c2, f2);
            c2 = a + g * (b - a);
            f2 = amp(c2);
        }
    }
    Some(0.5 * (a + b))
}

/// Mean, RMS, extremes, fundamental (frequency, amplitude, phase) and THD of a signal over its last full
/// fundamental periods (up to 20, none of the first 40 % of the run unless `f_hint` is given). `f_hint`
/// fixes the fundamental (use the frequency of a reference signal so the phases of several signals are
/// comparable); without it the dominant component is looked for ([`fundamental`]). A signal without a
/// periodic component gets the figures of the whole run and `f0 = None`.
pub fn ee_stats(t: &[f64], y: &[f64], f_hint: Option<f64>) -> Option<EeStats> {
    let (t, y) = finite_pairs(t, y);
    if t.len() < 2 {
        return None;
    }
    let (ta, tb) = (t[0], t[t.len() - 1]);
    let span = tb - ta;
    if span <= 0.0 {
        return None;
    }
    let f0 = f_hint.filter(|f| *f > 0.0).or_else(|| fundamental(&t, &y));
    let avail = if f_hint.is_some() { span } else { 0.6 * span };
    let np = f0.map(|f| (avail * f).floor().min(20.0)).filter(|n| *n >= 1.0);
    let (w0, w1, n) = match (f0, np) {
        (Some(f), Some(np)) => (tb - np / f, tb, np as usize * 512),
        _ => (ta, tb, 2048),
    };
    let dt = (w1 - w0) / n as f64;
    let v = resample(&t, &y, w0, dt, n);
    let mean = v.iter().sum::<f64>() / n as f64;
    let rms = (v.iter().map(|x| x * x).sum::<f64>() / n as f64).sqrt();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for (ti, yi) in t.iter().zip(&y) {
        if *ti >= w0 - 1e-12 * span && *ti <= w1 + 1e-12 * span {
            lo = lo.min(*yi);
            hi = hi.max(*yi);
        }
    }
    if !lo.is_finite() {
        (lo, hi) =
            (v.iter().cloned().fold(f64::INFINITY, f64::min), v.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    }
    let mut st = EeStats { mean, rms, min: lo, max: hi, ..Default::default() };
    if let (Some(f), Some(np)) = (f0, np) {
        let c1 = dft_c(&v, w0, dt, f);
        st.f0 = Some(f);
        st.periods = np;
        st.amp1 = c1[0].hypot(c1[1]);
        st.phase1 = c1[1].atan2(c1[0]);
        if st.amp1 > 1e-9 * rms.max(1e-30) {
            let top = 50.min(n / np as usize / 2 - 1).max(2);
            let h2: f64 = (2..=top).map(|h| dft_c(&v, w0, dt, h as f64 * f)).map(|c| c[0] * c[0] + c[1] * c[1]).sum();
            st.thd = Some(h2.sqrt() / st.amp1);
        }
    }
    Some(st)
}

/// Read-outs kept per quantity (they cost a few ms each): `get` computes on the first request of a key.
#[derive(Default)]
pub struct EeCache {
    map: HashMap<String, Option<EeStats>>,
}

impl EeCache {
    pub fn clear(&mut self) {
        self.map.clear();
    }

    pub fn get(&mut self, key: &str, compute: impl FnOnce() -> Option<EeStats>) -> Option<EeStats> {
        self.map.entry(key.to_string()).or_insert_with(compute).clone()
    }
}

/// A row of [`ee_table`].
pub struct EeRow {
    pub label: String,
    pub unit: String,
    pub color: Color32,
    pub st: Option<EeStats>,
}

/// Table of the read-outs of [`ee_stats`]: mean, RMS, AC RMS, peak-to-peak, ripple, fundamental
/// (frequency, amplitude, phase against the cosine at t = 0) and THD of every row, in the displayed units.
pub fn ee_table(ui: &mut egui::Ui, salt: &str, rows: &[EeRow], h: f32) {
    if rows.is_empty() {
        ui.label(
            egui::RichText::new("Check quantities in the tree on the left (click a component, tick its quantities).")
                .weak(),
        );
        return;
    }
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let fs = UnitSel::get(&ctx, "Hz");
    let f0_hdr = format!("f₀ [{}]", fs.shown);
    let num_cell = |ui: &mut egui::Ui, text: String| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let rt = egui::RichText::new(text).monospace();
            ui.label(rt);
        });
    };
    egui::ScrollArea::both().id_salt((salt, "ee_scroll")).max_height(h).auto_shrink([false, true]).show(ui, |ui| {
        egui::Grid::new((salt, "ee_grid")).striped(true).spacing([12.0, 3.0]).show(ui, |ui| {
            ui.label(egui::RichText::new("Quantity").strong());
            for hd in ["Mean", "RMS", "AC RMS", "Pk–pk", "Ripple", f0_hdr.as_str(), "Fundamental", "Phase", "THD"] {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(egui::RichText::new(hd).strong());
                });
            }
            ui.end_row();
            for r in rows {
                let ys = UnitSel::get(&ctx, &r.unit);
                let u = if ys.shown.is_empty() || ys.shown == "-" { String::new() } else { format!(" {}", ys.shown) };
                let col = super::theme::adapt_text_for_theme(r.color, dark);
                ui.label(
                    egui::RichText::new(format!(
                        "{}{}",
                        r.label,
                        if u.is_empty() { String::new() } else { format!(" [{}]", ys.shown) }
                    ))
                    .color(col),
                );
                let Some(s) = &r.st else {
                    for _ in 0..9 {
                        num_cell(ui, "–".into());
                    }
                    ui.end_row();
                    continue;
                };
                // an offset unit (°C) shifts mean and extremes; total RMS is sqrt(mean_shown^2 + (a * ac_rms)^2)
                let d = |x: f64| fmt2(ys.a * x);
                let ac_rms = s.ac_rms();
                let rms_shown =
                    if ys.b != 0.0 { (ys.v(s.mean).powi(2) + (ys.a * ac_rms).powi(2)).sqrt() } else { ys.a * s.rms };
                num_cell(ui, fmt2(ys.v(s.mean)));
                num_cell(ui, fmt2(rms_shown));
                num_cell(ui, fmt2(ys.a * ac_rms));
                num_cell(ui, d(s.pk_pk()));
                num_cell(ui, s.ripple_pct().map(fmt_pct).unwrap_or_else(|| "–".into()));
                num_cell(ui, s.f0.map(|f| fmt2(fs.v(f))).unwrap_or_else(|| "–".into()));
                num_cell(ui, if s.f0.is_some() { d(s.amp1) } else { "–".into() });
                num_cell(ui, if s.f0.is_some() { fmt_deg(s.phase1.to_degrees()) } else { "–".into() });
                num_cell(ui, s.thd.map(|t| fmt_pct(100.0 * t)).unwrap_or_else(|| "–".into()));
                ui.end_row();
            }
        });
    });
    ui.label(egui::RichText::new("Over the last full periods of the dominant frequency f₀ (up to 20; the whole run for a signal without one). Ripple = pk–pk / |mean|; THD = harmonics 2 … 50 over the fundamental; phase of A·cos(2π f₀ t + φ).").small().weak());
}

// ----------------------------------------------------------------- reusable shared UI widgets

/// Severity level for [`status_banner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Info,
    Success,
    Warn,
    Error,
}

/// Full-width wrapping status banner with a themed background, border, severity icon and readable text.
pub fn status_banner(ui: &mut egui::Ui, sev: Severity, msg: &str) {
    let dark = ui.visuals().dark_mode;
    let (bg, fg, icon) = match sev {
        Severity::Info => (super::theme::info_bg(dark), super::theme::info(dark), ui::INFO),
        Severity::Success => (super::theme::success_bg(dark), super::theme::success(dark), ui::CHECK),
        Severity::Warn => (super::theme::warn_bg(dark), super::theme::warn(dark), ui::WARNING),
        Severity::Error => (super::theme::error_bg(dark), super::theme::error(dark), ui::ERROR),
    };
    egui::Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.gamma_multiply(0.45)))
        .corner_radius(super::theme::R_MD)
        .inner_margin(egui::Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_min_width((ui.available_width() - 2.0).max(0.0));
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = super::theme::SP_SM;
                icons::show(ui, icon, 15.0, fg);
                ui.add(egui::Label::new(egui::RichText::new(msg).color(fg)).wrap());
            });
        });
}

/// Centered empty-state panel with an icon, bold title and wrapping muted hint.
pub fn empty_state(ui: &mut egui::Ui, icon: super::icons::Icon, title: &str, hint: &str) {
    let dark = ui.visuals().dark_mode;
    let weak = ui.visuals().weak_text_color();
    ui.vertical_centered(|ui| {
        ui.add_space(super::theme::SP_LG);
        egui::Frame::NONE
            .fill(super::theme::card_fill(dark, false))
            .stroke(Stroke::new(1.0, super::theme::card_stroke(dark)))
            .corner_radius(super::theme::R_LG)
            .inner_margin(egui::Margin::symmetric(20, 16))
            .show(ui, |ui| {
                ui.set_max_width(380.0);
                ui.vertical_centered(|ui| {
                    icons::show(ui, icon, 28.0, weak);
                    ui.add_space(super::theme::SP_SM);
                    ui.label(egui::RichText::new(title).strong().size(14.0));
                    if !hint.is_empty() {
                        ui.add_space(super::theme::SP_XS);
                        ui.add(egui::Label::new(egui::RichText::new(hint).weak()).wrap());
                    }
                });
            });
        ui.add_space(super::theme::SP_LG);
    });
}

/// Compact KPI / metric card with a muted label, tabular monospace value, optional unit and accent color.
pub fn kpi_card(ui: &mut egui::Ui, label: &str, value: &str, unit: &str, accent: Option<Color32>) {
    let dark = ui.visuals().dark_mode;
    let adapted = accent.map(|c| super::theme::adapt_text_for_theme(c, dark));
    let frame = egui::Frame::NONE
        .fill(super::theme::card_fill(dark, false))
        .stroke(Stroke::new(1.0, super::theme::card_stroke(dark)))
        .corner_radius(super::theme::R_MD)
        .inner_margin(egui::Margin::symmetric(10, 8));
    let inner = frame.show(ui, |ui| {
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            ui.label(egui::RichText::new(label).small().weak());
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let mut val_rt = egui::RichText::new(value).monospace().strong().size(15.0);
                if let Some(c) = adapted {
                    val_rt = val_rt.color(c);
                }
                ui.label(val_rt);
                if !unit.is_empty() && unit != "-" {
                    ui.label(egui::RichText::new(unit).small().weak());
                }
            });
        });
    });
    if let Some(c) = accent {
        let strip_col = super::theme::adapt_for_theme(c, dark);
        let r = inner.response.rect;
        let strip =
            Rect::from_min_max(Pos2::new(r.left() + 1.0, r.top() + 4.0), Pos2::new(r.left() + 3.5, r.bottom() - 4.0));
        ui.painter().rect_filled(strip, CornerRadius::same(1), strip_col);
    }
}

/// Compact text button for dense rows, tall enough that its text clears the frame.
pub fn mini_button(text: impl Into<String>) -> egui::Button<'static> {
    egui::Button::new(egui::RichText::new(text).small()).min_size(egui::vec2(22.0, 22.0))
}

/// Standardized search input with leading search icon, optional match count label, clear button and `Esc` to clear.
/// Returns `true` when `query` was modified.
pub fn search_box(ui: &mut egui::Ui, id: egui::Id, query: &mut String, hint: &str, match_label: Option<&str>) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut changed = false;
    let active = !query.is_empty();
    let icon_col = if active { super::theme::accent(dark) } else { ui.visuals().weak_text_color() };
    let row_h = ui.spacing().interact_size.y.max(22.0);
    ui.allocate_ui_with_layout(
        egui::vec2(ui.available_width(), row_h),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            icons::show(ui, ui::SEARCH, 14.0, icon_col);
            let avail = ui.available_width();
            let reserve = if active { 26.0 } else { 0.0 } + if match_label.is_some() { 56.0 } else { 0.0 };
            let resp = ui.add(
                egui::TextEdit::singleline(query)
                    .id(id)
                    .hint_text(hint)
                    .align(egui::Align2::LEFT_CENTER)
                    .desired_width((avail - reserve).max(80.0)),
            );
            if resp.changed() {
                changed = true;
            }
            if resp.has_focus() && active && ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                query.clear();
                changed = true;
            }
            if let Some(ml) = match_label {
                ui.label(egui::RichText::new(ml).small().weak());
            }
            if active && icons::tool_button(ui, ui::CLOSE, 13.0, "Clear search (Esc)").clicked() {
                query.clear();
                changed = true;
            }
        },
    );
    changed
}

/// Mutable playback state bound to [`playback_bar`].
pub struct PlaybackState<'a> {
    pub playing: &'a mut bool,
    pub looping: &'a mut bool,
    pub frame: &'a mut usize,
    pub n_frames: usize,
    pub speed: &'a mut f32,
    /// Current simulation time [s] (displayed via [`fmt_time`]; `None` shows frame numbers only).
    pub time_s: Option<f64>,
    /// Total simulation duration [s] (appended as `/ total` when `Some`).
    pub total_s: Option<f64>,
}

/// Frame scrubber of the playback bars: a 4 px rail in the control outline color (the default rail
/// color is too close to the panel fill to see), filled up to a round thumb.
pub fn scrubber(ui: &mut egui::Ui, value: &mut usize, max: usize) -> egui::Response {
    let dark = ui.visuals().dark_mode;
    ui.scope(|ui| {
        ui.visuals_mut().widgets.inactive.bg_fill = super::theme::border_strong(dark);
        ui.spacing_mut().slider_rail_height = 4.0;
        ui.add(egui::Slider::new(value, 0..=max).show_value(false))
    })
    .inner
}

/// Unified single-row playback toolbar matching [`results::anim::ResultsView::bottom_transport_bar`]:
/// Skip Start, Step -1, Play/Pause (Space), Step +1, fixed-width tabular time/frame readout,
/// flexible frame scrubber, Speed selector, and Loop toggle.
/// Returns `true` when the user changed the frame or toggled playback.
pub fn playback_bar(ui: &mut egui::Ui, st: &mut PlaybackState<'_>) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let last = st.n_frames.saturating_sub(1);
    if *st.frame > last {
        *st.frame = last;
    }

    if transport_keys(ui, st.frame, st.n_frames) {
        *st.playing = false;
        changed = true;
    }
    if st.n_frames > 1 && playback_space_pressed(ui) {
        if !*st.playing && *st.frame >= last {
            *st.frame = 0;
        }
        *st.playing = !*st.playing;
        changed = true;
    }

    let clip_r = ui.clip_rect().right();
    let row_right = if clip_r.is_finite() { ui.max_rect().right().min(clip_r) } else { ui.max_rect().right() };

    let avail_w = (row_right - ui.cursor().min.x).max(0.0);
    let compact = avail_w < 410.0;
    let ultra_compact = avail_w < 300.0;

    ui.horizontal_centered(|ui| {
        ui.spacing_mut().item_spacing.x = if compact { 2.0 } else { super::theme::SP_XS };

        if !ultra_compact
            && transport_button(ui, st.n_frames > 1, super::icons::views::SKIP_START, TIP_FIRST).clicked()
        {
            *st.frame = 0;
            changed = true;
        }
        if !compact
            && transport_button(ui, st.n_frames > 1 && *st.frame > 0, ui::CHEVRON_LEFT, TIP_PREVIOUS).clicked()
        {
            *st.playing = false;
            *st.frame = st.frame.saturating_sub(1);
            changed = true;
        }
        let play_icon = if *st.playing { ui::PAUSE } else { ui::PLAY };
        let play_tip = if *st.playing { TIP_PAUSE } else { TIP_PLAY };
        if transport_button(ui, st.n_frames > 1, play_icon, play_tip).clicked() {
            if !*st.playing && *st.frame >= last {
                *st.frame = 0;
            }
            *st.playing = !*st.playing;
            changed = true;
        }
        if !compact
            && transport_button(ui, st.n_frames > 1 && *st.frame < last, ui::CHEVRON_RIGHT, TIP_NEXT).clicked()
        {
            *st.playing = false;
            *st.frame = (*st.frame + 1).min(last);
            changed = true;
        }

        if !compact {
            ui.add_space(super::theme::SP_XS);
        }

        // Fixed-width tabular time / frame readout (anchored to total duration so units & width never jump)
        let (readout, sample) = match (st.time_s, st.total_s) {
            (Some(t), Some(tot)) => {
                let tf = TimeFormat::for_total(tot, st.n_frames);
                if ultra_compact {
                    (tf.fmt_with_unit(t), tf.sample_value(tot))
                } else {
                    (tf.fmt_progress(t, tot), tf.sample_progress(tot))
                }
            }
            (Some(t), None) => {
                let tf = TimeFormat::for_total(t.abs().max(1.0), st.n_frames);
                let txt = tf.fmt_with_unit(t);
                (txt.clone(), txt)
            }
            (None, _) => {
                let txt = fmt_frame_progress(*st.frame, st.n_frames);
                let max_txt = fmt_frame_progress(st.n_frames.saturating_sub(1), st.n_frames);
                (txt, max_txt)
            }
        };
        fixed_mono_label(ui, &readout, &sample, super::theme::FONT_MIN, super::theme::ink_primary(dark));

        if !compact {
            ui.add_space(super::theme::SP_XS);
        }

        // Scrubber fills remaining space cleanly, reserving fixed width for speed combo + loop button + right margin
        let show_speed = !ultra_compact;
        let show_loop = avail_w >= 260.0;
        if st.n_frames > 1 {
            let right_reserve = (if show_speed { 60.0 } else { 0.0 })
                + (if show_loop { 28.0 } else { 0.0 })
                + (if compact { 12.0 } else { 32.0 });
            let rem = row_right - ui.cursor().min.x;
            ui.spacing_mut().slider_width = (rem - right_reserve).max(40.0);
            let mut f_idx = *st.frame;
            if scrubber(ui, &mut f_idx, last).on_hover_text(TIP_SCRUB).changed() {
                *st.frame = f_idx;
                changed = true;
            }
        }

        if !compact {
            ui.add_space(super::theme::SP_XS);
        }

        if show_speed {
            const SPEEDS: [f32; 6] = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0];
            let spd_label = egui::RichText::new(format!("{}×", fmt2(*st.speed as f64)))
                .monospace()
                .size(super::theme::FONT_MIN);
            egui::ComboBox::from_id_salt(ui.scope_id().with("playback_speed"))
                .width(if compact { 52.0 } else { 58.0 })
                .selected_text(spd_label)
                .show_ui(ui, |ui| {
                    for s in SPEEDS {
                        let lbl = egui::RichText::new(format!("{}×", fmt2(s as f64))).monospace();
                        if ui.selectable_label((*st.speed - s).abs() < 1e-4, lbl).clicked() {
                            *st.speed = s;
                        }
                    }
                });
        }

        if show_loop {
            loop_toggle(ui, st.looping);
        }
    });

    changed
}

/// Status icon+color glyph used in the Project Tree, Study cards, and tables (never color alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusGlyph {
    Ok,
    Running,
    Stale,
    Warning,
    Error,
    Inactive,
}

/// Paints a small 12 px status glyph (check, spinning/active ring, amber triangle, red cross, or hollow ring).
pub fn paint_status_glyph(painter: &egui::Painter, center: Pos2, status: StatusGlyph, dark: bool) {
    use super::theme;
    let r = Rect::from_center_size(center, Vec2::splat(12.0));
    match status {
        StatusGlyph::Ok => icons::paint(painter, r, ui::CHECK, theme::success(dark)),
        StatusGlyph::Running => {
            painter.circle_stroke(center, 4.5, Stroke::new(1.5, theme::accent(dark)));
            painter.circle_filled(center, 1.8, theme::accent(dark));
        }
        StatusGlyph::Stale => {
            painter.circle_stroke(center, 4.2, Stroke::new(1.3, theme::warn(dark)));
        }
        StatusGlyph::Warning => icons::paint(painter, r, ui::WARNING, theme::warn(dark)),
        StatusGlyph::Error => icons::paint(painter, r, ui::ERROR, theme::error(dark)),
        StatusGlyph::Inactive => {
            painter.circle_stroke(center, 3.8, Stroke::new(1.1, theme::ink_muted(dark)));
        }
    }
}

/// Computes the unobstructed free rectangle inside a canvas `stage_rect` after accounting for a
/// floating left Project Tree (`W_TREE + 20`) and/or floating right Inspector (`W_INSPECTOR + 20`).
pub fn free_canvas_rect(stage_rect: Rect, floating_tree_open: bool, floating_inspector_open: bool) -> Rect {
    use super::theme;
    let prefs = theme::prefs();
    let left_pad = if floating_tree_open && prefs.tree_layout == theme::PanelLayout::Floating {
        theme::W_TREE + 20.0
    } else {
        12.0
    };
    let right_pad = if floating_inspector_open && prefs.inspector == theme::InspectorPlacement::Right {
        theme::W_INSPECTOR + 20.0
    } else {
        12.0
    };
    let left_extra = if floating_inspector_open && prefs.inspector == theme::InspectorPlacement::ByTree {
        theme::W_INSPECTOR + 12.0
    } else {
        0.0
    };
    let min_x = (stage_rect.left() + left_pad + left_extra).min(stage_rect.center().x);
    let max_x = (stage_rect.right() - right_pad).max(min_x + 80.0);
    Rect::from_min_max(
        Pos2::new(min_x, stage_rect.top() + 12.0),
        Pos2::new(max_x, (stage_rect.bottom() - 12.0).max(stage_rect.top() + 60.0)),
    )
}

/// Bordered card container used on Study, Optimize, Home, and Results pages (`panel_fill`, 1 px
/// border, `theme::r_lg()` radius, 14 px semibold header).
pub fn card<R>(
    ui: &mut egui::Ui,
    title: &str,
    subtitle: Option<&str>,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<R> {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let pad = (theme::pad() + 2.0).round() as i8;
    egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::r_lg())
        .inner_margin(egui::Margin::same(pad))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.set_min_width(ui.available_width());
                if !title.is_empty() {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        ui.label(theme::semibold(title).size(14.0).color(theme::ink_primary(dark)));
                        if let Some(sub) = subtitle {
                            ui.label(egui::RichText::new(sub).size(11.5).color(theme::ink_muted(dark)));
                        }
                    });
                    ui.add_space(theme::gap());
                }
                add_contents(ui)
            })
            .inner
        })
}

/// Compact inspector/page section title with optional right-aligned count/badge and subtle rule.
pub fn section_header(ui: &mut egui::Ui, title: &str, badge: Option<&str>) {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(theme::semibold(title).size(12.0).color(theme::ink_primary(dark)));
        if let Some(b) = badge {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(egui::RichText::new(b).size(11.0).monospace().color(theme::ink_muted(dark)));
            });
        }
    });
    let r = ui.available_rect_before_wrap();
    ui.painter().hline(r.x_range(), r.top(), Stroke::new(1.0, theme::border_subtle(dark)));
    ui.add_space(4.0);
}

/// Centered one-sentence empty state with a primary action button (`true` if clicked).
pub fn empty_state_cta(
    ui: &mut egui::Ui,
    icon: icons::Icon,
    headline: &str,
    detail: &str,
    cta_label: Option<&str>,
) -> bool {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let mut clicked = false;
    ui.vertical_centered(|ui| {
        ui.add_space(28.0);
        let (ir, _) = ui.allocate_exact_size(Vec2::splat(32.0), egui::Sense::hover());
        icons::paint_duotone(ui.painter(), ir, icon, theme::accent(dark));
        ui.add_space(8.0);
        ui.label(theme::semibold(headline).size(14.0).color(theme::ink_primary(dark)));
        if !detail.is_empty() {
            ui.add_space(4.0);
            ui.label(egui::RichText::new(detail).size(12.5).color(theme::ink_muted(dark)));
        }
        if let Some(cta) = cta_label {
            ui.add_space(12.0);
            let bg = theme::solid_accent_bg(dark);
            let ink = theme::on_solid(bg);
            if ui
                .add(
                    egui::Button::new(theme::semibold(cta).size(12.5).color(ink))
                        .fill(bg)
                        .corner_radius(theme::r_sm())
                        .min_size(Vec2::new(110.0, theme::ctl_h() + 4.0)),
                )
                .clicked()
            {
                clicked = true;
            }
        }
    });
    clicked
}

/// Collapsible Results 3D filter card (`Slices`, `Iso-surface`, `Streamlines`, `Vectors`,
/// `Particles`, `Section`, `Deformation`, `Render mode`, `Parts tree`).
/// Returns `true` if the toggle switch changed.
pub fn filter_card(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    icon: icons::Icon,
    title: &str,
    enabled: &mut bool,
    default_open: bool,
    add_body: impl FnOnce(&mut egui::Ui),
) -> bool {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let id = ui.make_persistent_id(id_salt);
    let open_id = id.with("open");
    let mut open = ui.ctx().data_mut(|d| d.get_temp::<bool>(open_id)).unwrap_or(default_open);
    let mut toggled = false;

    egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, if *enabled { theme::sel_line(dark) } else { theme::border_subtle(dark) }))
        .corner_radius(theme::r_md())
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                // Disclosure + icon + title (clicking toggles collapse)
                let chev = if open { ui::CHEVRON_DOWN } else { ui::CHEVRON_RIGHT };
                let ic_col = if *enabled { theme::accent(dark) } else { theme::ink_muted(dark) };
                let hdr_resp = ui
                    .horizontal(|ui| {
                        icons::show(ui, chev, 11.0, theme::ink_muted(dark));
                        icons::show(ui, icon, 14.0, ic_col);
                        ui.label(
                            theme::semibold(title)
                                .size(12.5)
                                .color(if *enabled { theme::ink_primary(dark) } else { theme::ink_secondary(dark) }),
                        );
                    })
                    .response
                    .interact(egui::Sense::click());
                if hdr_resp.clicked() {
                    open = !open;
                    ui.ctx().data_mut(|d| d.insert_temp(open_id, open));
                }

                // Right-aligned pill switch
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let (sw_rect, sw_resp) = ui.allocate_exact_size(Vec2::new(28.0, 15.0), egui::Sense::click());
                    let bg = if *enabled { theme::solid_accent_bg(dark) } else { theme::well_fill(dark) };
                    ui.painter().rect(
                        sw_rect,
                        7.5,
                        bg,
                        Stroke::new(1.0, if *enabled { bg } else { theme::border_default(dark) }),
                        StrokeKind::Inside,
                    );
                    let knob_x = if *enabled { sw_rect.right() - 7.5 } else { sw_rect.left() + 7.5 };
                    let knob_c = if *enabled { theme::on_solid(bg) } else { theme::ink_muted(dark) };
                    ui.painter().circle_filled(Pos2::new(knob_x, sw_rect.center().y), 5.0, knob_c);
                    if sw_resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                        *enabled = !*enabled;
                        toggled = true;
                        if *enabled {
                            open = true;
                            ui.ctx().data_mut(|d| d.insert_temp(open_id, true));
                        }
                    }
                });
            });

            if open {
                ui.add_space(5.0);
                let r = ui.available_rect_before_wrap();
                ui.painter().hline(r.x_range(), r.top(), Stroke::new(1.0, theme::border_subtle(dark)));
                ui.add_space(5.0);
                add_body(ui);
            }
        });
    toggled
}

/// Clean chart card container used across Results Plots, Optimization, and Domain Viewers.
pub fn chart_card<R>(
    ui: &mut egui::Ui,
    title: &str,
    unit: Option<&str>,
    add_header_right: impl FnOnce(&mut egui::Ui),
    add_body: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<R> {
    chart_card_with(ui, title, unit, &mut (), |ui, _| add_header_right(ui), |ui, _| add_body(ui))
}

/// [`chart_card`] whose header controls and body both edit `state` (they run one after the other,
/// so both may borrow it mutably).
pub fn chart_card_with<S: ?Sized, R>(
    ui: &mut egui::Ui,
    title: &str,
    unit: Option<&str>,
    state: &mut S,
    add_header_right: impl FnOnce(&mut egui::Ui, &mut S),
    add_body: impl FnOnce(&mut egui::Ui, &mut S) -> R,
) -> egui::InnerResponse<R> {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let rect_id = card_rect_slot(ui);
    let shown = egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::r_md())
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.set_min_width(ui.available_width());
                card_header(
                    ui,
                    title,
                    |ui| {
                        ui.label(theme::semibold(title).size(12.5).color(theme::ink_primary(dark)));
                        if let Some(u) = unit.filter(|u| !u.is_empty()) {
                            ui.add_space(6.0);
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(u).monospace().size(11.0).color(theme::ink_muted(dark)),
                                )
                                .truncate(),
                            )
                            .on_hover_text(u);
                        }
                    },
                    state,
                    add_header_right,
                );
                ui.add_space(4.0);
                add_body(ui, state)
            })
            .inner
        });
    ui.ctx().data_mut(|d| d.insert_temp(rect_id, shown.response.rect));
    shown
}

/// Header row of a card: the title on the left and the controls right-aligned beside it. When the
/// controls would not fit beside the title (their width is the one measured on the previous
/// frame), they go on a row of their own under the title, so they never paint over it.
fn card_header<S: ?Sized>(
    ui: &mut egui::Ui,
    title: &str,
    add_title: impl FnOnce(&mut egui::Ui),
    state: &mut S,
    add_right: impl FnOnce(&mut egui::Ui, &mut S),
) {
    let id = ui.make_persistent_id(("card_header_w", title));
    let prev_w: f32 = ui.ctx().data(|d| d.get_temp(id)).unwrap_or(0.0);
    let avail = ui.available_width();
    let mut right = Some(add_right);
    ui.horizontal(|ui| {
        let reserve = if prev_w > 0.0 { prev_w + 16.0 } else { 0.0 };
        let max_title_w = (avail - reserve).max(80.0);
        let title_resp = ui.allocate_ui_with_layout(
            Vec2::new(max_title_w, ui.spacing().interact_size.y),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.set_max_width(max_title_w);
                add_title(ui);
            },
        );
        let title_w = title_resp.response.rect.width();
        if title_w + 16.0 + prev_w <= avail + 0.5 && let Some(f) = right.take() {
            let w = ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| f(ui, state)).response.rect;
            let w = w.width();
            if (w - prev_w).abs() > 0.5 {
                ui.ctx().data_mut(|d| d.insert_temp(id, w));
                ui.ctx().request_discard("card header width");
            }
        }
    });
    if let Some(f) = right.take() {
        let w = ui.horizontal_wrapped(|ui| f(ui, state)).response.rect.width();
        if (w - prev_w).abs() > 0.5 {
            ui.ctx().data_mut(|d| d.insert_temp(id, w));
        }
    }
}

/// Clean table header row (`panel_alt_fill` background, 1 px bottom rule, no zebra stripes).
pub fn clean_table_header(ui: &mut egui::Ui, cols: &[(&str, f32, bool)]) {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let h = theme::row_h();
    let total_w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(total_w, h), egui::Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius { nw: theme::r_sm(), ne: theme::r_sm(), sw: 0, se: 0 }, theme::panel_alt_fill(dark));
    ui.painter().hline(rect.x_range(), rect.bottom() - 0.5, Stroke::new(1.0, theme::border_default(dark)));
    let mut x = rect.left() + 8.0;
    for &(label, w, right_align) in cols {
        let g = ui.painter().layout_no_wrap(label.into(), theme::font_medium(11.5), theme::ink_secondary(dark));
        let tx = if right_align { (x + w - g.size().x - 6.0).max(x) } else { x };
        ui.painter().galley(Pos2::new(tx, rect.center().y - g.size().y * 0.5), g, theme::ink_secondary(dark));
        x += w;
    }
}

/// Paints a studio vertical backdrop gradient (`vp_bg` -> `vp_bg_bottom`) or flat backdrop according
/// to `theme::prefs().vp_backdrop`.
pub fn paint_viewport_backdrop(painter: &egui::Painter, rect: Rect, dark: bool) {
    use super::theme;
    let top = theme::vp_bg(dark);
    if theme::prefs().vp_backdrop == theme::VpBackdrop::Flat {
        painter.rect_filled(rect, 0.0, top);
        return;
    }
    let bot = theme::vp_bg_bottom(dark);
    let mut mesh = egui::Mesh::default();
    let tl = mesh.vertices.len() as u32;
    mesh.colored_vertex(rect.left_top(), top);
    mesh.colored_vertex(rect.right_top(), top);
    mesh.colored_vertex(rect.right_bottom(), bot);
    mesh.colored_vertex(rect.left_bottom(), bot);
    mesh.add_triangle(tl, tl + 1, tl + 2);
    mesh.add_triangle(tl, tl + 2, tl + 3);
    painter.add(Shape::mesh(mesh));
}

/// One KPI tile rendered by [`kpi_strip`].
pub struct KpiItem<'a> {
    pub label: &'a str,
    pub value: String,
    pub unit: &'a str,
    pub note: Option<(&'a str, Option<Color32>)>,
}

impl<'a> KpiItem<'a> {
    pub fn new(label: &'a str, value: impl Into<String>, unit: &'a str) -> Self {
        Self { label, value: value.into(), unit, note: None }
    }

    pub fn with_note(mut self, note: &'a str, color: Option<Color32>) -> Self {
        self.note = Some((note, color));
        self
    }
}

/// Renders an equal-width horizontal row of KPI metric tiles (`panel_fill`, 1 px border, `r_md()`,
/// muted uppercase/sentence label, bold tabular value + unit, optional status/limit caption).
pub fn kpi_strip(ui: &mut egui::Ui, items: &[KpiItem<'_>]) {
    use super::theme;
    if items.is_empty() {
        return;
    }
    let dark = ui.visuals().dark_mode;
    let gap = 8.0;
    // inside a horizontal scroll area the available width exceeds the visible one
    let avail = ui.available_width().min(ui.clip_rect().right() - ui.cursor().left()).max(0.0);
    let cols = items.len().min((((avail + gap) / (132.0 + gap)).floor() as usize).max(1));
    // 2 pt: the tile's outline
    let tile_w = ((avail - gap * (cols.saturating_sub(1) as f32)) / cols as f32 - 2.0).max(100.0);

    for row in items.chunks(cols) {
        let any_note = row.iter().any(|it| it.note.is_some());
        let min_inner_h = if any_note { 50.0 } else { 36.0 };
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for item in row {
                egui::Frame::new()
                    .fill(theme::panel_fill(dark))
                    .stroke(Stroke::new(1.0, theme::border_default(dark)))
                    .corner_radius(theme::r_md())
                    .inner_margin(egui::Margin::symmetric(10, 7))
                    .show(ui, |ui| {
                        ui.set_min_width((tile_w - 20.0).max(80.0));
                        ui.set_max_width((tile_w - 20.0).max(80.0));
                        ui.set_min_height(min_inner_h);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 2.0;
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(item.label)
                                        .size(11.0)
                                        .color(theme::ink_muted(dark)),
                                )
                                .truncate(),
                            );
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(&item.value)
                                            .monospace()
                                            .strong()
                                            .size(16.0)
                                            .color(theme::ink_primary(dark)),
                                    )
                                    .truncate(),
                                );
                                if !item.unit.is_empty() {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(item.unit)
                                                .size(11.5)
                                                .color(theme::ink_muted(dark)),
                                        )
                                        .truncate(),
                                    );
                                }
                            });
                            if let Some((note, col)) = item.note {
                                let mut rt = egui::RichText::new(note)
                                    .size(theme::FONT_MIN)
                                    .color(col.unwrap_or_else(|| theme::ink_muted(dark)));
                                if note.bytes().any(|b| b.is_ascii_digit()) {
                                    rt = rt.monospace();
                                }
                                ui.add(egui::Label::new(rt).truncate());
                            }
                        });
                    });
            }
        });
        ui.add_space(6.0);
    }
}

/// Bordered visualization card with a subtle `panel_alt_fill` header bar (title, optional muted
/// subtitle, right-aligned header controls) and a crisp bordered body for schematics, 2D maps,
/// waveforms, or 3D canvases.
pub fn viz_card<R>(
    ui: &mut egui::Ui,
    title: &str,
    subtitle: Option<&str>,
    add_header_right: impl FnOnce(&mut egui::Ui),
    add_body: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<R> {
    viz_card_with(ui, title, subtitle, &mut (), |ui, _| add_header_right(ui), |ui, _| add_body(ui))
}

/// [`viz_card`] whose header controls and body both edit `state` (they run one after the other,
/// so both may borrow it mutably).
pub fn viz_card_with<S: ?Sized, R>(
    ui: &mut egui::Ui,
    title: &str,
    subtitle: Option<&str>,
    state: &mut S,
    add_header_right: impl FnOnce(&mut egui::Ui, &mut S),
    add_body: impl FnOnce(&mut egui::Ui, &mut S) -> R,
) -> egui::InnerResponse<R> {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let rect_id = card_rect_slot(ui);
    let shown = egui::Frame::new()
        .fill(theme::panel_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .corner_radius(theme::r_md())
        .inner_margin(egui::Margin::ZERO)
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.set_min_width(ui.available_width());
                egui::Frame::new()
                    .fill(theme::panel_alt_fill(dark))
                    .corner_radius(CornerRadius { nw: theme::r_md(), ne: theme::r_md(), sw: 0, se: 0 })
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        card_header(
                            ui,
                            title,
                            |ui| {
                                ui.label(theme::semibold(title).size(12.5).color(theme::ink_primary(dark)));
                                if let Some(sub) = subtitle.filter(|s| !s.is_empty()) {
                                    ui.add_space(6.0);
                                    let mut rt = egui::RichText::new(sub).size(11.0).color(theme::ink_muted(dark));
                                    if sub.bytes().any(|b| b.is_ascii_digit()) {
                                        rt = rt.monospace();
                                    }
                                    ui.add(egui::Label::new(rt).truncate()).on_hover_text(sub);
                                }
                            },
                            state,
                            add_header_right,
                        );
                    });
                let sep = ui.available_rect_before_wrap();
                ui.painter().hline(sep.x_range(), sep.top(), Stroke::new(1.0, theme::border_subtle(dark)));
                egui::Frame::new().inner_margin(egui::Margin::same(8)).show(ui, |ui| add_body(ui, state)).inner
            })
            .inner
        });
    ui.ctx().data_mut(|d| d.insert_temp(rect_id, shown.response.rect));
    shown
}

/// Compact inline trend sparkline (e.g. for Summary table rows).
pub fn sparkline(ui: &mut egui::Ui, values: &[f64], width: f32, height: f32, color: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(width, height), egui::Sense::hover());
    if values.len() < 2 {
        return;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() {
        return;
    }
    let span = (hi - lo).abs();
    let max_pts = 48usize;
    let stride = (values.len() / max_pts).max(1);
    let mut pts: Vec<Pos2> = Vec::with_capacity(max_pts + 2);
    let inner = rect.shrink2(Vec2::new(2.0, 2.0));
    let n_last = (values.len() - 1).max(1) as f32;
    let mut i = 0usize;
    while i < values.len() {
        let v = values[i];
        if v.is_finite() {
            let x = inner.left() + (i as f32 / n_last) * inner.width();
            let norm = if span > 1e-18 { ((v - lo) / span) as f32 } else { 0.5 };
            let y = inner.bottom() - norm * inner.height();
            pts.push(Pos2::new(x, y));
        }
        if i + stride >= values.len() && i + 1 < values.len() {
            i = values.len() - 1;
        } else {
            i += stride;
        }
    }
    if pts.len() >= 2 {
        ui.painter().add(Shape::line(pts, Stroke::new(1.5, color)));
    }
}

/// Shared 42 px bottom transport bar (`theme::H_TRANSPORT`) wrapping [`playback_bar`] cleanly at
/// the bottom of any dedicated time-varying result viewer.
///
/// Call this **before** the viewer's main body / `ScrollArea` (matching `egui::Panel::bottom`
/// ordering) so the bar stays pinned cleanly along the bottom edge of the viewer.
pub fn bottom_transport_bar(ui: &mut egui::Ui, id_salt: &str, st: &mut PlaybackState<'_>) -> bool {
    bottom_transport_bar_with(ui, id_salt, st, |_| {})
}

/// [`bottom_transport_bar`] with more controls (a case selector) at its right end.
pub fn bottom_transport_bar_with(
    ui: &mut egui::Ui,
    id_salt: &str,
    st: &mut PlaybackState<'_>,
    extra: impl FnOnce(&mut egui::Ui),
) -> bool {
    use super::theme;
    let dark = ui.visuals().dark_mode;
    let mut changed = false;
    egui::Panel::bottom(egui::Id::unique(("vk_transport", id_salt)))
        .exact_size(theme::H_TRANSPORT)
        .show_separator_line(false)
        .frame(egui::Frame::new().fill(theme::panel_fill(dark)))
        .show(ui, |ui| {
            let r = ui.max_rect();
            ui.painter().hline(r.x_range(), r.top() + 0.5, Stroke::new(1.0, theme::border_default(dark)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(10.0);
                extra(ui);
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    ui.add_space(10.0);
                    changed = playback_bar(ui, st);
                });
            });
        });
    changed
}

/// Byte-budgeted LRU cache keyed by `K` so derived plot, FFT, streamline, and slice buffers
/// cannot grow RAM without bound.
pub struct ByteLruCache<K, V> {
    max_bytes: usize,
    used_bytes: usize,
    tick: u64,
    entries: HashMap<K, (V, usize, u64)>,
}

impl<K: Eq + std::hash::Hash + Clone, V> ByteLruCache<K, V> {
    pub fn new(max_bytes: usize) -> Self {
        Self { max_bytes: max_bytes.max(1), used_bytes: 0, tick: 0, entries: HashMap::new() }
    }

    pub fn get_touch(&mut self, key: &K) -> Option<&V> {
        let e = self.entries.get_mut(key)?;
        self.tick = self.tick.wrapping_add(1);
        e.2 = self.tick;
        Some(&e.0)
    }

    pub fn insert(&mut self, key: K, value: V, bytes: usize) {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if let Some((_, old_bytes, _)) = self.entries.insert(key, (value, bytes, t)) {
            self.used_bytes = self.used_bytes.saturating_sub(old_bytes);
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        while self.used_bytes > self.max_bytes && self.entries.len() > 1 {
            if let Some(evict_key) = self.entries.iter().min_by_key(|(_, (_, _, ts))| *ts).map(|(k, _)| k.clone()) {
                if let Some((_, removed_bytes, _)) = self.entries.remove(&evict_key) {
                    self.used_bytes = self.used_bytes.saturating_sub(removed_bytes);
                }
            } else {
                break;
            }
        }
    }

    pub fn get_or_insert_with(&mut self, key: K, build: impl FnOnce() -> V, size_of: impl Fn(&V) -> usize) -> &V {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if self.entries.contains_key(&key) {
            let e = self.entries.get_mut(&key).unwrap();
            e.2 = t;
            return &e.0;
        }
        let val = build();
        let bytes = size_of(&val).max(64);
        self.entries.insert(key.clone(), (val, bytes, t));
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        while self.used_bytes > self.max_bytes && self.entries.len() > 1 {
            if let Some(evict_key) = self
                .entries
                .iter()
                .filter(|(k, _)| **k != key)
                .min_by_key(|(_, (_, _, ts))| *ts)
                .map(|(k, _)| k.clone())
            {
                if let Some((_, removed, _)) = self.entries.remove(&evict_key) {
                    self.used_bytes = self.used_bytes.saturating_sub(removed);
                }
            } else {
                break;
            }
        }
        &self.entries.get(&key).unwrap().0
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    #[cfg(test)]
    pub fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
}

#[derive(Clone, Copy)]
struct ColBucket {
    min_idx: usize,
    min_pt: [f64; 2],
    max_idx: usize,
    max_pt: [f64; 2],
}

/// Emits up to `2 * cols` min/max envelope points ordered in time within each horizontal column.
pub fn bucket_minmax_emit<F>(
    range: std::ops::Range<usize>,
    x_lo: f64,
    x_hi: f64,
    cols: usize,
    eval: F,
    out: &mut Vec<[f64; 2]>,
) where
    F: Fn(usize) -> Option<[f64; 2]>,
{
    let n = range.end.saturating_sub(range.start);
    if n == 0 {
        return;
    }
    let cols = cols.max(1);
    if n <= 2 * cols {
        for i in range {
            if let Some(pt) = eval(i) {
                out.push(pt);
            }
        }
        return;
    }
    let span = x_hi - x_lo;
    if !(span.is_finite() && span > 0.0) {
        let mut lo: Option<(usize, [f64; 2])> = None;
        let mut hi: Option<(usize, [f64; 2])> = None;
        for i in range {
            let Some(pt) = eval(i) else { continue };
            if lo.is_none_or(|(_, p)| pt[1] < p[1]) {
                lo = Some((i, pt));
            }
            if hi.is_none_or(|(_, p)| pt[1] > p[1]) {
                hi = Some((i, pt));
            }
        }
        if let (Some((i0, p0)), Some((i1, p1))) = (lo, hi) {
            if i0 <= i1 {
                out.push(p0);
                if i1 != i0 {
                    out.push(p1);
                }
            } else {
                out.push(p1);
                out.push(p0);
            }
        }
        return;
    }
    let inv_span = (cols as f64) / span;
    let mut buckets: Vec<Option<ColBucket>> = vec![None; cols];
    for i in range {
        let Some(pt) = eval(i) else { continue };
        let b = (((pt[0] - x_lo) * inv_span).floor() as isize).clamp(0, (cols - 1) as isize) as usize;
        match &mut buckets[b] {
            Some(bk) => {
                if pt[1] < bk.min_pt[1] {
                    bk.min_idx = i;
                    bk.min_pt = pt;
                }
                if pt[1] > bk.max_pt[1] {
                    bk.max_idx = i;
                    bk.max_pt = pt;
                }
            }
            slot @ None => {
                *slot = Some(ColBucket { min_idx: i, min_pt: pt, max_idx: i, max_pt: pt });
            }
        }
    }
    for bk in buckets.into_iter().flatten() {
        if bk.min_idx <= bk.max_idx {
            out.push(bk.min_pt);
            if bk.max_idx != bk.min_idx {
                out.push(bk.max_pt);
            }
        } else {
            out.push(bk.max_pt);
            out.push(bk.min_pt);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt2_plain_values() {
        assert_eq!(fmt2(0.0), "0");
        assert_eq!(fmt2(-0.0), "0");
        assert_eq!(fmt2(1.0), "1");
        assert_eq!(fmt2(0.5), "0.5");
        assert_eq!(fmt2(1.234), "1.23");
        assert_eq!(fmt2(1.235_1), "1.24");
        assert_eq!(fmt2(-1.5), "-1.5");
        assert_eq!(fmt2(1234.567), "1234.57");
        assert_eq!(fmt2(0.01), "0.01");
        assert_eq!(fmt2(-0.03), "-0.03");
    }

    #[test]
    fn fmt2_scientific_ends() {
        assert_eq!(fmt2(0.003_4), "3.4e-3");
        assert_eq!(fmt2(-0.003_4), "-3.4e-3");
        assert_eq!(fmt2(1e-12), "1e-12");
        assert_eq!(fmt2(-1e-300), "-1e-300");
        assert_eq!(fmt2(123_456.0), "1.23e5");
        assert_eq!(fmt2(1e5), "1e5");
        assert_eq!(fmt2(-2.5e9), "-2.5e9");
    }

    #[test]
    fn fmt2_rounding_at_the_notation_switch() {
        // would print as 100000 without switching notation
        assert_eq!(fmt2(99_999.999), "1e5");
        assert_eq!(fmt2(99_999.996), "1e5");
        assert_eq!(fmt2(99_999.99), "99999.99");
        // 0.00999 is below the plain range: scientific, never "0" or "0.01" with a wrong digit
        assert_eq!(fmt2(0.009_99), "9.99e-3");
        assert_eq!(fmt2(0.009_999_9), "1e-2");
        // a value that rounds to a whole number loses its decimals
        assert_eq!(fmt2(2.999), "3");
        assert_eq!(fmt2(-2.999), "-3");
    }

    #[test]
    fn fmt2_non_finite() {
        assert_eq!(fmt2(f64::NAN), "–");
        assert_eq!(fmt2(f64::INFINITY), "∞");
        assert_eq!(fmt2(f64::NEG_INFINITY), "-∞");
    }

    #[test]
    fn fmt_time_picks_the_unit() {
        assert_eq!(fmt_time(0.0), "0 s");
        assert_eq!(fmt_time(2.5), "2.5 s");
        assert_eq!(fmt_time(1234.5), "1234.5 s");
        assert_eq!(fmt_time(0.012_5), "12.5 ms");
        assert_eq!(fmt_time(-0.012_5), "-12.5 ms");
        assert_eq!(fmt_time(3.4e-6), "3.4 µs");
        assert_eq!(fmt_time(2e-9), "2 ns");
        assert_eq!(fmt_time(1e-12), "1e-12 s");
        assert_eq!(fmt_time(f64::NAN), "– s");
    }

    #[test]
    fn timeline_format_is_fixed_width_and_unit() {
        let tf = TimeFormat::for_span(0.0, 1.5, 151);
        assert_eq!(tf.fmt_progress(0.0, 1.5), "0.00 / 1.50 s");
        assert_eq!(tf.fmt_progress(0.01, 1.5), "0.01 / 1.50 s");
        assert_eq!(tf.fmt_progress(1.5, 1.5), "1.50 / 1.50 s");

        let ms = TimeFormat::for_span(0.0, 0.05, 51);
        assert_eq!(ms.fmt_progress(0.0, 0.05), " 0.00 / 50.00 ms");
        assert_eq!(ms.fmt_progress(0.005, 0.05), " 5.00 / 50.00 ms");
        assert_eq!(ms.fmt_progress(0.05, 0.05), "50.00 / 50.00 ms");
        assert_eq!(ms.fmt_progress(0.0, 0.05).len(), ms.fmt_progress(0.05, 0.05).len());

        assert_eq!(fmt_frame_progress(0, 120), "  1 / 120");
        assert_eq!(fmt_frame_progress(9, 120), " 10 / 120");
        assert_eq!(fmt_frame_progress(119, 120), "120 / 120");

        assert_eq!(fmt_live(-1e-16, 10.0), "0.00");
        assert_eq!(fmt_live(12.3, 20.0), "12.30");
        assert_eq!(fmt_live(-0.0001, 10.0), "0.00");
    }

    #[test]
    fn lengths_and_scale_bars() {
        assert_eq!(fmt_length(0.0), "0 m");
        assert_eq!(fmt_length(2.5), "2.5 m");
        assert_eq!(fmt_length(0.0125), "12.5 mm");
        assert_eq!(fmt_length(3.4e-6), "3.4 µm");
        assert_eq!(nice_length(0.37), 0.2);
        assert_eq!(nice_length(7.0), 5.0);
        assert_eq!(nice_length(1.9), 1.0);
        assert_eq!(nice_length(0.0), 1.0);
    }

    #[test]
    fn fmt_unit_and_friends() {
        assert_eq!(fmt_unit(12.5, "V"), "12.5 V");
        assert_eq!(fmt_unit(12.5, ""), "12.5");
        assert_eq!(fmt_unit(12.5, "-"), "12.5");
        assert_eq!(fmt_unit(0.001, "s"), "1 ms");
        assert_eq!(fmt_unit(90.0, "°"), "90°");
        assert_eq!(fmt_unit(12.345, "%"), "12.35 %");
        assert_eq!(fmt_deg(-45.678), "-45.68°");
        assert_eq!(fmt_pct(3.0), "3 %");
    }

    #[test]
    fn fmt_tick_keeps_fine_grids_distinct() {
        assert_eq!(fmt_tick(0.5, 0.5), "0.5");
        assert_eq!(fmt_tick(1234.0, 100.0), "1234");
        assert_eq!(fmt_tick(0.0, 0.001), "0");
        // finer than 0.01 around a macro value: decimals of the grid so neighboring ticks stay distinct
        assert_eq!(fmt_tick(0.501, 0.001), "0.501");
        assert_eq!(fmt_tick(0.502, 0.001), "0.502");
        // small-signal plots use scientific notation instead of 0.000000125
        assert_eq!(fmt_tick(0.0005, 0.0001), "5e-4");
        assert_eq!(fmt_tick(1.25e-7, 1e-8), "1.25e-7");
        assert_eq!(fmt_tick(1.001e-4, 1e-7), "1.001e-4");
    }

    #[test]
    fn fmt_tick_follows_the_step() {
        assert_eq!(fmt_tick(24.2, 0.2), "24.2");
        assert_eq!(fmt_tick(24.25, 0.25), "24.25");
        assert_eq!(fmt_tick(400.02, 0.02), "400.02");
        assert_eq!(fmt_tick(120_000.0, 10_000.0), "1.2e5");
        assert_eq!(fmt_tick(100_100.0, 100.0), "1.001e5");
        assert_eq!(fmt_tick(1e-17, 0.5), "0");
        // solver noise on a constant: enough decimals to tell the ticks apart
        assert_ne!(fmt_tick(24.0, 5e-10), fmt_tick(24.000_000_000_5, 5e-10));
    }

    #[test]
    fn plurals() {
        assert_eq!(plural(1, "case"), "1 case");
        assert_eq!(plural(0, "case"), "0 cases");
        assert_eq!(plural_with(2, "mesh", "meshes"), "2 meshes");
    }

    #[test]
    fn legend_takes_the_emptiest_corner() {
        assert_eq!(legend_corner([0, 0, 0, 0]), Corner::RightTop);
        assert_eq!(legend_corner([5, 0, 3, 1]), Corner::LeftTop);
        assert_eq!(legend_corner([5, 4, 3, 1]), Corner::LeftBottom);
        let mut near = [0; 4];
        // a rising line passes the lower left and upper right corners
        count_near(&mut near, &[[0.0, 0.0], [1.0, 1.0]], [0.0, 0.0], [1.0, 1.0]);
        assert!(near[0] > 0 && near[3] > 0 && near[1] == 0 && near[2] == 0);
        assert_eq!(legend_corner(near), Corner::LeftTop);
    }

    #[test]
    fn chart_csv_shares_the_x_column() {
        let s = |name: &str, pts: Vec<[f64; 2]>| ChartSeries {
            name: name.into(),
            unit: "V".into(),
            pts: std::sync::Arc::new(pts),
        };
        let a = s("a", vec![[0.0, 1.0], [1.0, 2.0]]);
        let b = s("b, c", vec![[0.0, 3.0], [1.0, 4.0]]);
        assert_eq!(chart_csv(("t", "s"), &[a, b]), "t [s],a [V],\"b, c [V]\"\n0,1,3\n1,2,4\n");
        let a = s("a", vec![[0.0, 1.0]]);
        let b = s("b", vec![[2.0, 3.0], [4.0, 5.0]]);
        assert_eq!(chart_csv(("t", "s"), &[a, b]), "t [s],a [V],t [s],b [V]\n0,1,2,3\n,,4,5\n");
    }

    #[test]
    fn tick_steps_give_3_to_7_ticks() {
        for (lo, hi) in [(0.0, 1e6), (23.9, 24.1), (399.6, 400.4), (-36.0, 23.0), (0.0, 0.4)] {
            for intervals in 2..=6 {
                let step = tick_step(lo, hi, intervals).unwrap();
                let m = step / 10f64.powf(step.log10().floor());
                assert!([1.0, 2.0, 5.0].iter().any(|n| (m - n).abs() < 1e-6), "step {step}");
                let (a, b) = multiples(lo, hi, step);
                assert!((3..=7).contains(&(b - a + 1)), "{lo}..{hi} / {intervals}: {} ticks", b - a + 1);
                let mut labels: Vec<String> = (a..=b).map(|k| fmt_tick(k as f64 * step, step)).collect();
                labels.dedup();
                assert_eq!(labels.len() as i64, b - a + 1, "{lo}..{hi}: {labels:?}");
            }
        }
        assert_eq!(tick_step(1.0, 1.0, 4), None);
    }

    #[test]
    fn large_legends_go_below_the_plot() {
        assert!(!needs_key_strip(2, 80.0, [600.0, 300.0], false));
        assert!(needs_key_strip(4, 260.0, [500.0, 200.0], false));
        assert!(needs_key_strip(6, 60.0, [400.0, 250.0], false));
        assert!(!needs_key_strip(1, 900.0, [100.0, 100.0], false));
        assert_eq!(wrap_keys(&[50.0, 50.0, 500.0], 160.0), vec![(0, 0.0), (0, 78.0), (1, 0.0)]);
    }

    #[test]
    fn log_ticks() {
        assert_eq!(log_tick(-3.0), "1e-3");
        assert_eq!(log_tick(2.0), "1e2");
        assert_eq!(log_tick(2.0f64.log10()), "2");
    }

    #[test]
    fn orbit_projection_basis_and_modes() {
        let (r, u, e) = orbit_basis(0.7, 0.35);
        let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        assert!((dot(r, r) - 1.0).abs() < 1e-6);
        assert!((dot(u, u) - 1.0).abs() < 1e-6);
        assert!((dot(e, e) - 1.0).abs() < 1e-6);
        assert!(dot(r, u).abs() < 1e-6);
        assert!(dot(r, e).abs() < 1e-6);
        assert!(dot(u, e).abs() < 1e-6);
        // Right-handed: r × u = e
        let rxu = [r[1] * u[2] - r[2] * u[1], r[2] * u[0] - r[0] * u[2], r[0] * u[1] - r[1] * u[0]];
        assert!((rxu[0] - e[0]).abs() < 1e-6 && (rxu[1] - e[1]).abs() < 1e-6 && (rxu[2] - e[2]).abs() < 1e-6);

        let sc = Pos2::new(200.0, 150.0);
        let p = OrbitProjection::perspective(0.7, 0.35, [1.0, 2.0, 3.0], 0.5, 3.2, 100.0, sc);
        let c = p.project_clamped([1.0, 2.0, 3.0], 0.25);
        assert!((c[0] - sc.x).abs() < 1e-5 && (c[1] - sc.y).abs() < 1e-5 && c[2].abs() < 1e-5);
        // Point behind camera is clipped by project_checked
        let behind = [1.0 + e[0] * 10.0, 2.0 + e[1] * 10.0, 3.0 + e[2] * 10.0];
        assert!(p.project_checked(behind, 0.2).is_none());

        let ortho = OrbitProjection::ortho([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3], 10.0, sc);
        let q = ortho.project_checked([2.0, 3.0, 100.0], 0.1).unwrap();
        assert!((q.x - (sc.x + 20.0)).abs() < 1e-5);
        assert!((q.y - (sc.y - 30.0)).abs() < 1e-5);
    }
}

/// Native "save as" dialog with one file type filter and a default file name; `None` when cancelled.
pub fn save_dialog(
    filter: impl Into<String>,
    exts: &[impl ToString],
    default_name: impl Into<String>,
) -> Option<PathBuf> {
    rfd::FileDialog::new().add_filter(filter, exts).set_file_name(default_name).save_file()
}

/// Combo box of the colormap of an optional choice: `None` (shown as `auto_label`) or one of the maps.
pub fn colormap_option_combo(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    width: f32,
    auto_label: &str,
    cmap: &mut Option<omp::colormap::Colormap>,
) {
    let cur = cmap.map(|c| c.label()).unwrap_or(auto_label);
    egui::ComboBox::from_id_salt(id_salt).selected_text(cur).width(width).show_ui(ui, |ui| {
        ui.selectable_value(cmap, None, auto_label);
        for c in omp::colormap::Colormap::ALL {
            ui.selectable_value(cmap, Some(c), c.label());
        }
    });
}

/// Combo box of the colormap of a [`ColorScaleCfg`]: the automatic choice (shown as `auto_label`)
/// or one of the maps; `width` is left to the combo box when `None`.
pub fn scale_cmap_combo(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    width: Option<f32>,
    auto_label: &str,
    cfg: &mut ColorScaleCfg,
) {
    let cur = if cfg.auto_cmap { auto_label } else { cfg.cmap.name() };
    let mut combo = egui::ComboBox::from_id_salt(id_salt).selected_text(cur);
    if let Some(w) = width {
        combo = combo.width(w);
    }
    combo.show_ui(ui, |ui| {
        if ui.selectable_label(cfg.auto_cmap, auto_label).clicked() {
            cfg.auto_cmap = true;
        }
        for c in wbm::render::Colormap::ALL {
            if ui.selectable_label(!cfg.auto_cmap && cfg.cmap == c, c.name()).clicked() {
                cfg.auto_cmap = false;
                cfg.cmap = c;
            }
        }
    });
}

/// Whether the window whose open flag is stored under `id` in the context data is open.
pub fn window_open(ctx: &egui::Context, id: egui::Id) -> bool {
    ctx.data(|d| d.get_temp::<bool>(id)).unwrap_or(false)
}

/// Stores the open flag of a window under `id` and repaints.
pub fn set_window_open(ctx: &egui::Context, id: egui::Id, open: bool) {
    ctx.data_mut(|d| d.insert_temp(id, open));
    ctx.request_repaint();
}

/// Hash of one value (a tuple hashes its fields in order), used as an in-memory cache key.
pub fn hash_value<T: std::hash::Hash + ?Sized>(v: &T) -> u64 {
    hash_with(|h| v.hash(h))
}

/// Hash of whatever `f` feeds into the hasher, used as an in-memory cache key.
pub fn hash_with(f: impl FnOnce(&mut std::collections::hash_map::DefaultHasher)) -> u64 {
    use std::hash::Hasher;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    f(&mut h);
    h.finish()
}

