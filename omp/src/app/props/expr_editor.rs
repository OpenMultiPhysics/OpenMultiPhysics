//! Numeric, unit, and expression editing helpers plus the shared Expression Editor modal
//! (used by component attributes, Vec3 expressions, and optimization/MC measurement expressions).

use super::super::icons::{self, ui as ic};
use super::super::{detach, numfield, theme, viewkit};
use eframe::egui::{self, Color32, RichText};
use omp::expr::{self, Check, Tok, Verdict};
use omp::model::{CaseSetup, FnSpec, Project};
use omp::opt::kpi::check_measurement_expr;
use omp::opt::schema::{DesignVar, Distribution, McSetup, OptSetup, UncertainVar, VarKind};
use std::collections::BTreeMap;

/// Attaches a wrapped hoverover info tooltip (`max_width = 380 px`) to `resp` when `help` is non-empty.
/// Invalid `numfield` responses clear `Flags::ENABLED`, so `on_hover_ui` does not double-stack over
/// range-validation error tooltips.
pub(in crate::app) fn attach_help(resp: egui::Response, help: &str) -> egui::Response {
    if help.is_empty() {
        resp
    } else {
        resp.on_hover_ui(|ui| {
            ui.set_max_width(380.0);
            ui.label(help);
        })
    }
}

/// Number editor: drag or type. Typed values may use scientific notation (`1e-6`, `2.5E-8`, `1x10^-6`);
/// small and large values are shown the same way, so values like 1e-9 are not rounded to 0.
pub(in crate::app) fn num_edit(ui: &mut egui::Ui, v: &mut f64) -> bool {
    num_edit_range(ui, v, f64::NEG_INFINITY, f64::INFINITY)
}

/// [`num_edit`] returning the `DragValue` response so callers can attach hover tooltips.
pub(super) fn num_edit_resp(ui: &mut egui::Ui, v: &mut f64) -> egui::Response {
    let speed = (v.abs() * 0.01).max(1e-4);
    numfield::bounded_sci(ui, v, f64::NEG_INFINITY, f64::INFINITY, speed)
}

/// Number editor that shows the stored value `v` as `a·v + b` (a display unit of the attribute's unit
/// family, see [`display_affine`]) and writes typed / dragged values back through the inverse map. The
/// drag speed scales with the displayed value (and with `a` for the minimum speed). With the identity
/// map `v` is edited directly, so there is no rounding drift when the display unit is the stored one.
pub(super) fn num_edit_aff(ui: &mut egui::Ui, v: &mut f64, a: f64, b: f64) -> egui::Response {
    num_edit_aff_ms(ui, v, a, b, 1e-4)
}

/// [`num_edit_aff`] with the minimum drag speed `min_speed` given in the stored unit.
pub(super) fn num_edit_aff_ms(ui: &mut egui::Ui, v: &mut f64, a: f64, b: f64, min_speed: f64) -> egui::Response {
    numfield::checked_aff(ui, v, a, b, min_speed, f64::NEG_INFINITY, f64::INFINITY, false)
}

/// `(a, b)` with `shown = a · stored + b` for the stored `base_unit` and the chosen `display_unit`
/// (empty = the stored unit); identity when the units are not convertible.
pub fn display_affine(base_unit: &str, display_unit: &str) -> (f64, f64) {
    if display_unit.is_empty() { (1.0, 0.0) } else { omp::units::affine(base_unit, display_unit) }
}

/// Name of the unit values are shown in: `display_unit` when it is a valid alternative of `base_unit`,
/// otherwise `base_unit` itself.
pub fn shown_unit(base_unit: &str, display_unit: &str) -> String {
    let alts = omp::units::alternatives(base_unit);
    if !display_unit.is_empty() && alts.contains(&display_unit) {
        display_unit.to_string()
    } else {
        base_unit.to_string()
    }
}

/// Compact unit dropdown replacing the static unit label of an input. Offers
/// `units::alternatives(base_unit)`; units without alternatives (dimensionless, compound, unknown) keep a
/// plain weak label. `display_unit` is the chosen unit, empty = the stored `base_unit` (choosing the
/// stored unit clears it again). Returns true when the choice changed. Does not touch any value, so
/// the caller keeps the stored value and only changes what it is shown as.
pub fn unit_selector(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    base_unit: &str,
    display_unit: &mut String,
) -> bool {
    let alts = omp::units::alternatives(base_unit);
    if alts.is_empty() {
        if !base_unit.is_empty() {
            ui.label(RichText::new(base_unit).weak()).on_hover_text(format!("Stored unit: {base_unit}"));
        }
        return false;
    }
    if !display_unit.is_empty() && !alts.contains(&display_unit.as_str()) {
        display_unit.clear();
    }
    let cur = if display_unit.is_empty() { alts[0].to_string() } else { display_unit.clone() };
    let mut changed = false;
    let tip = if base_unit.is_empty() {
        "Display unit (values are stored in SI base units)".to_string()
    } else {
        format!("Display unit (values are stored in SI base unit: {base_unit})")
    };
    egui::ComboBox::from_id_salt(id_salt)
        .selected_text(RichText::new(&cur).weak())
        .width(42.0)
        .show_ui(ui, |ui| {
            for (i, u) in alts.iter().enumerate() {
                if ui.selectable_label(cur == *u, *u).clicked() && cur != *u {
                    *display_unit = if i == 0 { String::new() } else { u.to_string() };
                    changed = true;
                }
            }
        })
        .response
        .on_hover_text(tip);
    changed
}

/// Numeric input with a unit dropdown: the DragValue shows and accepts the value in `display_unit`,
/// while `value` stays in `base_unit` (the attribute definition's unit). Offset units (°C, °F) are handled.
/// Returns the DragValue response (`changed()` = the value changed); a unit switch only changes
/// `display_unit`, so compare it before / after to persist it. `id_salt` must be unique per input.
pub fn num_with_unit(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    value: &mut f64,
    base_unit: &str,
    display_unit: &mut String,
) -> egui::Response {
    num_with_unit_speed(ui, id_salt, value, base_unit, display_unit, 1e-4)
}

/// [`num_with_unit`] with the minimum drag speed `min_speed` (in the stored unit, for values near 0).
pub fn num_with_unit_speed(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    value: &mut f64,
    base_unit: &str,
    display_unit: &mut String,
    min_speed: f64,
) -> egui::Response {
    let (a, b) = display_affine(base_unit, display_unit);
    let r = num_edit_aff_ms(ui, value, a, b, min_speed);
    unit_selector(ui, id_salt, base_unit, display_unit);
    r
}

/// Three numeric inputs sharing one unit dropdown (see [`num_with_unit`]); true when a component changed.
pub fn vec3_with_unit(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    v: &mut [f64; 3],
    base_unit: &str,
    display_unit: &mut String,
) -> bool {
    vec3_with_unit_help(ui, id_salt, v, base_unit, display_unit, "")
}

/// [`vec3_with_unit`] attaching `help` as a wrapped hover tooltip to each of the 3 component inputs.
pub(super) fn vec3_with_unit_help(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    v: &mut [f64; 3],
    base_unit: &str,
    display_unit: &mut String,
    help: &str,
) -> bool {
    let (a, b) = display_affine(base_unit, display_unit);
    let mut c = false;
    for val in v {
        let r = num_edit_aff(ui, val, a, b);
        c |= attach_help(r, help).changed();
    }
    unit_selector(ui, id_salt, base_unit, display_unit);
    c
}

/// [`vec3_with_unit_help`] with explicit width per component DragValue for full-width single-column rows.
pub(super) fn vec3_with_unit_help_w(
    ui: &mut egui::Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    v: &mut [f64; 3],
    base_unit: &str,
    display_unit: &mut String,
    help: &str,
    comp_w: f32,
) -> bool {
    let (a, b) = display_affine(base_unit, display_unit);
    let mut c = false;
    for val in v {
        let r = ui
            .scope(|ui| {
                ui.spacing_mut().interact_size.x = comp_w;
                num_edit_aff(ui, val, a, b)
            })
            .inner;
        c |= attach_help(r, help).changed();
    }
    unit_selector(ui, id_salt, base_unit, display_unit);
    c
}

/// [`num_edit`] restricted to `lo..=hi`: dragged values are clamped, a typed value is checked when the field
/// loses focus and an out-of-range one is shown with a red frame and not stored (see `numfield`).
pub(super) fn num_edit_range(ui: &mut egui::Ui, v: &mut f64, lo: f64, hi: f64) -> bool {
    let span_step = if lo.is_finite() && hi.is_finite() && hi > lo { (hi - lo) * 0.005 } else { f64::INFINITY };
    let speed = (v.abs() * 0.01).max(1e-6).min(span_step).max(1e-9);
    numfield::bounded_sci(ui, v, lo, hi, speed).changed()
}

/// Marks an absolute tolerance that uses its default: a weak "(default X)" tag while the value is the default
/// (or 0 when `zero_is_default`, meaning "use the default"), otherwise a small reset button that restores
/// it. `default` is the value restored; `default_text` names it. True when the reset changed the value.
pub(super) fn abs_tol_tag(
    ui: &mut egui::Ui,
    v: &mut f64,
    default: f64,
    zero_is_default: bool,
    default_text: &str,
) -> bool {
    let is_default = *v == default || (zero_is_default && *v == 0.0);
    if is_default {
        ui.label(RichText::new(format!("(default {default_text})")).small().weak())
            .on_hover_text("This value is the default of the solver; type another value to override it.");
        false
    } else if ui.small_button("reset").on_hover_text(format!("Back to the default {default_text}")).clicked() {
        *v = default;
        true
    } else {
        false
    }
}

pub(super) fn file_pick(ui: &mut egui::Ui, path: &mut String, desc: &str, ext: &[&str], help: &str) -> bool {
    let mut changed = false;
    let tip = if help.is_empty() { "Path to the selected file" } else { help };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let w = (ui.available_width() - 30.0).max(72.0);
        let r = ui.add(
            egui::TextEdit::singleline(path)
                .align(egui::Align2::LEFT_CENTER)
                .desired_width(w)
                .hint_text("file path"),
        );
        changed |= attach_help(r, tip).changed();
        if ui
            .add(egui::Button::new(icons::atom_sized(ic::FOLDER_OPEN, 14.0)).small())
            .on_hover_text("Browse for a file")
            .clicked()
        {
            let mut d = rfd::FileDialog::new();
            if !ext.is_empty() {
                d = d.add_filter(desc, ext);
            }
            if let Some(p) = d.pick_file() {
                *path = p.display().to_string();
                changed = true;
            }
        }
    });
    changed
}

// ---------------------------------------------------------------------------------------------
// Expression inputs: attributes given as math over case-setup parameters, with units
// ---------------------------------------------------------------------------------------------

/// What an expression input needs from the model: the case parameters and the case whose values the
/// color coding and the tooltip evaluate (the first active case).
pub struct ExprCtx<'a> {
    pub cases: &'a CaseSetup,
    pub case: usize,
}

impl<'a> ExprCtx<'a> {
    pub fn new(cases: &'a CaseSetup) -> Self {
        ExprCtx { cases, case: cases.cases.iter().position(|c| c.active).unwrap_or(0) }
    }
    pub(super) fn known(&self, name: &str) -> bool {
        self.cases.params.iter().any(|p| p.name == name)
    }
}

/// Color of an expression verdict: green valid and dimension-consistent, blue-grey valid but not checkable,
/// violet unknown parameter, orange unit problem, red syntax error or no finite result.
pub fn verdict_color(dark: bool, v: Verdict) -> Color32 {
    match v {
        Verdict::Ok => theme::success(dark),
        Verdict::Unchecked => theme::info(dark),
        Verdict::Unknown => theme::subassembly(dark),
        Verdict::Inconsistent | Verdict::Mismatch => theme::warn(dark),
        Verdict::Syntax | Verdict::Math => theme::error(dark),
    }
}

/// One-line meaning of a verdict (title of the tooltip).
pub fn verdict_title(v: Verdict) -> &'static str {
    match v {
        Verdict::Ok => "Valid, units consistent",
        Verdict::Unchecked => "Valid, units not checked",
        Verdict::Unknown => "Unknown parameter",
        Verdict::Inconsistent => "Units inside the expression do not match",
        Verdict::Mismatch => "Unit mismatch with the attribute",
        Verdict::Math => "No finite result",
        Verdict::Syntax => "Syntax error",
    }
}

fn verdict_rank(v: Verdict) -> u8 {
    match v {
        Verdict::Ok => 0,
        Verdict::Unchecked => 1,
        Verdict::Mismatch | Verdict::Inconsistent => 3,
        Verdict::Unknown => 4,
        Verdict::Syntax | Verdict::Math => 5,
    }
}

/// The most serious verdict of the parts of an expression.
pub(super) fn worst_verdict(checks: &[Check]) -> Verdict {
    checks.iter().map(|c| c.verdict).max_by_key(|v| verdict_rank(*v)).unwrap_or(Verdict::Ok)
}

fn tok_color(dark: bool, t: Tok, base: Color32, weak: Color32) -> Color32 {
    match t {
        Tok::Number => base,
        Tok::Operator => weak,
        Tok::Param => theme::success(dark),
        Tok::UnknownParam => theme::subassembly(dark),
        Tok::Function | Tok::Constant => theme::info(dark),
        Tok::Unit => theme::series_text(3, dark),
        Tok::BadUnit | Tok::Error => theme::error(dark),
    }
}

/// Short syntax reminder shown in the expression tooltip.
pub(super) fn expr_help(unit: &str) -> String {
    let base = if unit.trim().is_empty() || unit.trim() == "-" { String::new() } else { format!(" ({})", unit.trim()) };
    format!(
        "Case parameters by name, + - * / ^ ( ), pi and functions: {}. Write a unit in square brackets right after a number or a bracketed \
         sub-expression: 2.5[N/m^2], L*0.5[m], (a+b)[mm]. Without any [unit] the numbers are in the attribute's unit{base} and parameters take \
         the values typed in Case setup; with units everything is converted and the dimension of the result is checked against the attribute.",
        expr::function_names().join(" ")
    )
}

fn layout_expr(
    ui: &egui::Ui,
    t: &str,
    wrap: f32,
    ex: &ExprCtx,
    unit: &str,
    dark: bool,
) -> std::sync::Arc<egui::Galley> {
    use egui::text::{LayoutJob, TextFormat};
    let base = ui.visuals().text_color();
    let weak = ui.visuals().weak_text_color();
    let red = verdict_color(dark, Verdict::Syntax);
    let known = |n: &str| ex.known(n);
    let chars: Vec<(usize, char)> = t.char_indices().collect();
    let mut fmt: Vec<(Color32, bool)> = vec![(base, false); chars.len()];
    for (a, b, k) in expr::highlight(t, &known) {
        let c = tok_color(dark, k, base, weak);
        for (i, (bi, _)) in chars.iter().enumerate() {
            if *bi >= a && *bi < b {
                fmt[i] = (c, matches!(k, Tok::UnknownParam | Tok::BadUnit | Tok::Error));
            }
        }
    }
    for c in ex.cases.check_attr(t, ex.case, unit) {
        if let Some((a, b)) = c.span {
            for (i, (bi, _)) in chars.iter().enumerate() {
                if *bi >= a && *bi < b {
                    fmt[i] = (red, true);
                }
            }
        }
    }
    let font = egui::TextStyle::Monospace.resolve(ui.style());
    let mut job = LayoutJob::default();
    job.wrap.max_width = wrap;
    let mut i = 0;
    while i < chars.len() {
        let mut j = i + 1;
        while j < chars.len() && fmt[j] == fmt[i] {
            j += 1;
        }
        let (st, en) = (chars[i].0, if j < chars.len() { chars[j].0 } else { t.len() });
        let (color, under) = fmt[i];
        let underline = if under { egui::Stroke::new(1.0, color) } else { egui::Stroke::NONE };
        job.append(&t[st..en], 0.0, TextFormat { font_id: font.clone(), color, underline, ..Default::default() });
        i = j;
    }
    ui.fonts_mut(|f| f.layout_job(job))
}

/// Input field for an attribute expression (`;` separates the components of a vector attribute). The text is
/// colored by what it is (numbers, parameters, unknown names, functions, units), the outline and the tooltip
/// by the verdict of the dimension check against `unit`, the attribute's unit. True when the text changed.
pub(in crate::app) fn expr_edit(
    ui: &mut egui::Ui,
    text: &mut String,
    ex: &ExprCtx,
    unit: &str,
    width: f32,
    hint: &str,
) -> bool {
    expr_edit_help(ui, text, ex, unit, width, hint, "")
}

/// Evaluates an attribute expression for inline preview beneath an expression field.
/// Returns `(formatted_text, color, is_valid_numeric)` where valid numeric results omit the leading `= `.
pub(super) fn expr_eval_summary(
    ex: &ExprCtx,
    text: &str,
    unit: &str,
    is_vec3: bool,
    dark: bool,
) -> Option<(String, Color32, bool)> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Some(("empty expression".to_string(), verdict_color(dark, Verdict::Syntax), false));
    }
    let checks = ex.cases.check_attr(trimmed, ex.case, unit);
    let worst = worst_verdict(&checks);
    let u = unit.trim();
    let us = if u.is_empty() || u == "-" { String::new() } else { format!(" {u}") };
    let ok_verdict = matches!(worst, Verdict::Ok | Verdict::Unchecked);
    let col = if ok_verdict { theme::ctx_expr(dark) } else { verdict_color(dark, worst) };

    if !is_vec3 {
        if let Ok(v) = ex.cases.eval_attr(trimmed, ex.case, unit)
            && v.is_finite()
        {
            return Some((format!("{}{us}", omp::model::fmt_sci(v)), col, ok_verdict));
        }
    } else {
        let parts: Vec<&str> = trimmed.split(';').map(str::trim).collect();
        if parts.len() == 3 {
            let vals: Option<Vec<f64>> = parts
                .iter()
                .map(|p| ex.cases.eval_attr(p, ex.case, unit).ok().filter(|v| v.is_finite()))
                .collect();
            if let Some(vs) = vals {
                return Some((
                    format!(
                        "({}, {}, {}){us}",
                        omp::model::fmt_sci(vs[0]),
                        omp::model::fmt_sci(vs[1]),
                        omp::model::fmt_sci(vs[2])
                    ),
                    col,
                    ok_verdict,
                ));
            }
        }
    }
    let msg = checks
        .iter()
        .find(|c| !matches!(c.verdict, Verdict::Ok | Verdict::Unchecked))
        .map(|c| c.message.clone())
        .unwrap_or_else(|| verdict_title(worst).to_string());
    Some((msg, verdict_color(dark, worst), false))
}

/// [`expr_edit`] that also displays the attribute's `help` text above the expression check verdict tooltip.
pub(super) fn expr_edit_help(
    ui: &mut egui::Ui,
    text: &mut String,
    ex: &ExprCtx,
    unit: &str,
    width: f32,
    hint: &str,
    help: &str,
) -> bool {
    let dark = ui.visuals().dark_mode;
    let checks = ex.cases.check_attr(text, ex.case, unit);
    let worst = worst_verdict(&checks);
    let ok_verdict = matches!(worst, Verdict::Ok | Verdict::Unchecked);
    let accent = if ok_verdict { theme::ctx_expr(dark) } else { verdict_color(dark, worst) };
    let mut layouter =
        |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| layout_expr(ui, buf.as_str(), wrap, ex, unit, dark);
    let resp = ui
        .scope(|ui| {
            let v = ui.visuals_mut();
            v.extreme_bg_color = theme::ctx_expr_bg(dark);
            v.widgets.inactive.bg_stroke =
                egui::Stroke::new(1.0, if ok_verdict { accent.gamma_multiply(0.65) } else { accent });
            v.widgets.hovered.bg_stroke = egui::Stroke::new(1.2, accent);
            v.widgets.active.bg_stroke = egui::Stroke::new(1.4, accent);
            ui.add(
                egui::TextEdit::singleline(text)
                    .align(egui::Align2::LEFT_CENTER)
                    .desired_width(width)
                    .hint_text(hint)
                    .layouter(&mut layouter),
            )
        })
        .inner;
    if !ok_verdict {
        ui.painter().rect_stroke(
            resp.rect.expand(0.5),
            theme::r_sm() as f32,
            egui::Stroke::new(1.4, accent),
            egui::StrokeKind::Outside,
        );
    }
    let changed = resp.changed();
    resp.on_hover_ui(|ui| {
        ui.set_max_width(420.0);
        if !help.is_empty() {
            ui.label(help);
            ui.separator();
        }
        for (i, c) in checks.iter().enumerate() {
            let col = verdict_color(dark, c.verdict);
            let who = if checks.len() == 3 { ["x: ", "y: ", "z: "][i] } else { "" };
            ui.label(RichText::new(format!("{who}{}", verdict_title(c.verdict))).strong().color(col));
            ui.label(&c.message);
        }
        ui.add_space(4.0);
        ui.label(RichText::new(expr_help(unit)).small().weak());
    });
    changed
}

// ---------------------------------------------------------------------------------------------
// Dedicated Expression Editor modal (attribute expressions, Vec3 expressions, KPI expressions)
// ---------------------------------------------------------------------------------------------

fn expr_modal_id() -> egui::Id {
    egui::Id::unique("omp_expr_editor_modal_active")
}

fn expr_promote_req_id(modal_key: &str) -> egui::Id {
    egui::Id::unique(("omp_expr_promote_req", modal_key))
}

/// Returns a requested case-parameter name emitted by "Promote to Case Parameter…" inside
/// [`show_attr_expr_modal_help`] for `modal_key`.
pub(super) fn take_promote_request(ctx: &egui::Context, modal_key: &str) -> Option<String> {
    ctx.data_mut(|d| d.remove_temp::<String>(expr_promote_req_id(modal_key)))
}

/// Opens the Expression Editor modal for `modal_key`.
pub(super) fn open_expr_modal(ctx: &egui::Context, modal_key: String) {
    ctx.data_mut(|d| d.insert_temp(expr_modal_id(), modal_key));
}

fn is_expr_modal_open(ctx: &egui::Context, modal_key: &str) -> bool {
    ctx.data(|d| d.get_temp::<String>(expr_modal_id())).as_deref() == Some(modal_key)
}

fn close_expr_modal(ctx: &egui::Context) {
    ctx.data_mut(|d| d.remove_temp::<String>(expr_modal_id()));
}

/// Renders the dedicated Expression Editor modal window for an attribute / Vec3 expression
/// when `modal_key` is active. Returns `true` if `text` changed.
pub(super) fn show_attr_expr_modal(
    ctx: &egui::Context,
    modal_key: &str,
    title: &str,
    text: &mut String,
    ex: &ExprCtx,
    unit: &str,
    is_vec3: bool,
) -> bool {
    show_attr_expr_modal_help(ctx, modal_key, title, text, ex, unit, is_vec3, "")
}

/// [`show_attr_expr_modal`] showing the attribute's `help` text inside the modal and on the input field.
pub(super) fn show_attr_expr_modal_help(
    ctx: &egui::Context,
    modal_key: &str,
    title: &str,
    text: &mut String,
    ex: &ExprCtx,
    unit: &str,
    is_vec3: bool,
    help: &str,
) -> bool {
    if !is_expr_modal_open(ctx, modal_key) {
        return false;
    }
    let mut open = true;
    let mut close_clicked = false;
    let mut changed = false;
    let dark = ctx.theme() == egui::Theme::Dark;

    let win_title = format!("Expression editor — {title}");
    detach::styled_window(ctx, ("omp_attr_expr_win", modal_key), &win_title, [540.0, 480.0], &mut open, |ui| {
            let checks = ex.cases.check_attr(text, ex.case, unit);
            let worst = worst_verdict(&checks);

            if !help.is_empty() {
                ui.label(RichText::new(help).small());
                ui.add_space(4.0);
            }
            if is_vec3 {
                ui.label(
                    RichText::new("Separate x, y, z components with semicolons (e.g. L*cos(a); L*sin(a); 0).")
                        .small()
                        .weak(),
                );
            }
            let unit_display = if unit.trim().is_empty() || unit.trim() == "-" {
                "dimensionless".to_string()
            } else {
                unit.trim().to_string()
            };
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("Expected unit: {unit_display}")).small().weak());
                ui.label("·");
                let vc = verdict_color(dark, worst);
                ui.label(RichText::new(verdict_title(worst)).small().strong().color(vc));
            });
            ui.add_space(4.0);

            let ok_verdict = matches!(worst, Verdict::Ok | Verdict::Unchecked);
            let oc = if ok_verdict { theme::ctx_expr(dark) } else { verdict_color(dark, worst) };
            let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| {
                layout_expr(ui, buf.as_str(), wrap, ex, unit, dark)
            };
            let te_resp = ui
                .scope(|ui| {
                    let v = ui.visuals_mut();
                    v.extreme_bg_color = theme::ctx_expr_bg(dark);
                    v.widgets.inactive.bg_stroke = egui::Stroke::new(1.0, oc.gamma_multiply(0.75));
                    v.widgets.hovered.bg_stroke = egui::Stroke::new(1.2, oc);
                    v.widgets.active.bg_stroke = egui::Stroke::new(1.5, oc);
                    ui.add(
                        egui::TextEdit::multiline(text)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY)
                            .hint_text(if is_vec3 { "x_expr; y_expr; z_expr" } else { "e.g. 2*L + 5[mm]" })
                            .layouter(&mut layouter),
                    )
                })
                .inner;
            if !ok_verdict {
                ui.painter().rect_stroke(
                    te_resp.rect.expand(0.5),
                    theme::r_sm() as f32,
                    egui::Stroke::new(1.5, oc),
                    egui::StrokeKind::Outside,
                );
            }
            let te_tip = if help.is_empty() {
                "Mathematical expression over Case setup parameters, constants, functions, and optional [unit] tags."
            } else {
                help
            };
            changed |= attach_help(te_resp, te_tip).changed();

            ui.add_space(6.0);
            // Live evaluation preview
            egui::Frame::group(ui.style())
                .fill(theme::panel_alt_fill(dark))
                .stroke(egui::Stroke::new(1.0, theme::border_default(dark)))
                .corner_radius(theme::r_md())
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    let case_name = ex.cases.cases.get(ex.case).map(|c| c.name.as_str()).unwrap_or("Case 1");
                    ui.label(RichText::new(format!("Live preview ({case_name})")).small().strong());
                    for (i, c) in checks.iter().enumerate() {
                        let who = if checks.len() == 3 { ["x: ", "y: ", "z: "][i] } else { "" };
                        let col = verdict_color(dark, c.verdict);
                        ui.horizontal_wrapped(|ui| {
                            ui.label(
                                RichText::new(format!("{who}{}", verdict_title(c.verdict))).small().strong().color(col),
                            );
                            ui.label(RichText::new(&c.message).small());
                        });
                    }
                    if let Some((ev, col, true)) = expr_eval_summary(ex, text, unit, is_vec3, dark) {
                        ui.label(RichText::new(format!("= {ev}")).monospace().strong().color(col));
                    }
                });

            ui.add_space(6.0);
            // Clickable case parameter chips
            if !ex.cases.params.is_empty() {
                ui.label(RichText::new("Case parameters (click to insert)").small().strong());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                    for p in &ex.cases.params {
                        let val_str =
                            ex.cases.value(&p.name, ex.case).map(omp::model::fmt_sci).unwrap_or_else(|| "…".into());
                        let chip = if p.unit.trim().is_empty() || p.unit.trim() == "-" {
                            format!("{} ({val_str})", p.name)
                        } else {
                            format!("{} ({val_str} {})", p.name, p.unit.trim())
                        };
                        if ui.small_button(chip).on_hover_text(format!("Insert case parameter '{}'", p.name)).clicked()
                        {
                            insert_token(text, &p.name);
                            changed = true;
                        }
                    }
                });
                ui.add_space(4.0);
            }

            // Functions & common units
            ui.label(RichText::new("Functions & constants").small().strong());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                for fn_name in ["sin(", "cos(", "tan(", "sqrt(", "abs(", "exp(", "ln(", "min(", "max(", "pi"] {
                    if ui
                        .small_button(fn_name)
                        .on_hover_text(format!("Insert '{fn_name}' into the expression"))
                        .clicked()
                    {
                        insert_token(text, fn_name);
                        changed = true;
                    }
                }
            });
            ui.add_space(4.0);
            ui.label(RichText::new("Quick unit tags").small().strong());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                for u_tag in ["[mm]", "[m]", "[deg]", "[rad]", "[kN]", "[MPa]", "[degC]", "[rpm]", "[ms]", "[kHz]"] {
                    if ui
                        .small_button(u_tag)
                        .on_hover_text(format!("Append unit tag {u_tag} to the expression"))
                        .clicked()
                    {
                        text.push_str(u_tag);
                        changed = true;
                    }
                }
            });
            ui.add_space(6.0);
            ui.label(RichText::new(expr_help(unit)).small().weak());
            ui.add_space(6.0);
            let promo_open_id = egui::Id::unique(("omp_expr_promo_open", modal_key));
            let promo_buf_id = egui::Id::unique(("omp_expr_promo_name", modal_key));
            let can_promote = !is_vec3
                && !text.trim().is_empty()
                && !is_plain_ident(text)
                && ex.cases.eval_attr(text, ex.case, unit).is_ok_and(|v| v.is_finite());
            let mut promo_open = ctx.data(|d| d.get_temp::<bool>(promo_open_id)).unwrap_or(false);
            if promo_open && can_promote {
                let mut pname = ctx.data(|d| d.get_temp::<String>(promo_buf_id)).unwrap_or_else(|| {
                    let s: String = title
                        .chars()
                        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
                        .collect();
                    let s = s.trim_matches('_').to_string();
                    if s.is_empty() || s.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                        format!("p_{s}")
                    } else {
                        s
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Name:").small());
                    ui.add(egui::TextEdit::singleline(&mut pname).desired_width(140.0).hint_text("param_name"));
                    let ok = is_plain_ident(&pname) && !ex.known(pname.trim());
                    if ui
                        .add_enabled(ok, egui::Button::new("Create"))
                        .on_hover_text("Create a case parameter with the evaluated value and replace this expression")
                        .on_disabled_hover_text("Enter a name that is not in use: letters, digits and _, not starting with a digit")
                        .clicked()
                    {
                        ctx.data_mut(|d| d.insert_temp(expr_promote_req_id(modal_key), pname.trim().to_string()));
                        promo_open = false;
                    }
                    if ui.small_button("Cancel").clicked() {
                        promo_open = false;
                    }
                });
                ctx.data_mut(|d| {
                    d.insert_temp(promo_open_id, promo_open);
                    d.insert_temp(promo_buf_id, pname);
                });
                ui.add_space(4.0);
            }
            ui.horizontal(|ui| {
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                if ui.add(egui::Button::new(theme::semibold("Done").color(ink)).fill(bg)).clicked() {
                    close_clicked = true;
                }
                if can_promote && !promo_open {
                    if ui
                        .button("Promote to Case Parameter…")
                        .on_hover_text("Promote this expression's current value to a named Case setup parameter")
                        .clicked()
                    {
                        ctx.data_mut(|d| d.insert_temp(promo_open_id, true));
                    }
                }
            });
        });

    if !open || close_clicked {
        close_expr_modal(ctx);
    }
    changed
}

/// Renders the dedicated Expression Editor modal window for an optimization / Monte Carlo
/// KPI measurement expression (e.g. `max("Body1 | position y")`, `rms("R1 | current")`) when `modal_key` is active.
pub(super) fn show_meas_expr_modal(
    ctx: &egui::Context,
    modal_key: &str,
    title: &str,
    text: &mut String,
    channels: &[String],
    params: &[String],
) -> bool {
    if !is_expr_modal_open(ctx, modal_key) {
        return false;
    }
    let mut open = true;
    let mut close_clicked = false;
    let mut changed = false;
    let dark = ctx.theme() == egui::Theme::Dark;

    let win_title = format!("Measurement expression editor — {title}");
    detach::styled_window(ctx, ("omp_meas_expr_win", modal_key), &win_title, [540.0, 460.0], &mut open, |ui| {
            ui.label(
                RichText::new("Combine channel reductions (max, min, rms, mean, final, initial, integral, peak_freq, peak_amp, settling_time, overshoot, metric, mode_freq) with quoted channel names, arithmetic, and case parameters.")
                    .small()
                    .weak(),
            );
            ui.add_space(4.0);

            let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| {
                layout_meas_expr(ui, buf.as_str(), wrap, dark)
            };
            let te_resp = ui.add(
                egui::TextEdit::multiline(text)
                    .desired_rows(3)
                    .desired_width(f32::INFINITY)
                    .hint_text("e.g. max(\"Body1 | position y\") + 0.1 * rms(\"Motor | temperature\")")
                    .layouter(&mut layouter),
            );
            changed |= te_resp.changed();

            ui.add_space(4.0);
            if text.trim().is_empty() {
                viewkit::status_banner(ui, viewkit::Severity::Info, "Enter a measurement expression above or click a reducer / channel chip below.");
            } else {
                match check_measurement_expr(text) {
                    Ok(()) => {
                        viewkit::status_banner(ui, viewkit::Severity::Success, "Measurement expression syntax is valid.");
                    }
                    Err(e) => {
                        viewkit::status_banner(ui, viewkit::Severity::Error, &e);
                    }
                }
            }

            ui.add_space(6.0);
            ui.label(RichText::new("Reducers & functions (click to insert)").small().strong());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                for (lbl, snippet) in [
                    ("max(ch)", "max(\"comp | ch\")"),
                    ("min(ch)", "min(\"comp | ch\")"),
                    ("rms(ch)", "rms(\"comp | ch\")"),
                    ("mean(ch)", "mean(\"comp | ch\")"),
                    ("final(ch)", "final(\"comp | ch\")"),
                    ("initial(ch)", "initial(\"comp | ch\")"),
                    ("integral(ch)", "integral(\"comp | ch\")"),
                    ("peak_freq", "peak_freq(\"comp | ch\")"),
                    ("peak_amp", "peak_amp(\"comp | ch\")"),
                    ("settling_time", "settling_time(\"comp | ch\", 1.0, 0.02)"),
                    ("overshoot", "overshoot(\"comp | ch\", 1.0)"),
                    ("metric()", "metric(\"comp\", \"name\")"),
                    ("mode_freq(1)", "mode_freq(1)"),
                ] {
                    if ui.small_button(lbl).clicked() {
                        insert_token(text, snippet);
                        changed = true;
                    }
                }
            });

            if !channels.is_empty() {
                ui.add_space(6.0);
                let search_id = egui::Id::unique(("meas_modal_ch_search", modal_key));
                let mut ch_q = ui.data(|d| d.get_temp::<String>(search_id)).unwrap_or_default();
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Model channels").small().strong());
                    ui.allocate_ui(egui::vec2(180.0, 22.0), |ui| {
                        viewkit::search_box(ui, search_id.with("box"), &mut ch_q, "Filter channels…", None);
                    });
                });
                ui.data_mut(|d| d.insert_temp(search_id, ch_q.clone()));
                let q = ch_q.trim().to_ascii_lowercase();
                egui::ScrollArea::vertical()
                    .id_salt(("meas_modal_ch_scroll", modal_key))
                    .max_height(130.0)
                    .show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                            for ch in channels.iter().filter(|c| q.is_empty() || c.to_ascii_lowercase().contains(&q)).take(120) {
                                if ui.small_button(ch).clicked() {
                                    let tok = if text.trim().is_empty() {
                                        format!("max(\"{ch}\")")
                                    } else {
                                        format!("\"{ch}\"")
                                    };
                                    insert_token(text, &tok);
                                    changed = true;
                                }
                            }
                        });
                    });
            }

            if !params.is_empty() {
                ui.add_space(6.0);
                ui.label(RichText::new("Case parameters").small().strong());
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                    for p in params {
                        if ui.small_button(p).clicked() {
                            insert_token(text, p);
                            changed = true;
                        }
                    }
                });
            }

            ui.add_space(8.0);
            let bg = theme::solid_accent_bg(dark);
            let ink = theme::on_solid(bg);
            if ui.add(egui::Button::new(theme::semibold("Done").color(ink)).fill(bg)).clicked() {
                close_clicked = true;
            }
        });

    if !open || close_clicked {
        close_expr_modal(ctx);
    }
    changed
}

fn insert_token(text: &mut String, tok: &str) {
    if text.ends_with('(') || text.is_empty() || text.ends_with([' ', '+', '-', '*', '/', ';', ',']) {
        text.push_str(tok);
    } else if tok.starts_with('[') {
        text.push_str(tok);
    } else {
        text.push(' ');
        text.push_str(tok);
    }
}

fn layout_meas_expr(ui: &egui::Ui, t: &str, wrap: f32, dark: bool) -> std::sync::Arc<egui::Galley> {
    use egui::text::{LayoutJob, TextFormat};
    let base = ui.visuals().text_color();
    let weak = ui.visuals().weak_text_color();
    let fn_col = theme::info(dark);
    let ch_col = theme::success(dark);
    let font = egui::TextStyle::Monospace.resolve(ui.style());
    let mut job = LayoutJob::default();
    job.wrap.max_width = wrap;

    let bytes = t.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = t[i..].chars().next().unwrap();
        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < bytes.len() {
                let c = bytes[i] as char;
                if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':') {
                    i += 1;
                } else {
                    break;
                }
            }
            let word = &t[start..i];
            let next_paren = t[i..].trim_start().starts_with('(');
            let color = if next_paren {
                fn_col
            } else if word.contains('.') {
                ch_col
            } else {
                base
            };
            job.append(word, 0.0, TextFormat { font_id: font.clone(), color, ..Default::default() });
        } else if matches!(ch, '+' | '-' | '*' | '/' | '^' | '(' | ')' | ',' | ';') {
            let len = ch.len_utf8();
            job.append(&t[i..i + len], 0.0, TextFormat { font_id: font.clone(), color: weak, ..Default::default() });
            i += len;
        } else {
            let len = ch.len_utf8();
            job.append(&t[i..i + len], 0.0, TextFormat { font_id: font.clone(), color: base, ..Default::default() });
            i += len;
        }
    }
    ui.fonts_mut(|f| f.layout_job(job))
}

/// Width-filling right-aligned monospace number input showing `unit` as a suffix (Case setup values).
pub(super) fn num_edit_unit_w(ui: &mut egui::Ui, v: &mut f64, unit: &str, width: f32) -> bool {
    let speed = (v.abs() * 0.01).max(1e-4);
    let suffix =
        if !unit.trim().is_empty() && unit.trim() != "-" { format!(" {}", unit.trim()) } else { String::new() };
    let w = (width - 6.0).max(40.0);
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.style_mut().override_text_style = Some(egui::TextStyle::Monospace);
        ui.style_mut().spacing.interact_size.x = w;
        numfield::bounded_drag(ui, v, f64::NEG_INFINITY, f64::INFINITY, |mut dv| {
            dv = dv.speed(speed).custom_formatter(|n, _| omp::model::fmt_sci(n)).custom_parser(omp::model::parse_sci);
            if !suffix.is_empty() {
                dv = dv.suffix(suffix);
            }
            dv
        })
        .changed()
    })
    .inner
}

/// Unit text of a case parameter: a text field (red when the unit is not recognised) and a picker with the
/// unit families. True when the unit changed.
#[allow(dead_code)]
pub(super) fn unit_edit(ui: &mut egui::Ui, id: impl std::hash::Hash + std::fmt::Debug, unit: &mut String) -> bool {
    unit_edit_w(ui, id, unit, 58.0)
}

/// Width-customizable variant of [`unit_edit`] for resizable table cells.
pub(super) fn unit_edit_w(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    unit: &mut String,
    text_width: f32,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        let bad = !unit.trim().is_empty() && omp::units::parse_unit(unit).is_err();
        let mut te = egui::TextEdit::singleline(unit).desired_width(text_width.max(32.0)).hint_text("unit");
        if bad {
            te = te.text_color(verdict_color(ui.visuals().dark_mode, Verdict::Syntax));
        }
        let r = ui.add(te);
        changed |= r.changed();
        if bad {
            r.on_hover_text("Unit not recognised: the values are used as typed and the unit is not checked. Examples: mm, N/m, N·m, kg/m^3, L/min, rpm, deg, degC, - (plain number).");
        } else if unit.trim().is_empty() {
            r.on_hover_text("Unit the values are given in (mm, N/m, rpm, - for a plain number). Leave empty when not known: dimensions are then not checked.");
        } else {
            r.on_hover_text(format!("Unit '{}' for this case parameter (e.g. mm, N/m, rpm, - for a plain number).", unit.trim()));
        }
        egui::ComboBox::from_id_salt(id)
            .selected_text("")
            .width(12.0)
            .show_ui(ui, |ui| {
                ui.set_min_width(150.0);
                if ui.selectable_label(unit.trim() == "-", "- (plain number)").clicked() {
                    *unit = "-".into();
                    changed = true;
                }
                for (fam, us) in omp::units::FAMILIES {
                    egui::CollapsingHeader::new(*fam).id_salt(*fam).show(ui, |ui| {
                        for u in us.iter() {
                            if ui.selectable_label(unit.trim() == u.name, u.name).clicked() {
                                *unit = u.name.to_string();
                                changed = true;
                            }
                        }
                    });
                }
            })
            .response
            .on_hover_text("Pick a unit from standard physical unit families");
    });
    changed
}

/// Function fields given as expressions: the map of `Component::fn_exprs`, the key prefix of the attribute
/// (`"<attribute>."`) and the parameter context.
pub(super) struct FnExprs<'a, 'b> {
    pub(super) map: &'a mut BTreeMap<String, String>,
    pub(super) prefix: String,
    pub(super) cx: &'a ExprCtx<'b>,
}

impl FnExprs<'_, '_> {
    pub(super) fn key(&self, f: &FnSpec, field: &str) -> String {
        format!("{}{}.{field}", self.prefix, f.variant_key())
    }
}

/// One numeric field of a function: a number input, or an expression field when the field is given as an
/// expression of case parameters (`fx` switches between the two). `y` fields are shown in the display
/// unit map `(ya, yb)`; `funit` is the unit the field's expression is checked against; `help` is shown on
/// hover over the field input. True when changed.
pub(super) fn fn_field(
    ui: &mut egui::Ui,
    key: Option<String>,
    fx: &mut Option<FnExprs>,
    v: &mut f64,
    y: bool,
    (ya, yb): (f64, f64),
    funit: &str,
    help: &str,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let on = match (&key, fx.as_ref()) {
            (Some(k), Some(fx)) => fx.map.contains_key(k),
            _ => false,
        };
        if on {
            let (Some(k), Some(fx)) = (key.as_ref(), fx.as_mut()) else { return };
            let mut text = fx.map.get(k).cloned().unwrap_or_default();
            if expr_edit_help(ui, &mut text, fx.cx, funit, 130.0, "expression", help) {
                fx.map.insert(k.clone(), text.clone());
                changed = true;
            }
            // the stored number follows the expression (preview plot, fallback)
            if let Ok(x) = fx.cx.cases.eval_attr(&text, fx.cx.case, funit) {
                *v = x;
            }
            if !funit.is_empty() {
                ui.label(RichText::new(funit).weak()).on_hover_text(format!("Expected unit: {funit}"));
            }
            if ui.small_button("#").on_hover_text("Use a fixed number").clicked() {
                fx.map.remove(k);
                changed = true;
            }
        } else {
            let r = if y { num_edit_aff(ui, v, ya, yb) } else { num_edit_resp(ui, v) };
            changed |= attach_help(r, help).changed();
            if let (Some(k), Some(fx)) = (key.as_ref(), fx.as_mut())
                && ui
                    .small_button("fx")
                    .on_hover_text("Give this value as an expression of case parameters, e.g. 2*L + 5[mm]")
                    .clicked()
            {
                fx.map.insert(k.clone(), omp::model::fmt_sci(*v));
                changed = true;
            }
        }
    });
    changed
}

/// Moves the expressions of the table rows after row `removed` of function `base` (`"<attribute>.table."`) up.
pub(super) fn shift_table_exprs(map: &mut BTreeMap<String, String>, base: &str, removed: usize) {
    let old: Vec<(String, String)> =
        map.iter().filter(|(k, _)| k.starts_with(base)).map(|(k, v)| (k.clone(), v.clone())).collect();
    for (k, _) in &old {
        map.remove(k);
    }
    for (k, v) in old {
        let Some((i, axis)) = k[base.len()..].split_once('.') else { continue };
        let Ok(i) = i.parse::<usize>() else { continue };
        if i == removed {
            continue;
        }
        map.insert(format!("{base}{}.{axis}", if i > removed { i - 1 } else { i }), v);
    }
}

/// Promotion target when turning an attribute into a case parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OptPromote {
    CaseOnly,
    DesignVar,
    UncertainVar,
}

/// A case parameter to create when an attribute is turned into one.
pub(super) enum NewParam {
    Num(String, f64, String, OptPromote),
    Choice(String, Vec<String>, String),
}

pub(super) fn apply_new_params(project: &mut Project, new_params: Vec<NewParam>) {
    for np in new_params {
        match np {
            NewParam::Choice(n, options, initial) => {
                project.cases.add_choice_param(&n, options, &initial);
            }
            NewParam::Num(n, v, unit, promote) => {
                project.cases.add_param(&n, v);
                let valid_unit =
                    if !unit.is_empty() && omp::units::parse_unit(&unit).is_ok() { unit } else { String::new() };
                if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == n)
                    && p.unit.is_empty()
                    && !valid_unit.is_empty()
                {
                    p.unit = valid_unit.clone();
                }
                let case_unit =
                    project.cases.params.iter().find(|p| p.name == n).map(|p| p.unit.clone()).unwrap_or(valid_unit);
                match promote {
                    OptPromote::CaseOnly => {}
                    OptPromote::DesignVar => {
                        let opt = project.opt.get_or_insert_with(OptSetup::default);
                        if !opt.vars.iter().any(|dv| dv.param == n) {
                            let (lo, hi) = if v > 0.0 {
                                (0.5 * v, 1.5 * v)
                            } else if v < 0.0 {
                                (1.5 * v, 0.5 * v)
                            } else {
                                (0.0, 1.0)
                            };
                            opt.vars.push(DesignVar {
                                param: n,
                                kind: VarKind::Continuous { lo, hi, log_scale: false },
                                unit: case_unit,
                                initial: Some(v),
                            });
                        }
                    }
                    OptPromote::UncertainVar => {
                        let mc = project.mc.get_or_insert_with(McSetup::default);
                        if !mc.vars.iter().any(|uv| uv.param == n) {
                            mc.vars.push(UncertainVar {
                                param: n,
                                unit: case_unit,
                                dist: Distribution::Normal { mean: v, std: (0.05 * v.abs()).max(1e-3) },
                            });
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn is_plain_ident(s: &str) -> bool {
    let mut cs = s.trim().chars();
    let Some(first) = cs.next() else { return false };
    (first.is_alphabetic() || first == '_') && cs.all(|c| c.is_alphanumeric() || c == '_')
}
