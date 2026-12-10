//! Attribute editor (selected component) with attributes that depend on other choices,
//! FE part geometry / connection-area editor, run setup and case setup editors.

use super::icons::{self, ui as ic};
use super::theme;
use eframe::egui::{self, Color32, RichText};
use egui_plot::{Line, Plot};
use omp::expr::{self, Check, Severity, Tok, Verdict};
use omp::geom::{GeomDim, GeomOp, GeomRef};
use omp::library::{self, ParamKind};
use omp::model::{CaseSetup, Component, FnSpec, Integrator, Project, StudyKind, Value};
use omp::opt::kpi::check_measurement_expr;
use omp::opt::schema::{
    CmpOp, Constraint, DesignVar, Distribution, DoeSampler, GradMode, McOutputSpec, McSampler,
    McSetup, Objective, OptGoal, OptMethod, OptSetup, SurrogateKind, UncertainVar, VarKind,
};
use std::collections::BTreeMap;

/// Number editor: drag or type. Typed values may use scientific notation (`1e-6`, `2.5E-8`, `1x10^-6`);
/// small and large values are shown the same way, so values like 1e-9 are not rounded to 0.
pub(super) fn num_edit(ui: &mut egui::Ui, v: &mut f64) -> bool {
    num_edit_range(ui, v, f64::NEG_INFINITY, f64::INFINITY)
}

/// Number editor that shows the stored value `v` as `a·v + b` (a display unit of the attribute's unit
/// family, see [`display_affine`]) and writes typed / dragged values back through the inverse map. The
/// drag speed scales with the displayed value (and with `a` for the minimum speed). With the identity
/// map `v` is edited directly, so there is no rounding drift when the display unit is the stored one.
fn num_edit_aff(ui: &mut egui::Ui, v: &mut f64, a: f64, b: f64) -> egui::Response {
    num_edit_aff_ms(ui, v, a, b, 1e-4)
}

/// [`num_edit_aff`] with the minimum drag speed `min_speed` given in the stored unit.
fn num_edit_aff_ms(ui: &mut egui::Ui, v: &mut f64, a: f64, b: f64, min_speed: f64) -> egui::Response {
    let identity = a == 1.0 && b == 0.0;
    let mut d = if identity { *v } else { a * *v + b };
    let speed = (d.abs() * 0.01).max(min_speed * a.abs());
    let r = ui.add(
        egui::DragValue::new(&mut d)
            .speed(speed)
            .custom_formatter(|n, _| omp::model::fmt_sci(n))
            .custom_parser(omp::model::parse_sci),
    );
    if r.changed() {
        *v = if identity { d } else { (d - b) / a };
    }
    r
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
    if !display_unit.is_empty() && alts.contains(&display_unit) { display_unit.to_string() } else { base_unit.to_string() }
}

/// Compact unit dropdown replacing the static unit label of an input. Offers
/// `units::alternatives(base_unit)`; units without alternatives (dimensionless, compound, unknown) keep a
/// plain weak label. `display_unit` is the chosen unit, empty = the stored `base_unit` (choosing the
/// stored unit clears it again). Returns true when the choice changed. Does not touch any value, so
/// the caller keeps the stored value and only changes what it is shown as.
pub fn unit_selector(ui: &mut egui::Ui, id_salt: impl std::hash::Hash + std::fmt::Debug, base_unit: &str, display_unit: &mut String) -> bool {
    let alts = omp::units::alternatives(base_unit);
    if alts.is_empty() {
        ui.label(RichText::new(base_unit).weak());
        return false;
    }
    if !display_unit.is_empty() && !alts.contains(&display_unit.as_str()) {
        display_unit.clear();
    }
    let cur = if display_unit.is_empty() { alts[0].to_string() } else { display_unit.clone() };
    let mut changed = false;
    egui::ComboBox::from_id_salt(id_salt).selected_text(RichText::new(&cur).weak()).width(42.0).show_ui(ui, |ui| {
        for (i, u) in alts.iter().enumerate() {
            if ui.selectable_label(cur == *u, *u).clicked() && cur != *u {
                *display_unit = if i == 0 { String::new() } else { u.to_string() };
                changed = true;
            }
        }
    });
    changed
}

/// Numeric input with a unit dropdown: the DragValue shows and accepts the value in `display_unit`,
/// while `value` stays in `base_unit` (the attribute definition's unit). Offset units (°C, °F) are handled.
/// Returns the DragValue response (`changed()` = the value changed); a unit switch only changes
/// `display_unit`, so compare it before / after to persist it. `id_salt` must be unique per input.
pub fn num_with_unit(ui: &mut egui::Ui, id_salt: impl std::hash::Hash + std::fmt::Debug, value: &mut f64, base_unit: &str, display_unit: &mut String) -> egui::Response {
    num_with_unit_speed(ui, id_salt, value, base_unit, display_unit, 1e-4)
}

/// [`num_with_unit`] with the minimum drag speed `min_speed` (in the stored unit, for values near 0).
pub fn num_with_unit_speed(ui: &mut egui::Ui, id_salt: impl std::hash::Hash + std::fmt::Debug, value: &mut f64, base_unit: &str, display_unit: &mut String, min_speed: f64) -> egui::Response {
    let (a, b) = display_affine(base_unit, display_unit);
    let r = num_edit_aff_ms(ui, value, a, b, min_speed);
    unit_selector(ui, id_salt, base_unit, display_unit);
    r
}

/// Three numeric inputs sharing one unit dropdown (see [`num_with_unit`]); true when a component changed.
pub fn vec3_with_unit(ui: &mut egui::Ui, id_salt: impl std::hash::Hash + std::fmt::Debug, v: &mut [f64; 3], base_unit: &str, display_unit: &mut String) -> bool {
    let (a, b) = display_affine(base_unit, display_unit);
    let mut c = false;
    for val in v {
        c |= num_edit_aff(ui, val, a, b).changed();
    }
    unit_selector(ui, id_salt, base_unit, display_unit);
    c
}

/// [`num_edit`] restricted to `lo..=hi`: dragged values are clamped, a typed value is checked when the field
/// loses focus and an out-of-range one is shown with a red frame and not stored (see `numfield`).
fn num_edit_range(ui: &mut egui::Ui, v: &mut f64, lo: f64, hi: f64) -> bool {
    let speed = (v.abs() * 0.01).max(1e-4).max(lo.max(0.0));
    super::numfield::bounded_sci(ui, v, lo, hi, speed).changed()
}

/// Marks an absolute tolerance that uses its default: a weak "(default X)" tag while the value is the default
/// (or 0 when `zero_is_default`, meaning "use the default"), otherwise a small reset button that restores
/// it. `default` is the value restored; `default_text` names it. True when the reset changed the value.
fn abs_tol_tag(ui: &mut egui::Ui, v: &mut f64, default: f64, zero_is_default: bool, default_text: &str) -> bool {
    let is_default = *v == default || (zero_is_default && *v == 0.0);
    if is_default {
        ui.label(RichText::new(format!("(default {default_text})")).small().weak()).on_hover_text("This value is the default of the solver; type another value to override it.");
        false
    } else if ui.small_button("reset").on_hover_text(format!("Back to the default {default_text}")).clicked() {
        *v = default;
        true
    } else {
        false
    }
}

fn file_pick(ui: &mut egui::Ui, path: &mut String, desc: &str, ext: &[&str]) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.add(egui::TextEdit::singleline(path).desired_width(170.0).hint_text("file path")).changed();
        if ui.add(egui::Button::new(icons::atom_sized(ic::FOLDER_OPEN, 14.0)).small()).on_hover_text("Browse").clicked() {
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
    fn known(&self, name: &str) -> bool {
        self.cases.params.iter().any(|p| p.name == name)
    }
}

/// Color of an expression verdict: green valid and dimension-consistent, blue-grey valid but not checkable,
/// violet unknown parameter, orange unit problem, red syntax error or no finite result.
pub fn verdict_color(dark: bool, v: Verdict) -> Color32 {
    let (d, l) = match v {
        Verdict::Ok => ((110, 205, 130), (30, 140, 60)),
        Verdict::Unchecked => ((140, 170, 210), (80, 110, 160)),
        Verdict::Unknown => ((205, 145, 240), (130, 60, 170)),
        Verdict::Inconsistent | Verdict::Mismatch => ((245, 160, 60), (190, 100, 0)),
        Verdict::Syntax | Verdict::Math => ((240, 90, 80), (190, 40, 30)),
    };
    let c = if dark { d } else { l };
    Color32::from_rgb(c.0, c.1, c.2)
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
fn worst_verdict(checks: &[Check]) -> Verdict {
    checks.iter().map(|c| c.verdict).max_by_key(|v| verdict_rank(*v)).unwrap_or(Verdict::Ok)
}

fn tok_color(dark: bool, t: Tok, base: Color32, weak: Color32) -> Color32 {
    let pick = |d: (u8, u8, u8), l: (u8, u8, u8)| {
        let c = if dark { d } else { l };
        Color32::from_rgb(c.0, c.1, c.2)
    };
    match t {
        Tok::Number => base,
        Tok::Operator => weak,
        Tok::Param => pick((120, 215, 150), (20, 130, 60)),
        Tok::UnknownParam => pick((205, 145, 240), (130, 60, 170)),
        Tok::Function => pick((120, 175, 245), (30, 90, 190)),
        Tok::Constant => pick((120, 175, 245), (30, 90, 190)),
        Tok::Unit => pick((90, 205, 205), (0, 130, 135)),
        Tok::BadUnit | Tok::Error => pick((240, 90, 80), (190, 40, 30)),
    }
}

/// Short syntax reminder shown in the expression tooltip.
fn expr_help(unit: &str) -> String {
    let base = if unit.trim().is_empty() || unit.trim() == "-" { String::new() } else { format!(" ({})", unit.trim()) };
    format!(
        "Case parameters by name, + - * / ^ ( ), pi and functions: {}. Write a unit in square brackets right after a number or a bracketed \
         sub-expression: 2.5[N/m^2], L*0.5[m], (a+b)[mm]. Without any [unit] the numbers are in the attribute's unit{base} and parameters take \
         the values typed in the Case Setup; with units everything is converted and the dimension of the result is checked against the attribute.",
        expr::function_names().join(" ")
    )
}

/// Input field for an attribute expression (`;` separates the components of a vector attribute). The text is
/// colored by what it is (numbers, parameters, unknown names, functions, units), the outline and the tooltip
/// by the verdict of the dimension check against `unit`, the attribute's unit. True when the text changed.
pub(super) fn expr_edit(ui: &mut egui::Ui, text: &mut String, ex: &ExprCtx, unit: &str, width: f32, hint: &str) -> bool {
    let dark = ui.visuals().dark_mode;
    let checks = ex.cases.check_attr(text, ex.case, unit);
    let worst = worst_verdict(&checks);
    let base = ui.visuals().text_color();
    let weak = ui.visuals().weak_text_color();
    let red = verdict_color(dark, Verdict::Syntax);
    let known = |n: &str| ex.known(n);
    let mut layouter = |ui: &egui::Ui, buf: &dyn egui::TextBuffer, wrap: f32| {
        use egui::text::{LayoutJob, TextFormat};
        let t = buf.as_str();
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
        let font = egui::TextStyle::Body.resolve(ui.style());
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
    };
    let resp = ui.add(egui::TextEdit::singleline(text).desired_width(width).hint_text(hint).layouter(&mut layouter));
    let oc = verdict_color(dark, worst);
    ui.painter().rect_stroke(resp.rect.expand(1.0), 3.0, egui::Stroke::new(if worst == Verdict::Unchecked { 1.0 } else { 1.5 }, oc), egui::StrokeKind::Outside);
    let changed = resp.changed();
    resp.on_hover_ui(|ui| {
        ui.set_max_width(420.0);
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

/// Width-filling number input that shows `unit` as a suffix (Case Setup values); true when the value changed.
fn num_edit_unit_w(ui: &mut egui::Ui, v: &mut f64, unit: &str, width: f32) -> bool {
    let speed = (v.abs() * 0.01).max(1e-4);
    let mut dv = egui::DragValue::new(v).speed(speed).custom_formatter(|n, _| omp::model::fmt_sci(n)).custom_parser(omp::model::parse_sci);
    if !unit.trim().is_empty() && unit.trim() != "-" {
        dv = dv.suffix(format!(" {}", unit.trim()));
    }
    ui.add_sized(egui::Vec2::new((width - 4.0).max(40.0), 20.0), dv).changed()
}

/// Unit text of a case parameter: a text field (red when the unit is not recognised) and a picker with the
/// unit families. True when the unit changed.
fn unit_edit(ui: &mut egui::Ui, id: impl std::hash::Hash + std::fmt::Debug, unit: &mut String) -> bool {
    unit_edit_w(ui, id, unit, 58.0)
}

/// Width-customizable variant of [`unit_edit`] for resizable table cells.
fn unit_edit_w(ui: &mut egui::Ui, id: impl std::hash::Hash + std::fmt::Debug, unit: &mut String, text_width: f32) -> bool {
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
        }
        egui::ComboBox::from_id_salt(id).selected_text("").width(12.0).show_ui(ui, |ui| {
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
        });
    });
    changed
}

/// Function fields given as expressions: the map of `Component::fn_exprs`, the key prefix of the attribute
/// (`"<attribute>."`) and the parameter context.
struct FnExprs<'a, 'b> {
    map: &'a mut BTreeMap<String, String>,
    prefix: String,
    cx: &'a ExprCtx<'b>,
}

impl FnExprs<'_, '_> {
    fn key(&self, f: &FnSpec, field: &str) -> String {
        format!("{}{}.{field}", self.prefix, f.variant_key())
    }
}

/// One numeric field of a function: a number input, or an expression field when the field is given as an
/// expression of case parameters (`fx` switches between the two). `y` fields are shown in the display
/// unit map `(ya, yb)`; `funit` is the unit the field's expression is checked against. True when changed.
#[allow(clippy::too_many_arguments)]
fn fn_field(ui: &mut egui::Ui, key: Option<String>, fx: &mut Option<FnExprs>, v: &mut f64, y: bool, (ya, yb): (f64, f64), funit: &str) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        let on = match (&key, fx.as_ref()) {
            (Some(k), Some(fx)) => fx.map.contains_key(k),
            _ => false,
        };
        if on {
            let (Some(k), Some(fx)) = (key.as_ref(), fx.as_mut()) else { return };
            let mut text = fx.map.get(k).cloned().unwrap_or_default();
            if expr_edit(ui, &mut text, fx.cx, funit, 130.0, "expression") {
                fx.map.insert(k.clone(), text.clone());
                changed = true;
            }
            // the stored number follows the expression (preview plot, fallback)
            if let Ok(x) = fx.cx.cases.eval_attr(&text, fx.cx.case, funit) {
                *v = x;
            }
            if !funit.is_empty() {
                ui.label(RichText::new(funit).weak());
            }
            if ui.small_button("#").on_hover_text("Use a fixed number").clicked() {
                fx.map.remove(k);
                changed = true;
            }
        } else {
            changed |= if y { num_edit_aff(ui, v, ya, yb).changed() } else { num_edit(ui, v) };
            if let (Some(k), Some(fx)) = (key.as_ref(), fx.as_mut())
                && ui.small_button("fx").on_hover_text("Give this value as an expression of case parameters, e.g. 2*L + 5[mm]").clicked() {
                    fx.map.insert(k.clone(), omp::model::fmt_sci(*v));
                    changed = true;
                }
        }
    });
    changed
}

/// Moves the expressions of the table rows after row `removed` of function `base` (`"<attribute>.table."`) up.
fn shift_table_exprs(map: &mut BTreeMap<String, String>, base: &str, removed: usize) {
    let old: Vec<(String, String)> = map.iter().filter(|(k, _)| k.starts_with(base)).map(|(k, v)| (k.clone(), v.clone())).collect();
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
enum OptPromote {
    CaseOnly,
    DesignVar,
    UncertainVar,
}

/// Editor for one attribute; returns true when changed.
/// `disp` is the display unit chosen for this attribute (empty = the definition's unit).
/// A case parameter to create when an attribute is turned into one.
enum NewParam {
    Num(String, f64, String, OptPromote),
    Choice(String, Vec<String>, String),
}

fn apply_new_params(project: &mut Project, new_params: Vec<NewParam>) {
    for np in new_params {
        match np {
            NewParam::Choice(n, options, initial) => {
                project.cases.add_choice_param(&n, options, &initial);
            }
            NewParam::Num(n, v, unit, promote) => {
                project.cases.add_param(&n, v);
                let valid_unit = if !unit.is_empty() && omp::units::parse_unit(&unit).is_ok() {
                    unit
                } else {
                    String::new()
                };
                // the new parameter takes the attribute's unit when that is a unit the unit check understands
                if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == n)
                    && p.unit.is_empty()
                    && !valid_unit.is_empty()
                {
                    p.unit = valid_unit.clone();
                }
                let case_unit = project
                    .cases
                    .params
                    .iter()
                    .find(|p| p.name == n)
                    .map(|p| p.unit.clone())
                    .unwrap_or(valid_unit);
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
                                dist: Distribution::Normal {
                                    mean: v,
                                    std: (0.05 * v.abs()).max(1e-3),
                                },
                            });
                        }
                    }
                }
            }
        }
    }
}

fn is_plain_ident(s: &str) -> bool {
    let mut cs = s.trim().chars();
    let Some(first) = cs.next() else { return false };
    (first.is_alphabetic() || first == '_') && cs.all(|c| c.is_alphanumeric() || c == '_')
}

#[allow(clippy::too_many_arguments)]
fn value_edit(ui: &mut egui::Ui, id: &str, kind: &ParamKind, val: &mut Value, project_params: &mut Vec<NewParam>, t_end: f64, key: &str, disp: &mut String, ex: &ExprCtx, fn_exprs: &mut BTreeMap<String, String>, default_val: &Value) -> bool {
    let mut changed = false;
    match kind {
        ParamKind::Num(unit) => {
            ui.horizontal(|ui| {
                match val {
                    Value::Param(name) => {
                        ui.label("[");
                        // an expression of case parameters; plain numbers and parameter names are the simple cases
                        changed |= expr_edit(ui, name, ex, unit, 150.0, "name or expression");
                        ui.label("]");
                        // expressions without [unit] are in the definition's unit
                        ui.label(RichText::new(*unit).weak());
                        if is_plain_ident(name) {
                            let pname = name.trim().to_string();
                            let cur_val = ex.cases.value(&pname, ex.case).unwrap_or(0.0);
                            ui.menu_button("▾", |ui| {
                                if ui.button("Promote to Optimization Variable (DesignVar)").clicked() {
                                    project_params.push(NewParam::Num(pname.clone(), cur_val, unit.to_string(), OptPromote::DesignVar));
                                    changed = true;
                                    ui.close();
                                }
                                if ui.button("Promote to Uncertain Variable (UncertainVar)").clicked() {
                                    project_params.push(NewParam::Num(pname.clone(), cur_val, unit.to_string(), OptPromote::UncertainVar));
                                    changed = true;
                                    ui.close();
                                }
                            })
                            .response
                            .on_hover_text("Promote this parameter to Optimization or Monte Carlo");
                        }
                        if ui.small_button("#").on_hover_text("Use a fixed number").clicked() {
                            *val = Value::Num(0.0);
                            changed = true;
                        }
                    }
                    Value::Num(v) => {
                        // time steps and sampling times: never negative, at least MIN_CIRCUIT_STEP (0 = automatic)
                        if *unit == "s" && matches!(key, "step" | "ts") {
                            let (a, b) = display_affine(unit, disp);
                            changed |= super::numfield::checked_aff(ui, v, a, b, 1e-4, omp::model::MIN_CIRCUIT_STEP, f64::INFINITY, true).changed();
                            unit_selector(ui, format!("{id}_unit"), unit, disp);
                        } else {
                            changed |= num_with_unit(ui, format!("{id}_unit"), v, unit, disp).changed();
                        }
                        let base_name = id.split('_').skip(1).collect::<Vec<_>>().join("_");
                        let cur_val = *v;
                        let mut promote_pick: Option<OptPromote> = None;
                        let mut set_fx = false;
                        let param_btn = ui.small_button("[ ]").on_hover_text("Make this a case-setup parameter (right-click for Opt / MC promotion)");
                        if param_btn.clicked() {
                            promote_pick = Some(OptPromote::CaseOnly);
                        } else {
                            param_btn.context_menu(|ui| {
                                for (label, kind) in [
                                    ("Make Case Parameter", OptPromote::CaseOnly),
                                    ("Promote to Optimization Variable (DesignVar)", OptPromote::DesignVar),
                                    ("Promote to Uncertain Variable (UncertainVar)", OptPromote::UncertainVar),
                                ] {
                                    if ui.button(label).clicked() {
                                        promote_pick = Some(kind);
                                        ui.close();
                                    }
                                }
                            });
                        }
                        ui.menu_button("▾", |ui| {
                            for (label, kind) in [
                                ("Make Case Parameter", OptPromote::CaseOnly),
                                ("Promote to Optimization Variable (DesignVar)", OptPromote::DesignVar),
                                ("Promote to Uncertain Variable (UncertainVar)", OptPromote::UncertainVar),
                            ] {
                                if ui.button(label).clicked() {
                                    promote_pick = Some(kind);
                                    ui.close();
                                }
                            }
                        })
                        .response
                        .on_hover_text("Case parameter / Optimization / Monte Carlo promotion");
                        if ui.small_button("fx").on_hover_text("Write an expression of case parameters, e.g. 2*L + 5[mm] (units go in square brackets)").clicked() {
                            set_fx = true;
                        }
                        if let Some(promo) = promote_pick {
                            project_params.push(NewParam::Num(base_name.clone(), cur_val, unit.to_string(), promo));
                            *val = Value::Param(base_name);
                            changed = true;
                        } else if set_fx {
                            *val = Value::Param(omp::model::fmt_sci(cur_val));
                            changed = true;
                        }
                    }
                    other => {
                        *other = Value::Num(0.0);
                        changed = true;
                    }
                }
            });
        }
        ParamKind::Int => {
            let mut i = match val {
                Value::Int(i) => *i,
                Value::Num(v) => *v as i64,
                _ => 1,
            };
            let min_i = if matches!(default_val, Value::Int(d) if *d < 0) || i < 0 { -1 } else { 0 };
            if super::numfield::bounded_drag(ui, &mut i, (min_i) as f64, (100000) as f64, |dv| dv).changed() {
                *val = Value::Int(i);
                changed = true;
            }
        }
        ParamKind::Vec3(unit) => {
            if let Value::Param(text) = &*val {
                // three expressions over case parameters, separated by ';'
                let mut t = text.clone();
                ui.horizontal(|ui| {
                    ui.label("[");
                    changed |= expr_edit(ui, &mut t, ex, unit, 210.0, "x; y; z");
                    ui.label("]");
                    ui.label(RichText::new(*unit).weak());
                    if ui.small_button("#").on_hover_text("Use fixed numbers").clicked() {
                        *val = Value::Vec3([0.0; 3]);
                        changed = true;
                    } else if changed {
                        *val = Value::Param(t.clone());
                    }
                });
            } else {
                let mut v = match val {
                    Value::Vec3(v) => *v,
                    Value::Num(x) => [*x; 3],
                    _ => [0.0; 3],
                };
                ui.horizontal(|ui| {
                    changed |= vec3_with_unit(ui, format!("{id}_unit"), &mut v, unit, disp);
                    let base_name = id.split('_').skip(1).collect::<Vec<_>>().join("_");
                    let btn = ui.small_button("[ ]").on_hover_text("Give the three components as expressions of case parameters (right-click to promote to Opt / MC)");
                    if btn.clicked() {
                        *val = Value::Param(format!("{}; {}; {}", v[0], v[1], v[2]));
                        changed = true;
                    } else {
                        btn.context_menu(|ui| {
                            if ui.button("Make Case Expression (x; y; z)").clicked() {
                                *val = Value::Param(format!("{}; {}; {}", v[0], v[1], v[2]));
                                changed = true;
                                ui.close();
                            }
                            if ui.button("Promote X, Y, Z to Optimization Variables (DesignVar)").clicked() {
                                let axes = ["x", "y", "z"];
                                let mut parts = Vec::with_capacity(3);
                                for (k, ax) in axes.iter().enumerate() {
                                    let pn = format!("{base_name}_{ax}");
                                    project_params.push(NewParam::Num(pn.clone(), v[k], unit.to_string(), OptPromote::DesignVar));
                                    parts.push(pn);
                                }
                                *val = Value::Param(parts.join("; "));
                                changed = true;
                                ui.close();
                            }
                            if ui.button("Promote X, Y, Z to Uncertain Variables (UncertainVar)").clicked() {
                                let axes = ["x", "y", "z"];
                                let mut parts = Vec::with_capacity(3);
                                for (k, ax) in axes.iter().enumerate() {
                                    let pn = format!("{base_name}_{ax}");
                                    project_params.push(NewParam::Num(pn.clone(), v[k], unit.to_string(), OptPromote::UncertainVar));
                                    parts.push(pn);
                                }
                                *val = Value::Param(parts.join("; "));
                                changed = true;
                                ui.close();
                            }
                        });
                        if changed {
                            *val = Value::Vec3(v);
                        }
                    }
                    ui.menu_button("▾", |ui| {
                        if ui.button("Make Case Expression (x; y; z)").clicked() {
                            *val = Value::Param(format!("{}; {}; {}", v[0], v[1], v[2]));
                            changed = true;
                            ui.close();
                        }
                        if ui.button("Promote X, Y, Z to Optimization (DesignVar)").clicked() {
                            for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                                project_params.push(NewParam::Num(format!("{base_name}_{ax}"), v[k], unit.to_string(), OptPromote::DesignVar));
                            }
                            *val = Value::Param(format!("{base_name}_x; {base_name}_y; {base_name}_z"));
                            changed = true;
                            ui.close();
                        }
                        if ui.button("Promote X, Y, Z to Monte Carlo (UncertainVar)").clicked() {
                            for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                                project_params.push(NewParam::Num(format!("{base_name}_{ax}"), v[k], unit.to_string(), OptPromote::UncertainVar));
                            }
                            *val = Value::Param(format!("{base_name}_x; {base_name}_y; {base_name}_z"));
                            changed = true;
                            ui.close();
                        }
                        ui.separator();
                        for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                            if ui.button(format!("Promote {ax} only to DesignVar")).clicked() {
                                let pn = format!("{base_name}_{ax}");
                                project_params.push(NewParam::Num(pn.clone(), v[k], unit.to_string(), OptPromote::DesignVar));
                                let mut s = [v[0].to_string(), v[1].to_string(), v[2].to_string()];
                                s[k] = pn;
                                *val = Value::Param(s.join("; "));
                                changed = true;
                                ui.close();
                            }
                        }
                    })
                    .response
                    .on_hover_text("Promote vector components to Optimization / Monte Carlo");
                });
            }
        }
        ParamKind::Bool => {
            let mut b = matches!(val, Value::Bool(true));
            if ui.checkbox(&mut b, "").changed() {
                *val = Value::Bool(b);
                changed = true;
            }
        }
        ParamKind::Choice(_) | ParamKind::DynChoice(_) => {
            let opts: Vec<&str> = kind.choice_options().unwrap_or_default();
            let dark = ui.visuals().dark_mode;
            if let Value::Param(name) = val {
                let mut revert_to: Option<String> = None;
                ui.vertical(|ui| {
                    ui.horizontal(|ui| {
                        ui.label("[");
                        changed |= ui.add(egui::TextEdit::singleline(name).desired_width(150.0).hint_text("choice parameter")).changed();
                        ui.label("]");
                        if !ex.cases.choice_params.is_empty() {
                            ui.menu_button("▾", |ui| {
                                for cp in &ex.cases.choice_params {
                                    if ui.button(&cp.name).clicked() {
                                        *name = cp.name.clone();
                                        changed = true;
                                        ui.close();
                                    }
                                }
                            })
                            .response
                            .on_hover_text("Pick an existing dropdown parameter from Case Setup");
                        }
                        if ui.small_button("#").on_hover_text("Use a fixed dropdown choice").clicked() {
                            let fallback = ex
                                .cases
                                .choice_value(name.trim(), ex.case)
                                .filter(|s| opts.iter().any(|o| o == s))
                                .map(|s| s.to_string())
                                .or_else(|| match default_val {
                                    Value::Choice(s) => Some(s.clone()),
                                    _ => None,
                                })
                                .or_else(|| opts.first().map(|s| s.to_string()))
                                .unwrap_or_default();
                            revert_to = Some(fallback);
                        }
                    });
                    let pname = name.trim();
                    if pname.is_empty() {
                        ui.label(RichText::new("empty parameter name").small().color(verdict_color(dark, Verdict::Syntax)));
                    } else if let Some(chosen) = ex.cases.choice_value(pname, ex.case) {
                        if opts.iter().any(|o| *o == chosen) {
                            ui.label(RichText::new(format!("= {chosen}")).small().color(verdict_color(dark, Verdict::Ok)));
                        } else {
                            ui.label(RichText::new(format!("= '{chosen}' (not a valid option)")).small().color(verdict_color(dark, Verdict::Mismatch)));
                        }
                    } else if ex.cases.params.iter().any(|p| p.name == pname) {
                        ui.label(RichText::new("numeric parameter (expected a dropdown parameter)").small().color(verdict_color(dark, Verdict::Mismatch)));
                    } else {
                        ui.label(RichText::new("not defined in Case Setup").small().color(verdict_color(dark, Verdict::Unknown)));
                    }
                });
                if let Some(fixed) = revert_to {
                    *val = Value::Choice(fixed);
                    changed = true;
                }
            } else {
                let cur = match val {
                    Value::Choice(s) | Value::Text(s) => s.clone(),
                    _ => opts.first().map(|s| s.to_string()).unwrap_or_default(),
                };
                ui.horizontal(|ui| {
                    let combo_w = (cur.chars().count() as f32 * 7.2 + 34.0).clamp(96.0, 210.0);
                    egui::ComboBox::from_id_salt(id).selected_text(&cur).width(combo_w).show_ui(ui, |ui| {
                        for o in opts.iter() {
                            if ui.selectable_label(cur == *o, *o).clicked() {
                                *val = Value::Choice(o.to_string());
                                changed = true;
                            }
                        }
                    });
                    let base_name = id.split('_').skip(1).collect::<Vec<_>>().join("_");
                    let mut make_param_name: Option<String> = None;
                    let mut bind_existing: Option<String> = None;
                    if ui.small_button("[ ]").on_hover_text("Make this dropdown a case-setup parameter").clicked() {
                        let mut cand = base_name.clone();
                        if ex.cases.params.iter().any(|p| p.name == cand) {
                            cand = format!("{base_name}_choice");
                        }
                        make_param_name = Some(cand);
                    }
                    if !ex.cases.choice_params.is_empty() {
                        ui.menu_button("▾", |ui| {
                            if ui.button("Make Case Parameter").clicked() {
                                let mut cand = base_name.clone();
                                if ex.cases.params.iter().any(|p| p.name == cand) {
                                    cand = format!("{base_name}_choice");
                                }
                                make_param_name = Some(cand);
                                ui.close();
                            }
                            ui.separator();
                            for cp in &ex.cases.choice_params {
                                if ui.button(format!("Use [{}]", cp.name)).clicked() {
                                    bind_existing = Some(cp.name.clone());
                                    ui.close();
                                }
                            }
                        })
                        .response
                        .on_hover_text("Create or bind a case-setup dropdown parameter");
                    }
                    if let Some(pname) = make_param_name {
                        project_params.push(NewParam::Choice(pname.clone(), opts.iter().map(|s| s.to_string()).collect(), cur.clone()));
                        *val = Value::Param(pname);
                        changed = true;
                    } else if let Some(pname) = bind_existing {
                        *val = Value::Param(pname);
                        changed = true;
                    }
                });
            }
        }
        ParamKind::Text => {
            let mut s = match &*val {
                Value::Text(s) | Value::Choice(s) => s.clone(),
                other => other.display(),
            };
            if ui.add(egui::TextEdit::singleline(&mut s).desired_width(180.0)).changed() {
                *val = Value::Text(s);
                changed = true;
            }
        }
        ParamKind::File(desc, ext) => {
            let mut s = match val {
                Value::Text(s) | Value::Choice(s) => s.clone(),
                _ => String::new(),
            };
            if file_pick(ui, &mut s, desc, ext) {
                *val = Value::Text(s);
                changed = true;
            }
        }
        ParamKind::Func(xl, yl) => {
            if let Value::Param(name) = val {
                // the whole function is one expression (a constant given by case parameters)
                let mut to_fn = None;
                ui.horizontal(|ui| {
                    ui.label("[");
                    changed |= expr_edit(ui, name, ex, yl, 150.0, "name or expression");
                    ui.label("]");
                    ui.label(RichText::new(*yl).weak());
                    if ui.small_button("#").on_hover_text("Use a function editor").clicked() {
                        to_fn = Some(ex.cases.eval_attr(name, ex.case, yl).unwrap_or(0.0));
                    }
                });
                if let Some(v) = to_fn {
                    *val = Value::Func(FnSpec::Const { v });
                    changed = true;
                }
            } else {
                let mut f = match val {
                    Value::Func(f) => f.clone(),
                    Value::Num(v) => FnSpec::Const { v: *v },
                    _ => FnSpec::Const { v: 0.0 },
                };
                let fx = FnExprs { map: &mut *fn_exprs, prefix: format!("{key}."), cx: ex };
                let before = fx.map.clone();
                let mut fx = Some(fx);
                let ch = fn_edit_x(ui, id, &mut f, xl, yl, t_end, Some(disp), &mut fx);
                let exprs_changed = fx.map(|x| *x.map != before).unwrap_or(false);
                if ch || exprs_changed {
                    *val = Value::Func(f);
                    changed = true;
                }
            }
        }
    }
    changed
}

/// Editor for a function (ChFunction) with a preview plot and data-file import.
#[allow(dead_code)]
pub fn fn_edit(ui: &mut egui::Ui, id: &str, f: &mut FnSpec, xl: &str, yl: &str, t_end: f64) -> bool {
    fn_edit_u(ui, id, f, xl, yl, t_end, None)
}

/// [`fn_edit`] with a unit dropdown for the y quantity (constant value, table y column, step / pulse
/// levels, sine amplitude and offset, ramp start value): `disp` is the display unit (empty = `yl`),
/// the function itself stays in `yl`. Changing the unit alone does not report a change.
pub fn fn_edit_u(ui: &mut egui::Ui, id: &str, f: &mut FnSpec, xl: &str, yl: &str, t_end: f64, disp: Option<&mut String>) -> bool {
    fn_edit_x(ui, id, f, xl, yl, t_end, disp, &mut None)
}

/// [`fn_edit_u`] where every numeric field can also be given as an expression of case parameters (`fx` button
/// next to the field): the expressions live in `fx` (`Component::fn_exprs`), the numbers in `f` follow them for
/// the preview. Changing the function type drops the expressions of this attribute.
#[allow(clippy::too_many_arguments)]
fn fn_edit_x(ui: &mut egui::Ui, id: &str, f: &mut FnSpec, xl: &str, yl: &str, t_end: f64, mut disp: Option<&mut String>, fx: &mut Option<FnExprs>) -> bool {
    let mut changed = false;
    let xu = omp::model::x_unit_of_label(xl);
    ui.vertical(|ui| {
        ui.horizontal(|ui| {
            let k = f.kind_index();
            egui::ComboBox::from_id_salt(format!("{id}_kind")).selected_text(FnSpec::KINDS[k]).show_ui(ui, |ui| {
                for (i, name) in FnSpec::KINDS.iter().enumerate() {
                    if ui.selectable_label(i == k, *name).clicked() && i != k {
                        *f = FnSpec::default_of_kind(i);
                        if let Some(x) = fx.as_mut() {
                            let pre = x.prefix.clone();
                            x.map.retain(|k, _| !k.starts_with(&pre));
                        }
                        changed = true;
                    }
                }
            });
            if ui.add(egui::Button::new((icons::atom_sized(ic::FOLDER_OPEN, 14.0), "CSV…")).small()).on_hover_text("Import the history from a CSV / TXT / DAT file (columns: x, y, …)").clicked()
                && let Some(p) = rfd::FileDialog::new().add_filter("data", &["csv", "txt", "dat", "tsv"]).pick_file() {
                    let mut nf = FnSpec::File { path: p.display().to_string(), x_col: 0, y_col: 1, scale: 1.0, pts: vec![] };
                    if nf.reload().is_ok() {
                        *f = nf;
                        changed = true;
                    }
                }
            if let Some(d) = disp.as_deref_mut()
                && !omp::units::alternatives(yl).is_empty() {
                    ui.label(RichText::new("unit").weak());
                    unit_selector(ui, format!("{id}_yunit"), yl, d);
                }
        });
        let (ya, yb) = disp.as_deref().map(|d| display_affine(yl, d)).unwrap_or((1.0, 0.0));
        let ylab = disp.as_deref().map(|d| shown_unit(yl, d)).unwrap_or_else(|| yl.to_string());
        // `y`: the value is of the function's y quantity and is shown in the chosen display unit
        let ya_yb = (ya, yb);
        // the function type decides the keys and units of the fields (not their values)
        let proto = FnSpec::default_of_kind(f.kind_index());
        let mut row = |ui: &mut egui::Ui, label: &str, field: &str, v: &mut f64, y: bool, fx: &mut Option<FnExprs>| {
            ui.horizontal(|ui| {
                ui.label(label);
                let key = fx.as_ref().map(|x| x.key(&proto, field));
                let funit = proto.field_unit(field, &xu, yl);
                changed |= fn_field(ui, key, fx, v, y, ya_yb, &funit);
            });
        };
        match f {
            FnSpec::Const { v } => row(ui, "value", "v", v, true, fx),
            FnSpec::Ramp { y0, slope } => {
                row(ui, "y0", "y0", y0, true, fx);
                row(ui, "slope", "slope", slope, false, fx);
            }
            FnSpec::Sine { amp, freq, phase, offset } => {
                row(ui, "amplitude", "amp", amp, true, fx);
                row(ui, "frequency [Hz]", "freq", freq, false, fx);
                row(ui, "phase [rad]", "phase", phase, false, fx);
                row(ui, "offset", "offset", offset, true, fx);
            }
            FnSpec::Step { t0, y0, t1, y1 } => {
                row(ui, "x0", "t0", t0, false, fx);
                row(ui, "y0", "y0", y0, true, fx);
                row(ui, "x1", "t1", t1, false, fx);
                row(ui, "y1", "y1", y1, true, fx);
            }
            FnSpec::Pulse { t_on, t_off, value } => {
                row(ui, "on at", "t_on", t_on, false, fx);
                row(ui, "off at", "t_off", t_off, false, fx);
                row(ui, "value", "value", value, true, fx);
            }
            FnSpec::Poly { c } => {
                for (i, ci) in c.iter_mut().enumerate() {
                    row(ui, &format!("c{i}"), &format!("c{i}"), ci, false, fx);
                }
                ui.horizontal(|ui| {
                    if ui.small_button("+ term").clicked() {
                        c.push(0.0);
                        changed = true;
                    }
                    if c.len() > 1 && ui.add(egui::Button::new((icons::atom_sized(ic::MINUS, 14.0), "term")).small()).clicked() {
                        if let Some(x) = fx.as_mut() {
                            let k = format!("{}poly.c{}", x.prefix, c.len() - 1);
                            x.map.remove(&k);
                        }
                        c.pop();
                        changed = true;
                    }
                });
            }
            FnSpec::Table { pts } => {
                let base = fx.as_ref().map(|x| format!("{}table.", x.prefix));
                egui::Grid::new(format!("{id}_tab")).striped(true).show(ui, |ui| {
                    ui.label(RichText::new(xl).weak());
                    ui.label(RichText::new(&ylab).weak());
                    ui.end_row();
                    let mut remove = None;
                    for (i, p) in pts.iter_mut().enumerate() {
                        let kx = base.as_ref().map(|b| format!("{b}{i}.x"));
                        let ky = base.as_ref().map(|b| format!("{b}{i}.y"));
                        changed |= fn_field(ui, kx, fx, &mut p[0], false, (1.0, 0.0), &xu);
                        changed |= fn_field(ui, ky, fx, &mut p[1], true, ya_yb, yl);
                        if ui.small_button("×").clicked() {
                            remove = Some(i);
                        }
                        ui.end_row();
                    }
                    if let Some(i) = remove
                        && pts.len() > 1 {
                            pts.remove(i);
                            if let Some(b) = &base
                                && let Some(x) = fx.as_mut() {
                                    shift_table_exprs(x.map, b, i);
                                }
                            changed = true;
                        }
                });
                if ui.small_button("+ row").clicked() {
                    let last = pts.last().copied().unwrap_or([0.0, 0.0]);
                    pts.push([last[0] + 1.0, last[1]]);
                    changed = true;
                }
                // rows with expressions keep their place: the table is sorted when it is resolved
                let has_exprs = match (&base, fx.as_ref()) {
                    (Some(b), Some(x)) => x.map.keys().any(|k| k.starts_with(b)),
                    _ => false,
                };
                if changed && !has_exprs {
                    pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
                }
            }
            FnSpec::File { path, x_col, y_col, scale, pts } => {
                let mut reload = false;
                ui.horizontal(|ui| {
                    reload |= file_pick(ui, path, "data", &["csv", "txt", "dat", "tsv"]);
                    if ui.add(egui::Button::new(icons::atom_sized(ic::RELOAD, 14.0)).small()).on_hover_text("Reload the file").clicked() {
                        reload = true;
                    }
                });
                let header = omp::model::read_table(path).map(|(h, rows)| if h.is_empty() { (0..rows.first().map(|r| r.len()).unwrap_or(0)).map(|i| format!("column {}", i + 1)).collect() } else { h }).unwrap_or_default();
                ui.horizontal(|ui| {
                    for (lab, col) in [("x", &mut *x_col), ("y", &mut *y_col)] {
                        ui.label(lab);
                        egui::ComboBox::from_id_salt(format!("{id}_{lab}col")).selected_text(header.get(*col).cloned().unwrap_or_else(|| format!("column {}", *col + 1))).show_ui(ui, |ui| {
                            for (i, h) in header.iter().enumerate() {
                                if ui.selectable_label(*col == i, h).clicked() {
                                    *col = i;
                                    reload = true;
                                }
                            }
                        });
                    }
                    ui.label("scale");
                    reload |= num_edit(ui, scale);
                });
                ui.label(RichText::new(format!("{} points", pts.len())).small().weak());
                if reload {
                    if let Ok((_, rows)) = omp::model::read_table(path) {
                        let p = omp::model::table_points(&rows, *x_col, *y_col, *scale);
                        if !p.is_empty() {
                            *pts = p;
                        }
                    }
                    changed = true;
                }
            }
        }
        // preview
        let (x0, x1) = match f {
            FnSpec::Table { pts } | FnSpec::File { pts, .. } if !pts.is_empty() => (pts[0][0], pts[pts.len() - 1][0]),
            _ if xl.starts_with('t') => (0.0, t_end.max(1e-6)),
            _ => (0.0, 1.0),
        };
        let mut x1 = if x1 > x0 { x1 } else { x0 + 1.0 };
        // periodic functions: enough samples per period (a fixed 200 samples alias a 100 Hz sine
        // over 2 s into a jagged, wrong-frequency curve) and at most 20 periods shown
        let mut note = None;
        if let FnSpec::Sine { freq, .. } = f {
            let fr = freq.abs();
            if fr > 0.0 && (x1 - x0) * fr > 20.0 {
                x1 = x0 + 20.0 / fr;
                note = Some(format!("first 20 periods shown ({} s)", omp::model::fmt_num(x1 - x0)));
            }
        }
        let n = match f {
            FnSpec::Sine { freq, .. } => (((x1 - x0) * freq.abs() * 40.0).ceil() as usize).clamp(200, 4000),
            _ => 400,
        };
        let mut xs: Vec<f64> = (0..=n).map(|i| x0 + (x1 - x0) * i as f64 / n as f64).collect();
        // sharp corners of pulses / steps / tables exactly at their break points
        let breaks: Vec<f64> = match f {
            FnSpec::Pulse { t_on, t_off, .. } => vec![*t_on, *t_off],
            FnSpec::Step { t0, t1, .. } => vec![*t0, *t1],
            FnSpec::Table { pts } | FnSpec::File { pts, .. } => pts.iter().map(|p| p[0]).collect(),
            _ => vec![],
        };
        for b in breaks.into_iter().filter(|b| *b > x0 && *b < x1) {
            xs.push(b - 1e-9 * (x1 - x0));
            xs.push(b);
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pts: Vec<[f64; 2]> = xs.into_iter().map(|x| [x, ya * f.eval(x) + yb]).collect();
        if let Some(t) = note {
            ui.label(egui::RichText::new(t).small().weak());
        }
        Plot::new(format!("{id}_prev"))
            .height(90.0)
            .allow_drag(false)
            .allow_zoom(false)
            .allow_scroll(false)
            .show_axes([true, true])
            .x_axis_label(xl.to_string())
            .show(ui, |pu| pu.line(Line::new(ylab.clone(), pts).color(Color32::from_rgb(90, 160, 240))));
    });
    changed
}

/// Context passed from the app: resolved locations from the model preview.
pub struct EditorCtx<'a> {
    pub resolved: &'a [(u32, String, [f64; 3])],
    pub issues: &'a [omp::validate::Issue],
    /// set with `asset_id` when the user asks to open the Geometry Editor on that asset
    pub open_geom_editor: &'a mut Option<u32>,
    /// set when the user asks for something that changes the level shown (enter / explode a subassembly instance) or
    /// stores it: done by the app after the panel
    pub sub_action: &'a mut Option<(u32, SubAct)>,
}

/// What the panel of a subassembly instance asks the app to do with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubAct {
    Enter,
    Explode,
    SaveLibrary,
    SaveFile,
}

/// Label with an info icon showing `help` on hover.
pub fn label_info(ui: &mut egui::Ui, label: &str, help: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(label);
        info(ui, help);
    });
}

/// Info icon with a hover text (nothing when `help` is empty).
pub fn info(ui: &mut egui::Ui, help: &str) {
    if help.is_empty() {
        return;
    }
    icons::show(ui, ic::INFO, 13.0, Color32::from_rgb(110, 160, 230))
        .on_hover_ui(|ui| {
            ui.set_max_width(380.0);
            ui.label(help);
        });
}

/// Attribute editor of a component. Returns true when the project changed.
pub fn component_editor(ui: &mut egui::Ui, project: &mut Project, id: u32, ctx: &mut EditorCtx) -> bool {
    let mut changed = false;
    let t_end = project.study.t_end;
    let mut new_params: Vec<NewParam> = vec![];
    // the case parameters, for the expression inputs (colors, unit checks and tooltips)
    let cases = project.cases.clone();
    let ex = ExprCtx::new(&cases);
    let Some(comp) = project.comp(id).cloned() else { return false };
    if comp.sub.is_some() {
        return instance_editor(ui, project, id, ctx);
    }
    let Some(def) = library::def(&comp.kind) else {
        ui.label("unknown component type");
        return false;
    };
    let mut comp = comp;
    ui.horizontal(|ui| {
        let c = def.dim.color();
        super::icons::show(ui, super::icons::kind(def.kind), 26.0, Color32::from_rgb(c[0], c[1], c[2]));
        ui.vertical(|ui| {
            // the side panel title shows the component's type and dimensionality; the body adds category and physics
            ui.label(RichText::new(format!("{} · {}", def.cat.name(), def.physics_ref())).small().weak());
        });
    });
    ui.horizontal(|ui| {
        ui.label("Name");
        changed |= ui.add(egui::TextEdit::singleline(&mut comp.name).desired_width(160.0)).changed();
    });
    if !def.description.is_empty() {
        egui::CollapsingHeader::new(RichText::new("Description").small().weak()).id_salt(format!("desc_{id}")).default_open(false).show(ui, |ui| {
            ui.label(RichText::new(def.description).small());
        });
    }
    for i in ctx.issues.iter().filter(|i| i.comp == Some(id)) {
        let col = if i.error { Color32::from_rgb(235, 90, 80) } else { Color32::from_rgb(230, 160, 60) };
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, if i.error { ic::ERROR } else { ic::WARNING }, 14.0, col);
            ui.colored_label(col, &i.msg);
        });
    }
    ui.separator();
    let interfaces = library::interfaces_of(&comp);
    if !interfaces.is_empty() {
        ui.label(
            RichText::new(format!("Interfaces: {}", interfaces.iter().map(|p| format!("{} ({}{})", p.name, p.domain.name(), if p.owner { ", owner" } else { "" })).collect::<Vec<_>>().join(", ")))
                .small()
                .weak(),
        );
    }
    for (_, what, pos) in ctx.resolved.iter().filter(|r| r.0 == id) {
        ui.label(RichText::new(format!("↳ {what}: ({:.4}, {:.4}, {:.4}) m", pos[0], pos[1], pos[2])).small().color(Color32::from_rgb(120, 200, 255)));
    }
    let search_id = egui::Id::unique(("comp_props_search", id));
    let mut search: String = ui.data(|d| d.get_temp(search_id)).unwrap_or_default();
    let last_q_id = egui::Id::unique(("comp_props_search_last", id));
    let prev_q: Option<String> = ui.data(|d| d.get_temp(last_q_id));
    let has_any_inputs = !def.params.is_empty() || geom_binding_spec(&comp).is_some() || comp.geom.is_some() || is_material_accepting_kind(&comp.kind);
    if has_any_inputs {
        ui.horizontal(|ui| {
            icons::show(ui, ic::SEARCH, 13.0, ui.visuals().weak_text_color());
            let clear_w = if search.is_empty() { 0.0 } else { 24.0 };
            let te_w = (ui.available_width() - clear_w - 6.0).max(80.0);
            let r = ui.add(egui::TextEdit::singleline(&mut search).hint_text("Search inputs…").desired_width(te_w));
            if !search.is_empty()
                && (ui.small_button("×").on_hover_text("Clear input search").clicked()
                    || (r.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Escape))))
            {
                search.clear();
            }
        });
        ui.data_mut(|d| d.insert_temp(search_id, search.clone()));
    }
    let q = search.trim().to_lowercase();
    let search_changed = prev_q.as_deref() != Some(q.as_str());
    if search_changed {
        ui.data_mut(|d| d.insert_temp(last_q_id, q.clone()));
    }
    let auto_expand = !q.is_empty() && search_changed;
    let mut any_input_shown = false;

    let has_geom_group = def.groups().iter().any(|g| *g == "Geometry");
    let geom_confirm_id = egui::Id::unique(("props_geom_rebind", id));
    let geom_matches = q.is_empty() || "geometry".contains(&q);
    if !has_geom_group && geom_matches {
        if geom_binding_spec(&comp).is_some() || comp.geom.is_some() {
            any_input_shown = true;
        }
        changed |= component_geometry_section(ui, project, &mut comp, ctx);
    }
    if q.is_empty() || "material".contains(&q) {
        if is_material_accepting_kind(&comp.kind) {
            any_input_shown = true;
        }
        changed |= material_preset_section(ui, id, project, &mut comp);
    }
    if q.is_empty() || "spice model datasheet import".contains(&q) {
        changed |= semiconductor_import_section(ui, id, &mut comp);
    }
    let hide_mag_regions = matches!(comp.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d");
    for group in def.groups() {
        let is_geom_group = group == "Geometry";
        let group_lc = group.to_lowercase();
        let visible: Vec<&library::ParamDef> = def
            .params
            .iter()
            .filter(|p| {
                p.group == group
                    && !(hide_mag_regions && p.key == "regions")
                    && p.visible_in_cases(&comp, Some(project.study.kind), Some(&project.cases))
                    && (q.is_empty()
                        || p.label.to_lowercase().contains(&q)
                        || p.key.to_lowercase().contains(&q)
                        || group_lc.contains(&q))
            })
            .collect();
        let geom_extra = is_geom_group
            && geom_matches
            && (geom_binding_spec(&comp).is_some()
                || comp.geom.is_some()
                || (comp.kind == "cfd_body" && str_param(&comp, "source") == "Wired body")
                || (comp.kind == "sph_body" && str_param(&comp, "source") == "Wired body"));
        if visible.is_empty() && !geom_extra {
            continue;
        }
        any_input_shown = true;
        let had_rows = !visible.is_empty();
        egui::CollapsingHeader::new(RichText::new(group).strong())
            .id_salt(format!("grp_{id}_{group}"))
            .default_open(true)
            .open(auto_expand.then_some(true))
            .show(ui, |ui| {
            if had_rows {
                egui::Grid::new(format!("g_{id}_{group}")).num_columns(2).spacing([8.0, 6.0]).striped(true).show(ui, |ui| {
                    for p in visible {
                        label_info(ui, p.label, &omp::docs::param_help(def.kind, p.key));
                        let wired_iface = wired_override_ifaces(&comp.kind, p.key).iter().copied().find(|&iface| {
                            project.connections.iter().any(|c| {
                                (c.a.comp == id && c.a.interface == iface) || (c.b.comp == id && c.b.interface == iface)
                            })
                        });
                        let mut val = comp.params.get(p.key).cloned().unwrap_or_else(|| p.default.clone());
                        // display unit of this attribute (empty = the definition's unit), kept in the component
                        let mut disp = comp.units.get(p.key).cloned().unwrap_or_default();
                        let disp_before = disp.clone();
                        let auto_hint = super::auto_hint::resolve(project, &comp, p, &val, &ex, ctx.resolved, &disp);
                        let res = ui.add_enabled_ui(wired_iface.is_none(), |ui| {
                            ui.horizontal(|ui| {
                                let ed = super::tables_window::table_field(ui, &format!("{id}_{}", p.key), project, &comp.kind, p.key, &p.kind, &mut val, &mut comp.table_links, |ui, val| {
                                    value_edit(ui, &format!("{id}_{}", p.key), &p.kind, val, &mut new_params, t_end, p.key, &mut disp, &ex, &mut comp.fn_exprs, &p.default)
                                });
                                if let Some((short, detail)) = &auto_hint {
                                    let dark = ui.visuals().dark_mode;
                                    let col = if dark { Color32::from_rgb(130, 195, 245) } else { Color32::from_rgb(25, 100, 175) };
                                    ui.label(RichText::new(format!("→ {short}")).small().monospace().color(col))
                                        .on_hover_text(detail);
                                }
                                ed
                            })
                            .inner
                        });
                        let edited = res.inner;
                        if let Some(iface) = wired_iface {
                            let tip = format!("Ignored: the '{iface}' interface is wired.");
                            res.response.on_hover_text(&tip).on_disabled_hover_text(&tip);
                        }
                        if edited {
                            comp.params.insert(p.key.to_string(), val);
                            changed = true;
                        }
                        if disp != disp_before {
                            if disp.is_empty() {
                                comp.units.remove(p.key);
                            } else {
                                comp.units.insert(p.key.to_string(), disp);
                            }
                            changed = true;
                        }
                        ui.end_row();
                    }
                });
            }
            if is_geom_group {
                let cfd_body_wired = (comp.kind == "cfd_body" || comp.kind == "sph_body") && str_param(&comp, "source") == "Wired body";
                let geom_spec = geom_binding_spec(&comp);
                let has_stale_geom = geom_spec.is_none() && comp.geom.is_some();
                if cfd_body_wired {
                    if had_rows {
                        ui.add_space(4.0);
                    }
                    cfd_body_wired_notice(ui, project, id);
                }
                if let Some(ref spec) = geom_spec {
                    if had_rows || cfd_body_wired {
                        ui.add_space(4.0);
                    }
                    changed |= component_geometry_controls(ui, project, &mut comp, spec, ctx, geom_confirm_id);
                } else if has_stale_geom {
                    if had_rows || cfd_body_wired {
                        ui.add_space(4.0);
                    }
                    changed |= stale_geometry_notice(ui, project, &mut comp, geom_confirm_id);
                }
            }
        });
        if is_geom_group {
            pending_geom_rebind_modal(ui, &mut comp, geom_confirm_id, &mut changed);
        }
    }
    if matches!(comp.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d")
        && (q.is_empty() || "inline magnetic regions json".contains(&q))
    {
        any_input_shown = true;
        egui::CollapsingHeader::new(RichText::new("Inline magnetic regions (JSON)").strong())
            .id_salt(format!("mag_regs_{id}"))
            .default_open(comp.mag_regions.is_some())
            .show(ui, |ui| {
                ui.label(RichText::new("Multi-region shapes & materials (used when no Geometry Asset is bound).").small().weak());
                let fallback = match comp.params.get("regions") {
                    Some(Value::Text(s)) => s.clone(),
                    _ => String::new(),
                };
                let mut buf = comp.mag_regions.clone().unwrap_or(fallback);
                let mut edited = false;
                ui.horizontal(|ui| {
                    if ui.small_button("Load template").on_hover_text("Insert a valid multi-region JSON template").clicked() {
                        buf = match comp.kind.as_str() {
                            "mag_domain_axi" => r#"[
  { "name": "core", "material": "Non-oriented electrical steel (M19-class)", "features": [{ "Rect": { "min": [0.005, -0.02], "max": [0.015, 0.02] } }] },
  { "name": "coil", "material": "Copper", "features": [{ "Rect": { "min": [0.017, -0.015], "max": [0.025, 0.015] } }] },
  { "name": "air",  "material": "Air", "features": [{ "Rect": { "min": [0.0, -0.06], "max": [0.06, 0.06] } }] }
]"#.into(),
                            "mag_domain_3d" => r#"[
  { "name": "core", "material": "Non-oriented electrical steel (M19-class)", "use_total_potential": true, "features": [{ "Box": { "min": [-0.02, -0.02, -0.02], "max": [0.02, 0.02, 0.02] } }] },
  { "name": "air",  "material": "Air", "use_total_potential": false, "features": [{ "Box": { "min": [-0.08, -0.08, -0.08], "max": [0.08, 0.08, 0.08] } }] }
]"#.into(),
                            _ => r#"[
  { "name": "core", "material": "Non-oriented electrical steel (M19-class)", "features": [{ "Rect": { "min": [-0.02, -0.02], "max": [0.02, 0.02] } }] },
  { "name": "coil", "material": "Copper", "features": [{ "Rect": { "min": [0.025, -0.015], "max": [0.035, 0.015] } }] },
  { "name": "air",  "material": "Air", "features": [{ "Rect": { "min": [-0.08, -0.08], "max": [0.08, 0.08] } }] }
]"#.into(),
                        };
                        edited = true;
                    }
                    if !buf.trim().is_empty() && ui.small_button("Format").clicked()
                        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&buf)
                        && let Ok(pretty) = serde_json::to_string_pretty(&v)
                    {
                        buf = pretty;
                        edited = true;
                    }
                    if (comp.mag_regions.is_some() || !buf.trim().is_empty()) && ui.small_button("Clear").clicked() {
                        comp.mag_regions = None;
                        comp.params.remove("regions");
                        buf.clear();
                        changed = true;
                    }
                });
                if !buf.trim().is_empty() {
                    match serde_json::from_str::<serde_json::Value>(&buf) {
                        Ok(v) => {
                            let n = v.as_array().map(|a| a.len()).or_else(|| v.get("regions").and_then(|r| r.as_array()).map(|a| a.len())).unwrap_or(0);
                            ui.label(RichText::new(format!("Valid JSON ({n} region(s))")).small().color(Color32::from_rgb(80, 195, 120)));
                        }
                        Err(e) => {
                            ui.label(RichText::new(format!("JSON error: {e}")).small().color(Color32::from_rgb(235, 90, 80)));
                        }
                    }
                }
                if ui.add(egui::TextEdit::multiline(&mut buf).code_editor().desired_rows(6).desired_width(f32::INFINITY)).changed() || edited {
                    if buf.trim().is_empty() {
                        comp.mag_regions = None;
                        comp.params.remove("regions");
                    } else {
                        comp.mag_regions = Some(buf);
                    }
                    changed = true;
                }
            });
    }
    if !q.is_empty() && !any_input_shown {
        ui.label(RichText::new(format!("No inputs match \"{}\".", search.trim())).small().weak());
    }
    if !project.nav.is_empty() {
        // inside a subassembly: interfaces and attributes can be exposed on its block
        changed |= exposure_section(ui, project, id);
    }
    ui.add_space(6.0);
    egui::CollapsingHeader::new(RichText::new("Map appearance").strong()).id_salt(format!("look_{id}")).default_open(false).show(ui, |ui| {
        ui.horizontal(|ui| {
            if ui.button("Set image…").on_hover_text("PNG or JPEG shown in the component box (embedded in the model)").clicked()
                && let Some(path) = rfd::FileDialog::new().add_filter("Image", &["png", "jpg", "jpeg"]).pick_file()
                    && let Ok(bytes) = std::fs::read(&path)
                        && image::load_from_memory(&bytes).is_ok() {
                            comp.image = Some(omp::model::base64_encode(&bytes));
                            changed = true;
                        }
            if comp.image.is_some() && ui.button("Remove image").clicked() {
                comp.image = None;
                changed = true;
            }
        });
        let mut sz = comp.size.unwrap_or([super::canvas::BOX_W, super::canvas::BOX_H]);
        ui.horizontal(|ui| {
            ui.label("Box size");
            let a = super::numfield::bounded_drag(ui, &mut sz[0], (36.0) as f64, (600.0) as f64, |dv| dv.prefix("w "));
            let b = super::numfield::bounded_drag(ui, &mut sz[1], (30.0) as f64, (600.0) as f64, |dv| dv.prefix("h "));
            if a.changed() || b.changed() {
                comp.size = Some(sz);
                changed = true;
            }
            if comp.size.is_some() && ui.small_button("reset").clicked() {
                comp.size = None;
                changed = true;
            }
        });
        ui.label(RichText::new("Drag the bottom-right corner of the box on the map to resize it; drag an interface onto any side of its box to move it.").small().weak());
    });
    ui.add_space(6.0);
    ui.label("Notes");
    changed |= ui.add(egui::TextEdit::multiline(&mut comp.note).desired_rows(2).desired_width(f32::INFINITY)).changed();
    if changed {
        *project.comp_mut(id).unwrap() = comp;
        omp::geom::sync::sync_geometries(project);
        omp::geom::sync::prune_dangling_geom_connections(project);
        // drop connections to library interfaces that no longer exist
        let interfaces: Vec<String> = project.interfaces(id).into_iter().map(|p| p.name).collect();
        project.connections.retain(|c| !((c.a.comp == id && !interfaces.contains(&c.a.interface)) || (c.b.comp == id && !interfaces.contains(&c.b.interface))));
    }
    apply_new_params(project, new_params);
    changed
}

fn is_material_accepting_kind(kind: &str) -> bool {
    super::materials_editor::accepts_material(kind)
}

/// Tight preferred width for the component properties side panel based on the selected
/// component's visible attributes and sections, avoiding excess blank space.
pub fn preferred_panel_width(project: &Project, id: u32) -> f32 {
    let Some(comp) = project.comp(id) else {
        return 260.0;
    };
    if comp.sub.is_some() {
        return 300.0;
    }
    let Some(def) = library::def(&comp.kind) else {
        return 260.0;
    };
    let mut w: f32 = 34.0 + def.name.chars().count() as f32 * 7.8 + 64.0;
    w = w.max(216.0);
    if comp.geom.is_some() || geom_binding_spec(comp).is_some() {
        w = w.max(290.0);
    }
    if is_material_accepting_kind(&comp.kind) {
        w = w.max(260.0);
    }
    let mut max_left: f32 = 0.0;
    let mut max_right: f32 = 0.0;
    for p in &def.params {
        if !p.visible_in_cases(comp, Some(project.study.kind), Some(&project.cases)) {
            continue;
        }
        let lw = p.label.chars().count() as f32 * 7.2 + 22.0;
        let rw = match &p.kind {
            ParamKind::Bool => 32.0,
            ParamKind::Int => 120.0,
            ParamKind::Num(u) => if u.is_empty() { 110.0 } else { 152.0 },
            ParamKind::Vec3(u) => if u.is_empty() { 185.0 } else { 228.0 },
            ParamKind::Choice(_) | ParamKind::DynChoice(_) => {
                let cur_len = match comp.params.get(p.key) {
                    Some(Value::Choice(s) | Value::Text(s) | Value::Param(s)) => s.chars().count(),
                    _ => p.default.display().chars().count(),
                };
                (cur_len as f32 * 7.2 + 34.0).clamp(96.0, 210.0) + 34.0
            }
            ParamKind::Text => 185.0,
            ParamKind::File(_, _) => 205.0,
            ParamKind::Func(_, _) => 215.0,
        };
        max_left = max_left.max(lw);
        max_right = max_right.max(rw);
    }
    if max_left > 0.0 {
        w = w.max(max_left + 10.0 + max_right);
    }
    (w + 32.0).clamp(240.0, 440.0)
}

/// Material dropdown at the top of Properties for components with material fields: the model's materials and the
/// built-in presets, "New material…" and "Edit…" (Materials editor). See [`super::materials_editor::material_field`].
fn material_preset_section(ui: &mut egui::Ui, id: u32, project: &Project, comp: &mut Component) -> bool {
    if !is_material_accepting_kind(&comp.kind) {
        return false;
    }
    super::materials_editor::material_field(ui, id, project, comp)
}

fn is_semiconductor_kind(kind: &str) -> bool {
    matches!(kind, "el_mosfet" | "el_igbt" | "el_nmos" | "el_pmos" | "el_npn" | "el_pnp" | "el_diode")
}

fn tdb_cli_kind_flag(kind: &str) -> &'static str {
    match kind {
        "el_mosfet" => "mosfet",
        "el_igbt" => "igbt",
        "el_diode" => "diode",
        "el_nmos" => "nmos",
        "el_pmos" => "pmos",
        "el_npn" => "npn",
        "el_pnp" => "pnp",
        _ => "mosfet",
    }
}

fn looks_like_raw_tdb_json(raw: &str) -> bool {
    let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(raw) else {
        return false;
    };
    !map.contains_key("kind")
        && (map.contains_key("switch")
            || map.contains_key("c_oss")
            || map.contains_key("housing_type")
            || map.contains_key("manufacturer")
            || map.contains_key("v_abs_max"))
}

fn imported_kind_label(dev: &omp::circuit::devices::ImportedDevice) -> &'static str {
    use omp::circuit::devices::{ImportedDevice, SwitchKind};
    match dev {
        ImportedDevice::Switch { spec, .. } => match spec.kind {
            SwitchKind::Mosfet => "power MOSFET",
            SwitchKind::Igbt => "IGBT",
            SwitchKind::Diode => "diode",
            SwitchKind::Ideal => "ideal switch",
        },
        ImportedDevice::LogicMos { spec, .. } => if spec.is_pmos { "PMOS" } else { "NMOS" },
        ImportedDevice::Bjt { spec, .. } => if spec.is_pnp { "PNP BJT" } else { "NPN BJT" },
    }
}

/// Applies a validated [`ImportedDevice`] (`omp-device/v1`) onto a semiconductor component's
/// `Custom` parameters, returning the imported device label on success.
fn apply_imported_device(comp: &mut Component, imported: omp::circuit::devices::ImportedDevice) -> Result<String, String> {
    use omp::circuit::devices::{ImportedDevice, SwitchKind};
    let set_num = |comp: &mut Component, k: &str, v: f64| {
        comp.params.insert(k.to_string(), Value::Num(v));
    };
    let set_bool = |comp: &mut Component, k: &str, v: bool| {
        comp.params.insert(k.to_string(), Value::Bool(v));
    };
    let set_choice = |comp: &mut Component, k: &str, v: &str| {
        comp.params.insert(k.to_string(), Value::Choice(v.to_string()));
    };
    let apply_power_losses_and_thermal = |comp: &mut Component, spec: &omp::circuit::devices::SwitchSpec, is_diode: bool| {
        // Component parameters `eon`, `eoff`, `err` are stored in mJ (`LossSpec` is in J).
        set_num(comp, "eon", if is_diode { 0.0 } else { spec.loss.e_on * 1e3 });
        set_num(comp, "eoff", if is_diode { 0.0 } else { spec.loss.e_off * 1e3 });
        set_num(comp, "err", spec.loss.e_rr * 1e3);
        set_num(comp, "i_ref", spec.loss.i_ref);
        set_num(comp, "v_ref", spec.loss.v_ref);
        set_num(comp, "ke", spec.loss.ke);
        set_num(comp, "kv", spec.loss.kv);
        set_num(comp, "tc_e", spec.loss.tc_e);
        if spec.thermal.r_jc > 0.0 {
            set_bool(comp, "thermal", true);
            set_num(comp, "rth_jc", spec.thermal.r_jc);
            set_num(comp, "tau1", spec.thermal.tau1);
            set_num(comp, "tau2", spec.thermal.tau2);
            if spec.thermal.r_ca > 0.0 {
                set_num(comp, "r_ca", spec.thermal.r_ca);
            }
        } else {
            set_bool(comp, "thermal", false);
        }
    };

    let comp_kind = comp.kind.clone();
    match (comp_kind.as_str(), imported) {
        ("el_mosfet", ImportedDevice::Switch { name, spec }) if spec.kind == SwitchKind::Mosfet => {
            set_choice(comp, "preset", "Custom");
            set_bool(comp, "use_curve", false);
            set_num(comp, "vth", spec.v_th);
            set_num(comp, "rds_on", spec.r_on);
            set_num(comp, "tc_r", spec.tc_r);
            if let Some(d) = spec.diode {
                set_num(comp, "vf", d.vf);
                set_num(comp, "rd", d.rd);
            }
            apply_power_losses_and_thermal(comp, &spec, false);
            Ok(name)
        }
        ("el_igbt", ImportedDevice::Switch { name, spec }) if spec.kind == SwitchKind::Igbt => {
            set_choice(comp, "preset", "Custom");
            set_bool(comp, "use_curve", false);
            set_num(comp, "vth", spec.v_th);
            set_num(comp, "vce0", spec.v_ce0);
            set_num(comp, "rce", spec.r_ce);
            set_num(comp, "tc_vce", spec.tc_vce);
            if let Some(d) = spec.diode {
                set_num(comp, "vf", d.vf);
                set_num(comp, "rd", d.rd);
            }
            apply_power_losses_and_thermal(comp, &spec, false);
            Ok(name)
        }
        ("el_diode", ImportedDevice::Switch { name, spec }) if spec.kind == SwitchKind::Diode => {
            set_choice(comp, "mode", "Piecewise linear (V_f + r_d)");
            set_choice(comp, "preset", "Custom");
            set_bool(comp, "use_curve", false);
            if let Some(d) = spec.diode {
                set_num(comp, "vf", d.vf);
                set_num(comp, "rd", d.rd);
                set_num(comp, "tc_vf", d.tc_vf);
            }
            apply_power_losses_and_thermal(comp, &spec, true);
            Ok(name)
        }
        (k @ ("el_nmos" | "el_pmos"), ImportedDevice::LogicMos { name, spec }) => {
            let is_pmos = k == "el_pmos";
            if spec.is_pmos != is_pmos {
                return Err(format!(
                    "device JSON is {}, but this component is {} ({k})",
                    if spec.is_pmos { "PMOS" } else { "NMOS" },
                    if is_pmos { "PMOS" } else { "NMOS" }
                ));
            }
            set_choice(comp, "preset", "Custom");
            // Clear raw device_json override so all imported Custom parameters are directly editable.
            comp.params.insert("device_json".to_string(), Value::Text(String::new()));
            set_num(comp, "w", spec.w);
            set_num(comp, "l", spec.l);
            set_num(comp, "vth0", if is_pmos { -spec.vth0.abs() } else { spec.vth0.abs() });
            set_num(comp, "mu0", spec.mu0);
            set_num(comp, "tox", spec.tox);
            set_num(comp, "gamma", spec.gamma);
            set_num(comp, "phi_f", if spec.phi_f < 0.55 { 2.0 * spec.phi_f } else { spec.phi_f });
            set_num(comp, "lambda", spec.lambda);
            set_num(comp, "vsat", spec.vsat);
            set_num(comp, "theta", spec.theta);
            set_num(comp, "dibl", spec.dibl);
            set_num(comp, "alpha_vth", if is_pmos { -spec.alpha_vth } else { spec.alpha_vth });
            set_num(comp, "k_mu", spec.k_mu.abs());
            let cj0_area = if spec.cj0 > 0.0 && spec.cj0 < 1e-8 {
                spec.cj0 / (3.0 * spec.w * spec.l).max(1e-18)
            } else if spec.cj0 >= 1e-8 {
                spec.cj0
            } else {
                1.0e-3
            };
            set_num(comp, "cj0", cj0_area);
            set_num(comp, "cgso", spec.cgso);
            set_num(comp, "cgdo", spec.cgdo);
            set_num(comp, "cgbo", spec.cgbo);
            if spec.thermal.r_jc > 0.0 {
                set_bool(comp, "thermal", true);
                set_num(comp, "rth_jc", spec.thermal.r_jc);
                if spec.thermal.r_ca > 0.0 {
                    set_num(comp, "r_ca", spec.thermal.r_ca);
                }
                if spec.thermal.tau1 > 0.0 {
                    set_num(comp, "c_th", spec.thermal.tau1 / spec.thermal.r_jc);
                }
            } else {
                set_bool(comp, "thermal", false);
            }
            Ok(name)
        }
        (k @ ("el_npn" | "el_pnp"), ImportedDevice::Bjt { name, spec }) => {
            let is_pnp = k == "el_pnp";
            if spec.is_pnp != is_pnp {
                return Err(format!(
                    "device JSON is {}, but this component is {} ({k})",
                    if spec.is_pnp { "PNP" } else { "NPN" },
                    if is_pnp { "PNP" } else { "NPN" }
                ));
            }
            set_choice(comp, "preset", "Custom");
            comp.params.insert("device_json".to_string(), Value::Text(String::new()));
            set_num(comp, "is", spec.is);
            set_num(comp, "bf", spec.bf);
            set_num(comp, "br", spec.br);
            set_num(comp, "nf", spec.nf);
            set_num(comp, "nr", spec.nr);
            set_num(comp, "vaf", spec.vaf);
            set_num(comp, "var", spec.var);
            set_num(comp, "ikf", spec.ikf);
            set_num(comp, "rb", spec.rb);
            set_num(comp, "rc", spec.rc);
            set_num(comp, "re", spec.re);
            set_num(comp, "cje", spec.cje);
            set_num(comp, "cjc", spec.cjc);
            set_num(comp, "tf", spec.tf);
            set_num(comp, "tr", spec.tr);
            set_num(comp, "eg", spec.eg);
            set_num(comp, "xti", spec.xti);
            set_num(comp, "xtb", spec.xtb);
            if spec.thermal.r_jc > 0.0 {
                set_bool(comp, "thermal", true);
                set_num(comp, "rth_jc", spec.thermal.r_jc);
                if spec.thermal.r_ca > 0.0 {
                    set_num(comp, "r_ca", spec.thermal.r_ca);
                }
                if spec.thermal.tau1 > 0.0 {
                    set_num(comp, "c_th", spec.thermal.tau1 / spec.thermal.r_jc);
                }
            } else {
                set_bool(comp, "thermal", false);
            }
            Ok(name)
        }
        (k, other) => Err(format!("device JSON is a {}, incompatible with component kind '{k}'", imported_kind_label(&other))),
    }
}

/// Device JSON (`omp-device/v1`) and Transistor Database (`upb-lea/transistordatabase`) import
/// actions shown in the properties panel for supported semiconductor components.
fn semiconductor_import_section(ui: &mut egui::Ui, id: u32, comp: &mut Component) -> bool {
    if !is_semiconductor_kind(&comp.kind) {
        return false;
    }
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let msg_id = egui::Id::unique(("semi_device_import_msg", id));
    let tdb_open_id = egui::Id::unique(("semi_tdb_info_open", id));
    let mut tdb_open = ui.ctx().data(|d| d.get_temp::<bool>(tdb_open_id)).unwrap_or(false);
    let tdb_flag = tdb_cli_kind_flag(&comp.kind);
    let tdb_cmd = format!("python3 scripts/import_tdb.py <tdb_export.json> --kind {tdb_flag} -o device_omp.json");

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Import device JSON…")
            .on_hover_text("Load an omp-device/v1 JSON file (conduction curves, switching losses, Foster thermal network, or compact transistor parameters) and apply it to this component.")
            .clicked()
            && let Some(path) = rfd::FileDialog::new()
                .set_title("Import device JSON (omp-device/v1)")
                .add_filter("Device JSON", &["json"])
                .pick_file()
        {
            let file_label = path.file_name().and_then(|n| n.to_str()).unwrap_or("file");
            let res: Result<String, String> = std::fs::read_to_string(&path)
                .map_err(|e| format!("Could not read {file_label}: {e}"))
                .and_then(|raw| {
                    let parsed = omp::circuit::devices::import_device_json(&raw).map_err(|e| {
                        if looks_like_raw_tdb_json(&raw) {
                            format!("{e} — looks like a raw transistordatabase export; convert it first with `{tdb_cmd}`.")
                        } else {
                            e
                        }
                    })?;
                    apply_imported_device(comp, parsed)
                });
            match res {
                Ok(dev_name) => {
                    changed = true;
                    let summary = if dev_name.trim().is_empty() {
                        format!("Imported device parameters from {file_label} (switched to Custom).")
                    } else {
                        format!("Imported '{dev_name}' from {file_label} (switched to Custom).")
                    };
                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, summary)));
                }
                Err(err) => {
                    ui.ctx().data_mut(|d| d.insert_temp(msg_id, (false, err)));
                }
            }
        }
        if ui
            .selectable_label(tdb_open, "Transistor DB (TDB) info")
            .on_hover_text(
                "Convert locally exported upb-lea/transistordatabase JSON files to omp-device/v1 using the standalone Python script `scripts/import_tdb.py`, then import the resulting JSON here. Click to view or copy the CLI command.",
            )
            .clicked()
        {
            tdb_open = !tdb_open;
            ui.ctx().data_mut(|d| d.insert_temp(tdb_open_id, tdb_open));
        }
    });

    if tdb_open {
        egui::Frame::new()
            .fill(theme::card_fill(dark, false))
            .stroke(egui::Stroke::new(1.0, theme::card_stroke(dark)))
            .corner_radius(4.0)
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ui.label(
                    RichText::new("Convert a locally exported upb-lea/transistordatabase JSON file to omp-device/v1 using the standalone converter script, then load the output with \"Import device JSON…\":")
                        .small(),
                );
                ui.add_space(2.0);
                ui.label(RichText::new(&tdb_cmd).small().monospace().color(theme::info(dark)));
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    if ui.small_button("Copy command").on_hover_text("Copy the scripts/import_tdb.py command to the clipboard").clicked() {
                        ui.ctx().copy_text(tdb_cmd.clone());
                        ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, "Copied scripts/import_tdb.py command to clipboard.".to_string())));
                    }
                    if ui.small_button("Hide").clicked() {
                        ui.ctx().data_mut(|d| d.insert_temp(tdb_open_id, false));
                    }
                });
            });
    }

    if let Some((ok, text)) = ui.ctx().data(|d| d.get_temp::<(bool, String)>(msg_id)) {
        let col = if ok { theme::success(dark) } else { theme::error(dark) };
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, if ok { ic::CHECK } else { ic::ERROR }, 13.0, col);
            ui.label(RichText::new(&text).small().color(col));
            if ui.add(egui::Button::new(RichText::new("×").small().weak()).frame(false)).on_hover_text("Dismiss message").clicked() {
                ui.ctx().data_mut(|d| d.remove::<(bool, String)>(msg_id));
            }
        });
    }
    ui.add_space(4.0);
    changed
}

/// Fallback attributes that are ignored while one of the returned interfaces is wired.
fn wired_override_ifaces(kind: &str, key: &str) -> &'static [&'static str] {
    match (kind, key) {
        ("voltage_bc", "V") => &["pin"],
        ("cfd_body", "T_wall") => &["heat"],
        ("sph_body", "T_wall") => &["heat"],
        ("cfd_rotor", "rpm") => &["shaft"],
        ("cfd_inlet", "flow" | "T" | "x_in") => &["gas"],
        ("th_convection", "Tf") => &["fluid"],
        ("th_radiation", "Tenv") => &["env"],
        ("gas_volume" | "gas_combustor" | "gas_cylinder" | "gas_pipe", "T_wall") => &["heat"],
        ("gas_cylinder", "rpm") => &["crank", "piston"],
        ("gas_compressor" | "gas_turbine", "rpm") => &["shaft"],
        ("mag_mmf" | "mag_winding", "i_src") => &["p", "n"],
        ("ref_condenser" | "ref_evaporator", "T_in") => &["heat"],
        ("el_pv", "T_cell") => &["heat"],
        ("chem_reactor", "T_wall" | "t_end" | "n_out") => &["heat"],
        _ => &[],
    }
}

/// Reads a `Choice` or `Text` parameter from `comp`, falling back to its library default.
fn str_param(comp: &Component, k: &str) -> String {
    match comp.params.get(k) {
        Some(Value::Choice(s)) | Some(Value::Text(s)) => s.clone(),
        _ => library::def(&comp.kind)
            .and_then(|d| d.param(k))
            .map(|p| match &p.default {
                Value::Choice(s) | Value::Text(s) => s.clone(),
                _ => String::new(),
            })
            .unwrap_or_default(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GeomBindingSpec {
    dims: &'static [GeomDim],
    optional: bool,
    show_profile: bool,
    hint: Option<&'static str>,
}

fn geom_binding_spec(comp: &Component) -> Option<GeomBindingSpec> {
    let spec = match comp.kind.as_str() {
        "fe_line" => GeomBindingSpec { dims: &[GeomDim::D1], optional: false, show_profile: false, hint: None },
        "fe_shell" | "mag_domain_2d" | "mag_domain_axi" => {
            GeomBindingSpec { dims: &[GeomDim::D2], optional: comp.kind != "fe_shell", show_profile: false, hint: None }
        }
        "gas_rocket_nozzle" => {
            if str_param(comp, "geom_src") == "2D geometry (profile 'wall')" {
                GeomBindingSpec { dims: &[GeomDim::D2], optional: false, show_profile: true, hint: None }
            } else {
                return None;
            }
        }
        "pde_field_2d" | "fvm_flow_2d" => {
            if str_param(comp, "shape") == "Geometry" {
                GeomBindingSpec { dims: &[GeomDim::D2], optional: false, show_profile: false, hint: None }
            } else {
                return None;
            }
        }
        "fe_solid" | "conveyor" | "peri_solid" | "particle_cloud" | "granular" => {
            GeomBindingSpec { dims: &[GeomDim::D3], optional: false, show_profile: false, hint: None }
        }
        "mag_domain_3d" => GeomBindingSpec { dims: &[GeomDim::D3], optional: true, show_profile: false, hint: None },
        "body" => {
            if str_param(comp, "mass_mode") == "Point mass" {
                return None;
            }
            GeomBindingSpec { dims: &[GeomDim::D3], optional: true, show_profile: false, hint: None }
        }
        "floor" => GeomBindingSpec { dims: &[GeomDim::D3], optional: true, show_profile: false, hint: None },
        "vehicle_terrain" => {
            if str_param(comp, "type") == "Rigid mesh (OBJ)" {
                GeomBindingSpec { dims: &[GeomDim::D3], optional: true, show_profile: false, hint: None }
            } else {
                return None;
            }
        }
        "cfd_rotor" => {
            let is_disk = str_param(comp, "model").starts_with("Actuator disk");
            GeomBindingSpec {
                dims: &[GeomDim::D3],
                optional: true,
                show_profile: false,
                hint: is_disk.then_some("Visual preview only in Actuator disk mode; physics uses blade parameters above."),
            }
        }
        "ac_domain" => {
            if str_param(comp, "region") == "Bounded (cavity)" {
                GeomBindingSpec {
                    dims: if str_param(comp, "adim") == "3D" { &[GeomDim::D3] } else { &[GeomDim::D2] },
                    optional: true,
                    show_profile: false,
                    hint: None,
                }
            } else {
                return None;
            }
        }
        "ac_obstacle" | "ac_block" => GeomBindingSpec { dims: &[GeomDim::D3, GeomDim::D2], optional: false, show_profile: false, hint: None },
        "ac_baffle" | "ac_level" => return None,
        "cfd_domain" => GeomBindingSpec {
            dims: if str_param(comp, "dim").starts_with("2D") { &[GeomDim::D2] } else { &[GeomDim::D3] },
            optional: false,
            show_profile: false,
            hint: None,
        },
        "cfd_body" => {
            if str_param(comp, "source") == "Geometry asset" {
                GeomBindingSpec { dims: &[GeomDim::D3, GeomDim::D2], optional: false, show_profile: false, hint: None }
            } else {
                return None;
            }
        }
        "cfd_liquid" => {
            if str_param(comp, "source") == "Geometry asset" {
                GeomBindingSpec { dims: &[GeomDim::D3, GeomDim::D2], optional: false, show_profile: false, hint: None }
            } else {
                return None;
            }
        }
        "cfd_particles" => {
            if str_param(comp, "region") == "Geometry asset" {
                GeomBindingSpec { dims: &[GeomDim::D3, GeomDim::D2], optional: false, show_profile: false, hint: None }
            } else {
                return None;
            }
        }
        "cfd_inlet" => GeomBindingSpec { dims: &[GeomDim::D2, GeomDim::D1], optional: true, show_profile: false, hint: None },
        "sph_domain" => {
            if str_param(comp, "wall_mode") == "Geometry asset" {
                GeomBindingSpec {
                    dims: if str_param(comp, "dim").starts_with("2D") { &[GeomDim::D2] } else { &[GeomDim::D3] },
                    optional: false,
                    show_profile: false,
                    hint: None,
                }
            } else {
                return None;
            }
        }
        "sph_liquid" | "sph_body" => {
            if str_param(comp, "source") == "Geometry asset" {
                GeomBindingSpec { dims: &[GeomDim::D3, GeomDim::D2], optional: false, show_profile: false, hint: None }
            } else {
                return None;
            }
        }
        _ if comp.geom.is_some() => GeomBindingSpec { dims: &[GeomDim::D3, GeomDim::D2, GeomDim::D1], optional: true, show_profile: false, hint: None },
        _ => return None,
    };
    Some(spec)
}

#[derive(Clone)]
struct PendingGeomRebind {
    next_asset: Option<u32>,
    label: String,
    dropped: usize,
}

fn dropped_geom_connections(project: &Project, comp: &Component, next_asset: Option<u32>) -> usize {
    let mut sim = comp.clone();
    sim.geom = next_asset.map(|aid| GeomRef {
        asset_id: aid,
        region: None,
        profile: None,
        interfaces: Vec::new(),
    });
    if let Some(ref mut gr) = sim.geom
        && let Some(asset) = project.geometry(gr.asset_id)
    {
        omp::geom::sync::sync_geom_ref(asset, &sim.kind, &sim.params, gr);
    }
    let next_ifaces: std::collections::HashSet<String> = omp::library::interfaces_of(&sim)
        .into_iter()
        .map(|i| i.name)
        .collect();
    project
        .connections
        .iter()
        .filter(|cn| {
            (cn.a.comp == comp.id && !next_ifaces.contains(&cn.a.interface))
                || (cn.b.comp == comp.id && !next_ifaces.contains(&cn.b.interface))
        })
        .count()
}

fn apply_geom_rebind(comp: &mut Component, next_asset: Option<u32>, changed: &mut bool) {
    comp.geom = next_asset.map(|aid| GeomRef {
        asset_id: aid,
        region: None,
        profile: None,
        interfaces: Vec::new(),
    });
    *changed = true;
}

fn try_geom_rebind(
    ui: &egui::Ui,
    project: &Project,
    comp: &mut Component,
    confirm_id: egui::Id,
    next_asset: Option<u32>,
    label: String,
    changed: &mut bool,
) {
    if comp.geom.as_ref().map(|g| g.asset_id) == next_asset {
        return;
    }
    let dropped = dropped_geom_connections(project, comp, next_asset);
    if dropped >= 1 {
        ui.ctx().data_mut(|d| {
            d.insert_temp(confirm_id, PendingGeomRebind { next_asset, label, dropped });
        });
    } else {
        apply_geom_rebind(comp, next_asset, changed);
    }
}

fn cfd_body_wired_notice(ui: &mut egui::Ui, project: &Project, id: u32) {
    let mut wired_names: Vec<String> = project
        .connections
        .iter()
        .filter_map(|cn| {
            let other_id = if cn.a.comp == id && cn.a.interface == "body" {
                Some(cn.b.comp)
            } else if cn.b.comp == id && cn.b.interface == "body" {
                Some(cn.a.comp)
            } else {
                None
            }?;
            project.comp(other_id).map(|c| c.name.clone())
        })
        .collect();
    wired_names.sort_by_key(|n| n.to_lowercase());
    wired_names.dedup();
    if !wired_names.is_empty() {
        let dark = ui.visuals().dark_mode;
        ui.label(RichText::new(format!("Using geometry from wired part(s): {}", wired_names.join(", "))).small().color(theme::info(dark)));
    } else {
        ui.label(RichText::new("Wire a rigid body or FE part to the 'body' interface.").small().weak());
    }
}

fn stale_geometry_notice(ui: &mut egui::Ui, project: &Project, comp: &mut Component, confirm_id: egui::Id) -> bool {
    let Some(ref gr) = comp.geom else {
        return false;
    };
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let asset_name = project
        .geometry(gr.asset_id)
        .map(|a| a.name.clone())
        .unwrap_or_else(|| format!("#{}", gr.asset_id));
    ui.horizontal_wrapped(|ui| {
        let col = theme::warn(dark);
        icons::show(ui, ic::WARNING, 13.0, col);
        ui.label(RichText::new(format!("Bound asset '{asset_name}' is ignored in this mode.")).small().color(col));
        if ui.small_button("Unbind").clicked() {
            try_geom_rebind(ui, project, comp, confirm_id, None, "(none / unbound)".to_string(), &mut changed);
        }
    });
    changed
}

fn component_geometry_controls(
    ui: &mut egui::Ui,
    project: &mut Project,
    comp: &mut Component,
    spec: &GeomBindingSpec,
    ctx: &mut EditorCtx,
    confirm_id: egui::Id,
) -> bool {
    let mut changed = false;
    let id = comp.id;
    let dark = ui.visuals().dark_mode;

    let mut candidates: Vec<(u32, String, GeomDim)> = project
        .geometries
        .iter()
        .filter(|a| spec.dims.contains(&a.dim))
        .map(|a| (a.id, a.name.clone(), a.dim))
        .collect();
    candidates.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then_with(|| a.0.cmp(&b.0)));

    let cur_label = match &comp.geom {
        Some(gr) => project
            .geometry(gr.asset_id)
            .map(|a| format!("[{}] {}", theme::dim_badge(a.dim, dark).0, a.name))
            .unwrap_or_else(|| format!("Missing asset #{}", gr.asset_id)),
        None => "(none)".to_string(),
    };

    ui.horizontal(|ui| {
        ui.label("Asset");
        egui::ComboBox::from_id_salt(format!("geom_asset_{id}")).selected_text(&cur_label).width(160.0).show_ui(ui, |ui| {
            if spec.optional && ui.selectable_label(comp.geom.is_none(), "(none / unbound)").clicked() {
                try_geom_rebind(ui, project, comp, confirm_id, None, "(none / unbound)".to_string(), &mut changed);
            }
            for (aid, aname, adim) in &candidates {
                let sel = comp.geom.as_ref().is_some_and(|g| g.asset_id == *aid);
                let lbl = format!("[{}] {}", theme::dim_badge(*adim, dark).0, aname);
                if ui.selectable_label(sel, &lbl).clicked() {
                    try_geom_rebind(ui, project, comp, confirm_id, Some(*aid), lbl, &mut changed);
                }
            }
        });
    });

    ui.horizontal_wrapped(|ui| {
        if ui.button("+ New…").on_hover_text("Create a new Geometry Asset and bind it to this component").clicked() {
            let (mut asset, prof) = omp::geom::convert::default_asset_for(&comp.kind).unwrap_or_else(|| {
                let a = match spec.dims[0] {
                    GeomDim::D1 => omp::geom::convert::line1d("Line", [0.0; 3], [1.0, 0.0, 0.0]),
                    GeomDim::D2 => omp::geom::convert::rect2d("Sketch2D", [0.0, 0.0], [1.0, 0.5], 0.0),
                    GeomDim::D3 => omp::geom::convert::box3d("Solid3D", [0.0; 3], [0.2, 0.1, 0.1], [0.0; 3]),
                };
                (a, None)
            });
            asset.name = project.unique_geometry_name(&format!("{} Geometry", comp.name));
            let aid = project.add_geometry(asset);
            comp.geom = Some(GeomRef {
                asset_id: aid,
                region: None,
                profile: prof,
                interfaces: Vec::new(),
            });
            *ctx.open_geom_editor = Some(aid);
            changed = true;
        }
        if let Some(ref gr) = comp.geom
            && ui.add(icons::button(ic::EDIT, "Edit geometry…")).on_hover_text("Open the Geometry Editor focused on this asset").clicked()
        {
            *ctx.open_geom_editor = Some(gr.asset_id);
        }
        if spec.optional && comp.geom.is_some() && ui.button("Unbind").clicked() {
            try_geom_rebind(ui, project, comp, confirm_id, None, "(none / unbound)".to_string(), &mut changed);
        }
    });

    if let Some(hint) = spec.hint {
        ui.label(RichText::new(hint).small().weak());
    }

    if let Some(gr) = comp.geom.as_mut()
        && let Some(asset) = project.geometry(gr.asset_id).cloned()
    {
        let eff_regs = asset.effective_regions();
        if eff_regs.len() > 1 || gr.region.is_some() {
            ui.horizontal(|ui| {
                ui.label("Region");
                let cur_r = gr.region.clone().unwrap_or_else(|| "(all regions)".into());
                egui::ComboBox::from_id_salt(format!("geom_reg_{id}")).selected_text(cur_r).show_ui(ui, |ui| {
                    if ui.selectable_label(gr.region.is_none(), "(all regions)").clicked() {
                        gr.region = None;
                        changed = true;
                    }
                    for (_, rn) in &eff_regs {
                        if ui.selectable_label(gr.region.as_deref() == Some(rn.as_str()), rn).clicked() {
                            gr.region = Some(rn.clone());
                            changed = true;
                        }
                    }
                });
            });
        }

        let open_profiles: Vec<String> = asset
            .features
            .iter()
            .filter(|f| f.enabled && matches!(&f.shape, GeomOp::Sketch { closed: false, .. } | GeomOp::Polyline { closed: false, .. }))
            .map(|f| f.name.clone())
            .collect();
        if spec.show_profile || gr.profile.is_some() || (!open_profiles.is_empty() && asset.dim == GeomDim::D2) {
            ui.horizontal(|ui| {
                ui.label("Profile");
                let cur_p = gr.profile.clone().unwrap_or_else(|| "(auto)".into());
                egui::ComboBox::from_id_salt(format!("geom_prof_{id}")).selected_text(cur_p).show_ui(ui, |ui| {
                    if ui.selectable_label(gr.profile.is_none(), "(auto)").clicked() {
                        gr.profile = None;
                        changed = true;
                    }
                    for pn in &open_profiles {
                        if ui.selectable_label(gr.profile.as_deref() == Some(pn.as_str()), pn).clicked() {
                            gr.profile = Some(pn.clone());
                            changed = true;
                        }
                    }
                });
            });
        }

        let mesh_txt = match &asset.mesh_spec {
            Some(ms) if ms.enabled => format!("Meshed ({:?}, h={} m)", ms.shape, omp::model::fmt_num(ms.size)),
            _ => "Unmeshed".to_string(),
        };
        ui.label(
            RichText::new(format!(
                "{} · {} feature(s) · {} interface(s) · {}",
                theme::dim_badge(asset.dim, dark).0,
                asset.features.len(),
                asset.interfaces.len(),
                mesh_txt
            ))
            .small()
            .weak(),
        );
    }

    changed
}

fn pending_geom_rebind_modal(ui: &egui::Ui, comp: &mut Component, confirm_id: egui::Id, changed: &mut bool) {
    let id = comp.id;
    if let Some(pending) = ui.ctx().data(|d| d.get_temp::<PendingGeomRebind>(confirm_id)) {
        let mut clear_pending = false;
        egui::Modal::new(egui::Id::unique(("props_geom_rebind_modal", id))).show(ui.ctx(), |ui| {
            ui.set_width(400.0);
            ui.heading("Confirm geometry change");
            ui.label(format!(
                "Changing geometry on '{}' to {} will remove {} connected wire(s) whose interfaces no longer exist. Continue?",
                comp.name, pending.label, pending.dropped
            ));
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if ui.button(RichText::new("Continue").strong()).clicked() {
                    apply_geom_rebind(comp, pending.next_asset, changed);
                    clear_pending = true;
                }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    clear_pending = true;
                }
            });
        });
        if clear_pending {
            ui.ctx().data_mut(|d| d.remove::<PendingGeomRebind>(confirm_id));
        }
    }
}

fn component_geometry_section(ui: &mut egui::Ui, project: &mut Project, comp: &mut Component, ctx: &mut EditorCtx) -> bool {
    let spec = geom_binding_spec(comp);
    if spec.is_none() && comp.geom.is_none() {
        return false;
    }
    let mut changed = false;
    let id = comp.id;
    let confirm_id = egui::Id::unique(("props_geom_rebind", id));

    egui::CollapsingHeader::new(RichText::new("Geometry").strong()).id_salt(format!("geo_{id}")).default_open(true).show(ui, |ui| {
        if let Some(ref spec) = spec {
            changed |= component_geometry_controls(ui, project, comp, spec, ctx, confirm_id);
        } else {
            changed |= stale_geometry_notice(ui, project, comp, confirm_id);
        }
    });

    pending_geom_rebind_modal(ui, comp, confirm_id, &mut changed);

    changed
}

type UnitMap = std::collections::BTreeMap<String, String>;

/// Reads the display unit stored under `key` in the run setup (empty = default).
fn unit_get(units: &UnitMap, key: &str) -> String {
    units.get(key).cloned().unwrap_or_default()
}

/// Stores a changed display unit (removing the entry for the default); true when it changed.
fn unit_put(units: &mut UnitMap, key: &str, disp: String, before: &str) -> bool {
    if disp == before {
        return false;
    }
    if disp.is_empty() {
        units.remove(key);
    } else {
        units.insert(key.to_string(), disp);
    }
    true
}

/// Run-setup number input with unit dropdown; true when the value or the unit changed.
fn run_num(ui: &mut egui::Ui, units: &mut UnitMap, key: &str, v: &mut f64, base: &str) -> bool {
    let mut d = unit_get(units, key);
    let before = d.clone();
    let mut c = num_with_unit(ui, format!("rs_u_{key}"), v, base, &mut d).changed();
    c |= unit_put(units, key, d, &before);
    c
}

/// Run-setup time-step input (at least `min`, or 0 = automatic when `allow_zero`; checked on lost focus) with a time-unit dropdown.
fn run_step(ui: &mut egui::Ui, units: &mut UnitMap, key: &str, v: &mut f64, allow_zero: bool, min: f64) -> bool {
    let mut d = unit_get(units, key);
    let before = d.clone();
    let (a, b) = display_affine("s", &d);
    let mut c = super::numfield::checked_aff(ui, v, a, b, min, min, f64::INFINITY, allow_zero).changed();
    unit_selector(ui, format!("rs_u_{key}"), "s", &mut d);
    c |= unit_put(units, key, d, &before);
    c
}

/// Frequency range and number / spacing of the frequencies of the study sweep (two grid rows).
fn sweep_rows(ui: &mut egui::Ui, st: &mut omp::model::Study, label: &str) -> bool {
    let mut changed = false;
    label_info(ui, label, omp::docs::study_help("f_range"));
    ui.horizontal(|ui| {
        let mut d = unit_get(&st.units, "f_range");
        let before = d.clone();
        let (a, b) = display_affine("Hz", &d);
        changed |= num_edit_aff(ui, &mut st.f_min, a, b).changed();
        ui.label("…");
        changed |= num_edit_aff(ui, &mut st.f_max, a, b).changed();
        unit_selector(ui, "rs_u_f_range", "Hz", &mut d);
        changed |= unit_put(&mut st.units, "f_range", d, &before);
    });
    ui.end_row();
    label_info(ui, "Frequencies", omp::docs::study_help("n_freq"));
    ui.horizontal(|ui| {
        changed |= super::numfield::bounded_drag(ui, &mut st.n_freq, (1) as f64, (5000) as f64, |dv| dv).changed();
        changed |= ui.selectable_value(&mut st.freq_log, false, "linear").changed();
        changed |= ui.selectable_value(&mut st.freq_log, true, "logarithmic").changed();
    });
    ui.end_row();
    changed
}

pub fn run_setup(ui: &mut egui::Ui, project: &mut Project) -> bool {
    let mut changed = false;
    // the physics on the model map decide which settings are offered
    let scope = omp::scope::RunScope::of(project);
    if scope.has_study() && !scope.allows(project.study.kind) {
        // e.g. Modal after the last Chrono part was removed
        if let Some(k) = scope.study_kinds().first() {
            project.study.kind = *k;
            changed = true;
        }
    }
    // which Chrono system this model will run on
    let mc_status = if !scope.mech {
        String::new()
    } else if !omp::chrono::multicore_available() {
        "this build has no Chrono::Multicore: standard ChSystem (OpenMP-parallel FEA and collision)".to_string()
    } else if omp::assemble::use_multicore(project) {
        "this model runs on ChSystemMulticore (parallel collision detection and solver)".to_string()
    } else {
        match omp::assemble::multicore_compatible(project) {
            Ok(n) => format!("standard ChSystem ({n} colliding bodies; Auto uses Chrono::Multicore from {})", omp::assemble::MULTICORE_AUTO_BODIES),
            Err(e) => format!("standard ChSystem: {e}"),
        }
    };
    let min_dt = omp::scope::min_dt_for(project);
    let pardiso_advice = omp::model::LinearSolver::pardiso_advice(project);
    let sweep_comps: Vec<(String, String, Vec<String>)> = project
        .components
        .iter()
        .map(|c| {
            let attrs: Vec<String> = library::def(&c.kind)
                .map(|d| {
                    d.params
                        .iter()
                        .filter(|p| matches!(p.kind, library::ParamKind::Num(_) | library::ParamKind::Func(_, _)))
                        .map(|p| p.key.to_string())
                        .collect()
                })
                .unwrap_or_default();
            (c.name.clone(), c.kind.clone(), attrs)
        })
        .collect();
    let has_cfd = project.components.iter().any(|c| omp::cfd::is_cfd(&c.kind) || omp::sph::is_sph(&c.kind));
    let has_thermal = scope.thermal;
    let has_gas = scope.gas;
    let has_hyd = project.components.iter().any(|c| omp::hyd::is_hyd(&c.kind));
    let has_refrig = project.components.iter().any(|c| omp::refrig::is_refrig(&c.kind));
    let has_mag = scope.magnetic;
    let has_control = project.components.iter().any(|c| omp::control::is_control(&c.kind));
    let has_mech = project.components.iter().any(|c| {
        let k = c.kind.as_str();
        !omp::circuit::is_circuit(k)
            && !k.starts_with("mag_")
            && !omp::thermal_net::is_thermal(k)
            && !omp::gas::is_gas(k)
            && !omp::cfd::is_cfd(k)
            && !omp::sph::is_sph(k)
            && !omp::hyd::is_hyd(k)
            && !omp::refrig::is_refrig(k)
            && !omp::control::is_control(k)
            && !omp::chem::is_chem(k)
            && !omp::wbm_link::is_wbm(k)
            && !omp::wbm_link::is_acoustic(k)
            && !omp::electrochem::comps::is_echem(k)
            && !omp::mhd::comps::is_mhd(k)
            && !omp::pde::rf_topopt_comps::is_rf_topopt(k)
            && !omp::topopt::comps::is_topopt_comp(k)
            && !omp::soft::cavity_link::is_soft(k)
    });
    let st = &mut project.study;
    ui.heading("Run Setup");
    ui.label(RichText::new("Analysis type, solver and physics settings shared by all cases. Only the settings of the physics placed on the model map are shown.").weak());
    ui.add_space(6.0);
    if scope.empty {
        ui.label(RichText::new("The model map is empty: place components to see the settings that apply to them.").weak());
        return changed;
    }
    // families listed in the hint of the study section
    let families: Vec<&str> = [(scope.mech, "mechanics"), (scope.circuit, "electrical circuit"), (scope.magnetic, "magnetics"), (scope.thermal, "heat network"), (scope.gas, "gas dynamics"), (scope.wbm, "acoustics"), (scope.chem, "chemistry")]
        .into_iter()
        .filter_map(|(on, n)| on.then_some(n))
        .collect();
    egui::ScrollArea::vertical().id_salt("runsetup_scroll").show(ui, |ui| {
        ui.label(RichText::new(format!("Model physics: {}", families.join(", "))).small().weak());
        ui.add_space(4.0);
        // ------------------------------------------------------------------ study
        if scope.has_study() {
            section(ui, "Study settings", "What is computed: the study type and its time / frequency range or number of modes.", |ui| {
                egui::Grid::new("rs_study").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    label_info(ui, "Study", omp::docs::study_help("kind"));
                    egui::ComboBox::from_id_salt("study").selected_text(st.kind.name()).width(260.0).show_ui(ui, |ui| {
                        for k in scope.study_kinds() {
                            changed |= ui.selectable_value(&mut st.kind, k, k.name()).changed();
                        }
                    });
                    ui.end_row();
                    match st.kind {
                        StudyKind::Transient => {
                            for (l, k, v) in [("End time", "t_end", &mut st.t_end), ("Time step", "dt", &mut st.dt), ("Output interval", "out_dt", &mut st.out_dt)] {
                                label_info(ui, l, omp::docs::study_help(k));
                                ui.horizontal(|ui| {
                                    changed |= run_step(ui, &mut st.units, k, v, false, min_dt);
                                });
                                ui.end_row();
                            }
                            ui.label("");
                            ui.label(RichText::new(format!("Scientific notation is accepted (1e-6); the smallest time step is {} s.", omp::model::fmt_sci(min_dt))).small().weak());
                            ui.end_row();
                            let dt_macro = st.dt.max(min_dt);
                            let n = (st.t_end / dt_macro).ceil().max(1.0);
                            let sub_mech = st.substeps.mech_dt > 0.0 && st.substeps.mech_dt < dt_macro * (1.0 - 1e-9);
                            let out_eff = if sub_mech {
                                let n_sub = (dt_macro / st.substeps.mech_dt).ceil().clamp(1.0, 10_000.0);
                                st.out_dt.max(dt_macro / n_sub)
                            } else {
                                let every = (st.out_dt / dt_macro).round().max(1.0);
                                every * dt_macro
                            };
                            let n_frames = (st.t_end.max(0.0) / out_eff.max(min_dt) + 1e-9).floor() + 1.0;
                            let summary = if sub_mech && st.out_dt < dt_macro * (1.0 - 1e-9) {
                                format!("{n:.0} macro steps, ≈ {n_frames:.0} output frames (sub-macro via Mechanics/DEM substep)")
                            } else {
                                format!("{n:.0} steps, ≈ {n_frames:.0} output frames")
                            };
                            ui.label("");
                            ui.label(RichText::new(summary).weak());
                            ui.end_row();
                        }
                        StudyKind::Static => {
                            if scope.mech {
                                label_info(ui, "Nonlinear (Newton)", omp::docs::study_help("static_nonlinear"));
                                changed |= ui.checkbox(&mut st.static_nonlinear, "DoStaticNonlinear (else DoStaticLinear)").changed();
                                ui.end_row();
                                label_info(ui, "Continuation", omp::docs::study_help("static_continuation"));
                                egui::ComboBox::from_id_salt("static_continuation").selected_text(st.static_continuation.name()).show_ui(ui, |ui| {
                                    for c in omp::model::StaticContinuation::ALL {
                                        changed |= ui.selectable_value(&mut st.static_continuation, c, c.name()).changed();
                                    }
                                });
                                ui.end_row();
                                if st.static_continuation == omp::model::StaticContinuation::ArcLength {
                                    label_info(ui, "Final load factor", omp::docs::study_help("arc_lambda_end"));
                                    changed |= num_edit(ui, &mut st.arc_lambda_end);
                                    ui.end_row();
                                    label_info(ui, "First load increment", omp::docs::study_help("arc_dlambda"));
                                    changed |= num_edit(ui, &mut st.arc_dlambda);
                                    ui.end_row();
                                    label_info(ui, "Maximum steps", omp::docs::study_help("arc_steps"));
                                    changed |= super::numfield::bounded_drag(ui, &mut st.arc_steps, (1) as f64, (10000) as f64, |dv| dv).changed();
                                    ui.end_row();
                                }
                            }
                            if scope.circuit || scope.thermal {
                                ui.label("");
                                ui.label(RichText::new(match (scope.circuit, scope.thermal) {
                                    (true, true) => "Circuit: DC operating point (capacitors open, inductors shorted); heat network: steady heat balance.",
                                    (true, false) => "Circuit: DC operating point (capacitors open, inductors shorted).",
                                    _ => "Heat network: steady heat balance (without FE coupling).",
                                }).small().weak());
                                ui.end_row();
                            }
                            if scope.sweep(StudyKind::Static) {
                                changed |= sweep_rows(ui, st, "Acoustic frequency range");
                            }
                        }
                        StudyKind::Modal => {
                            label_info(ui, "Number of modes", omp::docs::study_help("n_modes"));
                            changed |= super::numfield::bounded_drag(ui, &mut st.n_modes, (1) as f64, (200) as f64, |dv| dv).changed();
                            ui.end_row();
                            label_info(ui, "Damped modes", omp::docs::study_help("damped_modal"));
                            changed |= ui.checkbox(&mut st.damped_modal, "ChModalSolverDamped (complex modes, damping ratios)").changed();
                            ui.end_row();
                            label_info(ui, "Static pre-load", omp::docs::study_help("modal_preload"));
                            changed |= ui.checkbox(&mut st.modal_preload, "solve static equilibrium first (gravity / loads)").changed();
                            ui.end_row();
                            if scope.sweep(StudyKind::Modal) {
                                changed |= sweep_rows(ui, st, "Acoustic frequency range");
                            }
                        }
                        StudyKind::Buckling => {
                            label_info(ui, "Number of load factors", omp::docs::study_help("n_modes"));
                            changed |= super::numfield::bounded_drag(ui, &mut st.n_modes, (1) as f64, (200) as f64, |dv| dv).changed();
                            ui.end_row();
                        }
                        StudyKind::Frequency => {
                            changed |= sweep_rows(ui, st, "Frequency range");
                            if scope.mech {
                                label_info(ui, "Structural loss factor η", omp::docs::study_help("loss_factor"));
                                ui.horizontal(|ui| {
                                    changed |= num_edit(ui, &mut st.loss_factor);
                                    ui.label(RichText::new(format!("(≈ damping ratio {} at resonance)", omp::model::fmt_num(st.loss_factor / 2.0))).weak());
                                });
                                ui.end_row();
                                label_info(ui, "Static pre-load", omp::docs::study_help("modal_preload"));
                                changed |= ui.checkbox(&mut st.modal_preload, "linearize about the static equilibrium (gravity / constant loads)").changed();
                                ui.end_row();
                            }
                        }
                        StudyKind::DcSweep => {
                            let ds = &mut st.dc_sweep;
                            ui.label("Primary component");
                            ui.horizontal(|ui| {
                                changed |= ui.add(egui::TextEdit::singleline(&mut ds.primary_comp).desired_width(150.0).hint_text("e.g. Vgs")).changed();
                                egui::ComboBox::from_id_salt("dc_pri_comp")
                                    .selected_text("Pick…")
                                    .width(90.0)
                                    .show_ui(ui, |ui| {
                                        for (name, kind, _) in &sweep_comps {
                                            if kind.starts_with("el_") && ui.selectable_label(ds.primary_comp == *name, name).clicked() {
                                                ds.primary_comp = name.clone();
                                                changed = true;
                                            }
                                        }
                                    });
                            });
                            ui.end_row();
                            ui.label("Primary attribute");
                            ui.horizontal(|ui| {
                                changed |= ui.add(egui::TextEdit::singleline(&mut ds.primary_attr).desired_width(150.0).hint_text("dc")).changed();
                                if let Some((_, _, attrs)) = sweep_comps.iter().find(|(n, _, _)| *n == ds.primary_comp) && !attrs.is_empty() {
                                    egui::ComboBox::from_id_salt("dc_pri_attr")
                                        .selected_text("Attr…")
                                        .width(90.0)
                                        .show_ui(ui, |ui| {
                                            for a in attrs {
                                                if ui.selectable_label(ds.primary_attr == *a, a).clicked() {
                                                    ds.primary_attr = a.clone();
                                                    changed = true;
                                                }
                                            }
                                        });
                                }
                            });
                            ui.end_row();
                            ui.label("Sweep range (start … stop)");
                            ui.horizontal(|ui| {
                                changed |= num_edit(ui, &mut ds.start);
                                ui.label("…");
                                changed |= num_edit(ui, &mut ds.stop);
                            });
                            ui.end_row();
                            ui.label("Points & spacing");
                            ui.horizontal(|ui| {
                                changed |= super::numfield::bounded_drag(ui, &mut ds.steps, (2) as f64, (2000) as f64, |dv| dv).changed();
                                changed |= ui.selectable_value(&mut ds.log, false, "linear").changed();
                                changed |= ui.selectable_value(&mut ds.log, true, "logarithmic").changed();
                            });
                            ui.end_row();
                            ui.label("Secondary parametric sweep");
                            changed |= ui.checkbox(&mut ds.secondary_enabled, "Nested family sweep").changed();
                            ui.end_row();
                            if ds.secondary_enabled {
                                ui.label("Secondary component");
                                ui.horizontal(|ui| {
                                    changed |= ui.add(egui::TextEdit::singleline(&mut ds.secondary_comp).desired_width(150.0).hint_text("e.g. Vgs")).changed();
                                    egui::ComboBox::from_id_salt("dc_sec_comp")
                                        .selected_text("Pick…")
                                        .width(90.0)
                                        .show_ui(ui, |ui| {
                                            for (name, kind, _) in &sweep_comps {
                                                if kind.starts_with("el_") && ui.selectable_label(ds.secondary_comp == *name, name).clicked() {
                                                    ds.secondary_comp = name.clone();
                                                    changed = true;
                                                }
                                            }
                                        });
                                });
                                ui.end_row();
                                ui.label("Secondary attribute");
                                ui.horizontal(|ui| {
                                    changed |= ui.add(egui::TextEdit::singleline(&mut ds.secondary_attr).desired_width(150.0).hint_text("dc")).changed();
                                    if let Some((_, _, attrs)) = sweep_comps.iter().find(|(n, _, _)| *n == ds.secondary_comp) && !attrs.is_empty() {
                                        egui::ComboBox::from_id_salt("dc_sec_attr")
                                            .selected_text("Attr…")
                                            .width(90.0)
                                            .show_ui(ui, |ui| {
                                                for a in attrs {
                                                    if ui.selectable_label(ds.secondary_attr == *a, a).clicked() {
                                                        ds.secondary_attr = a.clone();
                                                        changed = true;
                                                    }
                                                }
                                            });
                                    }
                                });
                                ui.end_row();
                                ui.label("Secondary values");
                                let buf_id = egui::Id::unique("dc_sec_vals_buf");
                                let mut txt = ui.data(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| {
                                    ds.secondary_values.iter().map(|v| omp::model::fmt_num(*v)).collect::<Vec<_>>().join(", ")
                                });
                                let resp = ui.add(egui::TextEdit::singleline(&mut txt).desired_width(240.0).hint_text("e.g. 0.6, 0.9, 1.2, 1.5, 1.8"));
                                if resp.changed() {
                                    let parsed: Vec<f64> = txt
                                        .split([',', ';', ' '])
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                        .filter_map(|s| omp::model::parse_sci(s))
                                        .filter(|v| v.is_finite())
                                        .collect();
                                    if !parsed.is_empty() {
                                        ds.secondary_values = parsed;
                                        changed = true;
                                    }
                                    ui.data_mut(|d| d.insert_temp(buf_id, txt));
                                } else if !resp.has_focus() {
                                    let canonical = ds.secondary_values.iter().map(|v| omp::model::fmt_num(*v)).collect::<Vec<_>>().join(", ");
                                    ui.data_mut(|d| d.insert_temp(buf_id, canonical));
                                }
                                ui.end_row();
                            }
                        }
                    }
                });
                if st.kind == StudyKind::Transient
                    && (has_mech || has_cfd || has_thermal || has_gas || has_hyd || has_refrig || has_mag || has_control || !st.substeps.is_default())
                {
                    ui.add_space(6.0);
                    egui::CollapsingHeader::new(RichText::new("Per-physics time steps (multi-rate)").strong())
                        .id_salt("rs_multirate_hdr")
                        .default_open(!st.substeps.is_default())
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new(
                                    "Choose Fixed (legacy), Auto-adaptive (physics-aware multi-rate stepping, FEA hibernation, H211b thermal control, async CFD overlap and power-bond monitoring), or Custom multi-rate with explicit per-physics cadences.",
                                )
                                .small()
                                .weak(),
                            );
                            ui.add_space(4.0);
                            egui::Grid::new("rs_multirate_mode").num_columns(2).spacing([12.0, 6.0]).show(ui, |ui| {
                                ui.label("Stepping mode");
                                egui::ComboBox::from_id_salt("rs_stepping_mode")
                                    .selected_text(st.substeps.mode.name())
                                    .show_ui(ui, |ui| {
                                        for m in omp::model::SteppingMode::ALL {
                                            if ui.selectable_label(st.substeps.mode == m, m.name()).clicked() && st.substeps.mode != m {
                                                st.substeps.mode = m;
                                                changed = true;
                                            }
                                        }
                                    });
                                ui.end_row();
                                if st.substeps.mode != omp::model::SteppingMode::Fixed {
                                    ui.label("Accuracy preset");
                                    ui.horizontal(|ui| {
                                        egui::ComboBox::from_id_salt("rs_accuracy_preset")
                                            .selected_text(st.substeps.accuracy.name())
                                            .show_ui(ui, |ui| {
                                                for a in omp::model::AccuracyPreset::ALL {
                                                    if ui.selectable_label(st.substeps.accuracy == a, a.name()).clicked() && st.substeps.accuracy != a {
                                                        st.substeps.accuracy = a;
                                                        changed = true;
                                                    }
                                                }
                                            });
                                        let (dt_tol, v_imp, eps_e) = st.substeps.accuracy_tols();
                                        ui.label(
                                            RichText::new(format!("ΔT ≤ {dt_tol} K, v_imp = {v_imp} m/s, ε_E ≤ {:.1}%", eps_e * 100.0))
                                                .small()
                                                .weak(),
                                        );
                                    });
                                    ui.end_row();
                                }
                            });
                            if st.substeps.mode == omp::model::SteppingMode::CustomMultiRate {
                                ui.add_space(4.0);
                                changed |= ui
                                    .checkbox(&mut st.substeps.adaptive_mech, "Adaptive mechanics / hibernation")
                                    .on_hover_text("Activity-aware contact TOI / normal-velocity step adaptation and FEA quiescence hibernation.")
                                    .changed();
                                changed |= ui
                                    .checkbox(&mut st.substeps.adaptive_thermal, "Adaptive thermal (H211b)")
                                    .on_hover_text("Söderlind H211b adaptive thermal substepping for Arrhenius reactions and PCM mushy zones.")
                                    .changed();
                                changed |= ui
                                    .checkbox(&mut st.substeps.async_cfd, "Async CPU/GPU CFD overlap")
                                    .on_hover_text("Pipeline GPU LBM steps concurrently with CPU Chrono substeps when weakly coupled (added-mass ratio < 0.8).")
                                    .changed();
                                changed |= ui
                                    .checkbox(&mut st.substeps.power_bond_monitor, "Power-bond energy monitor")
                                    .on_hover_text("Sadjina (2017) interface energy residual monitor with automatic ZOH order-drop guardrail.")
                                    .changed();
                            }
                            ui.add_space(4.0);
                            let dt_macro = st.dt.max(min_dt);
                            egui::Grid::new("rs_multirate").num_columns(2).spacing([12.0, 6.0]).striped(true).show(ui, |ui| {
                                let rows: [(bool, bool, &str, &mut f64); 8] = [
                                    (has_mech || st.substeps.mech_dt > 0.0, false, "Mechanics / Contact / DEM", &mut st.substeps.mech_dt),
                                    (has_cfd || st.substeps.cfd_dt > 0.0, true, "CFD exchange", &mut st.substeps.cfd_dt),
                                    (has_thermal || st.substeps.thermal_dt > 0.0, true, "Thermal network", &mut st.substeps.thermal_dt),
                                    (has_gas || st.substeps.gas_dt > 0.0, true, "Gas dynamics", &mut st.substeps.gas_dt),
                                    (has_hyd || st.substeps.hyd_dt > 0.0, true, "Hydraulics", &mut st.substeps.hyd_dt),
                                    (has_refrig || st.substeps.refrig_dt > 0.0, true, "Refrigerant", &mut st.substeps.refrig_dt),
                                    (has_mag || st.substeps.mag_dt > 0.0, true, "Magnetics", &mut st.substeps.mag_dt),
                                    (has_control || st.substeps.control_dt > 0.0, true, "Control blocks", &mut st.substeps.control_dt),
                                ];
                                for (show_row, allow_coarse, label, val) in rows {
                                    if !show_row {
                                        continue;
                                    }
                                    ui.label(label);
                                    ui.horizontal(|ui| {
                                        let speed = (val.abs() * 0.01).max(1e-4);
                                        let dv = egui::DragValue::new(&mut *val)
                                            .speed(speed)
                                            .range(0.0..=f64::MAX)
                                            .suffix(" s")
                                            .custom_formatter(|n, _| omp::model::fmt_sci(n))
                                            .custom_parser(omp::model::parse_sci);
                                        changed |= ui.add(dv).changed();
                                        let badge = if *val <= 0.0 {
                                            "auto (Study dt)".to_string()
                                        } else if *val < dt_macro * (1.0 - 1e-9) {
                                            let n = (dt_macro / *val).ceil().clamp(1.0, 10_000.0) as usize;
                                            format!("{n} substeps / step")
                                        } else if *val > dt_macro * (1.0 + 1e-9) {
                                            if allow_coarse {
                                                let k = (*val / dt_macro).ceil().max(1.0) as usize;
                                                format!("every {k} steps")
                                            } else {
                                                "follows Study dt (1 step)".to_string()
                                            }
                                        } else {
                                            "1 step / macro step".to_string()
                                        };
                                        ui.label(RichText::new(badge).small().weak());
                                    });
                                    ui.end_row();
                                }
                            });
                            if !st.substeps.is_default() {
                                ui.add_space(4.0);
                                if ui.button("Reset all to Study dt").clicked() {
                                    st.substeps = omp::model::PhysicsSteps::default();
                                    changed = true;
                                }
                            }
                        });
                }
                if st.kind == StudyKind::Frequency {
                    ui.add_space(4.0);
                    let mut hints: Vec<&str> = vec![];
                    if scope.mech {
                        hints.push("Loads are harmonic: Force / Moment, Pressure and torque components take an amplitude and a phase. Results: amplitude and phase spectra of every displacement, velocity and angle output, and operating deflection shapes at the response peaks (Modes tab). The complex frequency response is solved with a sparse LU per frequency, in parallel.");
                    }
                    if scope.circuit {
                        hints.push("Circuit: small-signal AC sweep around the DC operating point from the AC magnitude / phase of the sources (amplitude, phase and dB spectra; impedance probes give |Z|).");
                    }
                    if scope.gas {
                        hints.push("Gas dynamics: plane-wave acoustics of the network linearized about its initial state (needs an Acoustic Source).");
                    }
                    if scope.wbm {
                        hints.push("Acoustics (WBM) analyses run at exactly these frequencies (each frequency of a radiation analysis solves a hybrid FE–wave based model: with many frequencies it dominates the run time).");
                    }
                    ui.label(RichText::new(hints.join(" ")).small().weak());
                }
                if scope.gas {
                    ui.add_space(4.0);
                    ui.label(RichText::new("Gas dynamics settings (mechanism, ambient state, CFL number, kinetics tolerances) are attributes of the Gas Setup component.").small().weak());
                }
            });
        }
        // ------------------------------------------------------------------ electrical circuits
        if scope.circuit {
            section(ui, "Electrical circuit settings", "Numerics of the built-in circuit engine (modified nodal analysis, PESLite-style switches).", |ui| {
                let transient = st.kind == StudyKind::Transient;
                let cs = &mut st.circuit;
                egui::Grid::new("rs_circuit").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if transient {
                        label_info(ui, "Integration method", omp::docs::study_help("circuit_method"));
                        ui.horizontal_wrapped(|ui| {
                            for m in omp::model::CircuitMethod::ALL {
                                changed |= ui.selectable_value(&mut cs.method, m, m.name()).changed();
                            }
                        });
                        ui.end_row();
                        label_info(ui, "Step control", omp::docs::study_help("circuit_adaptive"));
                        ui.horizontal_wrapped(|ui| {
                            changed |= ui.selectable_value(&mut cs.adaptive, false, "Fixed step").changed();
                            changed |= ui.selectable_value(&mut cs.adaptive, true, "Adaptive").changed();
                            changed |= ui.checkbox(&mut cs.locate_events, "Locate switching instants").on_hover_text(omp::docs::study_help("circuit_events")).changed();
                        });
                        ui.end_row();
                        label_info(ui, if cs.adaptive { "Initial / nominal step (0 = automatic)" } else { "Circuit time step (0 = automatic)" }, omp::docs::study_help("circuit_step"));
                        ui.horizontal(|ui| {
                            changed |= run_step(ui, &mut st.units, "circuit_step", &mut cs.step, true, omp::model::MIN_CIRCUIT_STEP);
                        });
                        ui.end_row();
                        if cs.adaptive {
                            label_info(ui, "Step error tolerance (rel. / abs.)", omp::docs::study_help("circuit_lte"));
                            ui.horizontal(|ui| {
                                changed |= num_edit_range(ui, &mut cs.lte_reltol, 1e-9, 1e-1);
                                changed |= num_edit_range(ui, &mut cs.lte_abstol, 1e-18, 1e-1);
                                changed |= abs_tol_tag(ui, &mut cs.lte_abstol, omp::model::CircuitSettings::default().lte_abstol, false, &omp::model::fmt_sci(omp::model::CircuitSettings::default().lte_abstol));
                            });
                            ui.end_row();
                            label_info(ui, "Smallest / largest step (0 = auto)", omp::docs::study_help("circuit_limits"));
                            ui.horizontal(|ui| {
                                changed |= run_step(ui, &mut st.units, "circuit_min_step", &mut cs.min_step, true, omp::model::MIN_CIRCUIT_STEP);
                                changed |= run_step(ui, &mut st.units, "circuit_max_step", &mut cs.max_step, true, omp::model::MIN_CIRCUIT_STEP);
                            });
                            ui.end_row();
                        }
                        label_info(ui, "Steps per switching period", omp::docs::study_help("sw_points"));
                        changed |= super::numfield::bounded_drag(ui, &mut cs.sw_points, (1.0) as f64, (2000.0) as f64, |dv| dv.speed(1.0).max_decimals(0)).changed();
                        ui.end_row();
                        label_info(ui, "Initial state", omp::docs::study_help("circuit_init"));
                        ui.horizontal(|ui| {
                            changed |= ui.selectable_value(&mut cs.dc_init, false, "Initial conditions").changed();
                            changed |= ui.selectable_value(&mut cs.dc_init, true, "DC operating point").changed();
                        });
                        ui.end_row();
                    }
                    label_info(ui, "Max. iterations per step", omp::docs::study_help("circuit_iters"));
                    changed |= super::numfield::bounded_drag(ui, &mut cs.max_iter, (5) as f64, (1000) as f64, |dv| dv).changed();
                    ui.end_row();
                    label_info(ui, "Tolerances (relative / absolute)", omp::docs::study_help("circuit_tol"));
                    ui.horizontal(|ui| {
                        changed |= num_edit_range(ui, &mut cs.reltol, 1e-12, 1e-1);
                        changed |= num_edit_range(ui, &mut cs.abstol, 1e-15, 1e-1);
                        changed |= abs_tol_tag(ui, &mut cs.abstol, omp::model::CircuitSettings::default().abstol, false, &omp::model::fmt_sci(omp::model::CircuitSettings::default().abstol));
                    });
                    ui.end_row();
                    label_info(ui, "Ambient temperature", omp::docs::study_help("t_amb"));
                    ui.horizontal(|ui| {
                        changed |= run_num(ui, &mut st.units, "t_amb", &mut cs.t_amb, "°C");
                    });
                    ui.end_row();
                    ui.label("Sparse LU threshold (unknowns)");
                    changed |= super::numfield::bounded_drag(ui, &mut cs.sparse_threshold, (0) as f64, (10000) as f64, |dv| dv).on_hover_text("Use faer sparse LU when MNA unknown count >= threshold (0 = always sparse)").changed();
                    ui.end_row();
                    ui.label("DC & transient robustness");
                    ui.horizontal_wrapped(|ui| {
                        changed |= ui.checkbox(&mut cs.continuation, "DC continuation (Gmin / PTC)").on_hover_text("Enable Gmin, source-stepping, and pseudo-transient continuation fallback in DC operating point").changed();
                        changed |= ui.checkbox(&mut cs.step_halving, "Newton step-halving").on_hover_text("Rollback state and halve step on Newton non-convergence in transient runs").changed();
                    });
                    ui.end_row();
                    ui.label("Default logic V_DD [V]");
                    changed |= num_edit_range(ui, &mut cs.logic_vdd_default, 0.1, 100.0);
                    ui.end_row();
                    ui.label("Logic thresholds (V_IL / V_IH frac)");
                    ui.horizontal(|ui| {
                        changed |= num_edit_range(ui, &mut cs.logic_vil_frac, 0.05, 0.49);
                        ui.label("…");
                        changed |= num_edit_range(ui, &mut cs.logic_vih_frac, 0.51, 0.95);
                    });
                    ui.end_row();
                });
            });
        }
        // ------------------------------------------------------------------ chemistry
        if scope.chem {
            section(ui, "Chemistry settings", "Numerics of the Cantera studies. Chemistry components carry their own mixture and sweep ranges and ignore the study type.", |ui| {
                let cs = &mut st.chem;
                egui::Grid::new("rs_chem").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if scope.chem_reactor {
                        label_info(ui, "Reactor tolerances (rel. / abs.)", omp::docs::study_help("chem_tol"));
                        ui.horizontal(|ui| {
                            changed |= num_edit_range(ui, &mut cs.rtol, 0.0, 1e-1);
                            changed |= num_edit_range(ui, &mut cs.atol, 0.0, 1e-1);
                            if cs.rtol == 0.0 && cs.atol == 0.0 {
                                ui.label(RichText::new("(default: Cantera 1e-9 / 1e-15)").small().weak());
                            } else {
                                ui.label(RichText::new("0 = Cantera default (1e-9 / 1e-15)").small().weak());
                            }
                        });
                        ui.end_row();
                    }
                    if scope.chem_ignition {
                        label_info(ui, "Ignition criterion", omp::docs::study_help("ign_rise"));
                        ui.horizontal(|ui| {
                            // a temperature difference: scale only, no offset (1 K = 1 °C = 1.8 °F)
                            let mut d = unit_get(&st.units, "ign_rise");
                            let before = d.clone();
                            let (a, _) = display_affine("K", &d);
                            ui.label("ΔT ≥");
                            if num_edit_aff_ms(ui, &mut cs.ign_rise, a, 0.0, 1.0).changed() {
                                cs.ign_rise = cs.ign_rise.clamp(10.0, 5000.0);
                                changed = true;
                            }
                            unit_selector(ui, "rs_u_ign_rise", "K", &mut d);
                            changed |= unit_put(&mut st.units, "ign_rise", d, &before);
                        });
                        ui.end_row();
                    }
                    if scope.chem_flame {
                        label_info(ui, "Flame transport model", omp::docs::study_help("flame_transport"));
                        egui::ComboBox::from_id_salt("flame_tr").selected_text(cs.flame_transport.name()).width(300.0).show_ui(ui, |ui| {
                            for m in omp::model::FlameTransport::ALL {
                                changed |= ui.selectable_value(&mut cs.flame_transport, m, m.name()).changed();
                            }
                        });
                        ui.end_row();
                        label_info(ui, "Flame grid refinement", omp::docs::study_help("flame_refine"));
                        ui.horizontal(|ui| {
                            changed |= super::numfield::bounded_drag(ui, &mut cs.flame_ratio, (1.5) as f64, (100.0) as f64, |dv| dv.speed(0.1).prefix("ratio ")).changed();
                            changed |= super::numfield::bounded_drag(ui, &mut cs.flame_slope, (0.001) as f64, (1.0) as f64, |dv| dv.speed(0.005).max_decimals(3).prefix("slope ")).changed();
                            changed |= super::numfield::bounded_drag(ui, &mut cs.flame_curve, (0.001) as f64, (1.0) as f64, |dv| dv.speed(0.005).max_decimals(3).prefix("curve ")).changed();
                        });
                        ui.end_row();
                    }
                    if !(scope.chem_reactor || scope.chem_flame) {
                        ui.label("");
                        ui.label(RichText::new("The equilibrium, property and transport studies have no numerical settings (Cantera defaults). Ignition delay, reactor and flame studies add theirs here.").small().weak());
                        ui.end_row();
                    }
                });
            });
        }
        // ------------------------------------------------------------------ periodic stop, restart, checkpoint
        if matches!(st.kind, StudyKind::Transient | StudyKind::Static) {
            section(ui, "Periodic stop, restart & checkpoint", "Stop a cyclic run at periodic steady state, start from the final state of an earlier run, and keep the final state of this one.", |ui| {
                egui::Grid::new("rs_restart").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if st.kind == StudyKind::Transient {
                        label_info(ui, "Stop at periodic steady state", omp::docs::study_help("auto_stop_periodic"));
                        changed |= ui.checkbox(&mut st.auto_stop_periodic, "end the run once the cycle repeats").changed();
                        ui.end_row();
                        if st.auto_stop_periodic {
                            label_info(ui, "Cycle period T [s]", omp::docs::study_help("periodic_period"));
                            changed |= num_edit(ui, &mut st.periodic_period);
                            ui.end_row();
                            label_info(ui, "Cycle-to-cycle tolerance", omp::docs::study_help("periodic_tol"));
                            changed |= num_edit(ui, &mut st.periodic_tol);
                            ui.end_row();
                            label_info(ui, "Minimum cycles", omp::docs::study_help("periodic_min_cycles"));
                            changed |= super::numfield::bounded_drag(ui, &mut st.periodic_min_cycles, (1) as f64, (1000) as f64, |dv| dv).changed();
                            ui.end_row();
                            if st.periodic_period <= 0.0 {
                                ui.label("");
                                ui.label(RichText::new("Set a cycle period T > 0, otherwise the automatic stop stays off.").small().color(theme::warn(ui.visuals().dark_mode)));
                                ui.end_row();
                            } else if st.t_end < st.periodic_period * st.periodic_min_cycles as f64 {
                                ui.label("");
                                ui.label(RichText::new("The end time is shorter than the minimum number of cycles: the run cannot stop early.").small().color(theme::warn(ui.visuals().dark_mode)));
                                ui.end_row();
                            }
                        }
                    }
                    label_info(ui, "Restart from", omp::docs::study_help("restart_file"));
                    ui.horizontal(|ui| {
                        changed |= ui.add(egui::TextEdit::singleline(&mut st.restart_file).desired_width(260.0).hint_text("state checkpoint (.omps), empty = fresh start")).changed();
                        if ui.button("Browse…").clicked()
                            && let Some(p) = rfd::FileDialog::new().add_filter("State checkpoint", &["omps"]).pick_file()
                        {
                            st.restart_file = p.to_string_lossy().into_owned();
                            changed = true;
                        }
                        if !st.restart_file.is_empty() && ui.small_button("Clear").clicked() {
                            st.restart_file.clear();
                            changed = true;
                        }
                    });
                    ui.end_row();
                    if !st.restart_file.trim().is_empty() && !std::path::Path::new(st.restart_file.trim()).is_file() {
                        ui.label("");
                        ui.label(RichText::new("The restart file does not exist; the run will fail.").small().color(theme::warn(ui.visuals().dark_mode)));
                        ui.end_row();
                    }
                    label_info(ui, "Save checkpoint to", omp::docs::study_help("save_checkpoint_file"));
                    ui.horizontal(|ui| {
                        changed |= ui.add(egui::TextEdit::singleline(&mut st.save_checkpoint_file).desired_width(260.0).hint_text("state checkpoint (.omps), empty = none")).changed();
                        if ui.button("Browse…").clicked()
                            && let Some(p) = rfd::FileDialog::new().add_filter("State checkpoint", &["omps"]).set_file_name("state.omps").save_file()
                        {
                            st.save_checkpoint_file = p.to_string_lossy().into_owned();
                            changed = true;
                        }
                        if !st.save_checkpoint_file.is_empty() && ui.small_button("Clear").clicked() {
                            st.save_checkpoint_file.clear();
                            changed = true;
                        }
                    });
                    ui.end_row();
                });
            });
        }
        // ------------------------------------------------------------------ integrator / solver
        if scope.mech {
            section(ui, "Integrator & solver settings", "How Chrono advances and solves the system.", |ui| {
                egui::Grid::new("rs_solver").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if st.kind == StudyKind::Transient {
                        label_info(ui, "Integrator", omp::docs::study_help("integrator"));
                        egui::ComboBox::from_id_salt("integ").selected_text(st.integrator.name()).show_ui(ui, |ui| {
                            for k in Integrator::ALL {
                                changed |= ui.selectable_value(&mut st.integrator, k, k.name()).changed();
                            }
                        });
                        ui.end_row();
                        if matches!(st.integrator, Integrator::Leapfrog | Integrator::EulerExplicitII | Integrator::EulerSemiImplicit) {
                            label_info(ui, "Diagonal lumping", omp::docs::study_help("explicit_lumping"));
                            changed |= ui.checkbox(&mut st.explicit_lumping, "lump the mass matrix (needed for FE parts)").changed();
                            ui.end_row();
                            if st.explicit_lumping {
                                label_info(ui, "Lumping ck / cr", &format!("ck: {}\n\ncr: {}", omp::docs::study_help("explicit_ck"), omp::docs::study_help("explicit_cr")));
                                ui.horizontal(|ui| {
                                    changed |= num_edit(ui, &mut st.explicit_ck);
                                    changed |= num_edit(ui, &mut st.explicit_cr);
                                });
                                ui.end_row();
                            }
                        }
                        label_info(ui, "Max. Newton iterations", omp::docs::study_help("max_iters"));
                        changed |= super::numfield::bounded_drag(ui, &mut st.max_iters, (1) as f64, (200) as f64, |dv| dv).changed();
                        ui.end_row();
                        label_info(ui, "Abs. tolerance (0 = default)", omp::docs::study_help("tol"));
                        ui.horizontal(|ui| {
                            changed |= num_edit(ui, &mut st.tol);
                            if matches!(st.integrator, Integrator::Hht | Integrator::Newmark) {
                                changed |= abs_tol_tag(ui, &mut st.tol, 0.0, true, &omp::model::fmt_sci(omp::model::DEFAULT_NEWTON_ABS_TOL));
                            } else if matches!(st.integrator, Integrator::EulerImplicit) {
                                changed |= abs_tol_tag(ui, &mut st.tol, 0.0, true, &omp::model::fmt_sci(omp::model::DEFAULT_EULER_NEWTON_ABS_TOL));
                            } else {
                                changed |= abs_tol_tag(ui, &mut st.tol, 0.0, true, "of the solver");
                            }
                        });
                        ui.end_row();
                    }
                    label_info(ui, "Solver", omp::docs::study_help("solver"));
                    let cur = st.linear_solver();
                    // the dropdown lists only the solver names; what a solver is shows in the row below
                    egui::ComboBox::from_id_salt("lin").selected_text(cur.label()).width(260.0).show_ui(ui, |ui| {
                        for k in omp::model::LinearSolver::ALL {
                            let label = if k.available() { k.label().to_string() } else { format!("{} (not in this build)", k.label()) };
                            if ui.selectable_label(cur == k, label).on_hover_text(k.detail()).clicked() {
                                st.solver = Some(k);
                                st.solver_qr = k == omp::model::LinearSolver::SparseQR;
                                changed = true;
                            }
                        }
                    });
                    ui.end_row();
                    ui.label("");
                    let missing = if cur.available() { "" } else { " Not in this build: SparseLU is used instead." };
                    ui.label(RichText::new(format!("{}{missing}", cur.detail())).small().weak());
                    ui.end_row();
                    if let Some(msg) = &pardiso_advice {
                        ui.label("");
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(format!("Recommended: {msg}")).small().color(theme::warn(ui.visuals().dark_mode)));
                            if ui.small_button(format!("Use {}", omp::model::LinearSolver::PardisoMkl.label())).on_hover_text("Switch the solver of this study; the model and its other settings stay as they are").clicked() {
                                st.solver = Some(omp::model::LinearSolver::PardisoMkl);
                                st.solver_qr = false;
                                changed = true;
                            }
                        });
                        ui.end_row();
                    }
                    if st.kind == StudyKind::Transient {
                        label_info(ui, "Multicore (Chrono::Multicore)", omp::docs::study_help("multicore"));
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("mcore").selected_text(st.multicore.name()).width(260.0).show_ui(ui, |ui| {
                                for m in omp::model::MulticoreMode::ALL {
                                    changed |= ui.selectable_value(&mut st.multicore, m, m.name()).changed();
                                }
                            });
                            if !omp::chrono::multicore_available() {
                                ui.label(RichText::new("not in this build").weak());
                            }
                        });
                        ui.end_row();
                        ui.label("");
                        ui.label(RichText::new(&mc_status).small().weak());
                        ui.end_row();
                    }
                    label_info(ui, "Threads (0 = automatic)", omp::docs::study_help("threads"));
                    changed |= super::numfield::bounded_drag(ui, &mut st.threads, (0) as f64, (256) as f64, |dv| dv).changed();
                    ui.end_row();
                });
            });
        }
        if let Some(l) = super::worker_status::active_line(&ui.ctx().clone()) {
            ui.label(RichText::new(l).small());
        }
        // ------------------------------------------------------------------ global physics
        if scope.bodies || scope.contact {
            section(ui, "Global physics settings", "Settings that apply to the whole model: gravity and contact.", |ui| {
                egui::Grid::new("rs_physics").num_columns(2).spacing([12.0, 8.0]).striped(true).show(ui, |ui| {
                    if scope.bodies {
                        label_info(ui, "Gravity", omp::docs::study_help("gravity"));
                        ui.horizontal(|ui| {
                            let mut d = unit_get(&st.units, "gravity");
                            let before = d.clone();
                            changed |= vec3_with_unit(ui, "rs_u_gravity", &mut st.gravity, "m/s²", &mut d);
                            changed |= unit_put(&mut st.units, "gravity", d, &before);
                        });
                        ui.end_row();
                    }
                    if scope.contact {
                        label_info(ui, "Contact method", omp::docs::study_help("contact_method"));
                        egui::ComboBox::from_id_salt("cmethod").selected_text(st.contact_method.name()).width(360.0).show_ui(ui, |ui| {
                            for m in omp::model::ContactMethod::ALL {
                                if ui.selectable_label(st.contact_method == m, m.name()).clicked() {
                                    st.contact_method = m;
                                    changed = true;
                                }
                            }
                        });
                        ui.end_row();
                        let smc = st.contact_method == omp::model::ContactMethod::Smc;
                        label_info(ui, "Contact (SMC)", "Smooth contact model of all contacts. 'Stiff contact' includes the contact Jacobians in the implicit integration (ChSystemSMC::SetContactStiff): stable for stiff contacts at large steps; requires a direct solver; impacts lose restitution through numerical damping at coarse steps. The normal force model is Hertz (default), Hooke (linear), Flores or plain Coulomb. Not used with NSC.");
                        ui.add_enabled_ui(smc, |ui| {
                            ui.horizontal(|ui| {
                                changed |= ui.checkbox(&mut st.stiff_contact, "stiff (implicit) contact").changed();
                                egui::ComboBox::from_id_salt("cmodel").selected_text(st.contact_model.name()).show_ui(ui, |ui| {
                                    for m in omp::model::ContactModel::ALL {
                                        if ui.selectable_label(st.contact_model == m, m.name()).clicked() {
                                            st.contact_model = m;
                                            changed = true;
                                        }
                                    }
                                });
                            })
                        });
                        ui.end_row();
                        label_info(ui, "Collision envelope / margin", "Envelope: distance at which contacts are detected before touching; margin: inner rounding of the collision shapes (ChCollisionModel::SetDefaultSuggestedEnvelope / Margin). 0 = automatic: every body gets a margin of 2 % of its smallest half dimension (at most 0.01 m, at least 0.1 mm) and, with NSC, an envelope of half of it (at most 0.03 m, at least 1 mm); SMC has no envelope. A value above 0 is applied to every body as given. Hulls and cylinders are rounded by the margin, which shrinks their supported footprint (the model check warns above 5 % of the half dimension). On Chrono::Multicore the envelope default is 0 (SMC) / 0.005 m (NSC) and the margin is not used. Small parts need small values (e.g. 0.002 m).");
                        ui.horizontal(|ui| {
                            let mut d = unit_get(&st.units, "collision");
                            let before = d.clone();
                            let (a, b) = display_affine("m", &d);
                            ui.label("env");
                            if num_edit_aff(ui, &mut st.collision_envelope, a, b).changed() {
                                st.collision_envelope = st.collision_envelope.clamp(0.0, 1.0);
                                changed = true;
                            }
                            ui.label("margin");
                            if num_edit_aff(ui, &mut st.collision_margin, a, b).changed() {
                                st.collision_margin = st.collision_margin.clamp(0.0, 1.0);
                                changed = true;
                            }
                            unit_selector(ui, "rs_u_collision", "m", &mut d);
                            changed |= unit_put(&mut st.units, "collision", d, &before);
                        });
                        ui.end_row();
                    }
                });
            });
        }
        ui.add_space(10.0);
        let mut foot = String::new();
        if scope.mech {
            foot += "Integrators, linear solvers and eigen solvers are Chrono's own (ChTimestepper, ChDirectSolverLS, Chrono::Modal, Chrono::Multicore). ";
        }
        if scope.wbm {
            foot += "Additional analyses (WBM acoustics) run after the study.";
        }
        if !foot.is_empty() {
            ui.label(RichText::new(foot).small().weak());
        }
    });
    changed
}

/// A titled, collapsible group of settings.
fn section(ui: &mut egui::Ui, title: &str, hint: &str, body: impl FnOnce(&mut egui::Ui)) {
    egui::CollapsingHeader::new(RichText::new(title).strong().size(15.0)).default_open(true).show(ui, |ui| {
        ui.label(RichText::new(hint).small().weak());
        ui.add_space(2.0);
        body(ui);
    });
    ui.add_space(6.0);
}

/// Action emitted from the Cases / Optimization / Monte Carlo setup tabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaseSetupAction {
    None,
    RunDoe,
    RunOptimization,
    RunMonteCarlo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CasesSubTab {
    Cases,
    Optimization,
    MonteCarlo,
}

#[allow(dead_code)]
pub fn case_setup(ui: &mut egui::Ui, project: &mut Project, new_param: &mut String) -> bool {
    case_setup_with_actions(ui, project, new_param, false, false, None, None).0
}

#[allow(clippy::too_many_arguments)]
pub fn case_setup_with_actions(
    ui: &mut egui::Ui,
    project: &mut Project,
    new_param: &mut String,
    opt_running: bool,
    mc_running: bool,
    opt_progress: Option<(usize, usize, &str)>,
    mc_progress: Option<(usize, usize, &str)>,
) -> (bool, CaseSetupAction) {
    let tab_id = egui::Id::unique("cases_subtab");
    let mut subtab = ui
        .data(|d| d.get_temp::<CasesSubTab>(tab_id))
        .unwrap_or(CasesSubTab::Cases);

    ui.horizontal(|ui| {
        ui.selectable_value(&mut subtab, CasesSubTab::Cases, "Cases");
        let n_opt = project.opt.as_ref().map(|o| o.vars.len()).unwrap_or(0);
        let opt_lbl = if n_opt > 0 { format!("Optimization ({n_opt})") } else { "Optimization".into() };
        ui.selectable_value(&mut subtab, CasesSubTab::Optimization, opt_lbl);
        let n_mc = project.mc.as_ref().map(|m| m.vars.len()).unwrap_or(0);
        let mc_lbl = if n_mc > 0 { format!("Monte Carlo ({n_mc})") } else { "Monte Carlo".into() };
        ui.selectable_value(&mut subtab, CasesSubTab::MonteCarlo, mc_lbl);
    });
    ui.data_mut(|d| d.insert_temp(tab_id, subtab));
    ui.separator();

    match subtab {
        CasesSubTab::Cases => (case_setup_cases_tab(ui, project, new_param), CaseSetupAction::None),
        CasesSubTab::Optimization => opt_setup_ui(ui, project, opt_running, mc_running, opt_progress),
        CasesSubTab::MonteCarlo => mc_setup_ui(ui, project, opt_running, mc_running, mc_progress),
    }
}

/// Loads persistent resizable column widths for a table, matching the current column count.
fn load_col_widths(ui: &egui::Ui, id: egui::Id, defaults: &[f32], mins: &[f32]) -> Vec<f32> {
    let mut w = ui.data(|d| d.get_temp::<Vec<f32>>(id)).unwrap_or_default();
    if w.len() < defaults.len() {
        for &d in &defaults[w.len()..] {
            w.push(d);
        }
    } else if w.len() > defaults.len() {
        w.truncate(defaults.len());
    }
    for (wi, &m) in w.iter_mut().zip(mins.iter()) {
        *wi = wi.max(m);
    }
    w
}

/// Renders one clipped fixed-width cell inside a resizable table row.
fn table_cell(ui: &mut egui::Ui, width: f32, row_h: f32, add: impl FnOnce(&mut egui::Ui)) {
    let (rect, _) = ui.allocate_exact_size(egui::Vec2::new(width, row_h), egui::Sense::hover());
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(rect)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    child.set_clip_rect(rect.intersect(ui.clip_rect()));
    add(&mut child);
}

/// Draggable column divider handle (double-click resets column to default width).
fn col_resize_handle(
    ui: &mut egui::Ui,
    width: &mut f32,
    min_w: f32,
    default_w: f32,
    row_h: f32,
    is_header: bool,
) {
    let (rect, resp) = ui.allocate_exact_size(egui::Vec2::new(8.0, row_h), egui::Sense::click_and_drag());
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if resp.dragged() {
        *width = (*width + resp.drag_delta().x).max(min_w);
    }
    if resp.double_clicked() {
        *width = default_w;
    }
    let active = resp.hovered() || resp.dragged();
    let col = if active {
        ui.visuals().selection.stroke.color
    } else if is_header {
        ui.visuals().widgets.noninteractive.bg_stroke.color
    } else {
        ui.visuals().widgets.noninteractive.bg_stroke.color.gamma_multiply(0.35)
    };
    let x = rect.center().x;
    ui.painter().line_segment(
        [egui::Pos2::new(x, rect.top() + 2.0), egui::Pos2::new(x, rect.bottom() - 2.0)],
        egui::Stroke::new(if active { 2.0 } else { 1.0 }, col),
    );
}

fn case_setup_cases_tab(ui: &mut egui::Ui, project: &mut Project, new_param: &mut String) -> bool {
    let mut changed = false;
    egui::ScrollArea::vertical().id_salt("cases_page_vscroll").show(ui, |ui| {
    ui.heading("Case Setup");
    ui.label(RichText::new("Each column is a case. Attributes written as [name] on the model map take the value of that parameter for each case; all active cases run in parallel and are overlaid in the results.").weak());
    ui.label(
        RichText::new(
            "Attributes can also be expressions of parameters: 2*L + 0.01, sqrt(k/m), sin(30[deg]). Give every parameter its unit; write units in square brackets after numbers (2.5[N/m^2], L*0.5[m]) \
             and the dimension of the result is checked against the attribute. Drag column borders to resize (double-click to reset).",
        )
        .small()
        .weak(),
    );
    ui.add_space(6.0);
    let ncase = project.cases.cases.len();
    let choice_site_opts: BTreeMap<String, Vec<String>> = project
        .choice_param_sites()
        .into_iter()
        .map(|s| (s.param_name, s.options))
        .collect();
    let mut remove_case = None;
    let mut remove_param = None;
    let mut remove_choice_param = None;
    {
        let mut defaults = vec![130.0, 92.0, 180.0];
        let mut mins = vec![84.0, 64.0, 80.0];
        for _ in 0..ncase {
            defaults.push(132.0);
            mins.push(88.0);
        }
        let widths_id = egui::Id::unique("cases_table_col_widths");
        let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
        let row_h = 26.0;
        let stripe_bg = ui.visuals().faint_bg_color;
        let header_bg = ui.visuals().extreme_bg_color.gamma_multiply(0.45);
        let sep_stroke = ui.visuals().widgets.noninteractive.bg_stroke;

        let cs = &mut project.cases;
        egui::ScrollArea::horizontal().id_salt("cases_table_scroll").show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            let total_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + 8.0;

            // Header row
            egui::Frame::new()
                .fill(header_bg)
                .inner_margin(egui::Margin::symmetric(4, 3))
                .show(ui, |ui| {
                    ui.set_min_width(total_w);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        table_cell(ui, widths[0], row_h, |ui| {
                            ui.label(RichText::new("Parameter").strong());
                        });
                        col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, true);

                        table_cell(ui, widths[1], row_h, |ui| {
                            ui.label(RichText::new("Unit / Type").strong()).on_hover_text("Unit of a numeric parameter, or Choice for a dropdown parameter");
                        });
                        col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, true);

                        table_cell(ui, widths[2], row_h, |ui| {
                            ui.label(RichText::new("Description").strong());
                        });
                        col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, true);

                        for (i, c) in cs.cases.iter_mut().enumerate() {
                            let ci = 3 + i;
                            let cw = widths[ci];
                            table_cell(ui, cw, row_h, |ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                changed |= ui.checkbox(&mut c.active, "").on_hover_text("Active").changed();
                                let btn_w = if ncase > 1 { 22.0 } else { 0.0 };
                                let te_w = (cw - 26.0 - btn_w).max(36.0);
                                changed |= ui.add(egui::TextEdit::singleline(&mut c.name).desired_width(te_w)).changed();
                                if ncase > 1 && ui.small_button("×").on_hover_text("Remove case").clicked() {
                                    remove_case = Some(i);
                                }
                            });
                            col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                        }
                    });
                });

            // Thin header separator
            let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
            ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

            // Parameter rows
            for (pi, p) in cs.params.iter_mut().enumerate() {
                let fill = if pi % 2 == 1 { stripe_bg } else { Color32::TRANSPARENT };
                egui::Frame::new()
                    .fill(fill)
                    .inner_margin(egui::Margin::symmetric(4, 2))
                    .show(ui, |ui| {
                        ui.set_min_width(total_w);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            let w0 = widths[0];
                            table_cell(ui, w0, row_h, |ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                if ui.small_button("×").on_hover_text("Remove parameter").clicked() {
                                    remove_param = Some(pi);
                                }
                                changed |= ui.add(egui::TextEdit::singleline(&mut p.name).desired_width((w0 - 26.0).max(36.0))).changed();
                            });
                            col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                            let w1 = widths[1];
                            table_cell(ui, w1, row_h, |ui| {
                                changed |= unit_edit_w(ui, ("case_unit", pi), &mut p.unit, (w1 - 28.0).max(32.0));
                            });
                            col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                            let w2 = widths[2];
                            table_cell(ui, w2, row_h, |ui| {
                                changed |= ui.add(egui::TextEdit::singleline(&mut p.description).desired_width((w2 - 6.0).max(36.0))).changed();
                            });
                            col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                            p.values.resize(ncase, p.values.last().copied().unwrap_or(0.0));
                            for (i, v) in p.values.iter_mut().enumerate() {
                                let ci = 3 + i;
                                let cw = widths[ci];
                                table_cell(ui, cw, row_h, |ui| {
                                    changed |= num_edit_unit_w(ui, v, &p.unit, cw);
                                });
                                col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, false);
                            }
                        });
                    });
            }
            let num_rows = cs.params.len();
            // Dropdown (choice) parameter rows
            for (cpi, cp) in cs.choice_params.iter_mut().enumerate() {
                let fill = if (num_rows + cpi) % 2 == 1 { stripe_bg } else { Color32::TRANSPARENT };
                let fallback_opts = choice_site_opts.get(&cp.name);
                egui::Frame::new()
                    .fill(fill)
                    .inner_margin(egui::Margin::symmetric(4, 2))
                    .show(ui, |ui| {
                        ui.set_min_width(total_w);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            let w0 = widths[0];
                            table_cell(ui, w0, row_h, |ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                if ui.small_button("×").on_hover_text("Remove dropdown parameter").clicked() {
                                    remove_choice_param = Some(cpi);
                                }
                                changed |= ui.add(egui::TextEdit::singleline(&mut cp.name).desired_width((w0 - 26.0).max(36.0))).changed();
                            });
                            col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                            let w1 = widths[1];
                            table_cell(ui, w1, row_h, |ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
                                ui.label(RichText::new("Choice").small().weak())
                                    .on_hover_text(if cp.options.is_empty() {
                                        "Dropdown choice parameter".to_string()
                                    } else {
                                        format!("Options: {}", cp.options.join(", "))
                                    });
                                ui.menu_button("✎", |ui| {
                                    ui.label(RichText::new("Options (one per line):").small().strong());
                                    let mut text = cp.options.join("\n");
                                    if ui.add(egui::TextEdit::multiline(&mut text).desired_rows(5).desired_width(220.0)).changed() {
                                        cp.options = text.lines().map(|l| l.trim().to_string()).filter(|l| !l.is_empty()).collect();
                                        changed = true;
                                    }
                                    if let Some(mopts) = fallback_opts
                                        && ui.button("Sync options from component").clicked()
                                    {
                                        cp.options = mopts.clone();
                                        changed = true;
                                        ui.close();
                                    }
                                })
                                .response
                                .on_hover_text("Edit dropdown options");
                            });
                            col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                            let w2 = widths[2];
                            table_cell(ui, w2, row_h, |ui| {
                                changed |= ui.add(egui::TextEdit::singleline(&mut cp.description).desired_width((w2 - 6.0).max(36.0))).changed();
                            });
                            col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                            let eff_opts: &[String] = if !cp.options.is_empty() {
                                &cp.options
                            } else if let Some(mopts) = fallback_opts {
                                mopts
                            } else {
                                &[]
                            };
                            let default_val = cp.values.last().cloned().or_else(|| eff_opts.first().cloned()).unwrap_or_default();
                            cp.values.resize(ncase, default_val);
                            for (i, v) in cp.values.iter_mut().enumerate() {
                                let ci = 3 + i;
                                let cw = widths[ci];
                                table_cell(ui, cw, row_h, |ui| {
                                    if eff_opts.is_empty() {
                                        changed |= ui.add(egui::TextEdit::singleline(v).desired_width((cw - 6.0).max(48.0))).changed();
                                    } else {
                                        egui::ComboBox::from_id_salt(("case_choice_val", cpi, i))
                                            .selected_text(v.as_str())
                                            .width((cw - 8.0).max(52.0))
                                            .show_ui(ui, |ui| {
                                                for o in eff_opts {
                                                    if ui.selectable_label(v == o, o).clicked() {
                                                        *v = o.clone();
                                                        changed = true;
                                                    }
                                                }
                                            });
                                    }
                                });
                                col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, false);
                            }
                        });
                    });
            }
        });
        ui.data_mut(|d| d.insert_temp(widths_id, widths));
    }
    if let Some(i) = remove_case {
        project.cases.remove_case(i);
        changed = true;
    }
    if let Some(i) = remove_param {
        project.cases.params.remove(i);
        changed = true;
    }
    if let Some(i) = remove_choice_param {
        project.cases.choice_params.remove(i);
        changed = true;
    }
    ui.add_space(8.0);
    // unit of a new parameter, kept between frames
    let unit_id = egui::Id::unique("case_new_param_unit");
    let mut new_unit: String = ui.data_mut(|d| d.get_temp::<String>(unit_id)).unwrap_or_default();
    ui.horizontal(|ui| {
        if ui.button("+ Add case").clicked() {
            project.cases.add_case();
            changed = true;
        }
        ui.separator();
        ui.add(egui::TextEdit::singleline(new_param).hint_text("parameter name").desired_width(120.0));
        unit_edit(ui, "case_new_unit", &mut new_unit);
        if ui.button("+ Add parameter").clicked() && !new_param.trim().is_empty() {
            project.cases.add_param(new_param.trim(), 0.0);
            if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == new_param.trim()) {
                p.unit = new_unit.trim().to_string();
            }
            new_param.clear();
            changed = true;
        }
    });
    ui.data_mut(|d| d.insert_temp(unit_id, new_unit));

    // Add dropdown (choice) parameter from a component on the map or custom options
    let choice_name_id = egui::Id::unique("case_new_choice_name");
    let choice_opts_id = egui::Id::unique("case_new_choice_opts");
    let mut new_choice_name: String = ui.data_mut(|d| d.get_temp::<String>(choice_name_id)).unwrap_or_default();
    let mut new_choice_opts: String = ui.data_mut(|d| d.get_temp::<String>(choice_opts_id)).unwrap_or_default();
    let mut bind_comp_choice: Option<(u32, String, String, Vec<String>, String)> = None;
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.menu_button("+ Add dropdown from component ▾", |ui| {
            let mut any = false;
            egui::ScrollArea::vertical().max_height(280.0).show(ui, |ui| {
                for comp in &project.components {
                    let Some(def) = library::def(&comp.kind) else { continue };
                    let dropdowns: Vec<&library::ParamDef> = def
                        .params
                        .iter()
                        .filter(|p| p.kind.is_choice() && p.visible_in_cases(comp, Some(project.study.kind), Some(&project.cases)))
                        .collect();
                    if dropdowns.is_empty() {
                        continue;
                    }
                    any = true;
                    ui.label(RichText::new(&comp.name).small().strong());
                    for pd in dropdowns {
                        let opts: Vec<String> = pd.kind.choice_options().unwrap_or_default().into_iter().map(|s| s.to_string()).collect();
                        let cur = match comp.params.get(pd.key) {
                            Some(Value::Choice(s)) | Some(Value::Text(s)) => s.clone(),
                            Some(Value::Param(p)) => format!("[{p}]"),
                            _ => pd.default.display(),
                        };
                        let already = matches!(comp.params.get(pd.key), Some(Value::Param(_)));
                        let lbl = if already {
                            format!("  {} = {} (parameterized)", pd.label, cur)
                        } else {
                            format!("  {} ({})", pd.label, cur)
                        };
                        if ui.button(lbl).clicked() {
                            let base = format!("{}_{}", comp.name.to_lowercase().replace(|c: char| !c.is_alphanumeric(), "_"), pd.key);
                            let mut pname = base.clone();
                            let mut suffix = 2usize;
                            while project.cases.has_param(&pname) {
                                pname = format!("{base}_{suffix}");
                                suffix += 1;
                            }
                            let init = if already {
                                opts.first().cloned().unwrap_or_default()
                            } else {
                                cur.clone()
                            };
                            bind_comp_choice = Some((comp.id, pd.key.to_string(), pname, opts, init));
                            ui.close();
                        }
                    }
                }
                if !any {
                    ui.label(RichText::new("No components with dropdown options on the map").small().weak());
                }
            });
        })
        .response
        .on_hover_text("Create a Case Setup dropdown parameter from any component's dropdown menu attribute and bind it");
        ui.separator();
        ui.add(egui::TextEdit::singleline(&mut new_choice_name).hint_text("dropdown name").desired_width(110.0));
        ui.add(egui::TextEdit::singleline(&mut new_choice_opts).hint_text("options: A, B, C").desired_width(160.0));
        if ui.button("+ Add dropdown").clicked() && !new_choice_name.trim().is_empty() {
            let opts: Vec<String> = new_choice_opts
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            let init = opts.first().cloned().unwrap_or_default();
            project.cases.add_choice_param(new_choice_name.trim(), opts, &init);
            new_choice_name.clear();
            new_choice_opts.clear();
            changed = true;
        }
    });
    if let Some((cid, key, pname, opts, init)) = bind_comp_choice {
        project.cases.add_choice_param(&pname, opts, &init);
        if let Some(c) = project.comp_mut(cid) {
            c.params.insert(key, Value::Param(pname));
        }
        changed = true;
    }
    ui.data_mut(|d| {
        d.insert_temp(choice_name_id, new_choice_name);
        d.insert_temp(choice_opts_id, new_choice_opts);
    });

    let refs = project.referenced_params();
    let missing: Vec<String> = refs.iter().filter(|r| !project.cases.has_param(r)).cloned().collect();
    if !missing.is_empty() {
        ui.add_space(6.0);
        let dark = ui.visuals().dark_mode;
        ui.colored_label(verdict_color(dark, Verdict::Unknown), format!("Referenced on the map but not defined: {}", missing.iter().map(|s| format!("[{s}]")).collect::<Vec<_>>().join(", ")));
        if ui.button("Define them").clicked() {
            // a parameter used on its own takes the unit or dropdown options of the attribute that uses it
            let sites = project.expr_sites();
            let csites = project.choice_param_sites();
            for m in missing {
                if let Some(cs) = csites.iter().find(|s| s.param_name == m) {
                    project.cases.add_choice_param(&m, cs.options.clone(), &cs.default_val);
                } else {
                    let unit = sites.iter().find(|s| s.text.trim() == m).map(|s| s.unit.clone()).filter(|u| !u.is_empty() && omp::units::parse_unit(u).is_ok()).unwrap_or_default();
                    project.cases.add_param(&m, 0.0);
                    if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == m) {
                        p.unit = unit;
                    }
                }
            }
            changed = true;
        }
    }
    changed |= expression_overview(ui, project, "cases", true);
    });
    changed
}

// ---------------------------------------------------------------------------------------------
// Optimization & Monte Carlo Setup Sub-Tabs
// ---------------------------------------------------------------------------------------------

fn meas_expr_edit(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    expr: &mut String,
    width: f32,
    hint: &str,
    last_target: &mut Option<usize>,
    target_idx: usize,
) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut changed = false;
    ui.horizontal(|ui| {
        let te = ui.add(
            egui::TextEdit::singleline(expr)
                .id(ui.make_persistent_id(id))
                .desired_width(width)
                .hint_text(hint),
        );
        if te.has_focus() || te.clicked() {
            *last_target = Some(target_idx);
        }
        changed |= te.changed();
        if expr.trim().is_empty() {
            ui.label(RichText::new("○").weak()).on_hover_text("Enter a measurement expression, e.g. max(\"Body.z\") or metric(\"Comp\", \"peak\")");
        } else {
            match check_measurement_expr(expr) {
                Ok(()) => {
                    let ok_col = if dark { Color32::from_rgb(100, 210, 120) } else { Color32::from_rgb(25, 130, 55) };
                    ui.colored_label(ok_col, "✓").on_hover_text("Measurement expression syntax is valid");
                }
                Err(e) => {
                    ui.colored_label(super::theme::error(dark), "✕").on_hover_text(e);
                }
            }
        }
    });
    changed
}

fn quick_insert_chips(ui: &mut egui::Ui, project: &Project, insert_out: &mut Option<String>) {
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Quick insert:").small().weak());
        for (lbl, snippet) in [
            ("max(ch)", "max(\"comp.ch\")"),
            ("min(ch)", "min(\"comp.ch\")"),
            ("rms(ch)", "rms(\"comp.ch\")"),
            ("final(ch)", "final(\"comp.ch\")"),
            ("mean(ch)", "mean(\"comp.ch\")"),
            ("peak_freq", "peak_freq(\"comp.ch\")"),
            ("settling_time", "settling_time(\"comp.ch\", 1.0, 0.02)"),
            ("overshoot", "overshoot(\"comp.ch\", 1.0)"),
            ("metric()", "metric(\"comp\", \"name\")"),
            ("mode_freq(1)", "mode_freq(1)"),
            ("user_kpi", "user_kpi(\"comp.ch\", \"builtin:physics\")"),
        ] {
            if ui.small_button(lbl).on_hover_text(format!("Insert `{snippet}` into the active expression")).clicked() {
                *insert_out = Some(snippet.to_string());
            }
        }
        if !project.components.is_empty() {
            ui.menu_button("Components ▾", |ui| {
                egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                    for c in &project.components {
                        if ui.button(format!("max(\"{}.x\")", c.name)).clicked() {
                            *insert_out = Some(format!("max(\"{}.x\")", c.name));
                            ui.close();
                        }
                        if ui.button(format!("metric(\"{}\", \"\")", c.name)).clicked() {
                            *insert_out = Some(format!("metric(\"{}\", \"\")", c.name));
                            ui.close();
                        }
                    }
                });
            });
        }
        if !project.cases.params.is_empty() {
            ui.menu_button("Params ▾", |ui| {
                egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                    for p in &project.cases.params {
                        if ui.button(&p.name).clicked() {
                            *insert_out = Some(p.name.clone());
                            ui.close();
                        }
                    }
                });
            });
        }
    });
}

fn constraint_table_ui(
    ui: &mut egui::Ui,
    salt: &str,
    constraints: &mut Vec<Constraint>,
    last_target: &mut Option<usize>,
    target_offset: usize,
) -> bool {
    let mut changed = false;
    let mut remove_idx = None;
    if !constraints.is_empty() {
        let defaults = [110.0, 260.0, 58.0, 88.0, 88.0];
        let mins = [64.0, 120.0, 50.0, 56.0, 56.0];
        let widths_id = egui::Id::unique((salt, "con_col_widths"));
        let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
        let row_h = 26.0;
        let del_w = 24.0;
        let stripe_bg = ui.visuals().faint_bg_color;
        let header_bg = ui.visuals().extreme_bg_color.gamma_multiply(0.45);
        let sep_stroke = ui.visuals().widgets.noninteractive.bg_stroke;
        let total_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + del_w + 8.0;

        egui::ScrollArea::horizontal().id_salt((salt, "con_scroll")).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            egui::Frame::new()
                .fill(header_bg)
                .inner_margin(egui::Margin::symmetric(4, 3))
                .show(ui, |ui| {
                    ui.set_min_width(total_w);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        for (ci, title) in ["Name", "Expression", "Op", "Limit", "Tol"].iter().enumerate() {
                            table_cell(ui, widths[ci], row_h, |ui| {
                                ui.label(RichText::new(*title).strong());
                            });
                            col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                        }
                        table_cell(ui, del_w, row_h, |_| {});
                    });
                });
            let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
            ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

            for (i, con) in constraints.iter_mut().enumerate() {
                let fill = if i % 2 == 1 { stripe_bg } else { Color32::TRANSPARENT };
                egui::Frame::new()
                    .fill(fill)
                    .inner_margin(egui::Margin::symmetric(4, 2))
                    .show(ui, |ui| {
                        ui.set_min_width(total_w);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            let w0 = widths[0];
                            table_cell(ui, w0, row_h, |ui| {
                                changed |= ui.add(egui::TextEdit::singleline(&mut con.name).desired_width((w0 - 6.0).max(40.0)).hint_text("name")).changed();
                            });
                            col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                            let w1 = widths[1];
                            table_cell(ui, w1, row_h, |ui| {
                                changed |= meas_expr_edit(ui, (salt, "con_expr", i), &mut con.expr, (w1 - 24.0).max(80.0), "measurement expr", last_target, target_offset + i);
                            });
                            col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                            let w2 = widths[2];
                            table_cell(ui, w2, row_h, |ui| {
                                let op_lbl = |op: CmpOp| match op {
                                    CmpOp::Le => "<=",
                                    CmpOp::Ge => ">=",
                                    CmpOp::Eq => "==",
                                };
                                egui::ComboBox::from_id_salt((salt, "con_op", i)).selected_text(op_lbl(con.op)).width((w2 - 8.0).max(42.0)).show_ui(ui, |ui| {
                                    for op in [CmpOp::Le, CmpOp::Ge, CmpOp::Eq] {
                                        changed |= ui.selectable_value(&mut con.op, op, op_lbl(op)).changed();
                                    }
                                });
                            });
                            col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                            let w3 = widths[3];
                            table_cell(ui, w3, row_h, |ui| {
                                changed |= num_edit(ui, &mut con.limit);
                            });
                            col_resize_handle(ui, &mut widths[3], mins[3], defaults[3], row_h, false);

                            let w4 = widths[4];
                            table_cell(ui, w4, row_h, |ui| {
                                changed |= num_edit_range(ui, &mut con.tol, 0.0, 1e9);
                            });
                            col_resize_handle(ui, &mut widths[4], mins[4], defaults[4], row_h, false);

                            table_cell(ui, del_w, row_h, |ui| {
                                if ui.small_button("×").on_hover_text("Remove constraint").clicked() {
                                    remove_idx = Some(i);
                                }
                            });
                        });
                    });
            }
        });
        ui.data_mut(|d| d.insert_temp(widths_id, widths));
    }
    if let Some(i) = remove_idx {
        constraints.remove(i);
        changed = true;
    }
    if ui.button("+ Add Constraint").clicked() {
        constraints.push(Constraint {
            name: format!("g{}", constraints.len() + 1),
            expr: String::new(),
            op: CmpOp::Le,
            limit: 0.0,
            tol: 1e-4,
        });
        *last_target = Some(target_offset + constraints.len() - 1);
        changed = true;
    }
    changed
}

fn default_bounds_for(v: f64) -> (f64, f64) {
    if v > 0.0 {
        (0.5 * v, 1.5 * v)
    } else if v < 0.0 {
        (1.5 * v, 0.5 * v)
    } else {
        (0.0, 1.0)
    }
}

fn opt_setup_ui(
    ui: &mut egui::Ui,
    project: &mut Project,
    opt_running: bool,
    mc_running: bool,
    opt_progress: Option<(usize, usize, &str)>,
) -> (bool, CaseSetupAction) {
    let mut changed = false;
    let mut expr_changed = false;
    let mut cleared = false;
    let mut action = CaseSetupAction::None;
    let had_opt = project.opt.is_some();
    let mut opt = project.opt.clone().unwrap_or_default();

    let target_id = egui::Id::unique("opt_last_expr_target");
    let mut last_target = ui.data(|d| d.get_temp::<Option<usize>>(target_id)).unwrap_or(None);

    egui::ScrollArea::vertical().id_salt("opt_setup_scroll").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.heading("Optimization & DOE Setup");
            if had_opt && ui.small_button("Clear setup").on_hover_text("Remove optimization setup from the project").clicked() {
                cleared = true;
                changed = true;
            }
        });
        ui.label(RichText::new("Define design variables, scalar measurement objectives, constraints, and solver budget. Drag column borders to resize (double-click to reset).").small().weak());
        ui.add_space(6.0);

        // Action bar at top for fast access
        let busy = opt_running || mc_running;
        let can_doe = !busy && !opt.vars.is_empty();
        let can_opt = can_doe && !opt.objectives.is_empty();
        ui.horizontal_wrapped(|ui| {
            let doe_tip = if busy { "A run is already in progress" } else if opt.vars.is_empty() { "Add at least one DesignVar first" } else { "Sample design space with DOE" };
            if ui.add_enabled(can_doe, egui::Button::new("Run DOE")).on_hover_text(doe_tip).on_disabled_hover_text(doe_tip).clicked() {
                action = CaseSetupAction::RunDoe;
            }
            let opt_tip = if busy { "A run is already in progress" } else if opt.vars.is_empty() || opt.objectives.is_empty() { "Add at least one DesignVar and one Objective" } else { "Run parametric optimization" };
            if ui.add_enabled(can_opt, egui::Button::new(RichText::new("Run Optimization").strong())).on_hover_text(opt_tip).on_disabled_hover_text(opt_tip).clicked() {
                action = CaseSetupAction::RunOptimization;
            }
            if opt_running {
                ui.spinner();
                if let Some((done, total, stage)) = opt_progress {
                    let frac = done as f32 / total.max(1) as f32;
                    ui.add(egui::ProgressBar::new(frac).desired_width(180.0).show_percentage());
                    ui.label(RichText::new(format!("{stage} ({done}/{total})")).small());
                } else {
                    ui.label("Running…");
                }
            }
        });
        ui.add_space(8.0);

        // Design Variables
        section(ui, &format!("Design Variables ({})", opt.vars.len()), "Continuous, integer, or discrete parameters bound to Case Setup.", |ui| {
            let mut rem = None;
            if !opt.vars.is_empty() {
                let defaults = [136.0, 92.0, 100.0, 220.0, 106.0];
                let mins = [84.0, 64.0, 76.0, 130.0, 72.0];
                let widths_id = egui::Id::unique("opt_vars_col_widths");
                let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                let row_h = 26.0;
                let del_w = 24.0;
                let stripe_bg = ui.visuals().faint_bg_color;
                let header_bg = ui.visuals().extreme_bg_color.gamma_multiply(0.45);
                let sep_stroke = ui.visuals().widgets.noninteractive.bg_stroke;
                let total_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + del_w + 8.0;

                egui::ScrollArea::horizontal().id_salt("opt_vars_scroll").show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    egui::Frame::new()
                        .fill(header_bg)
                        .inner_margin(egui::Margin::symmetric(4, 3))
                        .show(ui, |ui| {
                            ui.set_min_width(total_w);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                for (ci, title) in ["Param", "Unit", "Kind", "Bounds / Values", "Initial"].iter().enumerate() {
                                    table_cell(ui, widths[ci], row_h, |ui| {
                                        ui.label(RichText::new(*title).strong());
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, dv) in opt.vars.iter_mut().enumerate() {
                        let fill = if i % 2 == 1 { stripe_bg } else { Color32::TRANSPARENT };
                        egui::Frame::new()
                            .fill(fill)
                            .inner_margin(egui::Margin::symmetric(4, 2))
                            .show(ui, |ui| {
                                ui.set_min_width(total_w);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 0.0;
                                    let w0 = widths[0];
                                    table_cell(ui, w0, row_h, |ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;
                                        let pick_w = if project.cases.params.is_empty() { 0.0 } else { 26.0 };
                                        changed |= ui.add(egui::TextEdit::singleline(&mut dv.param).desired_width((w0 - pick_w - 6.0).max(40.0))).changed();
                                        if !project.cases.params.is_empty() {
                                            egui::ComboBox::from_id_salt(("opt_dv_pick", i)).selected_text("▾").width(20.0).show_ui(ui, |ui| {
                                                for cp in &project.cases.params {
                                                    if ui.selectable_label(dv.param == cp.name, &cp.name).clicked() {
                                                        dv.param = cp.name.clone();
                                                        dv.unit = cp.unit.clone();
                                                        if let Some(&v) = cp.values.first() {
                                                            let (lo, hi) = default_bounds_for(v);
                                                            dv.kind = VarKind::Continuous { lo, hi, log_scale: false };
                                                            dv.initial = Some(v);
                                                        }
                                                        changed = true;
                                                    }
                                                }
                                            });
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                    let w1 = widths[1];
                                    table_cell(ui, w1, row_h, |ui| {
                                        changed |= unit_edit_w(ui, ("opt_dv_unit", i), &mut dv.unit, (w1 - 28.0).max(32.0));
                                    });
                                    col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                    let w2 = widths[2];
                                    table_cell(ui, w2, row_h, |ui| {
                                        let kind_idx = match &dv.kind {
                                            VarKind::Continuous { .. } => 0,
                                            VarKind::Integer { .. } => 1,
                                            VarKind::Discrete(_) => 2,
                                        };
                                        let kind_lbl = ["Continuous", "Integer", "Discrete"];
                                        let mut new_kind = kind_idx;
                                        egui::ComboBox::from_id_salt(("opt_dv_kind", i)).selected_text(kind_lbl[kind_idx]).width((w2 - 8.0).max(68.0)).show_ui(ui, |ui| {
                                            ui.selectable_value(&mut new_kind, 0, "Continuous");
                                            ui.selectable_value(&mut new_kind, 1, "Integer");
                                            ui.selectable_value(&mut new_kind, 2, "Discrete");
                                        });
                                        if new_kind != kind_idx {
                                            dv.kind = match new_kind {
                                                0 => VarKind::Continuous { lo: 0.0, hi: 1.0, log_scale: false },
                                                1 => VarKind::Integer { lo: 0, hi: 10 },
                                                _ => VarKind::Discrete(vec![0.0, 1.0]),
                                            };
                                            changed = true;
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                    let w3 = widths[3];
                                    table_cell(ui, w3, row_h, |ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        match &mut dv.kind {
                                            VarKind::Continuous { lo, hi, log_scale } => {
                                                changed |= num_edit(ui, lo);
                                                ui.label("..");
                                                changed |= num_edit(ui, hi);
                                                if *hi < *lo {
                                                    *hi = *lo;
                                                }
                                                changed |= ui.checkbox(log_scale, "log").changed();
                                            }
                                            VarKind::Integer { lo, hi } => {
                                                changed |= ui.add(egui::DragValue::new(lo)).changed();
                                                ui.label("..");
                                                changed |= ui.add(egui::DragValue::new(hi)).changed();
                                                if *hi < *lo {
                                                    *hi = *lo;
                                                }
                                            }
                                            VarKind::Discrete(vals) => {
                                                let buf_id = egui::Id::unique(("opt_disc", i));
                                                let mut txt = ui.data(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| {
                                                    vals.iter().map(|v| omp::model::fmt_sci(*v)).collect::<Vec<_>>().join(", ")
                                                });
                                                let r = ui.add(egui::TextEdit::singleline(&mut txt).desired_width((w3 - 8.0).max(80.0)).hint_text("e.g. 1, 2, 5"));
                                                if r.changed() {
                                                    let parsed: Vec<f64> = txt.split([',', ';', ' ']).filter_map(|s| s.trim().parse::<f64>().ok()).filter(|v| v.is_finite()).collect();
                                                    if !parsed.is_empty() {
                                                        *vals = parsed;
                                                        changed = true;
                                                    }
                                                    ui.data_mut(|d| d.insert_temp(buf_id, txt));
                                                }
                                            }
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[3], mins[3], defaults[3], row_h, false);

                                    let w4 = widths[4];
                                    table_cell(ui, w4, row_h, |ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;
                                        let mut has_init = dv.initial.is_some();
                                        if ui.checkbox(&mut has_init, "").changed() {
                                            dv.initial = if has_init {
                                                Some(match &dv.kind {
                                                    VarKind::Continuous { lo, hi, .. } => 0.5 * (lo + hi),
                                                    VarKind::Integer { lo, hi } => ((lo + hi) / 2) as f64,
                                                    VarKind::Discrete(vs) => vs.first().copied().unwrap_or(0.0),
                                                })
                                            } else {
                                                None
                                            };
                                            changed = true;
                                        }
                                        if let Some(init_v) = &mut dv.initial {
                                            changed |= num_edit(ui, init_v);
                                        } else {
                                            ui.label(RichText::new("auto").small().weak());
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[4], mins[4], defaults[4], row_h, false);

                                    table_cell(ui, del_w, row_h, |ui| {
                                        if ui.small_button("×").on_hover_text("Remove design variable").clicked() {
                                            rem = Some(i);
                                        }
                                    });
                                });
                            });
                    }
                });
                ui.data_mut(|d| d.insert_temp(widths_id, widths));
            }
            if let Some(i) = rem {
                opt.vars.remove(i);
                changed = true;
            }
            let new_dv_id = egui::Id::unique("opt_new_dv_name");
            let mut new_dv = ui.data(|d| d.get_temp::<String>(new_dv_id)).unwrap_or_default();
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut new_dv).desired_width(120.0).hint_text("param name"));
                if !project.cases.params.is_empty() {
                    egui::ComboBox::from_id_salt("opt_add_dv_combo").selected_text("from Case Setup").show_ui(ui, |ui| {
                        for cp in &project.cases.params {
                            if ui.selectable_label(new_dv == cp.name, &cp.name).clicked() {
                                new_dv = cp.name.clone();
                            }
                        }
                    });
                }
                if ui.button("+ Add DesignVar").clicked() {
                    let pname = if new_dv.trim().is_empty() {
                        project
                            .cases
                            .params
                            .iter()
                            .find(|p| !opt.vars.iter().any(|dv| dv.param == p.name))
                            .map(|p| p.name.clone())
                            .unwrap_or_else(|| format!("x{}", opt.vars.len() + 1))
                    } else {
                        new_dv.trim().to_string()
                    };
                    let cp = project.cases.params.iter().find(|p| p.name == pname);
                    let v0 = cp.and_then(|p| p.values.first().copied()).unwrap_or(1.0);
                    let (lo, hi) = default_bounds_for(v0);
                    opt.vars.push(DesignVar {
                        param: pname,
                        kind: VarKind::Continuous { lo, hi, log_scale: false },
                        unit: cp.map(|p| p.unit.clone()).unwrap_or_default(),
                        initial: Some(v0),
                    });
                    new_dv.clear();
                    changed = true;
                }
            });
            ui.data_mut(|d| d.insert_temp(new_dv_id, new_dv));
        });

        // Objectives
        section(ui, &format!("Objectives ({})", opt.objectives.len()), "Scalar KPIs evaluated from simulation outputs via MeasurementExpr.", |ui| {
            let mut rem = None;
            if !opt.objectives.is_empty() {
                let defaults = [110.0, 260.0, 152.0, 80.0, 92.0];
                let mins = [64.0, 120.0, 92.0, 56.0, 64.0];
                let widths_id = egui::Id::unique("opt_obj_col_widths");
                let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                let row_h = 26.0;
                let del_w = 24.0;
                let stripe_bg = ui.visuals().faint_bg_color;
                let header_bg = ui.visuals().extreme_bg_color.gamma_multiply(0.45);
                let sep_stroke = ui.visuals().widgets.noninteractive.bg_stroke;
                let total_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + del_w + 8.0;

                egui::ScrollArea::horizontal().id_salt("opt_obj_scroll").show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    egui::Frame::new()
                        .fill(header_bg)
                        .inner_margin(egui::Margin::symmetric(4, 3))
                        .show(ui, |ui| {
                            ui.set_min_width(total_w);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                for (ci, title) in ["Name", "Measurement Expression", "Goal", "Weight", "Unit"].iter().enumerate() {
                                    table_cell(ui, widths[ci], row_h, |ui| {
                                        ui.label(RichText::new(*title).strong());
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, obj) in opt.objectives.iter_mut().enumerate() {
                        let fill = if i % 2 == 1 { stripe_bg } else { Color32::TRANSPARENT };
                        egui::Frame::new()
                            .fill(fill)
                            .inner_margin(egui::Margin::symmetric(4, 2))
                            .show(ui, |ui| {
                                ui.set_min_width(total_w);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 0.0;
                                    let w0 = widths[0];
                                    table_cell(ui, w0, row_h, |ui| {
                                        changed |= ui.add(egui::TextEdit::singleline(&mut obj.name).desired_width((w0 - 6.0).max(40.0)).hint_text("name")).changed();
                                    });
                                    col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                    let w1 = widths[1];
                                    table_cell(ui, w1, row_h, |ui| {
                                        changed |= meas_expr_edit(ui, ("opt_obj_expr", i), &mut obj.expr, (w1 - 24.0).max(80.0), "e.g. max(\"Body.z\")", &mut last_target, i);
                                    });
                                    col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                    let w2 = widths[2];
                                    table_cell(ui, w2, row_h, |ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        let glbl = match obj.goal {
                                            OptGoal::Minimize => "Minimize",
                                            OptGoal::Maximize => "Maximize",
                                            OptGoal::Target(_) => "Target",
                                        };
                                        let mut gi = match obj.goal {
                                            OptGoal::Minimize => 0,
                                            OptGoal::Maximize => 1,
                                            OptGoal::Target(_) => 2,
                                        };
                                        egui::ComboBox::from_id_salt(("opt_goal", i)).selected_text(glbl).width(80.0).show_ui(ui, |ui| {
                                            ui.selectable_value(&mut gi, 0, "Minimize");
                                            ui.selectable_value(&mut gi, 1, "Maximize");
                                            ui.selectable_value(&mut gi, 2, "Target");
                                        });
                                        if gi != match obj.goal { OptGoal::Minimize => 0, OptGoal::Maximize => 1, OptGoal::Target(_) => 2 } {
                                            obj.goal = match gi {
                                                0 => OptGoal::Minimize,
                                                1 => OptGoal::Maximize,
                                                _ => OptGoal::Target(0.0),
                                            };
                                            changed = true;
                                        }
                                        if let OptGoal::Target(t) = &mut obj.goal {
                                            changed |= num_edit(ui, t);
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                    let w3 = widths[3];
                                    table_cell(ui, w3, row_h, |ui| {
                                        changed |= num_edit_range(ui, &mut obj.weight, 0.0, 1e9);
                                    });
                                    col_resize_handle(ui, &mut widths[3], mins[3], defaults[3], row_h, false);

                                    let w4 = widths[4];
                                    table_cell(ui, w4, row_h, |ui| {
                                        changed |= unit_edit_w(ui, ("opt_obj_unit", i), &mut obj.unit, (w4 - 28.0).max(32.0));
                                    });
                                    col_resize_handle(ui, &mut widths[4], mins[4], defaults[4], row_h, false);

                                    table_cell(ui, del_w, row_h, |ui| {
                                        if ui.small_button("×").on_hover_text("Remove objective").clicked() {
                                            rem = Some(i);
                                        }
                                    });
                                });
                            });
                    }
                });
                ui.data_mut(|d| d.insert_temp(widths_id, widths));
            }
            if let Some(i) = rem {
                opt.objectives.remove(i);
                changed = true;
            }
            if ui.button("+ Add Objective").clicked() {
                opt.objectives.push(Objective {
                    name: format!("f{}", opt.objectives.len() + 1),
                    expr: String::new(),
                    goal: OptGoal::Minimize,
                    weight: 1.0,
                    unit: String::new(),
                });
                last_target = Some(opt.objectives.len() - 1);
                changed = true;
            }
        });

        // Constraints (target indices start at 1000)
        section(ui, &format!("Constraints ({})", opt.constraints.len()), "Feasible when expression satisfies op limit within tol.", |ui| {
            changed |= constraint_table_ui(ui, "opt", &mut opt.constraints, &mut last_target, 1000);
        });

        let mut snippet = None;
        quick_insert_chips(ui, project, &mut snippet);
        if let Some(snip) = snippet {
            match last_target {
                Some(idx) if idx < 1000 && idx < opt.objectives.len() => {
                    opt.objectives[idx].expr.push_str(&snip);
                    changed = true;
                }
                Some(idx) if idx >= 1000 && idx - 1000 < opt.constraints.len() => {
                    opt.constraints[idx - 1000].expr.push_str(&snip);
                    changed = true;
                }
                _ if !opt.objectives.is_empty() => {
                    opt.objectives[0].expr.push_str(&snip);
                    changed = true;
                }
                _ => {
                    opt.objectives.push(Objective {
                        name: "f1".into(),
                        expr: snip,
                        goal: OptGoal::Minimize,
                        weight: 1.0,
                        unit: String::new(),
                    });
                    changed = true;
                }
            }
        }
        ui.add_space(6.0);

        // Solver & Budget Settings
        section(ui, "Solver & Budget Settings", "Method selection, DOE sampler, parallelism, gradients, surrogates, and RDO.", |ui| {
            egui::Grid::new("opt_settings_grid").num_columns(4).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Method");
                egui::ComboBox::from_id_salt("opt_method")
                    .selected_text(format!("{:?}", opt.settings.method))
                    .show_ui(ui, |ui| {
                        for m in [
                            OptMethod::Auto,
                            OptMethod::BayesianOpt,
                            OptMethod::CmaEs,
                            OptMethod::Nsga2,
                            OptMethod::Bobyqa,
                            OptMethod::NelderMead,
                            OptMethod::LbfgsB,
                            OptMethod::MultiFidelity,
                        ] {
                            changed |= ui.selectable_value(&mut opt.settings.method, m, format!("{m:?}")).changed();
                        }
                    });
                ui.label("DOE sampler");
                egui::ComboBox::from_id_salt("opt_doe_sampler")
                    .selected_text(format!("{:?}", opt.settings.doe_sampler))
                    .show_ui(ui, |ui| {
                        for s in [DoeSampler::MaximinLhs, DoeSampler::Sobol, DoeSampler::Halton, DoeSampler::Ccd] {
                            changed |= ui.selectable_value(&mut opt.settings.doe_sampler, s, format!("{s:?}")).changed();
                        }
                    });
                ui.end_row();

                ui.label("DOE samples");
                changed |= super::numfield::bounded_drag(ui, &mut opt.settings.doe_samples, (1) as f64, (10000) as f64, |dv| dv).changed();
                ui.label("Max evals");
                changed |= super::numfield::bounded_drag(ui, &mut opt.settings.max_evals, (1) as f64, (100000) as f64, |dv| dv).changed();
                ui.end_row();

                ui.label("Max wall [s]");
                changed |= num_edit_range(ui, &mut opt.settings.max_wall_s, 1.0, 1e6);
                ui.label("Batch size (0=auto)");
                changed |= super::numfield::bounded_drag(ui, &mut opt.settings.batch_size, (0) as f64, (256) as f64, |dv| dv).changed();
                ui.end_row();

                ui.label("Seed");
                changed |= ui.add(egui::DragValue::new(&mut opt.settings.seed)).changed();
                ui.label("Gradient mode");
                egui::ComboBox::from_id_salt("opt_grad_mode")
                    .selected_text(format!("{:?}", opt.settings.use_gradients))
                    .show_ui(ui, |ui| {
                        for g in [GradMode::Auto, GradMode::On, GradMode::Off] {
                            changed |= ui.selectable_value(&mut opt.settings.use_gradients, g, format!("{g:?}")).changed();
                        }
                    });
                ui.end_row();

                ui.label("Surrogate");
                egui::ComboBox::from_id_salt("opt_surrogate")
                    .selected_text(format!("{:?}", opt.settings.surrogate.kind))
                    .show_ui(ui, |ui| {
                        for k in [
                            SurrogateKind::GpMatern52,
                            SurrogateKind::Pce,
                            SurrogateKind::Rbf,
                            SurrogateKind::MlpPinn,
                        ] {
                            changed |= ui.selectable_value(&mut opt.settings.surrogate.kind, k, format!("{k:?}")).changed();
                        }
                    });
                ui.label("RDO σ weight");
                ui.horizontal(|ui| {
                    changed |= num_edit_range(ui, &mut opt.settings.rdo_sigma_weight, 0.0, 20.0);
                    if opt.settings.rdo_sigma_weight > 0.0 {
                        ui.label("samples");
                        changed |= super::numfield::bounded_drag(ui, &mut opt.settings.rdo_samples, (2) as f64, (512) as f64, |dv| dv).changed();
                    }
                });
                ui.end_row();
            });
        });
        expr_changed |= expression_overview(ui, project, "opt", false);
    });

    ui.data_mut(|d| d.insert_temp(target_id, last_target));
    if cleared {
        project.opt = None;
    } else if changed {
        project.opt = Some(opt);
    }
    (changed || expr_changed, action)
}

fn dist_family_name(d: &Distribution) -> &'static str {
    match d {
        Distribution::Normal { .. } => "Normal",
        Distribution::TruncatedNormal { .. } => "TruncatedNormal",
        Distribution::LogNormal { .. } => "LogNormal",
        Distribution::Uniform { .. } => "Uniform",
        Distribution::Triangular { .. } => "Triangular",
        Distribution::Weibull { .. } => "Weibull",
        Distribution::Beta { .. } => "Beta",
        Distribution::Empirical { .. } => "Empirical",
    }
}

fn mc_setup_ui(
    ui: &mut egui::Ui,
    project: &mut Project,
    opt_running: bool,
    mc_running: bool,
    mc_progress: Option<(usize, usize, &str)>,
) -> (bool, CaseSetupAction) {
    let mut changed = false;
    let mut expr_changed = false;
    let mut cleared = false;
    let mut action = CaseSetupAction::None;
    let had_mc = project.mc.is_some();
    let mut mc = project.mc.clone().unwrap_or_default();

    let target_id = egui::Id::unique("mc_last_expr_target");
    let mut last_target = ui.data(|d| d.get_temp::<Option<usize>>(target_id)).unwrap_or(None);

    egui::ScrollArea::vertical().id_salt("mc_setup_scroll").show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.heading("Monte Carlo Uncertainty Quantification");
            if had_mc && ui.small_button("Clear setup").on_hover_text("Remove Monte Carlo setup from the project").clicked() {
                cleared = true;
                changed = true;
            }
        });
        ui.label(RichText::new("Specify uncertain input distributions, copula correlations, output KPIs, and reliability settings. Drag column borders to resize (double-click to reset).").small().weak());
        ui.add_space(6.0);

        let busy = opt_running || mc_running;
        let can_mc = !busy && !mc.vars.is_empty();
        ui.horizontal_wrapped(|ui| {
            let tip = if busy { "A run is already in progress" } else if mc.vars.is_empty() { "Add at least one UncertainVar first" } else { "Run Monte Carlo UQ study" };
            if ui.add_enabled(can_mc, egui::Button::new(RichText::new("Run Monte Carlo").strong())).on_hover_text(tip).on_disabled_hover_text(tip).clicked() {
                action = CaseSetupAction::RunMonteCarlo;
            }
            if mc_running {
                ui.spinner();
                if let Some((done, total, stage)) = mc_progress {
                    let frac = done as f32 / total.max(1) as f32;
                    ui.add(egui::ProgressBar::new(frac).desired_width(180.0).show_percentage());
                    ui.label(RichText::new(format!("{stage} ({done}/{total})")).small());
                } else {
                    ui.label("Running…");
                }
            }
        });
        ui.add_space(8.0);

        // Uncertain Variables
        section(ui, &format!("Uncertain Variables ({})", mc.vars.len()), "Marginal probability distributions over Case Setup parameters.", |ui| {
            let mut rem = None;
            if !mc.vars.is_empty() {
                let defaults = [136.0, 92.0, 132.0, 300.0];
                let mins = [84.0, 64.0, 92.0, 150.0];
                let widths_id = egui::Id::unique("mc_vars_col_widths");
                let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                let row_h = 26.0;
                let del_w = 24.0;
                let stripe_bg = ui.visuals().faint_bg_color;
                let header_bg = ui.visuals().extreme_bg_color.gamma_multiply(0.45);
                let sep_stroke = ui.visuals().widgets.noninteractive.bg_stroke;
                let total_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + del_w + 8.0;

                egui::ScrollArea::horizontal().id_salt("mc_vars_scroll").show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    egui::Frame::new()
                        .fill(header_bg)
                        .inner_margin(egui::Margin::symmetric(4, 3))
                        .show(ui, |ui| {
                            ui.set_min_width(total_w);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                for (ci, title) in ["Param", "Unit", "Distribution", "Parameters"].iter().enumerate() {
                                    table_cell(ui, widths[ci], row_h, |ui| {
                                        ui.label(RichText::new(*title).strong());
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, uv) in mc.vars.iter_mut().enumerate() {
                        let fill = if i % 2 == 1 { stripe_bg } else { Color32::TRANSPARENT };
                        egui::Frame::new()
                            .fill(fill)
                            .inner_margin(egui::Margin::symmetric(4, 2))
                            .show(ui, |ui| {
                                ui.set_min_width(total_w);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 0.0;
                                    let w0 = widths[0];
                                    table_cell(ui, w0, row_h, |ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;
                                        let pick_w = if project.cases.params.is_empty() { 0.0 } else { 26.0 };
                                        changed |= ui.add(egui::TextEdit::singleline(&mut uv.param).desired_width((w0 - pick_w - 6.0).max(40.0))).changed();
                                        if !project.cases.params.is_empty() {
                                            egui::ComboBox::from_id_salt(("mc_uv_pick", i)).selected_text("▾").width(20.0).show_ui(ui, |ui| {
                                                for cp in &project.cases.params {
                                                    if ui.selectable_label(uv.param == cp.name, &cp.name).clicked() {
                                                        uv.param = cp.name.clone();
                                                        uv.unit = cp.unit.clone();
                                                        let v = cp.values.first().copied().unwrap_or(1.0);
                                                        uv.dist = Distribution::Normal { mean: v, std: (0.05 * v.abs()).max(1e-3) };
                                                        changed = true;
                                                    }
                                                }
                                            });
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                    let w1 = widths[1];
                                    table_cell(ui, w1, row_h, |ui| {
                                        changed |= unit_edit_w(ui, ("mc_uv_unit", i), &mut uv.unit, (w1 - 28.0).max(32.0));
                                    });
                                    col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                    let w2 = widths[2];
                                    table_cell(ui, w2, row_h, |ui| {
                                        let cur_fam = dist_family_name(&uv.dist);
                                        let mut next_fam = cur_fam;
                                        egui::ComboBox::from_id_salt(("mc_dist_fam", i)).selected_text(cur_fam).width((w2 - 8.0).max(80.0)).show_ui(ui, |ui| {
                                            for f in ["Normal", "TruncatedNormal", "LogNormal", "Uniform", "Triangular", "Weibull", "Beta", "Empirical"] {
                                                ui.selectable_value(&mut next_fam, f, f);
                                            }
                                        });
                                        if next_fam != cur_fam {
                                            uv.dist = match next_fam {
                                                "Normal" => Distribution::Normal { mean: 1.0, std: 0.1 },
                                                "TruncatedNormal" => Distribution::TruncatedNormal { mean: 1.0, std: 0.1, lo: 0.5, hi: 1.5 },
                                                "LogNormal" => Distribution::LogNormal { mu_ln: 0.0, sigma_ln: 0.2 },
                                                "Uniform" => Distribution::Uniform { lo: 0.0, hi: 1.0 },
                                                "Triangular" => Distribution::Triangular { lo: 0.0, mode: 0.5, hi: 1.0 },
                                                "Weibull" => Distribution::Weibull { shape: 2.0, scale: 1.0 },
                                                "Beta" => Distribution::Beta { alpha: 2.0, beta: 2.0, lo: 0.0, hi: 1.0 },
                                                _ => Distribution::Empirical { values: vec![0.0, 0.5, 1.0], weights: vec![] },
                                            };
                                            changed = true;
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                    let w3 = widths[3];
                                    table_cell(ui, w3, row_h, |ui| {
                                        ui.spacing_mut().item_spacing.x = 4.0;
                                        match &mut uv.dist {
                                            Distribution::Normal { mean, std } => {
                                                ui.label("μ");
                                                changed |= num_edit(ui, mean);
                                                ui.label("σ");
                                                changed |= num_edit_range(ui, std, 1e-12, 1e12);
                                            }
                                            Distribution::TruncatedNormal { mean, std, lo, hi } => {
                                                ui.label("μ");
                                                changed |= num_edit(ui, mean);
                                                ui.label("σ");
                                                changed |= num_edit_range(ui, std, 1e-12, 1e12);
                                                ui.label("lo");
                                                changed |= num_edit(ui, lo);
                                                ui.label("hi");
                                                changed |= num_edit(ui, hi);
                                            }
                                            Distribution::LogNormal { mu_ln, sigma_ln } => {
                                                ui.label("μ_ln");
                                                changed |= num_edit(ui, mu_ln);
                                                ui.label("σ_ln");
                                                changed |= num_edit_range(ui, sigma_ln, 1e-12, 1e6);
                                            }
                                            Distribution::Uniform { lo, hi } => {
                                                ui.label("lo");
                                                changed |= num_edit(ui, lo);
                                                ui.label("hi");
                                                changed |= num_edit(ui, hi);
                                            }
                                            Distribution::Triangular { lo, mode, hi } => {
                                                ui.label("lo");
                                                changed |= num_edit(ui, lo);
                                                ui.label("mode");
                                                changed |= num_edit(ui, mode);
                                                ui.label("hi");
                                                changed |= num_edit(ui, hi);
                                            }
                                            Distribution::Weibull { shape, scale } => {
                                                ui.label("k");
                                                changed |= num_edit_range(ui, shape, 1e-6, 1e6);
                                                ui.label("λ");
                                                changed |= num_edit_range(ui, scale, 1e-12, 1e12);
                                            }
                                            Distribution::Beta { alpha, beta, lo, hi } => {
                                                ui.label("α");
                                                changed |= num_edit_range(ui, alpha, 1e-6, 1e6);
                                                ui.label("β");
                                                changed |= num_edit_range(ui, beta, 1e-6, 1e6);
                                                ui.label("lo");
                                                changed |= num_edit(ui, lo);
                                                ui.label("hi");
                                                changed |= num_edit(ui, hi);
                                            }
                                            Distribution::Empirical { values, weights } => {
                                                let vid = egui::Id::unique(("mc_emp_v", i));
                                                let mut vtxt = ui.data(|d| d.get_temp::<String>(vid)).unwrap_or_else(|| {
                                                    values.iter().map(|v| omp::model::fmt_sci(*v)).collect::<Vec<_>>().join(", ")
                                                });
                                                let vw = ((w3 - 76.0) * 0.58).max(60.0);
                                                let ww = ((w3 - 76.0) * 0.42).max(48.0);
                                                ui.label("vals");
                                                if ui.add(egui::TextEdit::singleline(&mut vtxt).desired_width(vw)).changed() {
                                                    let parsed: Vec<f64> = vtxt.split([',', ';', ' ']).filter_map(|s| s.trim().parse::<f64>().ok()).filter(|v| v.is_finite()).collect();
                                                    if !parsed.is_empty() {
                                                        *values = parsed;
                                                        changed = true;
                                                    }
                                                    ui.data_mut(|d| d.insert_temp(vid, vtxt));
                                                }
                                                let wid = egui::Id::unique(("mc_emp_w", i));
                                                let mut wtxt = ui.data(|d| d.get_temp::<String>(wid)).unwrap_or_else(|| {
                                                    weights.iter().map(|v| omp::model::fmt_sci(*v)).collect::<Vec<_>>().join(", ")
                                                });
                                                ui.label("wts");
                                                if ui.add(egui::TextEdit::singleline(&mut wtxt).desired_width(ww).hint_text("equal")).changed() {
                                                    *weights = wtxt.split([',', ';', ' ']).filter_map(|s| s.trim().parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 0.0).collect();
                                                    changed = true;
                                                    ui.data_mut(|d| d.insert_temp(wid, wtxt));
                                                }
                                            }
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[3], mins[3], defaults[3], row_h, false);

                                    table_cell(ui, del_w, row_h, |ui| {
                                        if ui.small_button("×").on_hover_text("Remove uncertain variable").clicked() {
                                            rem = Some(i);
                                        }
                                    });
                                });
                            });
                    }
                });
                ui.data_mut(|d| d.insert_temp(widths_id, widths));
            }
            if let Some(i) = rem {
                mc.vars.remove(i);
                changed = true;
            }
            let new_uv_id = egui::Id::unique("mc_new_uv_name");
            let mut new_uv = ui.data(|d| d.get_temp::<String>(new_uv_id)).unwrap_or_default();
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut new_uv).desired_width(120.0).hint_text("param name"));
                if !project.cases.params.is_empty() {
                    egui::ComboBox::from_id_salt("mc_add_uv_combo").selected_text("from Case Setup").show_ui(ui, |ui| {
                        for cp in &project.cases.params {
                            if ui.selectable_label(new_uv == cp.name, &cp.name).clicked() {
                                new_uv = cp.name.clone();
                            }
                        }
                    });
                }
                if ui.button("+ Add UncertainVar").clicked() {
                    let pname = if new_uv.trim().is_empty() {
                        project
                            .cases
                            .params
                            .iter()
                            .find(|p| !mc.vars.iter().any(|uv| uv.param == p.name))
                            .map(|p| p.name.clone())
                            .unwrap_or_else(|| format!("u{}", mc.vars.len() + 1))
                    } else {
                        new_uv.trim().to_string()
                    };
                    let cp = project.cases.params.iter().find(|p| p.name == pname);
                    let v0 = cp.and_then(|p| p.values.first().copied()).unwrap_or(1.0);
                    mc.vars.push(UncertainVar {
                        param: pname,
                        unit: cp.map(|p| p.unit.clone()).unwrap_or_default(),
                        dist: Distribution::Normal { mean: v0, std: (0.05 * v0.abs()).max(1e-3) },
                    });
                    new_uv.clear();
                    changed = true;
                }
            });
            ui.data_mut(|d| d.insert_temp(new_uv_id, new_uv));
        });

        // Correlations
        section(ui, &format!("Correlations ({})", mc.correlations.pairs.len()), "Gaussian copula Spearman/rank correlations ρ ∈ [-1, 1] between pairs of uncertain variables.", |ui| {
            let mut rem = None;
            let vnames: Vec<String> = mc.vars.iter().map(|v| v.param.clone()).collect();
            if !mc.correlations.pairs.is_empty() {
                let defaults = [130.0, 130.0, 170.0];
                let mins = [76.0, 76.0, 96.0];
                let widths_id = egui::Id::unique("mc_corr_col_widths");
                let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                let row_h = 26.0;
                let del_w = 24.0;
                let stripe_bg = ui.visuals().faint_bg_color;
                let header_bg = ui.visuals().extreme_bg_color.gamma_multiply(0.45);
                let sep_stroke = ui.visuals().widgets.noninteractive.bg_stroke;
                let total_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + del_w + 8.0;

                egui::ScrollArea::horizontal().id_salt("mc_corr_scroll").show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    egui::Frame::new()
                        .fill(header_bg)
                        .inner_margin(egui::Margin::symmetric(4, 3))
                        .show(ui, |ui| {
                            ui.set_min_width(total_w);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                for (ci, title) in ["Var A", "Var B", "ρ"].iter().enumerate() {
                                    table_cell(ui, widths[ci], row_h, |ui| {
                                        ui.label(RichText::new(*title).strong());
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, (a, b, rho)) in mc.correlations.pairs.iter_mut().enumerate() {
                        let fill = if i % 2 == 1 { stripe_bg } else { Color32::TRANSPARENT };
                        egui::Frame::new()
                            .fill(fill)
                            .inner_margin(egui::Margin::symmetric(4, 2))
                            .show(ui, |ui| {
                                ui.set_min_width(total_w);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 0.0;
                                    let w0 = widths[0];
                                    table_cell(ui, w0, row_h, |ui| {
                                        egui::ComboBox::from_id_salt(("mc_ca", i)).selected_text(a.as_str()).width((w0 - 8.0).max(60.0)).show_ui(ui, |ui| {
                                            for vn in &vnames {
                                                changed |= ui.selectable_value(a, vn.clone(), vn).changed();
                                            }
                                        });
                                    });
                                    col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                    let w1 = widths[1];
                                    table_cell(ui, w1, row_h, |ui| {
                                        egui::ComboBox::from_id_salt(("mc_cb", i)).selected_text(b.as_str()).width((w1 - 8.0).max(60.0)).show_ui(ui, |ui| {
                                            for vn in &vnames {
                                                changed |= ui.selectable_value(b, vn.clone(), vn).changed();
                                            }
                                        });
                                    });
                                    col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                    let w2 = widths[2];
                                    table_cell(ui, w2, row_h, |ui| {
                                        ui.spacing_mut().slider_width = (w2 - 62.0).max(40.0);
                                        changed |= ui.add(egui::Slider::new(rho, -0.99..=0.99)).changed();
                                    });
                                    col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                    table_cell(ui, del_w, row_h, |ui| {
                                        if ui.small_button("×").on_hover_text("Remove correlation").clicked() {
                                            rem = Some(i);
                                        }
                                    });
                                });
                            });
                    }
                });
                ui.data_mut(|d| d.insert_temp(widths_id, widths));
            }
            if let Some(i) = rem {
                mc.correlations.pairs.remove(i);
                changed = true;
            }
            let can_corr = mc.vars.len() >= 2;
            if ui.add_enabled(can_corr, egui::Button::new("+ Add Correlation")).clicked() {
                mc.correlations.pairs.push((mc.vars[0].param.clone(), mc.vars[1].param.clone(), 0.0));
                changed = true;
            }
        });

        // Output KPIs
        section(ui, &format!("Output KPIs ({})", mc.outputs.len()), "Scalar outputs with optional LSL/USL capability limits (Cp, Cpk).", |ui| {
            let mut rem = None;
            if !mc.outputs.is_empty() {
                let defaults = [110.0, 260.0, 92.0, 100.0, 100.0];
                let mins = [64.0, 120.0, 64.0, 68.0, 68.0];
                let widths_id = egui::Id::unique("mc_out_col_widths");
                let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                let row_h = 26.0;
                let del_w = 24.0;
                let stripe_bg = ui.visuals().faint_bg_color;
                let header_bg = ui.visuals().extreme_bg_color.gamma_multiply(0.45);
                let sep_stroke = ui.visuals().widgets.noninteractive.bg_stroke;
                let total_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + del_w + 8.0;

                egui::ScrollArea::horizontal().id_salt("mc_out_scroll").show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    egui::Frame::new()
                        .fill(header_bg)
                        .inner_margin(egui::Margin::symmetric(4, 3))
                        .show(ui, |ui| {
                            ui.set_min_width(total_w);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                for (ci, title) in ["Name", "Measurement Expression", "Unit", "LSL", "USL"].iter().enumerate() {
                                    table_cell(ui, widths[ci], row_h, |ui| {
                                        ui.label(RichText::new(*title).strong());
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, out) in mc.outputs.iter_mut().enumerate() {
                        let fill = if i % 2 == 1 { stripe_bg } else { Color32::TRANSPARENT };
                        egui::Frame::new()
                            .fill(fill)
                            .inner_margin(egui::Margin::symmetric(4, 2))
                            .show(ui, |ui| {
                                ui.set_min_width(total_w);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 0.0;
                                    let w0 = widths[0];
                                    table_cell(ui, w0, row_h, |ui| {
                                        changed |= ui.add(egui::TextEdit::singleline(&mut out.name).desired_width((w0 - 6.0).max(40.0))).changed();
                                    });
                                    col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                    let w1 = widths[1];
                                    table_cell(ui, w1, row_h, |ui| {
                                        changed |= meas_expr_edit(ui, ("mc_out_expr", i), &mut out.expr, (w1 - 24.0).max(80.0), "e.g. max(\"Body.z\")", &mut last_target, i);
                                    });
                                    col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                    let w2 = widths[2];
                                    table_cell(ui, w2, row_h, |ui| {
                                        changed |= unit_edit_w(ui, ("mc_out_unit", i), &mut out.unit, (w2 - 28.0).max(32.0));
                                    });
                                    col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                    let w3 = widths[3];
                                    table_cell(ui, w3, row_h, |ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;
                                        let mut has_lsl = out.lsl.is_some();
                                        if ui.checkbox(&mut has_lsl, "").changed() {
                                            out.lsl = has_lsl.then_some(0.0);
                                            changed = true;
                                        }
                                        if let Some(v) = &mut out.lsl {
                                            changed |= num_edit(ui, v);
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[3], mins[3], defaults[3], row_h, false);

                                    let w4 = widths[4];
                                    table_cell(ui, w4, row_h, |ui| {
                                        ui.spacing_mut().item_spacing.x = 3.0;
                                        let mut has_usl = out.usl.is_some();
                                        if ui.checkbox(&mut has_usl, "").changed() {
                                            out.usl = has_usl.then_some(1.0);
                                            changed = true;
                                        }
                                        if let Some(v) = &mut out.usl {
                                            changed |= num_edit(ui, v);
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[4], mins[4], defaults[4], row_h, false);

                                    table_cell(ui, del_w, row_h, |ui| {
                                        if ui.small_button("×").on_hover_text("Remove output").clicked() {
                                            rem = Some(i);
                                        }
                                    });
                                });
                            });
                    }
                });
                ui.data_mut(|d| d.insert_temp(widths_id, widths));
            }
            if let Some(i) = rem {
                mc.outputs.remove(i);
                changed = true;
            }
            if ui.button("+ Add Output").clicked() {
                mc.outputs.push(McOutputSpec {
                    name: format!("y{}", mc.outputs.len() + 1),
                    expr: String::new(),
                    unit: String::new(),
                    lsl: None,
                    usl: None,
                });
                last_target = Some(mc.outputs.len() - 1);
                changed = true;
            }
        });

        // Constraints (target indices start at 1000)
        section(ui, &format!("Reliability Constraints ({})", mc.constraints.len()), "Samples violating any constraint count toward failure probability Pf.", |ui| {
            changed |= constraint_table_ui(ui, "mc", &mut mc.constraints, &mut last_target, 1000);
        });

        let mut snippet = None;
        quick_insert_chips(ui, project, &mut snippet);
        if let Some(snip) = snippet {
            match last_target {
                Some(idx) if idx < 1000 && idx < mc.outputs.len() => {
                    mc.outputs[idx].expr.push_str(&snip);
                    changed = true;
                }
                Some(idx) if idx >= 1000 && idx - 1000 < mc.constraints.len() => {
                    mc.constraints[idx - 1000].expr.push_str(&snip);
                    changed = true;
                }
                _ if !mc.outputs.is_empty() => {
                    mc.outputs[0].expr.push_str(&snip);
                    changed = true;
                }
                _ => {
                    mc.outputs.push(McOutputSpec {
                        name: "y1".into(),
                        expr: snip,
                        unit: String::new(),
                        lsl: None,
                        usl: None,
                    });
                    changed = true;
                }
            }
        }
        ui.add_space(6.0);

        // MC Settings
        section(ui, "Sampling & Surrogate Settings", "Sampler, sample count, PCE/GP surrogate acceleration, Sobol sensitivity, and waveform envelopes.", |ui| {
            egui::Grid::new("mc_settings_grid").num_columns(4).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Sampler");
                egui::ComboBox::from_id_salt("mc_sampler")
                    .selected_text(format!("{:?}", mc.settings.sampler))
                    .show_ui(ui, |ui| {
                        for s in [McSampler::Sobol, McSampler::Lhs, McSampler::Plain] {
                            changed |= ui.selectable_value(&mut mc.settings.sampler, s, format!("{s:?}")).changed();
                        }
                    });
                ui.label("Samples (N)");
                changed |= super::numfield::bounded_drag(ui, &mut mc.settings.n_samples, (4) as f64, (100000) as f64, |dv| dv).changed();
                ui.end_row();

                ui.label("Seed");
                changed |= ui.add(egui::DragValue::new(&mut mc.settings.seed)).changed();
                ui.label("Max wall [s]");
                changed |= num_edit_range(ui, &mut mc.settings.max_wall_s, 1.0, 1e6);
                ui.end_row();

                changed |= ui.checkbox(&mut mc.settings.use_surrogate, "Use surrogate").changed();
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(mc.settings.use_surrogate, |ui| {
                        ui.label("Train N");
                        changed |= super::numfield::bounded_drag(ui, &mut mc.settings.surrogate_train_samples, (4) as f64, (5000) as f64, |dv| dv).changed();
                    });
                });
                ui.label("Surrogate kind");
                ui.add_enabled_ui(mc.settings.use_surrogate, |ui| {
                    egui::ComboBox::from_id_salt("mc_surr_kind")
                        .selected_text(format!("{:?}", mc.settings.surrogate_kind))
                        .show_ui(ui, |ui| {
                            for k in [SurrogateKind::Pce, SurrogateKind::GpMatern52, SurrogateKind::Rbf, SurrogateKind::MlpPinn] {
                                changed |= ui.selectable_value(&mut mc.settings.surrogate_kind, k, format!("{k:?}")).changed();
                            }
                        });
                });
                ui.end_row();

                changed |= ui.checkbox(&mut mc.settings.compute_sobol, "Compute Sobol indices").changed();
                ui.label("Tracked channels");
                let ch_id = egui::Id::unique("mc_tracked_ch");
                let mut ch_txt = ui.data(|d| d.get_temp::<String>(ch_id)).unwrap_or_else(|| mc.settings.tracked_channels.join(", "));
                if ui.add(egui::TextEdit::singleline(&mut ch_txt).desired_width(220.0).hint_text("e.g. Body.z, Motor.torque")).changed() {
                    mc.settings.tracked_channels = ch_txt
                        .split([',', ';'])
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    changed = true;
                    ui.data_mut(|d| d.insert_temp(ch_id, ch_txt));
                }
                ui.label("");
                ui.end_row();
            });
        });
        expr_changed |= expression_overview(ui, project, "mc", false);
    });

    ui.data_mut(|d| d.insert_temp(target_id, last_target));
    if cleared {
        project.mc = None;
    } else if changed {
        project.mc = Some(mc);
    }
    (changed || expr_changed, action)
}

/// The expressions on the model map with their unit check, for the first active case: where each is used,
/// an inline syntax-highlighted editor, its unit, and what it evaluates to / what is wrong with it.
/// Returns `true` when any expression was modified.
fn expression_overview(ui: &mut egui::Ui, project: &mut Project, salt: &str, default_open: bool) -> bool {
    let sites = project.expr_sites();
    if sites.is_empty() {
        return false;
    }
    let cases = project.cases.clone();
    let ex = ExprCtx::new(&cases);
    let dark = ui.visuals().dark_mode;
    let mut changed = false;

    ui.add_space(8.0);
    egui::CollapsingHeader::new(RichText::new(format!("Expressions on the model map ({})", sites.len())).strong())
        .id_salt((salt, "case_expr_overview"))
        .default_open(default_open)
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for v in [Verdict::Ok, Verdict::Unchecked, Verdict::Unknown, Verdict::Mismatch, Verdict::Syntax] {
                    ui.label(
                        RichText::new(match v {
                            Verdict::Ok => "valid, units consistent",
                            Verdict::Unchecked => "valid, units not checked",
                            Verdict::Unknown => "unknown parameter",
                            Verdict::Mismatch => "unit mismatch",
                            _ => "syntax error",
                        })
                        .small()
                        .color(verdict_color(dark, v)),
                    );
                }
            });
            ui.add_space(4.0);

            let defaults = [200.0, 260.0, 72.0, 340.0];
            let mins = [100.0, 120.0, 48.0, 120.0];
            let widths_id = egui::Id::unique((salt, "case_expr_col_widths"));
            let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
            let row_h = 26.0;
            let stripe_bg = ui.visuals().faint_bg_color;
            let header_bg = ui.visuals().extreme_bg_color.gamma_multiply(0.45);
            let sep_stroke = ui.visuals().widgets.noninteractive.bg_stroke;
            let total_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + 8.0;

            egui::ScrollArea::horizontal().id_salt((salt, "case_expr_scroll")).show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 0.0;

                // Header row
                egui::Frame::new()
                    .fill(header_bg)
                    .inner_margin(egui::Margin::symmetric(4, 3))
                    .show(ui, |ui| {
                        ui.set_min_width(total_w);
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 0.0;
                            for (ci, title) in ["Attribute", "Expression", "Unit", "Evaluation"].iter().enumerate() {
                                table_cell(ui, widths[ci], row_h, |ui| {
                                    ui.label(RichText::new(*title).strong());
                                });
                                col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                            }
                        });
                    });

                let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                // Expression rows
                for (row_i, site) in sites.iter().enumerate() {
                    let mut text = site.text.clone();
                    let mut row_edited = false;
                    let fill = if row_i % 2 == 1 { stripe_bg } else { Color32::TRANSPARENT };

                    egui::Frame::new()
                        .fill(fill)
                        .inner_margin(egui::Margin::symmetric(4, 2))
                        .show(ui, |ui| {
                            ui.set_min_width(total_w);
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 0.0;
                                let what = match &site.field {
                                    Some(f) => format!("{} / {} ({f})", site.comp_name, site.key),
                                    None => format!("{} / {}", site.comp_name, site.key),
                                };
                                let w0 = widths[0];
                                table_cell(ui, w0, row_h, |ui| {
                                    ui.label(&what).on_hover_text(&what);
                                });
                                col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                let w1 = widths[1];
                                table_cell(ui, w1, row_h, |ui| {
                                    ui.push_id(("case_expr_edit", site.comp, &site.key, &site.field), |ui| {
                                        if expr_edit(ui, &mut text, &ex, &site.unit, (w1 - 8.0).max(60.0), "expression") {
                                            row_edited = true;
                                        }
                                    });
                                });
                                col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                let checks = ex.cases.check_attr(&text, ex.case, &site.unit);
                                let worst = worst_verdict(&checks);

                                let w2 = widths[2];
                                table_cell(ui, w2, row_h, |ui| {
                                    ui.label(RichText::new(&site.unit).weak());
                                });
                                col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                let msg = checks
                                    .iter()
                                    .filter(|c| c.severity() != Severity::None || c.verdict == Verdict::Ok)
                                    .map(|c| c.message.clone())
                                    .collect::<Vec<_>>()
                                    .join("  |  ");
                                let msg = if msg.is_empty() {
                                    checks.iter().map(|c| c.message.clone()).collect::<Vec<_>>().join("  |  ")
                                } else {
                                    msg
                                };
                                let w3 = widths[3];
                                table_cell(ui, w3, row_h, |ui| {
                                    ui.label(RichText::new(&msg).small().color(verdict_color(dark, worst))).on_hover_text(&msg);
                                });
                                col_resize_handle(ui, &mut widths[3], mins[3], defaults[3], row_h, false);
                            });
                        });

                    if row_edited {
                        if let Some(comp) = project.components.iter_mut().find(|c| c.id == site.comp) {
                            match &site.field {
                                None => {
                                    if let Some(Value::Param(t)) = comp.params.get_mut(&site.key) {
                                        *t = text;
                                        changed = true;
                                    }
                                }
                                Some(field) => {
                                    let variant = match comp.params.get(&site.key) {
                                        Some(Value::Func(f)) => Some(f.variant_key()),
                                        _ => None,
                                    };
                                    if let Some(v) = variant {
                                        let fn_key = format!("{}.{}.{}", site.key, v, field);
                                        if let Some(t) = comp.fn_exprs.get_mut(&fn_key) {
                                            *t = text;
                                            changed = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
            ui.data_mut(|d| d.insert_temp(widths_id, widths));
        });
    changed
}


// ---------------------------------------------------------------------------------------------
// subassemblies
// ---------------------------------------------------------------------------------------------

/// Text field whose edit is applied when it loses focus (the text is kept between frames under `key`). Returns the new text.
fn commit_text(ui: &mut egui::Ui, key: impl std::hash::Hash + std::fmt::Debug, current: &str, width: f32) -> Option<String> {
    let id = egui::Id::unique(("commit_text", key));
    let mut buf: String = ui.data_mut(|d| d.get_temp::<String>(id)).unwrap_or_else(|| current.to_string());
    let r = ui.add(egui::TextEdit::singleline(&mut buf).desired_width(width));
    if r.lost_focus() {
        ui.data_mut(|d| d.remove::<String>(id));
        return (buf != current).then_some(buf);
    }
    ui.data_mut(|d| d.insert_temp(id, buf));
    None
}

/// Panel of a subassembly instance: name, ports, exposed parameter values, enter / explode / save.
fn instance_editor(ui: &mut egui::Ui, project: &mut Project, id: u32, ctx: &mut EditorCtx) -> bool {
    let mut changed = false;
    let t_end = project.study.t_end;
    let cases = project.cases.clone();
    let ex = ExprCtx::new(&cases);
    let Some(mut comp) = project.comp(id).cloned() else { return false };
    let Some(def_name) = comp.sub.as_ref().map(|s| s.def.clone()) else { return false };
    let Some((description, n_comp, n_conn, ports, params, default_fidelity, variant_names)) = omp::subassembly::def(project, &def_name).map(|d| {
        let params: Vec<(omp::subassembly::SubParam, Option<&'static ParamKind>)> = d.params.iter().map(|sp| (sp.clone(), omp::subassembly::param_kind(project, &def_name, &sp.name))).collect();
        let variant_names: Vec<String> = d.variants.keys().cloned().collect();
        (d.description.clone(), d.components.len(), d.connections.len(), d.ports.clone(), params, d.default_fidelity.clone(), variant_names)
    }) else {
        ui.colored_label(Color32::from_rgb(235, 90, 80), format!("the subassembly '{def_name}' does not exist in this model"));
        return false;
    };
    ui.horizontal(|ui| {
        ui.label(RichText::new("Subassembly").strong().color(theme::subassembly(ui.visuals().dark_mode)));
        ui.label(RichText::new(format!("· instance of '{def_name}' · {n_comp} components, {n_conn} connections inside")).small().weak());
    });
    ui.horizontal(|ui| {
        ui.label("Name");
        let before = comp.name.clone();
        if ui.text_edit_singleline(&mut comp.name).changed() && comp.name != before {
            changed = true;
        }
    });
    if !description.is_empty() {
        egui::CollapsingHeader::new(RichText::new("Description").small().weak()).id_salt(format!("sub_desc_{id}")).default_open(false).show(ui, |ui| {
            ui.label(RichText::new(description).small());
        });
    }
    for i in ctx.issues.iter().filter(|i| i.comp == Some(id)) {
        let col = if i.error { Color32::from_rgb(235, 90, 80) } else { Color32::from_rgb(230, 160, 60) };
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, if i.error { ic::ERROR } else { ic::WARNING }, 14.0, col);
            ui.colored_label(col, &i.msg);
        });
    }
    ui.horizontal_wrapped(|ui| {
        if ui.button("Edit inside").on_hover_text("Open the subassembly on the model map (double-click the block). Changes apply to every instance.").clicked() {
            *ctx.sub_action = Some((id, SubAct::Enter));
        }
        if ui.button("Explode").on_hover_text("Replace the block by its components (parameter values applied)").clicked() {
            *ctx.sub_action = Some((id, SubAct::Explode));
        }
        if ui.button("Save to library").on_hover_text("Store the subassembly in your library to insert it into other models").clicked() {
            *ctx.sub_action = Some((id, SubAct::SaveLibrary));
        }
        if ui.button("Save to file…").clicked() {
            *ctx.sub_action = Some((id, SubAct::SaveFile));
        }
    });
    ui.separator();
    if !variant_names.is_empty() {
        egui::Grid::new(format!("sub_fid_{id}")).num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            label_info(
                ui,
                "Fidelity variant",
                "Swappable-fidelity implementation for this subassembly instance (stored in params[\"fidelity\"]). Choose a named variant, 'default', or bind to a Case Setup choice parameter [name].",
            );
            let cur_val = comp.params.get("fidelity").cloned();
            let is_param = matches!(cur_val, Some(Value::Param(_)));
            ui.horizontal(|ui| {
                let mut use_param = is_param;
                if ui
                    .selectable_label(use_param, "[p]")
                    .on_hover_text("Toggle between direct variant selection and a Case Setup choice parameter [name]")
                    .clicked()
                {
                    use_param = !use_param;
                    if use_param {
                        let first_cp = project
                            .cases
                            .choice_params
                            .first()
                            .map(|p| p.name.clone())
                            .unwrap_or_else(|| "fidelity".into());
                        comp.params.insert("fidelity".into(), Value::Param(first_cp));
                    } else {
                        comp.params.remove("fidelity");
                    }
                    changed = true;
                }
                if use_param {
                    let mut pname = match comp.params.get("fidelity") {
                        Some(Value::Param(s)) => s.clone(),
                        _ => String::new(),
                    };
                    if ui
                        .add(egui::TextEdit::singleline(&mut pname).desired_width(110.0).hint_text("param name"))
                        .changed()
                    {
                        comp.params.insert("fidelity".into(), Value::Param(pname.clone()));
                        changed = true;
                    }
                    if !project.cases.choice_params.is_empty() {
                        egui::ComboBox::from_id_salt(("sub_fid_cp", id))
                            .selected_text("▾")
                            .width(20.0)
                            .show_ui(ui, |ui| {
                                for cp in &project.cases.choice_params {
                                    if ui.selectable_label(pname == cp.name, format!("[{}]", cp.name)).clicked() {
                                        comp.params.insert("fidelity".into(), Value::Param(cp.name.clone()));
                                        changed = true;
                                    }
                                }
                            });
                    }
                } else {
                    let cur_name = match comp.params.get("fidelity") {
                        Some(Value::Choice(s)) | Some(Value::Text(s)) if !s.trim().is_empty() => s.trim().to_string(),
                        _ => "default".to_string(),
                    };
                    let def_label = if default_fidelity.is_empty() {
                        "default".to_string()
                    } else {
                        format!("default ({default_fidelity})")
                    };
                    let shown = if cur_name == "default" { def_label.clone() } else { cur_name.clone() };
                    egui::ComboBox::from_id_salt(("sub_fid_combo", id))
                        .selected_text(shown)
                        .width(150.0)
                        .show_ui(ui, |ui| {
                            if ui.selectable_label(cur_name == "default", &def_label).clicked() {
                                comp.params.remove("fidelity");
                                changed = true;
                            }
                            for vname in &variant_names {
                                if ui.selectable_label(cur_name == *vname, vname).clicked() {
                                    comp.params.insert("fidelity".into(), Value::Choice(vname.clone()));
                                    changed = true;
                                }
                            }
                        });
                }
            });
            ui.end_row();
        });
        ui.separator();
    }
    let mut new_params: Vec<NewParam> = vec![];
    if params.is_empty() {
        ui.label(RichText::new("No exposed parameters: open the subassembly and expose attributes of its components in their panels.").small().weak());
    } else {
        egui::CollapsingHeader::new(RichText::new("Parameters").strong()).id_salt(format!("subp_{id}")).default_open(true).show(ui, |ui| {
            egui::Grid::new(format!("subg_{id}")).num_columns(2).spacing([8.0, 6.0]).striped(true).show(ui, |ui| {
                for (sp, kind) in &params {
                    label_info(ui, if sp.label.is_empty() { &sp.name } else { &sp.label }, &sp.help);
                    match kind {
                        Some(kind) => {
                            let mut val = comp.params.get(&sp.name).cloned().unwrap_or_else(|| sp.default.clone());
                            let mut disp = comp.units.get(&sp.name).cloned().unwrap_or_default();
                            let disp_before = disp.clone();
                            if value_edit(ui, &format!("{id}_{}", sp.name), kind, &mut val, &mut new_params, t_end, &sp.name, &mut disp, &ex, &mut comp.fn_exprs, &sp.default) {
                                comp.params.insert(sp.name.clone(), val);
                                changed = true;
                            }
                            if disp != disp_before {
                                if disp.is_empty() {
                                    comp.units.remove(&sp.name);
                                } else {
                                    comp.units.insert(sp.name.clone(), disp);
                                }
                                changed = true;
                            }
                        }
                        None => {
                            ui.label(RichText::new("(no attribute is tied to it)").weak());
                        }
                    }
                    ui.end_row();
                }
            });
        });
    }
    if !ports.is_empty() {
        egui::CollapsingHeader::new(RichText::new(format!("Ports ({})", ports.len())).strong()).id_salt(format!("subpt_{id}")).default_open(false).show(ui, |ui| {
            let interfaces = omp::subassembly::interfaces(&comp);
            for pt in &ports {
                let to: Vec<String> = project
                    .connections
                    .iter()
                    .filter_map(|c| {
                        let (me, other) = if c.a.comp == id && c.a.interface == pt.name { (true, &c.b) } else if c.b.comp == id && c.b.interface == pt.name { (true, &c.a) } else { (false, &c.a) };
                        me.then(|| format!("{}.{}", project.comp(other.comp).map(|x| x.name.clone()).unwrap_or_default(), other.interface))
                    })
                    .collect();
                let dom = interfaces.iter().find(|x| x.name == pt.name).map(|x| x.domain.name()).unwrap_or("?");
                ui.label(RichText::new(format!("{} — {}{}", pt.name, dom, if to.is_empty() { " (not connected)".to_string() } else { format!(" → {}", to.join(", ")) })).small());
            }
        });
    }
    if changed
        && let Some(c) = project.comp_mut(id)
    {
        *c = comp;
    }
    apply_new_params(project, new_params);
    changed
}

/// Section of a component's panel inside a subassembly: expose interfaces as ports of the block and attributes as
/// parameters of the subassembly.
fn exposure_section(ui: &mut egui::Ui, project: &mut Project, id: u32) -> bool {
    let mut changed = false;
    let Some(def) = omp::subassembly::current_def(project).map(str::to_string) else { return false };
    let Some(comp) = project.comp(id).cloned() else { return false };
    let (ports, params) = project.subs.iter().find(|d| d.name == def).map(|d| (d.ports.clone(), d.params.clone())).unwrap_or_default();
    // (key, label) of the attributes that can be exposed
    let attrs: Vec<(String, String)> = match &comp.sub {
        Some(r) => omp::subassembly::def(project, &r.def).map(|d| d.params.iter().map(|sp| (sp.name.clone(), if sp.label.is_empty() { sp.name.clone() } else { sp.label.clone() })).collect()).unwrap_or_default(),
        None => library::def(&comp.kind).map(|d| d.params.iter().map(|p| (p.key.to_string(), p.label.to_string())).collect()).unwrap_or_default(),
    };
    let interfaces = omp::subassembly::comp_interfaces(project, id);
    let n_exposed = ports.iter().filter(|pt| pt.comp == id).count() + params.iter().flat_map(|sp| sp.targets.iter()).filter(|t| t.comp == id).count();
    let title = if n_exposed > 0 { format!("Subassembly '{def}': ports and parameters ({n_exposed} exposed here)") } else { format!("Subassembly '{def}': ports and parameters") };
    egui::CollapsingHeader::new(RichText::new(title).strong().color(theme::subassembly(ui.visuals().dark_mode))).id_salt(format!("expose_{id}")).default_open(n_exposed > 0).show(ui, |ui| {
        ui.label(RichText::new("A port is an interface of this component that the block of the subassembly offers for connections from outside. An exposed parameter is an attribute whose value each instance sets.").small().weak());
        ui.label(RichText::new("Ports").strong());
        for it in &interfaces {
            let existing = ports.iter().find(|pt| pt.comp == id && pt.interface == it.name);
            ui.horizontal(|ui| {
                let mut on = existing.is_some();
                if ui.checkbox(&mut on, "").on_hover_text("Offer this interface as a port of the subassembly").changed() {
                    let r = match existing {
                        Some(pt) => omp::subassembly::remove_port(project, &def, &pt.name),
                        None => omp::subassembly::expose_port(project, id, &it.name, None).map(|_| ()),
                    };
                    if let Err(e) = r {
                        ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("sub_error"), e));
                    }
                    changed = true;
                }
                ui.label(format!("{} ({})", it.name, it.domain.name()));
                if let Some(pt) = existing
                    && let Some(new) = commit_text(ui, ("port", &def, &pt.name), &pt.name, 120.0)
                {
                    match omp::subassembly::rename_port(project, &def, &pt.name, &new) {
                        Ok(()) => changed = true,
                        Err(e) => ui.ctx().data_mut(|d| {
                            d.insert_temp(egui::Id::unique("sub_error"), e);
                        }),
                    }
                }
            });
        }
        if interfaces.is_empty() {
            ui.label(RichText::new("(no interfaces)").weak());
        }
        ui.add_space(4.0);
        ui.label(RichText::new("Parameters").strong());
        egui::ScrollArea::vertical().id_salt(format!("expose_attrs_{id}")).max_height(220.0).show(ui, |ui| {
            for (key, label) in &attrs {
                let existing = params.iter().find(|sp| sp.targets.iter().any(|t| t.comp == id && &t.key == key));
                ui.horizontal(|ui| {
                    let mut on = existing.is_some();
                    if ui.checkbox(&mut on, "").on_hover_text("Expose this attribute as a parameter of the subassembly").changed() {
                        let r = match existing {
                            Some(_) => omp::subassembly::unexpose_param(project, id, key),
                            None => omp::subassembly::expose_param(project, id, key, None, Some(label.as_str())).map(|_| ()),
                        };
                        if let Err(e) = r {
                            ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("sub_error"), e));
                        }
                        changed = true;
                    }
                    ui.label(label);
                    if let Some(sp) = existing
                        && let Some(new) = commit_text(ui, ("param", &def, &sp.name), &sp.name, 100.0)
                    {
                        if let Err(e) = omp::subassembly::rename_param(project, &def, &sp.name, &new) {
                            ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("sub_error"), e));
                        } else {
                            changed = true;
                        }
                    }
                });
            }
        });
        if let Some(e) = ui.ctx().data(|d| d.get_temp::<String>(egui::Id::unique("sub_error"))) {
            ui.colored_label(Color32::from_rgb(235, 90, 80), e);
        }
    });
    changed
}

/// Editor of the subassembly that is open on the model map (shown in the side panel while nothing is selected): description,
/// ports and exposed parameters.
pub fn definition_editor(ui: &mut egui::Ui, project: &mut Project) -> bool {
    let mut changed = false;
    let Some(def) = omp::subassembly::current_def(project).map(str::to_string) else { return false };
    let Some(di) = project.subs.iter().position(|d| d.name == def) else { return false };
    let t_end = project.study.t_end;
    let cases = project.cases.clone();
    let ex = ExprCtx::new(&cases);
    ui.label(RichText::new(format!("Subassembly '{def}'")).strong().color(theme::subassembly(ui.visuals().dark_mode)));
    ui.label(RichText::new(omp::subassembly::breadcrumb(project).join("  ▸  ")).small().weak());
    ui.label("Description");
    changed |= ui.add(egui::TextEdit::multiline(&mut project.subs[di].description).desired_rows(2).desired_width(f32::INFINITY)).changed();
    ui.add_space(6.0);
    // ports
    let ports = project.subs[di].ports.clone();
    ui.label(RichText::new(format!("Ports ({})", ports.len())).strong());
    if ports.is_empty() {
        ui.label(RichText::new("None yet: select a component, open 'Subassembly … ports and parameters' in its panel and tick the interfaces to offer.").small().weak());
    }
    let mut remove_port = None;
    for pt in &ports {
        let inner = project.comp(pt.comp).map(|c| format!("{}.{}", c.name, pt.interface)).unwrap_or_else(|| "(missing)".into());
        ui.horizontal(|ui| {
            if let Some(new) = commit_text(ui, ("defport", &def, &pt.name), &pt.name, 110.0) {
                match omp::subassembly::rename_port(project, &def, &pt.name, &new) {
                    Ok(()) => changed = true,
                    Err(e) => ui.ctx().data_mut(|d| {
                            d.insert_temp(egui::Id::unique("sub_error"), e);
                        }),
                }
            }
            ui.label(RichText::new(format!("← {inner}")).small().weak());
            let mut side = pt.side;
            let label = |s: Option<omp::library::Side>| match s {
                None => "auto",
                Some(omp::library::Side::Left) => "left",
                Some(omp::library::Side::Right) => "right",
                Some(omp::library::Side::Top) => "top",
                Some(omp::library::Side::Bottom) => "bottom",
            };
            egui::ComboBox::from_id_salt(("defport_side", &def, &pt.name)).selected_text(label(side)).width(60.0).show_ui(ui, |ui| {
                for s in [None, Some(omp::library::Side::Left), Some(omp::library::Side::Right), Some(omp::library::Side::Top), Some(omp::library::Side::Bottom)] {
                    ui.selectable_value(&mut side, s, label(s));
                }
            });
            if side != pt.side {
                let _ = omp::subassembly::set_port_side(project, &def, &pt.name, side);
                changed = true;
            }
            if ui.small_button("✕").on_hover_text("Remove the port (connections to it are deleted)").clicked() {
                remove_port = Some(pt.name.clone());
            }
        });
    }
    if let Some(n) = remove_port {
        let _ = omp::subassembly::remove_port(project, &def, &n);
        changed = true;
    }
    ui.add_space(6.0);
    // parameters
    let params = project.subs[di].params.clone();
    ui.label(RichText::new(format!("Parameters ({})", params.len())).strong());
    let mut remove_param = None;
    let mut new_params: Vec<NewParam> = vec![];
    for sp in &params {
        let kind = omp::subassembly::param_kind(project, &def, &sp.name);
        let targets: Vec<String> = sp.targets.iter().map(|t| format!("{}.{}", project.comp(t.comp).map(|c| c.name.clone()).unwrap_or_else(|| "?".into()), t.key)).collect();
        egui::CollapsingHeader::new(RichText::new(&sp.name).strong()).id_salt(format!("defparam_{def}_{}", sp.name)).default_open(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("name");
                if let Some(new) = commit_text(ui, ("defparam", &def, &sp.name), &sp.name, 120.0) {
                    match omp::subassembly::rename_param(project, &def, &sp.name, &new) {
                        Ok(()) => changed = true,
                        Err(e) => ui.ctx().data_mut(|d| {
                            d.insert_temp(egui::Id::unique("sub_error"), e);
                        }),
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("label");
                if let Some(d) = project.subs[di].params.iter_mut().find(|x| x.name == sp.name) {
                    changed |= ui.add(egui::TextEdit::singleline(&mut d.label).desired_width(160.0)).changed();
                }
            });
            ui.horizontal(|ui| {
                ui.label("help");
                if let Some(d) = project.subs[di].params.iter_mut().find(|x| x.name == sp.name) {
                    changed |= ui.add(egui::TextEdit::singleline(&mut d.help).desired_width(200.0)).changed();
                }
            });
            if let Some(kind) = kind {
                ui.horizontal(|ui| {
                    ui.label("default");
                    let mut val = sp.default.clone();
                    let mut disp = String::new();
                    let mut fx = BTreeMap::new();
                    if value_edit(ui, &format!("def_{}", sp.name), kind, &mut val, &mut new_params, t_end, &sp.name, &mut disp, &ex, &mut fx, &sp.default) {
                        let _ = omp::subassembly::set_param_default(project, &def, &sp.name, val);
                        changed = true;
                    }
                });
            }
            ui.label(RichText::new(format!("sets: {}", targets.join(", "))).small().weak());
            if ui.small_button("Remove parameter").clicked() {
                remove_param = Some(sp.name.clone());
            }
        });
    }
    if let Some(n) = remove_param {
        let _ = omp::subassembly::remove_param(project, &def, &n);
        changed = true;
    }
    apply_new_params(project, new_params);
    if let Some(e) = ui.ctx().data(|d| d.get_temp::<String>(egui::Id::unique("sub_error"))) {
        ui.colored_label(Color32::from_rgb(235, 90, 80), e);
        if ui.small_button("dismiss").clicked() {
            ui.ctx().data_mut(|d| d.remove::<String>(egui::Id::unique("sub_error")));
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_comp(kind: &str) -> Component {
        let mut p = Project::default();
        let id = p.add(kind, [0.0, 0.0]);
        p.comp(id).unwrap().clone()
    }

    #[test]
    fn geom_binding_spec_mode_and_dim_filtering() {
        // cfd_body
        let mut c = mk_comp("cfd_body");
        c.params.insert("source".into(), Value::Choice("Wired body".into()));
        assert_eq!(geom_binding_spec(&c), None);
        // Even with a stale geom binding in Wired body mode, spec stays None
        c.geom = Some(GeomRef { asset_id: 1, region: None, profile: None, interfaces: vec![] });
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("source".into(), Value::Choice("Porous / fan blockage".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("source".into(), Value::Choice("Geometry asset".into()));
        let spec = geom_binding_spec(&c).expect("cfd_body Geometry asset spec");
        assert!(!spec.optional);
        assert_eq!(spec.dims, [GeomDim::D3, GeomDim::D2].as_slice());

        // cfd_liquid
        let mut c = mk_comp("cfd_liquid");
        c.params.insert("source".into(), Value::Choice("Box / rectangle".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("source".into(), Value::Choice("Geometry asset".into()));
        let spec = geom_binding_spec(&c).expect("cfd_liquid Geometry asset spec");
        assert!(!spec.optional);

        // cfd_particles
        let mut c = mk_comp("cfd_particles");
        c.params.insert("region".into(), Value::Choice("Box / rectangle".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("region".into(), Value::Choice("Geometry asset".into()));
        let spec = geom_binding_spec(&c).expect("cfd_particles Geometry asset spec");
        assert!(!spec.optional);

        // cfd_domain (Choice dim filtering)
        let mut c = mk_comp("cfd_domain");
        c.params.insert("dim".into(), Value::Choice("2D (D2Q9, x–y plane)".into()));
        let spec2 = geom_binding_spec(&c).expect("cfd_domain 2D spec");
        assert_eq!(spec2.dims, [GeomDim::D2].as_slice());
        assert!(!spec2.optional);
        c.params.insert("dim".into(), Value::Choice("3D (D3Q19)".into()));
        let spec3 = geom_binding_spec(&c).expect("cfd_domain 3D spec");
        assert_eq!(spec3.dims, [GeomDim::D3].as_slice());

        // ac_domain (Choice adim + Bounded cavity gating)
        let mut c = mk_comp("ac_domain");
        c.params.insert("adim".into(), Value::Choice("3D".into()));
        c.params.insert("region".into(), Value::Choice("Unbounded (radiation / scattering)".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("region".into(), Value::Choice("Bounded (cavity)".into()));
        let spec = geom_binding_spec(&c).expect("ac_domain 3D cavity spec");
        assert_eq!(spec.dims, [GeomDim::D3].as_slice());
        assert!(spec.optional);
        c.params.insert("adim".into(), Value::Choice("2D".into()));
        let spec = geom_binding_spec(&c).expect("ac_domain 2D cavity spec");
        assert_eq!(spec.dims, [GeomDim::D2].as_slice());

        // gas_rocket_nozzle
        let mut c = mk_comp("gas_rocket_nozzle");
        c.params.insert("geom_src".into(), Value::Choice("Built-in bell or cone".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("geom_src".into(), Value::Choice("2D geometry (profile 'wall')".into()));
        let spec = geom_binding_spec(&c).expect("gas_rocket_nozzle 2D geom spec");
        assert_eq!(spec.dims, [GeomDim::D2].as_slice());
        assert!(!spec.optional);
        assert!(spec.show_profile);

        // pde_field_2d & fvm_flow_2d
        for kind in ["pde_field_2d", "fvm_flow_2d"] {
            let mut c = mk_comp(kind);
            assert_eq!(geom_binding_spec(&c), None);
            c.params.insert("shape".into(), Value::Choice("Geometry".into()));
            let spec = geom_binding_spec(&c).expect("2D field/FVM Geometry spec");
            assert_eq!(spec.dims, [GeomDim::D2].as_slice());
            assert!(!spec.optional);
        }

        // ac_baffle & ac_level removed (dead pickers)
        for kind in ["ac_baffle", "ac_level"] {
            let mut c = mk_comp(kind);
            assert_eq!(geom_binding_spec(&c), None);
            c.geom = Some(GeomRef { asset_id: 9, region: None, profile: None, interfaces: vec![] });
            assert_eq!(geom_binding_spec(&c), None);
        }

        // body
        let mut c = mk_comp("body");
        c.params.insert("mass_mode".into(), Value::Choice("Point mass".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("mass_mode".into(), Value::Choice("From density".into()));
        let spec = geom_binding_spec(&c).expect("body From density spec");
        assert_eq!(spec.dims, [GeomDim::D3].as_slice());
        assert!(spec.optional);

        // vehicle_terrain
        let mut c = mk_comp("vehicle_terrain");
        c.params.insert("type".into(), Value::Choice("Flat rigid".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("type".into(), Value::Choice("Rigid mesh (OBJ)".into()));
        let spec = geom_binding_spec(&c).expect("vehicle_terrain OBJ spec");
        assert_eq!(spec.dims, [GeomDim::D3].as_slice());
        assert!(spec.optional);

        // cfd_rotor hint
        let mut c = mk_comp("cfd_rotor");
        let spec = geom_binding_spec(&c).expect("cfd_rotor actuator disk spec");
        assert!(spec.optional);
        assert!(spec.hint.is_some());
        c.params.insert("model".into(), Value::Choice("Resolved blades (re-voxelized mesh)".into()));
        let spec = geom_binding_spec(&c).expect("cfd_rotor resolved spec");
        assert!(spec.hint.is_none());
    }

    #[test]
    fn multi_when_three_conditions_and_wired_overrides() {
        // 3rd .when() condition on mag_reluctance.window_len
        let def = library::def("mag_reluctance").unwrap();
        let p = def.param("window_len").unwrap();
        let mut c = mk_comp("mag_reluctance");
        c.params.insert("model".into(), Value::Choice("Direct reluctance".into()));
        c.params.insert("fringing".into(), Value::Bool(true));
        c.params.insert("fringing_model".into(), Value::Choice("McLyman".into()));
        assert!(!p.visible(&c));
        c.params.insert("model".into(), Value::Choice("Geometry".into()));
        assert!(p.visible(&c));

        // 3rd .when() condition on fvm_flow_2d.rad_eps_left
        let def = library::def("fvm_flow_2d").unwrap();
        let p = def.param("rad_eps_left").unwrap();
        let mut c = mk_comp("fvm_flow_2d");
        c.params.insert("shape".into(), Value::Choice("Geometry".into()));
        c.params.insert("energy".into(), Value::Bool(true));
        c.params.insert("radiation".into(), Value::Choice("None".into()));
        assert!(!p.visible(&c));
        c.params.insert("radiation".into(), Value::Choice("Discrete ordinates (gray)".into()));
        assert!(p.visible(&c));

        // Wired override lookup
        assert_eq!(wired_override_ifaces("voltage_bc", "V"), ["pin"].as_slice());
        assert_eq!(wired_override_ifaces("cfd_body", "T_wall"), ["heat"].as_slice());
        assert_eq!(wired_override_ifaces("cfd_rotor", "rpm"), ["shaft"].as_slice());
        assert_eq!(wired_override_ifaces("cfd_inlet", "x_in"), ["gas"].as_slice());
        assert_eq!(wired_override_ifaces("gas_cylinder", "rpm"), ["crank", "piston"].as_slice());
        assert_eq!(wired_override_ifaces("mag_winding", "i_src"), ["p", "n"].as_slice());
        assert_eq!(wired_override_ifaces("el_pv", "T_cell"), ["heat"].as_slice());
        assert_eq!(wired_override_ifaces("chem_reactor", "T_wall"), ["heat"].as_slice());
        assert!(wired_override_ifaces("cfd_body", "source").is_empty());
    }
}
