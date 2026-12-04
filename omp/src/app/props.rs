//! Attribute editor (selected component) with attributes that depend on other choices,
//! FE part geometry / connection-area editor, run setup and case setup editors.

use super::icons::{self, ui as ic};
use eframe::egui::{self, Color32, RichText};
use egui_plot::{Line, Plot};
use omp::fe::{Area, BoolOp, FePart, Feature, PartDim, Selector, Shape};
use omp::expr::{self, Check, Severity, Tok, Verdict};
use omp::library::{self, ParamKind};
use omp::model::{CaseSetup, FnSpec, Integrator, Project, StudyKind, Value};
use std::collections::BTreeMap;

/// Number editor: drag or type. Typed values may use scientific notation (`1e-6`, `2.5E-8`, `1x10^-6`);
/// small and large values are shown the same way, so values like 1e-9 are not rounded to 0.
fn num_edit(ui: &mut egui::Ui, v: &mut f64) -> bool {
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
    for k in 0..3 {
        c |= num_edit_aff(ui, &mut v[k], a, b).changed();
    }
    unit_selector(ui, id_salt, base_unit, display_unit);
    c
}

/// [`num_edit`] restricted to `lo..=hi` (typed and dragged values are clamped, existing ones too).
fn num_edit_range(ui: &mut egui::Ui, v: &mut f64, lo: f64, hi: f64) -> bool {
    let speed = (v.abs() * 0.01).max(1e-4).max(lo.max(0.0));
    ui.add(
        egui::DragValue::new(v)
            .speed(speed)
            .range(lo..=hi)
            .custom_formatter(|n, _| omp::model::fmt_sci(n))
            .custom_parser(omp::model::parse_sci),
    )
    .changed()
}

/// Time-step limits for a value edited without a range (e.g. in another display unit): only values of at least
/// [`omp::model::MIN_TIME_STEP`] (1e-8 s) are accepted, with `allow_zero` 0 stays possible (meaning "automatic");
/// below the minimum snaps to it (or 0), non-finite / negative values fall back to `before`.
/// True when the result differs from `before`.
fn step_snap(v: &mut f64, before: f64, allow_zero: bool) -> bool {
    let min = omp::model::MIN_TIME_STEP;
    if allow_zero && *v > 0.0 && *v < min {
        // between 0 and the minimum: round to the nearer of the two
        *v = if *v < 0.5 * min { 0.0 } else { min };
    }
    if !v.is_finite() || *v < 0.0 {
        *v = before.max(if allow_zero { 0.0 } else { min });
    }
    if !allow_zero && *v < min {
        *v = min;
    }
    *v != before
}

fn v3_edit(ui: &mut egui::Ui, v: &mut [f64; 3]) -> bool {
    let mut c = false;
    ui.horizontal(|ui| {
        for k in 0..3 {
            c |= num_edit(ui, &mut v[k]);
        }
    });
    c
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
fn expr_edit(ui: &mut egui::Ui, text: &mut String, ex: &ExprCtx, unit: &str, width: f32, hint: &str) -> bool {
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

/// Number input that shows `unit` as a suffix (Case Setup values); true when the value changed.
fn num_edit_unit(ui: &mut egui::Ui, v: &mut f64, unit: &str) -> bool {
    let speed = (v.abs() * 0.01).max(1e-4);
    let mut dv = egui::DragValue::new(v).speed(speed).custom_formatter(|n, _| omp::model::fmt_sci(n)).custom_parser(omp::model::parse_sci);
    if !unit.trim().is_empty() && unit.trim() != "-" {
        dv = dv.suffix(format!(" {}", unit.trim()));
    }
    ui.add(dv).changed()
}

/// Unit text of a case parameter: a text field (red when the unit is not recognised) and a picker with the
/// unit families. True when the unit changed.
fn unit_edit(ui: &mut egui::Ui, id: impl std::hash::Hash + std::fmt::Debug, unit: &mut String) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 2.0;
        let bad = !unit.trim().is_empty() && omp::units::parse_unit(unit).is_err();
        let mut te = egui::TextEdit::singleline(unit).desired_width(58.0).hint_text("unit");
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

/// Editor for one attribute; returns true when changed.
/// `disp` is the display unit chosen for this attribute (empty = the definition's unit).
/// A case parameter to create when an attribute is turned into one: (name, value, unit).
type NewParam = (String, f64, String);

#[allow(clippy::too_many_arguments)]
fn value_edit(ui: &mut egui::Ui, id: &str, kind: &ParamKind, val: &mut Value, project_params: &mut Vec<NewParam>, t_end: f64, key: &str, disp: &mut String, ex: &ExprCtx, fn_exprs: &mut BTreeMap<String, String>) -> bool {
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
                        if ui.small_button("#").on_hover_text("Use a fixed number").clicked() {
                            *val = Value::Num(0.0);
                            changed = true;
                        }
                    }
                    Value::Num(v) => {
                        // time steps and sampling times: never negative, at least 1e-8 s (0 = automatic)
                        let before = *v;
                        let ch = num_with_unit(ui, format!("{id}_unit"), v, unit, disp).changed();
                        if *unit == "s" && matches!(key, "step" | "ts") {
                            changed |= ch && step_snap(v, before, true);
                        } else {
                            changed |= ch;
                        }
                        if ui.small_button("[ ]").on_hover_text("Make this a case-setup parameter").clicked() {
                            let name = id.split('_').skip(1).collect::<Vec<_>>().join("_");
                            project_params.push((name.clone(), *v, unit.to_string()));
                            *val = Value::Param(name);
                            changed = true;
                        } else if ui.small_button("fx").on_hover_text("Write an expression of case parameters, e.g. 2*L + 5[mm] (units go in square brackets)").clicked() {
                            *val = Value::Param(omp::model::fmt_sci(*v));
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
            if ui.add(egui::DragValue::new(&mut i).range(0..=100000)).changed() {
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
                    if ui.small_button("[ ]").on_hover_text("Give the three components as expressions of case parameters").clicked() {
                        *val = Value::Param(format!("{}; {}; {}", v[0], v[1], v[2]));
                        changed = true;
                    } else if changed {
                        *val = Value::Vec3(v);
                    }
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
            let opts: Vec<&str> = match kind {
                ParamKind::Choice(o) => o.to_vec(),
                ParamKind::DynChoice(f) => f(),
                _ => vec![],
            };
            let cur = match val {
                Value::Choice(s) | Value::Text(s) => s.clone(),
                _ => opts.first().map(|s| s.to_string()).unwrap_or_default(),
            };
            egui::ComboBox::from_id_salt(id).selected_text(&cur).width(220.0).show_ui(ui, |ui| {
                for o in opts.iter() {
                    if ui.selectable_label(cur == *o, *o).clicked() {
                        *val = Value::Choice(o.to_string());
                        changed = true;
                    }
                }
            });
        }
        ParamKind::Text => {
            let mut s = match &*val {
                Value::Text(s) | Value::Choice(s) => s.clone(),
                other => other.display(),
            };
            if ui.add(egui::TextEdit::singleline(&mut s).desired_width(220.0)).changed() {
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
        ParamKind::Geom2D => {
            // 2D geometry stored as JSON text; edited in the 2D geometry editor window, which stays open
            // (state in egui memory) while the component's properties are shown
            let text = match &*val {
                Value::Text(s) => s.clone(),
                _ => String::new(),
            };
            let (mut g, bad) = match omp::geom2d::Geom2D::from_json(&text) {
                Ok(g) => (g, None),
                Err(e) => (omp::geom2d::Geom2D::default(), Some(e)),
            };
            let open_id = egui::Id::unique(("geom2d_editor_open", id));
            let mut open = ui.ctx().data(|d| d.get_temp::<bool>(open_id)).unwrap_or(false);
            ui.horizontal(|ui| {
                match &bad {
                    Some(e) => ui.label(RichText::new("invalid geometry").color(super::theme::error(ui.visuals().dark_mode))).on_hover_text(e.as_str()),
                    None => ui.label(format!("{} feature{}", g.features.len(), if g.features.len() == 1 { "" } else { "s" })),
                };
                if ui.button("Edit geometry…").on_hover_text("Open the 2D geometry editor").clicked() {
                    open = true;
                }
            });
            if open && super::geom2d_editor::geom2d_editor_window(ui.ctx(), &format!("2D geometry: {key}"), &mut g, &mut open) {
                *val = Value::Text(g.to_json());
                changed = true;
            }
            ui.ctx().data_mut(|d| d.insert_temp(open_id, open));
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
    /// set when the user asks for the FE part editor window
    pub open_fe_editor: &'a mut Option<u32>,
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
            // the side panel title shows the component's name; the body only tells what kind it is
            let kind_name = if comp.name == def.name { String::new() } else { format!("{} · ", def.name) };
            ui.label(RichText::new(format!("{kind_name}{} · {} · {}", def.dim.short(), def.cat.name(), def.physics_ref())).small().weak());
        });
    });
    ui.horizontal(|ui| {
        ui.label("Name");
        changed |= ui.text_edit_singleline(&mut comp.name).changed();
    });
    ui.label(RichText::new(def.description).small());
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
    for group in def.groups() {
        let visible: Vec<&library::ParamDef> = def.params.iter().filter(|p| p.group == group && p.visible_in(&comp, Some(project.study.kind))).collect();
        if visible.is_empty() {
            continue;
        }
        egui::CollapsingHeader::new(RichText::new(group).strong()).id_salt(format!("grp_{id}_{group}")).default_open(true).show(ui, |ui| {
            egui::Grid::new(format!("g_{id}_{group}")).num_columns(2).spacing([8.0, 6.0]).striped(true).show(ui, |ui| {
                for p in visible {
                    label_info(ui, p.label, &omp::docs::param_help(def.kind, p.key));
                    // the potential of an electrode is ignored while its circuit pin is wired
                    let pin_wired = comp.kind == "voltage_bc"
                        && p.key == "V"
                        && project.connections.iter().any(|c| (c.a.comp == id && c.a.interface == "pin") || (c.b.comp == id && c.b.interface == "pin"));
                    let mut val = comp.params.get(p.key).cloned().unwrap_or_else(|| p.default.clone());
                    // display unit of this attribute (empty = the definition's unit), kept in the component
                    let mut disp = comp.units.get(p.key).cloned().unwrap_or_default();
                    let disp_before = disp.clone();
                    let res = ui.add_enabled_ui(!pin_wired, |ui| value_edit(ui, &format!("{id}_{}", p.key), &p.kind, &mut val, &mut new_params, t_end, p.key, &mut disp, &ex, &mut comp.fn_exprs));
                    let edited = res.inner;
                    if pin_wired {
                        res.response.on_hover_text("Ignored: the 'pin' interface is wired, the potential is the voltage of the circuit node.");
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
        });
    }
    if comp.fe.is_some() {
        changed |= fe_geometry_editor(ui, &mut comp, ctx);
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
            let a = ui.add(egui::DragValue::new(&mut sz[0]).range(36.0..=600.0).prefix("w "));
            let b = ui.add(egui::DragValue::new(&mut sz[1]).range(30.0..=600.0).prefix("h "));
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
        // keep connections to renamed connection areas consistent
        if let (Some(old), Some(new)) = (project.comp(id).and_then(|c| c.fe.clone()), comp.fe.as_ref())
            && old.areas.len() == new.areas.len() {
                for (a, b) in old.areas.iter().zip(&new.areas) {
                    if a.name != b.name {
                        for c in project.connections.iter_mut() {
                            for r in [&mut c.a, &mut c.b] {
                                if r.comp == id && r.interface == a.name {
                                    r.interface = b.name.clone();
                                }
                            }
                        }
                    }
                }
            }
        *project.comp_mut(id).unwrap() = comp;
        // drop connections to interfaces that no longer exist
        let interfaces: Vec<String> = project.interfaces(id).into_iter().map(|p| p.name).collect();
        project.connections.retain(|c| !((c.a.comp == id && !interfaces.contains(&c.a.interface)) || (c.b.comp == id && !interfaces.contains(&c.b.interface))));
    }
    for (n, v, unit) in new_params {
        project.cases.add_param(&n, v);
        // the new parameter takes the attribute's unit when that is a unit the unit check understands
        if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == n)
            && p.unit.is_empty()
            && !unit.is_empty()
            && omp::units::parse_unit(&unit).is_ok() {
                p.unit = unit;
            }
    }
    changed
}

fn shape_edit(ui: &mut egui::Ui, s: &mut Shape, id: &str) -> bool {
    let mut c = false;
    let mut row = |ui: &mut egui::Ui, l: &str, f: &mut dyn FnMut(&mut egui::Ui) -> bool| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(l).small());
            c |= f(ui);
        });
    };
    match s {
        Shape::Box { center, size, rot } => {
            row(ui, "center", &mut |ui| v3_edit(ui, center));
            row(ui, "size", &mut |ui| v3_edit(ui, size));
            row(ui, "rotation°", &mut |ui| v3_edit(ui, rot));
        }
        Shape::Sphere { center, r } => {
            row(ui, "center", &mut |ui| v3_edit(ui, center));
            row(ui, "radius", &mut |ui| num_edit(ui, r));
        }
        Shape::Cylinder { a, b, r } => {
            row(ui, "end A", &mut |ui| v3_edit(ui, a));
            row(ui, "end B", &mut |ui| v3_edit(ui, b));
            row(ui, "radius", &mut |ui| num_edit(ui, r));
        }
        Shape::Cone { a, b, ra, rb } => {
            row(ui, "end A", &mut |ui| v3_edit(ui, a));
            row(ui, "end B", &mut |ui| v3_edit(ui, b));
            row(ui, "radius A", &mut |ui| num_edit(ui, ra));
            row(ui, "radius B", &mut |ui| num_edit(ui, rb));
        }
        Shape::Torus { center, axis, major, minor } => {
            row(ui, "center", &mut |ui| v3_edit(ui, center));
            row(ui, "axis", &mut |ui| v3_edit(ui, axis));
            row(ui, "major R", &mut |ui| num_edit(ui, major));
            row(ui, "minor r", &mut |ui| num_edit(ui, minor));
        }
        Shape::Ellipsoid { center, semi } => {
            row(ui, "center", &mut |ui| v3_edit(ui, center));
            row(ui, "semi-axes", &mut |ui| v3_edit(ui, semi));
        }
        Shape::SurfaceMesh { .. } | Shape::VolumeMesh { .. } | Shape::ShellMesh { .. } | Shape::PointsFile { .. } => {
            let ext: &[&str] = match s {
                Shape::VolumeMesh { .. } => &["msh", "inp", "node", "ele"],
                Shape::PointsFile { .. } => &["csv", "txt", "dat"],
                Shape::SurfaceMesh { .. } => &["stl", "obj", "step", "stp", "iges", "igs", "brep"],
                _ => &["stl", "obj"],
            };
            // re-borrow after the match on `s`
            let (path, scale, offset) = match s {
                Shape::SurfaceMesh { path, scale, offset, .. } | Shape::VolumeMesh { path, scale, offset } | Shape::ShellMesh { path, scale, offset } | Shape::PointsFile { path, scale, offset } => (path, scale, offset),
                _ => unreachable!(),
            };
            row(ui, "file", &mut |ui| file_pick(ui, path, "geometry", ext));
            row(ui, "scale", &mut |ui| num_edit(ui, scale));
            row(ui, "offset", &mut |ui| v3_edit(ui, offset));
            // STL / OBJ surfaces are cut into patches at edges sharper than this; CAD files have their faces
            if let Shape::SurfaceMesh { path, crease, .. } = s
                && !omp::fe::io::is_cad(path)
            {
                row(ui, "patch crease°", &mut |ui| num_edit(ui, crease));
            }
        }
        Shape::Rect { center, size, angle } => {
            row(ui, "center u,v", &mut |ui| num_edit(ui, &mut center[0]) | num_edit(ui, &mut center[1]));
            row(ui, "size", &mut |ui| num_edit(ui, &mut size[0]) | num_edit(ui, &mut size[1]));
            row(ui, "angle°", &mut |ui| num_edit(ui, angle));
        }
        Shape::Circle { center, r } => {
            row(ui, "center u,v", &mut |ui| num_edit(ui, &mut center[0]) | num_edit(ui, &mut center[1]));
            row(ui, "radius", &mut |ui| num_edit(ui, r));
        }
        Shape::Ellipse { center, semi, angle } => {
            row(ui, "center u,v", &mut |ui| num_edit(ui, &mut center[0]) | num_edit(ui, &mut center[1]));
            row(ui, "semi-axes", &mut |ui| num_edit(ui, &mut semi[0]) | num_edit(ui, &mut semi[1]));
            row(ui, "angle°", &mut |ui| num_edit(ui, angle));
        }
        Shape::Polygon { pts } => {
            let mut rm = None;
            for (k, p) in pts.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("p{k}")).small());
                    c |= num_edit(ui, &mut p[0]) | num_edit(ui, &mut p[1]);
                    if ui.small_button("×").clicked() {
                        rm = Some(k);
                    }
                });
            }
            if let Some(k) = rm.filter(|_| pts.len() > 3) {
                pts.remove(k);
                c = true;
            }
            if ui.small_button("+ point").clicked() {
                let l = *pts.last().unwrap_or(&[0.0, 0.0]);
                pts.push([l[0] + 0.1, l[1]]);
                c = true;
            }
        }
        Shape::Line { a, b } => {
            row(ui, "A", &mut |ui| v3_edit(ui, a));
            row(ui, "B", &mut |ui| v3_edit(ui, b));
        }
        Shape::Arc { center, start, axis, angle } => {
            row(ui, "center", &mut |ui| v3_edit(ui, center));
            row(ui, "start", &mut |ui| v3_edit(ui, start));
            row(ui, "axis", &mut |ui| v3_edit(ui, axis));
            row(ui, "angle°", &mut |ui| num_edit(ui, angle));
        }
        Shape::Polyline { pts } => {
            let mut rm = None;
            for (k, p) in pts.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("p{k}")).small());
                    c |= v3_edit(ui, p);
                    if ui.small_button("×").clicked() {
                        rm = Some(k);
                    }
                });
            }
            if let Some(k) = rm.filter(|_| pts.len() > 2) {
                pts.remove(k);
                c = true;
            }
            if ui.small_button("+ point").clicked() {
                let l = *pts.last().unwrap_or(&[0.0; 3]);
                pts.push([l[0] + 0.1, l[1], l[2]]);
                c = true;
            }
        }
        Shape::Helix { center, axis, radius, pitch, turns } => {
            row(ui, "center", &mut |ui| v3_edit(ui, center));
            row(ui, "axis", &mut |ui| v3_edit(ui, axis));
            row(ui, "radius", &mut |ui| num_edit(ui, radius));
            row(ui, "pitch", &mut |ui| num_edit(ui, pitch));
            row(ui, "turns", &mut |ui| num_edit(ui, turns));
        }
    }
    let _ = id;
    c
}

pub fn selector_edit(ui: &mut egui::Ui, s: &mut Selector) -> bool {
    let mut c = false;
    match s {
        Selector::Paint { pts, radius } => {
            ui.horizontal(|ui| {
                ui.label(format!("{} painted points, brush", pts.len()));
                c |= num_edit(ui, radius);
                if ui.small_button("clear").clicked() {
                    pts.clear();
                    c = true;
                }
            });
        }
        Selector::Nodes { ids } => {
            let mut t = ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
            if ui.add(egui::TextEdit::singleline(&mut t).hint_text("node numbers, e.g. 1, 5, 7-12").desired_width(220.0)).changed() {
                let mut v = vec![];
                for part in t.split([',', ' ', ';']).filter(|x| !x.is_empty()) {
                    if let Some((a, b)) = part.split_once('-') {
                        if let (Ok(a), Ok(b)) = (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
                            v.extend(a..=b);
                        }
                    } else if let Ok(x) = part.trim().parse::<u32>() {
                        v.push(x);
                    }
                }
                *ids = v;
                c = true;
            }
        }
        Selector::Box { min, max } => {
            ui.horizontal(|ui| {
                ui.label("min");
                c |= v3_edit(ui, min);
            });
            ui.horizontal(|ui| {
                ui.label("max");
                c |= v3_edit(ui, max);
            });
        }
        Selector::Sphere { center, r } => {
            ui.horizontal(|ui| {
                ui.label("center");
                c |= v3_edit(ui, center);
                ui.label("r");
                c |= num_edit(ui, r);
            });
        }
        Selector::Plane { point, normal, tol } => {
            ui.horizontal(|ui| {
                ui.label("point");
                c |= v3_edit(ui, point);
            });
            ui.horizontal(|ui| {
                ui.label("normal");
                c |= v3_edit(ui, normal);
                ui.label("tol");
                c |= num_edit(ui, tol);
            });
        }
        Selector::Nearest { point } => {
            ui.horizontal(|ui| {
                ui.label("point");
                c |= v3_edit(ui, point);
            });
        }
        Selector::All => {}
        Selector::Tangent { seed, angle } => {
            ui.horizontal(|ui| {
                ui.label("seed");
                c |= v3_edit(ui, seed);
                ui.label("angle°");
                c |= num_edit(ui, angle);
            });
        }
        Selector::TangentEdge { seed, angle, crease } => {
            ui.horizontal(|ui| {
                ui.label("seed");
                c |= v3_edit(ui, seed);
            });
            ui.horizontal(|ui| {
                ui.label("angle°");
                c |= num_edit(ui, angle);
                ui.label("crease°");
                c |= num_edit(ui, crease);
            });
        }
        Selector::CadFace { feature, face } => {
            ui.horizontal(|ui| {
                ui.label("feature");
                c |= ui.add(egui::DragValue::new(feature)).changed();
                ui.label("patch");
                c |= ui.add(egui::DragValue::new(face)).changed();
            });
        }
    }
    c
}

fn fe_geometry_editor(ui: &mut egui::Ui, comp: &mut omp::model::Component, ctx: &mut EditorCtx) -> bool {
    let mut changed = false;
    let id = comp.id;
    let fe: &mut FePart = comp.fe.as_mut().unwrap();
    egui::CollapsingHeader::new(RichText::new("Geometry").strong()).id_salt(format!("geo_{id}")).default_open(true).show(ui, |ui| {
        if fe.dim == PartDim::Shell {
            ui.horizontal(|ui| {
                ui.label(RichText::new("plane origin").small());
                changed |= v3_edit(ui, &mut fe.plane.origin);
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("plane rotation°").small());
                changed |= v3_edit(ui, &mut fe.plane.rot);
            });
        }
        let mut remove = None;
        let mut up = None;
        let n = fe.features.len();
        for (k, f) in fe.features.iter_mut().enumerate() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    if fe.dim != PartDim::Line {
                        egui::ComboBox::from_id_salt(format!("op_{id}_{k}")).selected_text(f.op.name()).width(90.0).show_ui(ui, |ui| {
                            for op in BoolOp::ALL {
                                changed |= ui.selectable_value(&mut f.op, op, op.name()).changed();
                            }
                        });
                    }
                    ui.label(RichText::new(f.shape.name()).strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.add(egui::Button::new(icons::atom_sized(ic::TRASH, 14.0)).small()).clicked() {
                            remove = Some(k);
                        }
                        if k > 0 && ui.add(egui::Button::new(icons::atom_sized(ic::ARROW_UP, 14.0)).small()).clicked() {
                            up = Some(k);
                        }
                    });
                });
                changed |= shape_edit(ui, &mut f.shape, &format!("{id}_{k}"));
            });
        }
        if let Some(k) = remove {
            fe.features.remove(k);
            changed = true;
        }
        if let Some(k) = up {
            fe.features.swap(k, k - 1);
            changed = true;
        }
        let _ = n;
        ui.menu_button("+ Add shape / import", |ui| {
            for t in Shape::templates(fe.dim) {
                if ui.button(t.name()).clicked() {
                    fe.features.push(Feature { op: BoolOp::Union, shape: t });
                    changed = true;
                    ui.close();
                }
            }
        });
        if fe.dim == PartDim::Solid {
            ui.label(RichText::new("CAD models: export STEP/IGES to STL or OBJ and import them as a surface (they take part in boolean operations), or import a ready volume mesh (Gmsh .msh, Abaqus .inp, TetGen).").small().weak());
        }
    });
    egui::CollapsingHeader::new(RichText::new("Connection areas").strong()).id_salt(format!("areas_{id}")).default_open(true).show(ui, |ui| {
        ui.label(RichText::new("Each area is an interface on the model map: wire supports, loads, joints, bodies or other parts to it.").small().weak());
        let mut remove = None;
        for (k, a) in fe.areas.iter_mut().enumerate() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    changed |= ui.add(egui::TextEdit::singleline(&mut a.name).desired_width(120.0)).changed();
                    if fe.dim == PartDim::Solid {
                        changed |= ui.checkbox(&mut a.surface_only, "surface only").changed();
                    }
                    if ui.add(egui::Button::new(icons::atom_sized(ic::TRASH, 14.0)).small()).clicked() {
                        remove = Some(k);
                    }
                });
                let mut rm_sel = None;
                for (j, s) in a.sel.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(s.name()).small().strong());
                        if ui.small_button("×").clicked() {
                            rm_sel = Some(j);
                        }
                    });
                    changed |= selector_edit(ui, s);
                }
                if let Some(j) = rm_sel {
                    a.sel.remove(j);
                    changed = true;
                }
                ui.menu_button("+ selection", |ui| {
                    let opts = [
                        Selector::Paint { pts: vec![], radius: 0.02 },
                        Selector::Nodes { ids: vec![] },
                        Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 },
                        Selector::Box { min: [-0.01; 3], max: [0.01; 3] },
                        Selector::Sphere { center: [0.0; 3], r: 0.01 },
                        Selector::Nearest { point: [0.0; 3] },
                        Selector::All,
                        Selector::Tangent { seed: [0.0; 3], angle: omp::fe::DEFAULT_TANGENT_ANGLE },
                        Selector::TangentEdge { seed: [0.0; 3], angle: omp::fe::DEFAULT_TANGENT_ANGLE, crease: omp::fe::DEFAULT_CREASE_ANGLE },
                        Selector::CadFace { feature: 0, face: 0 },
                    ];
                    for o in opts {
                        if ui.button(o.name()).clicked() {
                            a.sel.push(o);
                            changed = true;
                            ui.close();
                        }
                    }
                });
            });
        }
        if let Some(k) = remove {
            fe.areas.remove(k);
            changed = true;
        }
        if ui.button("+ Add connection area").clicked() {
            let mut n = fe.areas.len() + 1;
            while fe.areas.iter().any(|a| a.name == format!("area {n}")) {
                n += 1;
            }
            fe.areas.push(Area { name: format!("area {n}"), sel: vec![Selector::Paint { pts: vec![], radius: 0.02 }], surface_only: true });
            changed = true;
        }
    });
    if ui.add(icons::button(ic::CUBE, "Mesh view & paint areas…")).on_hover_text("Open the FE part editor: mesh preview, statistics and painting of connection areas").clicked() {
        *ctx.open_fe_editor = Some(id);
    }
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

/// Run-setup time-step input (limits of [`step_snap`]) with a time-unit dropdown.
fn run_step(ui: &mut egui::Ui, units: &mut UnitMap, key: &str, v: &mut f64, allow_zero: bool) -> bool {
    let mut d = unit_get(units, key);
    let before = d.clone();
    let old = *v;
    let ch = num_with_unit_speed(ui, format!("rs_u_{key}"), v, "s", &mut d, omp::model::MIN_TIME_STEP).changed();
    let mut c = ch && step_snap(v, old, allow_zero);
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
        changed |= ui.add(egui::DragValue::new(&mut st.n_freq).range(1..=5000)).changed();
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
    let st = &mut project.study;
    ui.heading("Run Setup");
    ui.label(RichText::new("Analysis type, solver and physics settings shared by all cases. Only the settings of the physics placed on the model map are shown.").weak());
    ui.add_space(6.0);
    if scope.empty {
        ui.label(RichText::new("The model map is empty: place components to see the settings that apply to them.").weak());
        return changed;
    }
    // families listed in the hint of the study section
    let families: Vec<&str> = [(scope.mech, "mechanics"), (scope.circuit, "electrical circuit"), (scope.thermal, "heat network"), (scope.gas, "gas dynamics"), (scope.wbm, "acoustics"), (scope.chem, "chemistry")]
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
                                    changed |= run_step(ui, &mut st.units, k, v, false);
                                });
                                ui.end_row();
                            }
                            ui.label("");
                            ui.label(RichText::new("Scientific notation is accepted (1e-6); the smallest time step is 1e-8 s.").small().weak());
                            ui.end_row();
                            let n = (st.t_end / st.dt.max(omp::model::MIN_TIME_STEP)).ceil();
                            ui.label("");
                            ui.label(RichText::new(format!("{n:.0} steps, {:.0} output frames", (st.t_end / st.out_dt.max(omp::model::MIN_TIME_STEP)).ceil())).weak());
                            ui.end_row();
                        }
                        StudyKind::Static => {
                            if scope.mech {
                                label_info(ui, "Nonlinear (Newton)", omp::docs::study_help("static_nonlinear"));
                                changed |= ui.checkbox(&mut st.static_nonlinear, "DoStaticNonlinear (else DoStaticLinear)").changed();
                                ui.end_row();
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
                            changed |= ui.add(egui::DragValue::new(&mut st.n_modes).range(1..=200)).changed();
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
                    }
                });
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
                            changed |= run_step(ui, &mut st.units, "circuit_step", &mut cs.step, true);
                        });
                        ui.end_row();
                        if cs.adaptive {
                            label_info(ui, "Step error tolerance (rel. / abs.)", omp::docs::study_help("circuit_lte"));
                            ui.horizontal(|ui| {
                                changed |= num_edit_range(ui, &mut cs.lte_reltol, 1e-9, 1e-1);
                                changed |= num_edit_range(ui, &mut cs.lte_abstol, 1e-18, 1e-1);
                            });
                            ui.end_row();
                            label_info(ui, "Smallest / largest step (0 = auto)", omp::docs::study_help("circuit_limits"));
                            ui.horizontal(|ui| {
                                changed |= run_step(ui, &mut st.units, "circuit_min_step", &mut cs.min_step, true);
                                changed |= run_step(ui, &mut st.units, "circuit_max_step", &mut cs.max_step, true);
                            });
                            ui.end_row();
                        }
                        label_info(ui, "Steps per switching period", omp::docs::study_help("sw_points"));
                        changed |= ui.add(egui::DragValue::new(&mut cs.sw_points).speed(1.0).range(1.0..=2000.0).max_decimals(0)).changed();
                        ui.end_row();
                        label_info(ui, "Initial state", omp::docs::study_help("circuit_init"));
                        ui.horizontal(|ui| {
                            changed |= ui.selectable_value(&mut cs.dc_init, false, "Initial conditions").changed();
                            changed |= ui.selectable_value(&mut cs.dc_init, true, "DC operating point").changed();
                        });
                        ui.end_row();
                    }
                    label_info(ui, "Max. iterations per step", omp::docs::study_help("circuit_iters"));
                    changed |= ui.add(egui::DragValue::new(&mut cs.max_iter).range(5..=1000)).changed();
                    ui.end_row();
                    label_info(ui, "Tolerances (relative / absolute)", omp::docs::study_help("circuit_tol"));
                    ui.horizontal(|ui| {
                        changed |= num_edit_range(ui, &mut cs.reltol, 1e-12, 1e-1);
                        changed |= num_edit_range(ui, &mut cs.abstol, 1e-15, 1e-1);
                    });
                    ui.end_row();
                    label_info(ui, "Ambient temperature", omp::docs::study_help("t_amb"));
                    ui.horizontal(|ui| {
                        changed |= run_num(ui, &mut st.units, "t_amb", &mut cs.t_amb, "°C");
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
                            ui.label(RichText::new("0 = Cantera defaults (1e-9 / 1e-15)").weak());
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
                            changed |= ui.add(egui::DragValue::new(&mut cs.flame_ratio).speed(0.1).range(1.5..=100.0).prefix("ratio ")).changed();
                            changed |= ui.add(egui::DragValue::new(&mut cs.flame_slope).speed(0.005).range(0.001..=1.0).max_decimals(3).prefix("slope ")).changed();
                            changed |= ui.add(egui::DragValue::new(&mut cs.flame_curve).speed(0.005).range(0.001..=1.0).max_decimals(3).prefix("curve ")).changed();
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
                        label_info(ui, "Max. Newton iterations", omp::docs::study_help("max_iters"));
                        changed |= ui.add(egui::DragValue::new(&mut st.max_iters).range(1..=200)).changed();
                        ui.end_row();
                        label_info(ui, "Abs. tolerance (0 = default)", omp::docs::study_help("tol"));
                        changed |= num_edit(ui, &mut st.tol);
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
                    changed |= ui.add(egui::DragValue::new(&mut st.threads).range(0..=256)).changed();
                    ui.end_row();
                });
            });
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

pub fn case_setup(ui: &mut egui::Ui, project: &mut Project, new_param: &mut String) -> bool {
    let mut changed = false;
    ui.heading("Case Setup");
    ui.label(RichText::new("Each column is a case. Attributes written as [name] on the model map take the value of that parameter for each case; all active cases run in parallel and are overlaid in the results.").weak());
    ui.label(
        RichText::new(
            "Attributes can also be expressions of parameters: 2*L + 0.01, sqrt(k/m), sin(30[deg]). Give every parameter its unit; write units in square brackets after numbers (2.5[N/m^2], L*0.5[m]) \
             and the dimension of the result is checked against the attribute.",
        )
        .small()
        .weak(),
    );
    ui.add_space(6.0);
    let ncase = project.cases.cases.len();
    let mut remove_case = None;
    let mut remove_param = None;
    {
        let cs = &mut project.cases;
        egui::ScrollArea::both().show(ui, |ui| {
            egui::Grid::new("cases").striped(true).spacing([10.0, 6.0]).show(ui, |ui| {
                ui.label(RichText::new("Parameter").strong());
                ui.label(RichText::new("Unit").strong()).on_hover_text("The unit the values of the parameter are given in");
                ui.label(RichText::new("Description").strong());
                for (i, c) in cs.cases.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        changed |= ui.checkbox(&mut c.active, "").on_hover_text("Active").changed();
                        changed |= ui.add(egui::TextEdit::singleline(&mut c.name).desired_width(80.0)).changed();
                        if ncase > 1 && ui.small_button("×").on_hover_text("Remove case").clicked() {
                            remove_case = Some(i);
                        }
                    });
                }
                ui.end_row();
                for (pi, p) in cs.params.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        if ui.small_button("×").clicked() {
                            remove_param = Some(pi);
                        }
                        changed |= ui.add(egui::TextEdit::singleline(&mut p.name).desired_width(80.0)).changed();
                    });
                    changed |= unit_edit(ui, ("case_unit", pi), &mut p.unit);
                    changed |= ui.add(egui::TextEdit::singleline(&mut p.description).desired_width(140.0)).changed();
                    p.values.resize(ncase, p.values.last().copied().unwrap_or(0.0));
                    for v in p.values.iter_mut() {
                        changed |= num_edit_unit(ui, v, &p.unit);
                    }
                    ui.end_row();
                }
            });
        });
    }
    if let Some(i) = remove_case {
        project.cases.remove_case(i);
        changed = true;
    }
    if let Some(i) = remove_param {
        project.cases.params.remove(i);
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
    let refs = project.referenced_params();
    let missing: Vec<String> = refs.iter().filter(|r| !project.cases.params.iter().any(|p| &p.name == *r)).cloned().collect();
    if !missing.is_empty() {
        ui.add_space(6.0);
        let dark = ui.visuals().dark_mode;
        ui.colored_label(verdict_color(dark, Verdict::Unknown), format!("Referenced on the map but not defined: {}", missing.iter().map(|s| format!("[{s}]")).collect::<Vec<_>>().join(", ")));
        if ui.button("Define them").clicked() {
            // a parameter used on its own takes the unit of the attribute that uses it
            let sites = project.expr_sites();
            for m in missing {
                let unit = sites.iter().find(|s| s.text.trim() == m).map(|s| s.unit.clone()).filter(|u| !u.is_empty() && omp::units::parse_unit(u).is_ok()).unwrap_or_default();
                project.cases.add_param(&m, 0.0);
                if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == m) {
                    p.unit = unit;
                }
            }
            changed = true;
        }
    }
    expression_overview(ui, project);
    changed
}

/// The expressions on the model map with their unit check, for the first active case: where each is used,
/// what it evaluates to and what is wrong with it (the colors are those of the attribute inputs).
fn expression_overview(ui: &mut egui::Ui, project: &Project) {
    let sites = project.expr_sites();
    if sites.is_empty() {
        return;
    }
    let ex = ExprCtx::new(&project.cases);
    let dark = ui.visuals().dark_mode;
    ui.add_space(8.0);
    egui::CollapsingHeader::new(RichText::new(format!("Expressions on the model map ({})", sites.len())).strong()).id_salt("case_expr_overview").default_open(true).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            for v in [Verdict::Ok, Verdict::Unchecked, Verdict::Unknown, Verdict::Mismatch, Verdict::Syntax] {
                ui.label(RichText::new(match v {
                    Verdict::Ok => "valid, units consistent",
                    Verdict::Unchecked => "valid, units not checked",
                    Verdict::Unknown => "unknown parameter",
                    Verdict::Mismatch => "unit mismatch",
                    _ => "syntax error",
                }).small().color(verdict_color(dark, v)));
            }
        });
        egui::Grid::new("case_expr_grid").striped(true).spacing([10.0, 4.0]).show(ui, |ui| {
            for site in &sites {
                let checks = ex.cases.check_attr(&site.text, ex.case, &site.unit);
                let worst = worst_verdict(&checks);
                let what = match &site.field {
                    Some(f) => format!("{} / {} ({f})", site.comp_name, site.key),
                    None => format!("{} / {}", site.comp_name, site.key),
                };
                ui.label(what);
                ui.label(RichText::new(format!("[{}]", site.text.trim())).monospace().color(verdict_color(dark, worst)));
                ui.label(RichText::new(&site.unit).weak());
                let msg = checks.iter().filter(|c| c.severity() != Severity::None || c.verdict == Verdict::Ok).map(|c| c.message.clone()).collect::<Vec<_>>().join("  |  ");
                let msg = if msg.is_empty() { checks.iter().map(|c| c.message.clone()).collect::<Vec<_>>().join("  |  ") } else { msg };
                ui.label(RichText::new(msg).small().color(verdict_color(dark, worst)));
                ui.end_row();
            }
        });
    });
}


// ---------------------------------------------------------------------------------------------
// subassemblies
// ---------------------------------------------------------------------------------------------

const SUB_COLOR: Color32 = Color32::from_rgb(150, 110, 215);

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
    let Some((description, n_comp, n_conn, ports, params)) = omp::subassembly::def(project, &def_name).map(|d| {
        let params: Vec<(omp::subassembly::SubParam, Option<&'static ParamKind>)> = d.params.iter().map(|sp| (sp.clone(), omp::subassembly::param_kind(project, &def_name, &sp.name))).collect();
        (d.description.clone(), d.components.len(), d.connections.len(), d.ports.clone(), params)
    }) else {
        ui.colored_label(Color32::from_rgb(235, 90, 80), format!("the subassembly '{def_name}' does not exist in this model"));
        return false;
    };
    ui.horizontal(|ui| {
        ui.label(RichText::new("Subassembly").strong().color(SUB_COLOR));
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
        ui.label(RichText::new(description).small());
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
                            if value_edit(ui, &format!("{id}_{}", sp.name), kind, &mut val, &mut new_params, t_end, &sp.name, &mut disp, &ex, &mut comp.fn_exprs) {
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
    if changed {
        if let Some(c) = project.comp_mut(id) {
            *c = comp;
        }
    }
    for (n, v, unit) in new_params {
        project.cases.add_param(&n, v);
        if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == n)
            && p.unit.is_empty()
            && !unit.is_empty()
            && omp::units::parse_unit(&unit).is_ok()
        {
            p.unit = unit;
        }
    }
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
    egui::CollapsingHeader::new(RichText::new(title).strong().color(SUB_COLOR)).id_salt(format!("expose_{id}")).default_open(n_exposed > 0).show(ui, |ui| {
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
    ui.label(RichText::new(format!("Subassembly '{def}'")).strong().color(SUB_COLOR));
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
                    if value_edit(ui, &format!("def_{}", sp.name), kind, &mut val, &mut new_params, t_end, &sp.name, &mut disp, &ex, &mut fx) {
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
    for (n, v, unit) in new_params {
        project.cases.add_param(&n, v);
        if let Some(p) = project.cases.params.iter_mut().find(|p| p.name == n)
            && p.unit.is_empty()
            && !unit.is_empty()
            && omp::units::parse_unit(&unit).is_ok()
        {
            p.unit = unit;
        }
    }
    if let Some(e) = ui.ctx().data(|d| d.get_temp::<String>(egui::Id::unique("sub_error"))) {
        ui.colored_label(Color32::from_rgb(235, 90, 80), e);
        if ui.small_button("dismiss").clicked() {
            ui.ctx().data_mut(|d| d.remove::<String>(egui::Id::unique("sub_error")));
        }
    }
    changed
}
