//! Attribute editor (selected component) with conditional attributes, narrow-panel layout,
//! dedicated modal editors (Function/Signal, Magnetic Regions, Expressions, Subassembly Exposure,
//! Semiconductor Import), FE geometry binding, Run Setup, and Case Setup / Optimization / MC editors.

mod case_setup;
mod expr_editor;
mod opt_mc_setup;
mod run_setup;

pub use case_setup::{CaseSetupAction, case_setup_with_actions};
pub use expr_editor::{ExprCtx, display_affine, num_with_unit, shown_unit, unit_selector, verdict_color};
pub(super) use expr_editor::{attach_help, expr_edit, num_edit};
pub use run_setup::{outputs_setup, run_setup_with_status};

use super::icons::{self, ui as ic};
use super::{auto_hint, canvas, code_editor, detach, materials_editor, numfield, tables_window, theme, viewkit};
use eframe::egui::{self, Color32, RichText};
use egui_plot::{Line, Plot};
use expr_editor::{
    FnExprs, NewParam, OptPromote, apply_new_params, expr_edit_help, expr_eval_summary, file_pick, fn_field,
    is_plain_ident, num_edit_resp, open_expr_modal, shift_table_exprs, show_attr_expr_modal_help, vec3_with_unit_help,
};
use omp::expr::Verdict;
use omp::fe::ElemShape;
use omp::geom::{GeomDim, GeomOp, GeomRef};
use omp::library::{self, ParamKind};
use omp::model::{Component, FnSpec, Project, Value};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------------
// Cached CSV header reader for FnSpec::File (avoids disk I/O 60x/sec)
// ---------------------------------------------------------------------------------------------

fn read_table_header_cached(path: &str, force_refresh: bool) -> Vec<String> {
    static CACHE: OnceLock<Mutex<HashMap<String, (Instant, Vec<String>)>>> = OnceLock::new();
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let now = Instant::now();
    let lock = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut map) = lock.lock() {
        if !force_refresh
            && let Some((ts, hdr)) = map.get(trimmed)
            && now.duration_since(*ts) < Duration::from_secs(2)
        {
            return hdr.clone();
        }
        let hdr = omp::model::read_table(trimmed)
            .map(|(h, rows)| {
                if h.is_empty() {
                    (0..rows.first().map(|r| r.len()).unwrap_or(0)).map(|i| format!("column {}", i + 1)).collect()
                } else {
                    h
                }
            })
            .unwrap_or_default();
        if map.len() > 64 {
            map.clear();
        }
        map.insert(trimmed.to_string(), (now, hdr.clone()));
        return hdr;
    }
    Vec::new()
}

// ---------------------------------------------------------------------------------------------
// Helpers: modification detection, unit strings, element shape labels, modal keys
// ---------------------------------------------------------------------------------------------

fn is_value_modified(cur: &Value, def: &Value) -> bool {
    match (cur, def) {
        (Value::Num(a), Value::Num(b)) => (a - b).abs() > 1e-12 * b.abs().max(1.0),
        (Value::Vec3(a), Value::Vec3(b)) => (0..3).any(|i| (a[i] - b[i]).abs() > 1e-12 * b[i].abs().max(1.0)),
        (Value::Int(a), Value::Int(b)) => a != b,
        (Value::Bool(a), Value::Bool(b)) => a != b,
        (Value::Choice(a), Value::Choice(b)) | (Value::Text(a), Value::Text(b)) => a != b,
        _ => cur != def,
    }
}

fn param_unit_str(kind: &ParamKind) -> &str {
    match kind {
        ParamKind::Num(u) | ParamKind::Vec3(u) => u,
        ParamKind::Func(_, yl) => yl,
        _ => "",
    }
}

fn elem_shape_label(s: ElemShape) -> &'static str {
    match s {
        ElemShape::Seg2 => "2-node segment",
        ElemShape::Seg3 => "3-node segment",
        ElemShape::Tri3 => "3-node triangle",
        ElemShape::Tri6 => "6-node triangle",
        ElemShape::Quad4 => "4-node quad",
        ElemShape::Quad8 => "8-node quad",
        ElemShape::Tet4 => "4-node tetrahedron",
        ElemShape::Tet10 => "10-node tetrahedron",
        ElemShape::Hex8 => "8-node hexahedron",
        ElemShape::Hex20 => "20-node hexahedron",
    }
}

fn fn_summary(f: &FnSpec, yl: &str, disp: &str) -> String {
    let (ya, yb) = display_affine(yl, disp);
    let u = shown_unit(yl, disp);
    let us = if u.is_empty() || u == "-" { String::new() } else { format!(" {u}") };
    match f {
        FnSpec::Const { v } => format!("Const {}{us}", omp::model::fmt_sci(ya * *v + yb)),
        FnSpec::Ramp { y0, slope } => {
            format!("Ramp y0={}{us}, m={}", omp::model::fmt_sci(ya * *y0 + yb), omp::model::fmt_sci(*slope))
        }
        FnSpec::Sine { amp, freq, .. } => {
            format!("Sine {}{us} @ {} Hz", omp::model::fmt_sci(ya * *amp), omp::model::fmt_sci(*freq))
        }
        FnSpec::Step { t0, y0, t1, y1 } => format!(
            "Step {}→{}{us} [{}, {}]",
            omp::model::fmt_sci(ya * *y0 + yb),
            omp::model::fmt_sci(ya * *y1 + yb),
            omp::model::fmt_sci(*t0),
            omp::model::fmt_sci(*t1)
        ),
        FnSpec::Pulse { t_on, t_off, value } => format!(
            "Pulse {}{us} [{}, {}]",
            omp::model::fmt_sci(ya * *value + yb),
            omp::model::fmt_sci(*t_on),
            omp::model::fmt_sci(*t_off)
        ),
        FnSpec::Poly { c } => format!("Poly (deg {})", c.len().saturating_sub(1)),
        FnSpec::Table { pts } => format!("Table ({} pts)", pts.len()),
        FnSpec::File { pts, path, .. } => {
            let fname = std::path::Path::new(path).file_name().and_then(|n| n.to_str()).unwrap_or("CSV");
            format!("{fname} ({} pts)", pts.len())
        }
    }
}

fn func_modal_id() -> egui::Id {
    egui::Id::unique("omp_func_editor_modal_active")
}

// ---------------------------------------------------------------------------------------------
// Attribute editor (`value_edit`) — compact single-menu design + responsive narrow layout
// ---------------------------------------------------------------------------------------------

fn value_edit(
    ui: &mut egui::Ui,
    id: &str,
    kind: &ParamKind,
    val: &mut Value,
    project_params: &mut Vec<NewParam>,
    t_end: f64,
    key: &str,
    disp: &mut String,
    ex: &ExprCtx,
    fn_exprs: &mut BTreeMap<String, String>,
    default_val: &Value,
    help: &str,
) -> bool {
    let mut changed = false;
    let modified = is_value_modified(val, default_val);
    let modal_key = format!("attr_{id}");

    match kind {
        ParamKind::Num(unit) => {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                match val {
                    Value::Param(name) => {
                        let ew = (ui.available_width() - 54.0).clamp(64.0, 160.0);
                        changed |= expr_edit_help(ui, name, ex, unit, ew, "name or expression", help);
                        if !unit.is_empty() && *unit != "-" {
                            ui.label(RichText::new(*unit).weak()).on_hover_text(format!("Expected unit: {unit}"));
                        }
                        let mut to_fixed: Option<f64> = None;
                        let mut reset_def = false;
                        ui.menu_button(icons::atom_sized(ic::SLIDERS, 12.5), |ui| {
                            if ui.button("Edit in expression editor…").clicked() {
                                open_expr_modal(ui.ctx(), modal_key.clone());
                                ui.close();
                            }
                            if is_plain_ident(name) {
                                let pname = name.trim().to_string();
                                let cur_val = ex.cases.value(&pname, ex.case).unwrap_or(0.0);
                                ui.separator();
                                if ui.button("Promote to optimization (DesignVar)").clicked() {
                                    project_params.push(NewParam::Num(
                                        pname.clone(),
                                        cur_val,
                                        unit.to_string(),
                                        OptPromote::DesignVar,
                                    ));
                                    changed = true;
                                    ui.close();
                                }
                                if ui.button("Promote to Monte Carlo (UncertainVar)").clicked() {
                                    project_params.push(NewParam::Num(
                                        pname.clone(),
                                        cur_val,
                                        unit.to_string(),
                                        OptPromote::UncertainVar,
                                    ));
                                    changed = true;
                                    ui.close();
                                }
                            }
                            ui.separator();
                            if ui.button("Switch to fixed number").clicked() {
                                to_fixed = Some(ex.cases.eval_attr(name, ex.case, unit).unwrap_or(0.0));
                                ui.close();
                            }
                            if modified && ui.button("Reset to default").clicked() {
                                reset_def = true;
                                ui.close();
                            }
                        })
                        .response
                        .on_hover_text("Expression editor, parameter promotion, or switch to fixed number");
                        if show_attr_expr_modal_help(ui.ctx(), &modal_key, key, name, ex, unit, false, help) {
                            changed = true;
                        }
                        if reset_def {
                            *val = default_val.clone();
                            changed = true;
                        } else if let Some(v) = to_fixed {
                            *val = Value::Num(v);
                            changed = true;
                        }
                    }
                    Value::Num(v) => {
                        if *unit == "s" && matches!(key, "step" | "ts") {
                            let (a, b) = display_affine(unit, disp);
                            let u = shown_unit(unit, disp);
                            let r = numfield::checked_aff_unit(
                                ui,
                                v,
                                a,
                                b,
                                1e-4,
                                omp::model::MIN_CIRCUIT_STEP,
                                f64::INFINITY,
                                true,
                                &u,
                            );
                            changed |= attach_help(r, help).changed();
                            unit_selector(ui, format!("{id}_unit"), unit, disp);
                        } else {
                            let r = num_with_unit(ui, format!("{id}_unit"), v, unit, disp);
                            changed |= attach_help(r, help).changed();
                        }
                        let base_name = id.split('_').skip(1).collect::<Vec<_>>().join("_");
                        let cur_val = *v;
                        let mut promote_pick: Option<OptPromote> = None;
                        let mut set_fx = false;
                        let mut open_fx_modal = false;
                        let mut reset_def = false;
                        ui.menu_button(icons::atom_sized(ic::SLIDERS, 12.5), |ui| {
                            if ui.button("Make case parameter").clicked() {
                                promote_pick = Some(OptPromote::CaseOnly);
                                ui.close();
                            }
                            if ui.button("Write expression…").clicked() {
                                set_fx = true;
                                open_fx_modal = true;
                                ui.close();
                            }
                            ui.separator();
                            if ui.button("Promote to optimization (DesignVar)").clicked() {
                                promote_pick = Some(OptPromote::DesignVar);
                                ui.close();
                            }
                            if ui.button("Promote to Monte Carlo (UncertainVar)").clicked() {
                                promote_pick = Some(OptPromote::UncertainVar);
                                ui.close();
                            }
                            if modified {
                                ui.separator();
                                if ui.button("Reset to default").clicked() {
                                    reset_def = true;
                                    ui.close();
                                }
                            }
                        })
                        .response
                        .on_hover_text("Parameterize, write expression, promote to Opt/MC, or reset");
                        if reset_def {
                            *val = default_val.clone();
                            changed = true;
                        } else if let Some(promo) = promote_pick {
                            project_params.push(NewParam::Num(base_name.clone(), cur_val, unit.to_string(), promo));
                            *val = Value::Param(base_name);
                            changed = true;
                        } else if set_fx {
                            *val = Value::Param(omp::model::fmt_sci(cur_val));
                            if open_fx_modal {
                                open_expr_modal(ui.ctx(), modal_key);
                            }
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
            ui.horizontal(|ui| {
                let r = numfield::bounded_drag(ui, &mut i, min_i as f64, 100000.0, |dv| dv);
                if attach_help(r, help).changed() {
                    *val = Value::Int(i);
                    changed = true;
                }
                if modified && icons::tool_button(ui, ic::RESET, 12.0, "Reset to default").clicked() {
                    *val = default_val.clone();
                    changed = true;
                }
            });
        }
        ParamKind::Vec3(unit) => {
            if let Value::Param(text) = &*val {
                let mut t = text.clone();
                let mut to_fixed = false;
                let mut reset_def = false;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let ew = (ui.available_width() - 54.0).clamp(72.0, 180.0);
                    changed |= expr_edit_help(ui, &mut t, ex, unit, ew, "x; y; z", help);
                    if !unit.is_empty() && *unit != "-" {
                        ui.label(RichText::new(*unit).weak()).on_hover_text(format!("Expected unit: {unit}"));
                    }
                    ui.menu_button(icons::atom_sized(ic::SLIDERS, 12.5), |ui| {
                        if ui.button("Edit in expression editor…").clicked() {
                            open_expr_modal(ui.ctx(), modal_key.clone());
                            ui.close();
                        }
                        if ui.button("Switch to fixed numbers").clicked() {
                            to_fixed = true;
                            ui.close();
                        }
                        if modified && ui.button("Reset to default").clicked() {
                            reset_def = true;
                            ui.close();
                        }
                    })
                    .response
                    .on_hover_text("Open expression editor or switch to fixed numbers");
                });
                if show_attr_expr_modal_help(ui.ctx(), &modal_key, key, &mut t, ex, unit, true, help) {
                    changed = true;
                }
                if reset_def {
                    *val = default_val.clone();
                    changed = true;
                } else if to_fixed {
                    *val = Value::Vec3([0.0; 3]);
                    changed = true;
                } else if changed {
                    *val = Value::Param(t);
                }
            } else {
                let mut v = match val {
                    Value::Vec3(v) => *v,
                    Value::Num(x) => [*x; 3],
                    _ => [0.0; 3],
                };
                let mut switched_to_param: Option<String> = None;
                let mut open_modal = false;
                let mut reset_def = false;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    changed |= vec3_with_unit_help(ui, format!("{id}_unit"), &mut v, unit, disp, help);
                    let base_name = id.split('_').skip(1).collect::<Vec<_>>().join("_");
                    ui.menu_button(icons::atom_sized(ic::SLIDERS, 12.5), |ui| {
                        if ui.button("Write expression (x; y; z)…").clicked() {
                            switched_to_param = Some(format!("{}; {}; {}", v[0], v[1], v[2]));
                            open_modal = true;
                            ui.close();
                        }
                        ui.separator();
                        if ui.button("Promote X, Y, Z to Optimization (DesignVar)").clicked() {
                            for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                                project_params.push(NewParam::Num(
                                    format!("{base_name}_{ax}"),
                                    v[k],
                                    unit.to_string(),
                                    OptPromote::DesignVar,
                                ));
                            }
                            switched_to_param = Some(format!("{base_name}_x; {base_name}_y; {base_name}_z"));
                            ui.close();
                        }
                        if ui.button("Promote X, Y, Z to Monte Carlo (UncertainVar)").clicked() {
                            for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                                project_params.push(NewParam::Num(
                                    format!("{base_name}_{ax}"),
                                    v[k],
                                    unit.to_string(),
                                    OptPromote::UncertainVar,
                                ));
                            }
                            switched_to_param = Some(format!("{base_name}_x; {base_name}_y; {base_name}_z"));
                            ui.close();
                        }
                        ui.separator();
                        for (k, ax) in ["x", "y", "z"].iter().enumerate() {
                            if ui.button(format!("Promote {ax} only to DesignVar")).clicked() {
                                let pn = format!("{base_name}_{ax}");
                                project_params.push(NewParam::Num(
                                    pn.clone(),
                                    v[k],
                                    unit.to_string(),
                                    OptPromote::DesignVar,
                                ));
                                let mut s = [v[0].to_string(), v[1].to_string(), v[2].to_string()];
                                s[k] = pn;
                                switched_to_param = Some(s.join("; "));
                                ui.close();
                            }
                        }
                        if modified {
                            ui.separator();
                            if ui.button("Reset to default").clicked() {
                                reset_def = true;
                                ui.close();
                            }
                        }
                    })
                    .response
                    .on_hover_text("Write expression, promote components to Opt/MC, or reset");
                });
                if reset_def {
                    *val = default_val.clone();
                    changed = true;
                } else if let Some(expr_s) = switched_to_param {
                    *val = Value::Param(expr_s);
                    if open_modal {
                        open_expr_modal(ui.ctx(), modal_key);
                    }
                    changed = true;
                } else if changed {
                    *val = Value::Vec3(v);
                }
            }
        }
        ParamKind::Bool => {
            let mut b = matches!(val, Value::Bool(true));
            ui.horizontal(|ui| {
                if attach_help(ui.checkbox(&mut b, ""), help).changed() {
                    *val = Value::Bool(b);
                    changed = true;
                }
                if modified && icons::tool_button(ui, ic::RESET, 12.0, "Reset to default").clicked() {
                    *val = default_val.clone();
                    changed = true;
                }
            });
        }
        ParamKind::Choice(_) | ParamKind::DynChoice(_) => {
            let opts: Vec<&str> = kind.choice_options().unwrap_or_default();
            let dark = ui.visuals().dark_mode;
            if let Value::Param(name) = val {
                let mut revert_to: Option<String> = None;
                let mut reset_def = false;
                ui.vertical(|ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 3.0;
                        let te_w = (ui.available_width() - 30.0).clamp(68.0, 150.0);
                        let te = ui
                            .scope(|ui| {
                                let v = ui.visuals_mut();
                                v.extreme_bg_color = theme::ctx_expr_bg(dark);
                                v.widgets.inactive.bg_stroke =
                                    egui::Stroke::new(1.0, theme::ctx_expr(dark).gamma_multiply(0.65));
                                v.widgets.active.bg_stroke = egui::Stroke::new(1.2, theme::ctx_expr(dark));
                                ui.add(
                                    egui::TextEdit::singleline(name)
                                        .desired_width(te_w)
                                        .hint_text("choice parameter"),
                                )
                            })
                            .inner;
                        changed |= attach_help(te, help).changed();
                        ui.menu_button(icons::atom_sized(ic::SLIDERS, 12.5), |ui| {
                            if !ex.cases.choice_params.is_empty() {
                                ui.label(RichText::new("Bind existing").small().weak());
                                for cp in &ex.cases.choice_params {
                                    if ui.button(&cp.name).clicked() {
                                        *name = cp.name.clone();
                                        changed = true;
                                        ui.close();
                                    }
                                }
                                ui.separator();
                            }
                            if ui.button("Use fixed dropdown choice").clicked() {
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
                                ui.close();
                            }
                            if modified && ui.button("Reset to default").clicked() {
                                reset_def = true;
                                ui.close();
                            }
                        })
                        .response
                        .on_hover_text("Pick existing choice parameter or switch to fixed choice");
                    });
                    let pname = name.trim();
                    if pname.is_empty() {
                        ui.label(
                            RichText::new("empty parameter name").small().color(verdict_color(dark, Verdict::Syntax)),
                        );
                    } else if let Some(chosen) = ex.cases.choice_value(pname, ex.case) {
                        if opts.iter().any(|o| *o == chosen) {
                            ui.label(
                                RichText::new(format!("= {chosen}"))
                                    .monospace()
                                    .size(11.0)
                                    .color(theme::ctx_expr(dark)),
                            );
                        } else {
                            ui.label(
                                RichText::new(format!("= '{chosen}' (not a valid option)"))
                                    .small()
                                    .color(verdict_color(dark, Verdict::Mismatch)),
                            );
                        }
                    } else if ex.cases.params.iter().any(|p| p.name == pname) {
                        ui.label(
                            RichText::new("numeric parameter (expected a dropdown parameter)")
                                .small()
                                .color(verdict_color(dark, Verdict::Mismatch)),
                        );
                    } else {
                        ui.label(
                            RichText::new("not defined in Case setup")
                                .small()
                                .color(verdict_color(dark, Verdict::Unknown)),
                        );
                    }
                });
                if reset_def {
                    *val = default_val.clone();
                    changed = true;
                } else if let Some(fixed) = revert_to {
                    *val = Value::Choice(fixed);
                    changed = true;
                }
            } else {
                let cur = match val {
                    Value::Choice(s) | Value::Text(s) => s.clone(),
                    _ => opts.first().map(|s| s.to_string()).unwrap_or_default(),
                };
                let mut make_param_name: Option<String> = None;
                let mut bind_existing: Option<String> = None;
                let mut reset_def = false;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let avail = (ui.available_width() - 28.0).max(72.0);
                    let ideal = (cur.chars().count() as f32 * 7.0 + 32.0).clamp(76.0, 200.0);
                    let combo_w = ideal.min(avail);
                    let cb = egui::ComboBox::from_id_salt(id).selected_text(&cur).width(combo_w).show_ui(ui, |ui| {
                        for o in opts.iter() {
                            if ui.selectable_label(cur == *o, *o).clicked() {
                                *val = Value::Choice(o.to_string());
                                changed = true;
                            }
                        }
                    });
                    attach_help(cb.response, help);
                    let base_name = id.split('_').skip(1).collect::<Vec<_>>().join("_");
                    ui.menu_button(icons::atom_sized(ic::SLIDERS, 12.5), |ui| {
                        if ui.button("Make case parameter").clicked() {
                            let mut cand = base_name.clone();
                            if ex.cases.params.iter().any(|p| p.name == cand) {
                                cand = format!("{base_name}_choice");
                            }
                            make_param_name = Some(cand);
                            ui.close();
                        }
                        if !ex.cases.choice_params.is_empty() {
                            ui.separator();
                            ui.label(RichText::new("Bind existing").small().weak());
                            for cp in &ex.cases.choice_params {
                                if ui.button(format!("Use [{}]", cp.name)).clicked() {
                                    bind_existing = Some(cp.name.clone());
                                    ui.close();
                                }
                            }
                        }
                        if modified {
                            ui.separator();
                            if ui.button("Reset to default").clicked() {
                                reset_def = true;
                                ui.close();
                            }
                        }
                    })
                    .response
                    .on_hover_text("Make case parameter, bind existing, or reset");
                });
                if reset_def {
                    *val = default_val.clone();
                    changed = true;
                } else if let Some(pname) = make_param_name {
                    project_params.push(NewParam::Choice(
                        pname.clone(),
                        opts.iter().map(|s| s.to_string()).collect(),
                        cur,
                    ));
                    *val = Value::Param(pname);
                    changed = true;
                } else if let Some(pname) = bind_existing {
                    *val = Value::Param(pname);
                    changed = true;
                }
            }
        }
        ParamKind::Text => {
            let mut s = match &*val {
                Value::Text(s) | Value::Choice(s) => s.clone(),
                other => other.display(),
            };
            ui.horizontal(|ui| {
                let w = (ui.available_width() - if modified { 24.0 } else { 4.0 }).clamp(72.0, 200.0);
                let te = ui.add(egui::TextEdit::singleline(&mut s).desired_width(w));
                if attach_help(te, help).changed() {
                    *val = Value::Text(s);
                    changed = true;
                }
                if modified && icons::tool_button(ui, ic::RESET, 12.0, "Reset to default").clicked() {
                    *val = default_val.clone();
                    changed = true;
                }
            });
        }
        ParamKind::File(desc, ext) => {
            let mut s = match val {
                Value::Text(s) | Value::Choice(s) => s.clone(),
                _ => String::new(),
            };
            if file_pick(ui, &mut s, desc, ext, help) {
                *val = Value::Text(s);
                changed = true;
            }
        }
        ParamKind::Func(xl, yl) => {
            if let Value::Param(name) = val {
                let mut to_fn = None;
                let mut reset_def = false;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let ew = (ui.available_width() - 54.0).clamp(64.0, 150.0);
                    changed |= expr_edit_help(ui, name, ex, yl, ew, "name or expression", help);
                    if !yl.is_empty() && *yl != "-" {
                        ui.label(RichText::new(*yl).weak()).on_hover_text(format!("Expected unit: {yl}"));
                    }
                    ui.menu_button(icons::atom_sized(ic::SLIDERS, 12.5), |ui| {
                        if ui.button("Edit in expression editor…").clicked() {
                            open_expr_modal(ui.ctx(), modal_key.clone());
                            ui.close();
                        }
                        if ui.button("Use function / signal editor").clicked() {
                            to_fn = Some(ex.cases.eval_attr(name, ex.case, yl).unwrap_or(0.0));
                            ui.close();
                        }
                        if modified && ui.button("Reset to default").clicked() {
                            reset_def = true;
                            ui.close();
                        }
                    })
                    .response
                    .on_hover_text("Open expression editor or switch to function editor");
                });
                if show_attr_expr_modal_help(ui.ctx(), &modal_key, key, name, ex, yl, false, help) {
                    changed = true;
                }
                if reset_def {
                    *val = default_val.clone();
                    changed = true;
                } else if let Some(v) = to_fn {
                    *val = Value::Func(FnSpec::Const { v });
                    changed = true;
                }
            } else {
                let mut f = match val {
                    Value::Func(f) => f.clone(),
                    Value::Num(v) => FnSpec::Const { v: *v },
                    _ => FnSpec::Const { v: 0.0 },
                };
                let fkey = format!("func_{id}");
                let dark = ui.visuals().dark_mode;
                let summary = fn_summary(&f, yl, disp);
                let mut reset_def = false;
                let mut to_expr = false;

                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    // Compact inline summary chip + Edit… button (opens full-width modal!)
                    let chip_tip = if help.is_empty() {
                        "Current function / signal definition (click Edit… to modify)"
                    } else {
                        help
                    };
                    let chip = egui::Frame::new()
                        .fill(theme::card_fill(dark, false))
                        .stroke(egui::Stroke::new(1.0, theme::card_stroke(dark)))
                        .corner_radius(theme::R_SM)
                        .inner_margin(egui::Margin::symmetric(6, 2))
                        .show(ui, |ui| ui.label(RichText::new(&summary).small().monospace()));
                    attach_help(chip.inner, chip_tip);
                    if ui.small_button("Edit…").on_hover_text("Open full-width Function / Signal Editor").clicked() {
                        ui.ctx().data_mut(|d| d.insert_temp(func_modal_id(), fkey.clone()));
                    }
                    ui.menu_button(icons::atom_sized(ic::SLIDERS, 12.5), |ui| {
                        if ui.button("Open Function / Signal Editor…").clicked() {
                            ui.ctx().data_mut(|d| d.insert_temp(func_modal_id(), fkey.clone()));
                            ui.close();
                        }
                        if ui.button("Write constant expression…").clicked() {
                            to_expr = true;
                            ui.close();
                        }
                        if modified {
                            ui.separator();
                            if ui.button("Reset to default").clicked() {
                                reset_def = true;
                                ui.close();
                            }
                        }
                    })
                    .response
                    .on_hover_text("Function editor, expression, or reset");
                });

                // Render the dedicated Function / Signal Editor modal window when active
                let is_open =
                    ui.ctx().data(|d| d.get_temp::<String>(func_modal_id())).as_deref() == Some(fkey.as_str());
                if is_open {
                    let mut open = true;
                    let mut close_clicked = false;
                    let fx_obj = FnExprs { map: &mut *fn_exprs, prefix: format!("{key}."), cx: ex };
                    let before = fx_obj.map.clone();
                    let mut fx_opt = Some(fx_obj);
                    let mut fn_ch = false;

                    let win_title = format!("Function / signal editor — {key}");
                    detach::styled_window(ui.ctx(), ("omp_func_win", &fkey), &win_title, [560.0, 560.0], &mut open, |ui| {
                        let dark = ui.visuals().dark_mode;
                        egui::ScrollArea::vertical().id_salt(("omp_func_scroll", &fkey)).max_height(520.0).show(
                            ui,
                            |ui| {
                                fn_ch = fn_edit_x(ui, id, &mut f, xl, yl, t_end, Some(disp), &mut fx_opt, true);
                            },
                        );
                        ui.add_space(6.0);
                        let bg = theme::solid_accent_bg(dark);
                        let ink = theme::on_solid(bg);
                        if ui.add(egui::Button::new(theme::semibold("Done").color(ink)).fill(bg)).clicked() {
                            close_clicked = true;
                        }
                    });

                    if !open || close_clicked || ui.ctx().input(|i| i.key_pressed(egui::Key::Escape)) {
                        ui.ctx().data_mut(|d| d.remove_temp::<String>(func_modal_id()));
                    }
                    let exprs_changed = fx_opt.map(|x| *x.map != before).unwrap_or(false);
                    if fn_ch || exprs_changed {
                        *val = Value::Func(f.clone());
                        changed = true;
                    }
                }

                if reset_def {
                    *val = default_val.clone();
                    fn_exprs.retain(|k, _| !k.starts_with(&format!("{key}.")));
                    changed = true;
                } else if to_expr {
                    let v0 = match f {
                        FnSpec::Const { v } => v,
                        _ => f.eval(0.0),
                    };
                    *val = Value::Param(omp::model::fmt_sci(v0));
                    open_expr_modal(ui.ctx(), modal_key);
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

/// [`fn_edit`] with a unit dropdown for the y quantity.
pub fn fn_edit_u(
    ui: &mut egui::Ui,
    id: &str,
    f: &mut FnSpec,
    xl: &str,
    yl: &str,
    t_end: f64,
    disp: Option<&mut String>,
) -> bool {
    fn_edit_x(ui, id, f, xl, yl, t_end, disp, &mut None, false)
}

/// Full function editor used by `fn_edit_u` and the dedicated Function / Signal Editor modal.
fn fn_edit_x(
    ui: &mut egui::Ui,
    id: &str,
    f: &mut FnSpec,
    xl: &str,
    yl: &str,
    t_end: f64,
    mut disp: Option<&mut String>,
    fx: &mut Option<FnExprs>,
    expanded_plot: bool,
) -> bool {
    let mut changed = false;
    let xu = omp::model::x_unit_of_label(xl);
    let dark = ui.visuals().dark_mode;
    ui.vertical(|ui| {
        ui.horizontal_wrapped(|ui| {
            let k = f.kind_index();
            let cb = egui::ComboBox::from_id_salt(format!("{id}_kind"))
                .selected_text(FnSpec::KINDS[k])
                .show_ui(ui, |ui| {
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
            attach_help(
                cb.response,
                "Function waveform or parameterization type (constant, ramp, sine, step, pulse, polynomial, inline table, or CSV file).",
            );
            if ui.add(egui::Button::new((icons::atom_sized(ic::FOLDER_OPEN, 14.0), "CSV…")).small()).on_hover_text("Import the history from a CSV / TXT / DAT file (columns: x, y, …)").clicked()
                && let Some(p) = rfd::FileDialog::new().add_filter("data", &["csv", "txt", "dat", "tsv"]).pick_file()
            {
                let mut nf = FnSpec::File { path: p.display().to_string(), x_col: 0, y_col: 1, scale: 1.0, pts: vec![] };
                if nf.reload().is_ok() {
                    *f = nf;
                    changed = true;
                }
            }
            if let Some(d) = disp.as_deref_mut()
                && !omp::units::alternatives(yl).is_empty()
            {
                ui.label(RichText::new("unit").weak())
                    .on_hover_text("Display unit for y values (stored internally in SI base units)");
                unit_selector(ui, format!("{id}_yunit"), yl, d);
            }
        });
        let (ya, yb) = disp.as_deref().map(|d| display_affine(yl, d)).unwrap_or((1.0, 0.0));
        let ylab = disp.as_deref().map(|d| shown_unit(yl, d)).unwrap_or_else(|| yl.to_string());
        let ya_yb = (ya, yb);
        let proto = FnSpec::default_of_kind(f.kind_index());
        let mut row = |ui: &mut egui::Ui, label: &str, field: &str, v: &mut f64, y: bool, fx: &mut Option<FnExprs>, help: &str| {
            ui.horizontal_wrapped(|ui| {
                attach_help(ui.label(label), help);
                let key = fx.as_ref().map(|x| x.key(&proto, field));
                let funit = proto.field_unit(field, &xu, yl);
                changed |= fn_field(ui, key, fx, v, y, ya_yb, &funit, help);
            });
        };
        match f {
            FnSpec::Const { v } => row(ui, "value", "v", v, true, fx, "Constant output value across all input values."),
            FnSpec::Ramp { y0, slope } => {
                row(ui, "y0", "y0", y0, true, fx, "Initial output value at x = 0.");
                row(ui, "slope", "slope", slope, false, fx, "Rate of change dy/dx (slope of the linear ramp).");
            }
            FnSpec::Sine { amp, freq, phase, offset } => {
                row(ui, "amplitude", "amp", amp, true, fx, "Peak amplitude A of the sinusoid: offset + A·sin(2π·f·x + φ).");
                row(ui, "frequency [Hz]", "freq", freq, false, fx, "Oscillation frequency f in hertz (cycles per unit x).");
                row(ui, "phase [rad]", "phase", phase, false, fx, "Initial phase angle φ in radians at x = 0.");
                row(ui, "offset", "offset", offset, true, fx, "DC offset (mean value) added to the sinusoid.");
            }
            FnSpec::Step { t0, y0, t1, y1 } => {
                row(ui, "x0", "t0", t0, false, fx, "Input coordinate x0 where the smooth cubic step transition begins.");
                row(ui, "y0", "y0", y0, true, fx, "Output value before x0.");
                row(ui, "x1", "t1", t1, false, fx, "Input coordinate x1 where the smooth cubic step transition completes.");
                row(ui, "y1", "y1", y1, true, fx, "Output value after x1.");
            }
            FnSpec::Pulse { t_on, t_off, value } => {
                row(ui, "on at", "t_on", t_on, false, fx, "Input coordinate where the pulse turns on (switches from 0 to value).");
                row(ui, "off at", "t_off", t_off, false, fx, "Input coordinate where the pulse turns off (returns to 0).");
                row(ui, "value", "value", value, true, fx, "Pulse amplitude while active between 'on at' and 'off at'.");
            }
            FnSpec::Poly { c } => {
                for (i, ci) in c.iter_mut().enumerate() {
                    let h = format!("Polynomial coefficient c{i} multiplying x^{i} in Σ c_k·x^k.");
                    row(ui, &format!("c{i}"), &format!("c{i}"), ci, false, fx, &h);
                }
                ui.horizontal(|ui| {
                    if ui
                        .small_button("+ term")
                        .on_hover_text("Append a higher-degree polynomial term")
                        .clicked()
                    {
                        c.push(0.0);
                        changed = true;
                    }
                    if c.len() > 1
                        && ui
                            .add(egui::Button::new((icons::atom_sized(ic::MINUS, 14.0), "term")).small())
                            .on_hover_text("Remove the highest-degree polynomial term")
                            .clicked()
                    {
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
                let x_cell_help = format!("Independent variable coordinate ({xl}) for this table row.");
                let y_cell_help = format!("Dependent output value ({ylab}) at the corresponding x coordinate.");
                egui::Grid::new(format!("{id}_tab")).spacing([8.0, 4.0]).show(ui, |ui| {
                    ui.label(RichText::new(xl).weak())
                        .on_hover_text(format!("Independent variable ({xl}) column of the lookup table"));
                    ui.label(RichText::new(&ylab).weak())
                        .on_hover_text(format!("Dependent output ({ylab}) column of the lookup table"));
                    ui.end_row();
                    let mut remove = None;
                    for (i, p) in pts.iter_mut().enumerate() {
                        let kx = base.as_ref().map(|b| format!("{b}{i}.x"));
                        let ky = base.as_ref().map(|b| format!("{b}{i}.y"));
                        changed |= fn_field(ui, kx, fx, &mut p[0], false, (1.0, 0.0), &xu, &x_cell_help);
                        changed |= fn_field(ui, ky, fx, &mut p[1], true, ya_yb, yl, &y_cell_help);
                        if ui
                            .small_button("×")
                            .on_hover_text("Delete this table row (at least one row must remain)")
                            .clicked()
                        {
                            remove = Some(i);
                        }
                        ui.end_row();
                    }
                    if let Some(i) = remove
                        && pts.len() > 1
                    {
                        pts.remove(i);
                        if let Some(b) = &base
                            && let Some(x) = fx.as_mut()
                        {
                            shift_table_exprs(x.map, b, i);
                        }
                        changed = true;
                    }
                });
                if ui
                    .small_button("+ row")
                    .on_hover_text("Append a new (x, y) point to the lookup table")
                    .clicked()
                {
                    let last = pts.last().copied().unwrap_or([0.0, 0.0]);
                    pts.push([last[0] + 1.0, last[1]]);
                    changed = true;
                }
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
                ui.horizontal_wrapped(|ui| {
                    reload |= file_pick(
                        ui,
                        path,
                        "data",
                        &["csv", "txt", "dat", "tsv"],
                        "Path to a delimited CSV / TXT / DAT / TSV data file containing (x, y) columns.",
                    );
                    if ui.add(egui::Button::new(icons::atom_sized(ic::RELOAD, 14.0)).small()).on_hover_text("Reload the file").clicked() {
                        reload = true;
                    }
                });
                let header = read_table_header_cached(path, reload);
                ui.horizontal_wrapped(|ui| {
                    for (lab, col, tip) in [
                        ("x", &mut *x_col, "Column in the data file used for the independent variable x."),
                        ("y", &mut *y_col, "Column in the data file used for the dependent output value y."),
                    ] {
                        attach_help(ui.label(lab), tip);
                        let cb = egui::ComboBox::from_id_salt(format!("{id}_{lab}col"))
                            .selected_text(header.get(*col).cloned().unwrap_or_else(|| format!("column {}", *col + 1)))
                            .show_ui(ui, |ui| {
                                for (i, h) in header.iter().enumerate() {
                                    if ui.selectable_label(*col == i, h).clicked() {
                                        *col = i;
                                        reload = true;
                                    }
                                }
                            });
                        attach_help(cb.response, tip);
                    }
                    let scale_tip = "Multiplicative scale factor applied to all y values imported from the file.";
                    attach_help(ui.label("scale"), scale_tip);
                    reload |= attach_help(num_edit_resp(ui, scale), scale_tip).changed();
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
        // Preview plot
        let (x0, x1) = match f {
            FnSpec::Table { pts } | FnSpec::File { pts, .. } if !pts.is_empty() => (pts[0][0], pts[pts.len() - 1][0]),
            _ if xl.starts_with('t') => (0.0, t_end.max(1e-6)),
            _ => (0.0, 1.0),
        };
        let mut x1 = if x1 > x0 { x1 } else { x0 + 1.0 };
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
            ui.label(RichText::new(t).small().weak());
        }
        Plot::new(format!("{id}_prev"))
            .height(if expanded_plot { 180.0 } else { 96.0 })
            .allow_drag(expanded_plot)
            .allow_zoom(expanded_plot)
            .allow_scroll(false)
            .show_axes([true, true])
            .x_axis_label(xl.to_string())
            .show(ui, |pu| pu.line(Line::new(ylab.clone(), pts).color(theme::series_line(0, dark))));
    });
    changed
}

// ---------------------------------------------------------------------------------------------
// Editor context & shared label/info helpers
// ---------------------------------------------------------------------------------------------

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

/// Label with `help` attached directly as a hover tooltip (no trailing inline info icon).
pub fn label_info(ui: &mut egui::Ui, label: &str, help: &str) {
    let dark = ui.visuals().dark_mode;
    attach_help(ui.label(RichText::new(label).color(theme::ink_secondary(dark))), help);
}

/// Legacy compatibility helper; tooltips are now attached directly to labels and controls.
pub fn info(_ui: &mut egui::Ui, _help: &str) {}

// ---------------------------------------------------------------------------------------------
// Structured Magnetic Regions Editor modal (with Raw JSON tab)
// ---------------------------------------------------------------------------------------------

const MAG_MATERIAL_PRESETS: &[&str] = &[
    "Air",
    "Copper",
    "Aluminum",
    "Non-oriented electrical steel (M19-class)",
    "Non-oriented electrical steel (0.35 mm)",
    "MnZn power ferrite",
    "1018 Steel",
    "Fe-49Co-2V alloy",
    "Cast iron",
    "N42 NdFeB",
    "SmCo",
    "Ferrite Y30",
    "Alnico 5",
];

fn mag_regions_template(kind: &str) -> String {
    match kind {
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
    }
}

fn mag_regions_section(ui: &mut egui::Ui, id: u32, comp: &mut Component) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let fallback = match comp.params.get("regions") {
        Some(Value::Text(s)) => s.clone(),
        _ => String::new(),
    };
    let mut buf = comp.mag_regions.clone().unwrap_or(fallback);
    let open_id = egui::Id::unique(("mag_regions_modal_open", id));
    let tab_id = egui::Id::unique(("mag_regions_modal_tab", id));
    let mut modal_open = ui.ctx().data(|d| d.get_temp::<bool>(open_id)).unwrap_or(false);

    let (status_txt, status_col) = if buf.trim().is_empty() {
        ("No inline regions defined".to_string(), ui.visuals().weak_text_color())
    } else {
        match serde_json::from_str::<serde_json::Value>(&buf) {
            Ok(v) => {
                let n = v
                    .as_array()
                    .map(|a| a.len())
                    .or_else(|| v.get("regions").and_then(|r| r.as_array()).map(|a| a.len()))
                    .unwrap_or(0);
                (format!("{n} region(s) defined (valid JSON)"), theme::success(dark))
            }
            Err(_) => ("Invalid regions JSON — click Edit to fix".to_string(), theme::error(dark)),
        }
    };

    egui::CollapsingHeader::new(RichText::new("Inline magnetic regions").strong())
        .id_salt(format!("mag_regs_{id}"))
        .default_open(comp.mag_regions.is_some())
        .show(ui, |ui| {
            ui.label(
                RichText::new("Multi-region shapes & materials (used when no Geometry Asset is bound).").small().weak(),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(&status_txt).small().color(status_col));
            });
            ui.horizontal_wrapped(|ui| {
                if ui
                    .button("Edit regions…")
                    .on_hover_text("Open the Magnetic Regions Editor (structured list + raw JSON)")
                    .clicked()
                {
                    modal_open = true;
                    ui.ctx().data_mut(|d| d.insert_temp(open_id, true));
                }
                if buf.trim().is_empty()
                    && ui
                        .small_button("Load template")
                        .on_hover_text("Populate starter magnetic regions (core, coil, air) for this domain type")
                        .clicked()
                {
                    comp.mag_regions = Some(mag_regions_template(&comp.kind));
                    changed = true;
                }
                if (comp.mag_regions.is_some() || !buf.trim().is_empty())
                    && ui
                        .small_button("Clear")
                        .on_hover_text("Remove all inline magnetic regions from this component")
                        .clicked()
                {
                    comp.mag_regions = None;
                    comp.params.remove("regions");
                    buf.clear();
                    changed = true;
                }
            });
        });

    if modal_open {
        let mut open = true;
        let mut close_clicked = false;
        let mut raw_tab = ui.ctx().data(|d| d.get_temp::<bool>(tab_id)).unwrap_or(false);
        let mut edited = false;

        let win_title = format!("Magnetic regions editor — {}", comp.name);
        detach::styled_window(ui.ctx(), ("mag_regions_win", id), &win_title, [600.0, 520.0], &mut open, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.selectable_value(&mut raw_tab, false, "Structured")
                        .on_hover_text("Edit each magnetic region's name, material, conductivity, and source current in a structured list");
                    ui.selectable_value(&mut raw_tab, true, "Raw JSON")
                        .on_hover_text("Edit the complete inline magnetic regions JSON directly, including primitive shapes and coordinates");
                    ui.separator();
                    if ui
                        .small_button("Load template")
                        .on_hover_text("Replace the current regions with a starter template for this domain type")
                        .clicked()
                    {
                        buf = mag_regions_template(&comp.kind);
                        edited = true;
                    }
                    if !buf.trim().is_empty()
                        && ui
                            .small_button("Format JSON")
                            .on_hover_text("Pretty-print and indent the JSON text")
                            .clicked()
                        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&buf)
                        && let Ok(pretty) = serde_json::to_string_pretty(&v)
                    {
                        buf = pretty;
                        edited = true;
                    }
                    if !buf.trim().is_empty()
                        && ui
                            .small_button("Clear")
                            .on_hover_text("Remove all inline magnetic regions")
                            .clicked()
                    {
                        buf.clear();
                        edited = true;
                    }
                });
                ui.separator();

                if !raw_tab {
                    let parsed = if buf.trim().is_empty() {
                        Ok(serde_json::Value::Array(Vec::new()))
                    } else {
                        serde_json::from_str::<serde_json::Value>(&buf)
                    };
                    match parsed {
                        Ok(mut root) => {
                            let is_wrapped = root.get("regions").and_then(|r| r.as_array()).is_some();
                            let arr_opt = if is_wrapped {
                                root.get_mut("regions").and_then(|r| r.as_array_mut())
                            } else {
                                root.as_array_mut()
                            };
                            if let Some(arr) = arr_opt {
                                let mut remove_idx: Option<usize> = None;
                                let mut struct_changed = false;
                                egui::ScrollArea::vertical().id_salt(("mag_regs_struct_scroll", id)).max_height(380.0).show(ui, |ui| {
                                    if arr.is_empty() {
                                        viewkit::empty_state(
                                            ui,
                                            ic::FILTER,
                                            "No magnetic regions yet",
                                            "Add a region below or load a starter template.",
                                        );
                                    }
                                    for (ri, item) in arr.iter_mut().enumerate() {
                                        let Some(obj) = item.as_object_mut() else { continue };
                                        egui::Frame::group(ui.style())
                                            .fill(theme::panel_alt_fill(dark))
                                            .stroke(egui::Stroke::new(1.0, theme::border_default(dark)))
                                            .corner_radius(theme::r_md())
                                            .inner_margin(egui::Margin::same(8))
                                            .show(ui, |ui| {
                                                let mut name = obj.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                                                let mut mat = obj.get("material").and_then(|v| v.as_str()).unwrap_or("Air").to_string();
                                                let n_feats = obj.get("features").and_then(|v| v.as_array()).map(|a| a.len()).unwrap_or(0);
                                                ui.horizontal_wrapped(|ui| {
                                                    const REG_NAME_HELP: &str = "Unique identifier for this magnetic region (used in mesh labels and field post-processing).";
                                                    const REG_MAT_HELP: &str = "Magnetic material preset (B-H curve, permeability, or permanent-magnet grade) assigned to this region.";
                                                    ui.label(RichText::new(format!("#{}", ri + 1)).strong());
                                                    attach_help(ui.label("Name"), REG_NAME_HELP);
                                                    let te = ui.add(egui::TextEdit::singleline(&mut name).desired_width(110.0));
                                                    if attach_help(te, REG_NAME_HELP).changed() {
                                                        obj.insert("name".into(), serde_json::Value::String(name));
                                                        struct_changed = true;
                                                    }
                                                    attach_help(ui.label("Material"), REG_MAT_HELP);
                                                    let cb = egui::ComboBox::from_id_salt(("mag_reg_mat", id, ri))
                                                        .selected_text(&mat)
                                                        .width(190.0)
                                                        .show_ui(ui, |ui| {
                                                            for preset in MAG_MATERIAL_PRESETS {
                                                                if ui.selectable_label(mat == *preset, *preset).clicked() {
                                                                    mat = (*preset).to_string();
                                                                    obj.insert("material".into(), serde_json::Value::String(mat.clone()));
                                                                    struct_changed = true;
                                                                }
                                                            }
                                                        });
                                                    attach_help(cb.response, REG_MAT_HELP);
                                                    ui.label(RichText::new(format!("{n_feats} shape(s)")).small().weak());
                                                    if icons::tool_button(ui, ic::TRASH, 13.0, "Remove region").clicked() {
                                                        remove_idx = Some(ri);
                                                    }
                                                });
                                                ui.horizontal_wrapped(|ui| {
                                                    const SIGMA_HELP: &str = "Electrical conductivity σ [S/m] for eddy-current and skin-effect modeling (uncheck to inherit from the material preset).";
                                                    const JSRC_HELP: &str = "Imposed out-of-plane source current density J_src [A/m²] applied uniformly across this region (uncheck for zero or coil-driven excitation).";
                                                    const TOT_POT_HELP: &str = "Use total magnetic scalar potential φ (for non-conducting, source-free permeable regions) instead of reduced scalar potential φ_r in 3D magnetics.";
                                                    let mut has_sigma = obj.get("sigma").and_then(|v| v.as_f64()).is_some();
                                                    if attach_help(ui.checkbox(&mut has_sigma, "σ [S/m]"), SIGMA_HELP).changed() {
                                                        if has_sigma {
                                                            obj.insert("sigma".into(), serde_json::json!(0.0));
                                                        } else {
                                                            obj.remove("sigma");
                                                        }
                                                        struct_changed = true;
                                                    }
                                                    if let Some(mut s) = obj.get("sigma").and_then(|v| v.as_f64()) {
                                                        let spd = (s.abs() * 0.01).max(1.0);
                                                        let r = numfield::bounded_sci(ui, &mut s, 0.0, 1e12, spd);
                                                        if attach_help(r, SIGMA_HELP).changed() {
                                                            obj.insert("sigma".into(), serde_json::json!(s));
                                                            struct_changed = true;
                                                        }
                                                    }
                                                    let mut has_j = obj.get("j_src").and_then(|v| v.as_f64()).is_some();
                                                    if attach_help(ui.checkbox(&mut has_j, "J_src [A/m²]"), JSRC_HELP).changed() {
                                                        if has_j {
                                                            obj.insert("j_src".into(), serde_json::json!(0.0));
                                                        } else {
                                                            obj.remove("j_src");
                                                        }
                                                        struct_changed = true;
                                                    }
                                                    if let Some(mut j) = obj.get("j_src").and_then(|v| v.as_f64()) {
                                                        if attach_help(num_edit_resp(ui, &mut j), JSRC_HELP).changed() {
                                                            obj.insert("j_src".into(), serde_json::json!(j));
                                                            struct_changed = true;
                                                        }
                                                    }
                                                    if comp.kind == "mag_domain_3d" {
                                                        let mut tp = obj.get("use_total_potential").and_then(|v| v.as_bool()).unwrap_or(false);
                                                        if attach_help(ui.checkbox(&mut tp, "Total potential"), TOT_POT_HELP).changed() {
                                                            obj.insert("use_total_potential".into(), serde_json::Value::Bool(tp));
                                                            struct_changed = true;
                                                        }
                                                    }
                                                });
                                            });
                                        ui.add_space(4.0);
                                    }
                                });
                                if let Some(ri) = remove_idx {
                                    arr.remove(ri);
                                    struct_changed = true;
                                }
                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui
                                        .button("+ Add region")
                                        .on_hover_text("Append a new magnetic region with a default primitive shape")
                                        .clicked()
                                    {
                                        let next_name = format!("region_{}", arr.len() + 1);
                                        let feat = if comp.kind == "mag_domain_3d" {
                                            serde_json::json!([{ "Box": { "min": [-0.02, -0.02, -0.02], "max": [0.02, 0.02, 0.02] } }])
                                        } else {
                                            serde_json::json!([{ "Rect": { "min": [-0.02, -0.02], "max": [0.02, 0.02] } }])
                                        };
                                        arr.push(serde_json::json!({
                                            "name": next_name,
                                            "material": "Air",
                                            "features": feat
                                        }));
                                        struct_changed = true;
                                    }
                                    ui.label(RichText::new("Edit primitive coordinates/polygons in the Raw JSON tab.").small().weak());
                                });
                                if struct_changed {
                                    if arr.is_empty() {
                                        buf.clear();
                                    } else if let Ok(pretty) = serde_json::to_string_pretty(&root) {
                                        buf = pretty;
                                    }
                                    edited = true;
                                }
                            } else {
                                viewkit::status_banner(ui, viewkit::Severity::Warn, "Top-level JSON must be an array [...] or {\"regions\": [...]}. Switch to Raw JSON to repair.");
                            }
                        }
                        Err(e) => {
                            viewkit::status_banner(ui, viewkit::Severity::Error, &format!("JSON parse error: {e}. Switch to Raw JSON tab to fix."));
                        }
                    }
                } else {
                    if !buf.trim().is_empty() {
                        match serde_json::from_str::<serde_json::Value>(&buf) {
                            Ok(v) => {
                                let n = v.as_array().map(|a| a.len()).or_else(|| v.get("regions").and_then(|r| r.as_array()).map(|a| a.len())).unwrap_or(0);
                                viewkit::status_banner(ui, viewkit::Severity::Success, &format!("Valid JSON ({n} region(s))"));
                            }
                            Err(e) => {
                                viewkit::status_banner(ui, viewkit::Severity::Error, &format!("JSON error: {e}"));
                            }
                        }
                    }
                    egui::ScrollArea::vertical().id_salt(("mag_regs_raw_scroll", id)).max_height(380.0).show(ui, |ui| {
                        let te = ui.add(egui::TextEdit::multiline(&mut buf).code_editor().desired_rows(16).desired_width(f32::INFINITY));
                        if attach_help(
                            te,
                            "JSON array of inline magnetic regions (name, material, optional sigma [S/m], j_src [A/m²], use_total_potential, and geometric features).",
                        )
                        .changed()
                        {
                            edited = true;
                        }
                    });
                }

                ui.add_space(6.0);
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                if ui.add(egui::Button::new(theme::semibold("Done").color(ink)).fill(bg)).clicked() {
                    close_clicked = true;
                }
            });

        ui.ctx().data_mut(|d| d.insert_temp(tab_id, raw_tab));
        if edited {
            if buf.trim().is_empty() {
                comp.mag_regions = None;
                comp.params.remove("regions");
            } else {
                comp.mag_regions = Some(buf);
            }
            changed = true;
        }
        if !open || close_clicked || ui.ctx().input(|i| i.key_pressed(egui::Key::Escape)) {
            ui.ctx().data_mut(|d| d.insert_temp(open_id, false));
        }
    }
    changed
}

// ---------------------------------------------------------------------------------------------
// Unique component rename validation & buffered Name editor
// ---------------------------------------------------------------------------------------------

/// Validation error returned when renaming a component would violate uniqueness or leave it blank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RenameError {
    NotFound,
    Empty,
    Duplicate(String),
}

impl RenameError {
    pub fn message(&self) -> String {
        match self {
            Self::NotFound => "Component not found.".to_string(),
            Self::Empty => "Component name cannot be empty.".to_string(),
            Self::Duplicate(name) => format!("Name '{name}' is already used by another component."),
        }
    }
}

/// Validates `raw_name` for component `id` without mutating `project`.
/// Returns the trimmed canonical name when it is non-empty and unique among all other components.
pub fn validate_component_name(project: &Project, id: u32, raw_name: &str) -> Result<String, RenameError> {
    if project.comp(id).is_none() {
        return Err(RenameError::NotFound);
    }
    let trimmed = raw_name.trim();
    if trimmed.is_empty() {
        return Err(RenameError::Empty);
    }
    if project.components.iter().any(|c| c.id != id && c.name == trimmed) {
        return Err(RenameError::Duplicate(trimmed.to_string()));
    }
    Ok(trimmed.to_string())
}

/// Renames component `id` to the trimmed `raw_name`, rejecting empty or duplicate names.
/// Delegates to [`Project::rename`] when the name actually changes.
pub fn rename_component_unique(project: &mut Project, id: u32, raw_name: &str) -> Result<String, RenameError> {
    let valid = validate_component_name(project, id, raw_name)?;
    if project.comp(id).is_some_and(|c| c.name != valid) {
        project.rename(id, &valid);
    }
    Ok(valid)
}

/// Editable Name row shared by `component_editor` and `instance_editor`.
/// Buffers keystrokes while focused so intermediate typing (e.g. typing a prefix that matches
/// another component) is not blocked, shows live duplicate/empty feedback, and commits via
/// [`rename_component_unique`] on Enter or focus loss.
fn component_name_edit(
    ui: &mut egui::Ui,
    project: &mut Project,
    id: u32,
    comp: &mut Component,
    help: &str,
    dark: bool,
) -> bool {
    let draft_id = egui::Id::unique(("comp_name_draft", id));
    let notice_id = egui::Id::unique(("comp_name_reject", id));
    let mut draft: String = ui.data(|d| d.get_temp::<String>(draft_id)).unwrap_or_else(|| comp.name.clone());
    let mut changed = false;
    let te = ui
        .horizontal(|ui| {
            label_info(ui, "Name", help);
            let nw = (ui.available_width() - 8.0).clamp(100.0, 220.0);
            let te = ui.add(egui::TextEdit::singleline(&mut draft).desired_width(nw));
            attach_help(te, help)
        })
        .inner;

    let pressed_esc = (te.has_focus() || te.lost_focus()) && ui.input(|i| i.key_pressed(egui::Key::Escape));

    if pressed_esc {
        ui.data_mut(|d| {
            d.remove::<String>(draft_id);
            d.remove::<(Instant, String)>(notice_id);
        });
        if te.has_focus() {
            te.surrender_focus();
        }
    } else if te.lost_focus() {
        match rename_component_unique(project, id, &draft) {
            Ok(valid) => {
                if comp.name != valid {
                    if let Some(updated) = project.comp(id) {
                        *comp = updated.clone();
                    } else {
                        comp.name = valid;
                    }
                    changed = true;
                }
                ui.data_mut(|d| {
                    d.remove::<String>(draft_id);
                    d.remove::<(Instant, String)>(notice_id);
                });
            }
            Err(err) => {
                let msg = err.message();
                ui.data_mut(|d| {
                    d.remove::<String>(draft_id);
                    d.insert_temp(notice_id, (Instant::now(), msg));
                });
            }
        }
    } else if te.has_focus() {
        if te.changed() {
            ui.data_mut(|d| d.remove::<(Instant, String)>(notice_id));
        }
        ui.data_mut(|d| d.insert_temp(draft_id, draft.clone()));
    } else {
        ui.data_mut(|d| d.remove::<String>(draft_id));
    }

    let live_err = te.has_focus().then(|| validate_component_name(project, id, &draft).err()).flatten();
    if let Some(err) = live_err {
        let col = theme::error(dark);
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, ic::ERROR, 13.0, col);
            ui.colored_label(col, RichText::new(err.message()).small());
        });
    } else if let Some((ts, msg)) = ui.data(|d| d.get_temp::<(Instant, String)>(notice_id)) {
        if ts.elapsed() < Duration::from_secs(4) {
            let col = theme::error(dark);
            ui.horizontal_wrapped(|ui| {
                icons::show(ui, ic::ERROR, 13.0, col);
                ui.colored_label(col, RichText::new(msg).small());
            });
        } else {
            ui.data_mut(|d| d.remove::<(Instant, String)>(notice_id));
        }
    }
    changed
}

// ---------------------------------------------------------------------------------------------
// Component editor (narrow inspector UX + collapsible secondary groups + rich search)
// ---------------------------------------------------------------------------------------------

fn is_primary_group(idx: usize, group: &str) -> bool {
    idx == 0
        || matches!(
            group,
            "Main" | "Geometry" | "Material" | "General" | "Electrical" | "Mechanical" | "Thermal" | "Dimensions"
        )
}

/// Attribute editor of a component. Returns true when the project changed.
pub fn component_editor(ui: &mut egui::Ui, project: &mut Project, id: u32, ctx: &mut EditorCtx) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let t_end = project.study.t_end;
    let mut new_params: Vec<NewParam> = vec![];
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
        icons::show(ui, icons::kind(def.kind), 26.0, Color32::from_rgb(c[0], c[1], c[2]));
        ui.vertical(|ui| {
            ui.label(RichText::new(format!("{} · {}", def.cat.name(), def.physics_ref())).small().weak());
        });
    });
    const NAME_HELP: &str = "Display name of this component on the model map, in result channels, and in expressions.";
    changed |= component_name_edit(ui, project, id, &mut comp, NAME_HELP, dark);
    if !def.description.is_empty() {
        egui::CollapsingHeader::new(RichText::new("Description").small().weak())
            .id_salt(format!("desc_{id}"))
            .default_open(false)
            .show(ui, |ui| {
                ui.label(RichText::new(def.description).small());
            });
    }
    for i in ctx.issues.iter().filter(|i| i.comp == Some(id)) {
        let col = if i.error { theme::error(dark) } else { theme::warn(dark) };
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, if i.error { ic::ERROR } else { ic::WARNING }, 14.0, col);
            ui.colored_label(col, &i.msg);
        });
    }
    ui.separator();
    let interfaces = library::interfaces_of(&comp);
    if !interfaces.is_empty() {
        ui.label(
            RichText::new(format!(
                "Interfaces: {}",
                interfaces
                    .iter()
                    .map(|p| format!("{} ({}{})", p.name, p.domain.name(), if p.owner { ", owner" } else { "" }))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
            .small()
            .weak(),
        );
    }
    for (_, what, pos) in ctx.resolved.iter().filter(|r| r.0 == id) {
        ui.label(
            RichText::new(format!("↳ {what}: ({:.4}, {:.4}, {:.4}) m", pos[0], pos[1], pos[2]))
                .small()
                .color(theme::info(dark)),
        );
    }

    let search_id = egui::Id::unique(("comp_props_search", id));
    let mut search: String = ui.data(|d| d.get_temp(search_id)).unwrap_or_default();
    let last_q_id = egui::Id::unique(("comp_props_search_last", id));
    let prev_q: Option<String> = ui.data(|d| d.get_temp(last_q_id));
    let all_open_id = egui::Id::unique(("comp_props_all_open", id));
    let mut force_open_once: Option<bool> = None;

    let has_any_inputs = !def.params.is_empty()
        || geom_binding_spec(&comp).is_some()
        || comp.geom.is_some()
        || is_material_accepting_kind(&comp.kind);
    if has_any_inputs {
        ui.horizontal(|ui| {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let all_expanded = ui.data(|d| d.get_temp::<bool>(all_open_id)).unwrap_or(false);
                let btn_lbl = if all_expanded { "Collapse" } else { "Expand" };
                let tip = if all_expanded { "Collapse all parameter groups" } else { "Expand all parameter groups" };
                if ui.small_button(btn_lbl).on_hover_text(tip).clicked() {
                    let next = !all_expanded;
                    ui.data_mut(|d| d.insert_temp(all_open_id, next));
                    force_open_once = Some(next);
                }
                let sw = ui.available_width().max(80.0);
                ui.allocate_ui(egui::vec2(sw, 22.0), |ui| {
                    viewkit::search_box(ui, search_id.with("box"), &mut search, "Search inputs, units, help…", None);
                });
            });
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
    if q.is_empty() || "spice model datasheet import semiconductor".contains(&q) {
        changed |= semiconductor_import_section(ui, id, &mut comp);
    }
    let hide_mag_regions = matches!(comp.kind.as_str(), "mag_domain_2d" | "mag_domain_axi" | "mag_domain_3d");
    for (g_idx, group) in def.groups().into_iter().enumerate() {
        let is_geom_group = group == "Geometry";
        let group_lc = group.to_lowercase();
        let visible: Vec<&library::ParamDef> = def
            .params
            .iter()
            .filter(|p| {
                if p.group != group
                    || (hide_mag_regions && p.key == "regions")
                    || !p.visible_in_cases(&comp, Some(project.study.kind), Some(&project.cases))
                {
                    return false;
                }
                if q.is_empty() {
                    return true;
                }
                if p.label.to_lowercase().contains(&q)
                    || p.key.to_lowercase().contains(&q)
                    || group_lc.contains(&q)
                    || param_unit_str(&p.kind).to_lowercase().contains(&q)
                {
                    return true;
                }
                omp::docs::param_help(def.kind, p.key).to_lowercase().contains(&q)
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
        let n_modified =
            visible.iter().filter(|p| comp.params.get(p.key).is_some_and(|v| is_value_modified(v, &p.default))).count();
        let default_open = is_primary_group(g_idx, group) || n_modified > 0 || !q.is_empty();
        let open_override = force_open_once.or_else(|| auto_expand.then_some(true));
        let hdr_text = if n_modified > 0 && !default_open {
            format!("{group} ({n_modified} modified)")
        } else {
            group.to_string()
        };

        egui::CollapsingHeader::new(theme::semibold(hdr_text).size(12.5))
            .id_salt(format!("grp_{id}_{group}"))
            .default_open(default_open)
            .open(open_override)
            .show(ui, |ui| {
                if had_rows {
                    for p in visible {
                        let mut val = comp.params.get(p.key).cloned().unwrap_or_else(|| p.default.clone());
                        let is_mod = is_value_modified(&val, &p.default);
                        let is_expr = matches!(val, Value::Param(_));
                        let help = omp::docs::param_help(def.kind, p.key);
                        let lbl_tip = if help.is_empty() {
                            p.label.to_string()
                        } else {
                            format!("{}\n\n{help}", p.label)
                        };
                        let eval_info = match (&p.kind, &val) {
                            (ParamKind::Num(u), Value::Param(expr_text)) => {
                                expr_eval_summary(&ex, expr_text, u, false, dark)
                            }
                            (ParamKind::Vec3(u), Value::Param(expr_text)) => {
                                expr_eval_summary(&ex, expr_text, u, true, dark)
                            }
                            (ParamKind::Func(_, u), Value::Param(expr_text)) => {
                                expr_eval_summary(&ex, expr_text, u, false, dark)
                            }
                            _ => None,
                        };
                        let wired_iface =
                            wired_override_ifaces(&comp.kind, p.key).iter().copied().find(|&iface| {
                                project.connections.iter().any(|c| {
                                    (c.a.comp == id && c.a.interface == iface)
                                        || (c.b.comp == id && c.b.interface == iface)
                                })
                            });
                        let mut disp = comp.units.get(p.key).cloned().unwrap_or_default();
                        let disp_before = disp.clone();
                        let auto_hint = auto_hint::resolve(project, &comp, p, &val, &ex, ctx.resolved, &disp);
                        let is_script = matches!(p.kind, ParamKind::Text)
                            && omp::scripts::script_field_lang(&comp.kind, p.key, Some(&comp)).is_some();
                        let is_stacked =
                            tables_window::is_stacked_table_field(&comp.kind, p.key, &p.kind) || is_script;
                        let eval_ok = eval_info.as_ref().and_then(|(s, _, ok)| ok.then_some(s.as_str()));

                        let res = viewkit::field_row(
                            ui,
                            viewkit::FieldRowOpts {
                                label: p.label,
                                tooltip: Some(&lbl_tip),
                                modified: is_mod,
                                is_expr,
                                eval_preview: eval_ok,
                            },
                            |ui| {
                                ui.add_enabled_ui(wired_iface.is_none(), |ui| {
                                    let field_id = format!("{id}_{}", p.key);
                                    if is_stacked || auto_hint.is_some() {
                                        ui.vertical(|ui| {
                                            let ed = if is_script {
                                                let mut no_fn_exprs = std::collections::BTreeMap::new();
                                                code_editor::script_field(
                                                    ui,
                                                    &field_id,
                                                    project,
                                                    &comp.kind,
                                                    &comp,
                                                    p.key,
                                                    &mut val,
                                                    |ui, val| {
                                                        value_edit(
                                                            ui,
                                                            &field_id,
                                                            &p.kind,
                                                            val,
                                                            &mut new_params,
                                                            t_end,
                                                            p.key,
                                                            &mut disp,
                                                            &ex,
                                                            &mut no_fn_exprs,
                                                            &p.default,
                                                            &help,
                                                        )
                                                    },
                                                )
                                            } else if is_stacked {
                                                tables_window::table_field(
                                                    ui,
                                                    &field_id,
                                                    project,
                                                    &comp.kind,
                                                    p.key,
                                                    &p.kind,
                                                    &mut val,
                                                    &mut comp.table_links,
                                                    |ui, val| {
                                                        value_edit(
                                                            ui,
                                                            &field_id,
                                                            &p.kind,
                                                            val,
                                                            &mut new_params,
                                                            t_end,
                                                            p.key,
                                                            &mut disp,
                                                            &ex,
                                                            &mut comp.fn_exprs,
                                                            &p.default,
                                                            &help,
                                                        )
                                                    },
                                                )
                                            } else {
                                                ui.horizontal(|ui| {
                                                    tables_window::table_field(
                                                        ui,
                                                        &field_id,
                                                        project,
                                                        &comp.kind,
                                                        p.key,
                                                        &p.kind,
                                                        &mut val,
                                                        &mut comp.table_links,
                                                        |ui, val| {
                                                            value_edit(
                                                                ui,
                                                                &field_id,
                                                                &p.kind,
                                                                val,
                                                                &mut new_params,
                                                                t_end,
                                                                p.key,
                                                                &mut disp,
                                                                &ex,
                                                                &mut comp.fn_exprs,
                                                                &p.default,
                                                                &help,
                                                            )
                                                        },
                                                    )
                                                })
                                                .inner
                                            };
                                            if let Some((short, detail)) = &auto_hint {
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(format!("→ {short}"))
                                                            .small()
                                                            .monospace()
                                                            .color(theme::info(dark)),
                                                    )
                                                    .wrap(),
                                                )
                                                .on_hover_text(detail);
                                            }
                                            ed
                                        })
                                        .inner
                                    } else {
                                        ui.horizontal(|ui| {
                                            tables_window::table_field(
                                                ui,
                                                &field_id,
                                                project,
                                                &comp.kind,
                                                p.key,
                                                &p.kind,
                                                &mut val,
                                                &mut comp.table_links,
                                                |ui, val| {
                                                    value_edit(
                                                        ui,
                                                        &field_id,
                                                        &p.kind,
                                                        val,
                                                        &mut new_params,
                                                        t_end,
                                                        p.key,
                                                        &mut disp,
                                                        &ex,
                                                        &mut comp.fn_exprs,
                                                        &p.default,
                                                        &help,
                                                    )
                                                },
                                            )
                                        })
                                        .inner
                                    }
                                })
                            },
                            None,
                        );
                        if let Some((msg, col, false)) = &eval_info {
                            ui.horizontal(|ui| {
                                ui.add_space(124.0);
                                ui.add(egui::Label::new(RichText::new(msg).small().color(*col)).wrap());
                            });
                        }
                        let edited = res.inner;
                        if let Some(iface) = wired_iface {
                            let tip = if help.is_empty() {
                                format!("Ignored: the '{iface}' interface is wired.")
                            } else {
                                format!("Ignored: the '{iface}' interface is wired.\n\n{help}")
                            };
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
                        ui.add_space(2.0);
                    }
                }
                if is_geom_group {
                    let cfd_body_wired = (comp.kind == "cfd_body" || comp.kind == "sph_body")
                        && str_param(&comp, "source") == "Wired body";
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
        changed |= mag_regions_section(ui, id, &mut comp);
    }
    if !q.is_empty() && !any_input_shown {
        ui.label(RichText::new(format!("No inputs match \"{}\".", search.trim())).small().weak());
    }
    if !project.nav.is_empty() {
        changed |= exposure_section(ui, project, id);
    }
    ui.add_space(6.0);
    egui::CollapsingHeader::new(RichText::new("Map appearance").strong()).id_salt(format!("look_{id}")).default_open(false).show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            if ui.button("Set image…").on_hover_text("PNG or JPEG shown in the component box (embedded in the model)").clicked()
                && let Some(path) = rfd::FileDialog::new().add_filter("Image", &["png", "jpg", "jpeg"]).pick_file()
                && let Ok(bytes) = std::fs::read(&path)
                && image::load_from_memory(&bytes).is_ok()
            {
                comp.image = Some(omp::model::base64_encode(&bytes));
                changed = true;
            }
            if comp.image.is_some()
                && ui
                    .button("Remove image")
                    .on_hover_text("Remove the custom image and restore the default component icon on the model map")
                    .clicked()
            {
                comp.image = None;
                changed = true;
            }
        });
        let mut sz = comp.size.unwrap_or([canvas::BOX_W, canvas::BOX_H]);
        ui.horizontal_wrapped(|ui| {
            label_info(
                ui,
                "Box size",
                "Width and height of this component's box on the model map (pixels; visual layout only).",
            );
            let a = attach_help(
                numfield::bounded_drag(ui, &mut sz[0], 36.0, 600.0, |dv| dv.prefix("w ")),
                "Component box width on the model map (pixels; visual layout only).",
            );
            let b = attach_help(
                numfield::bounded_drag(ui, &mut sz[1], 30.0, 600.0, |dv| dv.prefix("h ")),
                "Component box height on the model map (pixels; visual layout only).",
            );
            if a.changed() || b.changed() {
                comp.size = Some(sz);
                changed = true;
            }
            if comp.size.is_some()
                && ui
                    .small_button("reset")
                    .on_hover_text("Reset the component box to its default size on the model map")
                    .clicked()
            {
                comp.size = None;
                changed = true;
            }
        });
        ui.label(RichText::new("Drag the bottom-right corner of the box on the map to resize it; drag an interface onto any side of its box to move it.").small().weak());
    });
    ui.add_space(6.0);
    const NOTES_HELP: &str =
        "Free-form engineering notes saved with this component (documentation only; does not affect the physics).";
    label_info(ui, "Notes", NOTES_HELP);
    let note_te = ui.add(egui::TextEdit::multiline(&mut comp.note).desired_rows(2).desired_width(f32::INFINITY));
    changed |= attach_help(note_te, NOTES_HELP).changed();
    if changed {
        *project.comp_mut(id).unwrap() = comp;
        omp::geom::sync::sync_geometries(project);
        omp::geom::sync::prune_dangling_geom_connections(project);
        let interfaces: Vec<String> = project.interfaces(id).into_iter().map(|p| p.name).collect();
        project.connections.retain(|c| {
            !((c.a.comp == id && !interfaces.contains(&c.a.interface))
                || (c.b.comp == id && !interfaces.contains(&c.b.interface)))
        });
    }
    apply_new_params(project, new_params);
    changed
}

fn is_material_accepting_kind(kind: &str) -> bool {
    materials_editor::accepts_material(kind)
}

fn material_preset_section(ui: &mut egui::Ui, id: u32, project: &Project, comp: &mut Component) -> bool {
    if !is_material_accepting_kind(&comp.kind) {
        return false;
    }
    materials_editor::material_field(ui, id, project, comp)
}

// ---------------------------------------------------------------------------------------------
// Semiconductor Device Importer modal
// ---------------------------------------------------------------------------------------------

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
        ImportedDevice::LogicMos { spec, .. } => {
            if spec.is_pmos {
                "PMOS"
            } else {
                "NMOS"
            }
        }
        ImportedDevice::Bjt { spec, .. } => {
            if spec.is_pnp {
                "PNP BJT"
            } else {
                "NPN BJT"
            }
        }
    }
}

fn apply_imported_device(
    comp: &mut Component,
    imported: omp::circuit::devices::ImportedDevice,
) -> Result<String, String> {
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
    let apply_power_losses_and_thermal =
        |comp: &mut Component, spec: &omp::circuit::devices::SwitchSpec, is_diode: bool| {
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
        (k, other) => {
            Err(format!("device JSON is a {}, incompatible with component kind '{k}'", imported_kind_label(&other)))
        }
    }
}

/// Compact semiconductor import trigger in Properties opening a dedicated Semiconductor Device Importer modal.
fn semiconductor_import_section(ui: &mut egui::Ui, id: u32, comp: &mut Component) -> bool {
    if !is_semiconductor_kind(&comp.kind) {
        return false;
    }
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let msg_id = egui::Id::unique(("semi_device_import_msg", id));
    let open_id = egui::Id::unique(("semi_importer_modal_open", id));
    let mut modal_open = ui.ctx().data(|d| d.get_temp::<bool>(open_id)).unwrap_or(false);
    let tdb_flag = tdb_cli_kind_flag(&comp.kind);
    let tdb_cmd = format!("python3 scripts/import_tdb.py <tdb_export.json> --kind {tdb_flag} -o device_omp.json");

    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Import device…")
            .on_hover_text("Open the Semiconductor Device Importer (omp-device/v1 JSON & Transistor DB instructions)")
            .clicked()
        {
            modal_open = true;
            ui.ctx().data_mut(|d| d.insert_temp(open_id, true));
        }
        if let Some((ok, text)) = ui.ctx().data(|d| d.get_temp::<(bool, String)>(msg_id)) {
            let col = if ok { theme::success(dark) } else { theme::error(dark) };
            icons::show(ui, if ok { ic::CHECK } else { ic::ERROR }, 13.0, col);
            ui.label(RichText::new(&text).small().color(col));
        }
    });

    if modal_open {
        let mut open = true;
        let mut close_clicked = false;
        let win_title = format!("Semiconductor device importer — {}", comp.name);
        detach::styled_window(ui.ctx(), ("semi_importer_win", id), &win_title, [500.0, 380.0], &mut open, |ui| {
                ui.label("Load an omp-device/v1 JSON file (conduction curves, switching losses, Foster thermal network, or compact transistor parameters) and apply it to this component.");
                ui.add_space(6.0);
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                if ui
                    .add(egui::Button::new(theme::semibold("Browse omp-device/v1 JSON…").color(ink)).fill(bg))
                    .on_hover_text("Select an omp-device/v1 JSON file to load device parameters into this component")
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

                if let Some((ok, text)) = ui.ctx().data(|d| d.get_temp::<(bool, String)>(msg_id)) {
                    ui.add_space(6.0);
                    viewkit::status_banner(
                        ui,
                        if ok { viewkit::Severity::Success } else { viewkit::Severity::Error },
                        &text,
                    );
                }

                ui.add_space(8.0);
                egui::Frame::group(ui.style())
                    .fill(theme::panel_alt_fill(dark))
                    .stroke(egui::Stroke::new(1.0, theme::border_default(dark)))
                    .corner_radius(theme::r_md())
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        ui.label(RichText::new("Converting transistor database (upb-lea/transistordatabase) exports").strong());
                        ui.label(
                            RichText::new("Convert a locally exported transistordatabase JSON file to omp-device/v1 using the standalone Python script, then import the resulting file above:")
                                .small()
                                .weak(),
                        );
                        ui.add_space(4.0);
                        ui.label(RichText::new(&tdb_cmd).small().monospace().color(theme::info(dark)));
                        ui.add_space(4.0);
                        if ui
                            .small_button("Copy command")
                            .on_hover_text("Copy the transistordatabase conversion command to the clipboard")
                            .clicked()
                        {
                            ui.ctx().copy_text(tdb_cmd.clone());
                            ui.ctx().data_mut(|d| d.insert_temp(msg_id, (true, "Copied scripts/import_tdb.py command to clipboard.".to_string())));
                        }
                    });

                ui.add_space(8.0);
                if ui.button("Close").clicked() {
                    close_clicked = true;
                }
            });

        if !open || close_clicked || ui.ctx().input(|i| i.key_pressed(egui::Key::Escape)) {
            ui.ctx().data_mut(|d| d.insert_temp(open_id, false));
        }
    }
    ui.add_space(4.0);
    changed
}

// ---------------------------------------------------------------------------------------------
// Wired overrides & geometry binding
// ---------------------------------------------------------------------------------------------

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
                hint: is_disk
                    .then_some("Visual preview only in Actuator disk mode; physics uses blade parameters above."),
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
        "ac_obstacle" | "ac_block" => {
            GeomBindingSpec { dims: &[GeomDim::D3, GeomDim::D2], optional: false, show_profile: false, hint: None }
        }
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
        "cfd_inlet" => {
            GeomBindingSpec { dims: &[GeomDim::D2, GeomDim::D1], optional: true, show_profile: false, hint: None }
        }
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
        _ if comp.geom.is_some() => GeomBindingSpec {
            dims: &[GeomDim::D3, GeomDim::D2, GeomDim::D1],
            optional: true,
            show_profile: false,
            hint: None,
        },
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
    sim.geom = next_asset.map(|aid| GeomRef { asset_id: aid, region: None, profile: None, interfaces: Vec::new() });
    if let Some(ref mut gr) = sim.geom
        && let Some(asset) = project.geometry(gr.asset_id)
    {
        omp::geom::sync::sync_geom_ref(asset, &sim.kind, &sim.params, gr);
    }
    let next_ifaces: std::collections::HashSet<String> =
        library::interfaces_of(&sim).into_iter().map(|i| i.name).collect();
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
    comp.geom = next_asset.map(|aid| GeomRef { asset_id: aid, region: None, profile: None, interfaces: Vec::new() });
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
        ui.label(
            RichText::new(format!("Using geometry from wired part(s): {}", wired_names.join(", ")))
                .small()
                .color(theme::info(dark)),
        );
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
    let asset_name =
        project.geometry(gr.asset_id).map(|a| a.name.clone()).unwrap_or_else(|| format!("#{}", gr.asset_id));
    ui.horizontal_wrapped(|ui| {
        let col = theme::warn(dark);
        icons::show(ui, ic::WARNING, 13.0, col);
        ui.label(RichText::new(format!("Bound asset '{asset_name}' is ignored in this mode.")).small().color(col));
        if ui
            .small_button("Unbind")
            .on_hover_text("Remove the unused Geometry Asset binding from this component")
            .clicked()
        {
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
        const ASSET_HELP: &str =
            "Geometry asset bound to this component (defines CAD shape, regions, interfaces, and mesh).";
        label_info(ui, "Asset", ASSET_HELP);
        let cw = (ui.available_width() - 8.0).clamp(110.0, 200.0);
        let cb = egui::ComboBox::from_id_salt(format!("geom_asset_{id}")).selected_text(&cur_label).width(cw).show_ui(
            ui,
            |ui| {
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
            },
        );
        attach_help(cb.response, ASSET_HELP);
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
            comp.geom = Some(GeomRef { asset_id: aid, region: None, profile: prof, interfaces: Vec::new() });
            *ctx.open_geom_editor = Some(aid);
            changed = true;
        }
        if let Some(ref gr) = comp.geom
            && ui
                .add(icons::button(ic::EDIT, "Edit geometry…"))
                .on_hover_text("Open the Geometry Editor focused on this asset")
                .clicked()
        {
            *ctx.open_geom_editor = Some(gr.asset_id);
        }
        if spec.optional
            && comp.geom.is_some()
            && ui.button("Unbind").on_hover_text("Detach the bound Geometry Asset from this component").clicked()
        {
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
                const REGION_HELP: &str = "Select a specific named region of the bound Geometry Asset, or '(all regions)' to use the entire asset.";
                label_info(ui, "Region", REGION_HELP);
                let cur_r = gr.region.clone().unwrap_or_else(|| "(all regions)".into());
                let cb = egui::ComboBox::from_id_salt(format!("geom_reg_{id}")).selected_text(cur_r).show_ui(ui, |ui| {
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
                attach_help(cb.response, REGION_HELP);
            });
        }

        let open_profiles: Vec<String> = asset
            .features
            .iter()
            .filter(|f| {
                f.enabled
                    && matches!(&f.shape, GeomOp::Sketch { closed: false, .. } | GeomOp::Polyline { closed: false, .. })
            })
            .map(|f| f.name.clone())
            .collect();
        if spec.show_profile || gr.profile.is_some() || (!open_profiles.is_empty() && asset.dim == GeomDim::D2) {
            ui.horizontal(|ui| {
                const PROFILE_HELP: &str = "Open 2D curve or profile feature in the bound Geometry Asset used as the contour (or '(auto)' to detect automatically).";
                label_info(ui, "Profile", PROFILE_HELP);
                let cur_p = gr.profile.clone().unwrap_or_else(|| "(auto)".into());
                let cb = egui::ComboBox::from_id_salt(format!("geom_prof_{id}")).selected_text(cur_p).show_ui(ui, |ui| {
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
                attach_help(cb.response, PROFILE_HELP);
            });
        }

        let mesh_txt = match &asset.mesh_spec {
            Some(ms) if ms.enabled => {
                format!("Meshed ({}, h={} m)", elem_shape_label(ms.shape), omp::model::fmt_num(ms.size))
            }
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
        let closed = detach::styled_modal(
            ui.ctx(),
            ("props_geom_rebind_modal", id),
            "Confirm geometry change",
            420.0,
            |ui| {
                let dark = ui.visuals().dark_mode;
                ui.label(format!(
                    "Changing geometry on '{}' to {} will remove {} connected wire(s) whose interfaces no longer exist. Continue?",
                    comp.name, pending.label, pending.dropped
                ));
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    let bg = theme::solid_accent_bg(dark);
                    let ink = theme::on_solid(bg);
                    if ui.add(egui::Button::new(theme::semibold("Continue").color(ink)).fill(bg)).clicked() {
                        apply_geom_rebind(comp, pending.next_asset, changed);
                        clear_pending = true;
                    }
                    if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        clear_pending = true;
                    }
                });
            },
        );
        if closed || clear_pending {
            ui.ctx().data_mut(|d| d.remove::<PendingGeomRebind>(confirm_id));
        }
    }
}

fn component_geometry_section(
    ui: &mut egui::Ui,
    project: &mut Project,
    comp: &mut Component,
    ctx: &mut EditorCtx,
) -> bool {
    let spec = geom_binding_spec(comp);
    if spec.is_none() && comp.geom.is_none() {
        return false;
    }
    let mut changed = false;
    let id = comp.id;
    let confirm_id = egui::Id::unique(("props_geom_rebind", id));

    egui::CollapsingHeader::new(RichText::new("Geometry").strong())
        .id_salt(format!("geo_{id}"))
        .default_open(true)
        .show(ui, |ui| {
            if let Some(ref spec) = spec {
                changed |= component_geometry_controls(ui, project, comp, spec, ctx, confirm_id);
            } else {
                changed |= stale_geometry_notice(ui, project, comp, confirm_id);
            }
        });

    pending_geom_rebind_modal(ui, comp, confirm_id, &mut changed);

    changed
}

// ---------------------------------------------------------------------------------------------
// Subassemblies (instance editor, Exposure & Interface Manager modal, definition editor)
// ---------------------------------------------------------------------------------------------

fn commit_text(
    ui: &mut egui::Ui,
    key: impl std::hash::Hash + std::fmt::Debug,
    current: &str,
    width: f32,
    help: &str,
) -> Option<String> {
    let id = egui::Id::unique(("commit_text", key));
    let mut buf: String = ui.data_mut(|d| d.get_temp::<String>(id)).unwrap_or_else(|| current.to_string());
    let r = attach_help(ui.add(egui::TextEdit::singleline(&mut buf).desired_width(width)), help);
    if r.lost_focus() {
        ui.data_mut(|d| d.remove::<String>(id));
        return (buf != current).then_some(buf);
    }
    ui.data_mut(|d| d.insert_temp(id, buf));
    None
}

fn instance_editor(ui: &mut egui::Ui, project: &mut Project, id: u32, ctx: &mut EditorCtx) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let t_end = project.study.t_end;
    let cases = project.cases.clone();
    let ex = ExprCtx::new(&cases);
    let Some(mut comp) = project.comp(id).cloned() else { return false };
    let Some(def_name) = comp.sub.as_ref().map(|s| s.def.clone()) else { return false };
    let Some((description, n_comp, n_conn, ports, params, default_fidelity, variant_names)) =
        omp::subassembly::def(project, &def_name).map(|d| {
            let params: Vec<(omp::subassembly::SubParam, Option<&'static ParamKind>)> = d
                .params
                .iter()
                .map(|sp| (sp.clone(), omp::subassembly::param_kind(project, &def_name, &sp.name)))
                .collect();
            let variant_names: Vec<String> = d.variants.keys().cloned().collect();
            (
                d.description.clone(),
                d.components.len(),
                d.connections.len(),
                d.ports.clone(),
                params,
                d.default_fidelity.clone(),
                variant_names,
            )
        })
    else {
        ui.colored_label(theme::error(dark), format!("the subassembly '{def_name}' does not exist in this model"));
        return false;
    };
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Subassembly").strong().color(theme::subassembly(dark)));
        ui.label(
            RichText::new(format!("· instance of '{def_name}' · {n_comp} components, {n_conn} connections inside"))
                .small()
                .weak(),
        );
    });
    const SUB_NAME_HELP: &str = "Display name of this subassembly instance on the model map and in result channels.";
    changed |= component_name_edit(ui, project, id, &mut comp, SUB_NAME_HELP, dark);
    if !description.is_empty() {
        egui::CollapsingHeader::new(RichText::new("Description").small().weak())
            .id_salt(format!("sub_desc_{id}"))
            .default_open(false)
            .show(ui, |ui| {
                ui.label(RichText::new(description).small());
            });
    }
    for i in ctx.issues.iter().filter(|i| i.comp == Some(id)) {
        let col = if i.error { theme::error(dark) } else { theme::warn(dark) };
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, if i.error { ic::ERROR } else { ic::WARNING }, 14.0, col);
            ui.colored_label(col, &i.msg);
        });
    }
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("Edit inside")
            .on_hover_text(
                "Open the subassembly on the model map (double-click the block). Changes apply to every instance.",
            )
            .clicked()
        {
            *ctx.sub_action = Some((id, SubAct::Enter));
        }
        if ui
            .button("Explode")
            .on_hover_text("Replace the block by its components (parameter values applied)")
            .clicked()
        {
            *ctx.sub_action = Some((id, SubAct::Explode));
        }
        if ui
            .button("Save to library")
            .on_hover_text("Store the subassembly in your library to insert it into other models")
            .clicked()
        {
            *ctx.sub_action = Some((id, SubAct::SaveLibrary));
        }
        if ui
            .button("Save to file…")
            .on_hover_text("Export this subassembly definition to a standalone file for sharing or reuse")
            .clicked()
        {
            *ctx.sub_action = Some((id, SubAct::SaveFile));
        }
    });
    ui.separator();
    if !variant_names.is_empty() {
        egui::Grid::new(format!("sub_fid_{id}")).num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            const FIDELITY_HELP: &str = "Swappable-fidelity implementation for this subassembly instance (stored in params[\"fidelity\"]). Choose a named variant, 'default', or bind to a Case Setup choice parameter [name].";
            label_info(ui, "Fidelity variant", FIDELITY_HELP);
            let cur_val = comp.params.get("fidelity").cloned();
            let is_param = matches!(cur_val, Some(Value::Param(_)));
            ui.horizontal_wrapped(|ui| {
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
                    let te = ui.add(egui::TextEdit::singleline(&mut pname).desired_width(110.0).hint_text("param name"));
                    if attach_help(
                        te,
                        "Case Setup choice parameter name selecting the fidelity variant for each case.",
                    )
                    .changed()
                    {
                        comp.params.insert("fidelity".into(), Value::Param(pname.clone()));
                        changed = true;
                    }
                    if !project.cases.choice_params.is_empty() {
                        let cb = egui::ComboBox::from_id_salt(("sub_fid_cp", id))
                            .selected_text("Pick")
                            .width(42.0)
                            .show_ui(ui, |ui| {
                                for cp in &project.cases.choice_params {
                                    if ui.selectable_label(pname == cp.name, format!("[{}]", cp.name)).clicked() {
                                        comp.params.insert("fidelity".into(), Value::Param(cp.name.clone()));
                                        changed = true;
                                    }
                                }
                            });
                        attach_help(
                            cb.response,
                            "Pick an existing Case setup choice parameter to drive this fidelity variant.",
                        );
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
                    let cb = egui::ComboBox::from_id_salt(("sub_fid_combo", id))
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
                    attach_help(cb.response, FIDELITY_HELP);
                }
            });
            ui.end_row();
        });
        ui.separator();
    }
    let mut new_params: Vec<NewParam> = vec![];
    if params.is_empty() {
        ui.label(
            RichText::new(
                "No exposed parameters: open the subassembly and expose attributes of its components in their panels.",
            )
            .small()
            .weak(),
        );
    } else {
        egui::CollapsingHeader::new(theme::semibold("Parameters").size(12.5))
            .id_salt(format!("subp_{id}"))
            .default_open(true)
            .show(ui, |ui| {
                for (sp, kind) in &params {
                    let mut val = comp.params.get(&sp.name).cloned().unwrap_or_else(|| sp.default.clone());
                    let is_mod = is_value_modified(&val, &sp.default);
                    let is_expr = matches!(val, Value::Param(_));
                    let sp_label = if sp.label.is_empty() { &sp.name } else { &sp.label };
                    let sp_help = if sp.help.trim().is_empty() {
                        "Exposed parameter of this subassembly instance."
                    } else {
                        sp.help.as_str()
                    };
                    let eval_info = match (kind, &val) {
                        (Some(ParamKind::Num(u)), Value::Param(expr_text)) => {
                            expr_eval_summary(&ex, expr_text, u, false, dark)
                        }
                        (Some(ParamKind::Vec3(u)), Value::Param(expr_text)) => {
                            expr_eval_summary(&ex, expr_text, u, true, dark)
                        }
                        (Some(ParamKind::Func(_, u)), Value::Param(expr_text)) => {
                            expr_eval_summary(&ex, expr_text, u, false, dark)
                        }
                        _ => None,
                    };
                    let eval_ok = eval_info.as_ref().and_then(|(s, _, ok)| ok.then_some(s.as_str()));

                    viewkit::field_row(
                        ui,
                        viewkit::FieldRowOpts {
                            label: sp_label,
                            tooltip: Some(sp_help),
                            modified: is_mod,
                            is_expr,
                            eval_preview: eval_ok,
                        },
                        |ui| match kind {
                            Some(kind) => {
                                let mut disp = comp.units.get(&sp.name).cloned().unwrap_or_default();
                                let disp_before = disp.clone();
                                if value_edit(
                                    ui,
                                    &format!("{id}_{}", sp.name),
                                    kind,
                                    &mut val,
                                    &mut new_params,
                                    t_end,
                                    &sp.name,
                                    &mut disp,
                                    &ex,
                                    &mut comp.fn_exprs,
                                    &sp.default,
                                    sp_help,
                                ) {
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
                        },
                        None,
                    );
                    if let Some((msg, col, false)) = &eval_info {
                        ui.horizontal(|ui| {
                            ui.add_space(124.0);
                            ui.add(egui::Label::new(RichText::new(msg).small().color(*col)).wrap());
                        });
                    }
                    ui.add_space(2.0);
                }
            });
    }
    if !ports.is_empty() {
        egui::CollapsingHeader::new(theme::semibold(format!("Interfaces ({})", ports.len())).size(12.5))
            .id_salt(format!("subpt_{id}"))
            .default_open(false)
            .show(ui, |ui| {
                let interfaces = omp::subassembly::interfaces(&comp);
                for pt in &ports {
                    let to: Vec<String> = project
                        .connections
                        .iter()
                        .filter_map(|c| {
                            let (me, other) = if c.a.comp == id && c.a.interface == pt.name {
                                (true, &c.b)
                            } else if c.b.comp == id && c.b.interface == pt.name {
                                (true, &c.a)
                            } else {
                                (false, &c.a)
                            };
                            me.then(|| {
                                format!(
                                    "{}.{}",
                                    project.comp(other.comp).map(|x| x.name.clone()).unwrap_or_default(),
                                    other.interface
                                )
                            })
                        })
                        .collect();
                    let dom = interfaces.iter().find(|x| x.name == pt.name).map(|x| x.domain.name()).unwrap_or("?");
                    ui.label(
                        RichText::new(format!(
                            "{} — {}{}",
                            pt.name,
                            dom,
                            if to.is_empty() {
                                " (not connected)".to_string()
                            } else {
                                format!(" → {}", to.join(", "))
                            }
                        ))
                        .small(),
                    );
                }
            });
    }
    if changed && let Some(c) = project.comp_mut(id) {
        *c = comp;
    }
    apply_new_params(project, new_params);
    changed
}

/// Compact summary in Properties + dedicated Subassembly Exposure & Interface Manager modal
/// (eliminates nested vertical scroll trap inside the narrow properties inspector).
fn exposure_section(ui: &mut egui::Ui, project: &mut Project, id: u32) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let Some(def) = omp::subassembly::current_def(project).map(str::to_string) else { return false };
    let Some(comp) = project.comp(id).cloned() else { return false };
    let (ports, params) =
        project.subs.iter().find(|d| d.name == def).map(|d| (d.ports.clone(), d.params.clone())).unwrap_or_default();
    let attrs: Vec<(String, String)> = match &comp.sub {
        Some(r) => omp::subassembly::def(project, &r.def)
            .map(|d| {
                d.params
                    .iter()
                    .map(|sp| (sp.name.clone(), if sp.label.is_empty() { sp.name.clone() } else { sp.label.clone() }))
                    .collect()
            })
            .unwrap_or_default(),
        None => library::def(&comp.kind)
            .map(|d| d.params.iter().map(|p| (p.key.to_string(), p.label.to_string())).collect())
            .unwrap_or_default(),
    };
    let interfaces = omp::subassembly::comp_interfaces(project, id);
    let n_ports = ports.iter().filter(|pt| pt.comp == id).count();
    let n_params = params.iter().flat_map(|sp| sp.targets.iter()).filter(|t| t.comp == id).count();

    let open_id = egui::Id::unique(("sub_exposure_modal_open", id));
    let mut modal_open = ui.ctx().data(|d| d.get_temp::<bool>(open_id)).unwrap_or(false);

    ui.add_space(4.0);
    egui::Frame::group(ui.style())
        .fill(theme::card_fill(dark, false))
        .stroke(egui::Stroke::new(1.0, theme::card_stroke(dark)))
        .corner_radius(theme::R_MD)
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.label(RichText::new(format!("Subassembly '{def}' exposure")).strong().color(theme::subassembly(dark)));
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new(format!("{n_ports} interface(s), {n_params} parameter(s) exposed"))
                        .small()
                        .weak(),
                );
                if ui
                    .small_button("Manage exposure…")
                    .on_hover_text("Choose which interfaces and attributes of this component are exposed on the parent subassembly")
                    .clicked()
                {
                    modal_open = true;
                    ui.ctx().data_mut(|d| d.insert_temp(open_id, true));
                }
            });
        });

    if modal_open {
        let mut open = true;
        let mut close_clicked = false;
        let filter_id = egui::Id::unique(("sub_exposure_filter", id));
        let mut filter = ui.ctx().data(|d| d.get_temp::<String>(filter_id)).unwrap_or_default();

        let win_title = format!("Subassembly exposure — {} in '{def}'", comp.name);
        detach::styled_window(ui.ctx(), ("sub_exposure_win", id), &win_title, [480.0, 540.0], &mut open, |ui| {
                ui.label(
                    RichText::new(
                        "Expose interfaces on the subassembly block, and attributes as instance-configurable parameters.",
                    )
                    .small()
                    .weak(),
                );
                ui.add_space(6.0);
                egui::ScrollArea::vertical().id_salt(("sub_exp_modal_scroll", id)).max_height(460.0).show(ui, |ui| {
                    ui.label(RichText::new(format!("Interfaces ({}/{})", n_ports, interfaces.len())).strong());
                    if interfaces.is_empty() {
                        ui.label(RichText::new("(no interfaces)").small().weak());
                    }
                    for it in &interfaces {
                        let existing = ports.iter().find(|pt| pt.comp == id && pt.interface == it.name);
                        ui.horizontal_wrapped(|ui| {
                            let mut on = existing.is_some();
                            if ui
                                .checkbox(&mut on, "")
                                .on_hover_text("Expose this interface on the parent subassembly")
                                .changed()
                            {
                                let r = match existing {
                                    Some(pt) => omp::subassembly::remove_port(project, &def, &pt.name),
                                    None => omp::subassembly::expose_port(project, id, &it.name, None).map(|_| ()),
                                };
                                if let Err(e) = r {
                                    ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("sub_error"), e));
                                }
                                changed = true;
                            }
                            attach_help(
                                ui.label(format!("{} ({})", it.name, it.domain.name())),
                                "Internal component interface; check the box to expose it on the parent subassembly.",
                            );
                            if let Some(pt) = existing
                                && let Some(new) = commit_text(
                                    ui,
                                    ("port", &def, &pt.name),
                                    &pt.name,
                                    140.0,
                                    "External interface name on the parent subassembly block (press Enter or click away to rename).",
                                )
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

                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("Parameters ({}/{})", n_params, attrs.len())).strong());
                        ui.allocate_ui(egui::vec2(180.0, 22.0), |ui| {
                            viewkit::search_box(ui, filter_id.with("box"), &mut filter, "Filter attributes…", None);
                        });
                    });
                    let fq = filter.trim().to_ascii_lowercase();
                    for (key, label) in &attrs {
                        if !fq.is_empty()
                            && !key.to_ascii_lowercase().contains(&fq)
                            && !label.to_ascii_lowercase().contains(&fq)
                        {
                            continue;
                        }
                        let existing = params.iter().find(|sp| sp.targets.iter().any(|t| t.comp == id && &t.key == key));
                        ui.horizontal_wrapped(|ui| {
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
                            let attr_help = if comp.sub.is_none() {
                                omp::docs::param_help(&comp.kind, key)
                            } else {
                                String::new()
                            };
                            let lbl_help = if attr_help.is_empty() {
                                "Component attribute; check the box to expose it as an instance parameter on the parent subassembly."
                            } else {
                                attr_help.as_str()
                            };
                            attach_help(ui.label(label), lbl_help);
                            if let Some(sp) = existing
                                && let Some(new) = commit_text(
                                    ui,
                                    ("param", &def, &sp.name),
                                    &sp.name,
                                    140.0,
                                    "External parameter name on the parent subassembly block (press Enter or click away to rename).",
                                )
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
                    ui.add_space(4.0);
                    viewkit::status_banner(ui, viewkit::Severity::Error, &e);
                }
                ui.add_space(6.0);
                let dark = ui.visuals().dark_mode;
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                if ui.add(egui::Button::new(theme::semibold("Done").color(ink)).fill(bg)).clicked() {
                    close_clicked = true;
                }
            });

        ui.ctx().data_mut(|d| d.insert_temp(filter_id, filter));
        if !open || close_clicked || ui.ctx().input(|i| i.key_pressed(egui::Key::Escape)) {
            ui.ctx().data_mut(|d| d.insert_temp(open_id, false));
        }
    }
    changed
}

/// Editor of the subassembly that is open on the model map (shown in the side panel while nothing is selected): description,
/// ports and exposed parameters.
pub fn definition_editor(ui: &mut egui::Ui, project: &mut Project) -> bool {
    let mut changed = false;
    let dark = ui.visuals().dark_mode;
    let Some(def) = omp::subassembly::current_def(project).map(str::to_string) else { return false };
    let Some(di) = project.subs.iter().position(|d| d.name == def) else { return false };
    let t_end = project.study.t_end;
    let cases = project.cases.clone();
    let ex = ExprCtx::new(&cases);
    ui.label(RichText::new(format!("Subassembly '{def}'")).strong().color(theme::subassembly(dark)));
    ui.label(RichText::new(omp::subassembly::breadcrumb(project).join("  ▸  ")).small().weak());
    const SUB_DESC_HELP: &str =
        "Description shown in the Properties panel and library for this subassembly definition.";
    label_info(ui, "Description", SUB_DESC_HELP);
    let desc_te = ui
        .add(egui::TextEdit::multiline(&mut project.subs[di].description).desired_rows(2).desired_width(f32::INFINITY));
    changed |= attach_help(desc_te, SUB_DESC_HELP).changed();
    ui.add_space(6.0);

    let ports = project.subs[di].ports.clone();
    ui.label(RichText::new(format!("Interfaces ({})", ports.len())).strong());
    if ports.is_empty() {
        ui.label(
            RichText::new("None yet: select a component and click 'Manage exposure…' to expose interfaces.")
                .small()
                .weak(),
        );
    }
    let mut remove_port = None;
    for pt in &ports {
        let inner =
            project.comp(pt.comp).map(|c| format!("{}.{}", c.name, pt.interface)).unwrap_or_else(|| "(missing)".into());
        ui.horizontal_wrapped(|ui| {
            if let Some(new) = commit_text(
                ui,
                ("defport", &def, &pt.name),
                &pt.name,
                110.0,
                "External interface name on the subassembly block (press Enter or click away to rename).",
            ) {
                match omp::subassembly::rename_port(project, &def, &pt.name, &new) {
                    Ok(()) => changed = true,
                    Err(e) => ui.ctx().data_mut(|d| {
                        d.insert_temp(egui::Id::unique("sub_error"), e);
                    }),
                }
            }
            ui.label(RichText::new(format!("← {inner}")).small().weak());
            let mut side = pt.side;
            let label = |s: Option<library::Side>| match s {
                None => "auto",
                Some(library::Side::Left) => "left",
                Some(library::Side::Right) => "right",
                Some(library::Side::Top) => "top",
                Some(library::Side::Bottom) => "bottom",
            };
            let cb = egui::ComboBox::from_id_salt(("defport_side", &def, &pt.name)).selected_text(label(side)).width(60.0).show_ui(ui, |ui| {
                for s in [None, Some(library::Side::Left), Some(library::Side::Right), Some(library::Side::Top), Some(library::Side::Bottom)] {
                    ui.selectable_value(&mut side, s, label(s));
                }
            });
            attach_help(
                cb.response,
                "Side of the subassembly block where this interface appears on the model map ('auto' lets the layout decide).",
            );
            if side != pt.side {
                let _ = omp::subassembly::set_port_side(project, &def, &pt.name, side);
                changed = true;
            }
            if icons::tool_button(ui, ic::CLOSE, 12.5, "Remove this interface (connections to it are deleted)").clicked() {
                remove_port = Some(pt.name.clone());
            }
        });
    }
    if let Some(n) = remove_port {
        let _ = omp::subassembly::remove_port(project, &def, &n);
        changed = true;
    }
    ui.add_space(6.0);

    let params = project.subs[di].params.clone();
    ui.label(RichText::new(format!("Parameters ({})", params.len())).strong());
    let mut remove_param = None;
    let mut new_params: Vec<NewParam> = vec![];
    for sp in &params {
        let kind = omp::subassembly::param_kind(project, &def, &sp.name);
        let targets: Vec<String> = sp
            .targets
            .iter()
            .map(|t| {
                format!("{}.{}", project.comp(t.comp).map(|c| c.name.clone()).unwrap_or_else(|| "?".into()), t.key)
            })
            .collect();
        egui::CollapsingHeader::new(RichText::new(&sp.name).strong()).id_salt(format!("defparam_{def}_{}", sp.name)).default_open(false).show(ui, |ui| {
            ui.horizontal(|ui| {
                const PNAME_HELP: &str = "Identifier of this exposed parameter (used in expressions and instance overrides; press Enter or click away to rename).";
                label_info(ui, "Name", PNAME_HELP);
                if let Some(new) = commit_text(ui, ("defparam", &def, &sp.name), &sp.name, 120.0, PNAME_HELP) {
                    match omp::subassembly::rename_param(project, &def, &sp.name, &new) {
                        Ok(()) => changed = true,
                        Err(e) => ui.ctx().data_mut(|d| {
                            d.insert_temp(egui::Id::unique("sub_error"), e);
                        }),
                    }
                }
            });
            ui.horizontal(|ui| {
                const PLABEL_HELP: &str = "Human-readable label shown for this parameter in subassembly instance Properties panels.";
                label_info(ui, "Label", PLABEL_HELP);
                if let Some(d) = project.subs[di].params.iter_mut().find(|x| x.name == sp.name) {
                    let te = ui.add(egui::TextEdit::singleline(&mut d.label).desired_width(160.0));
                    changed |= attach_help(te, PLABEL_HELP).changed();
                }
            });
            ui.horizontal(|ui| {
                const PHELP_HELP: &str = "Hoverover info text displayed to users inspecting this parameter on subassembly instances.";
                label_info(ui, "Help", PHELP_HELP);
                if let Some(d) = project.subs[di].params.iter_mut().find(|x| x.name == sp.name) {
                    let te = ui.add(egui::TextEdit::singleline(&mut d.help).desired_width(200.0));
                    changed |= attach_help(te, PHELP_HELP).changed();
                }
            });
            if let Some(kind) = kind {
                ui.horizontal_wrapped(|ui| {
                    const PDEF_HELP: &str = "Default value assigned to subassembly instances when this parameter is not overridden.";
                    label_info(ui, "Default", PDEF_HELP);
                    let mut val = sp.default.clone();
                    let mut disp = String::new();
                    let mut fx = BTreeMap::new();
                    let def_help = if sp.help.trim().is_empty() { PDEF_HELP } else { sp.help.as_str() };
                    if value_edit(ui, &format!("def_{}", sp.name), kind, &mut val, &mut new_params, t_end, &sp.name, &mut disp, &ex, &mut fx, &sp.default, def_help) {
                        let _ = omp::subassembly::set_param_default(project, &def, &sp.name, val);
                        changed = true;
                    }
                });
            }
            ui.label(RichText::new(format!("sets: {}", targets.join(", "))).small().weak());
            if ui
                .small_button("Remove parameter")
                .on_hover_text("Unexpose this parameter from the subassembly definition")
                .clicked()
            {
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
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(theme::error(dark), e);
            if ui.small_button("dismiss").clicked() {
                ui.ctx().data_mut(|d| d.remove::<String>(egui::Id::unique("sub_error")));
            }
        });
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
        let mut c = mk_comp("cfd_body");
        c.params.insert("source".into(), Value::Choice("Wired body".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.geom = Some(GeomRef { asset_id: 1, region: None, profile: None, interfaces: vec![] });
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("source".into(), Value::Choice("Porous / fan blockage".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("source".into(), Value::Choice("Geometry asset".into()));
        let spec = geom_binding_spec(&c).expect("cfd_body Geometry asset spec");
        assert!(!spec.optional);
        assert_eq!(spec.dims, [GeomDim::D3, GeomDim::D2].as_slice());

        let mut c = mk_comp("cfd_liquid");
        c.params.insert("source".into(), Value::Choice("Box / rectangle".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("source".into(), Value::Choice("Geometry asset".into()));
        let spec = geom_binding_spec(&c).expect("cfd_liquid Geometry asset spec");
        assert!(!spec.optional);

        let mut c = mk_comp("cfd_particles");
        c.params.insert("region".into(), Value::Choice("Box / rectangle".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("region".into(), Value::Choice("Geometry asset".into()));
        let spec = geom_binding_spec(&c).expect("cfd_particles Geometry asset spec");
        assert!(!spec.optional);

        let mut c = mk_comp("cfd_domain");
        c.params.insert("dim".into(), Value::Choice("2D (D2Q9, x–y plane)".into()));
        let spec2 = geom_binding_spec(&c).expect("cfd_domain 2D spec");
        assert_eq!(spec2.dims, [GeomDim::D2].as_slice());
        assert!(!spec2.optional);
        c.params.insert("dim".into(), Value::Choice("3D (D3Q19)".into()));
        let spec3 = geom_binding_spec(&c).expect("cfd_domain 3D spec");
        assert_eq!(spec3.dims, [GeomDim::D3].as_slice());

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

        let mut c = mk_comp("gas_rocket_nozzle");
        c.params.insert("geom_src".into(), Value::Choice("Built-in bell or cone".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("geom_src".into(), Value::Choice("2D geometry (profile 'wall')".into()));
        let spec = geom_binding_spec(&c).expect("gas_rocket_nozzle 2D geom spec");
        assert_eq!(spec.dims, [GeomDim::D2].as_slice());
        assert!(!spec.optional);
        assert!(spec.show_profile);

        for kind in ["pde_field_2d", "fvm_flow_2d"] {
            let mut c = mk_comp(kind);
            assert_eq!(geom_binding_spec(&c), None);
            c.params.insert("shape".into(), Value::Choice("Geometry".into()));
            let spec = geom_binding_spec(&c).expect("2D field/FVM Geometry spec");
            assert_eq!(spec.dims, [GeomDim::D2].as_slice());
            assert!(!spec.optional);
        }

        for kind in ["ac_baffle", "ac_level"] {
            let mut c = mk_comp(kind);
            assert_eq!(geom_binding_spec(&c), None);
            c.geom = Some(GeomRef { asset_id: 9, region: None, profile: None, interfaces: vec![] });
            assert_eq!(geom_binding_spec(&c), None);
        }

        let mut c = mk_comp("body");
        c.params.insert("mass_mode".into(), Value::Choice("Point mass".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("mass_mode".into(), Value::Choice("From density".into()));
        let spec = geom_binding_spec(&c).expect("body From density spec");
        assert_eq!(spec.dims, [GeomDim::D3].as_slice());
        assert!(spec.optional);

        let mut c = mk_comp("vehicle_terrain");
        c.params.insert("type".into(), Value::Choice("Flat rigid".into()));
        assert_eq!(geom_binding_spec(&c), None);
        c.params.insert("type".into(), Value::Choice("Rigid mesh (OBJ)".into()));
        let spec = geom_binding_spec(&c).expect("vehicle_terrain OBJ spec");
        assert_eq!(spec.dims, [GeomDim::D3].as_slice());
        assert!(spec.optional);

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
        let def = library::def("mag_reluctance").unwrap();
        let p = def.param("window_len").unwrap();
        let mut c = mk_comp("mag_reluctance");
        c.params.insert("model".into(), Value::Choice("Direct reluctance".into()));
        c.params.insert("fringing".into(), Value::Bool(true));
        c.params.insert("fringing_model".into(), Value::Choice("McLyman".into()));
        assert!(!p.visible(&c));
        c.params.insert("model".into(), Value::Choice("Geometry".into()));
        assert!(p.visible(&c));

        let def = library::def("fvm_flow_2d").unwrap();
        let p = def.param("rad_eps_left").unwrap();
        let mut c = mk_comp("fvm_flow_2d");
        c.params.insert("shape".into(), Value::Choice("Geometry".into()));
        c.params.insert("energy".into(), Value::Bool(true));
        c.params.insert("radiation".into(), Value::Choice("None".into()));
        assert!(!p.visible(&c));
        c.params.insert("radiation".into(), Value::Choice("Discrete ordinates (gray)".into()));
        assert!(p.visible(&c));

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
