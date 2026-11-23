//! Attribute editor (selected component) with attributes that depend on other choices,
//! FE part geometry / connection-area editor, run setup and case setup editors.

use eframe::egui::{self, Color32, RichText};
use egui_plot::{Line, Plot};
use omp::fe::{Area, BoolOp, FePart, Feature, PartDim, Selector, Shape};
use omp::library::{self, ParamKind};
use omp::model::{FnSpec, Integrator, Project, StudyKind, Value};

/// Number editor: drag or type. Typed values may use scientific notation (`1e-6`, `2.5E-8`, `1x10^-6`);
/// small and large values are shown the same way, so values like 1e-9 are not rounded to 0.
fn num_edit(ui: &mut egui::Ui, v: &mut f64) -> bool {
    num_edit_range(ui, v, f64::NEG_INFINITY, f64::INFINITY)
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

/// Time step style editor: only values of at least [`omp::model::MIN_TIME_STEP`] (1e-8 s) are accepted;
/// with `allow_zero` the value 0 stays possible (meaning "automatic"), anything in between snaps to the minimum.
fn step_edit(ui: &mut egui::Ui, v: &mut f64, allow_zero: bool) -> bool {
    let min = omp::model::MIN_TIME_STEP;
    let before = *v;
    let speed = (v.abs() * 0.01).max(min);
    let mut changed = ui.add(egui::DragValue::new(v).speed(speed).range(if allow_zero { 0.0 } else { min }..=f64::MAX).custom_formatter(|n, _| omp::model::fmt_sci(n)).custom_parser(omp::model::parse_sci)).changed();
    if allow_zero && *v > 0.0 && *v < min {
        // between 0 and the minimum: round to the nearer of the two
        *v = if *v < 0.5 * min { 0.0 } else { min };
    }
    if !v.is_finite() || *v < 0.0 {
        *v = before.max(if allow_zero { 0.0 } else { min });
    }
    changed &= *v != before;
    changed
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
        if ui.small_button("📂").on_hover_text("browse").clicked() {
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

/// Editor for one attribute; returns true when changed.
fn value_edit(ui: &mut egui::Ui, id: &str, kind: &ParamKind, val: &mut Value, project_params: &mut Vec<String>, t_end: f64, key: &str) -> bool {
    let mut changed = false;
    match kind {
        ParamKind::Num(unit) => {
            ui.horizontal(|ui| {
                match val {
                    Value::Param(name) => {
                        ui.label("[");
                        changed |= ui.add(egui::TextEdit::singleline(name).desired_width(130.0).hint_text("name or expression")).changed();
                        ui.label("]");
                        if ui.small_button("#").on_hover_text("use a fixed number").clicked() {
                            *val = Value::Num(0.0);
                            changed = true;
                        }
                    }
                    Value::Num(v) => {
                        // time steps and sampling times: never negative, at least 1e-8 s (0 = automatic)
                        if *unit == "s" && matches!(key, "step" | "ts") {
                            changed |= step_edit(ui, v, true);
                        } else {
                            changed |= num_edit(ui, v);
                        }
                        if ui.small_button("[ ]").on_hover_text("make this a case-setup parameter").clicked() {
                            let name = id.split('_').skip(1).collect::<Vec<_>>().join("_");
                            project_params.push(format!("{name}={v}"));
                            *val = Value::Param(name);
                            changed = true;
                        }
                    }
                    other => {
                        *other = Value::Num(0.0);
                        changed = true;
                    }
                }
                ui.label(RichText::new(*unit).weak());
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
                    changed |= ui.add(egui::TextEdit::singleline(&mut t).desired_width(190.0).hint_text("x; y; z")).changed();
                    ui.label("]");
                    if ui.small_button("#").on_hover_text("use fixed numbers").clicked() {
                        *val = Value::Vec3([0.0; 3]);
                        changed = true;
                    } else if changed {
                        *val = Value::Param(t.clone());
                    }
                    ui.label(RichText::new(*unit).weak());
                });
            } else {
                let mut v = match val {
                    Value::Vec3(v) => *v,
                    Value::Num(x) => [*x; 3],
                    _ => [0.0; 3],
                };
                ui.horizontal(|ui| {
                    changed |= v3_edit(ui, &mut v);
                    if ui.small_button("[ ]").on_hover_text("give the three components as expressions of case parameters").clicked() {
                        *val = Value::Param(format!("{}; {}; {}", v[0], v[1], v[2]));
                        changed = true;
                    } else if changed {
                        *val = Value::Vec3(v);
                    }
                    ui.label(RichText::new(*unit).weak());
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
            let mut f = match val {
                Value::Func(f) => f.clone(),
                Value::Num(v) => FnSpec::Const { v: *v },
                _ => FnSpec::Const { v: 0.0 },
            };
            if fn_edit(ui, id, &mut f, xl, yl, t_end) {
                *val = Value::Func(f);
                changed = true;
            }
        }
    }
    changed
}

/// Editor for a function (ChFunction) with a preview plot and data-file import.
pub fn fn_edit(ui: &mut egui::Ui, id: &str, f: &mut FnSpec, xl: &str, yl: &str, t_end: f64) -> bool {
    let mut changed = false;
    ui.vertical(|ui| {
        ui.horizontal(|ui| {
            let k = f.kind_index();
            egui::ComboBox::from_id_salt(format!("{id}_kind")).selected_text(FnSpec::KINDS[k]).show_ui(ui, |ui| {
                for (i, name) in FnSpec::KINDS.iter().enumerate() {
                    if ui.selectable_label(i == k, *name).clicked() && i != k {
                        *f = FnSpec::default_of_kind(i);
                        changed = true;
                    }
                }
            });
            if ui.small_button("📂 CSV…").on_hover_text("import the history from a CSV / TXT / DAT file (columns: x, y, …)").clicked()
                && let Some(p) = rfd::FileDialog::new().add_filter("data", &["csv", "txt", "dat", "tsv"]).pick_file() {
                    let mut nf = FnSpec::File { path: p.display().to_string(), x_col: 0, y_col: 1, scale: 1.0, pts: vec![] };
                    if nf.reload().is_ok() {
                        *f = nf;
                        changed = true;
                    }
                }
        });
        let mut row = |ui: &mut egui::Ui, label: &str, v: &mut f64| {
            ui.horizontal(|ui| {
                ui.label(label);
                changed |= num_edit(ui, v);
            });
        };
        match f {
            FnSpec::Const { v } => row(ui, "value", v),
            FnSpec::Ramp { y0, slope } => {
                row(ui, "y0", y0);
                row(ui, "slope", slope);
            }
            FnSpec::Sine { amp, freq, phase, offset } => {
                row(ui, "amplitude", amp);
                row(ui, "frequency [Hz]", freq);
                row(ui, "phase [rad]", phase);
                row(ui, "offset", offset);
            }
            FnSpec::Step { t0, y0, t1, y1 } => {
                row(ui, "x0", t0);
                row(ui, "y0", y0);
                row(ui, "x1", t1);
                row(ui, "y1", y1);
            }
            FnSpec::Pulse { t_on, t_off, value } => {
                row(ui, "on at", t_on);
                row(ui, "off at", t_off);
                row(ui, "value", value);
            }
            FnSpec::Poly { c } => {
                for (i, ci) in c.iter_mut().enumerate() {
                    ui.horizontal(|ui| {
                        ui.label(format!("c{i}"));
                        changed |= num_edit(ui, ci);
                    });
                }
                ui.horizontal(|ui| {
                    if ui.small_button("+ term").clicked() {
                        c.push(0.0);
                        changed = true;
                    }
                    if c.len() > 1 && ui.small_button("− term").clicked() {
                        c.pop();
                        changed = true;
                    }
                });
            }
            FnSpec::Table { pts } => {
                egui::Grid::new(format!("{id}_tab")).striped(true).show(ui, |ui| {
                    ui.label(RichText::new(xl).weak());
                    ui.label(RichText::new(yl).weak());
                    ui.end_row();
                    let mut remove = None;
                    for (i, p) in pts.iter_mut().enumerate() {
                        changed |= num_edit(ui, &mut p[0]);
                        changed |= num_edit(ui, &mut p[1]);
                        if ui.small_button("×").clicked() {
                            remove = Some(i);
                        }
                        ui.end_row();
                    }
                    if let Some(i) = remove
                        && pts.len() > 1 {
                            pts.remove(i);
                            changed = true;
                        }
                });
                if ui.small_button("+ row").clicked() {
                    let last = pts.last().copied().unwrap_or([0.0, 0.0]);
                    pts.push([last[0] + 1.0, last[1]]);
                    changed = true;
                }
                if changed {
                    pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
                }
            }
            FnSpec::File { path, x_col, y_col, scale, pts } => {
                let mut reload = false;
                ui.horizontal(|ui| {
                    reload |= file_pick(ui, path, "data", &["csv", "txt", "dat", "tsv"]);
                    if ui.small_button("⟳").on_hover_text("reload the file").clicked() {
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
        let pts: Vec<[f64; 2]> = xs.into_iter().map(|x| [x, f.eval(x)]).collect();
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
            .show(ui, |pu| pu.line(Line::new(yl.to_string(), pts).color(Color32::from_rgb(90, 160, 240))));
    });
    changed
}

/// Context passed from the app: resolved locations from the model preview.
pub struct EditorCtx<'a> {
    pub resolved: &'a [(u32, String, [f64; 3])],
    pub issues: &'a [omp::validate::Issue],
    /// set when the user asks for the FE part editor window
    pub open_fe_editor: &'a mut Option<u32>,
    /// set when the user asks for the component documentation
    pub open_doc: &'a mut Option<&'static str>,
}

/// Label with an ⓘ info icon showing `help` on hover.
pub fn label_info(ui: &mut egui::Ui, label: &str, help: &str) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        ui.label(label);
        info(ui, help);
    });
}

/// ⓘ icon with a hover text (nothing when `help` is empty).
pub fn info(ui: &mut egui::Ui, help: &str) {
    if help.is_empty() {
        return;
    }
    ui.add(egui::Label::new(RichText::new("ⓘ").small().color(Color32::from_rgb(110, 160, 230))).sense(egui::Sense::hover()))
        .on_hover_ui(|ui| {
            ui.set_max_width(380.0);
            ui.label(help);
        });
}

/// Attribute editor of a component. Returns true when the project changed.
pub fn component_editor(ui: &mut egui::Ui, project: &mut Project, id: u32, ctx: &mut EditorCtx) -> bool {
    let mut changed = false;
    let t_end = project.study.t_end;
    let mut new_params: Vec<String> = vec![];
    let Some(comp) = project.comp(id).cloned() else { return false };
    let Some(def) = library::def(&comp.kind) else {
        ui.label("unknown component type");
        return false;
    };
    let mut comp = comp;
    ui.horizontal(|ui| {
        let c = def.dim.color();
        ui.label(RichText::new(def.icon).size(22.0).color(Color32::from_rgb(c[0], c[1], c[2])));
        ui.vertical(|ui| {
            ui.label(RichText::new(def.name).strong());
            ui.label(RichText::new(format!("{} · {} · Chrono: {}", def.dim.short(), def.cat.name(), def.chrono)).small().weak());
        });
    });
    if ui.button("📖 Component documentation").on_hover_text("ports, attributes and modelling notes of this component").clicked() {
        *ctx.open_doc = Some(def.kind);
    }
    ui.horizontal(|ui| {
        ui.label("Name");
        changed |= ui.text_edit_singleline(&mut comp.name).changed();
    });
    ui.label(RichText::new(def.description).small());
    for i in ctx.issues.iter().filter(|i| i.comp == Some(id)) {
        ui.colored_label(if i.error { Color32::from_rgb(235, 90, 80) } else { Color32::from_rgb(230, 160, 60) }, format!("{} {}", if i.error { "✖" } else { "⚠" }, i.msg));
    }
    ui.separator();
    let ports = library::ports_of(&comp);
    if !ports.is_empty() {
        ui.label(
            RichText::new(format!("Ports: {}", ports.iter().map(|p| format!("{} ({}{})", p.name, p.domain.name(), if p.owner { ", owner" } else { "" })).collect::<Vec<_>>().join(", ")))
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
                    let mut val = comp.params.get(p.key).cloned().unwrap_or_else(|| p.default.clone());
                    if value_edit(ui, &format!("{id}_{}", p.key), &p.kind, &mut val, &mut new_params, t_end, p.key) {
                        comp.params.insert(p.key.to_string(), val);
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
        ui.label(RichText::new("Drag the bottom-right corner of the box on the map to resize it; drag a port onto any side of its box to move it.").small().weak());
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
                                if r.comp == id && r.port == a.name {
                                    r.port = b.name.clone();
                                }
                            }
                        }
                    }
                }
            }
        *project.comp_mut(id).unwrap() = comp;
        // drop connections to ports that no longer exist
        let ports: Vec<String> = project.ports(id).into_iter().map(|p| p.name).collect();
        project.connections.retain(|c| !((c.a.comp == id && !ports.contains(&c.a.port)) || (c.b.comp == id && !ports.contains(&c.b.port))));
    }
    for np in new_params {
        if let Some((n, v)) = np.split_once('=') {
            project.cases.add_param(n, v.parse().unwrap_or(0.0));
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
                Shape::SurfaceMesh { path, scale, offset } | Shape::VolumeMesh { path, scale, offset } | Shape::ShellMesh { path, scale, offset } | Shape::PointsFile { path, scale, offset } => (path, scale, offset),
                _ => unreachable!(),
            };
            row(ui, "file", &mut |ui| file_pick(ui, path, "geometry", ext));
            row(ui, "scale", &mut |ui| num_edit(ui, scale));
            row(ui, "offset", &mut |ui| v3_edit(ui, offset));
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
                        if ui.small_button("🗑").clicked() {
                            remove = Some(k);
                        }
                        if k > 0 && ui.small_button("⬆").clicked() {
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
        ui.label(RichText::new("Each area is a port on the model map: wire supports, loads, joints, bodies or other parts to it.").small().weak());
        let mut remove = None;
        for (k, a) in fe.areas.iter_mut().enumerate() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.horizontal(|ui| {
                    changed |= ui.add(egui::TextEdit::singleline(&mut a.name).desired_width(120.0)).changed();
                    if fe.dim == PartDim::Solid {
                        changed |= ui.checkbox(&mut a.surface_only, "surface only").changed();
                    }
                    if ui.small_button("🗑").clicked() {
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
    if ui.button("🧊 Mesh view & paint areas…").on_hover_text("open the FE part editor: mesh preview, statistics and painting of connection areas").clicked() {
        *ctx.open_fe_editor = Some(id);
    }
    changed
}

/// Frequency range and number / spacing of the frequencies of the study sweep (two grid rows).
fn sweep_rows(ui: &mut egui::Ui, st: &mut omp::model::Study, label: &str) -> bool {
    let mut changed = false;
    label_info(ui, label, omp::docs::study_help("f_range"));
    ui.horizontal(|ui| {
        changed |= num_edit(ui, &mut st.f_min);
        ui.label("…");
        changed |= num_edit(ui, &mut st.f_max);
        ui.label("Hz");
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
                                    changed |= step_edit(ui, v, false);
                                    ui.label("s");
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
                        label_info(ui, "Integration rule", omp::docs::study_help("circuit_method"));
                        ui.horizontal(|ui| {
                            changed |= ui.selectable_value(&mut cs.trapezoidal, true, "Trapezoidal").changed();
                            changed |= ui.selectable_value(&mut cs.trapezoidal, false, "Backward Euler").changed();
                        });
                        ui.end_row();
                        label_info(ui, "Circuit time step (0 = automatic)", omp::docs::study_help("circuit_step"));
                        ui.horizontal(|ui| {
                            changed |= step_edit(ui, &mut cs.step, true);
                            ui.label("s");
                        });
                        ui.end_row();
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
                        changed |= num_edit(ui, &mut cs.t_amb);
                        ui.label("°C");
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
                            changed |= ui.add(egui::DragValue::new(&mut cs.ign_rise).speed(5.0).range(10.0..=5000.0).prefix("ΔT ≥ ").suffix(" K")).changed();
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
                        label_info(ui, "Abs. tolerance (0 = Chrono default)", omp::docs::study_help("tol"));
                        changed |= num_edit(ui, &mut st.tol);
                        ui.end_row();
                    }
                    label_info(ui, "Solver", omp::docs::study_help("solver"));
                    let cur = st.linear_solver();
                    egui::ComboBox::from_id_salt("lin").selected_text(cur.name()).width(360.0).show_ui(ui, |ui| {
                        for k in omp::model::LinearSolver::ALL {
                            let label = if k.available() { k.name().to_string() } else { format!("{} — not in this build", k.name()) };
                            if ui.selectable_label(cur == k, label).clicked() {
                                st.solver = Some(k);
                                st.solver_qr = k == omp::model::LinearSolver::SparseQR;
                                changed = true;
                            }
                        }
                    });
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
                            for k in 0..3 {
                                changed |= num_edit(ui, &mut st.gravity[k]);
                            }
                            ui.label(RichText::new("m/s²").weak());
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
                        label_info(ui, "Contact (SMC)", "Smooth contact model of all contacts. 'Stiff contact' adds the contact Jacobians to the implicit integrator (ChSystemSMC::SetContactStiff): stiffer, more stable contact with larger time steps, at the cost of a larger system. The normal force model is Hertz (default), Hooke (linear), Flores or plain Coulomb. Not used with NSC.");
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
                        label_info(ui, "Collision envelope / margin", "Envelope: distance at which contacts are detected before touching; margin: inner rounding of the collision shapes (ChCollisionModel::SetDefaultSuggestedEnvelope / Margin). 0 = Chrono defaults (0.03 m / 0.01 m). Small parts need small values (e.g. 0.002 m).");
                        ui.horizontal(|ui| {
                            changed |= ui.add(egui::DragValue::new(&mut st.collision_envelope).speed(1e-4).range(0.0..=1.0).max_decimals(4).prefix("env ")).changed();
                            changed |= ui.add(egui::DragValue::new(&mut st.collision_margin).speed(1e-4).range(0.0..=1.0).max_decimals(4).prefix("margin ")).changed();
                            ui.label(RichText::new("m").weak());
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
    ui.add_space(6.0);
    let cs = &mut project.cases;
    let ncase = cs.cases.len();
    let mut remove_case = None;
    let mut remove_param = None;
    egui::ScrollArea::both().show(ui, |ui| {
        egui::Grid::new("cases").striped(true).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label(RichText::new("Parameter").strong());
            ui.label(RichText::new("Unit").strong());
            ui.label(RichText::new("Description").strong());
            for (i, c) in cs.cases.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    changed |= ui.checkbox(&mut c.active, "").on_hover_text("active").changed();
                    changed |= ui.add(egui::TextEdit::singleline(&mut c.name).desired_width(80.0)).changed();
                    if ncase > 1 && ui.small_button("×").on_hover_text("remove case").clicked() {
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
                changed |= ui.add(egui::TextEdit::singleline(&mut p.unit).desired_width(50.0)).changed();
                changed |= ui.add(egui::TextEdit::singleline(&mut p.description).desired_width(140.0)).changed();
                p.values.resize(ncase, p.values.last().copied().unwrap_or(0.0));
                for v in p.values.iter_mut() {
                    changed |= num_edit(ui, v);
                }
                ui.end_row();
            }
        });
    });
    if let Some(i) = remove_case {
        cs.remove_case(i);
        changed = true;
    }
    if let Some(i) = remove_param {
        cs.params.remove(i);
        changed = true;
    }
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        if ui.button("+ Add case").clicked() {
            cs.add_case();
            changed = true;
        }
        ui.separator();
        ui.add(egui::TextEdit::singleline(new_param).hint_text("parameter name").desired_width(120.0));
        if ui.button("+ Add parameter").clicked() && !new_param.trim().is_empty() {
            cs.add_param(new_param.trim(), 0.0);
            new_param.clear();
            changed = true;
        }
    });
    let refs = project.referenced_params();
    let missing: Vec<&String> = refs.iter().filter(|r| !project.cases.params.iter().any(|p| &p.name == *r)).collect();
    if !missing.is_empty() {
        ui.add_space(6.0);
        ui.colored_label(Color32::from_rgb(230, 120, 60), format!("Referenced on the map but not defined: {}", missing.iter().map(|s| format!("[{s}]")).collect::<Vec<_>>().join(", ")));
        if ui.button("Define them").clicked() {
            for m in missing.into_iter().cloned().collect::<Vec<_>>() {
                project.cases.add_param(&m, 0.0);
            }
            changed = true;
        }
    }
    changed
}
