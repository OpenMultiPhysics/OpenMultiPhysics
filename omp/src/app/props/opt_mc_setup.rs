//! Optimization, DOE, and Monte Carlo UQ setup sub-tabs inside Case Setup.

use super::super::{icons, numfield, theme, viewkit};
use super::case_setup::{
    CaseSetupAction, col_resize_handle, expression_overview, load_col_widths, table_cell, table_row_h,
};
use super::expr_editor::{num_edit, num_edit_range, open_expr_modal, show_meas_expr_modal, unit_edit_w};
use eframe::egui::{self, Color32, RichText, Stroke};
use omp::model::Project;
use omp::opt::kpi::check_measurement_expr;
use omp::opt::schema::{
    CmpOp, Constraint, DesignVar, Distribution, DoeSampler, GradMode, McOutputSpec, McSampler, Objective, OptGoal,
    OptMethod, SurrogateKind, UncertainVar, VarKind,
};

fn doc_key(project: &Project) -> String {
    format!("{}:{}", project.name, project.components.len())
}

fn opt_method_label(m: OptMethod) -> &'static str {
    match m {
        OptMethod::Auto => "Auto",
        OptMethod::BayesianOpt => "Bayesian Optimization",
        OptMethod::CmaEs => "CMA-ES (Evolutionary)",
        OptMethod::Nsga2 => "NSGA-II (Multi-Objective)",
        OptMethod::Bobyqa => "BOBYQA (Derivative-Free)",
        OptMethod::NelderMead => "Nelder-Mead Simplex",
        OptMethod::LbfgsB => "L-BFGS-B (Quasi-Newton)",
        OptMethod::MultiFidelity => "Multi-Fidelity",
    }
}

fn doe_sampler_label(s: DoeSampler) -> &'static str {
    match s {
        DoeSampler::MaximinLhs => "Maximin Latin Hypercube",
        DoeSampler::Sobol => "Sobol Quasi-Random",
        DoeSampler::Halton => "Halton Sequence",
        DoeSampler::Ccd => "Central Composite (CCD)",
    }
}

fn grad_mode_label(g: GradMode) -> &'static str {
    match g {
        GradMode::Auto => "Auto",
        GradMode::On => "Enabled (Adjoint / FD)",
        GradMode::Off => "Disabled (Derivative-Free)",
    }
}

fn surrogate_kind_label(k: SurrogateKind) -> &'static str {
    match k {
        SurrogateKind::GpMatern52 => "Gaussian Process (Matérn 5/2)",
        SurrogateKind::Pce => "Polynomial Chaos (PCE)",
        SurrogateKind::Rbf => "Radial Basis Function (RBF)",
        SurrogateKind::MlpPinn => "Neural Network / PINN",
        SurrogateKind::ExternalOnnx => "External ONNX Model",
    }
}

fn mc_sampler_label(s: McSampler) -> &'static str {
    match s {
        McSampler::Plain => "Plain Monte Carlo",
        McSampler::Lhs => "Latin Hypercube (LHS)",
        McSampler::Sobol => "Sobol Quasi-Random",
    }
}

fn dist_family_name(d: &Distribution) -> &'static str {
    match d {
        Distribution::Normal { .. } => "Normal",
        Distribution::TruncatedNormal { .. } => "Truncated Normal",
        Distribution::LogNormal { .. } => "Log-Normal",
        Distribution::Uniform { .. } => "Uniform",
        Distribution::Triangular { .. } => "Triangular",
        Distribution::Weibull { .. } => "Weibull",
        Distribution::Beta { .. } => "Beta",
        Distribution::Empirical { .. } => "Empirical",
    }
}

fn section(ui: &mut egui::Ui, title: &str, hint: &str, body: impl FnOnce(&mut egui::Ui)) {
    viewkit::card(ui, title, Some(hint), body);
    ui.add_space(theme::SP_SM);
}

fn table_row_divider(ui: &mut egui::Ui, total_w: f32, dark: bool) {
    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], Stroke::new(1.0, theme::border_subtle(dark)));
}

fn project_channel_hints(project: &Project) -> Vec<String> {
    let mut out: Vec<String> = project.components.iter().map(|c| format!("{}.x", c.name)).collect();
    if let Some(mc) = &project.mc {
        for ch in &mc.settings.tracked_channels {
            if !out.contains(ch) {
                out.push(ch.clone());
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

fn meas_expr_edit(
    ui: &mut egui::Ui,
    id: impl std::hash::Hash + std::fmt::Debug,
    modal_key: &str,
    modal_title: &str,
    expr: &mut String,
    width: f32,
    hint: &str,
    last_target: &mut Option<usize>,
    target_idx: usize,
    channels: &[String],
    params: &[String],
) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        let te = ui.add(
            egui::TextEdit::singleline(expr)
                .id(ui.make_persistent_id(id))
                .desired_width((width - 26.0).max(60.0))
                .hint_text(hint),
        );
        if te.has_focus() || te.clicked() {
            *last_target = Some(target_idx);
        }
        changed |= te.changed();
        if ui.small_button("…").on_hover_text("Open expression editor").clicked() {
            open_expr_modal(ui.ctx(), modal_key.to_string());
        }
        if expr.trim().is_empty() {
            icons::show(ui, icons::ui::DOT, 11.0, theme::ink_muted(dark))
                .on_hover_text("Enter a measurement expression, e.g. max(\"Body.z\") or metric(\"Comp\", \"peak\")");
        } else {
            match check_measurement_expr(expr) {
                Ok(()) => {
                    icons::show(ui, icons::ui::CHECK, 12.0, theme::success(dark))
                        .on_hover_text("Measurement expression syntax is valid");
                }
                Err(e) => {
                    icons::show(ui, icons::ui::CLOSE, 12.0, theme::error(dark)).on_hover_text(e);
                }
            }
        }
    });
    changed |= show_meas_expr_modal(ui.ctx(), modal_key, modal_title, expr, channels, params);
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
    channels: &[String],
    params: &[String],
) -> bool {
    let mut changed = false;
    let mut remove_idx = None;
    if !constraints.is_empty() {
        let defaults = [110.0, 260.0, 58.0, 88.0, 88.0];
        let mins = [64.0, 120.0, 50.0, 56.0, 56.0];
        let widths_id = egui::Id::unique((salt, "con_col_widths"));
        let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
        let row_h = table_row_h(ui, 28.0);
        let del_w = 24.0;
        let dark = ui.visuals().dark_mode;
        let header_bg = theme::panel_alt_fill(dark);
        let sep_stroke = Stroke::new(1.0, theme::border_default(dark));
        let total_w: f32 = widths.iter().sum::<f32>() + (widths.len() as f32) * 8.0 + del_w + 8.0;

        egui::ScrollArea::horizontal().id_salt((salt, "con_scroll")).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 0.0;
            egui::Frame::new().fill(header_bg).inner_margin(egui::Margin::symmetric(4, 3)).show(ui, |ui| {
                ui.set_min_width(total_w);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    for (ci, title) in ["Name", "Expression", "Op", "Limit", "Tol"].iter().enumerate() {
                        table_cell(ui, widths[ci], row_h, |ui| {
                            ui.label(theme::medium(*title).color(theme::ink_secondary(dark)));
                        });
                        col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                    }
                    table_cell(ui, del_w, row_h, |_| {});
                });
            });
            let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
            ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

            for (i, con) in constraints.iter_mut().enumerate() {
                if i > 0 {
                    table_row_divider(ui, total_w, dark);
                }
                let mkey = format!("{salt}_con_{i}_{}", con.name);
                let mtitle = format!("Constraint {}", con.name);
                egui::Frame::new().fill(Color32::TRANSPARENT).inner_margin(egui::Margin::symmetric(4, 2)).show(ui, |ui| {
                    ui.set_min_width(total_w);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        let w0 = widths[0];
                        table_cell(ui, w0, row_h, |ui| {
                            changed |= ui
                                .add(
                                    egui::TextEdit::singleline(&mut con.name)
                                        .desired_width((w0 - 6.0).max(40.0))
                                        .hint_text("name"),
                                )
                                .changed();
                        });
                        col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                        let w1 = widths[1];
                        table_cell(ui, w1, row_h, |ui| {
                            changed |= meas_expr_edit(
                                ui,
                                (salt, "con_expr", i),
                                &mkey,
                                &mtitle,
                                &mut con.expr,
                                (w1 - 24.0).max(80.0),
                                "measurement expr",
                                last_target,
                                target_offset + i,
                                channels,
                                params,
                            );
                        });
                        col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                        let w2 = widths[2];
                        table_cell(ui, w2, row_h, |ui| {
                            let op_lbl = |op: CmpOp| match op {
                                CmpOp::Le => "<=",
                                CmpOp::Ge => ">=",
                                CmpOp::Eq => "==",
                            };
                            egui::ComboBox::from_id_salt((salt, "con_op", i))
                                .selected_text(op_lbl(con.op))
                                .width((w2 - 8.0).max(42.0))
                                .show_ui(ui, |ui| {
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
    if ui.button("+ Add constraint").clicked() {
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

/// Focus-aware comma-separated float list buffer keyed by stable identity, syncing back to
/// canonical values whenever unfocused so row deletions / tab switches never leave stale text.
fn synced_f64_list_edit(
    ui: &mut egui::Ui,
    buf_id: egui::Id,
    vals: &mut Vec<f64>,
    width: f32,
    hint: &str,
    allow_empty: bool,
    non_negative: bool,
) -> bool {
    let canonical = vals.iter().map(|v| omp::model::fmt_sci(*v)).collect::<Vec<_>>().join(", ");
    let mut txt = ui.data(|d| d.get_temp::<String>(buf_id)).unwrap_or_else(|| canonical.clone());
    let r = ui.add(egui::TextEdit::singleline(&mut txt).desired_width(width).hint_text(hint));
    let mut changed = false;
    if r.changed() {
        let parsed: Vec<f64> = txt
            .split([',', ';', ' '])
            .filter_map(|s| omp::model::parse_sci(s.trim()))
            .filter(|v| v.is_finite() && (!non_negative || *v >= 0.0))
            .collect();
        if allow_empty || !parsed.is_empty() {
            *vals = parsed;
            changed = true;
        }
        ui.data_mut(|d| d.insert_temp(buf_id, txt));
    } else if !r.has_focus() {
        ui.data_mut(|d| d.insert_temp(buf_id, canonical));
    }
    changed
}

pub(super) fn opt_setup_ui(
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
    let dkey = doc_key(project);
    let channels = project_channel_hints(project);
    let param_names: Vec<String> = project.cases.params.iter().map(|p| p.name.clone()).collect();

    let target_id = egui::Id::unique(("opt_last_expr_target", &dkey));
    let mut last_target = ui.data(|d| d.get_temp::<Option<usize>>(target_id)).unwrap_or(None);

    let dark = ui.visuals().dark_mode;
    egui::ScrollArea::vertical().id_salt("opt_setup_scroll").show(ui, |ui| {
        viewkit::card(
            ui,
            "Optimization and DOE setup",
            Some("Define design variables, scalar measurement objectives, constraints, and solver budget."),
            |ui| {
                let busy = opt_running || mc_running;
                let can_doe = !busy && !opt.vars.is_empty();
                let can_opt = can_doe && !opt.objectives.is_empty();
                ui.horizontal_wrapped(|ui| {
                    let doe_tip = if busy {
                        "A run is already in progress"
                    } else if opt.vars.is_empty() {
                        "Add at least one design variable first"
                    } else {
                        "Sample design space with DOE"
                    };
                    if ui
                        .add_enabled(can_doe, egui::Button::new("Run DOE"))
                        .on_hover_text(doe_tip)
                        .on_disabled_hover_text(doe_tip)
                        .clicked()
                    {
                        action = CaseSetupAction::RunDoe;
                    }
                    let opt_tip = if busy {
                        "A run is already in progress"
                    } else if opt.vars.is_empty() || opt.objectives.is_empty() {
                        "Add at least one design variable and one objective"
                    } else {
                        "Run parametric optimization"
                    };
                    let run_bg = theme::solid_accent_bg(dark);
                    let run_ink = theme::on_solid(run_bg);
                    let run_btn = egui::Button::new(theme::semibold("Run optimization").color(run_ink))
                        .fill(run_bg)
                        .corner_radius(theme::r_sm());
                    if ui
                        .add_enabled(can_opt, run_btn)
                        .on_hover_text(opt_tip)
                        .on_disabled_hover_text(opt_tip)
                        .clicked()
                    {
                        action = CaseSetupAction::RunOptimization;
                    }
                    if had_opt
                        && ui
                            .small_button("Clear setup")
                            .on_hover_text("Remove optimization setup from the project")
                            .clicked()
                    {
                        cleared = true;
                        changed = true;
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
            },
        );
        ui.add_space(theme::SP_SM);

        // Design variables
        section(ui, &format!("Design variables ({})", opt.vars.len()), "Continuous, integer, or discrete parameters bound to case parameters.", |ui| {
            let mut rem = None;
            if !opt.vars.is_empty() {
                let defaults = [136.0, 92.0, 100.0, 220.0, 106.0];
                let mins = [84.0, 64.0, 76.0, 130.0, 72.0];
                let widths_id = egui::Id::unique("opt_vars_col_widths");
                let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                let row_h = table_row_h(ui, 28.0);
                let del_w = 24.0;
                let header_bg = theme::panel_alt_fill(dark);
                let sep_stroke = Stroke::new(1.0, theme::border_default(dark));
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
                                for (ci, title) in ["Parameter", "Unit", "Kind", "Bounds / values", "Initial"].iter().enumerate() {
                                    table_cell(ui, widths[ci], row_h, |ui| {
                                        ui.label(theme::medium(*title).color(theme::ink_secondary(dark)));
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, dv) in opt.vars.iter_mut().enumerate() {
                        if i > 0 {
                            table_row_divider(ui, total_w, dark);
                        }
                        let row_key = format!("{dkey}:opt_dv:{}:{i}", dv.param);
                        egui::Frame::new()
                            .fill(Color32::TRANSPARENT)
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
                                                changed |= numfield::bounded_drag(ui, lo, -1e9, 1e9, |dv| dv).changed();
                                                ui.label("..");
                                                changed |= numfield::bounded_drag(ui, hi, -1e9, 1e9, |dv| dv).changed();
                                                if *hi < *lo {
                                                    *hi = *lo;
                                                }
                                            }
                                            VarKind::Discrete(vals) => {
                                                let buf_id = egui::Id::unique(("opt_disc_buf", &row_key));
                                                changed |= synced_f64_list_edit(
                                                    ui,
                                                    buf_id,
                                                    vals,
                                                    (w3 - 8.0).max(80.0),
                                                    "e.g. 1, 2, 5",
                                                    false,
                                                    false,
                                                );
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
            let new_dv_id = egui::Id::unique(("opt_new_dv_name", &dkey));
            let mut new_dv = ui.data(|d| d.get_temp::<String>(new_dv_id)).unwrap_or_default();
            ui.horizontal_wrapped(|ui| {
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
                if ui.button("+ Add design variable").clicked() {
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
        section(ui, &format!("Objectives ({})", opt.objectives.len()), "Scalar KPIs evaluated from simulation outputs via measurement expressions.", |ui| {
            let mut rem = None;
            if !opt.objectives.is_empty() {
                let defaults = [110.0, 260.0, 152.0, 80.0, 92.0];
                let mins = [64.0, 120.0, 92.0, 56.0, 64.0];
                let widths_id = egui::Id::unique("opt_obj_col_widths");
                let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                let row_h = table_row_h(ui, 28.0);
                let del_w = 24.0;
                let header_bg = theme::panel_alt_fill(dark);
                let sep_stroke = Stroke::new(1.0, theme::border_default(dark));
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
                                for (ci, title) in ["Name", "Measurement expression", "Goal", "Weight", "Unit"].iter().enumerate() {
                                    table_cell(ui, widths[ci], row_h, |ui| {
                                        ui.label(theme::medium(*title).color(theme::ink_secondary(dark)));
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, obj) in opt.objectives.iter_mut().enumerate() {
                        if i > 0 {
                            table_row_divider(ui, total_w, dark);
                        }
                        let mkey = format!("opt_obj_{i}_{}", obj.name);
                        let mtitle = format!("Objective {}", obj.name);
                        egui::Frame::new()
                            .fill(Color32::TRANSPARENT)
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
                                        changed |= meas_expr_edit(
                                            ui,
                                            ("opt_obj_expr", i),
                                            &mkey,
                                            &mtitle,
                                            &mut obj.expr,
                                            (w1 - 24.0).max(80.0),
                                            "e.g. max(\"Body.z\")",
                                            &mut last_target,
                                            i,
                                            &channels,
                                            &param_names,
                                        );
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
            if ui.button("+ Add objective").clicked() {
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
            changed |= constraint_table_ui(ui, "opt", &mut opt.constraints, &mut last_target, 1000, &channels, &param_names);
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

        // Solver & budget settings
        section(ui, "Solver and budget settings", "Method selection, DOE sampler, parallelism, gradients, surrogates, and RDO.", |ui| {
            egui::Grid::new("opt_settings_grid").num_columns(4).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Method");
                egui::ComboBox::from_id_salt("opt_method")
                    .selected_text(opt_method_label(opt.settings.method))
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
                            changed |= ui.selectable_value(&mut opt.settings.method, m, opt_method_label(m)).changed();
                        }
                    });
                ui.label("DOE sampler");
                egui::ComboBox::from_id_salt("opt_doe_sampler")
                    .selected_text(doe_sampler_label(opt.settings.doe_sampler))
                    .show_ui(ui, |ui| {
                        for s in [DoeSampler::MaximinLhs, DoeSampler::Sobol, DoeSampler::Halton, DoeSampler::Ccd] {
                            changed |= ui.selectable_value(&mut opt.settings.doe_sampler, s, doe_sampler_label(s)).changed();
                        }
                    });
                ui.end_row();

                ui.label("DOE samples");
                changed |= numfield::bounded_drag(ui, &mut opt.settings.doe_samples, 1.0, 10000.0, |dv| dv).changed();
                ui.label("Max evals");
                changed |= numfield::bounded_drag(ui, &mut opt.settings.max_evals, 1.0, 100000.0, |dv| dv).changed();
                ui.end_row();

                ui.label("Max wall [s]");
                changed |= num_edit_range(ui, &mut opt.settings.max_wall_s, 1.0, 1e6);
                ui.label("Batch size (0=auto)");
                changed |= numfield::bounded_drag(ui, &mut opt.settings.batch_size, 0.0, 256.0, |dv| dv).changed();
                ui.end_row();

                ui.label("Seed");
                changed |= numfield::bounded_drag(ui, &mut opt.settings.seed, 0.0, 4_294_967_295.0, |dv| dv).changed();
                ui.label("Gradient mode");
                egui::ComboBox::from_id_salt("opt_grad_mode")
                    .selected_text(grad_mode_label(opt.settings.use_gradients))
                    .show_ui(ui, |ui| {
                        for g in [GradMode::Auto, GradMode::On, GradMode::Off] {
                            changed |= ui.selectable_value(&mut opt.settings.use_gradients, g, grad_mode_label(g)).changed();
                        }
                    });
                ui.end_row();

                ui.label("Surrogate");
                egui::ComboBox::from_id_salt("opt_surrogate")
                    .selected_text(surrogate_kind_label(opt.settings.surrogate.kind))
                    .show_ui(ui, |ui| {
                        for k in [
                            SurrogateKind::GpMatern52,
                            SurrogateKind::Pce,
                            SurrogateKind::Rbf,
                            SurrogateKind::MlpPinn,
                        ] {
                            changed |= ui.selectable_value(&mut opt.settings.surrogate.kind, k, surrogate_kind_label(k)).changed();
                        }
                    });
                ui.label("RDO σ weight");
                ui.horizontal_wrapped(|ui| {
                    changed |= num_edit_range(ui, &mut opt.settings.rdo_sigma_weight, 0.0, 20.0);
                    if opt.settings.rdo_sigma_weight > 0.0 {
                        ui.label("samples");
                        changed |= numfield::bounded_drag(ui, &mut opt.settings.rdo_samples, 2.0, 512.0, |dv| dv).changed();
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

pub(super) fn mc_setup_ui(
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
    let dkey = doc_key(project);
    let channels = project_channel_hints(project);
    let param_names: Vec<String> = project.cases.params.iter().map(|p| p.name.clone()).collect();

    let target_id = egui::Id::unique(("mc_last_expr_target", &dkey));
    let mut last_target = ui.data(|d| d.get_temp::<Option<usize>>(target_id)).unwrap_or(None);

    let dark = ui.visuals().dark_mode;
    egui::ScrollArea::vertical().id_salt("mc_setup_scroll").show(ui, |ui| {
        viewkit::card(
            ui,
            "Monte Carlo uncertainty quantification",
            Some("Specify uncertain input distributions, copula correlations, output KPIs, and reliability settings."),
            |ui| {
                let busy = opt_running || mc_running;
                let can_mc = !busy && !mc.vars.is_empty();
                ui.horizontal_wrapped(|ui| {
                    let tip = if busy {
                        "A run is already in progress"
                    } else if mc.vars.is_empty() {
                        "Add at least one uncertain variable first"
                    } else {
                        "Run Monte Carlo UQ study"
                    };
                    let run_bg = theme::solid_accent_bg(dark);
                    let run_ink = theme::on_solid(run_bg);
                    let run_btn = egui::Button::new(theme::semibold("Run Monte Carlo").color(run_ink))
                        .fill(run_bg)
                        .corner_radius(theme::r_sm());
                    if ui
                        .add_enabled(can_mc, run_btn)
                        .on_hover_text(tip)
                        .on_disabled_hover_text(tip)
                        .clicked()
                    {
                        action = CaseSetupAction::RunMonteCarlo;
                    }
                    if had_mc
                        && ui
                            .small_button("Clear setup")
                            .on_hover_text("Remove Monte Carlo setup from the project")
                            .clicked()
                    {
                        cleared = true;
                        changed = true;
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
            },
        );
        ui.add_space(theme::SP_SM);

        // Uncertain variables
        section(ui, &format!("Uncertain variables ({})", mc.vars.len()), "Marginal probability distributions over case parameters.", |ui| {
            let mut rem = None;
            if !mc.vars.is_empty() {
                let defaults = [136.0, 92.0, 144.0, 300.0];
                let mins = [84.0, 64.0, 100.0, 150.0];
                let widths_id = egui::Id::unique("mc_vars_col_widths");
                let mut widths = load_col_widths(ui, widths_id, &defaults, &mins);
                let row_h = table_row_h(ui, 28.0);
                let del_w = 24.0;
                let header_bg = theme::panel_alt_fill(dark);
                let sep_stroke = Stroke::new(1.0, theme::border_default(dark));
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
                                for (ci, title) in ["Parameter", "Unit", "Distribution", "Parameters"].iter().enumerate() {
                                    table_cell(ui, widths[ci], row_h, |ui| {
                                        ui.label(theme::medium(*title).color(theme::ink_secondary(dark)));
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, uv) in mc.vars.iter_mut().enumerate() {
                        if i > 0 {
                            table_row_divider(ui, total_w, dark);
                        }
                        let row_key = format!("{dkey}:mc_uv:{}:{i}", uv.param);
                        egui::Frame::new()
                            .fill(Color32::TRANSPARENT)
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
                                        egui::ComboBox::from_id_salt(("mc_dist_fam", i)).selected_text(cur_fam).width((w2 - 8.0).max(90.0)).show_ui(ui, |ui| {
                                            for f in ["Normal", "Truncated Normal", "Log-Normal", "Uniform", "Triangular", "Weibull", "Beta", "Empirical"] {
                                                ui.selectable_value(&mut next_fam, f, f);
                                            }
                                        });
                                        if next_fam != cur_fam {
                                            uv.dist = match next_fam {
                                                "Normal" => Distribution::Normal { mean: 1.0, std: 0.1 },
                                                "Truncated Normal" => Distribution::TruncatedNormal { mean: 1.0, std: 0.1, lo: 0.5, hi: 1.5 },
                                                "Log-Normal" => Distribution::LogNormal { mu_ln: 0.0, sigma_ln: 0.2 },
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
                                                let vw = ((w3 - 76.0) * 0.58).max(60.0);
                                                let ww = ((w3 - 76.0) * 0.42).max(48.0);
                                                ui.label("vals");
                                                changed |= synced_f64_list_edit(
                                                    ui,
                                                    egui::Id::unique(("mc_emp_v", &row_key)),
                                                    values,
                                                    vw,
                                                    "e.g. 0, 0.5, 1",
                                                    false,
                                                    false,
                                                );
                                                ui.label("wts");
                                                changed |= synced_f64_list_edit(
                                                    ui,
                                                    egui::Id::unique(("mc_emp_w", &row_key)),
                                                    weights,
                                                    ww,
                                                    "equal",
                                                    true,
                                                    true,
                                                );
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
            let new_uv_id = egui::Id::unique(("mc_new_uv_name", &dkey));
            let mut new_uv = ui.data(|d| d.get_temp::<String>(new_uv_id)).unwrap_or_default();
            ui.horizontal_wrapped(|ui| {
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
                if ui.button("+ Add uncertain variable").clicked() {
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
                let row_h = table_row_h(ui, 28.0);
                let del_w = 24.0;
                let header_bg = theme::panel_alt_fill(dark);
                let sep_stroke = Stroke::new(1.0, theme::border_default(dark));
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
                                        ui.label(theme::medium(*title).color(theme::ink_secondary(dark)));
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, (a, b, rho)) in mc.correlations.pairs.iter_mut().enumerate() {
                        if i > 0 {
                            table_row_divider(ui, total_w, dark);
                        }
                        egui::Frame::new()
                            .fill(Color32::TRANSPARENT)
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
            if ui.add_enabled(can_corr, egui::Button::new("+ Add correlation")).clicked() {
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
                let row_h = table_row_h(ui, 28.0);
                let del_w = 24.0;
                let header_bg = theme::panel_alt_fill(dark);
                let sep_stroke = Stroke::new(1.0, theme::border_default(dark));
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
                                for (ci, title) in ["Name", "Measurement expression", "Unit", "LSL", "USL"].iter().enumerate() {
                                    table_cell(ui, widths[ci], row_h, |ui| {
                                        ui.label(theme::medium(*title).color(theme::ink_secondary(dark)));
                                    });
                                    col_resize_handle(ui, &mut widths[ci], mins[ci], defaults[ci], row_h, true);
                                }
                                table_cell(ui, del_w, row_h, |_| {});
                            });
                        });
                    let (sep_r, _) = ui.allocate_exact_size(egui::Vec2::new(total_w, 1.0), egui::Sense::hover());
                    ui.painter().line_segment([sep_r.left_center(), sep_r.right_center()], sep_stroke);

                    for (i, out) in mc.outputs.iter_mut().enumerate() {
                        if i > 0 {
                            table_row_divider(ui, total_w, dark);
                        }
                        let mkey = format!("mc_out_{i}_{}", out.name);
                        let mtitle = format!("MC output {}", out.name);
                        egui::Frame::new()
                            .fill(Color32::TRANSPARENT)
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
                                        changed |= meas_expr_edit(
                                            ui,
                                            ("mc_out_expr", i),
                                            &mkey,
                                            &mtitle,
                                            &mut out.expr,
                                            (w1 - 24.0).max(80.0),
                                            "e.g. max(\"Body.z\")",
                                            &mut last_target,
                                            i,
                                            &channels,
                                            &param_names,
                                        );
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
            if ui.button("+ Add output").clicked() {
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
        section(ui, &format!("Reliability constraints ({})", mc.constraints.len()), "Samples violating any constraint count toward failure probability Pf.", |ui| {
            changed |= constraint_table_ui(ui, "mc", &mut mc.constraints, &mut last_target, 1000, &channels, &param_names);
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

        // MC settings
        section(ui, "Sampling and surrogate settings", "Sampler, sample count, PCE/GP surrogate acceleration, Sobol sensitivity, and waveform envelopes.", |ui| {
            egui::Grid::new("mc_settings_grid").num_columns(4).spacing([12.0, 6.0]).show(ui, |ui| {
                ui.label("Sampler");
                egui::ComboBox::from_id_salt("mc_sampler")
                    .selected_text(mc_sampler_label(mc.settings.sampler))
                    .show_ui(ui, |ui| {
                        for s in [McSampler::Sobol, McSampler::Lhs, McSampler::Plain] {
                            changed |= ui.selectable_value(&mut mc.settings.sampler, s, mc_sampler_label(s)).changed();
                        }
                    });
                ui.label("Samples (N)");
                changed |= numfield::bounded_drag(ui, &mut mc.settings.n_samples, 4.0, 100000.0, |dv| dv).changed();
                ui.end_row();

                ui.label("Seed");
                changed |= numfield::bounded_drag(ui, &mut mc.settings.seed, 0.0, 4_294_967_295.0, |dv| dv).changed();
                ui.label("Max wall [s]");
                changed |= num_edit_range(ui, &mut mc.settings.max_wall_s, 1.0, 1e6);
                ui.end_row();

                changed |= ui.checkbox(&mut mc.settings.use_surrogate, "Use surrogate").changed();
                ui.horizontal(|ui| {
                    ui.add_enabled_ui(mc.settings.use_surrogate, |ui| {
                        ui.label("Train N");
                        changed |= numfield::bounded_drag(ui, &mut mc.settings.surrogate_train_samples, 4.0, 5000.0, |dv| dv).changed();
                    });
                });
                ui.label("Surrogate kind");
                ui.add_enabled_ui(mc.settings.use_surrogate, |ui| {
                    egui::ComboBox::from_id_salt("mc_surr_kind")
                        .selected_text(surrogate_kind_label(mc.settings.surrogate_kind))
                        .show_ui(ui, |ui| {
                            for k in [SurrogateKind::Pce, SurrogateKind::GpMatern52, SurrogateKind::Rbf, SurrogateKind::MlpPinn] {
                                changed |= ui.selectable_value(&mut mc.settings.surrogate_kind, k, surrogate_kind_label(k)).changed();
                            }
                        });
                });
                ui.end_row();

                changed |= ui.checkbox(&mut mc.settings.compute_sobol, "Compute Sobol indices").changed();
                ui.label("Tracked channels");
                let ch_id = egui::Id::unique(("mc_tracked_ch_buf", &dkey));
                let canonical = mc.settings.tracked_channels.join(", ");
                let mut ch_txt = ui.data(|d| d.get_temp::<String>(ch_id)).unwrap_or_else(|| canonical.clone());
                let ch_resp = ui.add(egui::TextEdit::singleline(&mut ch_txt).desired_width(220.0).hint_text("e.g. Body.z, Motor.torque"));
                if ch_resp.changed() {
                    mc.settings.tracked_channels = ch_txt
                        .split([',', ';'])
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    changed = true;
                    ui.data_mut(|d| d.insert_temp(ch_id, ch_txt));
                } else if !ch_resp.has_focus() {
                    ui.data_mut(|d| d.insert_temp(ch_id, canonical));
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
