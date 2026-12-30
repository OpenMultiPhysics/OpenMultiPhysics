//! Optimization, DOE, and Monte Carlo UQ setup sub-tabs inside Case Setup.

use super::super::{icons, numfield, theme, viewkit};
use super::case_setup::{
    col_resize_handle, expression_overview, load_col_widths, table_cell, table_row_h,
};
use super::expr_editor::{num_edit, num_edit_range, open_expr_modal, show_meas_expr_modal, unit_edit_w};
use eframe::egui::{self, Color32, RichText, Stroke};
use omp::library::{self, ParamKind};
use omp::model::{CaseParam, Project, Value};
use omp::opt::kpi::check_measurement_expr;
use omp::opt::schema::{
    CmpOp, Constraint, DesignVar, Distribution, DoeSampler, GradMode, McOutputSpec, McSampler, McSetup, Objective,
    OptGoal, OptMethod, OptSetup, SurrogateKind, UncertainVar, VarKind,
};
use omp::run::CaseResult;
use std::collections::{BTreeSet, HashSet};
use std::path::PathBuf;

/// Actions emitted by [`opt_setup_ui`] and [`mc_setup_ui`] for the host workspace to execute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptSetupAction {
    pub changed: bool,
    pub run_opt: bool,
    pub run_doe: bool,
    pub run_mc: bool,
    pub open_cases: bool,
}

fn doc_key(doc_id: u64) -> String {
    format!("doc_{doc_id}")
}

fn format_channel_spec(comp: &str, ch: &str) -> String {
    // omp::opt::kpi::resolve_channel splits on " / ", ".", or "/" (not " | ").
    // Prefer "Comp.ch" when unambiguous, and fall back to "Comp / ch" if either side contains '.'.
    if comp.contains('.') || ch.contains('.') {
        format!("{comp} / {ch}")
    } else {
        format!("{comp}.{ch}")
    }
}

fn sanitize_param_ident(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() {
        "p".to_string()
    } else if out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("p_{out}")
    } else {
        out
    }
}

fn unique_case_param_name(project: &Project, comp_name: &str, attr_key: &str) -> String {
    let base = sanitize_param_ident(&format!("{comp_name}_{attr_key}"));
    let exists = |n: &str| {
        project.cases.params.iter().any(|p| p.name == n)
            || project.cases.choice_params.iter().any(|p| p.name == n)
    };
    if !exists(&base) {
        return base;
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{base}_{k}");
        if !exists(&cand) {
            return cand;
        }
        k += 1;
    }
}

/// Menu listing components and their numeric attributes; returns `(comp_id, attr_key, unit, nominal)`.
fn bind_attr_menu(ui: &mut egui::Ui, project: &Project) -> Option<(u32, String, String, f64)> {
    let mut picked = None;
    ui.menu_button("Bind component attribute…", |ui| {
        if project.components.is_empty() {
            ui.label(RichText::new("No components in the model.").small().weak());
            return;
        }
        let mut comps: Vec<_> = project.components.iter().collect();
        comps.sort_by(|a, b| a.name.cmp(&b.name));
        egui::ScrollArea::vertical().max_height(260.0).show(ui, |ui| {
            let mut any_comp = false;
            for c in comps {
                let Some(def) = library::def(&c.kind) else { continue };
                let attrs: Vec<_> = def
                    .params
                    .iter()
                    .filter(|p| matches!(p.kind, ParamKind::Num(_) | ParamKind::Int))
                    .collect();
                if attrs.is_empty() {
                    continue;
                }
                any_comp = true;
                ui.menu_button(&c.name, |ui| {
                    egui::ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                        for p in attrs {
                            let (nominal, unit) = match c.params.get(p.key).unwrap_or(&p.default) {
                                Value::Num(v) => (*v, match p.kind { ParamKind::Num(u) => u, _ => "" }),
                                Value::Int(i) => (*i as f64, ""),
                                _ => match &p.default {
                                    Value::Num(v) => (*v, match p.kind { ParamKind::Num(u) => u, _ => "" }),
                                    Value::Int(i) => (*i as f64, ""),
                                    _ => (1.0, ""),
                                },
                            };
                            let lbl = if p.label.is_empty() { p.key } else { p.label };
                            let txt = if unit.is_empty() {
                                format!("{lbl} ({nominal})")
                            } else {
                                format!("{lbl} ({nominal} {unit})")
                            };
                            if ui.button(txt).on_hover_text(format!("{}.{}", c.name, p.key)).clicked() {
                                picked = Some((c.id, p.key.to_string(), unit.to_string(), nominal));
                                ui.close();
                            }
                        }
                    });
                });
            }
            if !any_comp {
                ui.label(RichText::new("No numeric attributes available.").small().weak());
            }
        });
    });
    picked
}

fn bind_component_attr(project: &mut Project, comp_id: u32, key: &str, unit: &str, nominal: f64) -> String {
    let comp_name = project
        .components
        .iter()
        .find(|c| c.id == comp_id)
        .map(|c| c.name.clone())
        .unwrap_or_else(|| format!("comp{comp_id}"));
    let pname = unique_case_param_name(project, &comp_name, key);
    let n_cases = project.cases.cases.len().max(1);
    project.cases.params.push(CaseParam {
        name: pname.clone(),
        unit: unit.to_string(),
        description: format!("{comp_name}.{key}"),
        values: vec![nominal; n_cases],
    });
    project.set(comp_id, key, Value::Param(pname.clone()));
    pname
}

fn referenced_expr_params(project: &Project) -> BTreeSet<String> {
    let mut refs = BTreeSet::new();
    for site in project.expr_sites() {
        let trimmed = site.text.trim();
        if !trimmed.is_empty() {
            refs.insert(trimmed.to_string());
        }
        for name in omp::expr::names(&site.text) {
            refs.insert(name);
        }
    }
    refs
}

fn inline_error_badge(ui: &mut egui::Ui, msg: &str) {
    let dark = ui.visuals().dark_mode;
    icons::show(ui, icons::ui::WARNING, 12.0, theme::error(dark)).on_hover_text(msg);
}

fn inline_warn_badge(ui: &mut egui::Ui, msg: &str) {
    let dark = ui.visuals().dark_mode;
    icons::show(ui, icons::ui::WARNING, 12.0, theme::warn(dark)).on_hover_text(msg);
}

fn validate_var_kind(kind: &VarKind) -> Option<String> {
    match kind {
        VarKind::Continuous { lo, hi, log_scale } => {
            if !lo.is_finite() || !hi.is_finite() {
                return Some("Bounds must be finite numbers.".into());
            }
            if *lo >= *hi {
                return Some(format!("Lower bound ({lo}) must be strictly less than upper bound ({hi})."));
            }
            if *log_scale && *lo <= 0.0 {
                return Some("Log scale requires lower bound > 0.".into());
            }
            None
        }
        VarKind::Integer { lo, hi } => {
            if *lo >= *hi {
                return Some(format!("Lower bound ({lo}) must be strictly less than upper bound ({hi})."));
            }
            None
        }
        VarKind::Discrete(vals) => {
            if vals.is_empty() {
                return Some("Discrete variable needs at least one value.".into());
            }
            if vals.iter().any(|v| !v.is_finite()) {
                return Some("Discrete values must all be finite.".into());
            }
            None
        }
    }
}

fn validate_distribution(dist: &Distribution) -> Option<String> {
    match dist {
        Distribution::Normal { mean, std } => {
            if !mean.is_finite() || !std.is_finite() {
                return Some("Normal parameters must be finite.".into());
            }
            if *std <= 0.0 {
                return Some("Normal std (σ) must be > 0.".into());
            }
            None
        }
        Distribution::TruncatedNormal { mean, std, lo, hi } => {
            if !mean.is_finite() || !std.is_finite() || !lo.is_finite() || !hi.is_finite() {
                return Some("Truncated Normal parameters must be finite.".into());
            }
            if *std <= 0.0 {
                return Some("Truncated Normal std (σ) must be > 0.".into());
            }
            if *lo >= *hi {
                return Some(format!("Truncation bounds must satisfy lo ({lo}) < hi ({hi})."));
            }
            None
        }
        Distribution::LogNormal { mu_ln, sigma_ln } => {
            if !mu_ln.is_finite() || !sigma_ln.is_finite() {
                return Some("Log-Normal parameters must be finite.".into());
            }
            if *sigma_ln <= 0.0 {
                return Some("Log-Normal σ_ln must be > 0.".into());
            }
            None
        }
        Distribution::Uniform { lo, hi } => {
            if !lo.is_finite() || !hi.is_finite() {
                return Some("Uniform bounds must be finite.".into());
            }
            if *lo >= *hi {
                return Some(format!("Uniform requires lo ({lo}) < hi ({hi})."));
            }
            None
        }
        Distribution::Triangular { lo, mode, hi } => {
            if !lo.is_finite() || !mode.is_finite() || !hi.is_finite() {
                return Some("Triangular parameters must be finite.".into());
            }
            if *lo >= *hi {
                return Some(format!("Triangular requires lo ({lo}) < hi ({hi})."));
            }
            if *mode < *lo || *mode > *hi {
                return Some(format!("Triangular mode ({mode}) must lie in [{lo}, {hi}]."));
            }
            None
        }
        Distribution::Weibull { shape, scale } => {
            if !shape.is_finite() || !scale.is_finite() {
                return Some("Weibull parameters must be finite.".into());
            }
            if *shape <= 0.0 {
                return Some("Weibull shape (k) must be > 0.".into());
            }
            if *scale <= 0.0 {
                return Some("Weibull scale (λ) must be > 0.".into());
            }
            None
        }
        Distribution::Beta { alpha, beta, lo, hi } => {
            if !alpha.is_finite() || !beta.is_finite() || !lo.is_finite() || !hi.is_finite() {
                return Some("Beta parameters must be finite.".into());
            }
            if *alpha <= 0.0 || *beta <= 0.0 {
                return Some("Beta shape parameters α and β must be > 0.".into());
            }
            if *lo >= *hi {
                return Some(format!("Beta requires lo ({lo}) < hi ({hi})."));
            }
            None
        }
        Distribution::Empirical { values, weights } => {
            if values.is_empty() {
                return Some("Empirical distribution needs at least one sample value.".into());
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Some("Empirical values must be finite.".into());
            }
            if !weights.is_empty() {
                if weights.len() != values.len() {
                    return Some(format!(
                        "Empirical weights count ({}) must match values count ({}) or be empty.",
                        weights.len(),
                        values.len()
                    ));
                }
                if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
                    return Some("Empirical weights must be finite and non-negative.".into());
                }
                if weights.iter().sum::<f64>() <= 0.0 {
                    return Some("Empirical weights must sum to > 0.".into());
                }
            }
            None
        }
    }
}

/// Extract `(center, spread)` from a distribution so switching families preserves nominal scale.
fn dist_nominal_scale(d: &Distribution) -> (f64, f64) {
    let (center, spread) = match d {
        Distribution::Normal { mean, std } | Distribution::TruncatedNormal { mean, std, .. } => (*mean, *std),
        Distribution::LogNormal { mu_ln, sigma_ln } => {
            let m = mu_ln.exp();
            (m, (m * sigma_ln).abs())
        }
        Distribution::Uniform { lo, hi } | Distribution::Beta { lo, hi, .. } => (0.5 * (lo + hi), 0.5 * (hi - lo)),
        Distribution::Triangular { lo, mode, hi } => (*mode, 0.25 * (hi - lo)),
        Distribution::Weibull { scale, .. } => (*scale, 0.3 * scale.abs()),
        Distribution::Empirical { values, .. } if !values.is_empty() => {
            let n = values.len() as f64;
            let mean = values.iter().sum::<f64>() / n;
            let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
            (mean, var.sqrt())
        }
        Distribution::Empirical { .. } => (1.0, 0.1),
    };
    let c = if center.is_finite() { center } else { 1.0 };
    let s = if spread.is_finite() && spread > 0.0 {
        spread
    } else {
        (0.05 * c.abs()).max(1e-3)
    };
    (c, s)
}

fn dist_with_nominal(family: &str, center: f64, spread: f64) -> Distribution {
    let s = spread.max(1e-9);
    match family {
        "Normal" => Distribution::Normal { mean: center, std: s },
        "Truncated Normal" => Distribution::TruncatedNormal {
            mean: center,
            std: s,
            lo: center - 3.0 * s,
            hi: center + 3.0 * s,
        },
        "Log-Normal" => {
            let pos = if center > 0.0 { center } else { s.max(1e-3) };
            let cv = (s / pos).clamp(1e-3, 5.0);
            let sigma_ln = (1.0 + cv * cv).ln().sqrt();
            let mu_ln = pos.ln() - 0.5 * sigma_ln * sigma_ln;
            Distribution::LogNormal { mu_ln, sigma_ln }
        }
        "Uniform" => Distribution::Uniform { lo: center - s, hi: center + s },
        "Triangular" => Distribution::Triangular { lo: center - 2.0 * s, mode: center, hi: center + 2.0 * s },
        "Weibull" => {
            let scale = if center > 0.0 { center } else { s.max(1e-3) };
            Distribution::Weibull { shape: 2.0, scale }
        }
        "Beta" => Distribution::Beta { alpha: 2.0, beta: 2.0, lo: center - 2.0 * s, hi: center + 2.0 * s },
        _ => Distribution::Empirical { values: vec![center - s, center, center + s], weights: vec![] },
    }
}

fn opt_readiness_error(opt: &OptSetup, is_doe: bool) -> Option<String> {
    if opt.vars.is_empty() {
        return Some("Add at least one design variable first.".into());
    }
    for dv in &opt.vars {
        if dv.param.trim().is_empty() {
            return Some("Every design variable needs a parameter name.".into());
        }
        if let Some(err) = validate_var_kind(&dv.kind) {
            return Some(format!("Variable '{}': {err}", dv.param));
        }
    }
    if !is_doe && opt.objectives.is_empty() {
        return Some("Optimization needs at least one objective (or run DOE).".into());
    }
    for obj in &opt.objectives {
        if obj.expr.trim().is_empty() {
            if !is_doe {
                return Some(format!("Objective '{}' has an empty measurement expression.", obj.name));
            }
        } else if let Err(e) = check_measurement_expr(&obj.expr) {
            return Some(format!("Objective '{}' expression invalid: {e}", obj.name));
        }
    }
    for con in &opt.constraints {
        if con.expr.trim().is_empty() {
            return Some(format!("Constraint '{}' has an empty measurement expression.", con.name));
        }
        if let Err(e) = check_measurement_expr(&con.expr) {
            return Some(format!("Constraint '{}' expression invalid: {e}", con.name));
        }
    }
    if is_doe && opt.settings.doe_samples < 1 {
        return Some("DOE samples must be at least 1.".into());
    }
    None
}

fn mc_readiness_error(mc: &McSetup) -> Option<String> {
    if mc.vars.is_empty() {
        return Some("Add at least one uncertain variable first.".into());
    }
    let mut names = HashSet::new();
    for uv in &mc.vars {
        let p = uv.param.trim();
        if p.is_empty() {
            return Some("Every uncertain variable needs a parameter name.".into());
        }
        if !names.insert(p) {
            return Some(format!("Duplicate uncertain variable '{p}'."));
        }
        if let Some(err) = validate_distribution(&uv.dist) {
            return Some(format!("Variable '{p}': {err}"));
        }
    }
    for (a, b, rho) in &mc.correlations.pairs {
        if a == b {
            return Some(format!("Variable '{a}' cannot be correlated with itself."));
        }
        if !names.contains(a.as_str()) || !names.contains(b.as_str()) {
            return Some(format!("Correlation pair ({a}, {b}) references a missing uncertain variable."));
        }
        if !rho.is_finite() || rho.abs() >= 1.0 {
            return Some(format!("Correlation ({a}, {b}) must have |ρ| < 1."));
        }
    }
    for out in &mc.outputs {
        if out.expr.trim().is_empty() {
            return Some(format!("Output '{}' has an empty measurement expression.", out.name));
        }
        if let Err(e) = check_measurement_expr(&out.expr) {
            return Some(format!("Output '{}' expression invalid: {e}", out.name));
        }
        if let (Some(lsl), Some(usl)) = (out.lsl, out.usl)
            && lsl >= usl
        {
            return Some(format!("Output '{}': LSL ({lsl}) must be strictly less than USL ({usl}).", out.name));
        }
    }
    for con in &mc.constraints {
        if con.expr.trim().is_empty() {
            return Some(format!("Constraint '{}' has an empty measurement expression.", con.name));
        }
        if let Err(e) = check_measurement_expr(&con.expr) {
            return Some(format!("Constraint '{}' expression invalid: {e}", con.name));
        }
    }
    if mc.outputs.is_empty() && mc.constraints.is_empty() && mc.settings.tracked_channels.is_empty() {
        return Some("Add at least one output KPI, reliability constraint, or tracked channel.".into());
    }
    None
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
        SurrogateKind::MlpPinn => "Physics-Informed Neural Network (PINN)",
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

fn project_channel_hints(project: &Project, results: &[CaseResult]) -> (Vec<String>, Vec<String>) {
    let mut channels = BTreeSet::new();
    let mut metrics = BTreeSet::new();

    // 1. Real channels and metrics from completed simulation results.
    for res in results {
        for ch in &res.channels {
            channels.insert(format_channel_spec(&ch.comp, &ch.name));
        }
        for (comp, mname, _, _) in &res.metrics {
            metrics.insert(format!("metric(\"{comp}\", \"{mname}\")"));
        }
    }

    // 2. Before the first run, query real per-kind channel names from omp::mcp::channels::channels_of.
    if channels.is_empty() {
        for c in &project.components {
            if let Some(ch_list) = omp::mcp::channels::channels_of(&c.kind) {
                for (ch_name, _) in ch_list {
                    channels.insert(format_channel_spec(&c.name, &ch_name));
                }
            }
        }
    }

    if let Some(mc) = &project.mc {
        for ch in &mc.settings.tracked_channels {
            if !ch.trim().is_empty() {
                channels.insert(ch.trim().to_string());
            }
        }
    }

    (channels.into_iter().collect(), metrics.into_iter().collect())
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

fn quick_insert_chips(
    ui: &mut egui::Ui,
    project: &Project,
    channels: &[String],
    metrics: &[String],
    insert_out: &mut Option<String>,
) {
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
        if !channels.is_empty() {
            ui.menu_button("Channels ▾", |ui| {
                egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                    for ch in channels {
                        if ui.button(format!("max(\"{ch}\")")).clicked() {
                            *insert_out = Some(format!("max(\"{ch}\")"));
                            ui.close();
                        }
                    }
                });
            });
        }
        if !metrics.is_empty() {
            ui.menu_button("Metrics ▾", |ui| {
                egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                    for m in metrics {
                        if ui.button(m).clicked() {
                            *insert_out = Some(m.clone());
                            ui.close();
                        }
                    }
                });
            });
        }
        if !project.components.is_empty() {
            ui.menu_button("Components ▾", |ui| {
                egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                    for c in &project.components {
                        let comp_prefix = format!("{}.", c.name);
                        let comp_slash = format!("{} / ", c.name);
                        let comp_chs: Vec<&String> = channels
                            .iter()
                            .filter(|ch| ch.starts_with(&comp_prefix) || ch.starts_with(&comp_slash))
                            .collect();
                        if !comp_chs.is_empty() {
                            ui.menu_button(&c.name, |ui| {
                                egui::ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                                    for ch in comp_chs {
                                        if ui.button(format!("max(\"{ch}\")")).clicked() {
                                            *insert_out = Some(format!("max(\"{ch}\")"));
                                            ui.close();
                                        }
                                    }
                                    if ui.button(format!("metric(\"{}\", \"\")", c.name)).clicked() {
                                        *insert_out = Some(format!("metric(\"{}\", \"\")", c.name));
                                        ui.close();
                                    }
                                });
                            });
                        } else if ui
                            .button(format!("metric(\"{}\", \"\")", c.name))
                            .on_hover_text("No known channels yet; run once or enter a metric name")
                            .clicked()
                        {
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
    doc_id: u64,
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
                let mkey = format!("doc{doc_id}_{salt}_con_{i}");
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
                            if viewkit::row_action(ui, icons::ui::TRASH, "Remove constraint").clicked() {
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

/// Number list field ([`numfield::f64_list_edit`]); a list that needs entries keeps its values while the text is
/// blank. True when `vals` changed.
fn float_list(
    ui: &mut egui::Ui,
    id: egui::Id,
    vals: &mut Vec<f64>,
    width: f32,
    tip: &str,
    allow_empty: bool,
) -> bool {
    let before = vals.clone();
    numfield::f64_list_edit(ui, id, vals, width).on_hover_text(tip);
    if !allow_empty && vals.is_empty() {
        vals.clone_from(&before);
    }
    *vals != before
}

/// Title of a setup page with "Clear setup" (`clear_tip`) and the progress of a running study (`running`).
/// Returns `true` when the setup is to be cleared.
fn setup_header(
    ui: &mut egui::Ui,
    title: &str,
    subtitle: &str,
    clear_tip: Option<&str>,
    running: Option<Option<(usize, usize, &str)>>,
) -> bool {
    let mut clear = false;
    viewkit::page_header(ui, title, subtitle);
    if clear_tip.is_none() && running.is_none() {
        return false;
    }
    ui.horizontal_wrapped(|ui| {
        if let Some(tip) = clear_tip {
            clear = ui.small_button("Clear setup").on_hover_text(tip).clicked();
        }
        if let Some(progress) = running {
            ui.spinner();
            if let Some((done, total, stage)) = progress {
                let frac = done as f32 / total.max(1) as f32;
                ui.add(egui::ProgressBar::new(frac).desired_width(180.0).show_percentage());
                ui.label(RichText::new(format!("{stage} ({done}/{total})")).small());
            } else {
                ui.label("Running…");
            }
        }
    });
    ui.add_space(theme::SP_SM);
    clear
}

pub fn opt_setup_ui(
    ui: &mut egui::Ui,
    doc_id: u64,
    project: &mut Project,
    results: &[CaseResult],
    opt_running: bool,
    mc_running: bool,
    opt_progress: Option<(usize, usize, &str)>,
) -> OptSetupAction {
    viewkit::page_column(ui, |ui| opt_setup_page(ui, doc_id, project, results, opt_running, mc_running, opt_progress))
}

fn opt_setup_page(
    ui: &mut egui::Ui,
    doc_id: u64,
    project: &mut Project,
    results: &[CaseResult],
    opt_running: bool,
    _mc_running: bool,
    opt_progress: Option<(usize, usize, &str)>,
) -> OptSetupAction {
    let mut action = OptSetupAction::default();
    let mut changed = false;
    let mut expr_changed = false;
    let mut cleared = false;
    let had_opt = project.opt.is_some();
    if setup_header(
        ui,
        "Optimization",
        "Design variables, objectives, constraints and solver budget.",
        had_opt.then_some("Remove the optimization setup from the project"),
        opt_running.then_some(opt_progress),
    ) {
        cleared = true;
        changed = true;
    }
    let mut opt = project.opt.clone().unwrap_or_default();
    let dkey = doc_key(doc_id);
    let (channels, metrics) = project_channel_hints(project, results);
    let param_names: Vec<String> = project.cases.params.iter().map(|p| p.name.clone()).collect();
    let referenced = referenced_expr_params(project);
    let mut bind_req: Option<(u32, String, String, f64)> = None;

    let opt_err = opt_readiness_error(&opt, false);
    let doe_err = opt_readiness_error(&opt, true);
    let dark = ui.visuals().dark_mode;
    ui.horizontal_wrapped(|ui| {
        let acc_bg = theme::solid_accent_bg(dark);
        let acc_ink = theme::on_solid(acc_bg);
        let can_opt = !opt_running && opt_err.is_none();
        let opt_btn = egui::Button::new(theme::semibold("Run Optimization").color(acc_ink))
            .fill(acc_bg)
            .corner_radius(theme::r_sm());
        if ui
            .add_enabled(can_opt, opt_btn)
            .on_disabled_hover_text(if opt_running {
                "An optimization or DOE study is already running."
            } else {
                opt_err.as_deref().unwrap_or("Setup is incomplete.")
            })
            .clicked()
        {
            action.run_opt = true;
        }
        let can_doe = !opt_running && doe_err.is_none();
        if ui
            .add_enabled(can_doe, egui::Button::new("Run DOE"))
            .on_disabled_hover_text(if opt_running {
                "An optimization or DOE study is already running."
            } else {
                doe_err.as_deref().unwrap_or("Setup is incomplete.")
            })
            .clicked()
        {
            action.run_doe = true;
        }
        if ui.button("Case setup →").on_hover_text("Open Case setup to edit case parameters and values").clicked() {
            action.open_cases = true;
        }
    });
    if let Some(err) = &opt_err {
        ui.add_space(2.0);
        ui.label(RichText::new(err).small().color(theme::ink_muted(dark)));
    }
    ui.add_space(theme::SP_XS);

    let target_id = egui::Id::unique(("opt_last_expr_target", &dkey));
    let mut last_target = ui.data(|d| d.get_temp::<Option<usize>>(target_id)).unwrap_or(None);

    egui::ScrollArea::vertical().id_salt("opt_setup_scroll").show(ui, |ui| {

        // Design variables
        section(ui, &format!("Design variables ({})", opt.vars.len()), "Continuous, integer, or discrete parameters bound to case parameters.", |ui| {
            let mut rem = None;
            let mut any_unbound = false;
            if !opt.vars.is_empty() {
                let defaults = [160.0, 92.0, 100.0, 250.0, 106.0];
                let mins = [104.0, 64.0, 76.0, 210.0, 72.0];
                let widths_id = egui::Id::unique("opt_vars_col_widths_v2");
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
                        let row_key = format!("{dkey}:opt_dv:{i}");
                        let is_unbound = !dv.param.trim().is_empty() && !referenced.contains(dv.param.trim());
                        let is_missing_cp = !dv.param.trim().is_empty()
                            && !project.cases.params.iter().any(|cp| cp.name == dv.param.trim());
                        any_unbound |= is_unbound || is_missing_cp;
                        let bound_err = validate_var_kind(&dv.kind);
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
                                        let badge_w = if is_unbound || is_missing_cp { 16.0 } else { 0.0 };
                                        let pick_w = if project.cases.params.is_empty() { 0.0 } else { 26.0 };
                                        changed |= ui.add(egui::TextEdit::singleline(&mut dv.param).desired_width((w0 - pick_w - badge_w - 6.0).max(40.0))).changed();
                                        if is_unbound || is_missing_cp {
                                            let msg = if is_missing_cp {
                                                format!(
                                                    "'{}' is not defined in Case setup and is not referenced by any component attribute expression.",
                                                    dv.param
                                                )
                                            } else {
                                                format!(
                                                    "'{}' is not referenced by any component attribute expression ([{}]). Use \"Bind component attribute…\" or Case setup.",
                                                    dv.param, dv.param
                                                )
                                            };
                                            inline_warn_badge(ui, &msg);
                                        }
                                        if !project.cases.params.is_empty() {
                                            egui::ComboBox::from_id_salt(("opt_dv_pick", i)).selected_text("").width(20.0).show_ui(ui, |ui| {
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
                                            let nominal = dv.initial.unwrap_or(match &dv.kind {
                                                VarKind::Continuous { lo, hi, .. } => 0.5 * (lo + hi),
                                                VarKind::Integer { lo, hi } => 0.5 * (*lo as f64 + *hi as f64),
                                                VarKind::Discrete(vs) => vs.first().copied().unwrap_or(1.0),
                                            });
                                            let (lo, hi) = default_bounds_for(nominal);
                                            dv.kind = match new_kind {
                                                0 => VarKind::Continuous { lo, hi, log_scale: false },
                                                1 => VarKind::Integer { lo: lo.floor() as i64, hi: hi.ceil().max(lo.floor() + 1.0) as i64 },
                                                _ => VarKind::Discrete(vec![lo, nominal, hi]),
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
                                                let can_log = *lo > 0.0 || *log_scale;
                                                ui.add_enabled_ui(can_log, |ui| {
                                                    changed |= ui.checkbox(log_scale, "log").changed();
                                                })
                                                .response
                                                .on_disabled_hover_text("Log scale requires lower bound > 0");
                                            }
                                            VarKind::Integer { lo, hi } => {
                                                changed |= numfield::bounded_drag(ui, lo, -1e9, 1e9, |dv| dv).changed();
                                                ui.label("..");
                                                changed |= numfield::bounded_drag(ui, hi, -1e9, 1e9, |dv| dv).changed();
                                            }
                                            VarKind::Discrete(vals) => {
                                                let buf_id = egui::Id::unique(("opt_disc_buf", &row_key));
                                                let list_w = if bound_err.is_some() { (w3 - 26.0).max(70.0) } else { (w3 - 8.0).max(80.0) };
                                                changed |= float_list(
                                                    ui,
                                                    buf_id,
                                                    vals,
                                                    list_w,
                                                    "Values, e.g. 1, 2, 5",
                                                    false,
                                                );
                                            }
                                        }
                                        if let Some(err) = &bound_err {
                                            inline_error_badge(ui, err);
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
                                        if viewkit::row_action(ui, icons::ui::TRASH, "Remove design variable").clicked() {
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
            if any_unbound {
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    viewkit::status_banner(
                        ui,
                        viewkit::Severity::Warn,
                        "One or more design variables are not referenced in any component attribute expression ([name]).",
                    );
                    if ui.small_button("Case setup →").clicked() {
                        action.open_cases = true;
                    }
                });
            }
            let new_dv_id = egui::Id::unique(("opt_new_dv_name", &dkey));
            let mut new_dv = ui.data(|d| d.get_temp::<String>(new_dv_id)).unwrap_or_default();
            ui.horizontal_wrapped(|ui| {
                ui.add(egui::TextEdit::singleline(&mut new_dv).desired_width(120.0).hint_text("param name"));
                if !project.cases.params.is_empty() {
                    egui::ComboBox::from_id_salt("opt_add_dv_combo").selected_text("from Case setup").show_ui(ui, |ui| {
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
                if let Some(sel) = bind_attr_menu(ui, project) {
                    bind_req = Some(sel);
                }
            });
            ui.data_mut(|d| d.insert_temp(new_dv_id, new_dv));
        });

        // Objectives
        section(ui, &format!("Objectives ({})", opt.objectives.len()), "Scalar KPIs evaluated from simulation outputs via measurement expressions.", |ui| {
            let mut rem = None;
            if !opt.objectives.is_empty() {
                let defaults = [110.0, 260.0, 170.0, 80.0, 92.0];
                let mins = [64.0, 120.0, 145.0, 56.0, 64.0];
                let widths_id = egui::Id::unique("opt_obj_col_widths_v2");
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
                        let mkey = format!("doc{doc_id}_opt_obj_{i}");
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
                                        if viewkit::row_action(ui, icons::ui::TRASH, "Remove objective").clicked() {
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
            changed |= constraint_table_ui(ui, doc_id, "opt", &mut opt.constraints, &mut last_target, 1000, &channels, &param_names);
        });

        let mut snippet = None;
        quick_insert_chips(ui, project, &channels, &metrics, &mut snippet);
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
            viewkit::form_row(ui, "Method", "Optimization algorithm", "", |ui| {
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
            });
            viewkit::form_row(ui, "DOE sampler", "How the initial design points are placed", "", |ui| {
                egui::ComboBox::from_id_salt("opt_doe_sampler")
                    .selected_text(doe_sampler_label(opt.settings.doe_sampler))
                    .show_ui(ui, |ui| {
                        for s in [DoeSampler::MaximinLhs, DoeSampler::Sobol, DoeSampler::Halton, DoeSampler::Ccd] {
                            changed |=
                                ui.selectable_value(&mut opt.settings.doe_sampler, s, doe_sampler_label(s)).changed();
                        }
                    });
            });
            viewkit::form_row(ui, "DOE samples", "Number of design points of the DOE", "", |ui| {
                changed |= numfield::bounded_drag(ui, &mut opt.settings.doe_samples, 1.0, 10000.0, |dv| dv).changed();
            });
            viewkit::form_row(ui, "Max evaluations", "Model runs the optimizer may use", "", |ui| {
                changed |= numfield::bounded_drag(ui, &mut opt.settings.max_evals, 1.0, 100000.0, |dv| dv).changed();
            });
            if opt.settings.doe_samples > opt.settings.max_evals {
                viewkit::status_banner(
                    ui,
                    viewkit::Severity::Warn,
                    &format!(
                        "DOE samples ({}) exceed max evaluations ({}); the optimizer will have no remaining budget after the initial DOE.",
                        opt.settings.doe_samples, opt.settings.max_evals
                    ),
                );
            }
            viewkit::form_row(ui, "Max wall time", "The run stops after this time", "s", |ui| {
                changed |= num_edit_range(ui, &mut opt.settings.max_wall_s, 1.0, 1e6);
            });
            viewkit::form_row(ui, "Batch size", "Designs evaluated together (0 = automatic)", "", |ui| {
                changed |= numfield::bounded_drag(ui, &mut opt.settings.batch_size, 0.0, 256.0, |dv| dv).changed();
            });
            viewkit::form_row(ui, "Seed", "Seed of the random number generator", "", |ui| {
                changed |=
                    numfield::bounded_drag(ui, &mut opt.settings.seed, 0.0, 4_294_967_295.0, |dv| dv).changed();
            });
            viewkit::form_row(ui, "Gradient mode", "Whether gradients of the model are used", "", |ui| {
                egui::ComboBox::from_id_salt("opt_grad_mode")
                    .selected_text(grad_mode_label(opt.settings.use_gradients))
                    .show_ui(ui, |ui| {
                        for g in [GradMode::Auto, GradMode::On, GradMode::Off] {
                            changed |=
                                ui.selectable_value(&mut opt.settings.use_gradients, g, grad_mode_label(g)).changed();
                        }
                    });
            });
            viewkit::form_row(ui, "Surrogate", "Model fitted to the evaluated designs", "", |ui| {
                egui::ComboBox::from_id_salt("opt_surrogate")
                    .selected_text(surrogate_kind_label(opt.settings.surrogate.kind))
                    .show_ui(ui, |ui| {
                        for k in [
                            SurrogateKind::GpMatern52,
                            SurrogateKind::Pce,
                            SurrogateKind::Rbf,
                            SurrogateKind::MlpPinn,
                            SurrogateKind::ExternalOnnx,
                        ] {
                            changed |= ui
                                .selectable_value(&mut opt.settings.surrogate.kind, k, surrogate_kind_label(k))
                                .changed();
                        }
                    });
            });
            if opt.settings.surrogate.kind == SurrogateKind::Pce {
                viewkit::form_row(ui, "PCE degree", "Polynomial chaos expansion total degree", "", |ui| {
                    changed |= numfield::bounded_drag(ui, &mut opt.settings.surrogate.pce_degree, 1.0, 10.0, |dv| dv)
                        .changed();
                });
            }
            if opt.settings.surrogate.kind == SurrogateKind::ExternalOnnx {
                viewkit::form_row(ui, "ONNX model path", "Path to external ONNX surrogate weights", "", |ui| {
                    let mut path_txt = opt
                        .settings
                        .surrogate
                        .onnx_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_default();
                    let w = (ui.available_width() - 78.0).max(80.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut path_txt)
                            .desired_width(w)
                            .hint_text("path/to/surrogate.onnx"),
                    );
                    if resp.changed() {
                        opt.settings.surrogate.onnx_path =
                            if path_txt.trim().is_empty() { None } else { Some(PathBuf::from(path_txt.trim())) };
                        changed = true;
                    }
                    if ui.button("Browse…").clicked()
                        && let Some(p) = rfd::FileDialog::new().add_filter("ONNX model", &["onnx"]).pick_file()
                    {
                        opt.settings.surrogate.onnx_path = Some(p);
                        changed = true;
                    }
                });
                viewkit::status_banner(
                    ui,
                    viewkit::Severity::Info,
                    "External ONNX surrogates are currently used as a reserved hook and fall back to GP (Matérn 5/2) during fitting.",
                );
            }
            let sigma_tip = "Weight of the standard deviation in a robust design optimization (0 = off)";
            viewkit::form_row(ui, "Robustness weight σ", sigma_tip, "", |ui| {
                changed |= num_edit_range(ui, &mut opt.settings.rdo_sigma_weight, 0.0, 20.0);
            });
            if opt.settings.rdo_sigma_weight > 0.0 {
                viewkit::form_row(ui, "Robustness samples", "Samples used to estimate the spread", "", |ui| {
                    changed |=
                        numfield::bounded_drag(ui, &mut opt.settings.rdo_samples, 2.0, 512.0, |dv| dv).changed();
                });
                if project.mc.as_ref().is_none_or(|m| m.vars.is_empty()) {
                    viewkit::status_banner(
                        ui,
                        viewkit::Severity::Warn,
                        "Robustness weight σ > 0 requires uncertain variables in UQ setup; none are currently defined.",
                    );
                }
            }
        });
        expr_changed |= expression_overview(ui, project, "opt", false);
    });

    ui.data_mut(|d| d.insert_temp(target_id, last_target));
    if cleared {
        project.opt = None;
    } else if let Some((comp_id, key, unit, nominal)) = bind_req {
        let pname = bind_component_attr(project, comp_id, &key, &unit, nominal);
        let (lo, hi) = default_bounds_for(nominal);
        opt.vars.push(DesignVar {
            param: pname,
            kind: VarKind::Continuous { lo, hi, log_scale: false },
            unit,
            initial: Some(nominal),
        });
        project.opt = Some(opt);
        changed = true;
    } else if changed {
        project.opt = Some(opt);
    }
    action.changed = changed || expr_changed;
    action
}

pub fn mc_setup_ui(
    ui: &mut egui::Ui,
    doc_id: u64,
    project: &mut Project,
    results: &[CaseResult],
    opt_running: bool,
    mc_running: bool,
    mc_progress: Option<(usize, usize, &str)>,
) -> OptSetupAction {
    viewkit::page_column(ui, |ui| mc_setup_page(ui, doc_id, project, results, opt_running, mc_running, mc_progress))
}

fn mc_setup_page(
    ui: &mut egui::Ui,
    doc_id: u64,
    project: &mut Project,
    results: &[CaseResult],
    _opt_running: bool,
    mc_running: bool,
    mc_progress: Option<(usize, usize, &str)>,
) -> OptSetupAction {
    let mut action = OptSetupAction::default();
    let mut changed = false;
    let mut expr_changed = false;
    let mut cleared = false;
    let had_mc = project.mc.is_some();
    if setup_header(
        ui,
        "Uncertainty quantification",
        "Input distributions, correlations, outputs and reliability settings.",
        had_mc.then_some("Remove the Monte Carlo setup from the project"),
        mc_running.then_some(mc_progress),
    ) {
        cleared = true;
        changed = true;
    }
    let mut mc = project.mc.clone().unwrap_or_default();
    let dkey = doc_key(doc_id);
    let (channels, metrics) = project_channel_hints(project, results);
    let param_names: Vec<String> = project.cases.params.iter().map(|p| p.name.clone()).collect();
    let referenced = referenced_expr_params(project);
    let mut bind_req: Option<(u32, String, String, f64)> = None;

    let mc_err = mc_readiness_error(&mc);
    let dark = ui.visuals().dark_mode;
    ui.horizontal_wrapped(|ui| {
        let acc_bg = theme::solid_accent_bg(dark);
        let acc_ink = theme::on_solid(acc_bg);
        let can_mc = !mc_running && mc_err.is_none();
        let mc_btn = egui::Button::new(theme::semibold("Run Monte Carlo").color(acc_ink))
            .fill(acc_bg)
            .corner_radius(theme::r_sm());
        if ui
            .add_enabled(can_mc, mc_btn)
            .on_disabled_hover_text(if mc_running {
                "A Monte Carlo study is already running."
            } else {
                mc_err.as_deref().unwrap_or("Setup is incomplete.")
            })
            .clicked()
        {
            action.run_mc = true;
        }
        if ui.button("Case setup →").on_hover_text("Open Case setup to edit case parameters and values").clicked() {
            action.open_cases = true;
        }
    });
    if let Some(err) = &mc_err {
        ui.add_space(2.0);
        ui.label(RichText::new(err).small().color(theme::ink_muted(dark)));
    }
    ui.add_space(theme::SP_XS);

    let target_id = egui::Id::unique(("mc_last_expr_target", &dkey));
    let mut last_target = ui.data(|d| d.get_temp::<Option<usize>>(target_id)).unwrap_or(None);

    egui::ScrollArea::vertical().id_salt("mc_setup_scroll").show(ui, |ui| {

        // Uncertain variables
        section(ui, &format!("Uncertain variables ({})", mc.vars.len()), "Marginal probability distributions over case parameters.", |ui| {
            let mut rem = None;
            let mut renames: Vec<(String, String)> = Vec::new();
            let mut any_unbound = false;
            if !mc.vars.is_empty() {
                let defaults = [160.0, 92.0, 144.0, 420.0];
                let mins = [104.0, 64.0, 100.0, 280.0];
                let widths_id = egui::Id::unique("mc_vars_col_widths_v2");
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
                        let row_key = format!("{dkey}:mc_uv:{i}");
                        let is_unbound = !uv.param.trim().is_empty() && !referenced.contains(uv.param.trim());
                        let is_missing_cp = !uv.param.trim().is_empty()
                            && !project.cases.params.iter().any(|cp| cp.name == uv.param.trim());
                        any_unbound |= is_unbound || is_missing_cp;
                        let dist_err = validate_distribution(&uv.dist);
                        let old_name = uv.param.clone();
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
                                        let badge_w = if is_unbound || is_missing_cp { 16.0 } else { 0.0 };
                                        let pick_w = if project.cases.params.is_empty() { 0.0 } else { 26.0 };
                                        changed |= ui.add(egui::TextEdit::singleline(&mut uv.param).desired_width((w0 - pick_w - badge_w - 6.0).max(40.0))).changed();
                                        if is_unbound || is_missing_cp {
                                            let msg = if is_missing_cp {
                                                format!(
                                                    "'{}' is not defined in Case setup and is not referenced by any component attribute expression.",
                                                    uv.param
                                                )
                                            } else {
                                                format!(
                                                    "'{}' is not referenced by any component attribute expression ([{}]). Use \"Bind component attribute…\" or Case setup.",
                                                    uv.param, uv.param
                                                )
                                            };
                                            inline_warn_badge(ui, &msg);
                                        }
                                        if !project.cases.params.is_empty() {
                                            egui::ComboBox::from_id_salt(("mc_uv_pick", i)).selected_text("").width(20.0).show_ui(ui, |ui| {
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
                                            let (center, spread) = dist_nominal_scale(&uv.dist);
                                            uv.dist = dist_with_nominal(next_fam, center, spread);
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
                                                changed |= num_edit(ui, std);
                                            }
                                            Distribution::TruncatedNormal { mean, std, lo, hi } => {
                                                ui.label("μ");
                                                changed |= num_edit(ui, mean);
                                                ui.label("σ");
                                                changed |= num_edit(ui, std);
                                                ui.label("lo");
                                                changed |= num_edit(ui, lo);
                                                ui.label("hi");
                                                changed |= num_edit(ui, hi);
                                            }
                                            Distribution::LogNormal { mu_ln, sigma_ln } => {
                                                ui.label("μ_ln");
                                                changed |= num_edit(ui, mu_ln);
                                                ui.label("σ_ln");
                                                changed |= num_edit(ui, sigma_ln);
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
                                                changed |= num_edit(ui, shape);
                                                ui.label("λ");
                                                changed |= num_edit(ui, scale);
                                            }
                                            Distribution::Beta { alpha, beta, lo, hi } => {
                                                ui.label("α");
                                                changed |= num_edit(ui, alpha);
                                                ui.label("β");
                                                changed |= num_edit(ui, beta);
                                                ui.label("lo");
                                                changed |= num_edit(ui, lo);
                                                ui.label("hi");
                                                changed |= num_edit(ui, hi);
                                            }
                                            Distribution::Empirical { values, weights } => {
                                                let vw = ((w3 - 96.0) * 0.58).max(60.0);
                                                let ww = ((w3 - 96.0) * 0.42).max(48.0);
                                                ui.label("vals");
                                                changed |= float_list(
                                                    ui,
                                                    egui::Id::unique(("mc_emp_v", &row_key)),
                                                    values,
                                                    vw,
                                                    "Values, e.g. 0, 0.5, 1",
                                                    false,
                                                );
                                                ui.label("wts");
                                                let before = weights.clone();
                                                float_list(
                                                    ui,
                                                    egui::Id::unique(("mc_emp_w", &row_key)),
                                                    weights,
                                                    ww,
                                                    "Weights, none may be negative; empty means equal weights",
                                                    true,
                                                );
                                                changed |= *weights != before;
                                            }
                                        }
                                        if let Some(err) = &dist_err {
                                            inline_error_badge(ui, err);
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[3], mins[3], defaults[3], row_h, false);

                                    table_cell(ui, del_w, row_h, |ui| {
                                        if viewkit::row_action(ui, icons::ui::TRASH, "Remove uncertain variable").clicked() {
                                            rem = Some(i);
                                        }
                                    });
                                });
                            });
                        if uv.param != old_name && !old_name.is_empty() && !uv.param.trim().is_empty() {
                            renames.push((old_name, uv.param.clone()));
                        }
                    }
                });
                ui.data_mut(|d| d.insert_temp(widths_id, widths));
            }
            for (old_n, new_n) in renames {
                for (a, b, _) in &mut mc.correlations.pairs {
                    if *a == old_n {
                        *a = new_n.clone();
                    }
                    if *b == old_n {
                        *b = new_n.clone();
                    }
                }
            }
            if let Some(i) = rem {
                let removed = mc.vars.remove(i).param;
                mc.correlations.pairs.retain(|(a, b, _)| *a != removed && *b != removed);
                changed = true;
            }
            if any_unbound {
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    viewkit::status_banner(
                        ui,
                        viewkit::Severity::Warn,
                        "One or more uncertain variables are not referenced in any component attribute expression ([name]).",
                    );
                    if ui.small_button("Case setup →").clicked() {
                        action.open_cases = true;
                    }
                });
            }
            let new_uv_id = egui::Id::unique(("mc_new_uv_name", &dkey));
            let mut new_uv = ui.data(|d| d.get_temp::<String>(new_uv_id)).unwrap_or_default();
            ui.horizontal_wrapped(|ui| {
                ui.add(egui::TextEdit::singleline(&mut new_uv).desired_width(120.0).hint_text("param name"));
                if !project.cases.params.is_empty() {
                    egui::ComboBox::from_id_salt("mc_add_uv_combo").selected_text("from Case setup").show_ui(ui, |ui| {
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
                if let Some(sel) = bind_attr_menu(ui, project) {
                    bind_req = Some(sel);
                }
            });
            ui.data_mut(|d| d.insert_temp(new_uv_id, new_uv));
        });

        // Correlations
        section(ui, &format!("Correlations ({})", mc.correlations.pairs.len()), "Gaussian copula Spearman/rank correlations ρ ∈ [-1, 1] between pairs of uncertain variables.", |ui| {
            let mut rem = None;
            let vnames: Vec<String> = mc.vars.iter().map(|v| v.param.clone()).collect();
            let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
            let mut dup_warning = false;
            let mut self_warning = false;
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
                        let is_self = a == b;
                        self_warning |= is_self;
                        let key = if a <= b { (a.clone(), b.clone()) } else { (b.clone(), a.clone()) };
                        let is_dup = !seen_pairs.insert(key);
                        dup_warning |= is_dup;
                        egui::Frame::new()
                            .fill(Color32::TRANSPARENT)
                            .inner_margin(egui::Margin::symmetric(4, 2))
                            .show(ui, |ui| {
                                ui.set_min_width(total_w);
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 0.0;
                                    let w0 = widths[0];
                                    table_cell(ui, w0, row_h, |ui| {
                                        let cur_b = b.clone();
                                        egui::ComboBox::from_id_salt(("mc_ca", i)).selected_text(a.as_str()).width((w0 - 8.0).max(60.0)).show_ui(ui, |ui| {
                                            for vn in vnames.iter().filter(|vn| **vn != cur_b) {
                                                changed |= ui.selectable_value(a, vn.clone(), vn).changed();
                                            }
                                        });
                                    });
                                    col_resize_handle(ui, &mut widths[0], mins[0], defaults[0], row_h, false);

                                    let w1 = widths[1];
                                    table_cell(ui, w1, row_h, |ui| {
                                        let cur_a = a.clone();
                                        egui::ComboBox::from_id_salt(("mc_cb", i)).selected_text(b.as_str()).width((w1 - 8.0).max(60.0)).show_ui(ui, |ui| {
                                            for vn in vnames.iter().filter(|vn| **vn != cur_a) {
                                                changed |= ui.selectable_value(b, vn.clone(), vn).changed();
                                            }
                                        });
                                    });
                                    col_resize_handle(ui, &mut widths[1], mins[1], defaults[1], row_h, false);

                                    let w2 = widths[2];
                                    table_cell(ui, w2, row_h, |ui| {
                                        ui.spacing_mut().slider_width = (w2 - 78.0).max(40.0);
                                        changed |= ui.add(egui::Slider::new(rho, -0.99..=0.99)).changed();
                                        if is_self {
                                            inline_error_badge(ui, "Var A and Var B must be different variables.");
                                        } else if is_dup {
                                            inline_warn_badge(ui, "Duplicate correlation pair.");
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[2], mins[2], defaults[2], row_h, false);

                                    table_cell(ui, del_w, row_h, |ui| {
                                        if viewkit::row_action(ui, icons::ui::TRASH, "Remove correlation").clicked() {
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
            if self_warning {
                viewkit::status_banner(ui, viewkit::Severity::Error, "A variable cannot be correlated with itself.");
            }
            if dup_warning {
                viewkit::status_banner(ui, viewkit::Severity::Warn, "Duplicate correlation pair detected; remove or change the duplicate row.");
            }
            let can_corr = mc.vars.len() >= 2;
            if ui
                .add_enabled(can_corr, egui::Button::new("+ Add correlation"))
                .on_disabled_hover_text("A correlation needs at least two uncertain variables")
                .clicked()
            {
                let pair = (0..mc.vars.len())
                    .flat_map(|i| ((i + 1)..mc.vars.len()).map(move |j| (i, j)))
                    .find(|&(i, j)| {
                        let a = &mc.vars[i].param;
                        let b = &mc.vars[j].param;
                        !mc.correlations.pairs.iter().any(|(pa, pb, _)| (pa == a && pb == b) || (pa == b && pb == a))
                    })
                    .unwrap_or((0, 1));
                mc.correlations.pairs.push((mc.vars[pair.0].param.clone(), mc.vars[pair.1].param.clone(), 0.0));
                changed = true;
            }
        });

        // Output KPIs
        section(ui, &format!("Output KPIs ({})", mc.outputs.len()), "Scalar outputs with optional LSL/USL capability limits (Cp, Cpk).", |ui| {
            let mut rem = None;
            if !mc.outputs.is_empty() {
                let defaults = [110.0, 260.0, 92.0, 100.0, 114.0];
                let mins = [64.0, 120.0, 64.0, 68.0, 82.0];
                let widths_id = egui::Id::unique("mc_out_col_widths_v2");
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
                        let mkey = format!("doc{doc_id}_mc_out_{i}");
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
                                            out.usl = has_usl.then_some(out.lsl.map_or(1.0, |l| l + 1.0));
                                            changed = true;
                                        }
                                        if let Some(v) = &mut out.usl {
                                            changed |= num_edit(ui, v);
                                        }
                                        if let (Some(lsl), Some(usl)) = (out.lsl, out.usl)
                                            && lsl >= usl
                                        {
                                            inline_error_badge(
                                                ui,
                                                &format!("LSL ({lsl}) must be strictly less than USL ({usl})."),
                                            );
                                        }
                                    });
                                    col_resize_handle(ui, &mut widths[4], mins[4], defaults[4], row_h, false);

                                    table_cell(ui, del_w, row_h, |ui| {
                                        if viewkit::row_action(ui, icons::ui::TRASH, "Remove output").clicked() {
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
            changed |= constraint_table_ui(ui, doc_id, "mc", &mut mc.constraints, &mut last_target, 1000, &channels, &param_names);
            ui.add_space(2.0);
            viewkit::status_banner(
                ui,
                viewkit::Severity::Info,
                "For rare-event analytical reliability index β and sensitivity factors, use Lifecycle → FORM/SORM.",
            );
        });

        let mut snippet = None;
        quick_insert_chips(ui, project, &channels, &metrics, &mut snippet);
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
            viewkit::form_row(ui, "Sampler", "How the samples are drawn", "", |ui| {
                egui::ComboBox::from_id_salt("mc_sampler")
                    .selected_text(mc_sampler_label(mc.settings.sampler))
                    .show_ui(ui, |ui| {
                        for s in [McSampler::Sobol, McSampler::Lhs, McSampler::Plain] {
                            changed |= ui.selectable_value(&mut mc.settings.sampler, s, mc_sampler_label(s)).changed();
                        }
                    });
            });
            viewkit::form_row(ui, "Samples (N)", "Number of samples", "", |ui| {
                changed |= numfield::bounded_drag(ui, &mut mc.settings.n_samples, 4.0, 100000.0, |dv| dv).changed();
            });
            viewkit::form_row(ui, "Seed", "Seed of the random number generator", "", |ui| {
                changed |= numfield::bounded_drag(ui, &mut mc.settings.seed, 0.0, 4_294_967_295.0, |dv| dv).changed();
            });
            viewkit::form_row(ui, "Max wall time", "The run stops after this time", "s", |ui| {
                changed |= num_edit_range(ui, &mut mc.settings.max_wall_s, 1.0, 1e6);
            });
            viewkit::form_row(ui, "Use surrogate", "Sample a model fitted to fewer runs", "", |ui| {
                changed |= ui.checkbox(&mut mc.settings.use_surrogate, "").changed();
            });
            if mc.settings.use_surrogate {
                viewkit::form_row(ui, "Training samples", "Model runs the surrogate is fitted to", "", |ui| {
                    changed |= numfield::bounded_drag(ui, &mut mc.settings.surrogate_train_samples, 4.0, 5000.0, |dv| dv)
                        .changed();
                });
                viewkit::form_row(ui, "Surrogate kind", "Type of the fitted model", "", |ui| {
                    egui::ComboBox::from_id_salt("mc_surr_kind")
                        .selected_text(surrogate_kind_label(mc.settings.surrogate_kind))
                        .show_ui(ui, |ui| {
                            for k in [
                                SurrogateKind::Pce,
                                SurrogateKind::GpMatern52,
                                SurrogateKind::Rbf,
                                SurrogateKind::MlpPinn,
                                SurrogateKind::ExternalOnnx,
                            ] {
                                changed |= ui
                                    .selectable_value(&mut mc.settings.surrogate_kind, k, surrogate_kind_label(k))
                                    .changed();
                            }
                        });
                });
                if mc.settings.surrogate_kind == SurrogateKind::ExternalOnnx {
                    viewkit::status_banner(
                        ui,
                        viewkit::Severity::Info,
                        "Set the ONNX weights path in Optimization → Solver and budget settings (or train a model in ROM → Training). External ONNX currently falls back to GP (Matérn 5/2).",
                    );
                } else if mc.settings.surrogate_kind == SurrogateKind::Pce {
                    ui.label(
                        RichText::new("Tip: configure PCE polynomial degree in Optimization → Solver and budget settings.")
                            .small()
                            .color(theme::ink_muted(dark)),
                    );
                }
            }
            viewkit::form_row(ui, "Sobol indices", "Compute the sensitivity of each output to each input", "", |ui| {
                changed |= ui.checkbox(&mut mc.settings.compute_sobol, "").changed();
            });
            viewkit::form_row(ui, "Tracked channels", "Channels whose envelopes are recorded", "", |ui| {
                let ch_id = egui::Id::unique(("mc_tracked_ch_buf", &dkey));
                let canonical = mc.settings.tracked_channels.join(", ");
                let mut ch_txt = ui.data(|d| d.get_temp::<String>(ch_id)).unwrap_or_else(|| canonical.clone());
                let w = ui.available_width();
                let ch_resp = ui.add(
                    egui::TextEdit::singleline(&mut ch_txt).desired_width(w).hint_text("e.g. Comp.ch, Motor.torque"),
                );
                if ch_resp.changed() {
                    mc.settings.tracked_channels =
                        ch_txt.split([',', ';']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
                    changed = true;
                    ui.data_mut(|d| d.insert_temp(ch_id, ch_txt));
                } else if !ch_resp.has_focus() {
                    ui.data_mut(|d| d.insert_temp(ch_id, canonical));
                }
            });
            if mc.outputs.is_empty() && mc.constraints.is_empty() && mc.settings.tracked_channels.is_empty() {
                viewkit::status_banner(
                    ui,
                    viewkit::Severity::Warn,
                    "No output KPIs, reliability constraints, or tracked channels are defined; add at least one to record Monte Carlo results.",
                );
            }
        });
        expr_changed |= expression_overview(ui, project, "mc", false);
    });

    ui.data_mut(|d| d.insert_temp(target_id, last_target));
    if cleared {
        project.mc = None;
    } else if let Some((comp_id, key, unit, nominal)) = bind_req {
        let pname = bind_component_attr(project, comp_id, &key, &unit, nominal);
        mc.vars.push(UncertainVar {
            param: pname,
            unit,
            dist: Distribution::Normal { mean: nominal, std: (0.05 * nominal.abs()).max(1e-3) },
        });
        project.mc = Some(mc);
        changed = true;
    } else if changed {
        project.mc = Some(mc);
    }
    action.changed = changed || expr_changed;
    action
}
