//! Reliability and meta-model window: structural reliability (FORM / SORM, importance, directional and
//! subset sampling, crude Monte Carlo) of a constraint of the model's Monte Carlo setup, and the surrogate-model
//! tournament (cross-validated R²) of its outputs. The uncertain variables, outputs and constraints come from
//! `project.mc` (define them with the assistant, `define_monte_carlo`); this window only runs and reads.

use super::{detach, icons, numfield, theme, viewkit};
use eframe::egui::{self, CornerRadius, Margin, RichText, Stroke};
use omp::model::Project;
use omp::opt::mop::{self, MopSettings, MopStudyResult};
use omp::opt::reliability::{self, ReliabilityResult};
use omp::opt::schema::{CmpOp, Distribution, ReliabilityMethod, ReliabilitySettings};
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const MAX_SAMPLES: usize = 20_000;

enum Out {
    Rel(Box<ReliabilityResult>),
    Mop(Box<MopStudyResult>),
}

type Answer = Arc<Mutex<Option<Result<Out, String>>>>;

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Reliability,
    Mop,
}

struct St {
    tab: Tab,
    rel: ReliabilitySettings,
    mop_samples: usize,
    mop_folds: usize,
    mop_filter: bool,
    job: Option<(Answer, Arc<AtomicBool>)>,
    rel_out: Option<ReliabilityResult>,
    mop_out: Option<MopStudyResult>,
    error: Option<String>,
    copied_prompt_at: Option<f64>,
}

thread_local! {
    static STATE: RefCell<HashMap<String, St>> = RefCell::new(HashMap::new());
}

fn new_state() -> St {
    St {
        tab: Tab::Reliability,
        rel: ReliabilitySettings { n_samples: 1000, ..Default::default() },
        mop_samples: 200,
        mop_folds: 5,
        mop_filter: true,
        job: None,
        rel_out: None,
        mop_out: None,
        error: None,
        copied_prompt_at: None,
    }
}

fn doc_key(project: &Project) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    project.name.hash(&mut h);
    project.components.len().hash(&mut h);
    for c in project.components.iter().take(4) {
        c.id.hash(&mut h);
        c.kind.hash(&mut h);
    }
    format!("{}:{:016x}", project.name, h.finish())
}

fn fmt_dist(d: &Distribution) -> String {
    match d {
        Distribution::Normal { mean, std } => {
            format!("Normal(μ = {}, σ = {})", viewkit::fmt2(*mean), viewkit::fmt2(*std))
        }
        Distribution::TruncatedNormal { mean, std, lo, hi } => format!(
            "Truncated Normal(μ = {}, σ = {}, [{}, {}])",
            viewkit::fmt2(*mean),
            viewkit::fmt2(*std),
            viewkit::fmt2(*lo),
            viewkit::fmt2(*hi)
        ),
        Distribution::LogNormal { mu_ln, sigma_ln } => {
            format!("Log-normal(μ_ln = {}, σ_ln = {})", viewkit::fmt2(*mu_ln), viewkit::fmt2(*sigma_ln))
        }
        Distribution::Uniform { lo, hi } => format!("Uniform([{}, {}])", viewkit::fmt2(*lo), viewkit::fmt2(*hi)),
        Distribution::Triangular { lo, mode, hi } => {
            format!("Triangular([{}, mode {}, {}])", viewkit::fmt2(*lo), viewkit::fmt2(*mode), viewkit::fmt2(*hi))
        }
        Distribution::Weibull { shape, scale } => {
            format!("Weibull(k = {}, λ = {})", viewkit::fmt2(*shape), viewkit::fmt2(*scale))
        }
        Distribution::Beta { alpha, beta, lo, hi } => format!(
            "Beta(α = {}, β = {}, [{}, {}])",
            viewkit::fmt2(*alpha),
            viewkit::fmt2(*beta),
            viewkit::fmt2(*lo),
            viewkit::fmt2(*hi)
        ),
        Distribution::Empirical { values, .. } => format!("Empirical ({} samples)", values.len()),
    }
}

fn open_id() -> egui::Id {
    egui::Id::unique("omp_reliability_window_open")
}

pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(open_id())).unwrap_or(false)
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    ctx.data_mut(|d| d.insert_temp(open_id(), open));
    ctx.request_repaint();
}

/// Draws the window when open.
pub fn show(ctx: &egui::Context, project: &Project) {
    let mut open = is_open(ctx);
    if !open {
        return;
    }
    let key = doc_key(project);
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.entry(key).or_insert_with(new_state);
        detach::native_window(
            ctx,
            "reliability_window",
            "Reliability and surrogates",
            [700.0, 640.0],
            &mut open,
            |ui| body(ui, st, project),
        );
    });
    if !open {
        set_open(ctx, false);
    }
}

fn body(ui: &mut egui::Ui, st: &mut St, project: &Project) {
    let dark = ui.visuals().dark_mode;
    if let Some((ans, _)) = &st.job {
        let done = ans.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(r) = done {
            match r {
                Ok(Out::Rel(x)) => st.rel_out = Some(*x),
                Ok(Out::Mop(x)) => st.mop_out = Some(*x),
                Err(e) => st.error = Some(e),
            }
            st.job = None;
        } else {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
        }
    }
    let running = st.job.is_some();
    egui::ScrollArea::vertical().id_salt("rel_window_scroll").auto_shrink([false, false]).show(ui, |ui| {
        let Some(mc) = project.mc.as_ref() else {
            viewkit::empty_state(
                ui,
                icons::ui::CHART,
                "No Monte Carlo setup defined",
                "Reliability (FORM / SORM) and surrogate tournaments read uncertain variables, outputs, and constraints from the model's Monte Carlo setup.\n\nConfigure them in Optimize → Problem (Monte Carlo) or Study → Cases, or ask the Assistant to create one.",
            );
            ui.vertical_centered(|ui| {
                let now = ui.ctx().input(|i| i.time);
                let copied = st.copied_prompt_at.is_some_and(|t| now - t < 2.0);
                let btn = if copied {
                    icons::button(icons::ui::COPY_CHECK, "Assistant prompt copied")
                } else {
                    icons::button(icons::ui::COPY, "Copy Assistant prompt")
                };
                if ui
                    .add(btn)
                    .on_hover_text("Copies a ready-to-paste prompt for the built-in Assistant to define a Monte Carlo setup")
                    .clicked()
                {
                    ui.ctx().copy_text("Define a Monte Carlo setup with uncertain variables, outputs, and constraints for this model.".into());
                    st.copied_prompt_at = Some(now);
                }
                if copied {
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
                }
            });
            return;
        };

        let setup_sub = format!(
            "{} uncertain variable(s), {} output(s), {} constraint(s)",
            mc.vars.len(),
            mc.outputs.len(),
            mc.constraints.len()
        );
        viewkit::card(ui, "Monte Carlo setup", Some(&setup_sub), |ui| {
            egui::CollapsingHeader::new(RichText::new("Uncertain variables").small()).default_open(false).show(ui, |ui| {
                for v in &mc.vars {
                    let unit = if v.unit.is_empty() || v.unit == "-" { String::new() } else { format!(" [{}]", v.unit) };
                    ui.label(
                        RichText::new(format!("{}{unit}:  {}", v.param, fmt_dist(&v.dist)))
                            .small()
                            .monospace()
                            .color(theme::ink_secondary(dark)),
                    );
                }
            });
            ui.add_space(theme::SP_XS);
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut st.tab, Tab::Reliability, "Reliability (FORM / SORM)");
                ui.selectable_value(&mut st.tab, Tab::Mop, "Surrogates (tournament)");
            });
        });
        ui.add_space(theme::SP_SM);

        match st.tab {
            Tab::Reliability => {
                viewkit::card(
                    ui,
                    "Limit-state reliability",
                    Some("First/second-order reliability and importance sampling"),
                    |ui| {
                        if mc.constraints.is_empty() {
                            viewkit::status_banner(
                                ui,
                                viewkit::Severity::Warn,
                                "Define at least one constraint in Optimize → Problem (Monte Carlo): it serves as the limit state.",
                            );
                        } else {
                            st.rel.constraint = st.rel.constraint.min(mc.constraints.len() - 1);
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Limit state");
                                let name = |i: usize| {
                                    let c = &mc.constraints[i];
                                    format!(
                                        "{}: {} {} {}",
                                        c.name,
                                        c.expr,
                                        match c.op {
                                            CmpOp::Le => "<=",
                                            CmpOp::Ge => ">=",
                                            CmpOp::Eq => "=",
                                        },
                                        c.limit
                                    )
                                };
                                egui::ComboBox::from_id_salt("rel_con")
                                    .selected_text(name(st.rel.constraint))
                                    .show_ui(ui, |ui| {
                                        for i in 0..mc.constraints.len() {
                                            ui.selectable_value(&mut st.rel.constraint, i, name(i));
                                        }
                                    });
                            });
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Method");
                            let lab = |m: ReliabilityMethod| match m {
                                ReliabilityMethod::Form => "FORM",
                                ReliabilityMethod::Sorm => "FORM + SORM",
                                ReliabilityMethod::Ispud => "FORM + line sampling (ISPUD)",
                                ReliabilityMethod::ImportanceSampling => "Importance sampling",
                                ReliabilityMethod::Directional => "Directional simulation",
                                ReliabilityMethod::Subset => "Subset simulation",
                                ReliabilityMethod::MonteCarlo => "Crude Monte Carlo",
                            };
                            egui::ComboBox::from_id_salt("rel_method")
                                .selected_text(lab(st.rel.method))
                                .show_ui(ui, |ui| {
                                    for m in [
                                        ReliabilityMethod::Form,
                                        ReliabilityMethod::Sorm,
                                        ReliabilityMethod::Ispud,
                                        ReliabilityMethod::ImportanceSampling,
                                        ReliabilityMethod::Directional,
                                        ReliabilityMethod::Subset,
                                        ReliabilityMethod::MonteCarlo,
                                    ] {
                                        ui.selectable_value(&mut st.rel.method, m, lab(m));
                                    }
                                });
                        });
                        let sampling = !matches!(st.rel.method, ReliabilityMethod::Form | ReliabilityMethod::Sorm);
                        ui.horizontal_wrapped(|ui| {
                            ui.add_enabled_ui(sampling, |ui| {
                                ui.label("Samples");
                                numfield::bounded_drag(ui, &mut st.rel.n_samples, 10.0, MAX_SAMPLES as f64, |dv| {
                                    dv.speed(10.0)
                                });
                            });
                            ui.label("Max. wall time [s]");
                            numfield::bounded_drag(ui, &mut st.rel.max_wall_s, 1.0, 3600.0, |dv| dv.speed(1.0));
                            ui.checkbox(&mut st.rel.nataf, "Nataf transform")
                                .on_hover_text("Correlations are physical Pearson correlations; off: normal-score correlations");
                        });
                        ui.add_space(theme::SP_XS);
                        run_row(ui, st, running, !mc.constraints.is_empty(), project);
                    },
                );
                if let Some(r) = &st.rel_out {
                    ui.add_space(theme::SP_SM);
                    show_reliability(ui, r);
                }
            }
            Tab::Mop => {
                viewkit::card(
                    ui,
                    "Surrogate model tournament",
                    Some("Cross-validated R² comparison across candidate metamodels"),
                    |ui| {
                        if mc.outputs.is_empty() {
                            viewkit::status_banner(
                                ui,
                                viewkit::Severity::Warn,
                                "Define at least one output in Optimize → Problem (Monte Carlo).",
                            );
                        }
                        ui.horizontal_wrapped(|ui| {
                            ui.label("Samples");
                            numfield::bounded_drag(ui, &mut st.mop_samples, 10.0, MAX_SAMPLES as f64, |dv| dv.speed(10.0))
                                .on_hover_text("Model runs (Sobol design)");
                            ui.label("CV folds");
                            numfield::bounded_drag(ui, &mut st.mop_folds, 2.0, 20.0, |dv| dv.speed(0.5));
                            ui.checkbox(&mut st.mop_filter, "Filter inputs");
                        });
                        ui.add_space(theme::SP_XS);
                        run_row(ui, st, running, !mc.outputs.is_empty(), project);
                    },
                );
                if let Some(r) = &st.mop_out {
                    ui.add_space(theme::SP_SM);
                    show_mop(ui, r);
                }
            }
        }
        if let Some(e) = &st.error {
            ui.add_space(theme::SP_XS);
            viewkit::status_banner(ui, viewkit::Severity::Error, e);
        }
    });
}

fn run_row(ui: &mut egui::Ui, st: &mut St, running: bool, ok: bool, project: &Project) {
    let dark = ui.visuals().dark_mode;
    ui.horizontal(|ui| {
        let bg = theme::solid_accent_bg(dark);
        let ink = theme::on_solid(bg);
        let run_btn = egui::Button::new(theme::semibold("Run").color(ink)).fill(bg).corner_radius(theme::r_sm());
        if ui
            .add_enabled(ok && !running, run_btn)
            .on_hover_text("Every limit-state / sample evaluation is a model run")
            .clicked()
        {
            start(ui.ctx(), st, project);
        }
        if running {
            if ui.button("Stop").clicked()
                && let Some((_, c)) = &st.job
            {
                c.store(true, Ordering::Relaxed);
            }
            ui.spinner();
        }
    });
}

fn start(ctx: &egui::Context, st: &mut St, project: &Project) {
    let project = omp::subassembly::rooted(project).into_owned();
    let Some(setup) = project.mc.clone() else { return };
    let ans: Answer = Arc::new(Mutex::new(None));
    let cancel = Arc::new(AtomicBool::new(false));
    st.job = Some((ans.clone(), cancel.clone()));
    st.error = None;
    let tab = st.tab;
    let mut rel = st.rel.clone();
    rel.n_samples = rel.n_samples.clamp(10, MAX_SAMPLES);
    let mset = MopSettings { folds: st.mop_folds, filter_inputs: st.mop_filter, ..Default::default() };
    let n = st.mop_samples.clamp(10, MAX_SAMPLES);
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let r = (|| -> Result<Out, String> {
            let errs: Vec<String> =
                omp::subassembly::validate(&project).iter().filter(|i| i.error).map(|i| i.text(&project)).collect();
            if !errs.is_empty() {
                return Err(format!(
                    "cannot run: {} model error(s):\n{}",
                    errs.len(),
                    errs.iter().take(10).map(|e| format!("  {e}")).collect::<Vec<_>>().join("\n")
                ));
            }
            match tab {
                Tab::Reliability => reliability::run_reliability_with_setup(&project, &setup, &rel, &cancel)
                    .map(|x| Out::Rel(Box::new(x))),
                Tab::Mop => mop::run_mop_with_setup(&project, &setup, &mset, n, &cancel).map(|x| Out::Mop(Box::new(x))),
            }
        })();
        *ans.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        ctx.request_repaint();
    });
}

fn show_reliability(ui: &mut egui::Ui, r: &ReliabilityResult) {
    let dark = ui.visuals().dark_mode;
    let sub = format!("{} model run(s), {:.1} s", r.n_evals, r.wall_time);
    viewkit::card(ui, &format!("{} on '{}'", r.method, r.constraint), Some(&sub), |ui| {
        egui::Grid::new("rel_res").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
            let l = |ui: &mut egui::Ui, k: &str, v: String| {
                ui.label(RichText::new(k).color(theme::ink_secondary(dark)));
                ui.label(RichText::new(v).monospace().color(theme::ink_primary(dark)));
                ui.end_row();
            };
            if let Some(f) = &r.form {
                l(ui, "FORM beta", format!("{:.4}", f.beta));
                l(ui, "FORM Pf", format!("{:.3e}", f.pf));
                l(ui, "Iterations", format!("{}{}", f.iterations, if f.converged { "" } else { " (not converged)" }));
            }
            if let Some(s) = &r.sorm {
                l(ui, "SORM Pf (Breitung)", format!("{:.3e}", s.pf_breitung));
                l(ui, "SORM Pf (Hohenbichler-Rackwitz)", format!("{:.3e}", s.pf_hohenbichler_rackwitz));
                l(ui, "SORM Pf (Tvedt)", format!("{:.3e}   beta {:.4}", s.pf_tvedt, s.beta_tvedt));
            }
            if let Some(s) = &r.sampling {
                l(ui, &format!("{} Pf", s.method), format!("{:.3e}   beta {:.4}", s.pf, s.beta));
                l(ui, "95 % interval", format!("{:.3e} .. {:.3e}   CoV {:.2}", s.ci95[0], s.ci95[1], s.cov));
            }
        });
        if let Some(f) = &r.form {
            ui.add_space(theme::SP_SM);
            ui.label(theme::semibold("Importance factors and design point").size(12.0).color(theme::ink_primary(dark)));
            egui::Frame::new()
                .fill(theme::well_fill(dark))
                .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                .corner_radius(CornerRadius::same(theme::r_sm()))
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    for (i, n) in r.var_names.iter().enumerate() {
                        if let (Some(a), Some(x)) = (f.importance.get(i), f.x_star.get(i)) {
                            ui.label(
                                RichText::new(format!("{n:<24} alpha^2 {a:.3}   x* = {x:.5e}"))
                                    .small()
                                    .monospace()
                                    .color(theme::ink_primary(dark)),
                            );
                        }
                    }
                });
        }
        for w in &r.warnings {
            ui.add_space(theme::SP_XS);
            ui.label(RichText::new(w).small().color(theme::ink_muted(dark)));
        }
    });
}

fn show_mop(ui: &mut egui::Ui, r: &MopStudyResult) {
    let dark = ui.visuals().dark_mode;
    let sub = format!("{} sample(s), {} failed, {:.1} s", r.n_samples, r.n_failed, r.wall_time);
    viewkit::card(ui, "Surrogate tournament results", Some(&sub), |ui| {
        for (name, o) in r.output_names.iter().zip(&r.outputs) {
            egui::CollapsingHeader::new(
                theme::semibold(format!("{name}: {} (CV R² {:.1} %)", o.best_model_label, 100.0 * o.cop))
                    .color(theme::ink_primary(dark)),
            )
            .id_salt(name)
            .default_open(true)
            .show(ui, |ui| {
                ui.label(
                    RichText::new(format!(
                        "{} training point(s), {} fold(s); inputs kept: {}",
                        o.n_train,
                        o.folds,
                        o.selected_names.join(", ")
                    ))
                    .small()
                    .color(theme::ink_secondary(dark)),
                );
                if let Some(a) = o.cop_all_inputs {
                    ui.label(
                        RichText::new(format!("CV R² with all inputs: {:.1} %", 100.0 * a))
                            .small()
                            .color(theme::ink_secondary(dark)),
                    );
                }
                ui.add_space(theme::SP_XS);
                ui.label(theme::semibold("Importance (loss of CV R² without the input)").size(11.5).color(theme::ink_primary(dark)));
                for (n, v) in r.var_names.iter().zip(&o.cop_importance) {
                    ui.label(RichText::new(format!("{n:<24} {:.1} %", 100.0 * v)).small().monospace());
                }
                ui.add_space(theme::SP_XS);
                ui.label(theme::semibold("Tournament").size(11.5).color(theme::ink_primary(dark)));
                egui::Frame::new()
                    .fill(theme::well_fill(dark))
                    .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                    .corner_radius(CornerRadius::same(theme::r_sm()))
                    .inner_margin(Margin::same(8))
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        for t in &o.tournament {
                            ui.label(
                                RichText::new(format!(
                                    "{:<34} CV R² {:>6.1} %  Q2 {:>7.3}  RMSE {:.3e}",
                                    t.label,
                                    100.0 * t.cop,
                                    t.q2,
                                    t.rmse
                                ))
                                .small()
                                .monospace()
                                .color(theme::ink_primary(dark)),
                            );
                        }
                    });
                for w in &o.warnings {
                    ui.label(RichText::new(w).small().color(theme::ink_muted(dark)));
                }
            });
            ui.add_space(theme::SP_XS);
        }
        for w in &r.warnings {
            ui.label(RichText::new(w).small().color(theme::ink_muted(dark)));
        }
    });
}
