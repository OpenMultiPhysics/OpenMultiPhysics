//! Reliability and meta-model page: structural reliability (FORM / SORM, importance, directional and
//! subset sampling, crude Monte Carlo) of a constraint of the model's Monte Carlo setup, and the surrogate-model
//! tournament (cross-validated R²) of its outputs. The uncertain variables, outputs and constraints come from
//! `project.mc` (define them with the assistant, `define_monte_carlo`); this page only runs and reads.

use super::{icons, numfield, theme, viewkit};
use eframe::egui::{self, CornerRadius, Margin, RichText, Stroke};
use omp::model::Project;
use omp::opt::mop::{self, MopSettings, MopStudyResult};
use omp::opt::reliability::{self, ReliabilityResult};
use omp::opt::schema::{CmpOp, Distribution, ReliabilityMethod, ReliabilitySettings};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const MAX_SAMPLES: usize = 20_000;

enum Out {
    Rel(Box<ReliabilityResult>),
    Mop(Box<MopStudyResult>),
}

type Answer = Arc<Mutex<Option<Result<Out, String>>>>;

#[derive(PartialEq, Clone, Copy, Debug)]
pub enum RelTab {
    Reliability,
    Mop,
}

struct St {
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
    static STATE: RefCell<HashMap<u64, St>> = RefCell::new(HashMap::new());
}

fn new_state() -> St {
    St {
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

/// Renders the reliability (default) or surrogate tournament page inside an embedded workspace.
/// Returns `open_uq_inputs` (`true` when the user clicks "Open UQ inputs →" from the empty state).
pub fn show_contents(ui: &mut egui::Ui, doc_id: u64, project: &Project, tab: Option<RelTab>) -> bool {
    let tab = tab.unwrap_or(RelTab::Reliability);
    let (title, subtitle) = match tab {
        RelTab::Reliability => ("Reliability", "Probability of exceeding a limit state (FORM / SORM and sampling)."),
        RelTab::Mop => ("Surrogates", "Which fitted model predicts each output best."),
    };
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.entry(doc_id).or_insert_with(new_state);
        let mut open_uq_inputs = false;
        viewkit::page_column(ui, |ui| {
            viewkit::page_header(ui, title, subtitle);
            open_uq_inputs = body(ui, st, project, tab);
        });
        open_uq_inputs
    })
}

fn body(ui: &mut egui::Ui, st: &mut St, project: &Project, tab: RelTab) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut open_uq_inputs = false;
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
            let now = ui.ctx().input(|i| i.time);
            let copied = st.copied_prompt_at.is_some_and(|t| now - t < 2.0);
            if viewkit::empty_state_cta(
                ui,
                icons::ui::CHART,
                "No Monte Carlo setup defined",
                "Reliability (FORM / SORM) and surrogate tournaments read uncertain variables, outputs, and constraints from the model's Monte Carlo setup.\n\nSet them up under Optimization → UQ setup or Lifecycle → UQ inputs, or ask the Assistant to create one.",
                Some("Open UQ inputs →"),
            ) {
                open_uq_inputs = true;
            }
            ui.add_space(theme::SP_XS);
            ui.vertical_centered(|ui| {
                let lbl = if copied { "Assistant prompt copied" } else { "Copy Assistant prompt" };
                if ui.small_button(lbl).clicked() {
                    ui.ctx().copy_text(
                        "Define a Monte Carlo setup with uncertain variables, outputs, and constraints for this model."
                            .into(),
                    );
                    st.copied_prompt_at = Some(now);
                }
            });
            if copied {
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
            }
            return;
        };

        let setup_sub = format!(
            "{}, {}, {}",
            viewkit::plural(mc.vars.len(), "uncertain variable"),
            viewkit::plural(mc.outputs.len(), "output"),
            viewkit::plural(mc.constraints.len(), "constraint")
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
        });
        ui.add_space(theme::SP_SM);

        match tab {
            RelTab::Reliability => {
                viewkit::card(
                    ui,
                    "Limit-state reliability",
                    Some("First/second-order reliability and importance sampling"),
                    |ui| {
                        if mc.vars.is_empty() {
                            viewkit::status_banner(
                                ui,
                                viewkit::Severity::Warn,
                                "Define at least one uncertain variable in Lifecycle → UQ inputs (or Optimization → UQ setup).",
                            );
                        }
                        if mc.constraints.is_empty() {
                            viewkit::status_banner(
                                ui,
                                viewkit::Severity::Warn,
                                "Define at least one constraint in Optimization → UQ setup: it serves as the limit state.",
                            );
                        } else {
                            st.rel.constraint = st.rel.constraint.min(mc.constraints.len() - 1);
                            viewkit::form_row(ui, "Limit state", "Constraint whose violation is the failure", "", |ui| {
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
                        viewkit::form_row(ui, "Method", "How the failure probability is estimated", "", |ui| {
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
                        viewkit::form_row(ui, "Samples", "Model runs of the sampling methods", "", |ui| {
                            ui.add_enabled_ui(sampling, |ui| {
                                numfield::bounded_drag(ui, &mut st.rel.n_samples, 10.0, MAX_SAMPLES as f64, |dv| {
                                    dv.speed(10.0)
                                });
                            })
                            .response
                            .on_disabled_hover_text("FORM and SORM use no samples");
                        });
                        viewkit::form_row(ui, "Max wall time", "The run stops after this time", "s", |ui| {
                            numfield::bounded_drag(ui, &mut st.rel.max_wall_s, 1.0, 3600.0, |dv| dv.speed(1.0));
                        });
                        let nataf_tip = "Correlations are physical Pearson correlations; off: normal-score correlations";
                        viewkit::form_row(ui, "Nataf transform", nataf_tip, "", |ui| {
                            ui.checkbox(&mut st.rel.nataf, "");
                        });
                        ui.add_space(theme::SP_XS);
                        run_row(ui, st, tab, running, !mc.vars.is_empty() && !mc.constraints.is_empty(), project);
                    },
                );
                if let Some(r) = &st.rel_out {
                    ui.add_space(theme::SP_SM);
                    show_reliability(ui, r);
                }
            }
            RelTab::Mop => {
                viewkit::card(
                    ui,
                    "Surrogate model tournament",
                    Some("Cross-validated R² comparison across candidate metamodels"),
                    |ui| {
                        if mc.vars.is_empty() {
                            viewkit::status_banner(
                                ui,
                                viewkit::Severity::Warn,
                                "Define at least one uncertain variable in Optimization → UQ setup.",
                            );
                        }
                        if mc.outputs.is_empty() {
                            viewkit::status_banner(
                                ui,
                                viewkit::Severity::Warn,
                                "Define at least one output in Optimization → UQ setup.",
                            );
                        }
                        viewkit::form_row(ui, "Samples", "Model runs (Sobol design)", "", |ui| {
                            numfield::bounded_drag(ui, &mut st.mop_samples, 10.0, MAX_SAMPLES as f64, |dv| {
                                dv.speed(10.0)
                            });
                        });
                        viewkit::form_row(ui, "CV folds", "Folds of the cross-validation", "", |ui| {
                            numfield::bounded_drag(ui, &mut st.mop_folds, 2.0, 20.0, |dv| dv.speed(0.5));
                        });
                        viewkit::form_row(ui, "Filter inputs", "Drop inputs that do not help prediction", "", |ui| {
                            ui.checkbox(&mut st.mop_filter, "");
                        });
                        ui.add_space(theme::SP_XS);
                        run_row(ui, st, tab, running, !mc.vars.is_empty() && !mc.outputs.is_empty(), project);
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
    open_uq_inputs
}

fn run_row(ui: &mut egui::Ui, st: &mut St, tab: RelTab, running: bool, ok: bool, project: &Project) {
    let dark = ui.visuals().dark_mode;
    ui.horizontal(|ui| {
        let bg = theme::solid_accent_bg(dark);
        let ink = theme::on_solid(bg);
        let run_btn = egui::Button::new(theme::semibold("Run").color(ink)).fill(bg).corner_radius(theme::r_sm());
        if ui
            .add_enabled(ok && !running, run_btn)
            .on_hover_text("Every limit-state / sample evaluation is a model run")
            .on_disabled_hover_text(if running {
                "A run is in progress"
            } else {
                "The Monte Carlo setup has nothing to evaluate here; see the message above"
            })
            .clicked()
        {
            start(ui.ctx(), st, tab, project);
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

fn start(ctx: &egui::Context, st: &mut St, tab: RelTab, project: &Project) {
    let project = omp::subassembly::rooted(project).into_owned();
    let Some(setup) = project.mc.clone() else { return };
    let ans: Answer = Arc::new(Mutex::new(None));
    let cancel = Arc::new(AtomicBool::new(false));
    st.job = Some((ans.clone(), cancel.clone()));
    st.error = None;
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
                    "cannot run, {}:\n{}",
                    viewkit::plural(errs.len(), "model error"),
                    errs.iter().take(10).map(|e| format!("  {e}")).collect::<Vec<_>>().join("\n")
                ));
            }
            match tab {
                RelTab::Reliability => reliability::run_reliability_with_setup(&project, &setup, &rel, &cancel)
                    .map(|x| Out::Rel(Box::new(x))),
                RelTab::Mop => mop::run_mop_with_setup(&project, &setup, &mset, n, &cancel).map(|x| Out::Mop(Box::new(x))),
            }
        })();
        *ans.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        ctx.request_repaint();
    });
}

fn show_reliability(ui: &mut egui::Ui, r: &ReliabilityResult) {
    let dark = ui.visuals().dark_mode;
    let sub = format!("{}, {:.1} s", viewkit::plural(r.n_evals, "model run"), r.wall_time);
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
    let sub = format!("{}, {} failed, {:.1} s", viewkit::plural(r.n_samples, "sample"), r.n_failed, r.wall_time);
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
                        "{}, {}; inputs kept: {}",
                        viewkit::plural(o.n_train, "training point"),
                        viewkit::plural(o.folds, "fold"),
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
