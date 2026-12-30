//! Calibration page: loads a measurement (DAQ file or the `meas_*` tables of the model), fits case
//! parameters to it with [`omp::opt::calibrate`] and writes the fitted values back on request.
//! The guided setup maps measured channels to model channels of the same name and fits every case
//! parameter within a factor `span` around its value (as the MCP tool `calibrate_model` does).

use super::{icons, numfield, theme, viewkit};
use eframe::egui::{self, CornerRadius, Margin, RichText, Stroke};
use omp::daq::DaqFile;
use omp::library::{self, ParamKind};
use omp::model::{CaseParam, Project, Value};
use omp::opt::calibrate::{self, CalChannel, CalMethod, CalParam, CalResult, CalSetup, MEASURED_TABLE_PREFIX};
use omp::run::CaseResult;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const MAX_EVALS: usize = 2000;

type Answer = Arc<Mutex<Option<Result<(CalResult, Vec<String>, Vec<String>), String>>>>;

struct St {
    data: Option<DaqFile>,
    data_label: String,
    guided: bool,
    span: f64,
    setup: CalSetup,
    method: CalMethod,
    max_evals: usize,
    shift_on: bool,
    max_shift: f64,
    use_window: bool,
    t_start: f64,
    t_end: f64,
    expanded_ch: BTreeSet<usize>,
    confirm_apply: bool,
    job: Option<(Answer, Arc<AtomicBool>)>,
    result: Option<CalResult>,
    discovered_channels: Vec<String>,
    log: Vec<String>,
    error: Option<String>,
    status: String,
}

impl St {
    fn new() -> Self {
        St {
            data: None,
            data_label: String::new(),
            guided: true,
            span: 10.0,
            setup: CalSetup::default(),
            method: CalMethod::Auto,
            max_evals: 300,
            shift_on: false,
            max_shift: 0.1,
            use_window: false,
            t_start: 0.0,
            t_end: 1.0,
            expanded_ch: BTreeSet::new(),
            confirm_apply: false,
            job: None,
            result: None,
            discovered_channels: vec![],
            log: vec![],
            error: None,
            status: String::new(),
        }
    }
}

thread_local! {
    static STATE: RefCell<HashMap<u64, St>> = RefCell::new(HashMap::new());
}

fn format_channel_spec(comp: &str, ch: &str) -> String {
    // omp::opt::kpi::resolve_channel splits on " / ", ".", or "/" (not " | ").
    if comp.contains('.') || ch.contains('.') {
        format!("{comp} / {ch}")
    } else {
        format!("{comp}.{ch}")
    }
}

fn seed_bounds_for(v: f64, log_scale: bool) -> (f64, f64) {
    if log_scale {
        let base = if v > 0.0 { v } else { 1.0 };
        (base * 0.1, base * 10.0)
    } else if v > 0.0 {
        (0.5 * v, 1.5 * v)
    } else if v < 0.0 {
        (1.5 * v, 0.5 * v)
    } else {
        (-1.0, 1.0)
    }
}

fn seed_cal_param_from_case(cp: &CaseParam) -> CalParam {
    let v = cp.values.first().copied().unwrap_or(1.0);
    let (lo, hi) = seed_bounds_for(v, false);
    let mut p = CalParam::new(&cp.name, lo, hi).with_initial(v);
    p.unit = cp.unit.clone();
    p
}

fn daq_channel_specs(d: &DaqFile) -> Vec<String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for (_, c) in d.channels() {
        *counts.entry(c.name.as_str()).or_insert(0) += 1;
    }
    let mut out: Vec<String> = d
        .channels()
        .iter()
        .map(|(g, c)| {
            if counts.get(c.name.as_str()).copied().unwrap_or(0) > 1 {
                format!("{}/{}", g.name, c.name)
            } else {
                c.name.clone()
            }
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn collect_model_channels(st: &St, project: &Project, results: &[CaseResult]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for res in results {
        for ch in &res.channels {
            out.insert(format_channel_spec(&ch.comp, &ch.name));
        }
    }
    if out.is_empty() {
        for c in &project.components {
            if let Some(list) = omp::mcp::channels::channels_of(&c.kind) {
                for (name, _) in list {
                    out.insert(format_channel_spec(&c.name, &name));
                }
            }
        }
    }
    for ch in &st.discovered_channels {
        if !ch.is_empty() {
            out.insert(ch.clone());
        }
    }
    if let Some(r) = &st.result {
        for ch in &r.channels {
            if !ch.model.is_empty() {
                out.insert(ch.model.clone());
            }
        }
    }
    if let Some(mc) = &project.mc {
        for ch in &mc.settings.tracked_channels {
            if !ch.is_empty() {
                out.insert(ch.clone());
            }
        }
    }
    out
}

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

fn bind_component_attr(project: &mut Project, comp_id: u32, key: &str, unit: &str, nominal: f64) -> CaseParam {
    let comp_name = project
        .components
        .iter()
        .find(|c| c.id == comp_id)
        .map(|c| c.name.clone())
        .unwrap_or_else(|| format!("comp{comp_id}"));
    let mut base = String::new();
    for ch in format!("{comp_name}_{key}").chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            base.push(ch);
        } else if !base.ends_with('_') {
            base.push('_');
        }
    }
    let mut base = base.trim_matches('_').to_string();
    if base.is_empty() {
        base = "p".into();
    } else if base.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        base.insert_str(0, "p_");
    }
    let exists = |n: &str| {
        project.cases.params.iter().any(|p| p.name == n)
            || project.cases.choice_params.iter().any(|p| p.name == n)
    };
    let mut pname = base.clone();
    let mut k = 2usize;
    while exists(&pname) {
        pname = format!("{base}_{k}");
        k += 1;
    }
    let n_cases = project.cases.cases.len().max(1);
    let cp = CaseParam {
        name: pname.clone(),
        unit: unit.to_string(),
        description: format!("{comp_name}.{key}"),
        values: vec![nominal; n_cases],
    };
    project.cases.params.push(cp.clone());
    project.set(comp_id, key, Value::Param(pname));
    cp
}

fn cal_readiness_error(st: &St, project: &Project) -> Option<String> {
    if st.data.is_none() {
        return Some("Load a measurement first.".into());
    }
    if st.guided {
        if project.cases.params.is_empty() {
            return Some("The model has no case parameters; bind a component attribute first.".into());
        }
        return None;
    }
    if st.setup.params.is_empty() {
        return Some("Add at least one parameter to fit in Manual setup.".into());
    }
    for p in &st.setup.params {
        if p.name.trim().is_empty() {
            return Some("Select a case parameter name for every parameter row.".into());
        }
        if !p.lo.is_finite() || !p.hi.is_finite() || p.lo >= p.hi {
            return Some(format!("Parameter '{}': lower bound must be < upper bound.", p.name));
        }
        if p.log_scale && p.lo <= 0.0 {
            return Some(format!("Parameter '{}': log scale requires lower bound > 0.", p.name));
        }
    }
    if st.setup.channels.is_empty() {
        return Some("Add at least one measured-to-model channel mapping.".into());
    }
    for c in &st.setup.channels {
        if c.measured.trim().is_empty() || c.model.trim().is_empty() {
            return Some("Every channel row needs both a measured channel and a model channel.".into());
        }
    }
    if st.use_window && (!st.t_start.is_finite() || !st.t_end.is_finite() || st.t_start >= st.t_end) {
        return Some("Time window must satisfy t_start < t_end.".into());
    }
    None
}

fn cal_method_label(m: CalMethod) -> &'static str {
    match m {
        CalMethod::Auto => "Automatic",
        CalMethod::LbfgsB => "L-BFGS-B (quasi-Newton)",
        CalMethod::NelderMead => "Nelder-Mead (simplex)",
        CalMethod::BayesOpt => "Bayesian optimization",
        CalMethod::Adjoint => "Adjoint gradient",
        CalMethod::LevenbergMarquardt => "Levenberg-Marquardt (least squares)",
    }
}

/// Renders the calibration body inline inside an embedded workspace.
/// Returns `true` when fitted values were written into `project` or a component attribute was bound.
pub fn show_contents(ui: &mut egui::Ui, doc_id: u64, project: &mut Project, results: &[CaseResult]) -> bool {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.entry(doc_id).or_insert_with(St::new);
        viewkit::page_column(ui, |ui| {
            viewkit::page_header(ui, "Calibration", "Fit case parameters of the model to measured data.");
            body(ui, st, project, results)
        })
    })
}

fn body(ui: &mut egui::Ui, st: &mut St, project: &mut Project, results: &[CaseResult]) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut changed = false;
    if let Some((ans, _)) = &st.job {
        let done = ans.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(r) = done {
            match r {
                Ok((res, log, chans)) => {
                    if !chans.is_empty() {
                        st.discovered_channels = chans;
                    }
                    st.result = Some(res);
                    st.log = log;
                    st.error = None;
                }
                Err(e) => st.error = Some(e),
            }
            st.job = None;
        } else {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
        }
    }
    let running = st.job.is_some();
    let mut bind_req: Option<(u32, String, String, f64)> = None;

    egui::ScrollArea::vertical().id_salt("cal_window_scroll").auto_shrink([false, false]).show(ui, |ui| {
        viewkit::card(
            ui,
            "1. Measurement",
            Some("Load a DAQ file or model measurement tables"),
            |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Open measurement file…").on_hover_text("TDMS, MDF4, HDF5 or CSV").clicked()
                        && let Some(p) = rfd::FileDialog::new()
                            .add_filter("Measurement", &["tdms", "mf4", "mdf", "h5", "hdf5", "csv"])
                            .pick_file()
                    {
                        match omp::daq::read_daq_file(&p) {
                            Ok(d) => {
                                st.data_label = p.display().to_string();
                                st.data = Some(d);
                                st.error = None;
                            }
                            Err(e) => st.error = Some(e),
                        }
                    }
                    if ui
                        .button(format!("Use model tables ({MEASURED_TABLE_PREFIX}*)"))
                        .on_hover_text("Measurement stored as lookup tables in the model (see the Tables sheet)")
                        .clicked()
                    {
                        match calibrate::daq_from_tables(project, MEASURED_TABLE_PREFIX) {
                            Ok(d) => {
                                st.data_label = "model tables".into();
                                st.data = Some(d);
                                st.error = None;
                            }
                            Err(e) => st.error = Some(e),
                        }
                    }
                });
                match &st.data {
                    Some(d) => {
                        ui.add_space(theme::SP_XS);
                        ui.label(
                            RichText::new(format!("{}: {}", st.data_label, viewkit::plural(d.channels().len(), "channel")))
                                .small()
                                .color(theme::ink_secondary(dark)),
                        );
                        egui::CollapsingHeader::new(RichText::new("Channels").small()).default_open(false).show(ui, |ui| {
                            for (g, c) in d.channels() {
                                let (mn, mx) = c
                                    .values
                                    .iter()
                                    .filter(|v| v.is_finite())
                                    .fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
                                ui.label(
                                    RichText::new(format!(
                                        "{}/{} [{}]  n={}  {mn:.4e} .. {mx:.4e}",
                                        g.name,
                                        c.name,
                                        c.unit,
                                        c.len()
                                    ))
                                    .small()
                                    .monospace()
                                    .color(theme::ink_secondary(dark)),
                                );
                            }
                        });
                    }
                    None => {
                        ui.add_space(theme::SP_XS);
                        ui.label(RichText::new("No measurement loaded.").small().color(theme::ink_muted(dark)));
                    }
                }
            },
        );
        ui.add_space(theme::SP_SM);

        viewkit::card(
            ui,
            "2. Parameters and channels",
            Some("Map measured signals and configure parameter bounds"),
            |ui| {
                ui.checkbox(&mut st.guided, "Guided setup").on_hover_text(
                    "Maps measured channels to model channels of the same name and fits every case parameter within a factor around its value (needs one model run)",
                );
                if st.guided {
                    viewkit::form_row(ui, "Span", "Search range as a factor around the current value", "", |ui| {
                        numfield::bounded_drag(ui, &mut st.span, 1.01, 1000.0, |dv| dv.speed(0.1));
                    });
                    if project.cases.params.is_empty() {
                        viewkit::status_banner(
                            ui,
                            viewkit::Severity::Warn,
                            "The model has no case parameters: bind attributes to [name] first.",
                        );
                        if let Some(sel) = bind_attr_menu(ui, project) {
                            bind_req = Some(sel);
                        }
                    }
                } else {
                    if let Some(sel) = manual_setup(ui, st, project, results) {
                        bind_req = Some(sel);
                    }
                }
                ui.add_space(theme::SP_XS);
                viewkit::form_row(ui, "Method", "Fitting algorithm", "", |ui| {
                    egui::ComboBox::from_id_salt("cal_method").selected_text(cal_method_label(st.method)).show_ui(ui, |ui| {
                        for m in [
                            CalMethod::Auto,
                            CalMethod::LbfgsB,
                            CalMethod::NelderMead,
                            CalMethod::BayesOpt,
                            CalMethod::Adjoint,
                            CalMethod::LevenbergMarquardt,
                        ] {
                            ui.selectable_value(&mut st.method, m, cal_method_label(m));
                        }
                    });
                });
                viewkit::form_row(ui, "Max evaluations", "Model runs the fit may use", "", |ui| {
                    numfield::bounded_drag(ui, &mut st.max_evals, 1.0, MAX_EVALS as f64, |dv| dv.speed(5.0));
                });
                viewkit::form_row(ui, "Fit a time shift", "Also fit a delay between measurement and model", "", |ui| {
                    ui.checkbox(&mut st.shift_on, "");
                });
                viewkit::form_row(ui, "Largest time shift", "The delay is searched within ± this value", "s", |ui| {
                    ui.add_enabled_ui(st.shift_on, |ui| {
                        numfield::bounded_sci(ui, &mut st.max_shift, 1e-6, 1e6, 0.01);
                    })
                    .response
                    .on_disabled_hover_text("Turn on 'Fit a time shift' first");
                });
                egui::CollapsingHeader::new(RichText::new("Time window (optional)").small())
                    .default_open(st.use_window)
                    .show(ui, |ui| {
                        viewkit::form_row(ui, "Restrict time window", "Fit only samples between t_start and t_end", "", |ui| {
                            ui.checkbox(&mut st.use_window, "");
                        });
                        if st.use_window {
                            viewkit::form_row(ui, "t_start", "Window start time", "s", |ui| {
                                numfield::bounded_sci(ui, &mut st.t_start, f64::NEG_INFINITY, f64::INFINITY, 0.01);
                            });
                            viewkit::form_row(ui, "t_end", "Window end time", "s", |ui| {
                                numfield::bounded_sci(ui, &mut st.t_end, f64::NEG_INFINITY, f64::INFINITY, 0.01);
                            });
                            if st.t_start >= st.t_end {
                                viewkit::status_banner(
                                    ui,
                                    viewkit::Severity::Error,
                                    "t_start must be strictly less than t_end.",
                                );
                            }
                        }
                    });
            },
        );
        ui.add_space(theme::SP_SM);

        let ready_err = cal_readiness_error(st, project);
        viewkit::card(ui, "3. Run and apply", None, |ui| {
            ui.horizontal_wrapped(|ui| {
                let can = ready_err.is_none() && !running;
                let bg = theme::solid_accent_bg(dark);
                let ink = theme::on_solid(bg);
                let cal_btn = egui::Button::new(theme::semibold("Calibrate").color(ink))
                    .fill(bg)
                    .corner_radius(theme::r_sm());
                if ui
                    .add_enabled(can, cal_btn)
                    .on_disabled_hover_text(if running {
                        "A calibration is running"
                    } else {
                        ready_err.as_deref().unwrap_or("Load a measurement first")
                    })
                    .clicked()
                {
                    st.confirm_apply = false;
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
                let can_apply = st.result.is_some() && !running;
                if ui
                    .add_enabled(can_apply, egui::Button::new("Apply fitted values to case parameters"))
                    .on_disabled_hover_text("Run a calibration first")
                    .clicked()
                    && let Some(r) = &st.result
                {
                    if project.cases.cases.len() > 1 {
                        st.confirm_apply = true;
                    } else {
                        r.apply_to_project(project);
                        st.status = "Fitted values written to the case parameters.".into();
                        changed = true;
                    }
                }
            });
            if st.confirm_apply
                && let Some(r) = &st.result
            {
                ui.add_space(theme::SP_XS);
                viewkit::status_banner(
                    ui,
                    viewkit::Severity::Warn,
                    &format!(
                        "This model has {} cases. Applying fitted values will overwrite parameter values across all {} cases.",
                        project.cases.cases.len(),
                        project.cases.cases.len()
                    ),
                );
                ui.horizontal(|ui| {
                    if ui.button(format!("Overwrite all {} cases", project.cases.cases.len())).clicked() {
                        r.apply_to_project(project);
                        st.status = format!(
                            "Fitted values written to all {} cases.",
                            project.cases.cases.len()
                        );
                        st.confirm_apply = false;
                        changed = true;
                    }
                    if ui.button("Cancel").clicked() {
                        st.confirm_apply = false;
                    }
                });
            }
            if let Some(e) = &st.error {
                ui.add_space(theme::SP_XS);
                viewkit::status_banner(ui, viewkit::Severity::Error, e);
            }
            if !st.status.is_empty() {
                ui.add_space(theme::SP_XS);
                viewkit::status_banner(ui, viewkit::Severity::Success, &st.status);
            }
        });

        if st.result.is_some() || !st.log.is_empty() {
            ui.add_space(theme::SP_SM);
            viewkit::card(ui, "Calibration output", None, |ui| {
                if let Some(r) = &st.result {
                    egui::Frame::new()
                        .fill(theme::well_fill(dark))
                        .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                        .corner_radius(CornerRadius::same(theme::r_sm()))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.label(RichText::new(r.summary()).monospace().small().color(theme::ink_primary(dark)));
                        });
                }
                if !st.log.is_empty() {
                    ui.add_space(theme::SP_XS);
                    ui.label(theme::semibold("Guided setup log").size(12.0).color(theme::ink_primary(dark)));
                    for l in &st.log {
                        ui.label(RichText::new(l).small().color(theme::ink_secondary(dark)));
                    }
                }
            });
        }
    });
    if let Some((comp_id, key, unit, nominal)) = bind_req {
        let cp = bind_component_attr(project, comp_id, &key, &unit, nominal);
        if !st.guided {
            st.setup.params.push(seed_cal_param_from_case(&cp));
        }
        changed = true;
    }
    changed
}

fn manual_setup(
    ui: &mut egui::Ui,
    st: &mut St,
    project: &Project,
    results: &[CaseResult],
) -> Option<(u32, String, String, f64)> {
    let dark = ui.visuals().dark_mode;
    let mut bind_req = None;
    ui.label(RichText::new("Parameters (case parameters of the model)").small().strong());
    if project.cases.params.is_empty() {
        viewkit::status_banner(
            ui,
            viewkit::Severity::Warn,
            "The model has no case parameters yet: bind a component attribute first.",
        );
        if let Some(sel) = bind_attr_menu(ui, project) {
            bind_req = Some(sel);
        }
    }
    let mut rm = None;
    for (i, p) in st.setup.params.iter_mut().enumerate() {
        ui.push_id(("calp", i), |ui| {
            ui.horizontal_wrapped(|ui| {
                let mut picked_cp: Option<&CaseParam> = None;
                egui::ComboBox::from_id_salt("name")
                    .selected_text(if p.name.is_empty() { "Pick…" } else { p.name.as_str() })
                    .width(130.0)
                    .show_ui(ui, |ui| {
                        let mut cps: Vec<&CaseParam> = project.cases.params.iter().collect();
                        cps.sort_by(|a, b| a.name.cmp(&b.name));
                        for cp in cps {
                            if ui.selectable_label(p.name == cp.name, &cp.name).clicked() && p.name != cp.name {
                                picked_cp = Some(cp);
                            }
                        }
                    });
                if let Some(cp) = picked_cp {
                    *p = seed_cal_param_from_case(cp);
                }
                let min_allowed = if p.log_scale { 1e-30 } else { f64::NEG_INFINITY };
                let spd = ((p.hi - p.lo).abs() * 0.01).max(0.01);
                numfield::bounded_range_pair(ui, &mut p.lo, &mut p.hi, min_allowed, f64::INFINITY, spd);
                if !p.unit.is_empty() {
                    ui.label(RichText::new(&p.unit).small().color(theme::ink_muted(dark)));
                }
                ui.checkbox(&mut p.log_scale, "Log scale");
                if p.log_scale && p.lo <= 0.0 {
                    icons::show(ui, icons::ui::WARNING, 12.0, theme::error(dark))
                        .on_hover_text("Log scale requires lower bound > 0.");
                }
                if viewkit::row_action(ui, icons::ui::TRASH, "Remove parameter").clicked() {
                    rm = Some(i);
                }
            });
        });
    }
    if let Some(i) = rm {
        st.setup.params.remove(i);
    }
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(!project.cases.params.is_empty(), egui::Button::new("Add parameter"))
            .on_disabled_hover_text("Bind a component attribute to create a case parameter first")
            .clicked()
        {
            let cp = project
                .cases
                .params
                .iter()
                .find(|c| !st.setup.params.iter().any(|p| p.name == c.name))
                .or_else(|| project.cases.params.first());
            if let Some(cp) = cp {
                st.setup.params.push(seed_cal_param_from_case(cp));
            }
        }
        if !project.cases.params.is_empty()
            && let Some(sel) = bind_attr_menu(ui, project)
        {
            bind_req = Some(sel);
        }
    });
    ui.add_space(theme::SP_XS);
    ui.label(RichText::new("Channels (measured -> model 'Component.channel')").small().strong());
    let names = st.data.as_ref().map(daq_channel_specs).unwrap_or_default();
    let model_choices = collect_model_channels(st, project, results);
    let mut comp_prefixes: Vec<String> = project.components.iter().map(|c| format!("{}.", c.name)).collect();
    comp_prefixes.sort_unstable();
    comp_prefixes.dedup();
    let mut rm = None;
    for (i, c) in st.setup.channels.iter_mut().enumerate() {
        let mut expanded = st.expanded_ch.contains(&i);
        ui.push_id(("calc", i), |ui| {
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("meas")
                    .selected_text(if c.measured.is_empty() { "Pick…" } else { c.measured.as_str() })
                    .width(135.0)
                    .show_ui(ui, |ui| {
                        for n in &names {
                            ui.selectable_value(&mut c.measured, n.clone(), n);
                        }
                    });
                egui::ComboBox::from_id_salt("model_pick")
                    .selected_text(if c.model.is_empty() { "Pick…" } else { c.model.as_str() })
                    .width(140.0)
                    .show_ui(ui, |ui| {
                        if !model_choices.is_empty() {
                            ui.label(RichText::new("Model channels").small().weak());
                            for ch in &model_choices {
                                ui.selectable_value(&mut c.model, ch.clone(), ch);
                            }
                            ui.separator();
                        }
                        if !comp_prefixes.is_empty() {
                            ui.label(RichText::new("Component prefix").small().weak());
                            for pfx in &comp_prefixes {
                                if ui.selectable_label(c.model.starts_with(pfx), pfx).clicked() {
                                    c.model = pfx.clone();
                                }
                            }
                        }
                    });
                ui.add(egui::TextEdit::singleline(&mut c.model).hint_text("Component.channel").desired_width(150.0));
                ui.label("Weight");
                numfield::bounded_drag(ui, &mut c.weight, 0.0, 1e6, |dv| dv.speed(0.05));
                let adv_lbl = if expanded { "Gain/offset ▾" } else { "Gain/offset ▸" };
                if ui.small_button(adv_lbl).on_hover_text("Unit conversion: ŷ = gain·model + offset").clicked() {
                    expanded = !expanded;
                }
                if viewkit::row_action(ui, icons::ui::TRASH, "Remove channel").clicked() {
                    rm = Some(i);
                }
            });
            if expanded {
                ui.indent(("calc_adv", i), |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.label(RichText::new("Gain").small().color(theme::ink_secondary(dark)));
                        numfield::bounded_sci(ui, &mut c.gain, f64::NEG_INFINITY, f64::INFINITY, 0.01);
                        ui.label(RichText::new("Offset").small().color(theme::ink_secondary(dark)));
                        numfield::bounded_sci(ui, &mut c.offset, f64::NEG_INFINITY, f64::INFINITY, 0.01);
                        ui.label(RichText::new("ŷ = gain·model + offset").small().color(theme::ink_muted(dark)));
                    });
                });
            }
        });
        if expanded {
            st.expanded_ch.insert(i);
        } else {
            st.expanded_ch.remove(&i);
        }
    }
    if let Some(i) = rm {
        st.setup.channels.remove(i);
        st.expanded_ch = st
            .expanded_ch
            .iter()
            .filter_map(|&idx| {
                if idx == i {
                    None
                } else if idx > i {
                    Some(idx - 1)
                } else {
                    Some(idx)
                }
            })
            .collect();
    }
    if ui.small_button("Add channel").clicked() {
        let meas = names.first().map(|s| s.as_str()).unwrap_or("");
        let model = model_choices.iter().next().map(|s| s.as_str()).unwrap_or("");
        st.setup.channels.push(CalChannel::new(meas, model));
    }
    bind_req
}

fn start(ctx: &egui::Context, st: &mut St, project: &Project) {
    let Some(data) = st.data.clone() else { return };
    let ans: Answer = Arc::new(Mutex::new(None));
    let cancel = Arc::new(AtomicBool::new(false));
    st.job = Some((ans.clone(), cancel.clone()));
    st.error = None;
    st.status.clear();
    let project = omp::subassembly::rooted(project).into_owned();
    let guided = st.guided;
    let span = st.span;
    let mut manual = st.setup.clone();
    manual.method = st.method;
    manual.max_evals = st.max_evals.clamp(1, MAX_EVALS);
    if st.shift_on {
        manual.max_time_shift = Some(st.max_shift);
    }
    if st.use_window {
        manual.t_start = Some(st.t_start);
        manual.t_end = Some(st.t_end);
    } else {
        manual.t_start = None;
        manual.t_end = None;
    }
    let (method, evals, shift, t_start, t_end) =
        (st.method, manual.max_evals, manual.max_time_shift, manual.t_start, manual.t_end);
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let r = (|| -> Result<(CalResult, Vec<String>, Vec<String>), String> {
            let mut log = vec![];
            let mut chans = vec![];
            let mut setup = if guided {
                let first = omp::run::run_case(&project, 0, &cancel, &mut |_| {});
                if let Some(e) = &first.error {
                    return Err(format!("the model does not run: {e}"));
                }
                chans = first.channels.iter().map(|c| format!("{}.{}", c.comp, c.name)).collect();
                chans.sort_unstable();
                chans.dedup();
                let (s, l) = calibrate::guide_setup(&project, &data, &first, span)?;
                log = l;
                s
            } else {
                manual
            };
            setup.method = method;
            setup.max_evals = evals;
            setup.max_time_shift = shift;
            setup.t_start = t_start;
            setup.t_end = t_end;
            let res = calibrate::calibrate_project(&project, &data, &setup, &cancel)?;
            Ok((res, log, chans))
        })();
        *ans.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        ctx.request_repaint();
    });
}
