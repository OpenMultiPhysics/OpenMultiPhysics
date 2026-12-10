//! Calibration window: loads a measurement (DAQ file or the `meas_*` tables of the model), fits case
//! parameters to it with [`omp::opt::calibrate`] and writes the fitted values back on request.
//! The guided setup maps measured channels to model channels of the same name and fits every case
//! parameter within a factor `span` around its value (as the MCP tool `calibrate_model` does).

use super::{detach, theme};
use eframe::egui::{self, RichText};
use omp::daq::DaqFile;
use omp::model::Project;
use omp::opt::calibrate::{self, CalChannel, CalMethod, CalParam, CalResult, CalSetup, MEASURED_TABLE_PREFIX};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const MAX_EVALS: usize = 2000;

type Answer = Arc<Mutex<Option<Result<(CalResult, Vec<String>), String>>>>;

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
    job: Option<(Answer, Arc<AtomicBool>)>,
    result: Option<CalResult>,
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
            job: None,
            result: None,
            log: vec![],
            error: None,
            status: String::new(),
        }
    }
}

thread_local! {
    static STATE: RefCell<Option<St>> = const { RefCell::new(None) };
}

fn open_id() -> egui::Id {
    egui::Id::unique("omp_cal_window_open")
}

pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(open_id())).unwrap_or(false)
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    ctx.data_mut(|d| d.insert_temp(open_id(), open));
    ctx.request_repaint();
}

/// Draws the window when open. Returns true when fitted values were written into `project`.
pub fn show(ctx: &egui::Context, project: &mut Project) -> bool {
    let mut open = is_open(ctx);
    if !open {
        return false;
    }
    let mut changed = false;
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.get_or_insert_with(St::new);
        detach::native_window(ctx, "cal_window", "Calibration", [760.0, 640.0], &mut open, |ui| changed |= body(ui, st, project));
    });
    if !open {
        set_open(ctx, false);
    }
    changed
}

fn body(ui: &mut egui::Ui, st: &mut St, project: &mut Project) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut changed = false;
    if let Some((ans, _)) = &st.job {
        let done = ans.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(r) = done {
            match r {
                Ok((res, log)) => {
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

    ui.label(RichText::new("1. Measurement").strong());
    ui.horizontal_wrapped(|ui| {
        if ui.button("Open measurement file…").on_hover_text("TDMS, MDF4, HDF5 or CSV").clicked()
            && let Some(p) = rfd::FileDialog::new().add_filter("Measurement", &["tdms", "mf4", "mdf", "h5", "hdf5", "csv"]).pick_file()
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
        if ui.button(format!("Use model tables ({MEASURED_TABLE_PREFIX}*)")).on_hover_text("Measurement stored as lookup tables in the model (see the Tables window)").clicked() {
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
            ui.label(RichText::new(format!("{}: {} channel(s)", st.data_label, d.channels().len())).small());
            egui::CollapsingHeader::new(RichText::new("Channels").small()).default_open(false).show(ui, |ui| {
                for (g, c) in d.channels() {
                    let (mn, mx) = c.values.iter().filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |a, v| (a.0.min(*v), a.1.max(*v)));
                    ui.label(RichText::new(format!("{}/{} [{}]  n={}  {mn:.4e} .. {mx:.4e}", g.name, c.name, c.unit, c.len())).small().monospace());
                }
            });
        }
        None => {
            ui.label(RichText::new("No measurement loaded.").small().weak());
        }
    }

    ui.separator();
    ui.label(RichText::new("2. Parameters and channels").strong());
    ui.checkbox(&mut st.guided, "Guided setup").on_hover_text("Maps measured channels to model channels of the same name and fits every case parameter within a factor around its value (needs one model run)");
    if st.guided {
        ui.horizontal(|ui| {
            ui.label("Span (factor around the current value)");
            ui.add(egui::DragValue::new(&mut st.span).range(1.01..=1000.0).speed(0.1));
        });
        if project.cases.params.is_empty() {
            ui.label(RichText::new("The model has no case parameters: bind attributes to [name] first.").color(theme::warn(dark)));
        }
    } else {
        manual_setup(ui, st, project);
    }
    ui.horizontal(|ui| {
        ui.label("Method");
        egui::ComboBox::from_id_salt("cal_method").selected_text(format!("{:?}", st.method)).show_ui(ui, |ui| {
            for m in [CalMethod::Auto, CalMethod::LbfgsB, CalMethod::NelderMead, CalMethod::BayesOpt, CalMethod::Adjoint, CalMethod::LevenbergMarquardt] {
                ui.selectable_value(&mut st.method, m, format!("{m:?}"));
            }
        });
        ui.label("Max evaluations");
        ui.add(egui::DragValue::new(&mut st.max_evals).range(1..=MAX_EVALS));
    });
    ui.horizontal(|ui| {
        ui.checkbox(&mut st.shift_on, "Fit a time shift within ±");
        ui.add_enabled(st.shift_on, egui::DragValue::new(&mut st.max_shift).range(1e-6..=1e6).speed(0.01));
        ui.label("s");
    });

    ui.separator();
    ui.horizontal(|ui| {
        let can = st.data.is_some() && !running;
        if ui.add_enabled(can, egui::Button::new(RichText::new("Calibrate").strong())).clicked() {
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
        if ui.add_enabled(can_apply, egui::Button::new("Apply fitted values to the case parameters")).clicked()
            && let Some(r) = &st.result
        {
            r.apply_to_project(project);
            st.status = "Fitted values written to the case parameters.".into();
            changed = true;
        }
    });
    if let Some(e) = &st.error {
        ui.colored_label(theme::error(dark), e);
    }
    if !st.status.is_empty() {
        ui.label(RichText::new(&st.status).small().color(theme::success(dark)));
    }
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        if let Some(r) = &st.result {
            ui.label(RichText::new("Result").strong());
            ui.label(RichText::new(r.summary()).monospace().small());
        }
        if !st.log.is_empty() {
            ui.label(RichText::new("Guided setup").strong());
            for l in &st.log {
                ui.label(RichText::new(l).small());
            }
        }
    });
    changed
}

fn manual_setup(ui: &mut egui::Ui, st: &mut St, project: &Project) {
    ui.label(RichText::new("Parameters (case parameters of the model)").small().strong());
    let mut rm = None;
    for (i, p) in st.setup.params.iter_mut().enumerate() {
        ui.push_id(("calp", i), |ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("name").selected_text(&p.name).width(130.0).show_ui(ui, |ui| {
                    let mut names: Vec<&str> = project.cases.params.iter().map(|c| c.name.as_str()).collect();
                    names.sort_unstable();
                    for n in names {
                        ui.selectable_value(&mut p.name, n.to_string(), n);
                    }
                });
                ui.label("lo");
                ui.add(egui::DragValue::new(&mut p.lo).speed(0.01));
                ui.label("hi");
                ui.add(egui::DragValue::new(&mut p.hi).speed(0.01));
                ui.checkbox(&mut p.log_scale, "log");
                if ui.small_button("x").clicked() {
                    rm = Some(i);
                }
            });
        });
    }
    if let Some(i) = rm {
        st.setup.params.remove(i);
    }
    if ui.small_button("+ parameter").clicked() {
        let n = project.cases.params.first().map(|c| c.name.clone()).unwrap_or_default();
        st.setup.params.push(CalParam::new(&n, 0.1, 10.0));
    }
    ui.label(RichText::new("Channels (measured -> model 'Component.channel')").small().strong());
    let names = st.data.as_ref().map(|d| d.channels().iter().map(|(_, c)| c.name.clone()).collect::<Vec<_>>()).unwrap_or_default();
    let mut rm = None;
    for (i, c) in st.setup.channels.iter_mut().enumerate() {
        ui.push_id(("calc", i), |ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("meas").selected_text(&c.measured).width(130.0).show_ui(ui, |ui| {
                    for n in &names {
                        ui.selectable_value(&mut c.measured, n.clone(), n);
                    }
                });
                ui.add(egui::TextEdit::singleline(&mut c.model).hint_text("Component.channel").desired_width(160.0));
                ui.label("w");
                ui.add(egui::DragValue::new(&mut c.weight).speed(0.05).range(0.0..=1e6));
                if ui.small_button("x").clicked() {
                    rm = Some(i);
                }
            });
        });
    }
    if let Some(i) = rm {
        st.setup.channels.remove(i);
    }
    if ui.small_button("+ channel").clicked() {
        st.setup.channels.push(CalChannel::new(names.first().map(|s| s.as_str()).unwrap_or(""), ""));
    }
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
    let (method, evals, shift) = (st.method, manual.max_evals, manual.max_time_shift);
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let r = (|| -> Result<(CalResult, Vec<String>), String> {
            let mut log = vec![];
            let mut setup = if guided {
                let first = omp::run::run_case(&project, 0, &cancel, &mut |_| {});
                if let Some(e) = &first.error {
                    return Err(format!("the model does not run: {e}"));
                }
                let (s, l) = calibrate::guide_setup(&project, &data, &first, span)?;
                log = l;
                s
            } else {
                manual
            };
            setup.method = method;
            setup.max_evals = evals;
            setup.max_time_shift = shift;
            let res = calibrate::calibrate_project(&project, &data, &setup, &cancel)?;
            Ok((res, log))
        })();
        *ans.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        ctx.request_repaint();
    });
}
