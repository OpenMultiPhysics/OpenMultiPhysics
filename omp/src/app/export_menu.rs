//! Export window: ParaView VTU / PVD, Touchstone, SPICE netlist and FMU (Co-Simulation) of the active
//! model. The writers are those of the CLI and the MCP tool `export_results` / `export_fmu`
//! ([`omp::export`], [`omp::fmu_export`]); this window only collects the options. Files are written on a
//! background thread; the answer line shows what was written.

use super::detach;
use super::theme;
use eframe::egui::{self, RichText};
use omp::export::{self, SpiceOptions, TouchstoneFormat, TouchstoneFreqUnit, TouchstoneOptions, TouchstoneParam, VtkOptions, VtkSource};
use omp::fmu_export::{self, FmiVersion, FmuOptions};
use omp::model::Project;
use omp::run::CaseResult;
use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// What the window exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportKind {
    Vtu,
    Touchstone,
    Spice,
    Fmu,
}

impl ExportKind {
    pub const ALL: [ExportKind; 4] = [ExportKind::Vtu, ExportKind::Touchstone, ExportKind::Spice, ExportKind::Fmu];

    pub fn label(self) -> &'static str {
        match self {
            ExportKind::Vtu => "VTU / PVD (ParaView)",
            ExportKind::Touchstone => "Touchstone (.s1p / .s2p)",
            ExportKind::Spice => "SPICE netlist (.cir)",
            ExportKind::Fmu => "FMU (Co-Simulation)",
        }
    }

    fn needs_results(self) -> bool {
        matches!(self, ExportKind::Vtu | ExportKind::Touchstone)
    }
}

type Answer = Arc<Mutex<Option<Result<String, String>>>>;

struct St {
    kind: ExportKind,
    /// index into the results list (VTU, Touchstone)
    result_ix: usize,
    vtk_source: VtkSource,
    frame_on: bool,
    frame: usize,
    domain: String,
    all_frames: bool,
    ts: TouchstoneOptions,
    ts_ports: usize,
    ts_probe: String,
    ts_probe2: String,
    ts_s21: String,
    ts_ref: String,
    /// model case of SPICE / FMU
    case: usize,
    include_analysis: bool,
    include_node_map: bool,
    fmu_version: FmiVersion,
    fmu_ident: String,
    fmu_author: String,
    fmu_require_binary: bool,
    fmu_lib: Option<Option<PathBuf>>,
    job: Option<Answer>,
    answer: Option<Result<String, String>>,
}

impl St {
    fn new() -> Self {
        St {
            kind: ExportKind::Vtu,
            result_ix: 0,
            vtk_source: VtkSource::Auto,
            frame_on: false,
            frame: 0,
            domain: String::new(),
            all_frames: false,
            ts: TouchstoneOptions::default(),
            ts_ports: 0,
            ts_probe: String::new(),
            ts_probe2: String::new(),
            ts_s21: String::new(),
            ts_ref: String::new(),
            case: 0,
            include_analysis: true,
            include_node_map: true,
            fmu_version: FmiVersion::V2,
            fmu_ident: String::new(),
            fmu_author: String::new(),
            fmu_require_binary: false,
            fmu_lib: None,
            job: None,
            answer: None,
        }
    }
}

thread_local! {
    static STATE: RefCell<Option<St>> = const { RefCell::new(None) };
}

fn open_id() -> egui::Id {
    egui::Id::unique("omp_export_window_open")
}

pub fn is_open(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<bool>(open_id())).unwrap_or(false)
}

/// Opens the window on the tab of `kind`.
pub fn open(ctx: &egui::Context, kind: ExportKind) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.get_or_insert_with(St::new);
        if st.kind != kind {
            st.answer = None;
        }
        st.kind = kind;
    });
    ctx.data_mut(|d| d.insert_temp(open_id(), true));
    ctx.request_repaint();
}

fn close(ctx: &egui::Context) {
    ctx.data_mut(|d| d.insert_temp(open_id(), false));
}

fn opt(s: &str) -> Option<String> {
    let t = s.trim();
    (!t.is_empty()).then(|| t.to_string())
}

/// Draws the window when it is open.
pub fn show(ctx: &egui::Context, project: &Project, results: &Arc<Vec<CaseResult>>) {
    let mut open = is_open(ctx);
    if !open {
        return;
    }
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.get_or_insert_with(St::new);
        detach::native_window(ctx, "export_window", "Export", [560.0, 520.0], &mut open, |ui| body(ui, st, project, results));
    });
    if !open {
        close(ctx);
    }
}

fn body(ui: &mut egui::Ui, st: &mut St, project: &Project, results: &Arc<Vec<CaseResult>>) {
    let dark = ui.visuals().dark_mode;
    // collect a finished export
    if let Some(job) = &st.job {
        let done = job.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(r) = done {
            st.answer = Some(r);
            st.job = None;
        } else {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(150));
        }
    }
    ui.horizontal_wrapped(|ui| {
        for k in ExportKind::ALL {
            if ui.selectable_label(st.kind == k, k.label()).clicked() && st.kind != k {
                st.kind = k;
                st.answer = None;
            }
        }
    });
    ui.separator();

    let usable: Vec<usize> = (0..results.len()).filter(|&i| results[i].error.is_none()).collect();
    if st.kind.needs_results() {
        if usable.is_empty() {
            ui.label(RichText::new("Run the model first: this export reads simulation results.").color(theme::warn(dark)));
        } else {
            if !usable.contains(&st.result_ix) {
                st.result_ix = usable[0];
            }
            ui.horizontal(|ui| {
                ui.label("Case");
                let cur = case_label(&results[st.result_ix], st.result_ix);
                egui::ComboBox::from_id_salt("export_case").selected_text(cur).show_ui(ui, |ui| {
                    for &i in &usable {
                        ui.selectable_value(&mut st.result_ix, i, case_label(&results[i], i));
                    }
                });
            });
        }
    }
    let n_cases = project.cases.cases.len().max(1);
    st.case = st.case.min(n_cases - 1);

    let mut ready = !st.kind.needs_results() || !usable.is_empty();
    egui::ScrollArea::vertical().auto_shrink([false, true]).max_height(ui.available_height() - 70.0).show(ui, |ui| match st.kind {
        ExportKind::Vtu => {
            ui.label(RichText::new("Unstructured-grid fields (FE, magnetic, CFD, harmonic) for ParaView and PyVista. Several frames also write a .pvd collection.").small().weak());
            ui.horizontal(|ui| {
                ui.label("Field source");
                egui::ComboBox::from_id_salt("vtk_src")
                    .selected_text(match st.vtk_source {
                        VtkSource::Auto => "Automatic (richest field)",
                        VtkSource::Fe => "FE mesh",
                        VtkSource::Mag3d => "Magnetic 3D",
                        VtkSource::Mag2d => "Magnetic 2D / axisymmetric",
                        VtkSource::Cfd => "CFD",
                        VtkSource::Field => "Harmonic fields (WBM)",
                        VtkSource::Pde => "PDE field (2D)",
                    })
                    .show_ui(ui, |ui| {
                        for (v, l) in [(VtkSource::Auto, "Automatic (richest field)"), (VtkSource::Fe, "FE mesh"), (VtkSource::Mag3d, "Magnetic 3D"), (VtkSource::Mag2d, "Magnetic 2D / axisymmetric"), (VtkSource::Cfd, "CFD"), (VtkSource::Field, "Harmonic fields (WBM)"), (VtkSource::Pde, "PDE field (2D)")] {
                            ui.selectable_value(&mut st.vtk_source, v, l);
                        }
                    });
            });
            ui.horizontal(|ui| {
                ui.checkbox(&mut st.frame_on, "Single frame");
                ui.add_enabled(st.frame_on, egui::DragValue::new(&mut st.frame).range(0..=100_000));
            })
            .response
            .on_hover_text("Off: the last frame (or frequency 0 for harmonic fields)");
            ui.checkbox(&mut st.all_frames, "All frames (+ .pvd collection)");
            ui.horizontal(|ui| {
                ui.label("Domain filter");
                ui.add(egui::TextEdit::singleline(&mut st.domain).hint_text("component name contains …").desired_width(220.0));
            });
        }
        ExportKind::Touchstone => {
            ui.label(RichText::new("S, Z or Y parameters of impedance probes (el_zprobe) or AC transfer functions, for RF / signal-integrity tools.").small().weak());
            egui::Grid::new("ts_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                ui.label("Reference impedance Z0 [Ω]");
                ui.add(egui::DragValue::new(&mut st.ts.z0).range(0.001..=1e6).speed(0.5));
                ui.end_row();
                ui.label("Parameter");
                ui.horizontal(|ui| {
                    for p in [TouchstoneParam::S, TouchstoneParam::Z, TouchstoneParam::Y] {
                        ui.selectable_value(&mut st.ts.param, p, p.code());
                    }
                });
                ui.end_row();
                ui.label("Number format");
                ui.horizontal(|ui| {
                    for (f, l) in [(TouchstoneFormat::Ri, "RI"), (TouchstoneFormat::Ma, "MA"), (TouchstoneFormat::Db, "dB")] {
                        ui.selectable_value(&mut st.ts.format, f, l).on_hover_text(match f {
                            TouchstoneFormat::Ri => "real and imaginary part",
                            TouchstoneFormat::Ma => "magnitude and angle [°]",
                            TouchstoneFormat::Db => "20 log10 |x| and angle [°]",
                        });
                    }
                });
                ui.end_row();
                ui.label("Frequency unit");
                ui.horizontal(|ui| {
                    for u in [TouchstoneFreqUnit::Hz, TouchstoneFreqUnit::Khz, TouchstoneFreqUnit::Mhz, TouchstoneFreqUnit::Ghz] {
                        ui.selectable_value(&mut st.ts.freq_unit, u, u.code());
                    }
                });
                ui.end_row();
                ui.label("Ports");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut st.ts_ports, 0, "auto");
                    ui.selectable_value(&mut st.ts_ports, 1, "1 (.s1p)");
                    ui.selectable_value(&mut st.ts_ports, 2, "2 (.s2p)");
                });
                ui.end_row();
                ui.label("Port 1 probe");
                ui.add(egui::TextEdit::singleline(&mut st.ts_probe).hint_text("el_zprobe name (optional)").desired_width(220.0));
                ui.end_row();
                if st.ts_ports == 2 {
                    ui.label("Port 2 probe");
                    ui.add(egui::TextEdit::singleline(&mut st.ts_probe2).hint_text("el_zprobe name (optional)").desired_width(220.0));
                    ui.end_row();
                    ui.label("S21 channel");
                    ui.add(egui::TextEdit::singleline(&mut st.ts_s21).hint_text("component / channel (optional)").desired_width(220.0));
                    ui.end_row();
                    ui.label("Reference channel");
                    ui.add(egui::TextEdit::singleline(&mut st.ts_ref).hint_text("H = out / ref (optional)").desired_width(220.0));
                    ui.end_row();
                }
            });
            if st.ts_ports == 2 {
                ui.checkbox(&mut st.ts.reciprocal, "Assume reciprocity (S12 = S21)");
            }
        }
        ExportKind::Spice => {
            ui.label(RichText::new("Standard SPICE3 netlist of the electrical circuit (el_* components). No run is needed.").small().weak());
            ui.horizontal(|ui| {
                ui.label("Model case");
                ui.add(egui::DragValue::new(&mut st.case).range(0..=n_cases - 1)).on_hover_text("Case that fixes the parametric values");
            });
            ui.checkbox(&mut st.include_analysis, "Analysis directives (.OP, .TRAN, .AC, .DC)");
            ui.checkbox(&mut st.include_node_map, "Node map comment (SPICE node -> component pin)");
            if !project.components.iter().any(|c| c.kind.starts_with("el_")) {
                ui.label(RichText::new("The model has no electrical components.").color(theme::warn(dark)));
                ready = false;
            }
        }
        ExportKind::Fmu => {
            ui.label(RichText::new("FMI Co-Simulation FMU of the model: live controls are inputs, result channels outputs, case parameters parameters. Needs a Transient study.").small().weak());
            egui::Grid::new("fmu_grid").num_columns(2).spacing([8.0, 5.0]).show(ui, |ui| {
                ui.label("FMI version");
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut st.fmu_version, FmiVersion::V2, "2.0");
                    ui.selectable_value(&mut st.fmu_version, FmiVersion::V3, "3.0");
                });
                ui.end_row();
                ui.label("Model case");
                ui.add(egui::DragValue::new(&mut st.case).range(0..=n_cases - 1));
                ui.end_row();
                ui.label("Identifier");
                ui.add(egui::TextEdit::singleline(&mut st.fmu_ident).hint_text(fmu_export::sanitize_identifier(&project.name)).desired_width(220.0));
                ui.end_row();
                ui.label("Author");
                ui.add(egui::TextEdit::singleline(&mut st.fmu_author).desired_width(220.0));
                ui.end_row();
            });
            ui.checkbox(&mut st.fmu_require_binary, "Fail when the omp-fmu library is missing").on_hover_text("Off: write the FMU without a binary (description and resources only)");
            let lib = st.fmu_lib.get_or_insert_with(fmu_export::locate_fmu_library).clone();
            match lib {
                Some(p) => {
                    ui.label(RichText::new(format!("omp-fmu library: {}", p.display())).small().color(theme::success(dark)));
                }
                None => {
                    ui.label(RichText::new("omp-fmu library not found (cargo build --release -p omp-fmu, or OMP_FMU_LIB): the FMU will hold the description and resources only.").small().color(theme::warn(dark)));
                }
            }
            if !matches!(project.study.kind, omp::model::StudyKind::Transient) {
                ui.label(RichText::new("The study is not Transient: change it in Run Setup first.").color(theme::warn(dark)));
                ready = false;
            }
        }
    });

    ui.separator();
    ui.horizontal(|ui| {
        let busy = st.job.is_some();
        if ui.add_enabled(ready && !busy, egui::Button::new(RichText::new("Export…").strong())).clicked() {
            start(ui.ctx(), st, project, results);
        }
        if busy {
            ui.spinner();
            ui.label(RichText::new("writing …").small().weak());
        }
    });
    match &st.answer {
        Some(Ok(m)) => {
            ui.label(RichText::new(m).small().color(theme::success(dark)));
        }
        Some(Err(e)) => {
            ui.label(RichText::new(e).small().color(theme::error(dark)));
        }
        None => {}
    }
}

fn case_label(r: &CaseResult, i: usize) -> String {
    if r.case_name.is_empty() { format!("Case {i}") } else { format!("{i}: {}", r.case_name) }
}

fn start(ctx: &egui::Context, st: &mut St, project: &Project, results: &Arc<Vec<CaseResult>>) {
    let stem = {
        let n = fmu_export::sanitize_identifier(&project.name);
        if n.is_empty() { "model".to_string() } else { n }
    };
    let (filter_name, exts): (&str, &[&str]) = match st.kind {
        ExportKind::Vtu => ("VTK unstructured grid", &["vtu"]),
        ExportKind::Touchstone => ("Touchstone", if st.ts_ports == 2 { &["s2p"] } else { &["s1p", "s2p"] }),
        ExportKind::Spice => ("SPICE netlist", &["cir"]),
        ExportKind::Fmu => ("FMU", &["fmu"]),
    };
    let dflt = format!("{stem}.{}", exts[0]);
    let Some(path) = rfd::FileDialog::new().add_filter(filter_name, exts).set_file_name(dflt).save_file() else {
        return;
    };
    let answer: Answer = Arc::new(Mutex::new(None));
    st.job = Some(answer.clone());
    st.answer = None;
    let ctx = ctx.clone();
    let kind = st.kind;
    let results = results.clone();
    let project = omp::subassembly::rooted(project).into_owned();
    let ix = st.result_ix;
    let vtk = VtkOptions {
        source: st.vtk_source,
        frame: st.frame_on.then_some(st.frame),
        domain: opt(&st.domain),
        all_frames: st.all_frames,
    };
    let mut ts = st.ts.clone();
    ts.ports = (st.ts_ports > 0).then_some(st.ts_ports);
    ts.probe = opt(&st.ts_probe);
    ts.port2_probe = opt(&st.ts_probe2);
    ts.s21_channel = opt(&st.ts_s21);
    ts.ref_channel = opt(&st.ts_ref);
    let spice = SpiceOptions { case: st.case, include_analysis: st.include_analysis, include_node_map: st.include_node_map };
    let fmu = FmuOptions { version: st.fmu_version, case: st.case, model_identifier: opt(&st.fmu_ident), require_binary: st.fmu_require_binary, author: st.fmu_author.clone(), ..Default::default() };
    std::thread::spawn(move || {
        let r: Result<String, String> = match kind {
            ExportKind::Vtu => results.get(ix).ok_or_else(|| "no result".to_string()).and_then(|res| export::export_vtk(&path, res, &vtk)).map(summary),
            ExportKind::Touchstone => results.get(ix).ok_or_else(|| "no result".to_string()).and_then(|res| export::export_touchstone(&path, res, &ts)).map(summary),
            ExportKind::Spice => export::export_spice(&path, &project, &spice).map(summary),
            ExportKind::Fmu => fmu_export::write_fmu(&project, &fmu, &path).map(|o| {
                let mut s = format!(
                    "Wrote {} ({} bytes): FMI {}, {} input(s), {} output(s), {} parameter(s){}.",
                    path.display(),
                    o.bytes.len(),
                    o.version.text(),
                    o.spec.inputs.len(),
                    o.spec.outputs.len(),
                    o.spec.params.len(),
                    if o.has_binary { format!(", binary for {}", o.platform) } else { ", no binary (description only)".into() }
                );
                for n in &o.notes {
                    s.push_str(&format!("\n{n}"));
                }
                s
            }),
        };
        *answer.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        ctx.request_repaint();
    });
}

fn summary(s: export::ExportSummary) -> String {
    let mut t = format!("Wrote {} ({} bytes, {} record(s)). {}", s.path.display(), s.bytes, s.records, s.note);
    for f in &s.extra_files {
        t.push_str(&format!("\nalso {}", f.display()));
    }
    t
}
