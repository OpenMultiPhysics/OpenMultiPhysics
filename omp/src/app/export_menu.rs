//! The Export sheet, the one place for result and model files: CSV, report, image / video, ParaView VTU / PVD,
//! interactive HTML 3D viewer, glTF, FMU (Co-Simulation), ROM, SPICE netlist, Touchstone, pyomp script and
//! topology design. CSV, report, image, ROM and topology are drawn by the caller (`extra`).
//! Files are written on a background thread; the pinned bottom footer shows progress and status.

use super::detach;
use super::icons::{self, ui as ic};
use super::numfield;
use super::theme;
use super::viewkit::{self, Severity};
use eframe::egui::{self, RichText};
use omp::export::{
    self, SpiceOptions, TouchstoneFormat, TouchstoneFreqUnit, TouchstoneOptions, TouchstoneParam, VtkOptions, VtkSource,
};
use omp::fmu_export::{self, FmiVersion, FmuOptions};
use omp::model::Project;
use omp::run::CaseResult;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// What the Export sheet exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportKind {
    ResultsCsv,
    Report,
    Image,
    Vtu,
    Html3d,
    Gltf,
    Fmu,
    Rom,
    Spice,
    Touchstone,
    Pyomp,
    Topology,
}

impl ExportKind {
    pub const ALL: [ExportKind; 12] = [
        ExportKind::ResultsCsv,
        ExportKind::Report,
        ExportKind::Image,
        ExportKind::Vtu,
        ExportKind::Html3d,
        ExportKind::Gltf,
        ExportKind::Fmu,
        ExportKind::Rom,
        ExportKind::Spice,
        ExportKind::Touchstone,
        ExportKind::Pyomp,
        ExportKind::Topology,
    ];

    pub fn label(self) -> &'static str {
        match self {
            ExportKind::ResultsCsv => "CSV",
            ExportKind::Report => "Report",
            ExportKind::Image => "Image / video",
            ExportKind::Vtu => "VTU / PVD (ParaView)",
            ExportKind::Html3d => "HTML 3D (.html)",
            ExportKind::Gltf => "glTF 2.0 (.glb)",
            ExportKind::Fmu => "FMU (Co-Simulation)",
            ExportKind::Rom => "ROM",
            ExportKind::Spice => "SPICE netlist (.cir)",
            ExportKind::Touchstone => "Touchstone (.s1p–.s4p / .sNp)",
            ExportKind::Pyomp => "pyomp script",
            ExportKind::Topology => "Topology design",
        }
    }

    /// Whether the kind belongs to the "Results" group of the sheet (the others are "Model").
    fn is_result_file(self) -> bool {
        matches!(
            self,
            ExportKind::ResultsCsv
                | ExportKind::Report
                | ExportKind::Image
                | ExportKind::Vtu
                | ExportKind::Html3d
                | ExportKind::Gltf
        )
    }

    fn needs_results(self) -> bool {
        self.is_result_file() || self == ExportKind::Touchstone
    }

    /// Whether the caller draws the body of this kind, with its own export button.
    fn is_external(self) -> bool {
        matches!(
            self,
            ExportKind::ResultsCsv | ExportKind::Report | ExportKind::Image | ExportKind::Rom | ExportKind::Topology
        )
    }
}

/// Mutually exclusive 3-way frame selector for VTU / PVD export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VtuFrameMode {
    Single,
    All,
    Range,
}

type Answer = Arc<Mutex<Option<Result<String, String>>>>;

struct St {
    kind: ExportKind,
    /// index into the results list (VTU, Touchstone, glTF, HTML 3D)
    result_ix: usize,
    vtk_source: VtkSource,
    vtu_mode: VtuFrameMode,
    vtu_use_last: bool,
    frame: usize,
    frame_start: usize,
    frame_end: usize,
    domain: String,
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
    gltf_animate: bool,
    html_animate: bool,
    html_dark: Option<bool>,
    /// Selected result quantity keys for HTML 3D export (`None` before initialization -> all selected).
    html_quantities: Option<HashSet<String>>,
    /// Cache key `(results_ptr, result_ix, n_frames, n_modes)` for `html_qty_cache`.
    html_qty_res_key: Option<(usize, usize, usize, usize)>,
    /// Cached available quantities of the currently selected HTML 3D result case.
    html_qty_cache: Vec<omp::html3d::Html3dQuantity>,
    /// Search filter inside the HTML 3D quantity picker when many quantities exist.
    html_qty_filter: String,
    job: Option<Answer>,
    answer: Option<Result<String, String>>,
}

impl St {
    fn new() -> Self {
        St {
            kind: ExportKind::ResultsCsv,
            result_ix: 0,
            vtk_source: VtkSource::Auto,
            vtu_mode: VtuFrameMode::Single,
            vtu_use_last: true,
            frame: 0,
            frame_start: 0,
            frame_end: 0,
            domain: String::new(),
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
            gltf_animate: true,
            html_animate: true,
            html_dark: None,
            html_quantities: None,
            html_qty_res_key: None,
            html_qty_cache: Vec::new(),
            html_qty_filter: String::new(),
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
    viewkit::window_open(ctx, open_id())
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    viewkit::set_window_open(ctx, open_id(), open);
}

fn request_id() -> egui::Id {
    egui::Id::unique("omp_export_sheet_request")
}

fn request_sheet(ctx: &egui::Context) {
    ctx.data_mut(|d| d.insert_temp(request_id(), true));
    ctx.request_repaint();
}

/// True once after [`open`] / [`open_for_case`]: the caller opens the Export sheet.
pub fn take_open_request(ctx: &egui::Context) -> bool {
    ctx.data_mut(|d| d.remove_temp::<bool>(request_id())).unwrap_or(false)
}

/// Opens the Export sheet as a window of its own, on the same kind.
pub fn pop_out(ctx: &egui::Context) {
    set_open(ctx, true);
    ctx.request_repaint();
}

/// Selects `kind` and requests the Export sheet.
pub fn open(ctx: &egui::Context, kind: ExportKind) {
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let st = s.get_or_insert_with(St::new);
        if st.kind != kind {
            st.answer = None;
        }
        st.kind = kind;
    });
    request_sheet(ctx);
}

fn opt(s: &str) -> Option<String> {
    let t = s.trim();
    (!t.is_empty()).then(|| t.to_string())
}

/// Renders the Export sheet body, optionally locked to one [`ExportKind`]. `extra` draws the kinds the caller
/// owns (CSV, report, image / video, ROM, topology design).
/// Returns `true` if the user asked for the Action Recorder window.
pub fn show_contents_kind(
    ui: &mut egui::Ui,
    kind: Option<ExportKind>,
    project: &Project,
    results: &Arc<Vec<CaseResult>>,
    model_path: Option<&Path>,
    recorded_actions: usize,
    extra: &mut dyn FnMut(&mut egui::Ui, ExportKind),
) -> bool {
    STATE.with(|s| {
        // taken out while drawing, so that `extra` may call back into this module
        let mut st = s.borrow_mut().take().unwrap_or_else(St::new);
        if let Some(k) = kind
            && st.kind != k
        {
            st.kind = k;
            st.answer = None;
        }
        let open_recorder = body(ui, &mut st, project, results, model_path, recorded_actions, kind.is_some(), extra);
        let mut slot = s.borrow_mut();
        // a selection made by `extra` (another kind) wins over the state drawn here
        if let Some(newer) = slot.take() {
            st.kind = newer.kind;
            st.result_ix = newer.result_ix;
        }
        *slot = Some(st);
        open_recorder
    })
}

/// [`show_contents_kind`] with all kinds to choose from.
pub fn show_contents(
    ui: &mut egui::Ui,
    project: &Project,
    results: &Arc<Vec<CaseResult>>,
    model_path: Option<&Path>,
    recorded_actions: usize,
    extra: &mut dyn FnMut(&mut egui::Ui, ExportKind),
) -> bool {
    show_contents_kind(ui, None, project, results, model_path, recorded_actions, extra)
}

/// Draws the popped-out Export window when open.
/// Returns `true` if the user asked for the Action Recorder window.
pub fn show(
    ctx: &egui::Context,
    project: &Project,
    results: &Arc<Vec<CaseResult>>,
    model_path: Option<&Path>,
    recorded_actions: usize,
    extra: &mut dyn FnMut(&mut egui::Ui, ExportKind),
) -> bool {
    let mut open = is_open(ctx);
    if !open {
        return false;
    }
    let mut open_recorder = false;
    detach::native_window(ctx, "export_window", "Export", [660.0, 560.0], &mut open, |ui| {
        open_recorder |= show_contents(ui, project, results, model_path, recorded_actions, extra);
    });
    if !open {
        set_open(ctx, false);
    }
    open_recorder
}

fn max_vtu_frame(r: &CaseResult) -> usize {
    let mut n = r.frame_count();
    if let Some(cfd) = &r.cfd {
        for d in &cfd.domains {
            n = n.max(d.frames.len());
        }
    }
    if let Some(mag) = &r.mag {
        for d in &mag.domains {
            n = n.max(d.frames.len());
        }
    }
    if let Some(mag3) = &r.mag_3d {
        for d in &mag3.domains {
            n = n.max(d.frames.len());
        }
    }
    for f in &r.fields {
        n = n.max(f.freqs.len());
    }
    for p in &r.pde_fields {
        n = n.max(p.frames.len());
    }
    n.saturating_sub(1)
}

fn model_case_label(project: &Project, i: usize) -> String {
    match project.cases.cases.get(i) {
        Some(c) if !c.name.trim().is_empty() => format!("{i}: {}", c.name.trim()),
        _ => format!("Case {i}"),
    }
}

fn model_case_combo(ui: &mut egui::Ui, id: &str, project: &Project, case_ix: &mut usize) {
    let n_cases = project.cases.cases.len().max(1);
    *case_ix = (*case_ix).min(n_cases - 1);
    let cur = model_case_label(project, *case_ix);
    egui::ComboBox::from_id_salt(id)
        .selected_text(cur)
        .show_ui(ui, |ui| {
            for i in 0..n_cases {
                ui.selectable_value(case_ix, i, model_case_label(project, i));
            }
        })
        .response
        .on_hover_text("Model case that supplies parametric values");
}

fn has_native_sparam_spectra(res: Option<&CaseResult>) -> bool {
    let Some(r) = res else { return false };
    r.spectra.iter().any(|sp| {
        !sp.freq.is_empty()
            && sp.freq.len() == sp.data.len()
            && matches!(crate::app::rf_view::parse_sparam_name(&sp.name), Some((_, _, false)))
    })
}

fn touchstone_candidates(project: &Project, res: Option<&CaseResult>) -> (Vec<String>, Vec<String>) {
    let mut probes: Vec<String> = Vec::new();
    let mut ac_channels: Vec<String> = Vec::new();
    for c in &project.components {
        if c.kind == "el_zprobe" && !probes.contains(&c.name) {
            probes.push(c.name.clone());
        }
    }
    if let Some(r) = res {
        for sp in &r.spectra {
            if sp.name == "|Z|" && !sp.freq.is_empty() && !probes.contains(&sp.comp) {
                probes.push(sp.comp.clone());
            }
            if let Some(base) = sp.name.strip_suffix(" amplitude")
                && !sp.freq.is_empty()
            {
                let ph_name = format!("{base} phase");
                if r.spectra.iter().any(|q| q.comp == sp.comp && q.name == ph_name && q.freq.len() == sp.freq.len()) {
                    let lbl = format!("{}: {base}", sp.comp);
                    if !ac_channels.contains(&lbl) {
                        ac_channels.push(lbl);
                    }
                }
            }
        }
    }
    probes.sort_by_key(|s| s.to_lowercase());
    ac_channels.sort_by_key(|s| s.to_lowercase());
    (probes, ac_channels)
}

fn optional_combo(ui: &mut egui::Ui, id: &str, value: &mut String, options: &[String], auto_label: &str) {
    let shown = if value.trim().is_empty() { auto_label.to_string() } else { value.clone() };
    egui::ComboBox::from_id_salt(id).selected_text(shown).width(240.0).show_ui(ui, |ui| {
        if ui.selectable_label(value.trim().is_empty(), auto_label).clicked() {
            value.clear();
        }
        if !value.trim().is_empty() && !options.iter().any(|o| o == value) {
            let cur = value.clone();
            let _ = ui.selectable_label(true, cur);
        }
        for o in options {
            if ui.selectable_label(value == o, o).clicked() {
                *value = o.clone();
            }
        }
    });
}

fn body(
    ui: &mut egui::Ui,
    st: &mut St,
    project: &Project,
    results: &Arc<Vec<CaseResult>>,
    model_path: Option<&Path>,
    recorded_actions: usize,
    hide_tabs: bool,
    extra: &mut dyn FnMut(&mut egui::Ui, ExportKind),
) -> bool {
    let dark = ui.visuals().dark_mode;
    let mut open_recorder = false;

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

    let usable: Vec<usize> = (0..results.len()).filter(|&i| results[i].error.is_none()).collect();
    if !usable.is_empty() && !usable.contains(&st.result_ix) {
        st.result_ix = usable[0];
    }
    let n_cases = project.cases.cases.len().max(1);
    st.case = st.case.min(n_cases - 1);

    let has_circuit = project.components.iter().any(|c| omp::library::is_kind_family(&c.kind, "circuit"));
    let blocked: Option<&str> = if st.kind.needs_results() && usable.is_empty() {
        Some("Run the study first: this export reads its results")
    } else if st.kind == ExportKind::Spice && !has_circuit {
        Some("The model has no electrical (el_*) components")
    } else if st.kind == ExportKind::Fmu && !matches!(project.study.kind, omp::model::StudyKind::Transient) {
        Some("An FMU needs a Transient study (Study tab)")
    } else if matches!(st.kind, ExportKind::Gltf | ExportKind::Html3d)
        && !results.get(st.result_ix).is_some_and(omp::html3d::has_exportable_3d)
    {
        Some("The selected result case has no 3D bodies or FE meshes")
    } else {
        None
    };

    // Reserve footer first using Panel::bottom so Export button and status banner never clip.
    egui::Panel::bottom("export_center_footer")
        .resizable(false)
        .show_separator_line(true)
        .frame(egui::Frame::new().inner_margin(egui::Margin { left: 0, right: 0, top: 8, bottom: 2 }))
        .show(ui, |ui| {
            if let Some(ans) = &st.answer {
                match ans {
                    Ok(m) => viewkit::status_banner(ui, Severity::Success, m),
                    Err(e) => viewkit::status_banner(ui, Severity::Error, e),
                }
                ui.add_space(theme::SP_XS);
            }
            ui.horizontal_wrapped(|ui| {
                let busy = st.job.is_some();
                if st.kind == ExportKind::Pyomp {
                    let accent_bg = theme::solid_accent_bg(dark);
                    let ink = theme::on_solid(accent_bg);
                    if ui
                        .add(
                            egui::Button::new((
                                icons::atom_colored(ic::POP_OUT, 14.0, ink),
                                RichText::new("Open action recorder").color(ink).strong(),
                            ))
                            .fill(accent_bg),
                        )
                        .clicked()
                    {
                        open_recorder = true;
                    }
                } else if !st.kind.is_external() || blocked.is_some() {
                    let accent_bg = theme::solid_accent_bg(dark);
                    let ink = theme::on_solid(accent_bg);
                    let ready = blocked.is_none();
                    let btn = if ready && !busy {
                        egui::Button::new((
                            icons::atom_colored(ic::EXPORT, 14.0, ink),
                            RichText::new("Export…").color(ink).strong(),
                        ))
                        .fill(accent_bg)
                    } else {
                        egui::Button::new((icons::atom(ic::EXPORT), RichText::new("Export…").strong()))
                    };
                    if ui
                        .add_enabled(ready && !busy, btn)
                        .on_disabled_hover_text(blocked.unwrap_or("An export is being written"))
                        .clicked()
                    {
                        start(ui.ctx(), st, project, results, model_path, dark);
                    }
                    if busy {
                        ui.spinner();
                        ui.label(RichText::new("Writing export…").small().weak());
                    }
                }
            });
        });

    // Kind selector, in two groups (hidden when locked to one kind, such as the FMU page)
    if hide_tabs {
        ui.label(theme::semibold(st.kind.label()).size(16.0).color(theme::ink_primary(dark)));
        ui.add_space(4.0);
    } else {
        for (group, results_group) in [("Results", true), ("Model", false)] {
            ui.horizontal_top(|ui| {
                // a fixed label column keeps the wrapped kinds of both groups aligned
                ui.allocate_ui_with_layout(
                    egui::vec2(56.0, ui.spacing().interact_size.y),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_min_width(56.0);
                        ui.label(RichText::new(group).strong());
                    },
                );
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                    for k in ExportKind::ALL.into_iter().filter(|k| k.is_result_file() == results_group) {
                        if ui.selectable_label(st.kind == k, k.label()).clicked() && st.kind != k {
                            st.kind = k;
                            st.answer = None;
                        }
                    }
                });
            });
        }
    }
    ui.separator();

    egui::ScrollArea::vertical().id_salt("export_center_body").auto_shrink([false, false]).show(ui, |ui| {
        // the one place that says why Export is disabled
        if let Some(why) = blocked {
            viewkit::status_banner(ui, Severity::Warn, &format!("{why}."));
        }
        if st.kind.needs_results() {
            if usable.is_empty() {
                return;
            }
            // the CSV export and the report have their own choice of cases
            if !matches!(st.kind, ExportKind::ResultsCsv | ExportKind::Report | ExportKind::Image) {
                ui.horizontal(|ui| {
                    ui.label("Result case");
                    let cur = case_label(&results[st.result_ix], st.result_ix);
                    egui::ComboBox::from_id_salt("export_case").selected_text(cur).show_ui(ui, |ui| {
                        for &i in &usable {
                            ui.selectable_value(&mut st.result_ix, i, case_label(&results[i], i));
                        }
                    });
                });
                ui.add_space(theme::SP_XS);
            }
        }

        match st.kind {
            ExportKind::ResultsCsv
            | ExportKind::Report
            | ExportKind::Image
            | ExportKind::Rom
            | ExportKind::Topology => extra(ui, st.kind),
            ExportKind::Vtu => {
                ui.label(RichText::new("Unstructured-grid fields (FE, magnetic, CFD, harmonic, PDE) for ParaView and PyVista. Multi-frame exports also write a .pvd collection.").small().weak());
                ui.add_space(theme::SP_XS);
                let max_f = results.get(st.result_ix).map(max_vtu_frame).unwrap_or(0);
                st.frame = st.frame.min(max_f);
                st.frame_start = st.frame_start.min(max_f);
                st.frame_end = st.frame_end.clamp(st.frame_start, max_f);

                egui::Grid::new("vtu_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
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
                            for (v, l) in [
                                (VtkSource::Auto, "Automatic (richest field)"),
                                (VtkSource::Fe, "FE mesh"),
                                (VtkSource::Mag3d, "Magnetic 3D"),
                                (VtkSource::Mag2d, "Magnetic 2D / axisymmetric"),
                                (VtkSource::Cfd, "CFD"),
                                (VtkSource::Field, "Harmonic fields (WBM)"),
                                (VtkSource::Pde, "PDE field (2D)"),
                            ] {
                                ui.selectable_value(&mut st.vtk_source, v, l);
                            }
                        });
                    ui.end_row();

                    ui.label("Frames");
                    viewkit::segmented(
                        ui,
                        &mut st.vtu_mode,
                        &[
                            (VtuFrameMode::Single, "Single"),
                            (VtuFrameMode::All, "All (+ .pvd)"),
                            (VtuFrameMode::Range, "Range (+ .pvd)"),
                        ],
                    );
                    ui.end_row();

                    match st.vtu_mode {
                        VtuFrameMode::Single => {
                            ui.label("Frame index");
                            ui.horizontal_wrapped(|ui| {
                                ui.checkbox(&mut st.vtu_use_last, "Last frame (or freq 0)");
                                if !st.vtu_use_last {
                                    numfield::bounded_drag(ui, &mut st.frame, 0.0, max_f.max(1) as f64, |dv| dv.speed(0.2));
                                    ui.label(RichText::new(format!("of 0..={max_f}")).small().weak());
                                }
                            });
                            ui.end_row();
                        }
                        VtuFrameMode::All => {
                            ui.label("Output");
                            ui.label(RichText::new(format!("All {} + ParaView .pvd collection", viewkit::plural(max_f + 1, "frame"))).small().weak());
                            ui.end_row();
                        }
                        VtuFrameMode::Range => {
                            ui.label("Frame range");
                            ui.horizontal_wrapped(|ui| {
                                numfield::bounded_drag(ui, &mut st.frame_start, 0.0, max_f as f64, |dv| dv.prefix("from ").speed(0.2));
                                if st.frame_end < st.frame_start {
                                    st.frame_end = st.frame_start;
                                }
                                numfield::bounded_drag(ui, &mut st.frame_end, st.frame_start as f64, max_f as f64, |dv| dv.prefix("to ").speed(0.2));
                                ui.label(RichText::new(viewkit::plural(st.frame_end.saturating_sub(st.frame_start) + 1, "frame")).small().weak());
                            });
                            ui.end_row();
                        }
                    }

                    ui.label("Domain filter");
                    ui.add(egui::TextEdit::singleline(&mut st.domain).hint_text("Component name contains…").desired_width(240.0));
                    ui.end_row();
                });
            }
            ExportKind::Touchstone => {
                ui.label(RichText::new("S, Z or Y parameters from multi-port S-parameter spectra (|S{r}{c}| + arg(S{r}{c})), impedance probes (el_zprobe), or AC transfer functions.").small().weak());
                ui.add_space(theme::SP_XS);
                let native_sparam = has_native_sparam_spectra(results.get(st.result_ix));
                let (probes, ac_channels) = touchstone_candidates(project, results.get(st.result_ix));
                let mut all_s21: Vec<String> = ac_channels.clone();
                for p in &probes {
                    if !all_s21.contains(p) {
                        all_s21.push(p.clone());
                    }
                }
                egui::Grid::new("ts_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label("Reference impedance Z0");
                    numfield::bounded_drag(ui, &mut st.ts.z0, 0.001, 1e6, |dv| dv.speed(0.5).suffix(" Ω"));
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
                                TouchstoneFormat::Ri => "Real and imaginary part",
                                TouchstoneFormat::Ma => "Magnitude and angle [°]",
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
                    viewkit::segmented(
                        ui,
                        &mut st.ts_ports,
                        &[(0, "Auto"), (1, "1"), (2, "2"), (3, "3"), (4, "4")],
                    );
                    ui.end_row();
                    ui.label("Port 1 probe");
                    optional_combo(ui, "ts_probe1", &mut st.ts_probe, &probes, "Auto (first el_zprobe)");
                    ui.end_row();
                    if st.ts_ports >= 2 {
                        ui.label("Port 2 probe");
                        optional_combo(ui, "ts_probe2", &mut st.ts_probe2, &probes, "Auto (second el_zprobe)");
                        ui.end_row();
                        ui.label("S21 channel");
                        optional_combo(ui, "ts_s21", &mut st.ts_s21, &all_s21, "Auto");
                        ui.end_row();
                        ui.label("Reference channel");
                        optional_combo(ui, "ts_ref", &mut st.ts_ref, &ac_channels, "None (unity reference)");
                        ui.end_row();
                    }
                });
                if native_sparam {
                    ui.add_space(theme::SP_XS);
                    ui.label(
                        RichText::new("Native N-port S-matrix spectra detected — exported directly without legacy probe/reciprocity overrides.")
                            .small()
                            .weak(),
                    );
                } else if st.ts_ports >= 2 {
                    ui.add_space(theme::SP_XS);
                    ui.checkbox(&mut st.ts.reciprocal, "Assume reciprocity (Sji = Sij)");
                }
            }
            ExportKind::Spice => {
                ui.label(RichText::new("Standard SPICE3 netlist of the electrical circuit (el_* components). No simulation run is needed.").small().weak());
                ui.add_space(theme::SP_XS);
                ui.horizontal(|ui| {
                    ui.label("Model case");
                    model_case_combo(ui, "spice_case_combo", project, &mut st.case);
                });
                ui.checkbox(&mut st.include_analysis, "Analysis directives (.OP, .TRAN, .AC, .DC)");
                ui.checkbox(&mut st.include_node_map, "Node map comment (SPICE node → component pin)");
            }
            ExportKind::Fmu => {
                ui.label(RichText::new("FMI Co-Simulation FMU of the model: live controls are inputs, result channels are outputs, and case parameters are FMU parameters. Requires a Transient study.").small().weak());
                ui.add_space(theme::SP_XS);
                egui::Grid::new("fmu_grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label("FMI version");
                    viewkit::segmented(ui, &mut st.fmu_version, &[(FmiVersion::V2, "2.0"), (FmiVersion::V3, "3.0")]);
                    ui.end_row();
                    ui.label("Model case");
                    model_case_combo(ui, "fmu_case_combo", project, &mut st.case);
                    ui.end_row();
                    ui.label("Identifier");
                    ui.add(egui::TextEdit::singleline(&mut st.fmu_ident).hint_text(fmu_export::sanitize_identifier(&project.name)).desired_width(240.0));
                    ui.end_row();
                    ui.label("Author");
                    ui.add(egui::TextEdit::singleline(&mut st.fmu_author).desired_width(240.0));
                    ui.end_row();
                });
                ui.add_space(theme::SP_XS);
                ui.checkbox(&mut st.fmu_require_binary, "Fail when the omp-fmu library is missing")
                    .on_hover_text("Off: write the FMU without a binary (description and resources only)");
                ui.add_space(theme::SP_XS);
                let lib = st.fmu_lib.get_or_insert_with(fmu_export::locate_fmu_library).clone();
                match lib {
                    Some(p) => viewkit::status_banner(ui, Severity::Success, &format!("omp-fmu library found: {}", p.display())),
                    None => {
                        viewkit::status_banner(
                            ui,
                            Severity::Warn,
                            "The FMU runtime library was not found: the FMU will contain the description and resources only.",
                        );
                        egui::CollapsingHeader::new(RichText::new("More").small()).id_salt("fmu_lib_help").show(
                            ui,
                            |ui| {
                                ui.label(
                                    RichText::new(
                                        "Release packages include it. In a source build, build the omp-fmu package or set \
                                         OMP_FMU_LIB to the library file.",
                                    )
                                    .small()
                                    .weak(),
                                );
                            },
                        );
                    }
                }
            }
            ExportKind::Gltf => {
                ui.label(RichText::new("Binary glTF 2.0 (.glb) with 3D rigid bodies, FE meshes, scalar vertex colors, materials, and optional animation keyframes.").small().weak());
                ui.add_space(theme::SP_XS);
                if let Some(res) = results.get(st.result_ix) {
                    if omp::html3d::has_exportable_3d(res) {
                        let n_frames = res.frame_count();
                        let has_anim = n_frames > 1;
                        let text = format!("Include keyframe animation ({})", viewkit::plural(n_frames, "frame"));
                        ui.add_enabled(has_anim, egui::Checkbox::new(&mut st.gltf_animate, text))
                            .on_disabled_hover_text("The result has a single frame");
                    }
                }
            }
            ExportKind::Html3d => {
                ui.label(RichText::new("Self-contained interactive 3D HTML viewer (.html) with 3D assets, selected result quantities, playback controls, and offline ray-traced export.").small().weak());
                ui.add_space(theme::SP_XS);
                if let Some(res) = results.get(st.result_ix) {
                    if omp::html3d::has_exportable_3d(res) {
                        let n_frames = res.frame_count();
                        let has_anim = n_frames > 1;
                        let text = format!("Include animation playback ({})", viewkit::plural(n_frames, "frame"));
                        ui.add_enabled(has_anim, egui::Checkbox::new(&mut st.html_animate, text))
                            .on_disabled_hover_text("The result has a single frame");
                        let html_dark = st.html_dark.get_or_insert(dark);
                        ui.checkbox(html_dark, "Dark viewer background");

                        let res_key = (Arc::as_ptr(results) as usize, st.result_ix, n_frames, res.modes.len());
                        if st.html_qty_res_key != Some(res_key) {
                            let avail = omp::html3d::available_quantities(res);
                            let all_keys: HashSet<String> = avail.iter().map(|q| q.key.clone()).collect();
                            st.html_qty_cache = avail;
                            st.html_quantities = Some(all_keys);
                            st.html_qty_res_key = Some(res_key);
                            st.html_qty_filter.clear();
                        }
                        if st.html_quantities.is_none() {
                            st.html_quantities = Some(st.html_qty_cache.iter().map(|q| q.key.clone()).collect());
                        }

                        ui.add_space(theme::SP_SM);
                        let qty_cache = &st.html_qty_cache;
                        let total = qty_cache.len();
                        if total == 0 {
                            ui.label(
                                RichText::new("No scalar result field overlays in this case — 3D geometry and motion will be exported.")
                                    .small()
                                    .weak(),
                            );
                        } else if let Some(selected) = st.html_quantities.as_mut() {
                            let n_sel = qty_cache.iter().filter(|q| selected.contains(&q.key)).count();
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new(format!("Result quantities to include ({n_sel} / {total} selected)")).strong());
                                if ui.small_button("Select all").clicked() {
                                    selected.clear();
                                    selected.extend(qty_cache.iter().map(|q| q.key.clone()));
                                }
                                if ui.small_button("Select none").clicked() {
                                    selected.clear();
                                }
                            });

                            if total > 6 {
                                ui.add_space(theme::SP_XS);
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::TextEdit::singleline(&mut st.html_qty_filter)
                                            .hint_text("Filter quantities…")
                                            .desired_width(220.0),
                                    );
                                    if !st.html_qty_filter.is_empty()
                                        && icons::tool_button(ui, ic::CLOSE, 12.0, "Clear filter").clicked()
                                    {
                                        st.html_qty_filter.clear();
                                    }
                                });
                            }

                            ui.add_space(theme::SP_XS);
                            let filter_q = st.html_qty_filter.trim().to_ascii_lowercase();
                            let mut groups: BTreeMap<&str, Vec<&omp::html3d::Html3dQuantity>> = BTreeMap::new();
                            for q in qty_cache {
                                if !filter_q.is_empty()
                                    && !q.label.to_ascii_lowercase().contains(&filter_q)
                                    && !q.group.to_ascii_lowercase().contains(&filter_q)
                                    && !q.unit.to_ascii_lowercase().contains(&filter_q)
                                {
                                    continue;
                                }
                                let grp = if q.group.trim().is_empty() { "General" } else { q.group.as_str() };
                                groups.entry(grp).or_default().push(q);
                            }
                            for list in groups.values_mut() {
                                list.sort_by_key(|q| q.label.to_ascii_lowercase());
                            }

                            egui::Frame::new()
                                .fill(theme::well_fill(dark))
                                .stroke(egui::Stroke::new(1.0, theme::border_subtle(dark)))
                                .corner_radius(theme::r_sm())
                                .inner_margin(egui::Margin::symmetric(8, 6))
                                .show(ui, |ui| {
                                    egui::ScrollArea::vertical()
                                        .id_salt("html3d_qty_list")
                                        .max_height(210.0)
                                        .auto_shrink([false, true])
                                        .show(ui, |ui| {
                                            if groups.is_empty() {
                                                ui.label(RichText::new("No quantities match the current filter.").small().weak());
                                                return;
                                            }
                                            let multi_group = groups.len() > 1;
                                            for (grp, list) in &groups {
                                                let grp_sel = list.iter().filter(|q| selected.contains(&q.key)).count();
                                                let hdr = format!("{grp} ({grp_sel}/{})", list.len());
                                                if multi_group {
                                                    let mut ch = egui::CollapsingHeader::new(RichText::new(hdr).strong())
                                                        .id_salt(("html3d_qty_grp", *grp))
                                                        .default_open(true);
                                                    if !filter_q.is_empty() {
                                                        ch = ch.open(Some(true));
                                                    }
                                                    ch.show(ui, |ui| {
                                                        for q in list {
                                                            let mut checked = selected.contains(&q.key);
                                                            ui.horizontal(|ui| {
                                                                if ui.checkbox(&mut checked, &q.label).changed() {
                                                                    if checked {
                                                                        selected.insert(q.key.clone());
                                                                    } else {
                                                                        selected.remove(&q.key);
                                                                    }
                                                                }
                                                                if !q.unit.is_empty() {
                                                                    ui.label(RichText::new(format!("[{}]", q.unit)).small().weak());
                                                                }
                                                            });
                                                        }
                                                    });
                                                } else {
                                                    ui.label(RichText::new(hdr).small().strong());
                                                    for q in list {
                                                        let mut checked = selected.contains(&q.key);
                                                        ui.horizontal(|ui| {
                                                            if ui.checkbox(&mut checked, &q.label).changed() {
                                                                if checked {
                                                                    selected.insert(q.key.clone());
                                                                } else {
                                                                    selected.remove(&q.key);
                                                                }
                                                            }
                                                            if !q.unit.is_empty() {
                                                                ui.label(RichText::new(format!("[{}]", q.unit)).small().weak());
                                                            }
                                                        });
                                                    }
                                                }
                                            }
                                        });
                                });

                            if n_sel == 0 {
                                ui.add_space(theme::SP_XS);
                                ui.label(
                                    RichText::new("No scalar result overlays selected — only 3D geometry and motion will be exported.")
                                        .small()
                                        .weak(),
                                );
                            }
                        }
                    }
                }
            }
            ExportKind::Pyomp => {
                ui.label(RichText::new("Record GUI model edits, study runs, and exports into a reproducible pyomp Python script or omp-cli shell script.").small().weak());
                ui.add_space(theme::SP_SM);
                viewkit::status_banner(
                    ui,
                    Severity::Info,
                    &format!("{} recorded in this model. Use the action recorder to start or stop recording, read the code, copy it, or save .py / .sh scripts.", viewkit::plural(recorded_actions, "action")),
                );
            }
        }
    });

    open_recorder
}

fn case_label(r: &CaseResult, i: usize) -> String {
    if r.case_name.is_empty() { format!("Case {i}") } else { format!("{i}: {}", r.case_name) }
}

fn start(
    ctx: &egui::Context,
    st: &mut St,
    project: &Project,
    results: &Arc<Vec<CaseResult>>,
    model_path: Option<&Path>,
    dark: bool,
) {
    let stem = {
        let n = fmu_export::sanitize_identifier(&project.name);
        if n.is_empty() { "model".to_string() } else { n }
    };
    let (filter_name, exts, suffix): (&str, &[&str], &str) = match st.kind {
        ExportKind::Vtu => ("VTK unstructured grid", &["vtu"], ".vtu"),
        ExportKind::Touchstone => match st.ts_ports {
            1 => ("Touchstone", &["s1p"], ".s1p"),
            2 => ("Touchstone", &["s2p"], ".s2p"),
            3 => ("Touchstone", &["s3p"], ".s3p"),
            4 => ("Touchstone", &["s4p"], ".s4p"),
            _ => ("Touchstone", &["s1p", "s2p", "s3p", "s4p", "s5p", "s6p", "s7p", "s8p", "s9p"], ".s2p"),
        },
        ExportKind::Spice => ("SPICE netlist", &["cir"], ".cir"),
        ExportKind::Fmu => ("FMU", &["fmu"], ".fmu"),
        ExportKind::Gltf => ("glTF 2.0 Binary", &["glb"], ".glb"),
        ExportKind::Html3d => ("HTML 3D Viewer", &["html"], "_3d.html"),
        // drawn and written by the caller
        ExportKind::Pyomp
        | ExportKind::ResultsCsv
        | ExportKind::Report
        | ExportKind::Image
        | ExportKind::Rom
        | ExportKind::Topology => return,
    };
    let dflt = format!("{stem}{suffix}");
    let Some(path) = viewkit::save_dialog(filter_name, exts, dflt) else {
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
    let vtu_mode = st.vtu_mode;
    let vtu_range = (st.frame_start, st.frame_end);
    let vtk_source = st.vtk_source;
    let vtk_domain = opt(&st.domain);
    let vtk = VtkOptions {
        source: vtk_source,
        frame: match vtu_mode {
            VtuFrameMode::Single if !st.vtu_use_last => Some(st.frame),
            _ => None,
        },
        domain: vtk_domain.clone(),
        all_frames: vtu_mode == VtuFrameMode::All,
    };
    let mut ts = st.ts.clone();
    ts.ports = (st.ts_ports > 0).then_some(st.ts_ports);
    ts.probe = opt(&st.ts_probe);
    ts.port2_probe = opt(&st.ts_probe2);
    ts.s21_channel = opt(&st.ts_s21);
    ts.ref_channel = opt(&st.ts_ref);
    let spice =
        SpiceOptions { case: st.case, include_analysis: st.include_analysis, include_node_map: st.include_node_map };
    let fmu = FmuOptions {
        version: st.fmu_version,
        case: st.case,
        model_identifier: opt(&st.fmu_ident),
        require_binary: st.fmu_require_binary,
        author: st.fmu_author.clone(),
        ..Default::default()
    };
    let gltf_animate = st.gltf_animate;
    let html_animate = st.html_animate;
    let html_dark = st.html_dark.unwrap_or(dark);
    let html_include_quantities: Option<HashSet<String>> = if st.kind == ExportKind::Html3d {
        match &st.html_quantities {
            Some(sel) if !st.html_qty_cache.is_empty() && st.html_qty_cache.iter().any(|q| !sel.contains(&q.key)) => {
                Some(sel.clone())
            }
            _ => None,
        }
    } else {
        None
    };
    let texture_dir = model_path.and_then(|p| omp::render::export::model_dir(p));
    let appearances = omp::materials::component_appearances(&project);

    std::thread::spawn(move || {
        let r: Result<String, String> = match kind {
            ExportKind::Vtu => {
                results.get(ix).ok_or_else(|| "No simulation result selected.".to_string()).and_then(|res| {
                    if vtu_mode == VtuFrameMode::Range {
                        export_vtu_range(&path, res, vtk_source, vtk_domain.as_deref(), vtu_range.0, vtu_range.1)
                    } else {
                        export::export_vtk(&path, res, &vtk).map(summary)
                    }
                })
            }
            ExportKind::Touchstone => results
                .get(ix)
                .ok_or_else(|| "No simulation result selected.".to_string())
                .and_then(|res| export::export_touchstone(&path, res, &ts))
                .map(summary),
            ExportKind::Spice => export::export_spice(&path, &project, &spice).map(summary),
            ExportKind::Fmu => fmu_export::write_fmu(&project, &fmu, &path).map(|o| {
                let mut s = format!(
                    "Wrote {} ({} bytes): FMI {}, {}, {}, {}{}.",
                    path.display(),
                    o.bytes.len(),
                    o.version.text(),
                    viewkit::plural(o.spec.inputs.len(), "input"),
                    viewkit::plural(o.spec.outputs.len(), "output"),
                    viewkit::plural(o.spec.params.len(), "parameter"),
                    if o.has_binary {
                        format!(", binary for {}", o.platform)
                    } else {
                        ", no binary (description only)".into()
                    }
                );
                for n in &o.notes {
                    s.push_str(&format!("\n{n}"));
                }
                s
            }),
            ExportKind::Gltf => {
                results.get(ix).ok_or_else(|| "No simulation result selected.".to_string()).and_then(|res| {
                    let opts = omp::gltf_export::GlbOptions {
                        animate: gltf_animate && res.frame_count() > 1,
                        appearances,
                        texture_dir,
                        ..Default::default()
                    };
                    omp::gltf_export::export_glb_file(&path, res, &opts)
                        .map(|bytes| format!("Wrote glTF 2.0 ({:.1} KB) to {}", bytes as f64 / 1024.0, path.display()))
                })
            }
            ExportKind::Html3d => {
                results.get(ix).ok_or_else(|| "No simulation result selected.".to_string()).and_then(|res| {
                    let opts = omp::html3d::Html3dOptions {
                        mode: omp::html3d::HtmlViewerMode::Interactive,
                        animate: html_animate && res.frame_count() > 1,
                        dark: html_dark,
                        include_quantities: html_include_quantities,
                        appearances,
                        texture_dir,
                        ..Default::default()
                    };
                    let title = if res.case_name.is_empty() {
                        project.name.clone()
                    } else {
                        format!("{} — {}", project.name, res.case_name)
                    };
                    omp::html3d::export_html3d_file(&path, &title, res, &opts).map(|bytes| {
                        format!("Wrote HTML 3D viewer ({:.1} KB) to {}", bytes as f64 / 1024.0, path.display())
                    })
                })
            }
            ExportKind::Pyomp
            | ExportKind::ResultsCsv
            | ExportKind::Report
            | ExportKind::Image
            | ExportKind::Rom
            | ExportKind::Topology => Ok(String::new()),
        };
        *answer.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        ctx.request_repaint();
    });
}

fn export_vtu_range(
    base_path: &Path,
    res: &CaseResult,
    source: VtkSource,
    domain: Option<&str>,
    start: usize,
    end: usize,
) -> Result<String, String> {
    let dir = base_path.parent().unwrap_or_else(|| Path::new("."));
    let stem = base_path.file_stem().and_then(|s| s.to_str()).unwrap_or("export");
    let hi = end.max(start);
    let mut total_bytes = 0usize;
    let mut datasets = Vec::new();
    for f in start..=hi {
        let fname = format!("{stem}_{f:04}.vtu");
        let fpath = dir.join(&fname);
        let opts = VtkOptions { source, frame: Some(f), domain: domain.map(|s| s.to_string()), all_frames: false };
        let s = export::export_vtk(&fpath, res, &opts)?;
        total_bytes += s.bytes;
        let t = res.time_at(f).unwrap_or(f as f64);
        datasets.push((t, fname));
    }
    let pvd_path = dir.join(format!("{stem}.pvd"));
    let mut pvd = String::from(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"LittleEndian\">\n  <Collection>\n",
    );
    for (t, fname) in &datasets {
        pvd.push_str(&format!("    <DataSet timestep=\"{t}\" group=\"\" part=\"0\" file=\"{fname}\"/>\n"));
    }
    pvd.push_str("  </Collection>\n</VTKFile>\n");
    std::fs::write(&pvd_path, pvd.as_bytes()).map_err(|e| format!("Could not write {}: {e}", pvd_path.display()))?;
    Ok(format!(
        "Wrote {} (frames {start} to {hi}, {:.1} KB) and ParaView collection {}",
        viewkit::plural(datasets.len(), "frame"),
        total_bytes as f64 / 1024.0,
        pvd_path.display()
    ))
}

fn summary(s: export::ExportSummary) -> String {
    let mut t = format!(
        "Wrote {} ({} bytes, {}). {}",
        s.path.display(),
        s.bytes,
        viewkit::plural(s.records, "record"),
        s.note
    );
    for f in &s.extra_files {
        t.push_str(&format!("\nAlso {}", f.display()));
    }
    t
}
