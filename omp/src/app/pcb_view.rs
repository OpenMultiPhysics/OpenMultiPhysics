//! PCB Review & Thermal Bridge sheet.
//!
//! Calls the pure-Rust `omp::pcb::*` physics engine directly (zero external GPL dependencies):
//! imports KiCad 7–9 `.kicad_pcb` files, IPC-2581 `.xml`/`.cvg` files, or the built-in 4-layer
//! mixed-signal sample board; runs L0–L3 evaluation & severity-ranked design review; optimizes
//! decoupling capacitors and key-part placement; estimates Monte Carlo trace impedance yield;
//! exports targeted `.kicad_pcb` footprint changes with a unified diff preview; and bridges
//! board heat sources into a lumped thermal network in the active project.

use super::{detach, icons::{self, ui as ic}, theme, viewkit};
use eframe::egui::{self, RichText, Stroke};
use omp::model::{FnSpec, Project, Value};
use omp::pcb::board::BoardModel;
use omp::pcb::intent::{BoardType, DesignIntent};
use omp::pcb::ipc2581::read_ipc2581_file;
use omp::pcb::kicad::{ChangeExportResult, PartChange, export_kicad_changes, parse_kicad_pcb};
use omp::pcb::optimize::{
    DecapOptResult, PlacementOptResult, TraceFabSpec, TraceYieldResult, build_pdn_problem_from_board, optimize_decaps,
    optimize_key_part_placement, trace_fab_yield_mc,
};
use omp::pcb::review::{PcbReviewReport, Severity as PcbSeverity, build_review_report};
use omp::pcb::{EvalOptions, EvalReport, Fidelity, PcbCache, evaluate_pcb};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn open_id() -> egui::Id {
    egui::Id::unique("omp_pcb_review_open")
}

pub fn is_open(ctx: &egui::Context) -> bool {
    viewkit::window_open(ctx, open_id())
}

pub fn set_open(ctx: &egui::Context, open: bool) {
    viewkit::set_window_open(ctx, open_id(), open);
}

enum PcbJobOut {
    Eval(EvalReport, PcbReviewReport),
    Decap(DecapOptResult, BoardModel),
    Placement(PlacementOptResult, BoardModel),
    Yield(TraceYieldResult),
}

struct PcbJob {
    label: String,
    started: Instant,
    cancel: Arc<AtomicBool>,
    slot: Arc<Mutex<Option<Result<PcbJobOut, String>>>>,
}

struct PcbReviewState {
    path_text: String,
    source_kicad_text: Option<String>,
    board: Option<BoardModel>,
    board_type: BoardType,
    fidelity: Fidelity,
    cache: Arc<Mutex<PcbCache>>,
    job: Option<PcbJob>,
    last_eval: Option<EvalReport>,
    last_review: Option<PcbReviewReport>,
    last_decap: Option<DecapOptResult>,
    last_placement: Option<PlacementOptResult>,
    last_yield: Option<TraceYieldResult>,
    pending_changes: Vec<PartChange>,
    last_diff: Option<ChangeExportResult>,
    status: Option<(viewkit::Severity, String)>,
}

impl Default for PcbReviewState {
    fn default() -> Self {
        Self {
            path_text: String::new(),
            source_kicad_text: None,
            board: None,
            board_type: BoardType::MixedSignal,
            fidelity: Fidelity::L1,
            cache: Arc::new(Mutex::new(PcbCache::new())),
            job: None,
            last_eval: None,
            last_review: None,
            last_decap: None,
            last_placement: None,
            last_yield: None,
            pending_changes: Vec::new(),
            last_diff: None,
            status: None,
        }
    }
}

thread_local! {
    static STATE: RefCell<HashMap<u64, PcbReviewState>> = RefCell::new(HashMap::new());
}

impl PcbReviewState {
    fn set_ok(&mut self, msg: impl Into<String>) {
        self.status = Some((viewkit::Severity::Success, msg.into()));
    }

    fn set_err(&mut self, msg: impl Into<String>) {
        self.status = Some((viewkit::Severity::Error, msg.into()));
    }

    fn clear_analysis(&mut self) {
        if let Some(j) = self.job.take() {
            j.cancel.store(true, Ordering::Relaxed);
        }
        if let Ok(mut c) = self.cache.lock() {
            c.clear();
        }
        self.last_eval = None;
        self.last_review = None;
        self.last_decap = None;
        self.last_placement = None;
        self.last_yield = None;
        self.pending_changes.clear();
        self.last_diff = None;
    }

    fn poll_job(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.job else { return };
        let done = job.slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(res) = done else {
            ctx.request_repaint_after(std::time::Duration::from_millis(120));
            return;
        };
        let cancelled = job.cancel.load(Ordering::Relaxed);
        self.job = None;
        if cancelled {
            return;
        }
        match res {
            Ok(PcbJobOut::Eval(eval, rev)) => {
                let n = rev.findings.len();
                let ms = eval.wall_time_ms;
                let fid = eval.fidelity;
                self.last_eval = Some(eval);
                self.last_review = Some(rev);
                self.set_ok(format!("Evaluated at {fid:?} in {ms:.1} ms ({n} findings)."));
            }
            Ok(PcbJobOut::Decap(res, board)) => {
                for (d, lbl) in res.selected_decaps.iter().zip(res.selected_part_labels.iter()) {
                    if lbl.ends_with("_base") {
                        continue;
                    }
                    if let Some(fp) = board.footprints.iter().find(|f| f.refdes == d.name) {
                        self.pending_changes.retain(|c| c.refdes != fp.refdes || c.new_value.is_none());
                        self.pending_changes.push(PartChange {
                            refdes: fp.refdes.clone(),
                            new_pos_mm: None,
                            new_rot_deg: None,
                            new_value: Some(lbl.clone()),
                            reason: format!(
                                "Decap optimization lowered peak PDN impedance from {:.3} to {:.3} ohm.",
                                res.initial_peak_z_ohm, res.optimized_peak_z_ohm
                            ),
                        });
                    }
                }
                self.set_ok(format!(
                    "Decap optimization: peak Z {:.3} -> {:.3} ohm ({} parts, ${:.2}).",
                    res.initial_peak_z_ohm, res.optimized_peak_z_ohm, res.total_part_count, res.total_cost
                ));
                self.last_decap = Some(res);
            }
            Ok(PcbJobOut::Placement(res, board)) => {
                if let Some(best) = res.pareto_front.first() {
                    let moved: Vec<PartChange> = best
                        .positions_mm
                        .iter()
                        .filter_map(|(refdes, pos)| {
                            let orig = board.footprints.iter().find(|f| &f.refdes == refdes)?;
                            let dist = (pos[0] - orig.pos_mm[0]).hypot(pos[1] - orig.pos_mm[1]);
                            (dist > 0.05).then(|| PartChange {
                                refdes: refdes.clone(),
                                new_pos_mm: Some(*pos),
                                new_rot_deg: None,
                                new_value: None,
                                reason: format!(
                                    "Placement Pareto optimum (ΔT {:.1} K, loop {:.1} nH).",
                                    best.delta_t_max_k, best.hot_loop_nh
                                ),
                            })
                        })
                        .collect();
                    self.pending_changes.retain(|c| c.new_pos_mm.is_none());
                    self.pending_changes.extend(moved);
                }
                self.set_ok(format!(
                    "Placement exploration: {} evaluations, {} Pareto candidates.",
                    res.evaluations,
                    res.pareto_front.len()
                ));
                self.last_placement = Some(res);
            }
            Ok(PcbJobOut::Yield(res)) => {
                self.set_ok(format!(
                    "Trace yield UQ ({} samples): {:.1}% within ±10%, C_pk = {:.2}.",
                    res.n_samples, res.yield_pct, res.c_pk
                ));
                self.last_yield = Some(res);
            }
            Err(e) => self.set_err(e),
        }
    }

    fn load_from_path(&mut self, path_str: &str) {
        let trimmed = path_str.trim();
        if trimmed.is_empty() {
            self.set_err("Enter a path to a .kicad_pcb or IPC-2581 (.xml/.cvg) file.");
            return;
        }
        let p = Path::new(trimmed);
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let loaded = if ext == "xml" || ext == "cvg" {
            read_ipc2581_file(p).map(|b| (b, None))
        } else {
            match std::fs::read_to_string(p) {
                Ok(text) => parse_kicad_pcb(&text).map(|b| (b, Some(text))),
                Err(e) => Err(format!("Failed to read '{}': {e}", p.display())),
            }
        };
        match loaded {
            Ok((board, kicad_text)) => {
                let name = board.name.clone();
                self.path_text = trimmed.to_string();
                self.source_kicad_text = kicad_text;
                self.board = Some(board);
                self.clear_analysis();
                self.set_ok(format!("Loaded '{name}'. Click Evaluate & Review to run physics checks."));
            }
            Err(e) => self.set_err(e),
        }
    }

    fn load_sample(&mut self) {
        let board = BoardModel::sample_4layer_mixed_signal();
        let name = board.name.clone();
        self.path_text.clear();
        self.source_kicad_text = None;
        self.board_type = BoardType::MixedSignal;
        self.board = Some(board);
        self.clear_analysis();
        self.set_ok(format!("Loaded sample board '{name}'."));
    }

    fn intent_for_board(&self, board: &BoardModel) -> DesignIntent {
        DesignIntent::from_board_defaults(board, self.board_type)
    }

    fn run_evaluate(&mut self, ctx: &egui::Context) {
        if self.job.is_some() {
            return;
        }
        let Some(board) = self.board.clone() else {
            self.set_err("Load a board file or sample board first.");
            return;
        };
        let intent = self.intent_for_board(&board);
        let fidelity = self.fidelity;
        let opts = EvalOptions { fidelity, wall_budget_s: 30.0, ..Default::default() };
        let cache = Arc::clone(&self.cache);
        let slot: Arc<Mutex<Option<Result<PcbJobOut, String>>>> = Arc::new(Mutex::new(None));
        let slot_bg = Arc::clone(&slot);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = {
                let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
                evaluate_pcb(&board, &intent, &opts, &mut c)
            }
            .map(|eval| {
                let rev = build_review_report(&eval, &intent);
                PcbJobOut::Eval(eval, rev)
            });
            if !cancel_bg.load(Ordering::Relaxed) {
                *slot_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            }
            ctx.request_repaint();
        });
        self.job = Some(PcbJob {
            label: format!("Evaluating ({fidelity:?})"),
            started: Instant::now(),
            cancel,
            slot,
        });
    }

    fn run_optimize_decaps(&mut self, ctx: &egui::Context) {
        if self.job.is_some() {
            return;
        }
        let Some(board) = self.board.clone() else {
            self.set_err("Load a board first.");
            return;
        };
        let intent = self.intent_for_board(&board);
        let slot: Arc<Mutex<Option<Result<PcbJobOut, String>>>> = Arc::new(Mutex::new(None));
        let slot_bg = Arc::clone(&slot);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let z_target = intent.rails.first().map(|r| r.effective_z_target_ohm()).unwrap_or(0.1);
            let prob = build_pdn_problem_from_board(&board, z_target);
            let freqs: Vec<f64> = (0..25).map(|i| 1.0e5 * 10.0_f64.powf(3.0 * (i as f64) / 24.0)).collect();
            let res = optimize_decaps(&prob, &freqs, 24, 10.0).map(|r| PcbJobOut::Decap(r, board));
            if !cancel_bg.load(Ordering::Relaxed) {
                *slot_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            }
            ctx.request_repaint();
        });
        self.job = Some(PcbJob {
            label: "Optimizing decoupling capacitors".into(),
            started: Instant::now(),
            cancel,
            slot,
        });
    }

    fn run_optimize_placement(&mut self, ctx: &egui::Context) {
        if self.job.is_some() {
            return;
        }
        let Some(board) = self.board.clone() else {
            self.set_err("Load a board first.");
            return;
        };
        let slot: Arc<Mutex<Option<Result<PcbJobOut, String>>>> = Arc::new(Mutex::new(None));
        let slot_bg = Arc::clone(&slot);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let res = optimize_key_part_placement(&board, 120, 42, 10.0);
            if !cancel_bg.load(Ordering::Relaxed) {
                *slot_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(Ok(PcbJobOut::Placement(res, board)));
            }
            ctx.request_repaint();
        });
        self.job = Some(PcbJob {
            label: "Optimizing key-part placement".into(),
            started: Instant::now(),
            cancel,
            slot,
        });
    }

    fn run_trace_yield(&mut self, ctx: &egui::Context) {
        if self.job.is_some() {
            return;
        }
        let Some(board) = self.board.clone() else {
            self.set_err("Load a board first.");
            return;
        };
        let slot: Arc<Mutex<Option<Result<PcbJobOut, String>>>> = Arc::new(Mutex::new(None));
        let slot_bg = Arc::clone(&slot);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let (_, h_mm, er, _) =
                board.stackup.adjacent_reference_plane("F.Cu").unwrap_or(("In1.Cu".into(), 0.20, 4.2, 0.02));
            let w_mm = board.tracks.first().map(|t| t.width_mm).unwrap_or(0.35);
            let spec = TraceFabSpec {
                width_mm: w_mm,
                gap_mm: None,
                height_mm: h_mm,
                thickness_mm: 0.035,
                eps_r: er,
                target_z_ohm: 50.0,
                tol_pct: 10.0,
                sigma_w_mm: 0.010,
                sigma_h_mm: 0.05 * h_mm,
                sigma_t_mm: 0.002,
                sigma_er: 0.15,
            };
            let res = trace_fab_yield_mc(&spec, 2000, 12345);
            if !cancel_bg.load(Ordering::Relaxed) {
                *slot_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(Ok(PcbJobOut::Yield(res)));
            }
            ctx.request_repaint();
        });
        self.job = Some(PcbJob {
            label: "Running trace yield UQ".into(),
            started: Instant::now(),
            cancel,
            slot,
        });
    }

    fn run_preview_diff(&mut self) {
        let Some(src) = self.source_kicad_text.as_deref() else {
            self.set_err("KiCad diff preview requires a loaded .kicad_pcb file.");
            return;
        };
        if self.pending_changes.is_empty() {
            self.set_err("No optimization changes queued yet. Run Optimize Decaps or Optimize Placement first.");
            return;
        }
        let diff = export_kicad_changes(src, &self.pending_changes);
        self.set_ok(format!(
            "Previewed unified diff ({} applied, {} missing).",
            diff.applied_refdes.len(),
            diff.missing_refdes.len()
        ));
        self.last_diff = Some(diff);
    }

    fn run_save_kicad(&mut self) {
        let Some(src) = self.source_kicad_text.as_deref() else {
            self.set_err("KiCad export requires a loaded .kicad_pcb file.");
            return;
        };
        if self.pending_changes.is_empty() {
            self.set_err("No optimization changes queued yet. Run Optimize Decaps or Optimize Placement first.");
            return;
        }
        let diff = export_kicad_changes(src, &self.pending_changes);
        if let Some(out_path) = rfd::FileDialog::new()
            .add_filter("KiCad PCB", &["kicad_pcb"])
            .set_file_name("updated.kicad_pcb")
            .save_file()
        {
            match std::fs::write(&out_path, &diff.updated_text) {
                Ok(()) => self.set_ok(format!(
                    "Wrote '{}' ({} applied, {} missing).",
                    out_path.display(),
                    diff.applied_refdes.len(),
                    diff.missing_refdes.len()
                )),
                Err(e) => self.set_err(format!("Failed to write '{}': {e}", out_path.display())),
            }
        }
        self.last_diff = Some(diff);
    }
}

fn board_type_label(bt: BoardType) -> &'static str {
    match bt {
        BoardType::MixedSignal => "Mixed-signal",
        BoardType::Power => "Power",
        BoardType::HighSpeedDigital => "High-speed",
        BoardType::Rf => "RF",
        BoardType::General => "General",
    }
}

fn fidelity_label(f: Fidelity) -> &'static str {
    match f {
        Fidelity::L0 => "L0",
        Fidelity::L1 => "L1",
        Fidelity::L2 => "L2",
        Fidelity::L3 => "L3",
    }
}

fn sanitize_name(raw: &str) -> String {
    let out: String = raw.chars().filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-').collect();
    if out.is_empty() { "Part".into() } else { out }
}

/// Inserts a lumped thermal network representing the board and its power-dissipating footprints
/// into `project`. Returns the number of components created.
fn create_thermal_model(project: &mut Project, board: &BoardModel, ambient_c: f64) -> usize {
    let ambient_k = ambient_c + 273.15;
    let bb = board.bbox_mm();
    let area_m2 = (bb.width() * bb.height() * 1e-6).max(1e-4);
    let thickness_m = (board.stackup.total_thickness_mm() * 1e-3).max(0.8e-3);
    // Representative FR-4 + copper lumped heat capacity (~1.9e6 J/(m^3·K))
    let board_c_jk = (area_m2 * thickness_m * 1.9e6).max(1.0);

    // Pick up to 8 highest-power footprints as explicit thermal nodes.
    let mut hot: Vec<&omp::pcb::board::Footprint> =
        board.footprints.iter().filter(|f| f.power_w > 1e-3).collect();
    hot.sort_by(|a, b| b.power_w.total_cmp(&a.power_w));
    hot.truncate(8);

    // Offset clear of any existing components on the canvas so thermal nodes never overlap them.
    let (x0, y0) = if project.components.is_empty() {
        (260.0_f32, 160.0_f32)
    } else {
        let max_x = project
            .components
            .iter()
            .map(|c| c.pos[0] + c.size.map_or(70.0, |s| 0.5 * s[0]))
            .fold(f32::NEG_INFINITY, f32::max);
        let min_y = project
            .components
            .iter()
            .map(|c| c.pos[1])
            .fold(f32::INFINITY, f32::min);
        let x0 = if max_x.is_finite() { max_x + 560.0 } else { 260.0 };
        let y0 = if min_y.is_finite() { min_y + 160.0 } else { 160.0 };
        (x0, y0)
    };
    let board_id = project.add("th_mass", [x0, y0]);
    let board_name = project.unique_component_name(Some(board_id), &format!("PCB_{}", sanitize_name(&board.name)));
    if let Some(c) = project.comp_mut(board_id) {
        c.name = board_name;
        c.params.insert("c".into(), Value::Num(board_c_jk));
        c.params.insert("T0".into(), Value::Num(ambient_k));
    }

    let conv_id = project.add("th_convection", [x0 + 210.0, y0]);
    let conv_name = project.unique_component_name(Some(conv_id), "PCB_Convection");
    if let Some(c) = project.comp_mut(conv_id) {
        c.name = conv_name;
        c.params.insert("h".into(), Value::Num(12.0));
        c.params.insert("area".into(), Value::Num(2.0 * area_m2));
        c.params.insert("Tf".into(), Value::Func(FnSpec::Const { v: ambient_k }));
    }
    project.connect((conv_id, "surface"), (board_id, "node"));

    let mut count = 2usize;
    if hot.is_empty() {
        let src_id = project.add("th_heat_source", [x0 - 200.0, y0]);
        let src_name = project.unique_component_name(Some(src_id), "PCB_TotalLoss");
        if let Some(c) = project.comp_mut(src_id) {
            c.name = src_name;
            c.params.insert("P".into(), Value::Func(FnSpec::Const { v: 1.0 }));
        }
        project.connect((src_id, "node"), (board_id, "node"));
        count += 1;
    } else {
        let row_gap = 120.0_f32;
        let start_y = y0 - ((hot.len() as f32 - 1.0) * row_gap * 0.5);
        for (idx, fp) in hot.iter().enumerate() {
            let y = start_y + idx as f32 * row_gap;
            let stem = sanitize_name(&fp.refdes);
            let src_id = project.add("th_heat_source", [x0 - 420.0, y]);
            let src_name = project.unique_component_name(Some(src_id), &format!("{stem}_Loss"));
            if let Some(c) = project.comp_mut(src_id) {
                c.name = src_name;
                c.params.insert("P".into(), Value::Func(FnSpec::Const { v: fp.power_w }));
            }

            let mass_id = project.add("th_mass", [x0 - 260.0, y]);
            let mass_name = project.unique_component_name(Some(mass_id), &format!("{stem}_Node"));
            if let Some(c) = project.comp_mut(mass_id) {
                c.name = mass_name;
                c.params.insert("c".into(), Value::Num(0.8));
                c.params.insert("T0".into(), Value::Num(ambient_k));
            }

            let r_id = project.add("th_conduction", [x0 - 120.0, y]);
            let r_name = project.unique_component_name(Some(r_id), &format!("{stem}_Rjb"));
            let r_jb = (12.0 / (fp.size_mm[0] * fp.size_mm[1] / 25.0).sqrt().max(0.5)).clamp(1.5, 45.0);
            if let Some(c) = project.comp_mut(r_id) {
                c.name = r_name;
                c.params.insert("mode".into(), Value::Choice("Thermal resistance".into()));
                c.params.insert("r".into(), Value::Num(r_jb));
            }

            project.connect((src_id, "node"), (mass_id, "node"));
            project.connect((r_id, "a"), (mass_id, "node"));
            project.connect((r_id, "b"), (board_id, "node"));
            count += 3;
        }
    }
    count
}

fn severity_badge(ui: &mut egui::Ui, sev: PcbSeverity, dark: bool) {
    let (bg, fg) = match sev {
        PcbSeverity::Critical | PcbSeverity::High => (theme::error_bg(dark), theme::error(dark)),
        PcbSeverity::Medium => (theme::warn_bg(dark), theme::warn(dark)),
        PcbSeverity::Low => (theme::info_bg(dark), theme::info(dark)),
        PcbSeverity::Info => (theme::well_fill(dark), theme::ink_secondary(dark)),
    };
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0, fg.gamma_multiply(0.45)))
        .corner_radius(theme::r_sm())
        .inner_margin(egui::Margin::symmetric(6, 1))
        .show(ui, |ui| {
            ui.label(RichText::new(sev.as_str()).size(10.0).strong().color(fg));
        });
}

/// Renders the PCB Review body inline (for modal sheets).
/// Returns `(project_changed, created_thermal_model)`.
pub fn show_contents(ui: &mut egui::Ui, doc_id: u64, project: &mut Project) -> (bool, bool) {
    STATE.with(|cell| {
        let mut map = cell.borrow_mut();
        let st = map.entry(doc_id).or_default();
        show_body(ui, st, project)
    })
}

/// Renders the PCB Review sheet as a detached native window when popped out.
/// Returns `(project_changed, created_thermal_model)`.
pub fn show(ctx: &egui::Context, doc_id: u64, project: &mut Project) -> (bool, bool) {
    let mut open = is_open(ctx);
    if !open {
        return (false, false);
    }
    let mut out = (false, false);
    detach::native_window(ctx, "pcb_review_win", "PCB Review (KiCad / IPC-2581)", [1020.0, 700.0], &mut open, |ui| {
        let (ch, created) = show_contents(ui, doc_id, project);
        out.0 |= ch;
        out.1 |= created;
    });
    set_open(ctx, open);
    out
}

fn show_body(ui: &mut egui::Ui, st: &mut PcbReviewState, project: &mut Project) -> (bool, bool) {
    let ctx = ui.ctx().clone();
    st.poll_job(&ctx);
    let busy = st.job.is_some();
    let dark = ui.visuals().dark_mode;
    let mut project_changed = false;
    let mut created_thermal = false;

    // ------------------------------------------------------------------ Source row
    ui.horizontal(|ui| {
        ui.label(theme::semibold("Board file:").size(12.0));
        let edit_w = (ui.available_width() - 320.0).max(160.0);
        let resp = ui.add(
            egui::TextEdit::singleline(&mut st.path_text)
                .hint_text("Path to .kicad_pcb or IPC-2581 (.xml/.cvg)…")
                .desired_width(edit_w),
        );
        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            let p = st.path_text.clone();
            st.load_from_path(&p);
        }
        if ui.button((icons::atom_sized(ic::FOLDER_OPEN, 13.0), "Browse…")).clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter("PCB layout", &["kicad_pcb", "xml", "cvg"])
                .pick_file()
        {
            let ps = path.display().to_string();
            st.load_from_path(&ps);
        }
        if ui.button("Load sample board").clicked() {
            st.load_sample();
        }
    });

    ui.add_space(6.0);

    // ------------------------------------------------------------------ Controls row
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        ui.label(RichText::new("Board type").small().color(theme::ink_secondary(dark)));
        egui::ComboBox::from_id_salt("pcb_board_type")
            .selected_text(board_type_label(st.board_type))
            .width(120.0)
            .show_ui(ui, |ui| {
                for bt in [
                    BoardType::MixedSignal,
                    BoardType::Power,
                    BoardType::HighSpeedDigital,
                    BoardType::Rf,
                    BoardType::General,
                ] {
                    ui.selectable_value(&mut st.board_type, bt, board_type_label(bt));
                }
            });

        ui.label(RichText::new("Fidelity").small().color(theme::ink_secondary(dark)));
        viewkit::segmented(
            ui,
            &mut st.fidelity,
            &[(Fidelity::L0, "L0"), (Fidelity::L1, "L1"), (Fidelity::L2, "L2"), (Fidelity::L3, "L3")],
        );

        let has_board = st.board.is_some();
        let accent_bg = theme::solid_accent_bg(dark);
        let accent_fg = theme::on_solid(accent_bg);
        if ui
            .add_enabled(
                has_board && !busy,
                egui::Button::new((
                    icons::atom_colored(ic::CHECK, 13.0, accent_fg),
                    RichText::new("Evaluate & Review").color(accent_fg),
                ))
                .fill(accent_bg),
            )
            .clicked()
        {
            st.run_evaluate(&ctx);
        }
        if let Some(job) = &st.job {
            ui.spinner();
            ui.label(
                RichText::new(format!("{} ({:.1} s)…", job.label, job.started.elapsed().as_secs_f32()))
                    .small()
                    .color(theme::ink_secondary(dark)),
            );
            if ui.small_button("Cancel").clicked()
                && let Some(j) = st.job.take()
            {
                j.cancel.store(true, Ordering::Relaxed);
                st.set_err("Cancelled running PCB task.");
            }
        }
    });

    if let Some((sev, msg)) = &st.status {
        ui.add_space(6.0);
        viewkit::status_banner(ui, *sev, msg);
    }

    ui.add_space(6.0);
    let sep = ui.available_rect_before_wrap();
    ui.painter().hline(sep.x_range(), sep.top(), Stroke::new(1.0, theme::border_subtle(dark)));
    ui.add_space(6.0);

    let Some(board) = st.board.clone() else {
        egui::Frame::new()
            .fill(theme::panel_alt_fill(dark))
            .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
            .corner_radius(theme::r_md())
            .inner_margin(egui::Margin::same(18))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.label(theme::semibold("No PCB loaded").size(14.0));
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Open a KiCad 7–9 (.kicad_pcb) or IPC-2581 (.xml/.cvg) layout file, or click \"Load sample board\" to inspect the built-in 4-layer mixed-signal reference board.",
                    )
                    .color(theme::ink_secondary(dark)),
                );
            });
        return (false, false);
    };

    // ------------------------------------------------------------------ Board summary strip
    let bb = board.bbox_mm();
    egui::Frame::new()
        .fill(theme::panel_alt_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
        .corner_radius(theme::r_sm())
        .inner_margin(egui::Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 14.0;
                ui.label(theme::semibold(&board.name).size(12.5));
                let stats = [
                    format!("{:.1} × {:.1} mm", bb.width(), bb.height()),
                    format!("{} Cu layers", board.stackup.copper_layers().len()),
                    format!("{} nets", board.nets.len()),
                    format!("{} footprints", board.footprints.len()),
                    format!("{} tracks", board.tracks.len()),
                    format!("{} vias", board.vias.len()),
                    format!("{} zones", board.zones.len()),
                ];
                for s in stats {
                    ui.label(RichText::new(s).monospace().size(11.5).color(theme::ink_secondary(dark)));
                }
            });
        });

    ui.add_space(6.0);

    // ------------------------------------------------------------------ Action toolbar
    let is_kicad = st.source_kicad_text.is_some();
    let has_changes = !st.pending_changes.is_empty();
    let diff_disabled_tip = if !is_kicad {
        "Load a .kicad_pcb file to export footprint changes and view a unified diff."
    } else {
        "No optimization changes queued yet. Run Optimize Decaps or Optimize Placement first."
    };
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if ui.add_enabled(!busy, egui::Button::new("Optimize Decaps")).clicked() {
            st.run_optimize_decaps(&ctx);
        }
        if ui.add_enabled(!busy, egui::Button::new("Optimize Placement")).clicked() {
            st.run_optimize_placement(&ctx);
        }
        if ui.add_enabled(!busy, egui::Button::new("Trace Yield UQ")).clicked() {
            st.run_trace_yield(&ctx);
        }
        if ui
            .add_enabled(is_kicad && has_changes && !busy, egui::Button::new("Preview Diff"))
            .on_disabled_hover_text(diff_disabled_tip)
            .clicked()
        {
            st.run_preview_diff();
        }
        if ui
            .add_enabled(is_kicad && has_changes && !busy, egui::Button::new("Save .kicad_pcb…"))
            .on_disabled_hover_text(diff_disabled_tip)
            .clicked()
        {
            st.run_save_kicad();
        }
        if ui
            .button((icons::atom_sized(ic::PHYS_THERMAL, 13.0), "Create Thermal Model"))
            .on_hover_text("Add lumped board and component thermal network nodes into the active model map.")
            .clicked()
        {
            let ambient_c = st.intent_for_board(&board).ambient_c;
            let n = create_thermal_model(project, &board, ambient_c);
            st.set_ok(format!("Added {n} thermal network components to the active model map."));
            project_changed = true;
            created_thermal = true;
        }
    });

    ui.add_space(8.0);

    // ------------------------------------------------------------------ Scrollable body
    egui::ScrollArea::vertical().id_salt("pcb_review_scroll").auto_shrink([false, false]).show(ui, |ui| {
        // KPI cards
        if let Some(eval) = &st.last_eval {
            let mut kpis = vec![
                viewkit::KpiItem::new("Hot-loop L", format!("{:.2}", eval.l0.hot_loop_inductance_nh), "nH"),
                viewkit::KpiItem::new("Max |Z err|", format!("{:.1}", eval.l0.max_impedance_error_pct), "%"),
                viewkit::KpiItem::new("Max trace ΔT", format!("{:.1}", eval.l0.max_trace_dt_k), "K"),
            ];
            if let Some(th) = &eval.l1_thermal {
                kpis.push(viewkit::KpiItem::new("Board T_max", format!("{:.1}", th.t_max_c), "°C"));
            }
            if let Some(dc) = &eval.l1_pdn_dc {
                kpis.push(viewkit::KpiItem::new("PDN IR drop", format!("{:.1}", dc.worst_ir_drop_mv), "mV"));
            }
            let pdn_note: String;
            if let Some(ac) = &eval.l2_pdn_ac {
                pdn_note = format!("target {:.3} Ω", ac.z_target_ohm);
                kpis.push(
                    viewkit::KpiItem::new("PDN peak Z", format!("{:.3}", ac.peak_z_ohm), "Ω")
                        .with_note(&pdn_note, Some(if ac.meets_target { theme::success(dark) } else { theme::warn(dark) })),
                );
            }
            viewkit::kpi_strip(ui, &kpis);
            ui.add_space(8.0);
        }

        // Optimization / UQ summary cards
        if let Some(d) = &st.last_decap {
            egui::Frame::new()
                .fill(theme::panel_fill(dark))
                .stroke(Stroke::new(1.0, theme::border_default(dark)))
                .corner_radius(theme::r_md())
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(theme::semibold("Decoupling Capacitor Optimization").size(12.5));
                    ui.label(
                        RichText::new(format!(
                            "Peak Z: {:.3} Ω -> {:.3} Ω (target {:.3} Ω, {}) · {} parts · ${:.2} · selected: {}",
                            d.initial_peak_z_ohm,
                            d.optimized_peak_z_ohm,
                            d.z_target_ohm,
                            if d.meets_target { "meets criterion" } else { "above target" },
                            d.total_part_count,
                            d.total_cost,
                            d.selected_part_labels.join(", ")
                        ))
                        .size(11.5)
                        .color(theme::ink_secondary(dark)),
                    );
                });
            ui.add_space(6.0);
        }

        if let Some(p) = &st.last_placement {
            egui::Frame::new()
                .fill(theme::panel_fill(dark))
                .stroke(Stroke::new(1.0, theme::border_default(dark)))
                .corner_radius(theme::r_md())
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(theme::semibold("Key-Part Placement Pareto Exploration").size(12.5));
                    if let Some(best) = p.pareto_front.first() {
                        ui.label(
                            RichText::new(format!(
                                "{} evaluations · {} Pareto candidates · baseline ΔT {:.1} K / loop {:.1} nH / HPWL {:.1} mm -> best ΔT {:.1} K / loop {:.1} nH / HPWL {:.1} mm",
                                p.evaluations,
                                p.pareto_front.len(),
                                p.baseline.delta_t_max_k,
                                p.baseline.hot_loop_nh,
                                p.baseline.hpwl_mm,
                                best.delta_t_max_k,
                                best.hot_loop_nh,
                                best.hpwl_mm,
                            ))
                            .size(11.5)
                            .color(theme::ink_secondary(dark)),
                        );
                    }
                });
            ui.add_space(6.0);
        }

        if let Some(y) = &st.last_yield {
            egui::Frame::new()
                .fill(theme::panel_fill(dark))
                .stroke(Stroke::new(1.0, theme::border_default(dark)))
                .corner_radius(theme::r_md())
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(theme::semibold("Trace Fabrication Impedance Yield (Monte Carlo)").size(12.5));
                    ui.label(
                        RichText::new(format!(
                            "n = {} · nominal {:.2} Ω · mean {:.2} ± {:.2} Ω · spec [{:.1}, {:.1}] Ω · yield {:.1}% · C_pk = {:.2}",
                            y.n_samples, y.nominal_z_ohm, y.mean_z_ohm, y.std_z_ohm, y.lsl_ohm, y.usl_ohm, y.yield_pct, y.c_pk
                        ))
                        .monospace()
                        .size(11.5)
                        .color(theme::ink_secondary(dark)),
                    );
                });
            ui.add_space(6.0);
        }

        // Severity-ranked review findings
        if let Some(rev) = &st.last_review {
            ui.horizontal(|ui| {
                ui.label(theme::semibold(format!("Findings ({})", rev.findings.len())).size(13.0));
                ui.label(
                    RichText::new(format!(
                        "{} · {:.1} ms wall ({} cache hits / {} misses)",
                        fidelity_label(rev.fidelity),
                        rev.wall_time_ms,
                        rev.cache_hits,
                        rev.cache_misses
                    ))
                    .small()
                    .color(theme::ink_muted(dark)),
                );
            });
            ui.add_space(4.0);
            if rev.findings.is_empty() {
                viewkit::status_banner(ui, viewkit::Severity::Success, "All checked rules meet criterion.");
            } else {
                for f in &rev.findings {
                    egui::Frame::new()
                        .fill(theme::panel_fill(dark))
                        .stroke(Stroke::new(1.0, theme::border_default(dark)))
                        .corner_radius(theme::r_md())
                        .inner_margin(egui::Margin::same(10))
                        .show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.horizontal_wrapped(|ui| {
                                severity_badge(ui, f.severity, dark);
                                ui.label(theme::semibold(&f.kpi_id).size(12.0));
                                ui.label(RichText::new(&f.target).monospace().size(11.5).color(theme::ink_secondary(dark)));
                                ui.label(
                                    RichText::new(format!(
                                        "{:.2} {} (limit {:.2} {})",
                                        f.value, f.unit, f.threshold, f.unit
                                    ))
                                    .monospace()
                                    .size(11.0)
                                    .color(theme::ink_primary(dark)),
                                );
                                if let Some(loc) = f.location_mm {
                                    ui.label(
                                        RichText::new(format!("@ ({:.1}, {:.1}) mm", loc[0], loc[1]))
                                            .monospace()
                                            .size(10.5)
                                            .color(theme::ink_muted(dark)),
                                    );
                                }
                            });
                            ui.add_space(3.0);
                            ui.label(RichText::new(&f.physics_explanation).size(11.5).color(theme::ink_secondary(dark)));
                            ui.label(RichText::new(format!("Fix: {}", f.suggested_fix)).size(11.5).color(theme::ink_primary(dark)));
                        });
                    ui.add_space(4.0);
                }
            }

            if !rev.unchecked_intent.is_empty() {
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("Unchecked design intent: {}", rev.unchecked_intent.join(", ")))
                        .small()
                        .color(theme::warn(dark)),
                );
            }
            if !rev.validity_warnings.is_empty() {
                ui.add_space(2.0);
                for w in &rev.validity_warnings {
                    ui.label(RichText::new(format!("Validity note: {w}")).small().color(theme::warn(dark)));
                }
            }
            ui.add_space(6.0);
            ui.label(RichText::new(&rev.disclaimer).small().color(theme::ink_muted(dark)));
        } else if st.last_decap.is_none() && st.last_placement.is_none() && st.last_yield.is_none() {
            ui.label(
                RichText::new("Click \"Evaluate & Review\" to compute KPIs and severity-ranked findings.")
                    .color(theme::ink_muted(dark)),
            );
        }

        // Unified diff preview for KiCad change export
        if let Some(diff) = &st.last_diff {
            ui.add_space(8.0);
            ui.label(
                theme::semibold(format!(
                    "KiCad Unified Diff ({} applied, {} missing)",
                    diff.applied_refdes.len(),
                    diff.missing_refdes.len()
                ))
                .size(12.5),
            );
            egui::Frame::new()
                .fill(theme::well_fill(dark))
                .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                .corner_radius(theme::r_sm())
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    let text = if diff.unified_diff.trim().is_empty() {
                        "(no text changes)"
                    } else {
                        diff.unified_diff.as_str()
                    };
                    egui::ScrollArea::horizontal().id_salt("pcb_diff_hscroll").show(ui, |ui| {
                        ui.label(RichText::new(text).monospace().size(11.0));
                    });
                });
        }
    });

    (project_changed, created_thermal)
}
