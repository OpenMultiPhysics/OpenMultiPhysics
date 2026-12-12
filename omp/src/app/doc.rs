//! One open model (a tab): the project with its undo history, canvas, model checks, 3D preview,
//! run state and results. `OmpApp` holds several of these and shows the active one.

use super::canvas::{Canvas, Selection};
use super::geom_editor::GeomEditorState;
use super::realtime_view::RealtimeView;
use super::results::{self, ResultsView};
use super::view3d::{self, View3D};
use super::{BottomTab, View};
use eframe::egui;
use omp::mcp::bridge::UiJob;
use omp::model::Project;
use omp::opt::{McMsg, OptMsg};
use omp::opt::schema::{Candidate, DesignLogEntry, EvalStatus, MonteCarloResult, OptSetup, OptimizationResult};
use omp::opt::surrogate::SurrogateModel;
use omp::realtime::RtAssessment;
use omp::run::{self, CaseResult, Preview, RunMsg};
use omp::validate::Issue;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// In-flight background `.ompr` save job.
pub struct SaveJob {
    pub path: PathBuf,
    saved_project: Project,
    parts: Vec<String>,
    rx: Receiver<Result<(), String>>,
}

/// Outcome of calling [`Doc::save`].
pub enum SaveOutcome {
    /// Finished synchronously (plain `.omp.json`).
    Saved(PathBuf),
    /// Dispatched to a background thread (`.ompr` with results).
    StartedAsync,
    /// User cancelled the file dialog, a save was already running, or an error occurred.
    CancelledOrFailed,
}

pub struct Doc {
    /// stable identity (tab indices shift when tabs are closed)
    pub id: u64,
    pub project: Project,
    pub path: Option<PathBuf>,
    /// model as last saved / loaded (unsaved changes = project differs from it)
    pub saved: Project,
    /// `project != saved`, refreshed once per frame while the tab is active (cheap for the tab bar)
    pub dirty_flag: bool,
    /// undo / redo history of committed model states
    pub undo: Vec<Project>,
    pub redo: Vec<Project>,
    /// last committed state; edits in progress (drags, typing) are committed when they end
    pub base: Project,
    pub edit_at: Instant,
    pub view: View,
    pub canvas: Canvas,
    pub results: Arc<Vec<CaseResult>>,
    pub results_name: String,
    /// Monotonically incremented whenever the entire model in this tab is replaced (e.g. via assistant),
    /// NOT when the user merely renames `project.name`.
    pub model_gen: u64,
    /// `model_gen` that `results` were computed for; prevents renaming a model from breaking `.ompr` saves.
    pub results_gen: Option<u64>,
    /// the model the current results were computed from (a stopped run leaves `None`);
    /// equal to `project` means "already calculated"
    pub results_project: Option<Project>,
    /// model snapshot taken when the run in progress started
    run_project: Option<Project>,
    pub rview: ResultsView,
    pub rx: Option<Receiver<RunMsg>>,
    pub cancel: Arc<AtomicBool>,
    pub progress: Vec<(usize, f32)>,
    /// names of the cases of the run in progress, by case index
    pub run_names: Vec<String>,
    pub opt_result: Option<Arc<OptimizationResult>>,
    pub mc_result: Option<Arc<MonteCarloResult>>,
    pub surrogates: BTreeMap<String, SurrogateModel>,
    pub design_log: Vec<DesignLogEntry>,
    pub opt_rx: Option<Receiver<OptMsg>>,
    pub opt_cancel: Arc<AtomicBool>,
    pub opt_progress: Option<(usize, usize, String)>,
    /// candidates of the optimization / DOE run in progress and the partial result built from them
    pub opt_live: OptLive,
    opt_err: Option<Arc<std::sync::Mutex<Option<String>>>>,
    pub mc_rx: Option<Receiver<McMsg>>,
    pub mc_cancel: Arc<AtomicBool>,
    pub mc_progress: Option<(usize, usize, String)>,
    mc_err: Option<Arc<std::sync::Mutex<Option<String>>>>,
    pub save_job: Option<SaveJob>,
    /// populated for one frame when a background save finishes so `OmpApp` can update recents / pending close
    pub just_saved: Option<PathBuf>,
    pub messages: Vec<(bool, String)>,
    /// model description being edited in the Model info panel (None: shown rendered)
    pub desc_edit: Option<String>,
    // model checks and preview
    pub issues: Vec<Issue>,
    pub changed_at: Option<Instant>,
    pub preview: Option<Preview>,
    /// monotonically bumped whenever `preview` is replaced or cleared
    pub preview_rev: u64,
    pub preview_rx: Option<Receiver<Preview>>,
    pub preview_view: View3D,
    pub geom_editor: GeomEditorState,
    /// monotonically bumped whenever the project changes (used by geometry editor caching)
    pub geom_rev: u64,
    pub rt: RealtimeView,
    /// GUI action recorder for reproducible `pyomp` script export
    pub recorder: omp::recorder::ActionRecorder,
    /// a start-up / "New" model nobody has touched yet: opening something replaces this tab
    pub fresh: bool,
}

impl Doc {
    pub fn new(project: Project, path: Option<PathBuf>) -> Doc {
        Doc {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            issues: omp::subassembly::validate(&project),
            saved: project.clone(),
            base: project.clone(),
            dirty_flag: false,
            undo: vec![],
            redo: vec![],
            edit_at: Instant::now(),
            results_name: project.name.clone(),
            model_gen: 1,
            results_gen: None,
            project,
            path,
            view: View::Map,
            canvas: Canvas::default(),
            results: Arc::new(vec![]),
            results_project: None,
            run_project: None,
            rview: ResultsView::default(),
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            progress: vec![],
            run_names: vec![],
            opt_result: None,
            mc_result: None,
            surrogates: BTreeMap::new(),
            design_log: vec![],
            opt_rx: None,
            opt_cancel: Arc::new(AtomicBool::new(false)),
            opt_progress: None,
            opt_live: OptLive::default(),
            opt_err: None,
            mc_rx: None,
            mc_cancel: Arc::new(AtomicBool::new(false)),
            mc_progress: None,
            mc_err: None,
            save_job: None,
            just_saved: None,
            messages: vec![],
            desc_edit: None,
            changed_at: Some(Instant::now() - Duration::from_secs(10)),
            preview: None,
            preview_rev: 0,
            preview_rx: None,
            preview_view: View3D { field: view3d::Field::None, ..Default::default() },
            geom_editor: GeomEditorState::default(),
            geom_rev: 1,
            rt: RealtimeView::default(),
            recorder: omp::recorder::ActionRecorder::new(),
            fresh: false,
        }
    }

    /// A document for a model that was just loaded (migrating old files, with a note in the messages).
    pub fn loaded(mut p: Project, path: Option<PathBuf>) -> Doc {
        let newer_format = p.format > omp::model::FORMAT;
        let notes = omp::migrate::migrate(&mut p);
        let mut d = Doc::new(p, path);
        for m in notes {
            let msg = if newer_format || m.starts_with("warning:") {
                m
            } else {
                format!("upgraded: {m}")
            };
            d.messages.push((false, msg));
        }
        d.messages.push((false, format!("loaded '{}'", d.project.name)));
        d
    }

    /// Name shown on the tab and in the window title.
    pub fn title(&self) -> String {
        let n = self.project.name.trim();
        if n.is_empty() { "Untitled".into() } else { n.to_string() }
    }

    pub fn running(&self) -> bool {
        self.rx.is_some() || self.opt_rx.is_some() || self.mc_rx.is_some()
    }

    pub fn saving(&self) -> bool {
        self.save_job.is_some()
    }

    pub fn rt_running(&self) -> bool {
        self.rt.is_running()
    }

    /// First active case index of the project (falls back to 0).
    pub fn active_case(&self) -> usize {
        self.project.cases.cases.iter().position(|c| c.active).unwrap_or(0)
    }

    /// Launches a real-time interactive simulation session and switches to the Realtime view.
    pub fn start_realtime(&mut self, ctx: &egui::Context, assessment: RtAssessment) {
        if self.running() || self.rt_running() {
            return;
        }
        self.fresh = false;
        let case = self.active_case();
        self.rt.start(self.project.clone(), case, assessment, ctx);
        self.view = View::Realtime;
        self.messages.push((false, format!("started real-time simulation of '{}' …", self.project.name)));
    }

    /// Stops the active real-time simulation session.
    pub fn stop_realtime(&mut self, save_to_results: bool) {
        self.rt.stop(save_to_results);
    }

    /// Transfers a real-time `CaseResult` into `View::Results`.
    fn apply_realtime_result(&mut self, res: Box<omp::run::CaseResult>) {
        self.results = Arc::new(vec![*res]);
        self.results_name = self.project.name.clone();
        self.results_gen = Some(self.model_gen);
        self.results_project = None;
        self.rview.reset(&self.results);
        self.view = View::Results;
        self.messages.push((false, "Saved real-time run to Results".into()));
    }

    /// Saves the cached recording from a stopped real-time run into `View::Results`.
    pub fn save_realtime_results(&mut self) {
        if let Some(res) = self.rt.take_last_result() {
            self.apply_realtime_result(res);
        }
    }

    pub fn dirty(&self) -> bool {
        // an open subassembly is part of the model: opening or closing one is not a change
        !omp::subassembly::same_model(&self.project, &self.saved)
    }

    /// Nothing was done in this tab: a model nobody edited, no results, no run.
    pub fn pristine(&self) -> bool {
        self.fresh
            && !self.running()
            && !self.rt_running()
            && self.undo.is_empty()
            && self.results.is_empty()
            && self.opt_result.is_none()
            && self.mc_result.is_none()
            && !self.dirty()
    }

    /// Results exist for exactly this model (so running it again would only repeat them).
    pub fn results_current(&self) -> bool {
        !self.results.is_empty() && self.results_project.as_ref().is_some_and(|r| omp::subassembly::same_model(r, &self.project))
    }

    /// Whether `self.results` belong to the active model in this tab (robust to renaming `project.name`).
    pub fn results_belong_to_doc(&self) -> bool {
        !self.results.is_empty() && self.results_gen == Some(self.model_gen)
    }

    /// There are finished results of this model that a save can store.
    pub fn has_saveable_results(&self) -> bool {
        !self.running()
            && (self.results_belong_to_doc()
                || self.opt_result.is_some()
                || self.mc_result.is_some())
    }

    /// Stops the run and the sound; call before the tab goes away.
    pub fn dispose(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.opt_cancel.store(true, Ordering::Relaxed);
        self.mc_cancel.store(true, Ordering::Relaxed);
        self.rt.stop(false);
        self.rview.audio.stop();
    }

    /// Stores results loaded from an .ompr file as the results of this model.
    pub fn set_loaded_results(&mut self, results: Vec<CaseResult>) {
        self.messages.push((false, format!("Loaded {} saved result case(s)", results.len())));
        self.results = Arc::new(results);
        self.results_name = self.project.name.clone();
        self.results_gen = Some(self.model_gen);
        self.results_project = Some(self.project.clone());
        self.rview.reset(&self.results);
    }

    /// Stores optimization and Monte Carlo results loaded from an `.ompr` file.
    pub fn set_loaded_opt_mc(&mut self, opt: Option<OptimizationResult>, mc: Option<MonteCarloResult>) {
        if let Some(o) = opt {
            self.messages.push((false, format!("loaded optimization archive ({} candidates)", o.candidates.len())));
            self.design_log.extend(o.log.iter().cloned());
            self.opt_result = Some(Arc::new(o));
            self.rview.opt_view.sync_opt(self.opt_result.as_deref());
        }
        if let Some(m) = mc {
            self.messages.push((false, format!("loaded Monte Carlo archive ({} samples)", m.samples_x.len())));
            self.mc_result = Some(Arc::new(m));
            self.rview.opt_view.sync_mc(self.mc_result.as_deref());
        }
        if self.opt_result.is_some() || self.mc_result.is_some() {
            self.rview.tab = results::RTab::DesignSpace;
        }
    }

    /// Call after every edit of the project.
    pub fn touch(&mut self) {
        self.geom_rev = self.geom_rev.wrapping_add(1);
        self.changed_at = Some(Instant::now());
        self.edit_at = Instant::now();
        self.issues = omp::subassembly::validate(&self.project);
    }

    /// Records finished edits in the undo history. An edit is finished when no mouse button
    /// is held and no text field is being typed in (or typing paused for a second).
    pub fn track_history(&mut self, ctx: &egui::Context) {
        if self.project == self.base || self.geom_editor.interacting {
            return;
        }
        let down = ctx.input(|i| i.pointer.any_down());
        let typing = ctx.egui_wants_keyboard_input() && self.edit_at.elapsed() < Duration::from_millis(900);
        if down || typing {
            return;
        }
        self.commit();
    }

    pub fn commit(&mut self) {
        if self.project == self.base {
            return;
        }
        let prev = std::mem::replace(&mut self.base, self.project.clone());
        self.recorder.record_diff(&prev, &self.project);
        self.undo.push(prev);
        if self.undo.len() > 300 {
            self.undo.remove(0);
        }
        self.redo.clear();
        // edits that bypassed touch() (context menus) still refresh checks and preview
        self.touch();
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty() || self.project != self.base
    }

    pub fn undo(&mut self) {
        self.commit();
        if let Some(p) = self.undo.pop() {
            let depth = self.project.nav.len();
            self.redo.push(std::mem::replace(&mut self.project, p));
            self.after_history(depth);
        }
    }

    pub fn redo(&mut self) {
        self.commit();
        if let Some(p) = self.redo.pop() {
            let depth = self.project.nav.len();
            self.undo.push(std::mem::replace(&mut self.project, p));
            self.after_history(depth);
        }
    }

    /// Fits the model map to the level that is shown now (after entering or leaving a subassembly); selections of the
    /// other level are dropped.
    pub fn level_changed(&mut self) {
        self.canvas.selected = None;
        self.canvas.multi.clear();
        self.canvas.fit_request = true;
        self.canvas.reset_transient();
    }

    fn after_history(&mut self, depth_before: usize) {
        self.base = self.project.clone();
        self.touch();
        if self.project.nav.len() != depth_before {
            self.level_changed();
        }
        // drop selections that no longer exist
        let keep = match &self.canvas.selected {
            Some(Selection::Comp(id)) => self.project.comp(*id).is_some(),
            Some(Selection::Conn(i)) => *i < self.project.connections.len(),
            Some(Selection::Note(i)) => *i < self.project.notes.len(),
            None => true,
        };
        if !keep {
            self.canvas.selected = None;
        }
        self.geom_editor.reconcile_selection(&self.project);
        self.geom_editor.fit_requested = true;
        // drags, a bend point and a connection waiting for its interfaces refer to components and
        // connections of the state that was just replaced
        self.canvas.reset_transient();
    }

    /// Applies one edit that the assistant or an MCP client queued (it arrives from another
    /// thread and runs here, so it goes through the normal change / undo path).
    pub fn run_job(&mut self, job: UiJob) {
        let mut opt_tmp = self.opt_result.take().map(Arc::unwrap_or_clone);
        let mut mc_tmp = self.mc_result.take().map(Arc::unwrap_or_clone);
        let results_mut = Arc::make_mut(&mut self.results);
        let mut c = omp::mcp::tools::Ctx::new(
            &mut self.project,
            &mut self.path,
            results_mut,
            &mut self.results_name,
            &mut opt_tmp,
            &mut mc_tmp,
            &mut self.surrogates,
            &mut self.design_log,
        );
        let depth_before = c.project.nav.len();
        let r = (job.f)(&mut c);
        let depth_after = c.project.nav.len();
        let (touched, replaced, results_changed, opt_mc_changed, saved_now) = (c.touched, c.replaced, c.results_changed, c.opt_mc_changed, c.saved_now);
        self.opt_result = opt_tmp.map(Arc::new);
        self.mc_result = mc_tmp.map(Arc::new);
        let _ = job.reply.send(r);
        if touched {
            self.messages.push((false, format!("assistant: {}", job.label)));
            self.touch();
            self.fresh = false;
        }
        if depth_after != depth_before && !replaced {
            // the assistant entered or left a subassembly
            self.level_changed();
        }
        if replaced {
            self.model_gen = self.model_gen.wrapping_add(1);
            self.geom_rev = self.geom_rev.wrapping_add(1);
            self.fresh = false;
            self.rview.audio.stop();
            self.canvas.selected = None;
            self.canvas.show_info = true;
            self.canvas.fit_request = true;
            self.preview = None;
            self.preview_rev = self.preview_rev.wrapping_add(1);
            self.preview_view.fitted = false;
            self.geom_editor.cancel_jobs();
            self.geom_editor.selected_asset = None;
            self.geom_editor.reconcile_selection(&self.project);
            self.geom_editor.fit_requested = true;
            self.view = View::Map;
            self.changed_at = Some(Instant::now() - Duration::from_secs(10));
        }
        if replaced && self.rt_running() {
            self.rt.stop(false);
        }
        if (results_changed || replaced) && self.running() {
            // results or the whole model were replaced under a run in progress: its streamed samples
            // would be appended to the new results, so the run is stopped and detached
            self.detach_run();
        }
        if results_changed {
            self.rview.reset(&self.results);
            // results of the tool run belong to the model as it is now
            self.results_gen = if self.results.is_empty() { None } else { Some(self.model_gen) };
            self.results_project = if self.results.is_empty() { None } else { Some(self.project.clone()) };
            if self.results_belong_to_doc() && !replaced {
                self.view = View::Results;
            }
        }
        if opt_mc_changed {
            self.rview.opt_view.sync_opt(self.opt_result.as_deref());
            self.rview.opt_view.sync_mc(self.mc_result.as_deref());
            if !results_changed {
                self.rview.reset(&self.results);
            }
            if !replaced && (self.opt_result.is_some() || self.mc_result.is_some()) {
                self.view = View::Results;
                self.rview.tab = results::RTab::DesignSpace;
            }
        }
        if saved_now {
            self.saved = self.project.clone();
        }
        // keep the selection valid after removals
        if let Some(Selection::Comp(id)) = &self.canvas.selected
            && self.project.comp(*id).is_none()
        {
            self.canvas.selected = None;
        }
    }

    /// Stops the run in progress without waiting for it: its thread winds down on the cancel flag and
    /// whatever it still sends is dropped with the channel.
    fn detach_run(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.opt_cancel.store(true, Ordering::Relaxed);
        self.mc_cancel.store(true, Ordering::Relaxed);
        self.rx = None;
        self.opt_rx = None;
        self.mc_rx = None;
        self.run_project = None;
        self.results_project = None;
        self.progress.clear();
        self.opt_progress = None;
        self.opt_live = OptLive::default();
        self.mc_progress = None;
        self.opt_err = None;
        self.mc_err = None;
        self.rview.live.clear();
        self.rview.live_progress.clear();
        self.messages.push((true, "the run was stopped: the assistant replaced the model or the results while it was running".into()));
    }

    /// Starts the study (no confirmation: the GUI asks first when results are already there).
    /// Returns the bottom tab to show when the model has errors.
    pub fn start_run(&mut self) -> Option<BottomTab> {
        if self.running() {
            return None;
        }
        self.issues = omp::subassembly::validate(&self.project);
        let errors: Vec<String> = self.issues.iter().filter(|i| i.error).map(|i| i.text(&self.project)).collect();
        if !errors.is_empty() {
            self.messages.push((true, format!("cannot run: {} error(s) in the model — see Model check", errors.len())));
            for e in errors {
                self.messages.push((true, format!("  • {e}")));
            }
            return Some(BottomTab::Checks);
        }
        self.fresh = false;
        self.recorder.record(omp::recorder::RecordedAction::RunStudy { cases: None });
        let (tx, rx) = channel();
        self.cancel = Arc::new(AtomicBool::new(false));
        let p = self.project.clone();
        let c = self.cancel.clone();
        std::thread::spawn(move || run::run_all_live(p, c, tx, true));
        self.rx = Some(rx);
        self.results = Arc::new(vec![]);
        self.results_project = None;
        self.run_project = Some(self.project.clone());
        self.results_name = self.project.name.clone();
        self.results_gen = Some(self.model_gen);
        self.progress = self.project.cases.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| (i, 0.0)).collect();
        self.run_names = self.project.cases.cases.iter().map(|c| c.name.clone()).collect();
        self.rview.live.clear();
        self.rview.live_progress = self.progress.iter().map(|p| (self.run_names[p.0].clone(), 0.0)).collect();
        self.messages.push((false, format!("running '{}' ({}) …", self.project.name, self.project.study.kind.name())));
        None
    }

    fn validate_for_run(&mut self, what: &str) -> Option<BottomTab> {
        self.issues = omp::subassembly::validate(&self.project);
        let errors: Vec<String> = self.issues.iter().filter(|i| i.error).map(|i| i.text(&self.project)).collect();
        if !errors.is_empty() {
            self.messages.push((true, format!("cannot run {what}: {} error(s) in the model — see Model check", errors.len())));
            for e in errors {
                self.messages.push((true, format!("  • {e}")));
            }
            return Some(BottomTab::Checks);
        }
        None
    }

    /// Launches a Design of Experiments (DOE) run in the background.
    pub fn start_doe(&mut self) -> Option<BottomTab> {
        if self.running() || self.rt_running() {
            return None;
        }
        if let Some(b) = self.validate_for_run("DOE") {
            return Some(b);
        }
        let Some(opt) = &self.project.opt else {
            self.messages.push((true, "cannot run DOE: no optimization setup configured".into()));
            return None;
        };
        if opt.vars.is_empty() {
            self.messages.push((true, "cannot run DOE: add at least one DesignVar".into()));
            return None;
        }
        self.fresh = false;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.opt_cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let err_slot = Arc::new(std::sync::Mutex::new(None));
        let err_c = err_slot.clone();
        let p = self.project.clone();
        let c = self.opt_cancel.clone();
        let total = opt.settings.doe_samples.max(1).min(opt.settings.max_evals.max(1));
        self.opt_progress = Some((0, total, "DOE".into()));
        self.opt_live = OptLive::start(opt, "DOE");
        self.progress = vec![(0, 0.0)];
        self.opt_err = Some(err_slot);
        self.opt_rx = Some(rx);
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || {
                if let Err(e) = omp::opt::run_doe(&p, &c, Some(&tx)) {
                    *err_c.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                }
            })
            .ok();
        self.messages.push((false, format!("running DOE ({total} samples) on '{}' …", self.project.name)));
        // the Design Space view fills in with the candidates as they finish
        self.view = View::Results;
        self.rview.tab = results::RTab::DesignSpace;
        None
    }

    /// Launches parametric optimization in the background.
    pub fn start_optimization(&mut self) -> Option<BottomTab> {
        if self.running() || self.rt_running() {
            return None;
        }
        if let Some(b) = self.validate_for_run("optimization") {
            return Some(b);
        }
        let Some(opt) = &self.project.opt else {
            self.messages.push((true, "cannot run optimization: no optimization setup configured".into()));
            return None;
        };
        if opt.vars.is_empty() || opt.objectives.is_empty() {
            self.messages.push((true, "cannot run optimization: add at least one DesignVar and one Objective".into()));
            return None;
        }
        self.fresh = false;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.opt_cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let err_slot = Arc::new(std::sync::Mutex::new(None));
        let err_c = err_slot.clone();
        let p = self.project.clone();
        let c = self.opt_cancel.clone();
        let total = opt.settings.max_evals.max(1);
        self.opt_progress = Some((0, total, "Optimization".into()));
        self.opt_live = OptLive::start(opt, "Optimization");
        self.progress = vec![(0, 0.0)];
        self.opt_err = Some(err_slot);
        self.opt_rx = Some(rx);
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || {
                if let Err(e) = omp::opt::run_optimization(&p, &c, Some(&tx)) {
                    *err_c.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                }
            })
            .ok();
        self.messages.push((false, format!("running optimization (budget {total} evals) on '{}' …", self.project.name)));
        // the Design Space view fills in with the candidates as they finish
        self.view = View::Results;
        self.rview.tab = results::RTab::DesignSpace;
        None
    }

    /// Launches Monte Carlo UQ in the background.
    pub fn start_monte_carlo(&mut self) -> Option<BottomTab> {
        if self.running() || self.rt_running() {
            return None;
        }
        if let Some(b) = self.validate_for_run("Monte Carlo") {
            return Some(b);
        }
        let Some(mc) = &self.project.mc else {
            self.messages.push((true, "cannot run Monte Carlo: no MC setup configured".into()));
            return None;
        };
        if mc.vars.is_empty() {
            self.messages.push((true, "cannot run Monte Carlo: add at least one UncertainVar".into()));
            return None;
        }
        self.fresh = false;
        self.cancel = Arc::new(AtomicBool::new(false));
        self.mc_cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = channel();
        let err_slot = Arc::new(std::sync::Mutex::new(None));
        let err_c = err_slot.clone();
        let p = self.project.clone();
        let c = self.mc_cancel.clone();
        let total = mc.settings.n_samples.max(1);
        self.mc_progress = Some((0, total, "Monte Carlo".into()));
        self.progress = vec![(0, 0.0)];
        self.mc_err = Some(err_slot);
        self.mc_rx = Some(rx);
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || {
                if let Err(e) = omp::opt::run_monte_carlo(&p, &c, Some(&tx)) {
                    *err_c.lock().unwrap_or_else(|x| x.into_inner()) = Some(e);
                }
            })
            .ok();
        self.messages.push((false, format!("running Monte Carlo ({total} samples) on '{}' …", self.project.name)));
        None
    }

    /// Optimization result the Design Space view shows: the partial result of a run in progress, else
    /// the last finished one. Candidate indices of the view refer to it.
    pub fn shown_opt(&self) -> Option<&Arc<OptimizationResult>> {
        if self.opt_rx.is_some() { self.opt_live.result.as_ref() } else { self.opt_result.as_ref() }
    }

    fn candidate_case_overrides(&self, idx: usize) -> Option<(usize, Vec<(String, f64)>)> {
        let opt = self.shown_opt()?;
        let cand = opt.candidates.get(idx)?;
        let mut out = Vec::with_capacity(opt.var_names.len());
        for (j, name) in opt.var_names.iter().enumerate() {
            let Some(&raw) = cand.params.get(j) else { continue };
            let src_unit = opt.var_units.get(j).map(|s| s.trim()).unwrap_or("");
            let converted = if !src_unit.is_empty()
                && let Ok(uf) = omp::units::parse_unit(src_unit)
            {
                if let Some(dst_unit) = self
                    .project
                    .cases
                    .params
                    .iter()
                    .find(|p| p.name == *name)
                    .map(|p| p.unit.trim())
                    .filter(|u| !u.is_empty())
                    && let Ok(ut) = omp::units::parse_unit(dst_unit)
                    && uf.dim == ut.dim
                    && ut.factor != 0.0
                {
                    (raw * uf.factor + uf.offset - ut.offset) / ut.factor
                } else if self.project.cases.params.iter().find(|p| p.name == *name).is_none_or(|p| p.unit.trim().is_empty()) {
                    raw * uf.factor + uf.offset
                } else {
                    raw
                }
            } else {
                raw
            };
            out.push((name.clone(), converted));
        }
        Some((cand.id, out))
    }

    /// Writes candidate `idx`'s design variables into the active Case Setup case (undoable).
    pub fn apply_candidate(&mut self, idx: usize) {
        let Some((cand_id, overrides)) = self.candidate_case_overrides(idx) else { return };
        self.commit();
        if self.project.cases.cases.is_empty() {
            self.project.cases.add_case();
        }
        let ci = self.active_case().min(self.project.cases.cases.len() - 1);
        let ncase = self.project.cases.cases.len();
        let src_units: Vec<String> = self.shown_opt().map(|o| o.var_units.clone()).unwrap_or_default();
        for (j, (name, val)) in overrides.into_iter().enumerate() {
            if let Some(p) = self.project.cases.params.iter_mut().find(|p| p.name == name) {
                p.values.resize(ncase, p.values.last().copied().unwrap_or(0.0));
                p.values[ci] = val;
            } else {
                self.project.cases.add_param(&name, val);
                if let Some(p) = self.project.cases.params.iter_mut().find(|p| p.name == name)
                    && let Some(u) = src_units.get(j)
                    && !u.is_empty()
                    && omp::units::parse_unit(u).is_ok()
                {
                    p.unit = u.clone();
                }
            }
        }
        self.commit();
        let cname = self.project.cases.cases[ci].name.clone();
        self.messages.push((false, format!("applied candidate #{cand_id} to case '{cname}'")));
    }

    /// Appends a new Case Setup column populated with candidate `idx`'s design variables.
    pub fn add_candidate_as_case(&mut self, idx: usize) {
        let Some((cand_id, overrides)) = self.candidate_case_overrides(idx) else { return };
        self.commit();
        self.project.cases.add_case();
        let ci = self.project.cases.cases.len() - 1;
        let base_name = format!("Opt #{cand_id}");
        let mut name = base_name.clone();
        let mut suffix = 2usize;
        while self.project.cases.cases[..ci].iter().any(|c| c.name == name) {
            name = format!("{base_name} ({suffix})");
            suffix += 1;
        }
        self.project.cases.cases[ci].name = name.clone();
        let ncase = self.project.cases.cases.len();
        let src_units: Vec<String> = self.shown_opt().map(|o| o.var_units.clone()).unwrap_or_default();
        for (j, (pname, val)) in overrides.into_iter().enumerate() {
            if let Some(p) = self.project.cases.params.iter_mut().find(|p| p.name == pname) {
                p.values.resize(ncase, p.values.last().copied().unwrap_or(0.0));
                p.values[ci] = val;
            } else {
                self.project.cases.add_param(&pname, val);
                if let Some(p) = self.project.cases.params.iter_mut().find(|p| p.name == pname)
                    && let Some(u) = src_units.get(j)
                    && !u.is_empty()
                    && omp::units::parse_unit(u).is_ok()
                {
                    p.unit = u.clone();
                }
            }
        }
        self.commit();
        self.messages.push((false, format!("added candidate #{cand_id} as case '{name}'")));
    }

    /// Re-runs candidate `idx` with `EvalMode::Full` and streams full 3D/CFD results into `self.rx`.
    pub fn inspect_candidate_full(&mut self, idx: usize) {
        if self.running() || self.rt_running() {
            return;
        }
        let Some((cand_id, overrides)) = self.candidate_case_overrides(idx) else { return };
        if self.validate_for_run("full candidate inspection").is_some() {
            return;
        }
        let mut proj = self.project.clone();
        proj.cases = proj.cases.with_overrides(self.active_case(), &overrides);
        let case_label = format!("Opt #{cand_id}");
        proj.cases.cases[0].name = case_label.clone();
        proj.cases.cases[0].active = true;

        self.fresh = false;
        let (tx, rx) = channel();
        self.cancel = Arc::new(AtomicBool::new(false));
        let c = self.cancel.clone();
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn(move || run::run_all_live(proj, c, tx, true))
            .ok();
        self.rx = Some(rx);
        self.results = Arc::new(vec![]);
        self.results_project = None;
        self.run_project = None;
        self.results_name = format!("{} ({case_label})", self.project.name);
        self.results_gen = Some(self.model_gen);
        self.progress = vec![(0, 0.0)];
        self.run_names = vec![case_label.clone()];
        self.rview.live.clear();
        self.rview.live_progress = vec![(case_label, 0.0)];
        self.messages.push((false, format!("inspecting candidate #{cand_id} in full 3D/CFD mode …")));
    }

    /// Schedules a background 3D model preview build if none is currently available or in flight.
    pub fn ensure_preview(&mut self) {
        if self.preview.is_none() && self.preview_rx.is_none() && self.changed_at.is_none() {
            self.changed_at = Some(Instant::now() - Duration::from_secs(1));
        }
    }

    /// Collects the run's messages and the background preview. `active`: the tab is shown
    /// (hidden tabs do not rebuild their preview).
    pub fn poll(&mut self, active: bool) {
        // background preview
        if let Some(rx) = &self.preview_rx {
            match rx.try_recv() {
                Ok(p) => {
                    if !self.preview_view.fitted || self.preview.as_ref().map(|q| q.visuals.is_empty()).unwrap_or(true) {
                        self.preview_view.fitted = false;
                    }
                    self.preview = Some(p);
                    self.preview_rev = self.preview_rev.wrapping_add(1);
                    self.preview_rx = None;
                }
                // the worker died (a panic while assembling an odd intermediate model): without this the
                // channel would stay "busy" and the next edit would never rebuild the preview
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.preview_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }
        // the preview also resolves joint locations for the attribute editor, so it is rebuilt
        // on the model map even when its window is closed (and whenever the Geometry Editor has
        // the full 3D model preview overlay enabled)
        // (not while a run is in progress: the run works on its own snapshot of the model, and the
        // preview of an edited / undone model would assemble a second Chrono system next to it;
        // `changed_at` stays set, so the preview follows once the run is done)
        if active
            && self.preview_rx.is_none()
            && !self.running()
            && !self.rt_running()
            && (self.view == View::Map || self.geom_editor.show_model_preview)
            && let Some(t) = self.changed_at
                && t.elapsed() > Duration::from_millis(350) {
                    self.changed_at = None;
                    let (tx, rx) = channel();
                    let p = self.project.clone();
                    std::thread::Builder::new()
                        .stack_size(64 << 20)
                        .spawn(move || {
                            let _ = tx.send(run::preview(&p));
                        })
                        .ok();
                    self.preview_rx = Some(rx);
                }
        if let Some(res) = self.rt.poll(&mut self.messages) {
            self.apply_realtime_result(res);
        }
        if self.cancel.load(Ordering::Relaxed) {
            self.opt_cancel.store(true, Ordering::Relaxed);
            self.mc_cancel.store(true, Ordering::Relaxed);
        }
        if let Some(rx) = &self.opt_rx {
            let mut opt_done = None;
            let mut disconnected = false;
            loop {
                match rx.try_recv() {
                    Ok(OptMsg::Progress { done, total, stage, .. }) => {
                        if stage != self.opt_live.stage {
                            self.messages.push((false, format!("{stage} ({done} / {total} evaluations)")));
                            self.opt_live.stage = stage.clone();
                        }
                        self.opt_progress = Some((done, total, stage));
                        self.progress = vec![(0, done as f32 / total.max(1) as f32)];
                    }
                    Ok(OptMsg::CandidateDone(c)) => {
                        if let Some(line) = self.opt_live.log_line(&c) {
                            self.messages.push(line);
                        }
                        self.opt_live.cands.push(*c);
                        self.opt_live.dirty = true;
                    }
                    Ok(OptMsg::Done(res)) => opt_done = Some(*res),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if opt_done.is_none() && !disconnected && self.opt_live.rebuild() {
                // first partial result: the Design Space view picks its axes and selection
                self.rview.opt_view.sync_opt(self.opt_live.result.as_deref());
            }
            if let Some(res) = opt_done {
                self.opt_live = OptLive::default();
                let n = res.candidates.len();
                let method = res.method_used.clone();
                self.design_log.extend(res.log.iter().cloned());
                self.opt_result = Some(Arc::new(res));
                self.rview.opt_view.sync_opt(self.opt_result.as_deref());
                self.opt_rx = None;
                self.opt_progress = None;
                self.opt_err = None;
                self.progress.clear();
                self.view = View::Results;
                self.rview.tab = results::RTab::DesignSpace;
                self.messages.push((false, format!("{method} finished ({n} candidate(s))")));
            } else if disconnected {
                self.opt_rx = None;
                self.opt_progress = None;
                self.opt_live = OptLive::default();
                self.progress.clear();
                if let Some(slot) = self.opt_err.take()
                    && let Some(err) = slot.lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    self.messages.push((true, format!("optimization / DOE failed: {err}")));
                }
            }
        }
        if let Some(rx) = &self.mc_rx {
            let mut mc_done = None;
            let mut disconnected = false;
            loop {
                match rx.try_recv() {
                    Ok(McMsg::Progress { done, total, stage }) => {
                        self.mc_progress = Some((done, total, stage));
                        self.progress = vec![(0, done as f32 / total.max(1) as f32)];
                    }
                    Ok(McMsg::Done(res)) => mc_done = Some(*res),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if let Some(res) = mc_done {
                let n = res.samples_x.len();
                let pf = res.pf;
                self.design_log.push(DesignLogEntry {
                    timestamp: format!("{:.2}s", res.wall_time),
                    stage: "Monte Carlo".into(),
                    summary: format!("Evaluated {n} samples (Pf = {:.3}%, β = {:.2})", pf * 100.0, res.reliability_beta),
                    verified: true,
                });
                self.mc_result = Some(Arc::new(res));
                self.rview.opt_view.sync_mc(self.mc_result.as_deref());
                self.mc_rx = None;
                self.mc_progress = None;
                self.mc_err = None;
                self.progress.clear();
                self.view = View::Results;
                self.rview.tab = results::RTab::DesignSpace;
                self.messages.push((false, format!("Monte Carlo finished ({n} sample(s), Pf = {:.3}%)", pf * 100.0)));
            } else if disconnected {
                self.mc_rx = None;
                self.mc_progress = None;
                self.progress.clear();
                if let Some(slot) = self.mc_err.take()
                    && let Some(err) = slot.lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    self.messages.push((true, format!("Monte Carlo failed: {err}")));
                }
            }
        }
        if let Some(job) = self.save_job.take() {
            match job.rx.try_recv() {
                Ok(Ok(())) => {
                    self.messages.push((
                        false,
                        if job.parts.is_empty() {
                            format!("saved {}", job.path.display())
                        } else {
                            format!("saved {} with {}", job.path.display(), job.parts.join(", "))
                        },
                    ));
                    self.path = Some(job.path.clone());
                    self.saved = job.saved_project;
                    self.dirty_flag = self.dirty();
                    self.just_saved = Some(job.path);
                }
                Ok(Err(e)) => {
                    self.messages.push((true, format!("save failed: {e}")));
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.save_job = Some(job);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.messages.push((true, "save failed: background writer stopped unexpectedly".into()));
                }
            }
        }
        let Some(rx) = &self.rx else { return };
        let mut finished = false;
        loop {
            let m = match rx.try_recv() {
                Ok(m) => m,
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    // the run thread ended without its final message (a panic): end the run here, else
                    // the tab would show a run in progress forever
                    if !finished {
                        self.messages.push((true, "the run ended unexpectedly (the worker thread stopped)".into()));
                    }
                    finished = true;
                    break;
                }
            };
            match m {
                RunMsg::Progress { case, frac } => {
                    if let Some(p) = self.progress.iter_mut().find(|p| p.0 == case) {
                        p.1 = frac;
                    }
                }
                RunMsg::Log { case, line } => {
                    // the same lines end up in the Log tab of the case's results
                    let name = self.run_names.get(case).cloned().unwrap_or_default();
                    let prefix = if self.progress.len() > 1 { format!("{name}: ") } else { String::new() };
                    self.messages.push((results::log_kind(&line) == 2, format!("{prefix}{line}")));
                    self.rview.live.push((name, line));
                }
                RunMsg::Begin(r) => {
                    // the first samples of a running case: its partial result is shown until the final one replaces it
                    let res = Arc::make_mut(&mut self.results);
                    let first = res.is_empty();
                    let at = res.iter().position(|x| x.case > r.case).unwrap_or(res.len());
                    res.insert(at, *r);
                    if first {
                        self.rview.live_begin(&self.results);
                    } else {
                        self.rview.live_update(&self.results);
                    }
                }
                RunMsg::Update { case, upd } => {
                    if let Some(r) = Arc::make_mut(&mut self.results).iter_mut().find(|r| r.case == case) {
                        r.apply(*upd);
                        self.rview.live_update(&self.results);
                    }
                }
                RunMsg::Done(r) => {
                    // log lines were streamed already; a failure is repeated in red with its full text
                    if let Some(e) = &r.error {
                        self.messages.push((true, format!("{}: {e}", r.case_name)));
                    }
                    if let Some(p) = self.progress.iter_mut().find(|p| p.0 == r.case) {
                        p.1 = 1.0;
                    }
                    // the final result replaces the partial one of the case
                    let res = Arc::make_mut(&mut self.results);
                    match res.iter().position(|x| x.case == r.case) {
                        Some(i) => res[i] = *r,
                        None => res.push(*r),
                    }
                }
                RunMsg::Finished => finished = true,
            }
        }
        self.rview.live_progress = self.progress.iter().map(|p| (self.run_names.get(p.0).cloned().unwrap_or_default(), p.1)).collect();
        if finished {
            self.rx = None;
            Arc::make_mut(&mut self.results).sort_by_key(|r| r.case);
            self.rview.reset(&self.results);
            // a stopped or failed run is not "calculated": running again does not ask
            let complete = !self.cancel.load(Ordering::Relaxed) && self.results.iter().any(|r| r.error.is_none());
            self.results_project = if complete { self.run_project.take() } else { None };
            self.run_project = None;
            if let Ok(t) = std::env::var("OMP_RESULTS_TAB") {
                self.rview.set_tab_named(&t);
                if self.rview.tab == results::RTab::Animation {
                    self.rview.frame = usize::MAX;
                }
            } else {
                match std::env::var("OMP_TAB").as_deref() {
                    Ok("anim") => {
                        self.rview.tab = results::RTab::Animation;
                        self.rview.frame = usize::MAX;
                    }
                    Ok("plots") => self.rview.tab = results::RTab::Plots,
                    Ok("table") => self.rview.tab = results::RTab::Table,
                    Ok("spectra") => self.rview.tab = results::RTab::Spectra,
                    Ok("fields") => self.rview.tab = results::RTab::Fields,
                    _ => {}
                }
            }
            if self.results.iter().any(|r| r.error.is_none() || !r.time.is_empty()) {
                self.view = View::Results;
            }
        }
    }

    /// Saves the model. A `.ompr` path (or `with_results`) also stores the simulation results
    /// asynchronously on a background thread so large multi-case results never freeze the UI.
    pub fn save(&mut self, as_new: bool, with_results: bool) -> SaveOutcome {
        if self.saving() {
            self.messages.push((false, "a save is already in progress for this model".into()));
            return SaveOutcome::CancelledOrFailed;
        }
        // the CAD part being edited may still wait for the pointer to be released
        if super::solidcraft_ui::persist_cad_part(self, true) {
            self.touch();
            self.commit();
        }
        let is_ompr = |p: &std::path::Path| {
            p.extension().is_some_and(|e| {
                e.eq_ignore_ascii_case("ompr")
                    || e.eq_ignore_ascii_case("vtkhdf")
                    || e.eq_ignore_ascii_case("h5")
                    || e.eq_ignore_ascii_case("hdf5")
            })
        };
        let first = self.path.is_none();
        let path = if as_new || first || (with_results && !self.path.as_deref().is_some_and(is_ompr)) {
            let base = sanitize_filename(&self.project.name);
            if with_results {
                rfd::FileDialog::new()
                    .add_filter("Model with results (HDF5 / VTKHDF)", &["ompr", "vtkhdf", "h5", "hdf5"])
                    .set_file_name(format!("{base}.ompr"))
                    .save_file()
            } else {
                rfd::FileDialog::new().add_filter("OpenMultiPhysics model", &["omp.json", "json"]).set_file_name(format!("{base}.omp.json")).save_file()
            }
        } else {
            self.path.clone()
        };
        let Some(mut path) = path else {
            return SaveOutcome::CancelledOrFailed;
        };
        // the file type follows the explicit choice, also when a name with the other extension was typed
        if (with_results || first) && is_ompr(&path) != with_results {
            path.set_extension(if with_results { "ompr" } else { "omp.json" });
            // the file dialog did not ask about overwriting this name
            if path.exists() {
                self.messages.push((true, format!("not saved: {} already exists", path.display())));
                return SaveOutcome::CancelledOrFailed;
            }
        }
        let ompr = is_ompr(&path);
        // results are only stored if they belong to this model (tracked by generation, not model name)
        let include_res = ompr && !self.running() && self.results_belong_to_doc();
        let opt_arc = if ompr && !self.running() { self.opt_result.clone() } else { None };
        let mc_arc = if ompr && !self.running() { self.mc_result.clone() } else { None };
        if ompr && !include_res && !self.results.is_empty() {
            self.messages.push((true, if self.running() { "the run is still in progress: the partial results were not saved" } else { "the results belong to another model and were not saved" }.into()));
        }

        if ompr {
            let n = if include_res { self.results.len() } else { 0 };
            let mut parts = Vec::new();
            if n > 0 {
                parts.push(format!("{n} result case(s)"));
            }
            if opt_arc.is_some() {
                parts.push("optimization results".into());
            }
            if mc_arc.is_some() {
                parts.push("Monte Carlo results".into());
            }
            // Zero-copy Arc clone of results so the UI thread never blocks or duplicates gigabytes.
            let res_arc = include_res.then(|| Arc::clone(&self.results));
            let saved_project = self.project.clone();
            let proj_for_bg = saved_project.clone();
            let path_for_bg = path.clone();
            let (tx, rx) = channel();
            let spawn_res = std::thread::Builder::new().name("omp-save".into()).spawn(move || {
                let res_slice = Some(res_arc.as_deref().map(|v| v.as_slice()).unwrap_or(&[]));
                let out = run::save_file_full(&path_for_bg, &proj_for_bg, res_slice, opt_arc.as_deref(), mc_arc.as_deref());
                let _ = tx.send(out);
            });
            match spawn_res {
                Ok(_) => {
                    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("model.ompr");
                    self.messages.push((false, format!("saving {fname} in background…")));
                    self.save_job = Some(SaveJob { path, saved_project, parts, rx });
                    SaveOutcome::StartedAsync
                }
                Err(e) => {
                    self.messages.push((true, format!("save failed: could not spawn background thread ({e})")));
                    SaveOutcome::CancelledOrFailed
                }
            }
        } else {
            match run::save_file_full(&path, &self.project, None, None, None) {
                Ok(()) => {
                    self.messages.push((false, format!("saved {}", path.display())));
                    self.path = Some(path.clone());
                    self.saved = self.project.clone();
                    self.dirty_flag = false;
                    SaveOutcome::Saved(path)
                }
                Err(e) => {
                    self.messages.push((true, format!("save failed: {e}")));
                    SaveOutcome::CancelledOrFailed
                }
            }
        }
    }

    /// Waits briefly for the run / preview / save workers (used when the application quits).
    pub fn shutdown_workers(&mut self) -> bool {
        self.cancel.store(true, Ordering::Relaxed);
        self.opt_cancel.store(true, Ordering::Relaxed);
        self.mc_cancel.store(true, Ordering::Relaxed);
        let mut idle = true;
        idle &= self.rt.shutdown();
        if let Some(job) = self.save_job.take() {
            idle &= super::wait_worker(&job.rx, |_| true, Duration::from_secs(30));
        }
        if let Some(rx) = self.rx.take() {
            idle &= super::wait_worker(&rx, |m| matches!(m, RunMsg::Finished), Duration::from_secs(3));
        }
        if let Some(rx) = self.opt_rx.take() {
            idle &= super::wait_worker(&rx, |m| matches!(m, OptMsg::Done(_)), Duration::from_secs(3));
        }
        if let Some(rx) = self.mc_rx.take() {
            idle &= super::wait_worker(&rx, |m| matches!(m, McMsg::Done(_)), Duration::from_secs(3));
        }
        if let Some(rx) = self.preview_rx.take() {
            idle &= super::wait_worker(&rx, |_| true, Duration::from_secs(3));
        }
        idle
    }
}

/// Turns a project name into a safe cross-platform filename stem (without extension) for file dialogs.
/// Replaces path separators, Windows/macOS forbidden characters (`: / \ * ? " < > |`), control
/// characters, and awkward punctuation so save dialogs never fail on user-renamed or legacy models.
pub(crate) fn sanitize_filename(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_sep = false;
    for raw in name.chars() {
        if raw.is_control() {
            continue;
        }
        let mapped = match raw {
            '\u{2013}' | '\u{2014}' | '\u{2212}' => '-',
            '\u{00d7}' => 'x',
            c if c.is_alphanumeric() || matches!(c, '-' | '.') => c,
            _ => '_',
        };
        if mapped == '_' {
            if !prev_sep && !out.is_empty() {
                out.push('_');
                prev_sep = true;
            }
        } else if mapped == '.' {
            if !out.is_empty() && !out.ends_with('.') {
                out.push('.');
                prev_sep = false;
            }
        } else {
            out.push(mapped);
            prev_sep = false;
        }
    }
    let trimmed = out.trim_matches(|c| matches!(c, '_' | '.' | '-'));
    // Keep stems well below the 255-byte single-component path limit after adding `.omp.json`.
    let mut stem = if trimmed.len() > 180 {
        let mut end = 180;
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        trimmed[..end].trim_matches(|c| matches!(c, '_' | '.' | '-')).to_string()
    } else {
        trimmed.to_string()
    };
    if stem.is_empty() {
        return "model".into();
    }
    let first = stem.split('.').next().unwrap_or("");
    let is_win_reserved = matches!(
        first.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    );
    if is_win_reserved {
        stem.insert_str(0, "model_");
    }
    stem
}

/// Live state of an optimization / DOE run: the candidates evaluated so far and the partial result
/// built from them for the Design Space view, rebuilt at most a few times a second.
#[derive(Default)]
pub struct OptLive {
    setup: Option<OptSetup>,
    method: String,
    started: Option<Instant>,
    pub cands: Vec<Candidate>,
    /// partial result of the run so far (`None` until a candidate is in)
    pub result: Option<Arc<OptimizationResult>>,
    built: Option<Instant>,
    dirty: bool,
    /// stage of the last progress message, so that a stage change is logged once
    stage: String,
}

impl OptLive {
    fn start(setup: &OptSetup, method: &str) -> Self {
        OptLive { setup: Some(setup.clone()), method: method.into(), started: Some(Instant::now()), stage: method.into(), ..Default::default() }
    }

    /// Rebuilds the partial result when candidates came in, at most twice a second. Returns true when
    /// this built the first partial result of the run.
    fn rebuild(&mut self) -> bool {
        if !self.dirty || self.cands.is_empty() {
            return false;
        }
        if self.built.is_some_and(|t| t.elapsed() < Duration::from_millis(500)) {
            return false;
        }
        let Some(setup) = &self.setup else { return false };
        let first = self.result.is_none();
        let wall = self.started.map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
        if let Ok(r) = omp::opt::partial_opt_result(setup, &self.method, self.cands.clone(), wall) {
            self.result = Some(Arc::new(r));
        }
        self.built = Some(Instant::now());
        self.dirty = false;
        first && self.result.is_some()
    }

    /// One line of the run log for an evaluated candidate: its objectives, or why it failed.
    fn log_line(&self, c: &Candidate) -> Option<(bool, String)> {
        let setup = self.setup.as_ref()?;
        let n = self.cands.len() + 1;
        Some(match &c.status {
            EvalStatus::Failed(e) => (false, format!("  eval {n} (#{}) failed: {e}", c.id)),
            _ => {
                let objs: Vec<String> = setup
                    .objectives
                    .iter()
                    .zip(&c.objectives)
                    .map(|(o, v)| if o.unit.is_empty() { format!("{} = {}", o.name, super::viewkit::fmt2(*v)) } else { format!("{} = {} {}", o.name, super::viewkit::fmt2(*v), o.unit) })
                    .collect();
                let feas = if c.feasible || setup.constraints.is_empty() { String::new() } else { format!(" (infeasible, violation {})", super::viewkit::fmt2(c.max_violation)) };
                (false, format!("  eval {n} (#{}): {}{feas}", c.id, objs.join(", ")))
            }
        })
    }
}
