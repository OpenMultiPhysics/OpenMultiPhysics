//! One open model (a tab): the project with its undo history, canvas, model checks, 3D preview,
//! run state and results. `OmpApp` holds several of these and shows the active one.

use super::canvas::{Canvas, Selection};
use super::results::{self, ResultsView};
use super::view3d::{self, View3D};
use super::{BottomTab, FeEditor, View};
use eframe::egui;
use omp::mcp::bridge::UiJob;
use omp::model::Project;
use omp::run::{self, CaseResult, Preview, RunMsg};
use omp::validate::Issue;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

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
    pub results: Vec<CaseResult>,
    pub results_name: String,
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
    pub messages: Vec<(bool, String)>,
    // model checks and preview
    pub issues: Vec<Issue>,
    pub changed_at: Option<Instant>,
    pub preview: Option<Preview>,
    pub preview_rx: Option<Receiver<Preview>>,
    pub preview_view: View3D,
    pub fe_editor: FeEditor,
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
            project,
            path,
            view: View::Map,
            canvas: Canvas::default(),
            results: vec![],
            results_project: None,
            run_project: None,
            rview: ResultsView::default(),
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            progress: vec![],
            run_names: vec![],
            messages: vec![],
            changed_at: Some(Instant::now() - Duration::from_secs(10)),
            preview: None,
            preview_rx: None,
            preview_view: View3D { field: view3d::Field::None, ..Default::default() },
            fe_editor: FeEditor { comp: None, view: View3D { field: view3d::Field::None, ..Default::default() }, area: 0, paint: false, radius: 0.02, last: None, job: None, want: None, failed: None },
            fresh: false,
        }
    }

    /// A document for a model that was just loaded (migrating old files, with a note in the messages).
    pub fn loaded(mut p: Project, path: Option<PathBuf>) -> Doc {
        let notes = omp::migrate::migrate(&mut p);
        let mut d = Doc::new(p, path);
        for m in notes {
            d.messages.push((false, format!("upgraded: {m}")));
        }
        d.messages.push((false, format!("loaded '{}'", d.project.name)));
        d
    }

    /// Name shown on the tab and in the window title.
    pub fn title(&self) -> String {
        let n = self.project.name.trim();
        if n.is_empty() { "untitled".into() } else { n.to_string() }
    }

    pub fn running(&self) -> bool {
        self.rx.is_some()
    }

    pub fn dirty(&self) -> bool {
        // an open subassembly is part of the model: opening or closing one is not a change
        !omp::subassembly::same_model(&self.project, &self.saved)
    }

    /// Nothing was done in this tab: a model nobody edited, no results, no run.
    pub fn pristine(&self) -> bool {
        self.fresh && self.rx.is_none() && self.undo.is_empty() && self.results.is_empty() && !self.dirty()
    }

    /// Results exist for exactly this model (so running it again would only repeat them).
    pub fn results_current(&self) -> bool {
        !self.results.is_empty() && self.results_project.as_ref().is_some_and(|r| omp::subassembly::same_model(r, &self.project))
    }

    /// There are finished results of this model that a save can store.
    pub fn has_saveable_results(&self) -> bool {
        !self.results.is_empty() && !self.running() && self.results_name == self.project.name
    }

    /// Stops the run and the sound; call before the tab goes away.
    pub fn dispose(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.rview.audio.stop();
    }

    /// Stores results loaded from an .ompr file as the results of this model.
    pub fn set_loaded_results(&mut self, results: Vec<CaseResult>) {
        self.messages.push((false, format!("loaded {} saved result case(s)", results.len())));
        self.results = results;
        self.results_name = self.project.name.clone();
        self.results_project = Some(self.project.clone());
        self.rview.reset(&self.results);
    }

    /// Call after every edit of the project.
    pub fn touch(&mut self) {
        self.changed_at = Some(Instant::now());
        self.edit_at = Instant::now();
        self.issues = omp::subassembly::validate(&self.project);
    }

    /// Records finished edits in the undo history. An edit is finished when no mouse button
    /// is held and no text field is being typed in (or typing paused for a second).
    pub fn track_history(&mut self, ctx: &egui::Context) {
        if self.project == self.base {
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
        self.fe_editor.comp = None;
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
        if self.fe_editor.comp.map(|id| self.project.comp(id).is_none()).unwrap_or(false) {
            self.fe_editor.comp = None;
        }
        // drags, a bend point and a connection waiting for its interfaces refer to components and
        // connections of the state that was just replaced
        self.canvas.reset_transient();
    }

    /// Applies one edit that the assistant or an MCP client queued (it arrives from another
    /// thread and runs here, so it goes through the normal change / undo path).
    pub fn run_job(&mut self, job: UiJob) {
        let mut c = omp::mcp::tools::Ctx::new(&mut self.project, &mut self.path, &mut self.results, &mut self.results_name);
        let depth_before = c.project.nav.len();
        let r = (job.f)(&mut c);
        let depth_after = c.project.nav.len();
        let (touched, replaced, results_changed, saved_now) = (c.touched, c.replaced, c.results_changed, c.saved_now);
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
            self.fresh = false;
            self.rview.audio.stop();
            self.canvas.selected = None;
            self.canvas.show_info = true;
            self.canvas.fit_request = true;
            self.preview = None;
            self.preview_view.fitted = false;
            self.fe_editor.comp = None;
            self.view = View::Map;
            self.changed_at = Some(Instant::now() - Duration::from_secs(10));
        }
        if (results_changed || replaced) && self.running() {
            // results or the whole model were replaced under a run in progress: its streamed samples
            // would be appended to the new results, so the run is stopped and detached
            self.detach_run();
        }
        if results_changed {
            self.rview.reset(&self.results);
            // results of the tool run belong to the model as it is now
            self.results_project = if self.results.is_empty() { None } else { Some(self.project.clone()) };
            if !self.results.is_empty() && self.results_name == self.project.name && !replaced {
                self.view = View::Results;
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
        self.rx = None;
        self.run_project = None;
        self.results_project = None;
        self.progress.clear();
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
        let (tx, rx) = channel();
        self.cancel = Arc::new(AtomicBool::new(false));
        let p = self.project.clone();
        let c = self.cancel.clone();
        std::thread::spawn(move || run::run_all_live(p, c, tx, true));
        self.rx = Some(rx);
        self.results.clear();
        self.results_project = None;
        self.run_project = Some(self.project.clone());
        self.results_name = self.project.name.clone();
        self.progress = self.project.cases.cases.iter().enumerate().filter(|(_, c)| c.active).map(|(i, _)| (i, 0.0)).collect();
        self.run_names = self.project.cases.cases.iter().map(|c| c.name.clone()).collect();
        self.rview.live.clear();
        self.rview.live_progress = self.progress.iter().map(|p| (self.run_names[p.0].clone(), 0.0)).collect();
        self.messages.push((false, format!("running '{}' ({}) …", self.project.name, self.project.study.kind.name())));
        None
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
        // on the model map even when its window is closed
        // (not while a run is in progress: the run works on its own snapshot of the model, and the
        // preview of an edited / undone model would assemble a second Chrono system next to it;
        // `changed_at` stays set, so the preview follows once the run is done)
        if active && self.preview_rx.is_none() && self.rx.is_none() && self.view == View::Map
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
                    let first = self.results.is_empty();
                    let at = self.results.iter().position(|x| x.case > r.case).unwrap_or(self.results.len());
                    self.results.insert(at, *r);
                    if first {
                        self.rview.live_begin(&self.results);
                    } else {
                        self.rview.live_update(&self.results);
                    }
                }
                RunMsg::Update { case, upd } => {
                    if let Some(r) = self.results.iter_mut().find(|r| r.case == case) {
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
                    match self.results.iter().position(|x| x.case == r.case) {
                        Some(i) => self.results[i] = *r,
                        None => self.results.push(*r),
                    }
                }
                RunMsg::Finished => finished = true,
            }
        }
        self.rview.live_progress = self.progress.iter().map(|p| (self.run_names.get(p.0).cloned().unwrap_or_default(), p.1)).collect();
        if finished {
            self.rx = None;
            self.results.sort_by_key(|r| r.case);
            self.rview.reset(&self.results);
            // a stopped or failed run is not "calculated": running again does not ask
            let complete = !self.cancel.load(Ordering::Relaxed) && self.results.iter().any(|r| r.error.is_none());
            self.results_project = if complete { self.run_project.take() } else { None };
            self.run_project = None;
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
            if self.results.iter().any(|r| r.error.is_none() || !r.time.is_empty()) {
                self.view = View::Results;
            }
        }
    }

    /// Saves the model. A `.ompr` path (or `with_results`) also stores the simulation results.
    /// Returns the file written.
    pub fn save(&mut self, as_new: bool, with_results: bool) -> Option<PathBuf> {
        let is_ompr = |p: &std::path::Path| p.extension().is_some_and(|e| e == "ompr");
        let first = self.path.is_none();
        let path = if as_new || first || (with_results && !self.path.as_deref().is_some_and(is_ompr)) {
            let base = self.project.name.replace(' ', "_");
            if with_results {
                rfd::FileDialog::new().add_filter("Model with results", &["ompr"]).set_file_name(format!("{base}.ompr")).save_file()
            } else {
                rfd::FileDialog::new().add_filter("OpenMultiPhysics model", &["omp.json", "json"]).set_file_name(format!("{base}.omp.json")).save_file()
            }
        } else {
            self.path.clone()
        };
        let mut path = path?;
        // the file type follows the explicit choice, also when a name with the other extension was typed
        if (with_results || first) && is_ompr(&path) != with_results {
            path.set_extension(if with_results { "ompr" } else { "omp.json" });
            // the file dialog did not ask about overwriting this name
            if path.exists() {
                self.messages.push((true, format!("not saved: {} already exists", path.display())));
                return None;
            }
        }
        let ompr = is_ompr(&path);
        // results are only stored if they belong to this model
        let res = (ompr && self.has_saveable_results()).then_some(&self.results[..]);
        if ompr && res.is_none() && !self.results.is_empty() {
            self.messages.push((true, if self.running() { "the run is still in progress: the partial results were not saved" } else { "the results belong to another model and were not saved" }.into()));
        }
        match run::save_file(&path, &self.project, if ompr { Some(res.unwrap_or(&[])) } else { None }) {
            Ok(()) => {
                let n = res.map(|r| r.len()).unwrap_or(0);
                self.messages.push((false, if n > 0 { format!("saved {} with {n} result case(s)", path.display()) } else { format!("saved {}", path.display()) }));
                self.path = Some(path.clone());
                self.saved = self.project.clone();
                self.dirty_flag = false;
                Some(path)
            }
            Err(e) => {
                self.messages.push((true, format!("save failed: {e}")));
                None
            }
        }
    }

    /// Waits briefly for the run / preview workers (used when the application quits).
    pub fn shutdown_workers(&mut self) -> bool {
        self.cancel.store(true, Ordering::Relaxed);
        let mut idle = true;
        if let Some(rx) = self.rx.take() {
            idle &= super::wait_worker(&rx, |m| matches!(m, RunMsg::Finished), Duration::from_secs(3));
        }
        if let Some(rx) = self.preview_rx.take() {
            idle &= super::wait_worker(&rx, |_| true, Duration::from_secs(3));
        }
        idle
    }
}
